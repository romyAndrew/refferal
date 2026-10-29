"""Startup history reconciliation (bounded, one-shot).

Telethon's ``catch_up()`` asks the server for the update difference, but it is
not a guarantee that every message missed while the process was offline is
re-delivered: the server only keeps a finite update window, and the local
database may already contain gaps. This module therefore performs an explicit,
bounded history scan of each configured chat at startup and fills those gaps
through the existing single-writer pipeline.

Design constraints:

* Not a periodic poller and never downloads media. The scan runs once per
  process start, per configured chat.
* The first scan of a chat (no checkpoint yet) is *bounded* to the most recent
  :data:`DEFAULT_INITIAL_HISTORY_LIMIT` messages, which is enough to close small
  gaps (e.g. a stored id 28 with 26 and 27 missing) without importing the whole
  archive. This is why ``MAX(message_id)`` from the ``messages`` table is *not*
  used as a checkpoint: it would hide exactly those gaps.
* Later scans read everything after the stored checkpoint in bounded pages
  (default 200), so a long offline period is not silently truncated. After that
  scan the most recent ``overlap_limit`` messages are re-examined to fill small
  holes *below* the checkpoint that ``MAX(message_id)`` cannot reveal; only
  missing rows are sent through the pipeline.
* The per-chat checkpoint lives in ``chat_sync_state`` and is advanced only
  after each page has been fully processed and flushed to SQLite. On any error
  the checkpoint is left at the last fully processed page, so no unprocessed
  message is ever skipped.
* Messages are persisted through the shared :class:`MessageWriter`, so the live
  handler and reconciliation never write concurrently; the existing
  ``(chat_id, message_id)`` deduplication makes overlapping work harmless.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Iterable, List, Optional

from .ingest import MessageWriter
from .models import build_incoming
from .storage import MessageStore

logger = logging.getLogger(__name__)

# Bounded size of the very first scan for a chat that has no checkpoint yet.
DEFAULT_INITIAL_HISTORY_LIMIT = 200
# How many messages are examined/stored between checkpoint commits.
DEFAULT_HISTORY_PAGE_SIZE = 200
# Recent messages re-examined on every restart even when a checkpoint exists.
# This closes small holes below the checkpoint that MAX(message_id) cannot see.
DEFAULT_OVERLAP_LIMIT = 200


@dataclass(frozen=True)
class ChatSyncResult:
    """Outcome of reconciling a single chat's history."""

    chat_id: int
    initial: bool
    examined: int
    submitted: int
    stored: int
    skipped: int
    checkpoint_before: Optional[int]
    checkpoint_after: Optional[int]
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


async def sync_history(
    client,
    chat_ids: Iterable[int],
    store: MessageStore,
    writer: MessageWriter,
    *,
    initial_limit: int = DEFAULT_INITIAL_HISTORY_LIMIT,
    page_size: int = DEFAULT_HISTORY_PAGE_SIZE,
    overlap_limit: int = DEFAULT_OVERLAP_LIMIT,
    clock: Callable[[], float] = time.time,
    entities_by_chat_id=None,
    topic_resolver=None,
) -> List[ChatSyncResult]:
    """Reconcile each configured chat and return per-chat results.

    ``client`` only needs an async ``iter_messages(entity, ...)`` method (the
    real :class:`telethon.TelegramClient` and the test fakes both provide it).
    ``entities_by_chat_id`` and ``topic_resolver`` are optional and enrich
    forum metadata using the same rules as the live handler.
    """
    ids = [int(chat_id) for chat_id in chat_ids]
    entities_by_chat_id = entities_by_chat_id or {}
    logger.info("History sync starting for %d chat(s).", len(ids))
    results: List[ChatSyncResult] = []
    for chat_id in ids:
        results.append(
            await _sync_one_chat(
                client,
                chat_id,
                store,
                writer,
                initial_limit=initial_limit,
                page_size=page_size,
                overlap_limit=overlap_limit,
                clock=clock,
                entities_by_chat_id=entities_by_chat_id,
                topic_resolver=topic_resolver,
            )
        )
    return results


async def _sync_one_chat(
    client,
    chat_id: int,
    store: MessageStore,
    writer: MessageWriter,
    *,
    initial_limit: int,
    page_size: int,
    overlap_limit: int,
    clock: Callable[[], float],
    entities_by_chat_id=None,
    topic_resolver=None,
) -> ChatSyncResult:
    checkpoint_before = store.get_checkpoint(chat_id)
    initial = checkpoint_before is None
    chat_entity = (entities_by_chat_id or {}).get(chat_id)

    errors_before = writer.errors
    saved_before = writer.saved
    examined = submitted = skipped = 0
    committed = checkpoint_before
    error: Optional[str] = None

    async def consume(messages, *, advance_checkpoint: bool) -> bool:
        """Persist pages oldest-first; return False when the sync must stop."""
        nonlocal examined, submitted, skipped, committed, error
        async for page in _chunks(messages, page_size):
            page_max = max(int(message.id) for message in page)

            batch = []
            for message in page:
                examined += 1
                if _already_stored(store, chat_id, message.id):
                    # Live delivery or a previous page may have won the race.
                    # It is already durable; do not run it through the pipeline
                    # again just to advance over it.
                    continue
                if getattr(message, "out", False):
                    skipped += 1
                    continue
                incoming = await build_incoming(
                    message,
                    received_at_utc=int(clock()),
                    chat_entity=chat_entity,
                    topic_resolver=topic_resolver,
                )
                if incoming.text is None:
                    skipped += 1
                    continue
                batch.append(incoming)

            # Goes through the same single-writer pipeline as live events, as a
            # single batched transaction per page.
            if batch:
                await writer.submit_batch(batch)
                submitted += len(batch)

            # Barrier: do not advance the checkpoint until the page has been
            # handed to SQLite. Persistence failures bump writer.errors and
            # abort the sync here.
            await writer.flush()
            if writer.errors > errors_before:
                error = "persistence errors during history sync"
                logger.error("History sync aborted before checkpoint advance")
                return False

            if advance_checkpoint:
                store.set_checkpoint(chat_id, page_max, int(clock()))
                committed = page_max
        return True

    try:
        if initial:
            # First scan is deliberately bounded to the most recent messages.
            await consume(
                _iter_initial(client, chat_id, initial_limit),
                advance_checkpoint=True,
            )
        else:
            # Telethon's documented reverse/min_id form returns messages strictly
            # newer than the checkpoint, oldest first. Keep reading pages until
            # the current state; each page is committed before the next one.
            main_ok = await consume(
                client.iter_messages(
                    chat_id, min_id=checkpoint_before, reverse=True
                ),
                advance_checkpoint=True,
            )
            if main_ok:
                # MAX(message_id) is not proof that the stored history is
                # complete. Re-read the recent window and persist only holes
                # below the current checkpoint. This never moves the checkpoint
                # backwards and duplicate live/delayed deliveries are harmless.
                await consume(
                    _iter_initial(client, chat_id, overlap_limit),
                    advance_checkpoint=False,
                )
    except Exception as exc:  # noqa: BLE001 - record, never crash the app
        error = type(exc).__name__
        logger.exception("History sync failed")

    result = ChatSyncResult(
        chat_id=chat_id,
        initial=initial,
        examined=examined,
        submitted=submitted,
        stored=writer.saved - saved_before,
        skipped=skipped,
        checkpoint_before=checkpoint_before,
        checkpoint_after=committed,
        error=error,
    )
    logger.info(
        "History sync initial=%s examined=%s submitted=%s stored=%s "
        "skipped=%s result=%s",
        initial,
        examined,
        submitted,
        result.stored,
        skipped,
        error or "ok",
    )
    return result


def _already_stored(store, chat_id: int, message_id: int) -> bool:
    """Best-effort durable-state check used to avoid repeated pipeline work."""
    fetch = getattr(store, "fetch", None)
    if not callable(fetch):
        return False
    return fetch(chat_id, int(message_id)) is not None


async def _iter_initial(client, chat_id: int, limit: int) -> AsyncIterator:
    """Yield the most recent ``limit`` messages oldest-first (bounded scan)."""
    recent = []
    async for message in client.iter_messages(chat_id, limit=limit):
        recent.append(message)
    for message in reversed(recent):
        yield message


async def _chunks(messages: AsyncIterator, size: int) -> AsyncIterator[List]:
    """Group an async iterator into lists of at most ``size`` items."""
    buffer: List = []
    async for item in messages:
        buffer.append(item)
        if len(buffer) >= size:
            yield buffer
            buffer = []
    if buffer:
        yield buffer
