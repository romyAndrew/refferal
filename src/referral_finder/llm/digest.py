"""Fixed-time Telegram digest for successful AI classification results.

Two Moscow-time slots are supported: 15:00 (covering 23:00–15:00) and 23:00
(covering 15:00–23:00). Period boundaries are half-open: start inclusive, end
exclusive, so adjacent slots never overlap or lose a message.

Digests are independent of urgent ``referral_request`` alerts. Activation time,
delivered slots, and delivered message ids are persisted in SQLite. A restart
cannot resend a delivered slot; a Bot API failure leaves undelivered items for
the next attempt without repeating already delivered parts.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Optional, Sequence, Tuple

from .notifications import (
    MOSCOW_TZ,
    AlertBotClient,
    chat_display_name,
    chat_link_from_metadata,
    escape_html,
    format_error_detail,
    format_message_time,
    html_link,
    message_link_from_metadata,
    send_html_message,
    truncate_quote,
)
from .routing import DIGEST_CATEGORIES

logger = logging.getLogger(__name__)

# The digest uses the shared routing allow-list: only referral-related
# ambiguous messages. Job offers, recruitment, park ads, company-person searches
# and payout questions are never included.

SLOT_HOURS: Tuple[int, ...] = (15, 23)
DEFAULT_DIGEST_MAX_CHARS = 4000
DEFAULT_DIGEST_POLL_INTERVAL = 60.0
DEFAULT_DIGEST_TITLE = "Referral Finder: сводка"
# Retained for compatibility with older callers/tests; scheduling no longer uses
# a free-running interval.
DEFAULT_DIGEST_INTERVAL_HOURS = 12.0
DIGEST_PREFIX = DEFAULT_DIGEST_TITLE + "\n"


@dataclass(frozen=True)
class DigestSlot:
    slot_id: str
    slot_end_utc: int
    period_start_utc: int
    period_end_utc: int


@dataclass(frozen=True)
class DigestItem:
    chat_id: int
    message_id: int
    category: str
    analyzed_at_utc: int
    date_utc: int
    text: Optional[str]
    message_url: Optional[str]
    topic_title: Optional[str]
    chat_title: Optional[str]
    chat_username: Optional[str]

    @classmethod
    def from_row(cls, row: dict) -> "DigestItem":
        return cls(
            chat_id=int(row["chat_id"]),
            message_id=int(row["message_id"]),
            category=row["category"],
            analyzed_at_utc=int(row["analyzed_at_utc"]),
            date_utc=int(row["date_utc"]),
            text=row.get("text"),
            message_url=row.get("message_url"),
            topic_title=row.get("topic_title"),
            chat_title=row.get("chat_title"),
            chat_username=row.get("chat_username"),
        )

    def key(self) -> Tuple[int, int, str]:
        return (self.chat_id, self.message_id, self.category)


@dataclass(frozen=True)
class DigestPart:
    text: str
    items: Tuple[DigestItem, ...]


@dataclass(frozen=True)
class DigestResult:
    """Outcome of one digest cycle (no message text or secrets)."""

    status: str
    messages: int = 0
    parts: int = 0
    error: Optional[str] = None
    slot_id: Optional[str] = None


def _slot_from_end(end_dt: datetime) -> DigestSlot:
    local = end_dt.astimezone(MOSCOW_TZ)
    if local.hour == 15:
        start = (local - timedelta(days=1)).replace(
            hour=23, minute=0, second=0, microsecond=0
        )
    elif local.hour == 23:
        start = local.replace(hour=15, minute=0, second=0, microsecond=0)
    else:  # pragma: no cover - internal misuse
        raise ValueError("unsupported digest slot hour")
    return DigestSlot(
        slot_id=local.isoformat(timespec="minutes"),
        slot_end_utc=int(local.timestamp()),
        period_start_utc=int(start.timestamp()),
        period_end_utc=int(local.timestamp()),
    )


def _slot_end_for(day, hour: int) -> datetime:
    return datetime(
        day.year, day.month, day.day, hour, 0, 0, tzinfo=MOSCOW_TZ
    )


def latest_due_slot(
    now_utc: int, after_utc: Optional[int] = None
) -> Optional[DigestSlot]:
    """Latest fixed Moscow-time slot whose end is <= now and > after_utc."""
    now_dt = datetime.fromtimestamp(int(now_utc), tz=timezone.utc).astimezone(
        MOSCOW_TZ
    )
    floor = (
        None
        if after_utc is None
        else int(after_utc)
    )
    candidates = []
    for offset in (-2, -1, 0):
        day = now_dt.date() + timedelta(days=offset)
        for hour in SLOT_HOURS:
            end = _slot_end_for(day, hour)
            end_utc = int(end.timestamp())
            if end_utc <= int(now_utc) and (
                floor is None or end_utc > floor
            ):
                candidates.append(_slot_from_end(end))
    if not candidates:
        return None
    return max(candidates, key=lambda slot: slot.slot_end_utc)


def next_slot_after(slot_end_utc: int) -> DigestSlot:
    end_dt = datetime.fromtimestamp(
        int(slot_end_utc), tz=timezone.utc
    ).astimezone(MOSCOW_TZ)
    if end_dt.hour == 15:
        next_dt = end_dt.replace(
            hour=23, minute=0, second=0, microsecond=0
        )
    else:
        next_dt = _slot_end_for(end_dt.date() + timedelta(days=1), 15)
    return _slot_from_end(next_dt)


def next_due_slot(now_utc: int) -> DigestSlot:
    """First fixed slot whose end is strictly after ``now_utc``."""
    now_dt = datetime.fromtimestamp(int(now_utc), tz=timezone.utc).astimezone(
        MOSCOW_TZ
    )
    candidates = []
    for offset in (0, 1, 2):
        day = now_dt.date() + timedelta(days=offset)
        for hour in SLOT_HOURS:
            end = _slot_end_for(day, hour)
            if int(end.timestamp()) > int(now_utc):
                candidates.append(_slot_from_end(end))
    return min(candidates, key=lambda slot: slot.slot_end_utc)


def format_period(lower_utc: int, upper_utc: int) -> str:
    start = datetime.fromtimestamp(
        int(lower_utc), tz=timezone.utc
    ).astimezone(MOSCOW_TZ)
    end = datetime.fromtimestamp(
        int(upper_utc), tz=timezone.utc
    ).astimezone(MOSCOW_TZ)
    return (
        f"{start:%d.%m.%Y %H:%M} – {end:%d.%m.%Y %H:%M} МСК"
    )


def _format_item(item: DigestItem) -> str:
    metadata = {
        "chat_title": item.chat_title,
        "chat_username": item.chat_username,
        "message_url": item.message_url,
    }
    chat_link = chat_link_from_metadata(
        item.chat_username, item.message_url
    )
    message_link = message_link_from_metadata(item.message_url)
    quote = escape_html(truncate_quote(item.text))
    lines = [
        f"<b>Категория:</b> <code>{escape_html(item.category)}</code>",
        f"<b>Чат:</b> {escape_html(chat_display_name(metadata))}",
        f"<b>Время:</b> {escape_html(format_message_time(item.date_utc))}",
        f"<b>Сообщение:</b> {html_link(message_link, 'открыть сообщение')}",
        f"<b>Ссылка на чат:</b> {html_link(chat_link, 'открыть чат')}",
        f"<blockquote>{quote}</blockquote>",
    ]
    return "\n".join(lines)


def _digest_prefix(
    title: str,
    lower_utc: Optional[int],
    upper_utc: Optional[int],
) -> str:
    prefix = f"<b>{escape_html(title)}</b>\n"
    if lower_utc is not None and upper_utc is not None:
        prefix += f"Период: {escape_html(format_period(lower_utc, upper_utc))}\n"
    return prefix + "\n"


def build_digest_parts(
    items: Sequence[DigestItem],
    max_chars: int = DEFAULT_DIGEST_MAX_CHARS,
    *,
    lower_utc: Optional[int] = None,
    upper_utc: Optional[int] = None,
    title: str = DEFAULT_DIGEST_TITLE,
) -> Tuple[DigestPart, ...]:
    """Split grouped entries into Telegram-safe parts without dropping items."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if not items:
        return ()

    normalized = []
    for item in items:
        if isinstance(item, DigestItem):
            normalized.append(item)
        else:
            chat_id, message_id, category = item
            normalized.append(
                DigestItem(
                    chat_id=int(chat_id),
                    message_id=int(message_id),
                    category=str(category),
                    analyzed_at_utc=0,
                    date_utc=0,
                    text=None,
                    message_url=None,
                    topic_title=None,
                    chat_title=None,
                    chat_username=None,
                )
            )

    ordered = sorted(
        normalized,
        key=lambda item: (
            item.category,
            item.date_utc,
            item.chat_id,
            item.message_id,
        ),
    )
    prefix = _digest_prefix(title, lower_utc, upper_utc)

    parts = []
    lines = []
    part_items = []
    current_len = len(prefix)
    current_category = None
    categories_in_part = set()

    def flush() -> None:
        nonlocal lines, part_items, current_len, current_category
        if lines:
            parts.append(DigestPart(prefix + "".join(lines), tuple(part_items)))
            lines = []
            part_items = []
            current_len = len(prefix)
            current_category = None
            categories_in_part.clear()

    for item in ordered:
        category_header = ""
        if item.category != current_category or item.category not in categories_in_part:
            category_header = (
                f"<b>{escape_html(item.category)}</b>\n"
            )
        block = _format_item(item) + "\n\n"
        addition = category_header + block

        if lines and current_len + len(addition) > max_chars:
            flush()
            category_header = f"<b>{escape_html(item.category)}</b>\n"
            addition = category_header + block

        if not lines and current_len + len(addition) > max_chars:
            # Very small configured limits: keep every item represented rather
            # than dropping it. Normal Telegram limits never hit this branch.
            allowed = max(0, max_chars - current_len - len(category_header))
            addition = category_header + block[:allowed]

        lines.append(addition)
        part_items.append(item)
        current_len += len(addition)
        current_category = item.category
        categories_in_part.add(item.category)

    flush()
    return tuple(parts)


class AlertDigestWorker:
    """Single-task fixed-slot digest sender with durable delivery tracking."""

    def __init__(
        self,
        store,
        client: AlertBotClient,
        *,
        max_chars: int = DEFAULT_DIGEST_MAX_CHARS,
        poll_interval: float = DEFAULT_DIGEST_POLL_INTERVAL,
        clock: Optional[Callable[[], int]] = None,
        wait: Optional[Callable[[], Awaitable[None]]] = None,
        title: str = DEFAULT_DIGEST_TITLE,
        test_chats=None,
        interval_hours: Optional[float] = None,
    ):
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        if interval_hours is not None and interval_hours <= 0:
            raise ValueError("interval_hours must be positive")

        self._store = store
        self._client = client
        self._max_chars = int(max_chars)
        self._poll_interval = float(poll_interval)
        self._clock = clock or (lambda: int(time.time()))
        self._wait = wait or self._default_wait
        self._title = title
        # The owner's own test chats never appear in the digest.
        self._test_chats = test_chats
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

        # Diagnostics (no secrets, no message text).
        self.sent_digests = 0
        self.sent_parts = 0
        self.last_error: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def _ensure_activation(self) -> dict:
        now = int(self._clock())
        state = self._store.get_alert_digest_state()
        if state is not None:
            return state
        slot = latest_due_slot(now)
        if slot is None:
            next_due = next_due_slot(now).slot_end_utc
        else:
            next_due = next_slot_after(slot.slot_end_utc).slot_end_utc
        return self._store.ensure_alert_digest_state(now, next_due)

    async def start(self) -> None:
        """Activate once (if needed) and start the periodic task."""
        if self._task is not None and not self._task.done():
            return
        self._ensure_activation()
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(
            self._run(), name="alert-digest-worker"
        )

    async def stop(self) -> None:
        """Stop after the in-flight send; safe to call twice."""
        task = self._task
        if task is None:
            return
        self._stop.set()
        try:
            await task
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Alert digest worker stopped unexpectedly")
        finally:
            self._task = None

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                self.last_error = "cycle_failed"
                logger.exception("Alert digest cycle failed")
            await self._wait_once()

    async def run_once(self) -> DigestResult:
        """Run at most one due fixed slot (safe to call directly in tests)."""
        now = int(self._clock())
        state = self._ensure_activation()

        after = (
            state["last_slot_end_utc"]
            if state["last_slot_end_utc"] is not None
            else state["activated_at_utc"]
        )
        failed = self._store.get_failed_alert_digest_slot(after, now)
        if failed is not None:
            # Retry the exact failed slot before a newer due slot. Otherwise the
            # failure would be orphaned when the clock moves past it.
            slot = DigestSlot(
                slot_id=failed["slot_id"],
                slot_end_utc=failed["slot_end_utc"],
                period_start_utc=failed["period_start_utc"],
                period_end_utc=failed["period_end_utc"],
            )
        else:
            slot = latest_due_slot(now, after_utc=after)
        if slot is None:
            return DigestResult("not_due")

        lower = int(state["activated_at_utc"])
        last_slot_end = state["last_slot_end_utc"]
        if last_slot_end is not None:
            # Catch up messages from missed slots since the last delivered one.
            lower = max(lower, int(last_slot_end))
        elif state["last_sent_at_utc"] is not None:
            # Migrated interval state: keep any undelivered backlog since
            # activation; already delivered ids are excluded by their own rows.
            lower = int(state["activated_at_utc"])
        else:
            # First digest: never include analyses from before activation, and
            # otherwise use the selected slot's exact half-open period.
            lower = max(lower, slot.period_start_utc)
        pending = self._store.fetch_alert_digest_pending(
            lower, slot.period_end_utc, DIGEST_CATEGORIES
        )
        if self._test_chats:
            pending = [
                row for row in pending
                if not self._test_chats.matches(row.get("chat_id"), row.get("chat_title"))
            ]
        followup = next_slot_after(slot.slot_end_utc)

        if not pending:
            self._store.mark_alert_digest_slot(
                slot.slot_id,
                slot.slot_end_utc,
                slot.period_start_utc,
                slot.period_end_utc,
                status="empty",
                next_due_at_utc=followup.slot_end_utc,
                sent_at_utc=None,
                now_utc=now,
            )
            return DigestResult("empty", slot_id=slot.slot_id)

        items = [DigestItem.from_row(row) for row in pending]
        parts = build_digest_parts(
            items,
            self._max_chars,
            lower_utc=lower,
            upper_utc=slot.period_end_utc,
            title=self._title,
        )
        sent_messages = 0
        sent_parts = 0

        for part in parts:
            try:
                await send_html_message(self._client, part.text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                safe = getattr(self._client, "safe_error_detail", None)
                error = safe(exc) if callable(safe) else format_error_detail(exc)
                self.last_error = error
                try:
                    self._store.mark_alert_digest_error(
                        error,
                        now,
                        slot_id=slot.slot_id,
                        slot_end_utc=slot.slot_end_utc,
                        period_start_utc=slot.period_start_utc,
                        period_end_utc=slot.period_end_utc,
                    )
                except Exception:
                    logger.exception("Failed to store alert digest failure")
                logger.warning(
                    "Alert digest delivery failed (%s); will retry.", error
                )
                return DigestResult(
                    "failed",
                    messages=sent_messages,
                    parts=sent_parts,
                    error=error,
                    slot_id=slot.slot_id,
                )

            self._store.mark_alert_digest_items_sent(
                [item.key() for item in part.items], now
            )
            sent_messages += len(part.items)
            sent_parts += 1

        self._store.mark_alert_digest_slot(
            slot.slot_id,
            slot.slot_end_utc,
            slot.period_start_utc,
            slot.period_end_utc,
            status="sent",
            next_due_at_utc=followup.slot_end_utc,
            sent_at_utc=now,
            now_utc=now,
        )
        self.sent_digests += 1
        self.sent_parts += sent_parts
        self.last_error = None
        return DigestResult(
            "sent",
            messages=sent_messages,
            parts=sent_parts,
            slot_id=slot.slot_id,
        )

    async def _wait_once(self) -> None:
        await self._wait()

    async def _default_wait(self) -> None:
        if self._stop.is_set():
            return
        try:
            await asyncio.wait_for(
                self._stop.wait(), timeout=self._poll_interval
            )
        except asyncio.TimeoutError:
            return
