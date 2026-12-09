"""AI analysis results, prefilter decisions, bootstrap state, steady selection and the API budget."""

from __future__ import annotations

import time
from typing import Callable, Iterable, Optional, Tuple

from .common import (
    DEFAULT_MAX_ATTEMPTS,
    _INT64_MIN,
    _MARK_NOTIFICATION_PENDING,
)


def _chat_filter_sql(column: str, chat_ids) -> Tuple[str, tuple]:
    """Build a parameterised ``AND <column> IN (...)`` fragment.

    ``chat_ids=None`` means no filter (manual backfill/report behavior). An
    explicitly empty collection means "no chats" and must match no rows.
    """
    if chat_ids is None:
        return "", ()
    ids = tuple(dict.fromkeys(int(chat_id) for chat_id in chat_ids))
    if not ids:
        return "  AND 1 = 0", ()
    placeholders = ",".join("?" for _ in ids)
    return f"  AND {column} IN ({placeholders})", ids

_INSERT_PREFILTER = """
INSERT INTO message_prefilter (
    chat_id, message_id, prefilter_version, matched, matched_rules, checked_at_utc
)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(chat_id, message_id, prefilter_version) DO NOTHING
"""

_SELECT_PREFILTER = """
SELECT prefilter_version, matched, matched_rules, checked_at_utc
FROM message_prefilter
WHERE chat_id = ? AND message_id = ? AND prefilter_version = ?
"""

_INSERT_AI = """
INSERT INTO message_ai_analysis (
    chat_id, message_id, provider, model, prompt_version, prompt_hash,
    status, relevant, category, confidence, explanation, error, analyzed_at_utc
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(chat_id, message_id, provider, model, prompt_version) DO NOTHING
"""

# Upsert used by the analysis service: records an attempt (attempts+1 on retry)
# and updates the outcome, but never overwrites an already-successful row. This
# keeps a successful classification idempotent while allowing a temporary
# failure to be retried (bounded by DEFAULT_MAX_ATTEMPTS in the selection query).
_AI_UPSERT = """
INSERT INTO message_ai_analysis (
    chat_id, message_id, provider, model, prompt_version, prompt_hash,
    status, relevant, category, confidence, explanation, error, analyzed_at_utc,
    attempts
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
ON CONFLICT(chat_id, message_id, provider, model, prompt_version) DO UPDATE SET
    status = excluded.status,
    relevant = excluded.relevant,
    category = excluded.category,
    confidence = excluded.confidence,
    explanation = excluded.explanation,
    error = excluded.error,
    analyzed_at_utc = excluded.analyzed_at_utc,
    attempts = message_ai_analysis.attempts + 1
WHERE message_ai_analysis.status != 'ok'
"""

_SELECT_AI = """
SELECT status, relevant, category, confidence, explanation, error,
       prompt_hash, analyzed_at_utc, attempts
FROM message_ai_analysis
WHERE chat_id = ? AND message_id = ? AND provider = ? AND model = ?
  AND prompt_version = ?
"""

_SELECT_AI_UNPROCESSED = """
SELECT m.chat_id, m.message_id, m.text
FROM messages m
LEFT JOIN message_ai_analysis a
    ON a.chat_id = m.chat_id
   AND a.message_id = m.message_id
   AND a.provider = ?
   AND a.model = ?
   AND a.prompt_version = ?
LEFT JOIN message_prefilter p
    ON p.chat_id = m.chat_id
   AND p.message_id = m.message_id
   AND p.prefilter_version = ?
WHERE m.text IS NOT NULL
  AND (a.chat_id IS NULL OR (a.status != 'ok' AND a.attempts < ?))
  AND (p.chat_id IS NULL OR p.matched = 1)
{chat_filter}
  AND (m.chat_id, m.message_id) > (?, ?)
ORDER BY m.chat_id, m.message_id
LIMIT ?
"""

_COUNT_AI_UNPROCESSED = """
SELECT COUNT(*)
FROM messages m
LEFT JOIN message_ai_analysis a
    ON a.chat_id = m.chat_id
   AND a.message_id = m.message_id
   AND a.provider = ?
   AND a.model = ?
   AND a.prompt_version = ?
LEFT JOIN message_prefilter p
    ON p.chat_id = m.chat_id
   AND p.message_id = m.message_id
   AND p.prefilter_version = ?
WHERE m.text IS NOT NULL
  AND (a.chat_id IS NULL OR (a.status != 'ok' AND a.attempts < ?))
  AND (p.chat_id IS NULL OR p.matched = 1)
{chat_filter}
"""

# Atomic reserve: the INSERT seeds a new day at 1; the DO UPDATE only fires while
# used < limit. ``rowcount`` is 0 when the limit is exhausted (no row changed),
# which the caller interprets as "denied".
_RESERVE_API_REQUEST = """
INSERT INTO api_request_budget (day_utc, used, updated_at_utc)
VALUES (?, 1, ?)
ON CONFLICT(day_utc) DO UPDATE SET
    used = used + 1,
    updated_at_utc = excluded.updated_at_utc
WHERE used < ?
"""

_SELECT_API_USED = "SELECT used FROM api_request_budget WHERE day_utc = ?"

_INSERT_BOOTSTRAP_STATE = """
INSERT INTO ai_bootstrap_state (
    chat_id, status, available_count, selected_count, steady_after_message_id,
    created_at_utc, updated_at_utc
)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(chat_id) DO NOTHING
"""

_SELECT_BOOTSTRAP_STATE = """
SELECT chat_id, status, available_count, selected_count,
       steady_after_message_id, created_at_utc, updated_at_utc
FROM ai_bootstrap_state
WHERE chat_id = ?
"""

_SELECT_BOOTSTRAP_CHAT_IDS = "SELECT chat_id FROM ai_bootstrap_state ORDER BY chat_id"

_UPDATE_BOOTSTRAP_STATUS = (
    "UPDATE ai_bootstrap_state SET status = ?, updated_at_utc = ? WHERE chat_id = ?"
)

# COALESCE keeps the watermark a number (0) for an empty chat; a NULL would make
# ``message_id > NULL`` false and silently drop every future message.
_SELECT_MAX_MESSAGE_ID = "SELECT COALESCE(MAX(message_id), 0) FROM messages WHERE chat_id = ?"

_COUNT_TEXT_MESSAGES = (
    "SELECT COUNT(*) FROM messages WHERE chat_id = ? AND text IS NOT NULL"
)

_SELECT_LAST_TEXT_MESSAGES = """
SELECT message_id FROM messages
WHERE chat_id = ? AND text IS NOT NULL
ORDER BY message_id DESC
LIMIT ?
"""

_INSERT_BOOTSTRAP_ITEM = """
INSERT INTO ai_bootstrap_item (chat_id, message_id, added_at_utc)
VALUES (?, ?, ?)
ON CONFLICT(chat_id, message_id) DO NOTHING
"""

# Live-only startup: fix a boundary without selecting any bootstrap items. The
# insert is a no-op when state already exists, so a restart never moves the
# boundary forward over messages stored while the application was offline.
_INSERT_STEADY_BOUNDARY = """
INSERT INTO ai_bootstrap_state (
    chat_id, status, available_count, selected_count, steady_after_message_id,
    created_at_utc, updated_at_utc
)
VALUES (?, 'done', ?, 0, ?, ?, ?)
ON CONFLICT(chat_id) DO NOTHING
"""

# Bootstrap selection: the fixed snapshot items, no prefilter join (bootstrap
# bypasses prefilter); AI success/attempts still bound repeats.
_SELECT_AI_BOOTSTRAP = """
SELECT m.chat_id, m.message_id, m.text
FROM ai_bootstrap_item b
JOIN messages m
    ON m.chat_id = b.chat_id AND m.message_id = b.message_id
LEFT JOIN message_ai_analysis a
    ON a.chat_id = m.chat_id
   AND a.message_id = m.message_id
   AND a.provider = ?
   AND a.model = ?
   AND a.prompt_version = ?
WHERE m.text IS NOT NULL
  AND (a.chat_id IS NULL OR (a.status != 'ok' AND a.attempts < ?))
{chat_filter}
  AND (m.chat_id, m.message_id) > (?, ?)
ORDER BY m.chat_id, m.message_id
LIMIT ?
"""

_COUNT_AI_BOOTSTRAP = """
SELECT COUNT(*)
FROM ai_bootstrap_item b
JOIN messages m
    ON m.chat_id = b.chat_id AND m.message_id = b.message_id
LEFT JOIN message_ai_analysis a
    ON a.chat_id = m.chat_id
   AND a.message_id = m.message_id
   AND a.provider = ?
   AND a.model = ?
   AND a.prompt_version = ?
WHERE m.text IS NOT NULL
  AND (a.chat_id IS NULL OR (a.status != 'ok' AND a.attempts < ?))
{chat_filter}
"""

# Steady selection: only messages strictly newer than the per-chat high-water
# mark. Old history (including beyond the bootstrap window) is never selected.
#
# Performance: the steady worker polls every few seconds, and the pending set is
# an anti-join over every steady message. To keep a poll cheap on a large
# database the scan is driven by the table's rowid (``NOT INDEXED`` + ``rowid >
# ?``) starting at an in-memory *floor*: every row at or below the floor is
# known to be terminal (analysed, rejected by the prefilter, exhausted, without
# text or outside the steady window). SQLite assigns increasing rowids on
# insert, so a message stored later — even one with a lower Telegram message id
# from history reconciliation — always lands above the floor. The floor is kept
# per process and per selection identity and is reset to a full scan
# periodically (see ``_STEADY_FULL_RESCAN_SECONDS``), so the selected set is
# identical to a full scan; only the work per poll shrinks.
_STEADY_PENDING_FROM = """
FROM messages AS m NOT INDEXED
JOIN ai_bootstrap_state s
    ON s.chat_id = m.chat_id
LEFT JOIN message_ai_analysis a
    ON a.chat_id = m.chat_id
   AND a.message_id = m.message_id
   AND a.provider = ?
   AND a.model = ?
   AND a.prompt_version = ?
LEFT JOIN message_prefilter p
    ON p.chat_id = m.chat_id
   AND p.message_id = m.message_id
   AND p.prefilter_version = ?
WHERE m.rowid > ?
  AND m.text IS NOT NULL
  AND m.message_id > s.steady_after_message_id
  AND (a.chat_id IS NULL OR (a.status != 'ok' AND a.attempts < ?))
  AND (p.chat_id IS NULL OR p.matched = 1)
{chat_filter}
"""

_SELECT_AI_UNPROCESSED_STEADY = (
    "SELECT m.chat_id, m.message_id, m.text"
    + _STEADY_PENDING_FROM
    + """  AND (m.chat_id, m.message_id) > (?, ?)
ORDER BY m.chat_id, m.message_id
LIMIT ?
"""
)

_COUNT_AI_UNPROCESSED_STEADY = "SELECT COUNT(*)" + _STEADY_PENDING_FROM

_MIN_PENDING_STEADY_ROWID = "SELECT MIN(m.rowid)" + _STEADY_PENDING_FROM

# A full rescan from rowid 0 at least this often (seconds). It bounds the impact
# of anything that could invalidate the floor (for example an external VACUUM,
# which may renumber rowids) to one rescan interval.
_STEADY_FULL_RESCAN_SECONDS = 3600.0

# Read-only projection used by the report: one row per fixed bootstrap item with
# the current analysis-version status/category/attempts (NULL when not analysed).
_SELECT_BOOTSTRAP_ANALYSIS = """
SELECT b.chat_id, a.status, a.category, a.attempts
FROM ai_bootstrap_item b
LEFT JOIN message_ai_analysis a
    ON a.chat_id = b.chat_id
   AND a.message_id = b.message_id
   AND a.provider = ?
   AND a.model = ?
   AND a.prompt_version = ?
ORDER BY b.chat_id, b.message_id
"""


class AiMixin:
    """AI analysis results, prefilter decisions, bootstrap state, steady selection and the API budget.

    Mixed into :class:`MessageStore`; uses its ``self._conn``.
    """

    # --- AI (LLM) analysis results ----------------------------------------

    def save_ai_analysis(self, rows) -> int:
        """Persist AI-analysis rows, idempotent per (message, model, prompt).

        Each row is ``(chat_id, message_id, provider, model, prompt_version,
        prompt_hash, status, relevant, category, confidence, explanation, error,
        analyzed_at_utc)`` (see :func:`referral_finder.llm.schema.ai_analysis_row`).
        Returns the number of new rows written; an existing
        ``(chat_id, message_id, provider, model, prompt_version)`` row is left
        unchanged.
        """
        rows = list(rows)
        if not rows:
            return 0
        before = self._conn.total_changes
        self._conn.executemany(_INSERT_AI, rows)
        self._conn.commit()
        return int(self._conn.total_changes - before)

    def upsert_ai_analysis(self, rows, *, pending_notification=None) -> int:
        """Record analysis attempts and outcomes; keep a success idempotent.

        Each row has the same shape as :meth:`save_ai_analysis`. On conflict the
        row is updated and its ``attempts`` counter is incremented, **unless** an
        existing row is already successful (``status='ok'``), which is never
        overwritten. Returns the number of inserted or updated rows.

        ``pending_notification`` is an optional
        ``(chat_id, message_id, category, created_at_utc)`` tuple. It is inserted
        in the same transaction as the AI row, so a crash cannot leave a saved
        ``referral_request`` without a durable pending-notification marker. An
        existing ``sent``/``failed``/``pending`` notification row is never
        overwritten.
        """
        rows = list(rows)
        if not rows:
            return 0
        before = self._conn.total_changes
        self._conn.executemany(_AI_UPSERT, rows)
        ai_changes = int(self._conn.total_changes - before)
        if pending_notification is not None:
            chat_id, message_id, category, created_at_utc = pending_notification
            self._conn.execute(
                _MARK_NOTIFICATION_PENDING,
                (
                    int(chat_id),
                    int(message_id),
                    str(category),
                    int(created_at_utc),
                    int(created_at_utc),
                ),
            )
        self._conn.commit()
        return ai_changes

    def get_ai_analysis(
        self, chat_id, message_id, provider, model, prompt_version
    ) -> Optional[dict]:
        """Return a stored AI-analysis dict, or ``None``."""
        row = self._conn.execute(
            _SELECT_AI,
            (
                int(chat_id),
                int(message_id),
                str(provider),
                str(model),
                str(prompt_version),
            ),
        ).fetchone()
        if row is None:
            return None
        return {
            "status": row[0],
            "relevant": None if row[1] is None else bool(row[1]),
            "category": row[2],
            "confidence": None if row[3] is None else float(row[3]),
            "explanation": row[4],
            "error": row[5],
            "prompt_hash": row[6],
            "analyzed_at_utc": int(row[7]),
            "attempts": int(row[8]),
        }

    # --- bootstrap state (first-seen chats) --------------------------------

    def snapshot_bootstrap(
        self, chat_ids: Iterable[int], limit: int = 200, clock: Optional[Callable[[], float]] = None
    ) -> list:
        """Fix the initial snapshot for chats that have no bootstrap state yet.

        For each chat, records the per-chat ``steady_after_message_id`` (the
        maximum id of every message already stored) and stores the most recent
        up-to-``limit`` text messages as fixed bootstrap items. Idempotent: a
        chat that already has state is left untouched, so a restart never
        re-picks a different snapshot. Chats without messages still get a state
        row with zero counts.

        Returns a list of summary dicts (one per chat).
        """
        now = int((clock or time.time)())
        summaries = []
        for chat_id in chat_ids:
            chat_id = int(chat_id)
            existing = self._conn.execute(_SELECT_BOOTSTRAP_STATE, (chat_id,)).fetchone()
            if existing is not None:
                summaries.append(self._bootstrap_state_dict(existing, created=False))
                continue

            available = int(
                self._conn.execute(_COUNT_TEXT_MESSAGES, (chat_id,)).fetchone()[0]
            )
            steady_after = int(
                self._conn.execute(_SELECT_MAX_MESSAGE_ID, (chat_id,)).fetchone()[0]
            )
            message_ids = [
                int(row[0])
                for row in self._conn.execute(
                    _SELECT_LAST_TEXT_MESSAGES, (chat_id, int(limit))
                ).fetchall()
            ]
            self._conn.execute(
                _INSERT_BOOTSTRAP_STATE,
                (chat_id, "pending", available, len(message_ids), steady_after, now, now),
            )
            self._conn.executemany(
                _INSERT_BOOTSTRAP_ITEM,
                [(chat_id, message_id, now) for message_id in message_ids],
            )
            self._conn.commit()
            summaries.append(
                {
                    "chat_id": chat_id,
                    "status": "pending",
                    "available_count": available,
                    "selected_count": len(message_ids),
                    "steady_after_message_id": steady_after,
                    "created_at_utc": now,
                    "updated_at_utc": now,
                    "created": True,
                }
            )
        return summaries

    def initialize_steady_boundary(
        self, chat_ids: Iterable[int], clock: Optional[Callable[[], float]] = None
    ) -> list:
        """Fix a per-chat monitoring boundary without creating bootstrap items.

        Used by live-only startup (``LLM_BOOTSTRAP_ENABLED=false``): every
        message already stored up to the current maximum id is treated as old
        history and is never sent to the provider. The insert is idempotent, so a
        restart keeps the original boundary and messages stored while offline
        (which have higher ids) remain eligible for steady analysis.

        Returns a list of summary dicts (one per chat).
        """
        now = int((clock or time.time)())
        summaries = []
        for chat_id in chat_ids:
            chat_id = int(chat_id)
            existing = self._conn.execute(
                _SELECT_BOOTSTRAP_STATE, (chat_id,)
            ).fetchone()
            if existing is not None:
                summaries.append(
                    self._bootstrap_state_dict(existing, created=False)
                )
                continue

            available = int(
                self._conn.execute(_COUNT_TEXT_MESSAGES, (chat_id,)).fetchone()[0]
            )
            boundary = int(
                self._conn.execute(_SELECT_MAX_MESSAGE_ID, (chat_id,)).fetchone()[0]
            )
            self._conn.execute(
                _INSERT_STEADY_BOUNDARY,
                (chat_id, available, boundary, now, now),
            )
            self._conn.commit()
            summaries.append(
                {
                    "chat_id": chat_id,
                    "status": "done",
                    "available_count": available,
                    "selected_count": 0,
                    "steady_after_message_id": boundary,
                    "created_at_utc": now,
                    "updated_at_utc": now,
                    "created": True,
                }
            )
        return summaries

    @staticmethod
    def _bootstrap_state_dict(row, *, created: bool = False) -> dict:
        return {
            "chat_id": int(row[0]),
            "status": row[1],
            "available_count": int(row[2]),
            "selected_count": int(row[3]),
            "steady_after_message_id": int(row[4]),
            "created_at_utc": int(row[5]),
            "updated_at_utc": int(row[6]),
            "created": created,
        }

    def get_bootstrap_state(self, chat_id: int) -> Optional[dict]:
        """Return the bootstrap state for ``chat_id``, or ``None``."""
        row = self._conn.execute(
            _SELECT_BOOTSTRAP_STATE, (int(chat_id),)
        ).fetchone()
        if row is None:
            return None
        return self._bootstrap_state_dict(row, created=False)

    def bootstrap_chat_ids(self) -> list:
        """Return chat ids that already have a bootstrap state."""
        return [int(row[0]) for row in self._conn.execute(_SELECT_BOOTSTRAP_CHAT_IDS)]

    def set_bootstrap_status(
        self, chat_id: int, status: str, clock: Optional[Callable[[], float]] = None
    ) -> None:
        """Update the bootstrap status for ``chat_id`` (pending/running/done)."""
        now = int((clock or time.time)())
        self._conn.execute(_UPDATE_BOOTSTRAP_STATUS, (str(status), now, int(chat_id)))
        self._conn.commit()

    def iter_ai_bootstrap(
        self,
        provider,
        model,
        prompt_version,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        batch_size: int = 500,
        chat_ids=None,
    ):
        """Yield batches of fixed bootstrap ``(chat_id, message_id, text)``.

        No prefilter join: the bootstrap set bypasses prefilter by design. A
        successful AI result is skipped; failures are retried up to
        ``max_attempts``. Keyset-paginated by ``(chat_id, message_id)``.
        ``chat_ids`` restricts the selection to the configured chats; ``None``
        keeps the unrestricted behavior used by diagnostics/tests.
        """
        filter_sql, filter_params = _chat_filter_sql("b.chat_id", chat_ids)
        sql = _SELECT_AI_BOOTSTRAP.format(chat_filter=filter_sql)
        last_chat = _INT64_MIN
        last_message = _INT64_MIN
        while True:
            rows = self._conn.execute(
                sql,
                (
                    str(provider),
                    str(model),
                    str(prompt_version),
                    int(max_attempts),
                    *filter_params,
                    last_chat,
                    last_message,
                    int(batch_size),
                ),
            ).fetchall()
            if not rows:
                return
            yield [(int(r[0]), int(r[1]), r[2]) for r in rows]
            last_chat = int(rows[-1][0])
            last_message = int(rows[-1][1])
            if len(rows) < batch_size:
                return

    def count_ai_bootstrap(
        self,
        provider,
        model,
        prompt_version,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        chat_ids=None,
    ) -> int:
        """Number of bootstrap items still needing analysis for this version."""
        filter_sql, filter_params = _chat_filter_sql("b.chat_id", chat_ids)
        return int(
            self._conn.execute(
                _COUNT_AI_BOOTSTRAP.format(chat_filter=filter_sql),
                (
                    str(provider),
                    str(model),
                    str(prompt_version),
                    int(max_attempts),
                    *filter_params,
                ),
            ).fetchone()[0]
        )

    def bootstrap_analysis_rows(self, provider, model, prompt_version) -> list:
        """Read-only rows ``(chat_id, status, category, attempts)`` per item.

        One row per fixed bootstrap item for the given analysis version; a
        missing AI row yields ``status=None`` (and ``attempts=None``). Derived
        directly from the stored tables, so the report never keeps its own
        counters. No message text or identifiers are returned.
        """
        return [
            (int(row[0]), row[1], row[2], None if row[3] is None else int(row[3]))
            for row in self._conn.execute(
                _SELECT_BOOTSTRAP_ANALYSIS,
                (str(provider), str(model), str(prompt_version)),
            ).fetchall()
        ]

    # --- daily API request budget ------------------------------------------

    def reserve_api_request(
        self, day_utc: str, limit: int, updated_at_utc: int
    ) -> bool:
        """Atomically reserve one outgoing HTTP request for ``day_utc``.

        Returns ``True`` when the request is allowed (and ``used`` was
        incremented), ``False`` when the daily limit is already reached. The
        single upsert is atomic, so concurrent callers/connections cannot jointly
        exceed ``limit``.
        """
        if int(limit) < 1:
            raise ValueError("limit must be at least 1")
        cursor = self._conn.execute(
            _RESERVE_API_REQUEST, (str(day_utc), int(updated_at_utc), int(limit))
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def api_requests_used(self, day_utc: str) -> int:
        """Number of requests already consumed for ``day_utc`` (0 if unseen)."""
        row = self._conn.execute(_SELECT_API_USED, (str(day_utc),)).fetchone()
        return int(row[0]) if row is not None else 0

    def save_prefilter_results(self, rows) -> int:
        """Persist prefilter decisions (idempotent per prefilter version).

        Each row is ``(chat_id, message_id, prefilter_version, matched,
        matched_rules_json, checked_at_utc)``. Returns the number of new rows.
        An existing ``(chat_id, message_id, prefilter_version)`` row is kept, so
        a decision is stable for a version; bumping the version re-checks.
        """
        rows = list(rows)
        if not rows:
            return 0
        before = self._conn.total_changes
        self._conn.executemany(_INSERT_PREFILTER, rows)
        self._conn.commit()
        return int(self._conn.total_changes - before)

    def get_prefilter_result(
        self, chat_id, message_id, prefilter_version
    ) -> Optional[dict]:
        """Return a stored prefilter decision, or ``None``."""
        row = self._conn.execute(
            _SELECT_PREFILTER,
            (int(chat_id), int(message_id), str(prefilter_version)),
        ).fetchone()
        if row is None:
            return None
        return {
            "prefilter_version": row[0],
            "matched": bool(row[1]),
            "matched_rules": row[2],
            "checked_at_utc": int(row[3]),
        }

    def count_ai_unprocessed(
        self,
        provider,
        model,
        prompt_version,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        prefilter_version: str = "",
        steady_only: bool = False,
        chat_ids=None,
    ) -> int:
        """Number of messages still needing AI analysis for this version.

        A message counts when it has no AI row yet, or a failed row whose
        ``attempts`` is still below ``max_attempts`` (temporary errors stay
        retryable; successful rows never count). Messages recorded as rejected
        by the given ``prefilter_version`` never count. When
        ``prefilter_version`` is empty no prefilter filtering is applied.

        With ``steady_only=True`` only messages strictly newer than each chat's
        bootstrap high-water mark are counted (no old history, no bootstrap
        snapshot); chats without a bootstrap state are excluded entirely.
        ``chat_ids`` optionally restricts the count to the configured chats.
        """
        filter_sql, filter_params = _chat_filter_sql("m.chat_id", chat_ids)
        if steady_only:
            return int(
                self._conn.execute(
                    _COUNT_AI_UNPROCESSED_STEADY.format(chat_filter=filter_sql),
                    (
                        str(provider),
                        str(model),
                        str(prompt_version),
                        str(prefilter_version),
                        -1,  # full scan: rowids start at 1
                        int(max_attempts),
                        *filter_params,
                    ),
                ).fetchone()[0]
            )
        return int(
            self._conn.execute(
                _COUNT_AI_UNPROCESSED.format(chat_filter=filter_sql),
                (
                    str(provider),
                    str(model),
                    str(prompt_version),
                    str(prefilter_version),
                    int(max_attempts),
                    *filter_params,
                ),
            ).fetchone()[0]
        )

    def iter_ai_unprocessed(
        self,
        provider,
        model,
        prompt_version,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        batch_size: int = 500,
        prefilter_version: str = "",
        steady_only: bool = False,
        chat_ids=None,
    ):
        """Yield batches of ``(chat_id, message_id, text)`` needing AI analysis.

        Successful rows are skipped; failed rows are retried until their
        ``attempts`` reach ``max_attempts``. Messages recorded as rejected by the
        given ``prefilter_version`` are skipped so they cannot repeatedly occupy
        a batch. Keyset-paginated by ``(chat_id, message_id)``.

        With ``steady_only=True`` only messages strictly newer than each chat's
        bootstrap high-water mark are yielded, so historical messages (including
        those beyond the bootstrap snapshot) can never enter the steady stream.
        ``chat_ids`` optionally restricts selection to the configured chats.
        """
        select = (_SELECT_AI_UNPROCESSED_STEADY if steady_only else _SELECT_AI_UNPROCESSED)
        filter_sql, filter_params = _chat_filter_sql("m.chat_id", chat_ids)
        select = select.format(chat_filter=filter_sql)
        join_params = (str(provider), str(model), str(prompt_version), str(prefilter_version))
        if steady_only:
            floor = self._steady_floor(
                join_params, int(max_attempts), filter_sql, filter_params
            )
            where_params = (floor, int(max_attempts), *filter_params)
        else:
            where_params = (int(max_attempts), *filter_params)
        last_chat = _INT64_MIN
        last_message = _INT64_MIN
        while True:
            rows = self._conn.execute(
                select,
                (
                    *join_params,
                    *where_params,
                    last_chat,
                    last_message,
                    int(batch_size),
                ),
            ).fetchall()
            if not rows:
                return
            yield [(int(r[0]), int(r[1]), r[2]) for r in rows]
            last_chat = int(rows[-1][0])
            last_message = int(rows[-1][1])
            if len(rows) < batch_size:
                return

    def _steady_floor(self, join_params, max_attempts, filter_sql, filter_params) -> int:
        """Advance and return the rowid floor for one steady selection identity.

        Everything at or below the returned rowid is terminal for this identity
        (see the comment above ``_STEADY_PENDING_FROM``). The floor only moves
        forward within a process and is reset to a full scan every
        ``_STEADY_FULL_RESCAN_SECONDS``.
        """
        key = (*join_params, max_attempts, filter_sql, tuple(filter_params))
        now = time.monotonic()
        floor, scanned_at = self._steady_floors.get(key, (-1, None))
        if scanned_at is None or now - scanned_at >= _STEADY_FULL_RESCAN_SECONDS:
            floor, scanned_at = -1, now
        first_pending = self._conn.execute(
            _MIN_PENDING_STEADY_ROWID.format(chat_filter=filter_sql),
            (*join_params, floor, max_attempts, *filter_params),
        ).fetchone()[0]
        if first_pending is None:
            new_floor = int(
                self._conn.execute(
                    "SELECT COALESCE(MAX(rowid), 0) FROM messages"
                ).fetchone()[0]
            )
        else:
            new_floor = int(first_pending) - 1
        new_floor = max(floor, new_floor)
        self._steady_floors[key] = (new_floor, scanned_at)
        return new_floor
