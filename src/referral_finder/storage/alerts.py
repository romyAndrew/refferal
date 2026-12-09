"""Alert notifications and the fixed-slot digest."""

from __future__ import annotations

import time
from typing import Optional

from .common import (
    _MARK_NOTIFICATION_PENDING,
)


_SELECT_NOTIFICATION = """
SELECT chat_id, message_id, category, status, attempts, error,
       created_at_utc, updated_at_utc, sent_at_utc
FROM message_notifications
WHERE chat_id = ? AND message_id = ? AND category = ?
"""

_SELECT_FAILED_NOTIFICATIONS = """
SELECT chat_id, message_id, category, attempts, error, updated_at_utc
FROM message_notifications
WHERE status = 'failed'
  AND attempts < ?
  AND updated_at_utc <= ?
  AND created_at_utc >= ?
ORDER BY updated_at_utc, chat_id, message_id
LIMIT ?
"""

_SELECT_PENDING_NOTIFICATIONS = """
SELECT chat_id, message_id, category, attempts, updated_at_utc
FROM message_notifications
WHERE status = 'pending'
  AND category = 'referral_request'
ORDER BY updated_at_utc, chat_id, message_id
LIMIT ?
"""

_SELECT_MISSING_REFERRAL_NOTIFICATIONS = """
SELECT a.chat_id, a.message_id
FROM message_ai_analysis a
WHERE a.status = 'ok'
  AND a.category = 'referral_request'
  AND a.relevant = 1
  AND NOT EXISTS (
      SELECT 1 FROM message_notifications n
      WHERE n.chat_id = a.chat_id
        AND n.message_id = a.message_id
        AND n.category = a.category
  )
{extra_filter}
GROUP BY a.chat_id, a.message_id
ORDER BY MIN(a.analyzed_at_utc), a.chat_id, a.message_id
LIMIT ?
"""

_MARK_NOTIFICATION_SENT = """
INSERT INTO message_notifications (
    chat_id, message_id, category, status, attempts, error,
    created_at_utc, updated_at_utc, sent_at_utc
)
VALUES (?, ?, ?, 'sent', 1, NULL, ?, ?, ?)
ON CONFLICT(chat_id, message_id, category) DO UPDATE SET
    status = 'sent',
    attempts = message_notifications.attempts + 1,
    error = NULL,
    updated_at_utc = excluded.updated_at_utc,
    sent_at_utc = excluded.sent_at_utc
"""

_MARK_NOTIFICATION_FAILED = """
INSERT INTO message_notifications (
    chat_id, message_id, category, status, attempts, error,
    created_at_utc, updated_at_utc, sent_at_utc
)
VALUES (?, ?, ?, 'failed', ?, ?, ?, ?, NULL)
ON CONFLICT(chat_id, message_id, category) DO UPDATE SET
    status = 'failed',
    attempts = message_notifications.attempts + excluded.attempts,
    error = excluded.error,
    updated_at_utc = excluded.updated_at_utc,
    sent_at_utc = NULL
WHERE message_notifications.status != 'sent'
"""

_INSERT_ALERT_DIGEST_STATE = """
INSERT INTO alert_digest_state (
    id, activated_at_utc, next_due_at_utc, last_sent_at_utc,
    last_slot_id, last_slot_end_utc, last_error, updated_at_utc
)
VALUES (1, ?, ?, NULL, NULL, NULL, NULL, ?)
ON CONFLICT(id) DO NOTHING
"""

_SELECT_ALERT_DIGEST_STATE = """
SELECT activated_at_utc, next_due_at_utc, last_sent_at_utc,
       last_slot_id, last_slot_end_utc, last_error, updated_at_utc
FROM alert_digest_state
WHERE id = 1
"""

_UPDATE_ALERT_DIGEST_SLOT = """
UPDATE alert_digest_state
SET next_due_at_utc = ?, last_slot_id = ?, last_slot_end_utc = ?,
    last_sent_at_utc = COALESCE(?, last_sent_at_utc),
    last_error = NULL, updated_at_utc = ?
WHERE id = 1
"""

_UPDATE_ALERT_DIGEST_ERROR = """
UPDATE alert_digest_state
SET last_error = ?, updated_at_utc = ?
WHERE id = 1
"""

_UPSERT_ALERT_DIGEST_SLOT = """
INSERT INTO alert_digest_slot (
    slot_id, slot_end_utc, period_start_utc, period_end_utc, status, error,
    sent_at_utc, updated_at_utc
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(slot_id) DO UPDATE SET
    status = excluded.status,
    error = excluded.error,
    sent_at_utc = excluded.sent_at_utc,
    updated_at_utc = excluded.updated_at_utc
"""

_SELECT_ALERT_DIGEST_SLOT = """
SELECT slot_id, slot_end_utc, period_start_utc, period_end_utc, status,
       error, sent_at_utc, updated_at_utc
FROM alert_digest_slot
WHERE slot_id = ?
"""

_SELECT_FAILED_ALERT_DIGEST_SLOT = """
SELECT slot_id, slot_end_utc, period_start_utc, period_end_utc, status,
       error, sent_at_utc, updated_at_utc
FROM alert_digest_slot
WHERE status = 'failed'
  AND slot_end_utc > ?
  AND slot_end_utc <= ?
ORDER BY slot_end_utc
LIMIT 1
"""

_SELECT_ALERT_DIGEST_PENDING = """
SELECT latest.chat_id, latest.message_id, latest.category,
       latest.analyzed_at_utc, m.date_utc, m.text, m.message_url,
       m.topic_title, m.chat_title, m.chat_username
FROM (
    SELECT a.chat_id, a.message_id, a.category, a.analyzed_at_utc,
           ROW_NUMBER() OVER (
               PARTITION BY a.chat_id, a.message_id
               ORDER BY a.analyzed_at_utc DESC,
                        a.provider, a.model, a.prompt_version
           ) AS rn
    FROM message_ai_analysis a
    WHERE a.status = 'ok' AND a.relevant = 1
) latest
JOIN messages m
    ON m.chat_id = latest.chat_id AND m.message_id = latest.message_id
WHERE latest.rn = 1
  AND latest.category IN ({placeholders})
  AND latest.analyzed_at_utc >= ?
  AND latest.analyzed_at_utc < ?
  AND NOT EXISTS (
      SELECT 1 FROM alert_digest_item d
      WHERE d.chat_id = latest.chat_id
        AND d.message_id = latest.message_id
  )
ORDER BY latest.category, m.date_utc, latest.chat_id, latest.message_id
"""

_INSERT_ALERT_DIGEST_ITEM = """
INSERT INTO alert_digest_item (chat_id, message_id, category, sent_at_utc)
VALUES (?, ?, ?, ?)
ON CONFLICT(chat_id, message_id) DO NOTHING
"""


class AlertsMixin:
    """Alert notifications and the fixed-slot digest.

    Mixed into :class:`MessageStore`; uses its ``self._conn``.
    """

    # --- outbound alert status ---------------------------------------------

    def get_notification(
        self, chat_id, message_id, category
    ) -> Optional[dict]:
        """Return the stored alert status for one message/category, or ``None``."""
        row = self._conn.execute(
            _SELECT_NOTIFICATION,
            (int(chat_id), int(message_id), str(category)),
        ).fetchone()
        if row is None:
            return None
        return {
            "chat_id": int(row[0]),
            "message_id": int(row[1]),
            "category": row[2],
            "status": row[3],
            "attempts": int(row[4]),
            "error": row[5],
            "created_at_utc": int(row[6]),
            "updated_at_utc": int(row[7]),
            "sent_at_utc": None if row[8] is None else int(row[8]),
        }

    def notification_is_sent(self, chat_id, message_id, category) -> bool:
        """True only when the alert for this message/category was sent."""
        stored = self.get_notification(chat_id, message_id, category)
        return stored is not None and stored["status"] == "sent"

    def list_failed_notifications(
        self,
        updated_before_utc: int,
        max_attempts: int,
        limit: int = 25,
        *,
        created_after_utc: int = 0,
    ) -> list:
        """Return retryable failed alerts that have not exceeded the cap.

        Rows are never deleted by this query; the caller re-sends and then
        records either a confirmed success or another failure. Alerts first
        created before ``created_after_utc`` are no longer retried.
        """
        return [
            {
                "chat_id": int(row[0]),
                "message_id": int(row[1]),
                "category": row[2],
                "attempts": int(row[3]),
                "error": row[4],
                "updated_at_utc": int(row[5]),
            }
            for row in self._conn.execute(
                _SELECT_FAILED_NOTIFICATIONS,
                (int(max_attempts), int(updated_before_utc), int(created_after_utc), int(limit)),
            ).fetchall()
        ]

    def mark_notification_pending(
        self, chat_id, message_id, category, created_at_utc: int
    ) -> None:
        """Create a durable pending marker without touching an existing row."""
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

    def list_pending_notifications(self, limit: int = 25) -> list:
        """Return durable alert markers created but not yet sent."""
        return [
            {
                "chat_id": int(row[0]),
                "message_id": int(row[1]),
                "category": row[2],
                "attempts": int(row[3]),
                "updated_at_utc": int(row[4]),
            }
            for row in self._conn.execute(
                _SELECT_PENDING_NOTIFICATIONS, (int(limit),)
            ).fetchall()
        ]

    def list_missing_referral_notifications(
        self,
        limit: int = 25,
        *,
        chat_ids=None,
        message_ids=None,
    ) -> list:
        """Return saved ``referral_request`` results with no notification row.

        Any existing notification row (including ``sent`` or ``failed``) excludes
        the message. This query never calls the provider and never modifies rows.
        """
        filters = []
        params = []
        if chat_ids is not None:
            ids = [int(chat_id) for chat_id in chat_ids]
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            filters.append(f"AND a.chat_id IN ({placeholders})")
            params.extend(ids)
        if message_ids is not None:
            ids = [int(message_id) for message_id in message_ids]
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            filters.append(f"AND a.message_id IN ({placeholders})")
            params.extend(ids)
        sql = _SELECT_MISSING_REFERRAL_NOTIFICATIONS.format(
            extra_filter="\n  ".join(filters)
        )
        params.append(int(limit))
        return [
            {"chat_id": int(row[0]), "message_id": int(row[1])}
            for row in self._conn.execute(sql, params).fetchall()
        ]

    def mark_notification_sent(
        self,
        chat_id,
        message_id,
        category,
        sent_at_utc: Optional[int] = None,
    ) -> None:
        """Persist a successful alert (idempotent per message/category)."""
        now = int(time.time() if sent_at_utc is None else sent_at_utc)
        self._conn.execute(
            _MARK_NOTIFICATION_SENT,
            (
                int(chat_id),
                int(message_id),
                str(category),
                now,
                now,
                now,
            ),
        )
        self._conn.commit()

    def mark_notification_suppressed(
        self, chat_id, message_id, category, at_utc: Optional[int] = None
    ) -> None:
        """Record that an alert was deliberately not sent (duplicate author).

        Creates the row, or turns a ``pending`` marker into ``suppressed``; a
        ``sent`` or ``failed`` row is never changed.
        """
        now = int(time.time() if at_utc is None else at_utc)
        self._conn.execute(
            """
            INSERT INTO message_notifications (
                chat_id, message_id, category, status, attempts, error,
                created_at_utc, updated_at_utc, sent_at_utc
            )
            VALUES (?, ?, ?, 'suppressed', 0, NULL, ?, ?, NULL)
            ON CONFLICT(chat_id, message_id, category) DO UPDATE SET
                status = 'suppressed',
                updated_at_utc = excluded.updated_at_utc
            WHERE message_notifications.status = 'pending'
            """,
            (int(chat_id), int(message_id), str(category), now, now),
        )
        self._conn.commit()

    def sender_alerted_since(
        self, sender_id: int, since_utc: int, category: str = "referral_request"
    ) -> bool:
        """True if an alert for this sender (any chat) was sent since ``since_utc``."""
        row = self._conn.execute(
            """
            SELECT 1
            FROM message_notifications AS n
            JOIN messages AS m
                ON m.chat_id = n.chat_id AND m.message_id = n.message_id
            WHERE n.status = 'sent'
              AND n.category = ?
              AND n.sent_at_utc >= ?
              AND m.sender_id = ?
            LIMIT 1
            """,
            (str(category), int(since_utc), int(sender_id)),
        ).fetchone()
        return row is not None

    def mark_notification_failed(
        self,
        chat_id,
        message_id,
        category,
        error: str,
        failed_at_utc: Optional[int] = None,
        count_attempt: bool = True,
    ) -> None:
        """Persist a failed alert attempt; a previously sent row is preserved.

        ``count_attempt=False`` (transient network/server failures) records the
        error and the time without moving the attempt counter.
        """
        now = int(time.time() if failed_at_utc is None else failed_at_utc)
        self._conn.execute(
            _MARK_NOTIFICATION_FAILED,
            (
                int(chat_id),
                int(message_id),
                str(category),
                1 if count_attempt else 0,
                str(error),
                now,
                now,
            ),
        )
        self._conn.commit()

    # --- periodic digest state ---------------------------------------------

    def get_alert_digest_state(self) -> Optional[dict]:
        """Return the single digest state row, or ``None`` before activation."""
        row = self._conn.execute(_SELECT_ALERT_DIGEST_STATE).fetchone()
        if row is None:
            return None
        return {
            "activated_at_utc": int(row[0]),
            "next_due_at_utc": int(row[1]),
            "last_sent_at_utc": None if row[2] is None else int(row[2]),
            "last_slot_id": row[3],
            "last_slot_end_utc": None if row[4] is None else int(row[4]),
            "last_error": row[5],
            "updated_at_utc": int(row[6]),
        }

    def ensure_alert_digest_state(
        self, activated_at_utc: int, next_due_at_utc: int
    ) -> dict:
        """Create the digest activation state once; never move the activation."""
        now = int(activated_at_utc)
        self._conn.execute(
            _INSERT_ALERT_DIGEST_STATE, (now, int(next_due_at_utc), now)
        )
        self._conn.commit()
        state = self.get_alert_digest_state()
        assert state is not None
        return state

    def get_alert_digest_slot(self, slot_id: str) -> Optional[dict]:
        """Return a stored digest slot, or ``None``."""
        row = self._conn.execute(
            _SELECT_ALERT_DIGEST_SLOT, (str(slot_id),)
        ).fetchone()
        if row is None:
            return None
        return {
            "slot_id": row[0],
            "slot_end_utc": int(row[1]),
            "period_start_utc": int(row[2]),
            "period_end_utc": int(row[3]),
            "status": row[4],
            "error": row[5],
            "sent_at_utc": None if row[6] is None else int(row[6]),
            "updated_at_utc": int(row[7]),
        }

    def get_failed_alert_digest_slot(
        self, after_utc: int, now_utc: int
    ) -> Optional[dict]:
        """Earliest failed digest slot in ``(after_utc, now_utc]``, if any.

        Used to retry the exact failed slot before a newer due slot is chosen.
        """
        row = self._conn.execute(
            _SELECT_FAILED_ALERT_DIGEST_SLOT,
            (int(after_utc), int(now_utc)),
        ).fetchone()
        if row is None:
            return None
        return {
            "slot_id": row[0],
            "slot_end_utc": int(row[1]),
            "period_start_utc": int(row[2]),
            "period_end_utc": int(row[3]),
            "status": row[4],
            "error": row[5],
            "sent_at_utc": None if row[6] is None else int(row[6]),
            "updated_at_utc": int(row[7]),
        }

    def mark_alert_digest_slot(
        self,
        slot_id: str,
        slot_end_utc: int,
        period_start_utc: int,
        period_end_utc: int,
        *,
        status: str,
        next_due_at_utc: int,
        sent_at_utc: Optional[int],
        now_utc: int,
    ) -> None:
        """Record one consumed slot (``sent`` or ``empty``) atomically."""
        self._conn.execute(
            _UPSERT_ALERT_DIGEST_SLOT,
            (
                str(slot_id),
                int(slot_end_utc),
                int(period_start_utc),
                int(period_end_utc),
                str(status),
                None,
                None if sent_at_utc is None else int(sent_at_utc),
                int(now_utc),
            ),
        )
        self._conn.execute(
            _UPDATE_ALERT_DIGEST_SLOT,
            (
                int(next_due_at_utc),
                str(slot_id),
                int(slot_end_utc),
                None if sent_at_utc is None else int(sent_at_utc),
                int(now_utc),
            ),
        )
        self._conn.commit()

    def mark_alert_digest_error(
        self,
        error: str,
        now_utc: int,
        *,
        slot_id: Optional[str] = None,
        slot_end_utc: Optional[int] = None,
        period_start_utc: Optional[int] = None,
        period_end_utc: Optional[int] = None,
    ) -> None:
        """Record a failed digest attempt without advancing the schedule."""
        self._conn.execute(
            _UPDATE_ALERT_DIGEST_ERROR, (str(error), int(now_utc))
        )
        if slot_id is not None:
            self._conn.execute(
                _UPSERT_ALERT_DIGEST_SLOT,
                (
                    str(slot_id),
                    int(slot_end_utc or 0),
                    int(period_start_utc or 0),
                    int(period_end_utc or 0),
                    "failed",
                    str(error),
                    None,
                    int(now_utc),
                ),
            )
        self._conn.commit()

    def fetch_alert_digest_pending(
        self, lower_bound_utc: int, upper_bound_utc=None, categories=None
    ) -> list:
        """Return un-sent eligible messages with their source metadata.

        Supports the old two-argument form
        ``(activated_at_utc, categories)`` for compatibility; the new form is
        ``(lower_bound_utc, upper_bound_utc, categories)``.
        """
        if categories is None:
            categories = upper_bound_utc
            upper_bound_utc = 2 ** 63 - 1
        if upper_bound_utc is None:
            upper_bound_utc = 2 ** 63 - 1
        cats = tuple(categories or ())
        if not cats:
            return []
        placeholders = ",".join("?" for _ in cats)
        sql = _SELECT_ALERT_DIGEST_PENDING.format(
            placeholders=placeholders
        )
        params = [
            *cats,
            int(lower_bound_utc),
            int(upper_bound_utc),
        ]
        return [
            {
                "chat_id": int(row[0]),
                "message_id": int(row[1]),
                "category": row[2],
                "analyzed_at_utc": int(row[3]),
                "date_utc": int(row[4]),
                "text": row[5],
                "message_url": row[6],
                "topic_title": row[7],
                "chat_title": row[8],
                "chat_username": row[9],
            }
            for row in self._conn.execute(sql, params).fetchall()
        ]

    def mark_alert_digest_items_sent(self, items, sent_at_utc: int) -> None:
        """Persist delivered message ids so they never join a later digest."""
        rows = [
            (int(chat_id), int(message_id), str(category), int(sent_at_utc))
            for chat_id, message_id, category in items
        ]
        if not rows:
            return
        self._conn.executemany(_INSERT_ALERT_DIGEST_ITEM, rows)
        self._conn.commit()

    def alert_digest_item_sent(self, chat_id, message_id) -> bool:
        """True when this message id was included in a delivered digest part."""
        row = self._conn.execute(
            "SELECT 1 FROM alert_digest_item "
            "WHERE chat_id = ? AND message_id = ?",
            (int(chat_id), int(message_id)),
        ).fetchone()
        return row is not None
