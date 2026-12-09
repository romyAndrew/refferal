"""Shared storage constants and helpers."""

from __future__ import annotations

from typing import Optional, Tuple

# A fetched row: (chat_id, message_id, date_utc, received_at_utc, text, sender_id).
Row = Tuple[int, int, int, int, Optional[str], Optional[int]]

# Smallest SQLite INTEGER, used as the initial keyset cursor for pagination.
_INT64_MIN = -(2 ** 63)

# Retry policy default: a temporary failure is retried until this many attempts
# have been recorded for the same analysis version, then it is left alone.
DEFAULT_MAX_ATTEMPTS = 3

_MARK_NOTIFICATION_PENDING = """
INSERT INTO message_notifications (
    chat_id, message_id, category, status, attempts, error,
    created_at_utc, updated_at_utc, sent_at_utc
)
VALUES (?, ?, ?, 'pending', 0, NULL, ?, ?, NULL)
ON CONFLICT(chat_id, message_id, category) DO NOTHING
"""
