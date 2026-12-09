"""Messages and per-chat history checkpoints."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

from ..models import IncomingMessage

from .common import (
    Row,
)


_INSERT = """
INSERT INTO messages (
    chat_id, message_id, date_utc, received_at_utc, text, sender_id,
    topic_id, topic_title, sender_username, sender_first_name, sender_last_name,
    sender_display_name, message_url, is_protected, sender_kind,
    chat_title, chat_username
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(chat_id, message_id) DO NOTHING
"""

# On a repeated message, only fill metadata that is currently NULL; never
# overwrite an existing (non-NULL) value. Text, timestamps and ids are untouched.
_FILL_NULLS = """
UPDATE messages SET
    topic_id            = COALESCE(topic_id, ?),
    topic_title         = COALESCE(topic_title, ?),
    sender_username     = COALESCE(sender_username, ?),
    sender_first_name   = COALESCE(sender_first_name, ?),
    sender_last_name    = COALESCE(sender_last_name, ?),
    sender_display_name = COALESCE(sender_display_name, ?),
    message_url         = COALESCE(message_url, ?),
    is_protected        = COALESCE(is_protected, ?),
    sender_kind         = COALESCE(sender_kind, ?),
    chat_title          = COALESCE(chat_title, ?),
    chat_username       = COALESCE(chat_username, ?)
WHERE chat_id = ? AND message_id = ?
  -- Never refill personal data that the retention job removed on purpose.
  AND purged_at_utc IS NULL
"""

_SELECT_ONE = """
SELECT chat_id, message_id, date_utc, received_at_utc, text, sender_id
FROM messages
WHERE chat_id = ? AND message_id = ?
"""

_METADATA_COLUMNS = (
    "topic_id",
    "topic_title",
    "sender_username",
    "sender_first_name",
    "sender_last_name",
    "sender_display_name",
    "message_url",
    "is_protected",
    "sender_kind",
    "chat_title",
    "chat_username",
)

_SELECT_METADATA = """
SELECT topic_id, topic_title, sender_username, sender_first_name,
       sender_last_name, sender_display_name, message_url, is_protected,
       sender_kind, chat_title, chat_username
FROM messages
WHERE chat_id = ? AND message_id = ?
"""

_SELECT_CHECKPOINT = "SELECT last_message_id FROM chat_sync_state WHERE chat_id = ?"

_UPSERT_CHECKPOINT = """
INSERT INTO chat_sync_state (chat_id, last_message_id, updated_at_utc)
VALUES (?, ?, ?)
ON CONFLICT(chat_id) DO UPDATE SET
    last_message_id = excluded.last_message_id,
    updated_at_utc = excluded.updated_at_utc
"""


_SELECT_PURGE_BATCH = """
SELECT rowid, chat_id, message_id
FROM messages
WHERE date_utc < ? AND purged_at_utc IS NULL
ORDER BY date_utc
LIMIT ?
"""

_PURGE_MESSAGE = """
UPDATE messages SET
    text_purged         = CASE WHEN text IS NOT NULL THEN 1 ELSE text_purged END,
    text                = NULL,
    sender_id           = NULL,
    sender_username     = NULL,
    sender_first_name   = NULL,
    sender_last_name    = NULL,
    sender_display_name = NULL,
    message_url         = NULL,
    purged_at_utc       = ?
WHERE rowid = ?
"""

# The model's explanation may paraphrase or quote the message.
_PURGE_EXPLANATION = """
UPDATE message_ai_analysis SET explanation = NULL
WHERE chat_id = ? AND message_id = ? AND explanation IS NOT NULL
"""


class MessagesMixin:
    """Messages and per-chat history checkpoints.

    Mixed into :class:`MessageStore`; uses its ``self._conn``.
    """

    @staticmethod
    def _row(message: IncomingMessage) -> tuple:
        return (
            message.chat_id,
            message.message_id,
            message.date_utc,
            message.received_at_utc,
            message.text,
            message.sender_id,
            message.topic_id,
            message.topic_title,
            message.sender_username,
            message.sender_first_name,
            message.sender_last_name,
            message.sender_display_name,
            message.message_url,
            message.is_protected,
            message.sender_kind,
            message.chat_title,
            message.chat_username,
        )

    @staticmethod
    def _metadata_values(row: tuple) -> tuple:
        """The metadata columns (indices 6..16) of an insert row."""
        return row[6:17]

    def save(self, message: IncomingMessage) -> bool:
        """Insert ``message``, returning ``True`` if a new row was written.

        A message whose ``(chat_id, message_id)`` already exists is not
        duplicated: ``False`` is returned, and only currently-NULL metadata
        (topic, sender, URL, protection flag) may be filled in — existing text,
        timestamps and ids are never overwritten. A write failure raises
        :class:`sqlite3.Error`.
        """
        row = self._row(message)
        cursor = self._conn.execute(_INSERT, row)
        self._conn.commit()
        inserted = cursor.rowcount > 0
        if not inserted:
            values = self._metadata_values(row)
            if any(value is not None for value in values):
                self._conn.execute(_FILL_NULLS, (*values, row[0], row[1]))
                self._conn.commit()
        return inserted

    def save_many(self, messages: Iterable[IncomingMessage]) -> Tuple[int, int]:
        """Insert many messages in a single transaction.

        Returns ``(inserted, duplicates)``. Used for bulk history
        reconciliation to avoid one commit per message. Deduplication is the
        same ``ON CONFLICT(chat_id, message_id) DO NOTHING`` rule; for duplicate
        keys only missing metadata is filled in (never overwritten).
        """
        rows = [self._row(message) for message in messages]
        if not rows:
            return 0, 0
        before = self._conn.total_changes
        self._conn.executemany(_INSERT, rows)
        self._conn.commit()
        inserted = int(self._conn.total_changes - before)

        fill_rows = [
            (*self._metadata_values(row), row[0], row[1])
            for row in rows
            if any(value is not None for value in self._metadata_values(row))
        ]
        if fill_rows:
            self._conn.executemany(_FILL_NULLS, fill_rows)
            self._conn.commit()
        return inserted, len(rows) - inserted

    def count(self) -> int:
        """Return the number of stored messages."""
        return int(self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])

    def fetch(self, chat_id: int, message_id: int) -> Optional[Row]:
        """Return a single stored row or ``None``."""
        return self._conn.execute(_SELECT_ONE, (chat_id, message_id)).fetchone()

    def fetch_metadata(self, chat_id: int, message_id: int) -> Optional[dict]:
        """Return the topic/sender/url/protection metadata for a stored message.

        Returns ``None`` when the message is not present. Missing metadata is
        reported as ``None`` (for example for messages stored before these
        columns existed and never re-processed).
        """
        row = self._conn.execute(
            _SELECT_METADATA, (int(chat_id), int(message_id))
        ).fetchone()
        if row is None:
            return None
        return dict(zip(_METADATA_COLUMNS, row))

    def purge_messages_before(self, cutoff_utc: int, now_utc: int, limit: int = 2000) -> int:
        """Anonymise up to ``limit`` messages written before ``cutoff_utc``.

        Text, author fields and the message link are removed and the model's
        explanation is cleared; ids, dates, chat and categories stay, so the
        dashboard keeps its history and the row still blocks re-import by the
        history sync. Freed content is overwritten (``secure_delete``).
        Returns the number of anonymised rows (0 when nothing is left).
        """
        rows = self._conn.execute(_SELECT_PURGE_BATCH, (int(cutoff_utc), int(limit))).fetchall()
        if not rows:
            return 0
        self._conn.execute("PRAGMA secure_delete = ON")
        try:
            with self._conn:
                self._conn.executemany(_PURGE_MESSAGE, [(int(now_utc), row[0]) for row in rows])
                self._conn.executemany(_PURGE_EXPLANATION, [(row[1], row[2]) for row in rows])
        finally:
            self._conn.execute("PRAGMA secure_delete = OFF")
        return len(rows)

    def get_checkpoint(self, chat_id: int) -> Optional[int]:
        """Return the last fully reconciled message ID for ``chat_id``.

        ``None`` means the chat has never been history-synced, which triggers
        the bounded initial reconciliation.
        """
        row = self._conn.execute(_SELECT_CHECKPOINT, (int(chat_id),)).fetchone()
        return int(row[0]) if row is not None else None

    def set_checkpoint(
        self, chat_id: int, last_message_id: int, updated_at_utc: int
    ) -> None:
        """Store (or replace) the reconciliation checkpoint for ``chat_id``.

        Only call this after the range up to ``last_message_id`` has been fully
        processed, so the checkpoint never skips unprocessed messages.
        """
        self._conn.execute(
            _UPSERT_CHECKPOINT,
            (int(chat_id), int(last_message_id), int(updated_at_utc)),
        )
        self._conn.commit()

    def fetch_alert_message(self, chat_id, message_id) -> Optional[dict]:
        """Return source text/link/chat metadata for an urgent alert."""
        row = self._conn.execute(
            "SELECT date_utc, text, message_url, topic_title, chat_title, "
            "chat_username, sender_id, sender_kind, sender_username, "
            "sender_display_name, sender_first_name, sender_last_name "
            "FROM messages WHERE chat_id = ? AND message_id = ?",
            (int(chat_id), int(message_id)),
        ).fetchone()
        if row is None:
            return None
        return {
            "date_utc": int(row[0]),
            "text": row[1],
            "message_url": row[2],
            "topic_title": row[3],
            "chat_title": row[4],
            "chat_username": row[5],
            "sender_id": row[6],
            "sender_kind": row[7],
            "sender_username": row[8],
            "sender_display_name": row[9],
            "sender_first_name": row[10],
            "sender_last_name": row[11],
        }
