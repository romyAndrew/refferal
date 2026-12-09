"""The SQLite store: connection, schema migration and the read-only variant."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .schema import (
    IncompatibleSchemaError,
    _AI_INDEX,
    _AI_MIGRATION_COLUMNS,
    _AI_SCHEMA,
    _ALERT_DIGEST_ITEM_SCHEMA,
    _ALERT_DIGEST_SLOT_SCHEMA,
    _ALERT_DIGEST_STATE_MIGRATION_COLUMNS,
    _ALERT_DIGEST_STATE_SCHEMA,
    _API_BUDGET_SCHEMA,
    _BOOTSTRAP_ITEM_INDEX,
    _BOOTSTRAP_ITEM_SCHEMA,
    _BOOTSTRAP_SCHEMA,
    _CLASSIFICATION_INDEX,
    _CLASSIFICATION_SCHEMA,
    _MIGRATION_COLUMNS,
    _NOTIFICATION_SCHEMA,
    _PREFILTER_INDEX,
    _PREFILTER_SCHEMA,
    _REPORT_REQUIRED_SCHEMA,
    _SCHEMA,
    _SYNC_SCHEMA,
    _UNPURGED_INDEX,
)
from .ai import AiMixin
from .alerts import AlertsMixin
from .classifications import ClassificationsMixin
from .messages import MessagesMixin


class MessageStore(MessagesMixin, ClassificationsMixin, AiMixin, AlertsMixin):
    """Thin SQLite wrapper around the ``messages`` table.

    The store opens its own connection and is intended to be used by a single
    writer at a time. Call :meth:`close` (or use it as a context manager) to
    release the connection.
    """

    def __init__(self, db_path):
        self._db_path = Path(db_path)
        parent = self._db_path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._steady_floors: dict = {}
        self._conn = sqlite3.connect(str(self._db_path))
        try:
            self._init_schema()
        except BaseException:
            # A corrupt/foreign file must not leak the open connection.
            self._conn.close()
            self._closed = True
            raise

    def _init_schema(self) -> None:
        self._conn.execute(_SCHEMA)
        # Migrate the message table (add missing columns) and create the
        # checkpoint table on existing databases too (no data loss).
        self._migrate_messages()
        self._conn.execute(_UNPURGED_INDEX)
        self._conn.execute(_SYNC_SCHEMA)
        self._conn.execute(_CLASSIFICATION_SCHEMA)
        self._conn.execute(_CLASSIFICATION_INDEX)
        self._conn.execute(_AI_SCHEMA)
        self._conn.execute(_AI_INDEX)
        self._migrate_ai_analysis()
        self._conn.execute(_PREFILTER_SCHEMA)
        self._conn.execute(_PREFILTER_INDEX)
        self._conn.execute(_NOTIFICATION_SCHEMA)
        self._conn.execute(_ALERT_DIGEST_STATE_SCHEMA)
        self._migrate_alert_digest_state()
        self._conn.execute(_ALERT_DIGEST_SLOT_SCHEMA)
        self._conn.execute(_ALERT_DIGEST_ITEM_SCHEMA)
        self._conn.execute(_BOOTSTRAP_SCHEMA)
        self._conn.execute(_BOOTSTRAP_ITEM_SCHEMA)
        self._conn.execute(_BOOTSTRAP_ITEM_INDEX)
        self._conn.execute(_API_BUDGET_SCHEMA)
        self._conn.commit()

    def _migrate_messages(self) -> None:
        existing = {
            row[1] for row in self._conn.execute("PRAGMA table_info(messages)")
        }
        for name, declaration in _MIGRATION_COLUMNS:
            if name not in existing:
                self._conn.execute(
                    f"ALTER TABLE messages ADD COLUMN {name} {declaration}"
                )

    def _migrate_ai_analysis(self) -> None:
        existing = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(message_ai_analysis)")
        }
        for name, declaration in _AI_MIGRATION_COLUMNS:
            if name not in existing:
                self._conn.execute(
                    f"ALTER TABLE message_ai_analysis ADD COLUMN {name} {declaration}"
                )

    def _migrate_alert_digest_state(self) -> None:
        existing = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(alert_digest_state)"
            )
        }
        for name, declaration in _ALERT_DIGEST_STATE_MIGRATION_COLUMNS:
            if name not in existing:
                self._conn.execute(
                    f"ALTER TABLE alert_digest_state ADD COLUMN {name} {declaration}"
                )

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        if self._closed:
            return
        self._conn.close()
        self._closed = True

    def __enter__(self) -> "MessageStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


class ReadOnlyMessageStore(MessageStore):
    """Read-only view of an existing database (report path).

    Unlike :class:`MessageStore`, this constructor never creates the file,
    directories, tables, indexes or migrations. The connection uses SQLite
    ``mode=ro`` plus ``PRAGMA query_only``, so even an accidental write attempt
    fails instead of silently modifying the user's database.
    """

    def __init__(self, db_path):
        self._db_path = Path(db_path)
        if not self._db_path.exists():
            raise FileNotFoundError(str(self._db_path))

        self._closed = False
        self._steady_floors = {}
        uri = self._db_path.resolve().as_uri() + "?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True)
        try:
            self._conn.execute("PRAGMA query_only = ON")
            self._validate_report_schema()
        except Exception:
            self._conn.close()
            self._closed = True
            raise

    def _validate_report_schema(self) -> None:
        """Validate the report schema using only metadata queries (no DDL)."""
        for table, required_columns in _REPORT_REQUIRED_SCHEMA.items():
            exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            if exists is None:
                raise IncompatibleSchemaError(
                    f"required table is missing: {table}"
                )
            existing = {
                row[1]
                for row in self._conn.execute(f"PRAGMA table_info({table})")
            }
            missing = [
                column for column in required_columns if column not in existing
            ]
            if missing:
                raise IncompatibleSchemaError(
                    f"table {table} is missing required column(s): "
                    + ", ".join(missing)
                )
