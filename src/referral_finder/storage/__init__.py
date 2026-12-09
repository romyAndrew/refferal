"""SQLite storage for incoming messages (stage 3).

Uses only the standard-library :mod:`sqlite3` module. The database directory is
created on demand and the ``messages`` table is created on first use.

Deduplication relies on the composite primary key ``(chat_id, message_id)``
together with ``INSERT ... ON CONFLICT(chat_id, message_id) DO NOTHING``: a
repeated message is neither inserted twice nor used to overwrite the original
row.

No extra profile data is collected and no media is downloaded. This module only
maps the storage-ready DTO onto rows; converting Telethon objects to that DTO
happens elsewhere (see :mod:`referral_finder.telegram_client`).
"""

from .common import DEFAULT_MAX_ATTEMPTS, Row
from .schema import IncompatibleSchemaError
from .store import MessageStore, ReadOnlyMessageStore

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "IncompatibleSchemaError",
    "MessageStore",
    "ReadOnlyMessageStore",
    "Row",
]
