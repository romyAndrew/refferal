"""Consistent, read-only access to the application database for analytics.

The collector keeps writing while the dashboard is built. Long analytical
queries against the live file would hold a read lock and could make the
collector's writes wait, so the dashboard works on a **snapshot**:

1. the live database is opened read-only and copied with SQLite's online
   backup API (the same mechanism as ``scripts/backup_db.py``) into a
   temporary file;
2. the copy is brought up to the current schema with :class:`MessageStore`
   (only the copy is touched), so older databases work too;
3. all queries run on the copy, which is deleted afterwards.

The live database is never written to.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterator, Optional

from ..storage import MessageStore


class SnapshotError(RuntimeError):
    """The source database cannot be opened or copied."""


def _open_read_only(path: Path) -> sqlite3.Connection:
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.execute("PRAGMA query_only = ON")
    return conn


@contextlib.contextmanager
def open_snapshot(
    db_path, *, temp_dir: Optional[Path] = None
) -> Iterator[sqlite3.Connection]:
    """Yield a connection to a private, schema-complete copy of ``db_path``."""
    source_path = Path(db_path).expanduser()
    if not source_path.is_file():
        raise SnapshotError(f"database not found: {source_path}")

    descriptor, temp_name = tempfile.mkstemp(
        prefix="referral-dashboard-", suffix=".db", dir=temp_dir
    )
    os.close(descriptor)
    temp_path = Path(temp_name)
    try:
        try:
            source = _open_read_only(source_path)
        except sqlite3.Error as exc:
            raise SnapshotError(f"cannot open database: {type(exc).__name__}") from exc
        try:
            target = sqlite3.connect(str(temp_path))
            try:
                source.backup(target)
            finally:
                target.close()
        except sqlite3.Error as exc:
            raise SnapshotError(f"cannot copy database: {type(exc).__name__}") from exc
        finally:
            source.close()

        # Migrate the private copy so every table/column the queries use exists.
        MessageStore(temp_path).close()

        conn = sqlite3.connect(str(temp_path))
        try:
            yield conn
        finally:
            conn.close()
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            with contextlib.suppress(OSError):
                Path(str(temp_path) + suffix).unlink()
