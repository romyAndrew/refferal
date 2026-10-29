#!/usr/bin/env python3
"""Create a consistent online backup of the application SQLite database.

The source database is copied with :meth:`sqlite3.Connection.backup`, so the
application may keep running while the backup is taken. A plain file copy
(``shutil.copy``) is deliberately not used: it can capture a database in the
middle of a transaction or omit committed WAL content.

The new backup is verified before it is published, and old backups are rotated
only after that verification succeeds. A failed backup therefore never removes
an older good copy.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

DEFAULT_PREFIX = "messages-"
DEFAULT_KEEP_DAILY = 14
DEFAULT_KEEP_WEEKLY = 8
_TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S-%f"


class BackupError(RuntimeError):
    """Raised when a backup cannot be created or verified."""


def _timestamp(now: Optional[datetime] = None) -> datetime:
    return now or datetime.now(timezone.utc)


def _parse_backup_time(path: Path, prefix: str) -> Optional[datetime]:
    """Return the UTC timestamp encoded in a backup filename, if it matches."""
    name = path.name
    if not name.startswith(prefix) or not name.endswith(".db"):
        return None
    stamp = name[len(prefix) : -len(".db")]
    try:
        return datetime.strptime(stamp, _TIMESTAMP_FORMAT).replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return None


def _verify_integrity(path: Path) -> None:
    """Fail unless ``path`` is a readable SQLite database with integrity_check ok."""
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        conn.execute("PRAGMA query_only = ON")
        rows = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
    finally:
        conn.close()
    if rows != ["ok"]:
        detail = "; ".join(rows[:5]) or "no result"
        raise BackupError(f"backup integrity check failed: {detail}")


def create_backup(
    db_path: Path,
    dest_dir: Path,
    *,
    prefix: str = DEFAULT_PREFIX,
    now: Optional[datetime] = None,
) -> Path:
    """Create and verify one backup; return the final path.

    The file is written to a temporary name in ``dest_dir``, verified, and only
    then atomically renamed to its timestamped final name. The destination
    directory is not deleted or recreated if it already exists.
    """
    source = Path(db_path)
    destination = Path(dest_dir)
    if not prefix:
        raise ValueError("prefix must not be empty")
    if not source.is_file():
        raise BackupError(f"source database does not exist: {source}")

    created_dir = not destination.exists()
    destination.mkdir(parents=True, exist_ok=True)
    if created_dir:
        os.chmod(destination, 0o700)

    timestamp = _timestamp(now)
    while True:
        stamp = timestamp.strftime(_TIMESTAMP_FORMAT)
        final = destination / f"{prefix}{stamp}.db"
        if not final.exists():
            break
        timestamp += timedelta(microseconds=1)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{prefix}", suffix=".tmp", dir=str(destination)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        # A normal (read/write-capable) connection is used so SQLite can read a
        # live WAL database; Connection.backup itself does not modify the source.
        source_conn = sqlite3.connect(str(source), timeout=30)
        target_conn = sqlite3.connect(str(tmp_path), timeout=30)
        try:
            source_conn.backup(target_conn)
        finally:
            target_conn.close()
            source_conn.close()

        os.chmod(tmp_path, 0o600)
        _verify_integrity(tmp_path)
        os.replace(tmp_path, final)
        os.chmod(final, 0o600)
        return final
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _backup_entries(
    dest_dir: Path, prefix: str
) -> List[Tuple[datetime, Path]]:
    entries: List[Tuple[datetime, Path]] = []
    if not dest_dir.exists():
        return entries
    for path in dest_dir.iterdir():
        if not path.is_file():
            continue
        timestamp = _parse_backup_time(path, prefix)
        if timestamp is not None:
            entries.append((timestamp, path))
    entries.sort(key=lambda item: item[0], reverse=True)
    return entries


def _select_period(
    entries: Iterable[Tuple[datetime, Path]],
    limit: int,
    key,
) -> List[Path]:
    """Keep the newest backup for each of the newest ``limit`` periods."""
    if limit < 1:
        return []
    seen = []
    kept: List[Path] = []
    for timestamp, path in entries:
        period = key(timestamp)
        if period in seen:
            continue
        if len(seen) >= limit:
            break
        seen.append(period)
        kept.append(path)
    return kept


def rotate_backups(
    dest_dir: Path,
    *,
    prefix: str = DEFAULT_PREFIX,
    keep_daily: int = DEFAULT_KEEP_DAILY,
    keep_weekly: int = DEFAULT_KEEP_WEEKLY,
    protect: Optional[Path] = None,
) -> List[Path]:
    """Delete old backups outside the daily/weekly retention windows.

    ``protect`` (the just-created backup) is always kept. Only files matching the
    configured prefix and timestamp format are considered, so unrelated files in
    the directory are never deleted.
    """
    if keep_daily < 0 or keep_weekly < 0:
        raise ValueError("retention counts must not be negative")
    if keep_daily == 0 and keep_weekly == 0:
        raise ValueError("at least one retention window must be positive")

    entries = _backup_entries(Path(dest_dir), prefix)
    keep = set()
    if keep_daily:
        keep.update(
            _select_period(entries, keep_daily, lambda value: value.date())
        )
    if keep_weekly:
        keep.update(
            _select_period(
                entries,
                keep_weekly,
                lambda value: (value.isocalendar().year, value.isocalendar().week),
            )
        )
    if protect is not None:
        keep.add(Path(protect))

    removed: List[Path] = []
    for _timestamp_value, path in entries:
        if path in keep:
            continue
        path.unlink()
        removed.append(path)
    return removed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a verified online SQLite backup and rotate old copies. "
            "The database may stay in use while this runs."
        )
    )
    parser.add_argument("--db", required=True, type=Path, help="source database")
    parser.add_argument(
        "--dest", required=True, type=Path, help="backup directory"
    )
    parser.add_argument(
        "--prefix",
        default=DEFAULT_PREFIX,
        help=f"backup filename prefix (default: {DEFAULT_PREFIX})",
    )
    parser.add_argument(
        "--keep-daily",
        type=int,
        default=DEFAULT_KEEP_DAILY,
        help=f"daily backups to keep (default: {DEFAULT_KEEP_DAILY})",
    )
    parser.add_argument(
        "--keep-weekly",
        type=int,
        default=DEFAULT_KEEP_WEEKLY,
        help=f"weekly backups to keep (default: {DEFAULT_KEEP_WEEKLY})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.keep_daily == 0 and args.keep_weekly == 0:
        parser.error("at least one of --keep-daily/--keep-weekly must be positive")

    try:
        backup = create_backup(
            args.db,
            args.dest,
            prefix=args.prefix,
        )
        removed = rotate_backups(
            args.dest,
            prefix=args.prefix,
            keep_daily=args.keep_daily,
            keep_weekly=args.keep_weekly,
            protect=backup,
        )
    except (BackupError, sqlite3.Error, OSError, ValueError) as exc:
        print(f"Backup failed: {exc}", file=sys.stderr)
        return 1

    print(f"Backup created: {backup}")
    if removed:
        print(f"Removed {len(removed)} old backup(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
