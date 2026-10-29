#!/usr/bin/env python3
"""Restore a verified SQLite backup to a separate target file.

By default this command writes to a new timestamped file and refuses to
overwrite an existing database. Use a target outside the live database path and
verify the restored copy before switching the service to it. Overwriting an
existing target requires the explicit ``--overwrite`` flag.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from verify_backup import BackupVerificationError, verify_backup


class RestoreError(RuntimeError):
    """Raised when a safe restore cannot be completed."""


def restore_database(
    backup_path: Path,
    target_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Restore ``backup_path`` to ``target_path`` through the SQLite backup API.

    The source must verify first. The target is written under a temporary name
    in the same directory, verified again, then atomically published. Unless
    ``overwrite`` is true an existing target is never replaced.
    """
    source = Path(backup_path)
    target = Path(target_path)
    if source.resolve() == target.resolve():
        raise RestoreError("target must be different from the backup source")

    verify_backup(source)

    if target.exists() and not overwrite:
        raise RestoreError(
            f"target already exists: {target} (use --overwrite to replace it)"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        source_conn = sqlite3.connect(str(source), timeout=30)
        target_conn = sqlite3.connect(str(tmp_path), timeout=30)
        try:
            source_conn.backup(target_conn)
        finally:
            target_conn.close()
            source_conn.close()

        os.chmod(tmp_path, 0o600)
        verify_backup(tmp_path)
        os.replace(tmp_path, target)
        os.chmod(target, 0o600)
        return target
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Restore a verified backup to a separate file. The live database is "
            "not modified by this command."
        )
    )
    parser.add_argument("--backup", required=True, type=Path, help="source backup")
    parser.add_argument(
        "--target",
        type=Path,
        help="restored database path (default: restored-<timestamp>.db in CWD)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="explicitly allow replacing an existing target file",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    target = args.target
    if target is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        target = Path.cwd() / f"restored-{stamp}.db"

    try:
        restored = restore_database(
            args.backup, target, overwrite=args.overwrite
        )
    except (BackupVerificationError, RestoreError, sqlite3.Error, OSError) as exc:
        print(f"Restore failed: {exc}", file=sys.stderr)
        return 1

    print(f"Restored database: {restored}")
    print("Verify the restored copy before switching the service to it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
