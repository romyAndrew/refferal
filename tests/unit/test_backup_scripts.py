"""Offline tests for the SQLite backup, verification, and restore scripts."""

from __future__ import annotations

import importlib.util
import os
import sqlite3
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
SECRET_TEXT = "SECRET_MESSAGE_TEXT_9f8e7d"
SECRET_USERNAME = "secret_username_123"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


backup_script = _load("backup_db", "backup_db.py")
verify_script = _load("verify_backup", "verify_backup.py")
restore_script = _load("restore_db", "restore_db.py")

FIXED = datetime(2026, 10, 29, 4, 0, tzinfo=timezone.utc)


def _seed(path: Path) -> MessageStore:
    store = MessageStore(path)
    store.save(
        IncomingMessage(
            chat_id=-1001234567890,
            message_id=1,
            date_utc=1_700_000_000,
            received_at_utc=1_700_000_000,
            text=SECRET_TEXT,
            sender_id=7,
            sender_username=SECRET_USERNAME,
            chat_title="Secret chat title",
        )
    )
    return store


def _touch(path: Path, moment: datetime) -> Path:
    path.write_bytes(b"placeholder")
    return path


def test_online_backup_copies_while_source_connection_is_open(tmp_path):
    source = tmp_path / "messages.db"
    store = _seed(source)
    try:
        backup = backup_script.create_backup(
            source, tmp_path / "backups", now=FIXED
        )
        # The source connection stays open: this is the "application running" case.
        assert store.count() == 1
        assert backup.is_file()
        report = verify_script.verify_backup(backup)
        assert report["quick_check"] == "ok"
        assert report["tables"]["messages"] == 1
    finally:
        store.close()


def test_online_backup_includes_committed_wal_content(tmp_path):
    source = tmp_path / "messages.db"
    store = MessageStore(source)
    try:
        # Keep a committed row in the WAL while the application connection is
        # still open. A plain copy of only messages.db would miss this row.
        store._conn.execute("PRAGMA journal_mode=WAL")
        store.save(
            IncomingMessage(
                chat_id=-1001,
                message_id=1,
                date_utc=1_700_000_000,
                received_at_utc=1_700_000_000,
                text="wal content",
                sender_id=7,
            )
        )
        assert (tmp_path / "messages.db-wal").exists()

        backup = backup_script.create_backup(
            source, tmp_path / "backups", now=FIXED
        )
        report = verify_script.verify_backup(backup)
        assert report["tables"]["messages"] == 1
    finally:
        store.close()


def test_backup_filenames_are_unique_and_permissions_are_private(tmp_path):
    source = tmp_path / "messages.db"
    store = _seed(source)
    try:
        first = backup_script.create_backup(
            source, tmp_path / "backups", now=FIXED
        )
        second = backup_script.create_backup(
            source, tmp_path / "backups", now=FIXED
        )
        assert first != second
        assert first.is_file() and second.is_file()
        assert "SECRET" not in first.name
        if os.name == "posix":
            assert stat.S_IMODE(first.stat().st_mode) == 0o600
            assert stat.S_IMODE((tmp_path / "backups").stat().st_mode) == 0o700
    finally:
        store.close()


def test_verify_rejects_corrupt_file(tmp_path, capsys):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not a SQLite database")

    with pytest.raises(verify_script.BackupVerificationError):
        verify_script.verify_backup(corrupt)

    assert verify_script.main(["--db", str(corrupt)]) == 1
    captured = capsys.readouterr()
    assert "failed" in captured.err.lower()


def test_verify_rejects_missing_required_tables(tmp_path):
    path = tmp_path / "empty.db"
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE messages (chat_id INTEGER, message_id INTEGER)")
    conn.commit()
    conn.close()

    with pytest.raises(verify_script.BackupVerificationError, match="required table"):
        verify_script.verify_backup(path)


def test_verify_output_contains_counts_but_no_message_content(
    tmp_path, capsys
):
    source = tmp_path / "messages.db"
    store = _seed(source)
    try:
        backup = backup_script.create_backup(
            source, tmp_path / "backups", now=FIXED
        )
    finally:
        store.close()

    assert verify_script.main(["--db", str(backup)]) == 0
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "messages: 1" in captured.out
    assert SECRET_TEXT not in output
    assert SECRET_USERNAME not in output
    assert "Secret chat title" not in output
    assert "-1001234567890" not in output


def test_rotation_keeps_daily_and_weekly_windows(tmp_path):
    dest = tmp_path / "backups"
    dest.mkdir()
    newest = _touch(dest / "messages-20261029-040000-000000.db", FIXED)
    previous_day = _touch(
        dest / "messages-20261028-040000-000000.db", FIXED
    )
    same_week = _touch(dest / "messages-20261027-040000-000000.db", FIXED)
    previous_week = _touch(
        dest / "messages-20261020-040000-000000.db", FIXED
    )
    old_1 = _touch(dest / "messages-20261013-040000-000000.db", FIXED)
    old_2 = _touch(dest / "messages-20261006-040000-000000.db", FIXED)
    unrelated = dest / "do-not-delete.txt"
    unrelated.write_text("operator file", encoding="utf-8")

    removed = backup_script.rotate_backups(
        dest, keep_daily=2, keep_weekly=2
    )

    assert newest.exists() and previous_day.exists() and previous_week.exists()
    assert not same_week.exists()
    assert not old_1.exists() and not old_2.exists()
    assert unrelated.exists()
    assert set(removed) == {same_week, old_1, old_2}


def test_failed_integrity_check_does_not_delete_old_backup(tmp_path):
    source = tmp_path / "messages.db"
    store = _seed(source)
    dest = tmp_path / "backups"
    dest.mkdir()
    old = _touch(dest / "messages-20261028-040000-000000.db", FIXED)
    try:
        original = backup_script._verify_integrity
        backup_script._verify_integrity = lambda _path: (_ for _ in ()).throw(
            backup_script.BackupError("synthetic corruption")
        )
        try:
            with pytest.raises(backup_script.BackupError):
                backup_script.create_backup(source, dest, now=FIXED)
        finally:
            backup_script._verify_integrity = original
    finally:
        store.close()

    assert old.exists()
    assert old.read_bytes() == b"placeholder"


def test_main_does_not_rotate_when_backup_creation_fails(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "messages.db"
    source.write_bytes(b"source placeholder")
    dest = tmp_path / "backups"
    dest.mkdir()
    old = _touch(dest / "messages-20261028-040000-000000.db", FIXED)

    def fail(*_args, **_kwargs):
        raise backup_script.BackupError("synthetic backup failure")

    monkeypatch.setattr(backup_script, "create_backup", fail)
    exit_code = backup_script.main(
        ["--db", str(source), "--dest", str(dest)]
    )

    assert exit_code == 1
    assert old.exists()
    assert "failed" in capsys.readouterr().err.lower()


def test_restore_defaults_to_new_file_and_refuses_overwrite(tmp_path):
    source = tmp_path / "messages.db"
    store = _seed(source)
    try:
        backup = backup_script.create_backup(
            source, tmp_path / "backups", now=FIXED
        )
    finally:
        store.close()

    target = tmp_path / "restored.db"
    restored = restore_script.restore_database(backup, target)
    assert restored == target
    assert verify_script.verify_backup(restored)["tables"]["messages"] == 1

    with pytest.raises(restore_script.RestoreError):
        restore_script.restore_database(backup, target)

    replaced = restore_script.restore_database(backup, target, overwrite=True)
    assert replaced == target
