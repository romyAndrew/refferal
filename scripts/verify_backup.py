#!/usr/bin/env python3
"""Read-only verification of a referral-finder SQLite backup.

Checks that the file opens, passes ``PRAGMA quick_check``, contains the expected
tables, and reports aggregate counters for messages, AI analysis, history sync,
bootstrap state, notifications, digests and the API-request budget.

The report is intentionally aggregate-only: it never prints message text,
usernames, tokens, secrets, or the full chat list.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REQUIRED_TABLES = (
    "messages",
    "message_classifications",
    "message_ai_analysis",
    "message_prefilter",
    "message_notifications",
    "alert_digest_state",
    "alert_digest_slot",
    "alert_digest_item",
    "chat_sync_state",
    "ai_bootstrap_state",
    "ai_bootstrap_item",
    "api_request_budget",
)


class BackupVerificationError(RuntimeError):
    """Raised when the backup is missing, corrupt, or has an unusable schema."""


def _table_names(conn: sqlite3.Connection) -> set:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def _count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _group_counts(
    conn: sqlite3.Connection, table: str, column: str
) -> Dict[str, int]:
    rows = conn.execute(
        f"SELECT {column}, COUNT(*) FROM {table} GROUP BY {column} "
        f"ORDER BY {column}"
    )
    return {str(row[0]): int(row[1]) for row in rows}


def verify_backup(path: Path) -> dict:
    """Verify ``path`` and return an aggregate-only report.

    Raises :class:`BackupVerificationError` for a missing/corrupt database or a
    missing required table. The database is opened strictly read-only.
    """
    db_path = Path(path)
    if not db_path.is_file():
        raise BackupVerificationError(f"backup file does not exist: {db_path}")

    uri = db_path.resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=30)
    except sqlite3.Error as exc:
        raise BackupVerificationError(
            f"cannot open SQLite backup: {exc}"
        ) from exc

    try:
        conn.execute("PRAGMA query_only = ON")
        quick = [str(row[0]) for row in conn.execute("PRAGMA quick_check")]
        if quick != ["ok"]:
            detail = "; ".join(quick[:5]) or "no result"
            raise BackupVerificationError(f"quick_check failed: {detail}")

        tables = _table_names(conn)
        missing = [table for table in REQUIRED_TABLES if table not in tables]
        if missing:
            raise BackupVerificationError(
                "required table(s) missing: " + ", ".join(missing)
            )

        ai_status = _group_counts(conn, "message_ai_analysis", "status")
        notification_status = _group_counts(
            conn, "message_notifications", "status"
        )
        bootstrap_status = _group_counts(conn, "ai_bootstrap_state", "status")
        digest_status = _group_counts(conn, "alert_digest_slot", "status")

        sync_row = conn.execute(
            "SELECT COUNT(*), MAX(updated_at_utc) FROM chat_sync_state"
        ).fetchone()
        bootstrap_totals = conn.execute(
            "SELECT COALESCE(SUM(selected_count), 0), "
            "COALESCE(SUM(available_count), 0) FROM ai_bootstrap_state"
        ).fetchone()
        budget_row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(used), 0) FROM api_request_budget"
        ).fetchone()

        return {
            "path": str(db_path),
            "quick_check": "ok",
            "tables": {table: _count(conn, table) for table in REQUIRED_TABLES},
            "ai_status": ai_status,
            "history_sync": {
                "chats_with_checkpoint": int(sync_row[0]),
                "latest_updated_at_utc": (
                    None if sync_row[1] is None else int(sync_row[1])
                ),
            },
            "bootstrap": {
                "status": bootstrap_status,
                "selected_total": int(bootstrap_totals[0]),
                "available_total": int(bootstrap_totals[1]),
            },
            "notifications": {"status": notification_status},
            "digest": {"slot_status": digest_status},
            "api_budget": {
                "days": int(budget_row[0]),
                "used_total": int(budget_row[1]),
            },
        }
    except sqlite3.Error as exc:
        raise BackupVerificationError(f"cannot read SQLite backup: {exc}") from exc
    finally:
        conn.close()


def format_report(report: dict) -> List[str]:
    lines = [
        "Backup verification: OK",
        f"Database: {report['path']}",
        f"quick_check: {report['quick_check']}",
        "",
        "Table row counts:",
    ]
    for table, count in sorted(report["tables"].items()):
        lines.append(f"  {table}: {count}")

    lines.extend(
        [
            "",
            "AI analysis by status: "
            + (", ".join(f"{k}={v}" for k, v in report["ai_status"].items()) or "none"),
            "History sync: "
            f"chats_with_checkpoint={report['history_sync']['chats_with_checkpoint']}, "
            f"latest_updated_at_utc={report['history_sync']['latest_updated_at_utc']}",
            "Bootstrap: "
            f"status={report['bootstrap']['status']}, "
            f"selected_total={report['bootstrap']['selected_total']}, "
            f"available_total={report['bootstrap']['available_total']}",
            "Notifications by status: "
            + (
                ", ".join(
                    f"{k}={v}" for k, v in report["notifications"]["status"].items()
                )
                or "none"
            ),
            "Digest slots by status: "
            + (
                ", ".join(
                    f"{k}={v}" for k, v in report["digest"]["slot_status"].items()
                )
                or "none"
            ),
            "API budget: "
            f"days={report['api_budget']['days']}, "
            f"used_total={report['api_budget']['used_total']}",
        ]
    )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only integrity and aggregate-state check for a referral-finder "
            "SQLite backup. No message text, usernames or chat list is printed."
        )
    )
    parser.add_argument("--db", required=True, type=Path, help="backup database")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = verify_backup(args.db)
    except (BackupVerificationError, sqlite3.Error, OSError) as exc:
        print(f"Backup verification failed: {exc}", file=sys.stderr)
        return 1

    for line in format_report(report):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
