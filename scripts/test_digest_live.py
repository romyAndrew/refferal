#!/usr/bin/env python3
"""Safe manual end-to-end check of the fixed-slot Telegram digest.

The script never writes to the working database: it copies the SQLite database
through the SQLite backup API (which includes committed WAL content) into a
temporary directory and operates only on that copy.

Without ``--live`` it performs a dry run with an in-memory recording client.
With ``--live`` it validates ALERT_* configuration and sends exactly one test
digest through the existing Bot API client. It then simulates a restart on the
same test database and verifies that the delivered slot is not sent again.

No Telegram API, Bot API, or DeepSeek call happens at import time. The script
prints no bot token, API key, or original message text.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.config import (
    DEFAULT_DB_PATH,
    ConfigError,
    load_alert_config,
    resolve_environment,
)
from referral_finder.llm.digest import (
    DIGEST_CATEGORIES,
    AlertDigestWorker,
    next_due_slot,
)
from referral_finder.llm.notifications import (
    AlertBotClient,
    NotificationError,
    chat_display_name,
    escape_html,
    truncate_quote,
)
from referral_finder.storage import MessageStore

TEST_TITLE = "ТЕСТ · Referral Finder: сводка"


class RecordingClient:
    """Record outgoing texts and optionally forward them to a real client."""

    def __init__(self, inner=None):
        self.inner = inner
        self.texts = []

    def send_message(self, text, parse_mode=None):
        self.texts.append(text)
        if self.inner is not None:
            if parse_mode:
                self.inner.send_message(text, parse_mode=parse_mode)
            else:
                self.inner.send_message(text)


class NoSendClient:
    def send_message(self, text, parse_mode=None):
        raise AssertionError("digest was resent after restart")


def default_source_db() -> Path:
    env = resolve_environment()
    return Path(env.get("DB_PATH") or DEFAULT_DB_PATH).expanduser()


def copy_database(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"source database does not exist: {source}")
    source_conn = sqlite3.connect(str(source))
    destination_conn = sqlite3.connect(str(destination))
    try:
        source_conn.backup(destination_conn)
    finally:
        destination_conn.close()
        source_conn.close()


def choose_digest_message(store: MessageStore, chat_id: int):
    placeholders = ",".join("?" for _ in DIGEST_CATEGORIES)
    return store._conn.execute(
        f"""
        SELECT a.chat_id, a.message_id, a.analyzed_at_utc, m.date_utc,
               m.text, m.message_url, m.chat_title, m.chat_username,
               a.category
        FROM message_ai_analysis a
        JOIN messages m
          ON m.chat_id = a.chat_id AND m.message_id = a.message_id
        WHERE a.status = 'ok'
          AND a.relevant = 1
          AND a.category IN ({placeholders})
          AND a.chat_id = ?
          AND m.text IS NOT NULL
        ORDER BY a.analyzed_at_utc DESC, a.message_id DESC
        LIMIT 1
        """,
        (*DIGEST_CATEGORIES, int(chat_id)),
    ).fetchone()


def prepare_test_copy(store: MessageStore, chat_id: int, message_id: int, slot):
    """Reset ONLY the isolated copy so one known message is ready to send."""
    conn = store._conn
    conn.execute("DELETE FROM alert_digest_slot")
    conn.execute(
        "DELETE FROM alert_digest_item WHERE chat_id = ? AND message_id = ?",
        (int(chat_id), int(message_id)),
    )
    conn.execute(
        """
        INSERT INTO alert_digest_state (
            id, activated_at_utc, next_due_at_utc, last_sent_at_utc,
            last_slot_id, last_slot_end_utc, last_error, updated_at_utc
        )
        VALUES (1, ?, ?, NULL, NULL, NULL, NULL, ?)
        ON CONFLICT(id) DO UPDATE SET
            activated_at_utc = excluded.activated_at_utc,
            next_due_at_utc = excluded.next_due_at_utc,
            last_sent_at_utc = NULL,
            last_slot_id = NULL,
            last_slot_end_utc = NULL,
            last_error = NULL,
            updated_at_utc = excluded.updated_at_utc
        """,
        (int(slot.period_start_utc), int(slot.slot_end_utc), int(slot.slot_end_utc)),
    )
    conn.commit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Copy the SQLite DB safely, force one digest slot in the copy, "
            "verify links/quotes/splitting, and optionally send one test digest."
        )
    )
    parser.add_argument(
        "--source-db",
        type=Path,
        default=None,
        help="working SQLite DB (default: DB_PATH or data/messages.db)",
    )
    parser.add_argument(
        "--chat-id",
        type=int,
        required=True,
        help="configured test chat id containing a digest-eligible result",
    )
    parser.add_argument(
        "--chat-title",
        default=None,
        help="optional title override for the isolated copy only",
    )
    parser.add_argument(
        "--chat-username",
        default=None,
        help="optional public username override for the isolated copy only",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=4000,
        help="safe Telegram message chunk size (default: 4000)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="actually send one test digest through the Bot API",
    )
    parser.add_argument(
        "--expect-chat-id",
        type=int,
        default=None,
        help="required with --live: expected ALERT_CHAT_ID recipient",
    )
    return parser


async def run(args) -> int:
    source = (args.source_db or default_source_db()).expanduser()
    test_dir = Path(tempfile.mkdtemp(prefix="referral_digest_live_"))
    test_db = test_dir / "messages_test.db"
    copy_database(source, test_db)

    store = MessageStore(test_db)
    try:
        row = choose_digest_message(store, args.chat_id)
        if row is None:
            print(
                "No successful relevant digest-eligible message was found for "
                f"chat_id={args.chat_id} in the source database.",
                file=sys.stderr,
            )
            return 2

        (
            chat_id,
            message_id,
            analyzed_at,
            date_utc,
            text,
            message_url,
            title,
            username,
            category,
        ) = row
        if args.chat_title is not None or args.chat_username is not None:
            store._conn.execute(
                """
                UPDATE messages
                SET chat_title = COALESCE(?, chat_title),
                    chat_username = COALESCE(?, chat_username)
                WHERE chat_id = ? AND message_id = ?
                """,
                (
                    args.chat_title,
                    args.chat_username,
                    int(chat_id),
                    int(message_id),
                ),
            )
            store._conn.commit()
            refreshed = store.fetch_alert_message(chat_id, message_id) or {}
            title = refreshed.get("chat_title")
            username = refreshed.get("chat_username")

        slot = next_due_slot(int(analyzed_at))
        prepare_test_copy(store, chat_id, message_id, slot)

        inner = None
        if args.live:
            if args.expect_chat_id is None:
                print(
                    "Error: --live requires --expect-chat-id.",
                    file=sys.stderr,
                )
                return 2
            settings = load_alert_config()
            if not settings.enabled:
                print("Error: ALERTS_ENABLED must be true for --live.", file=sys.stderr)
                return 2
            if settings.chat_id is None:
                print("Error: ALERT_CHAT_ID is not configured.", file=sys.stderr)
                return 2
            if int(args.expect_chat_id) != int(settings.chat_id):
                print(
                    "Error: --expect-chat-id does not match ALERT_CHAT_ID.",
                    file=sys.stderr,
                )
                return 2
            inner = AlertBotClient(settings.bot_token, settings.chat_id)
            print(f"Recipient verified: ALERT_CHAT_ID={settings.chat_id}")

        client = RecordingClient(inner)
        worker = AlertDigestWorker(
            store,
            client,
            max_chars=args.max_chars,
            clock=lambda: slot.slot_end_utc,
            title=TEST_TITLE,
        )
        result = await worker.run_once()
        if result.status != "sent":
            print(
                f"Error: digest was not sent (status={result.status}).",
                file=sys.stderr,
            )
            return 1

        combined = "\n".join(client.texts)
        expected_link = message_url or ""
        display = chat_display_name(
            {"chat_title": title, "chat_username": username}
        )
        expected_quote = escape_html(truncate_quote(text))
        checks = {
            "category": str(category) in combined,
            "chat title": bool(title or username)
            and escape_html(display) in combined,
            "message link": bool(expected_link) and expected_link in combined,
            "quote": bool(expected_quote) and expected_quote in combined,
            "test marker": "ТЕСТ" in combined,
        }
        missing = [name for name, ok in checks.items() if not ok]
        if missing:
            print(
                "Verification failed: " + ", ".join(missing),
                file=sys.stderr,
            )
            if not (title or username):
                print(
                    "Hint: pass --chat-title for this isolated test copy.",
                    file=sys.stderr,
                )
            return 1

        restarted = AlertDigestWorker(
            store,
            NoSendClient(),
            max_chars=args.max_chars,
            clock=lambda: slot.slot_end_utc,
            title=TEST_TITLE,
        )
        restart_result = await restarted.run_once()
        if restart_result.status not in ("not_due", "empty"):
            print(
                "Error: restart check did not skip the delivered digest "
                f"(status={restart_result.status}).",
                file=sys.stderr,
            )
            return 1
        if not store.alert_digest_item_sent(chat_id, message_id):
            print(
                "Error: selected message was not recorded as delivered.",
                file=sys.stderr,
            )
            return 1

        mode = "live" if args.live else "dry-run"
        print(f"Mode: {mode}")
        print(f"Test database: {test_db}")
        print(f"Slot: {slot.slot_id}")
        print(f"Digest parts sent: {result.parts}")
        print(f"Messages in digest: {result.messages}")
        print(f"Restart check: {restart_result.status}")
        print("Verification: category, chat title, message link, quote, test marker")
        if not args.live:
            print("Dry run only; add --live to send one test digest.")
        return 0
    finally:
        store.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(run(args))
    except (ConfigError, NotificationError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        print(f"SQLite error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
