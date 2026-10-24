#!/usr/bin/env python3
"""Diagnostic CLI for the Telegram alert bot (Bot API only).

Without ``--live`` this script performs no network requests. With ``--live``:

* ``--get-updates`` reads pending Bot API updates and prints only numeric chat
  ids (send ``/start`` to the bot first);
* ``--send-test`` sends exactly one test message to the explicitly configured
  ``ALERT_CHAT_ID``.

The bot token and message texts are never printed. The user Telethon session is
not used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.config import ConfigError, load_alert_config
from referral_finder.llm.notifications import (
    AlertBotClient,
    NotificationError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check the alert Telegram bot. No HTTP request is made without "
            "--live. Message texts and the bot token are never printed."
        )
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="required explicit opt-in before any Bot API request",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--get-updates",
        action="store_true",
        help="read pending updates and print numeric chat ids only",
    )
    action.add_argument(
        "--send-test",
        action="store_true",
        help="send exactly one test message to ALERT_CHAT_ID",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.live:
        print(
            "Error: refusing to run without --live; no requests were made.",
            file=sys.stderr,
        )
        return 2
    if not args.get_updates and not args.send_test:
        print(
            "Error: choose --get-updates or --send-test.",
            file=sys.stderr,
        )
        return 2

    try:
        settings = load_alert_config()
        client = AlertBotClient(settings.bot_token, settings.chat_id)
        if args.send_test:
            client.send_test_message()
            print("Test notification sent.")
        else:
            chat_ids = client.get_chat_ids()
            if not chat_ids:
                print(
                    "No chat IDs found. Send /start to the bot, then retry "
                    "--get-updates."
                )
            else:
                print("Chat IDs found:")
                for chat_id in chat_ids:
                    print(chat_id)
    except (ConfigError, NotificationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
