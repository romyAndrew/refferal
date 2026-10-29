"""Explicit recovery of alerts missing for already saved AI results.

This command never calls the LLM and never scans/analyses message text. It reads
``message_ai_analysis`` rows with ``status='ok'``, ``category='referral_request'``
and ``relevant=1`` that have no row in ``message_notifications``.

Without ``--live`` it only prints the number of candidates. Live delivery is
scoped by ``--chat-id``/``--message-id`` or the explicit ``--all-chats`` flag so
a whole working database is never swept by accident. Existing ``sent``,
``failed`` and ``pending`` notification rows are left untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..config import ConfigError, load_alert_config
from ..storage import MessageStore
from .notifications import AlertBotClient, AlertNotifier, NotificationError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m referral_finder.llm.recover_alerts",
        description=(
            "Recover missing referral alerts from saved AI results only "
            "(no LLM calls). Dry-run unless --live is supplied."
        ),
    )
    parser.add_argument(
        "--db", required=True, type=Path, help="existing SQLite database"
    )
    parser.add_argument(
        "--chat-id",
        action="append",
        type=int,
        default=None,
        help="limit recovery to this chat id (repeatable)",
    )
    parser.add_argument(
        "--message-id",
        action="append",
        type=int,
        default=None,
        help="limit recovery to this message id (repeatable)",
    )
    parser.add_argument(
        "--all-chats",
        action="store_true",
        help="required for --live without --chat-id/--message-id",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="maximum candidates to process (default 25)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="actually send; without this flag nothing is sent",
    )
    return parser


def run(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit < 1:
        print("error=--limit must be at least 1", file=sys.stderr)
        return 2
    if not args.db.is_file():
        print("error=database not found; nothing was sent", file=sys.stderr)
        return 2
    if args.live and not (
        args.all_chats or args.chat_id is not None or args.message_id is not None
    ):
        print(
            "error=live recovery requires --chat-id, --message-id or --all-chats",
            file=sys.stderr,
        )
        return 2

    try:
        settings = load_alert_config() if args.live else None
    except ConfigError as exc:
        print(f"error={exc}", file=sys.stderr)
        return 2
    if args.live:
        if settings is None or not settings.enabled:
            print("error=ALERTS_ENABLED is not true", file=sys.stderr)
            return 2
        if settings.bot_token is None or settings.chat_id is None:
            print("error=alert bot configuration is incomplete", file=sys.stderr)
            return 2

    store = MessageStore(args.db)
    try:
        candidates = store.list_missing_referral_notifications(
            args.limit,
            chat_ids=args.chat_id,
            message_ids=args.message_id,
        )
        if not args.live:
            print(f"mode=dry_run candidates={len(candidates)}")
            return 0

        client = AlertBotClient(settings.bot_token, settings.chat_id)
        notifier = AlertNotifier(store, client)
        recovered = asyncio.run(
            notifier.recover_missing(
                limit=args.limit,
                chat_ids=args.chat_id,
                message_ids=args.message_id,
            )
        )
        print(f"mode=live candidates={len(candidates)} recovered={recovered}")
        return 0
    except (NotificationError, ConfigError) as exc:
        print(f"error={exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - no secrets/traceback by default
        print(f"error={type(exc).__name__}", file=sys.stderr)
        return 2
    finally:
        store.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
