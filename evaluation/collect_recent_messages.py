#!/usr/bin/env python3
"""Collect the most recent messages of one Telegram chat for offline review.

The tool is deliberately separate from the main application: it never starts the
runner, event handlers, LLM workers, or background tasks, and it never reads or
writes the application SQLite database, history checkpoints, or
``config/chats.txt``.

Only an explicit live run connects to Telegram. The resulting CSV contains two
columns, ``sample_id`` and ``text_redacted``, with synthetic identifiers
(``HIST000001``, ``HIST000002``, ...). Chat/message ids and message metadata are
never written. Links, e-mail addresses, phone numbers, and ``@username``
mentions are replaced by markers; automatic redaction is conservative and does
not detect every possible personal name, so review the exported text before
using it as an evaluation set.

Default output:
``%LOCALAPPDATA%\\referral_finder\\evaluation\\recent_messages.csv``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.config import Config, load_config
from referral_finder.telegram_client import create_client

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 1000
DEFAULT_FILENAME = "recent_messages.csv"
CSV_FIELDS: Tuple[str, ...] = ("sample_id", "text_redacted")
STATUS_OK = "ok"

LINK_MARKER = "[ССЫЛКА]"
EMAIL_MARKER = "[EMAIL]"
PHONE_MARKER = "[ТЕЛЕФОН]"
USERNAME_MARKER = "[USERNAME]"

_LINK = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_TELEGRAM_LINK = re.compile(
    r"(?i)\b(?:t\.me|telegram\.me|telegram\.dog|tg://)\S*"
)
_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_USERNAME = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
_DIGITS = re.compile(r"\D")


class CollectionError(RuntimeError):
    """Raised when the collection cannot be completed."""


@dataclass(frozen=True)
class CollectedMessages:
    """Messages examined in the requested window and their redacted texts."""

    examined: int
    texts: Tuple[str, ...]

    @property
    def exported(self) -> int:
        return len(self.texts)

    @property
    def skipped(self) -> int:
        return self.examined - len(self.texts)


@dataclass(frozen=True)
class CollectionSummary:
    """Outcome reported to the CLI."""

    examined: int
    exported: int
    skipped: int
    output_path: Path
    status: str = STATUS_OK


def default_output_dir() -> Path:
    """Return the default export directory outside the repository."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "referral_finder" / "evaluation"
    return Path.home() / ".local" / "share" / "referral_finder" / "evaluation"


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _redact_phone(match: "re.Match[str]") -> str:
    digits = _DIGITS.sub("", match.group(0))
    if 10 <= len(digits) <= 15:
        return PHONE_MARKER
    return match.group(0)


def redact_text(text: str) -> str:
    """Replace direct-contact data and links, preserving surrounding text."""
    redacted = _LINK.sub(LINK_MARKER, text)
    redacted = _TELEGRAM_LINK.sub(LINK_MARKER, redacted)
    redacted = _EMAIL.sub(EMAIL_MARKER, redacted)
    redacted = _PHONE.sub(_redact_phone, redacted)
    redacted = _USERNAME.sub(USERNAME_MARKER, redacted)
    return redacted


async def collect_recent_messages(client, chat_id: int, limit: int) -> CollectedMessages:
    """Read at most ``limit`` newest messages and keep incoming text ones.

    The Telegram API returns the newest messages first; exported texts are
    reversed so the result is oldest-to-newest within the fetched window. The
    scan is bounded: when fewer than ``limit`` messages have usable text, the
    tool does not read older history to compensate.
    """
    if limit <= 0:
        raise CollectionError("limit must be a positive integer")

    examined = 0
    texts = []
    async for message in client.iter_messages(chat_id, limit=limit):
        examined += 1
        if getattr(message, "out", False):
            continue
        text = getattr(message, "raw_text", None)
        if text is None:
            continue
        text = str(text)
        if not text.strip():
            continue
        texts.append(redact_text(text))

    texts.reverse()
    return CollectedMessages(examined=examined, texts=tuple(texts))


def write_csv(path: Path, texts: Sequence[str]) -> None:
    """Write redacted texts with synthetic ids, preserving their order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for index, text in enumerate(texts, start=1):
            writer.writerow(
                {
                    "sample_id": f"HIST{index:06d}",
                    "text_redacted": text,
                }
            )


async def _close_client(client) -> None:
    """Best-effort disconnect, never hiding the original failure."""
    try:
        is_connected = getattr(client, "is_connected", None)
        connected = bool(is_connected()) if callable(is_connected) else True
    except Exception:
        connected = True

    if not connected:
        return
    try:
        await client.disconnect()
    except Exception:
        logger.debug("Failed to close the Telegram connection", exc_info=True)


async def run_live_collection(
    config: Config,
    chat_id: int,
    limit: int,
    output_path: Path,
    *,
    client_factory=None,
) -> CollectionSummary:
    """Connect, collect the requested window, write the CSV, always disconnect."""
    factory = client_factory if client_factory is not None else create_client
    client = factory(config)
    try:
        await client.start()
        collected = await collect_recent_messages(client, chat_id, limit)
        write_csv(output_path, collected.texts)
    finally:
        await _close_client(client)

    return CollectionSummary(
        examined=collected.examined,
        exported=collected.exported,
        skipped=collected.skipped,
        output_path=output_path,
    )


def load_telegram_settings() -> Config:
    """Load Telegram settings without reading ``config/chats.txt``.

    The application configuration requires a chat file, but this tool works on a
    single explicit chat id. Pointing the loader at the OS null device keeps the
    chat list empty and leaves the user's real chat file untouched.
    """
    return load_config(chats_file=Path(os.devnull))


def _resolve_output_path(output: Optional[Path]) -> Path:
    if output is None:
        return default_output_dir() / DEFAULT_FILENAME
    path = Path(output).expanduser()
    if path.is_dir():
        return path / DEFAULT_FILENAME
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect up to --limit recent messages of one Telegram chat and "
            "write an anonymized CSV for offline classifier evaluation. "
            "Requires --live to connect to Telegram."
        )
    )
    parser.add_argument(
        "--chat-id",
        required=True,
        type=int,
        help="numeric Telegram chat id to read (only this chat is contacted)",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=DEFAULT_LIMIT,
        help=(
            "maximum number of recent messages to examine, not text-only "
            f"messages (default: {DEFAULT_LIMIT})"
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="allow a real Telegram connection (without it nothing is fetched)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "CSV file path (or existing directory); default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation\\recent_messages.csv"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.live:
        print("Статус: ошибка (требуется --live)", file=sys.stderr)
        return 2

    logging.getLogger("telethon").setLevel(logging.CRITICAL)
    output_path = _resolve_output_path(args.output).resolve()

    try:
        config = load_telegram_settings()
        summary = asyncio.run(
            run_live_collection(
                config, args.chat_id, args.limit, output_path
            )
        )
    except Exception as exc:
        print(f"Статус: ошибка ({type(exc).__name__})", file=sys.stderr)
        return 1

    print(f"Просмотрено: {summary.examined}")
    print(f"Экспортировано: {summary.exported}")
    print(f"Пропущено: {summary.skipped}")
    print(f"CSV: {summary.output_path}")
    print(f"Статус: {summary.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
