"""Chats the owner uses to test the bot by sending messages himself.

Messages from these chats are still collected, analysed and alerted on (that
is how the pipeline is tested), but they are kept out of everything that
describes real traffic: the digest ("сводка"), the daily summary, the
dashboard and the annotation sample.

Configured with ``TEST_CHATS`` (semicolon- or newline-separated). An entry is
either a numeric chat id or a chat title. Titles are compared by their words
only: case, punctuation, underscores, emoji and extra spaces are ignored, so
"Referral_Test 🧪" matches "referral test". An optional ``title:`` prefix is
accepted. Without the variable the defaults below apply; ``TEST_CHATS=``
(empty) disables the exclusion.

Check what is excluded in a real database::

    python -m referral_finder.selftest_chats
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

TEST_CHATS_ENV = "TEST_CHATS"
DEFAULT_TEST_CHATS = ("referral test", "referral test super group")


def _norm(title: str) -> str:
    """Words of a title, lower-case: punctuation, ``_`` and emoji are dropped."""
    return re.sub(r"[\W_]+", " ", str(title).casefold()).strip()


class SelfTestChats:
    """Matches a chat by id or by title against the configured test chats."""

    def __init__(self, titles: Iterable[str] = (), ids: Iterable[int] = ()):
        self.titles = frozenset(_norm(t) for t in titles if str(t).strip())
        self.ids = frozenset(int(i) for i in ids)

    @classmethod
    def parse(cls, raw: Optional[str]) -> "SelfTestChats":
        if raw is None:
            return cls(DEFAULT_TEST_CHATS)
        titles, ids = [], []
        for entry in re.split(r"[;\n]", raw):
            entry = entry.strip()
            if not entry:
                continue
            if entry.lower().startswith("title:"):
                titles.append(entry[6:])
            elif re.fullmatch(r"-?\d+", entry):
                ids.append(int(entry))
            else:
                titles.append(entry)
        return cls(titles, ids)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "SelfTestChats":
        return cls.parse(env.get(TEST_CHATS_ENV))

    def __bool__(self) -> bool:
        return bool(self.titles or self.ids)

    def __repr__(self) -> str:
        return f"SelfTestChats(titles={sorted(self.titles)!r}, ids={sorted(self.ids)!r})"

    def matches(self, chat_id: Optional[int] = None, title: Optional[str] = None) -> bool:
        if chat_id is not None and int(chat_id) in self.ids:
            return True
        return title is not None and _norm(title) in self.titles

    def chat_ids_in(self, conn) -> Tuple[int, ...]:
        """Ids of stored chats that are test chats (any stored title matches)."""
        if not self:
            return ()
        found = set(self.ids)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        if "chat_title" not in columns:  # old/minimal schema: ids only
            return tuple(sorted(found))
        for chat_id, title in conn.execute(
            "SELECT DISTINCT chat_id, chat_title FROM messages WHERE chat_title IS NOT NULL"
        ):
            if self.matches(chat_id, title):
                found.add(int(chat_id))
        return tuple(sorted(found))


def report_lines(conn, test_chats: SelfTestChats, setting: Optional[str]) -> List[str]:
    """Human-readable check: every stored chat, and which ones are excluded."""
    if setting is None:
        shown = "по умолчанию (" + "; ".join(DEFAULT_TEST_CHATS) + ")"
    elif not setting.strip():
        shown = "пусто — тестовых чатов нет, все чаты считаются настоящими"
    else:
        shown = setting.strip()
    lines = [f"TEST_CHATS: {shown}", ""]
    rows = conn.execute(
        "SELECT chat_id, MAX(chat_title), COUNT(*) FROM messages "
        "GROUP BY chat_id ORDER BY COUNT(*) DESC"
    ).fetchall()
    excluded = set(test_chats.chat_ids_in(conn))
    if not rows:
        lines.append("В базе пока нет сообщений.")
    for chat_id, title, count in rows:
        mark = "[ТЕСТ] " if int(chat_id) in excluded else "       "
        note = " — не входит в аналитику и сводки" if int(chat_id) in excluded else ""
        lines.append(f"{mark}{title or 'без названия'} (id {chat_id}): {count} сообщ.{note}")
    found_titles = {
        _norm(t)
        for (t,) in conn.execute(
            "SELECT DISTINCT chat_title FROM messages WHERE chat_title IS NOT NULL"
        )
    }
    stored_ids = {int(r[0]) for r in rows}
    missing = [t for t in sorted(test_chats.titles) if t not in found_titles]
    missing += [str(i) for i in sorted(test_chats.ids) if i not in stored_ids]
    lines.append("")
    lines.append(f"Исключено чатов: {len(excluded)}")
    for item in missing:
        lines.append(
            f"Внимание: тестовый чат «{item}» не найден в базе. Если он уже "
            "присылал сообщения, укажите в .env точное название или id: "
            "TEST_CHATS=название 1;название 2"
        )
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .config import resolve_environment

    env = resolve_environment()
    parser = argparse.ArgumentParser(
        prog="python -m referral_finder.selftest_chats",
        description="Show which chats are treated as the owner's test chats (TEST_CHATS).",
    )
    parser.add_argument("--db", default=None, help="SQLite database (default: DB_PATH from .env)")
    args = parser.parse_args(argv)
    db_path = Path(args.db or env.get("DB_PATH") or "data/messages.db").expanduser()
    if not db_path.is_file():
        print(f"error: database not found: {db_path}", file=sys.stderr)
        return 2
    try:  # chat titles may contain emoji; never crash on a legacy console
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        for line in report_lines(conn, SelfTestChats.from_env(env), env.get(TEST_CHATS_ENV)):
            print(line)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
