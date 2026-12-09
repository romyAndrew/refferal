"""Chats the owner uses to test the bot by sending messages himself.

Messages from these chats are still collected, analysed and alerted on (that
is how the pipeline is tested), but they are kept out of everything that
describes real traffic: the digest ("сводка"), the daily summary, the
dashboard and duplicate-author suppression.

Configured with ``TEST_CHATS`` (semicolon- or newline-separated). An entry is
either a numeric chat id or an exact chat title (case and extra spaces are
ignored; an optional ``title:`` prefix is accepted). Without the variable the
defaults below apply; ``TEST_CHATS=`` (empty) disables the exclusion.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional, Tuple

TEST_CHATS_ENV = "TEST_CHATS"
DEFAULT_TEST_CHATS = ("referral test", "referral test super group")


def _norm(title: str) -> str:
    return " ".join(str(title).split()).casefold()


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
        for chat_id, title in conn.execute(
            "SELECT DISTINCT chat_id, chat_title FROM messages WHERE chat_title IS NOT NULL"
        ):
            if self.matches(chat_id, title):
                found.add(int(chat_id))
        return tuple(sorted(found))
