"""Loads and runs the analytical SQL files shipped in ``analytics/sql``.

``_prepare.sql`` builds indexed TEMP tables (one row per message: its reporting
day, latest AI outcome, latest prefilter decision) once per snapshot; every
other ``*.sql`` file is a single SELECT over those tables and the base schema.
To explore the data by hand (DB Browser for SQLite, ``sqlite3`` shell), run
``_prepare.sql`` with ``:offset`` replaced by ``10800`` (Moscow) on a copy of
the database, then any of the queries.
"""

from __future__ import annotations

import sqlite3
from functools import lru_cache
from importlib import resources
from typing import Dict, List

_PACKAGE = "referral_finder.analytics"


@lru_cache(maxsize=None)
def load_sql(name: str) -> str:
    """Return the SQL text of ``sql/<name>.sql``."""
    return (
        resources.files(_PACKAGE)
        .joinpath("sql")
        .joinpath(f"{name}.sql")
        .read_text(encoding="utf-8")
    )


def _statements(script: str) -> List[str]:
    lines = [line for line in script.splitlines() if not line.lstrip().startswith("--")]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


def prepare(conn: sqlite3.Connection, offset_seconds: int, excluded_chat_ids=()) -> None:
    """Create the per-message TEMP tables used by every report query.

    ``excluded_chat_ids`` (the owner's test chats) are left out of all reports.
    """
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS excluded_chats (chat_id INTEGER PRIMARY KEY)")
    conn.executemany(
        "INSERT OR IGNORE INTO excluded_chats (chat_id) VALUES (?)",
        [(int(chat_id),) for chat_id in excluded_chat_ids],
    )
    for statement in _statements(load_sql("_prepare")):
        if ":offset" in statement:
            conn.execute(statement, {"offset": int(offset_seconds)})
        else:
            conn.execute(statement)


def run(conn: sqlite3.Connection, name: str) -> List[Dict]:
    """Run a named query and return rows as dictionaries."""
    cursor = conn.execute(load_sql(name))
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]
