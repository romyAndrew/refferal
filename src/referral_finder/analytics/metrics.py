"""Collect everything the dashboard shows from a database snapshot.

The result is a plain JSON-serialisable dictionary of **aggregates only**:
counts per day / hour / chat / rule / category, latencies and quality
numbers. It never contains message text, usernames, names, links, Telegram
chat ids or sender ids:

* chats become ``Чат 1``, ``Чат 2``... ordered by message volume (titles only
  with an explicit ``show_chat_titles=True`` for internal use);
* lead authors become anonymous indexes, so "the same person asked again" is
  measurable without identifying anybody.

All aggregates are additive per day, so the page can re-aggregate any period
(7/30/90 days, all time) in the browser without another query.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Dict, Optional

from . import queries
from ..selftest_chats import SelfTestChats
from .quality import evaluate_labels, load_labels

DEFAULT_UTC_OFFSET_HOURS = 3  # Moscow, no DST since 2014.


def _chat_labels(chat_rows, titles: Optional[Dict[int, str]]) -> Dict[int, str]:
    totals: Dict[int, int] = {}
    for row in chat_rows:
        totals[row["chat_id"]] = totals.get(row["chat_id"], 0) + int(row["messages"])
    ordered = sorted(totals, key=lambda chat_id: (-totals[chat_id], chat_id))
    labels = {}
    for index, chat_id in enumerate(ordered, start=1):
        label = f"Чат {index}"
        if titles and titles.get(chat_id):
            label = titles[chat_id]
        labels[chat_id] = label
    return labels


def collect(
    conn: sqlite3.Connection,
    *,
    utc_offset_hours: float = DEFAULT_UTC_OFFSET_HOURS,
    show_chat_titles: bool = False,
    labels_path: Optional[Path] = None,
    api_daily_limit: Optional[int] = None,
    demo: bool = False,
    now_utc: Optional[int] = None,
    test_chats: Optional[SelfTestChats] = None,
) -> Dict:
    offset = int(round(utc_offset_hours * 3600))
    if test_chats is None:
        test_chats = SelfTestChats.parse(None)
    queries.prepare(conn, offset, test_chats.chat_ids_in(conn))

    def run(name):
        return queries.run(conn, name)

    chat_rows = run("chats")
    titles = None
    if show_chat_titles:
        titles = {row["chat_id"]: row["chat_title"] for row in run("chat_titles")}
    labels = _chat_labels(chat_rows, titles)
    chats = []
    for row in chat_rows:
        row = dict(row)
        row["chat"] = labels[row.pop("chat_id")]
        chats.append(row)

    authors: Dict[object, int] = {}
    lead_authors = []
    for row in run("lead_authors"):
        sender = row["sender_id"]
        if sender is None or row["sender_kind"] in ("channel", "anonymous"):
            author = None  # cannot tell people apart
        else:
            author = authors.setdefault(sender, len(authors) + 1)
        lead_authors.append({"day": row["day"], "author": author})

    quality = None
    if labels_path is not None:
        quality = evaluate_labels(load_labels(Path(labels_path)))

    overview = run("overview")[0]
    return {
        "meta": {
            "generated_at_utc": int(now_utc if now_utc is not None else time.time()),
            "utc_offset_hours": utc_offset_hours,
            "chat_names": "titles" if show_chat_titles else "anonymous",
            "api_daily_limit": api_daily_limit,
            "demo": bool(demo),
        },
        "overview": overview,
        "daily": run("daily"),
        "categories": run("categories"),
        "hourly": run("hourly"),
        "chats": chats,
        "rules": run("prefilter_rules"),
        "alerts": run("alerts"),
        "api": run("api_budget"),
        "agreement": run("agreement"),
        "lead_authors": lead_authors,
        "quality": quality,
    }


def source_is_demo(db_path: Path) -> bool:
    """True for databases produced by ``scripts/make_demo_db.py``."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'demo_dataset'"
            ).fetchone()
            is not None
        )
    finally:
        conn.close()
