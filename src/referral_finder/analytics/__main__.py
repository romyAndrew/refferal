"""Command line: build the HTML dashboard from the application database.

    python -m referral_finder.analytics --db data/messages.db --out reports/dashboard.html

Run it on a schedule (systemd timer on Linux, Task Scheduler on Windows) so the
page always shows fresh data; see ``deploy/README.md``. The live database is
only read, through a temporary snapshot.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from ..config import DEFAULT_LLM_MAX_API_REQUESTS_PER_DAY, resolve_environment
from .dashboard import render_html, write_html
from .metrics import DEFAULT_UTC_OFFSET_HOURS, collect, source_is_demo
from .quality import LabelsError
from ..selftest_chats import SelfTestChats
from .snapshot import SnapshotError, open_snapshot


def _api_limit_from_env(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get("LLM_MAX_API_REQUESTS_PER_DAY") or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_LLM_MAX_API_REQUESTS_PER_DAY
    return value if value > 0 else DEFAULT_LLM_MAX_API_REQUESTS_PER_DAY


def build(db_path, out_path, *, labels=None, utc_offset_hours=DEFAULT_UTC_OFFSET_HOURS,
          show_chat_titles=False, api_daily_limit=None, title=None, temp_dir=None,
          test_chats=None) -> dict:
    """Build the dashboard; returns the collected data (for tests and scripts)."""
    db_path = Path(db_path).expanduser()
    demo = db_path.is_file() and source_is_demo(db_path)
    with open_snapshot(db_path, temp_dir=temp_dir) as conn:
        data = collect(
            conn,
            utc_offset_hours=utc_offset_hours,
            show_chat_titles=show_chat_titles,
            labels_path=labels,
            api_daily_limit=api_daily_limit or _api_limit_from_env(),
            demo=demo,
            test_chats=test_chats,
        )
    page = render_html(data, title=title) if title else render_html(data)
    write_html(Path(out_path).expanduser(), page)
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m referral_finder.analytics",
        description="Build the self-contained HTML analytics dashboard from the SQLite database.",
    )
    parser.add_argument("--db", default=None,
                        help="application SQLite database (default: DB_PATH from the environment/.env, "
                        "else data/messages.db); opened read-only")
    parser.add_argument("--out", required=True, help="output HTML file (written atomically)")
    parser.add_argument("--labels", help="hand-labelled CSV (evaluation/README.md format) for the quality block")
    parser.add_argument("--utc-offset", type=float, default=DEFAULT_UTC_OFFSET_HOURS,
                        help="reporting timezone as hours from UTC (default: 3, Moscow)")
    parser.add_argument("--api-limit", type=int, default=None,
                        help="daily LLM request limit shown on the API chart "
                        "(default: LLM_MAX_API_REQUESTS_PER_DAY from the environment/.env)")
    parser.add_argument("--show-chat-titles", action="store_true",
                        help="show real chat titles instead of 'Чат 1, Чат 2...' (internal use only)")
    parser.add_argument("--title", help="page title")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.monotonic()
    env = resolve_environment()  # same .env as the application
    db_path = args.db or env.get("DB_PATH") or "data/messages.db"
    try:
        data = build(
            db_path, args.out, labels=args.labels, utc_offset_hours=args.utc_offset,
            show_chat_titles=args.show_chat_titles,
            api_daily_limit=args.api_limit or _api_limit_from_env(env), title=args.title,
            test_chats=SelfTestChats.from_env(env),
        )
    except (SnapshotError, LabelsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    days = len(data["daily"])
    print(f"dashboard written: {args.out} days={days} "
          f"messages={data['overview']['text_messages_total']} "
          f"test_chats_excluded={data['overview']['excluded_test_chats']} "
          f"seconds={time.monotonic() - started:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
