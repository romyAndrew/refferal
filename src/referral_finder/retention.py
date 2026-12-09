"""Data retention: anonymise messages older than ``RETENTION_DAYS`` (default 50).

What is removed from an old message: its text, the author's id, username and
names, and the link to the message; the AI explanation is cleared too. What
stays: chat, message id, dates, prefilter/AI categories and alert status, so
the dashboard keeps working for the whole history and the row still prevents
the history sync from importing (and alerting on) the same old message again.
Deleted content is overwritten on disk (``PRAGMA secure_delete``).

The application runs the purge in the background at start-up and every few
hours, in small batches so the Telegram connection is never blocked. It can
also be run by hand::

    python -m referral_finder.retention            # uses RETENTION_DAYS / DB_PATH
    python -m referral_finder.retention --days 50 --dry-run

Backups made before the purge still contain the old data until the backup
rotation removes them (see deploy/README.md).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sqlite3
import sys
import time
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 50
DEFAULT_PURGE_INTERVAL_SECONDS = 6 * 3600
PURGE_BATCH_SIZE = 2000


def cutoff_utc(days: int, now_utc: int) -> int:
    return int(now_utc) - int(days) * 86400


def purge_old_messages(store, days: int, *, now_utc: Optional[int] = None,
                       batch_size: int = PURGE_BATCH_SIZE) -> int:
    """Anonymise every message older than ``days`` (synchronous, all batches)."""
    if days <= 0:
        return 0
    now = int(time.time() if now_utc is None else now_utc)
    total = 0
    while True:
        done = store.purge_messages_before(cutoff_utc(days, now), now, batch_size)
        total += done
        if done < batch_size:
            return total


class RetentionWorker:
    """Background purge: at start-up, then every ``interval`` seconds."""

    def __init__(self, store, days: int = DEFAULT_RETENTION_DAYS, *,
                 interval: float = DEFAULT_PURGE_INTERVAL_SECONDS,
                 batch_size: int = PURGE_BATCH_SIZE,
                 clock: Optional[Callable[[], int]] = None):
        self._store = store
        self._days = int(days)
        self._interval = float(interval)
        self._batch_size = int(batch_size)
        self._clock = clock or (lambda: int(time.time()))
        self._stop = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self.purged = 0

    async def start(self) -> None:
        if self._days <= 0 or self._task is not None:
            return
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="retention")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        self._stop.set()
        try:
            await task
        except Exception:  # noqa: BLE001 - never block shutdown
            logger.exception("Retention worker stopped with an error")

    async def run_once(self) -> int:
        now = int(self._clock())
        total = 0
        while not self._stop.is_set():
            done = self._store.purge_messages_before(
                cutoff_utc(self._days, now), now, self._batch_size
            )
            total += done
            if done < self._batch_size:
                break
            await asyncio.sleep(0)  # let Telegram/AI work between batches
        if total:
            logger.info("Retention: anonymised %d message(s) older than %d days.", total, self._days)
        self.purged += total
        return total

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.run_once()
            except Exception:  # noqa: BLE001 - retention must not stop collection
                logger.exception("Retention cycle failed; will retry later")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._interval)
            except asyncio.TimeoutError:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .config import resolve_environment
    from .storage import MessageStore

    env = resolve_environment()
    parser = argparse.ArgumentParser(
        prog="python -m referral_finder.retention",
        description="Anonymise messages older than N days (text, author, link).",
    )
    parser.add_argument("--db", default=None, help="SQLite database (default: DB_PATH from .env)")
    parser.add_argument("--days", type=int, default=None,
                        help=f"keep this many days (default: RETENTION_DAYS or {DEFAULT_RETENTION_DAYS})")
    parser.add_argument("--dry-run", action="store_true", help="only count what would be anonymised")
    args = parser.parse_args(argv)

    days = args.days
    if days is None:
        raw = (env.get("RETENTION_DAYS") or "").strip()
        days = int(raw) if raw.lstrip("-").isdigit() else DEFAULT_RETENTION_DAYS
    db_path = args.db or env.get("DB_PATH") or "data/messages.db"
    if days <= 0:
        print("retention disabled (days <= 0); nothing to do")
        return 0
    try:
        store = MessageStore(db_path)
    except sqlite3.Error as exc:
        print(f"error: cannot open database ({type(exc).__name__})", file=sys.stderr)
        return 2
    with store:
        now = int(time.time())
        if args.dry_run:
            count = store._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE date_utc < ? AND purged_at_utc IS NULL",
                (cutoff_utc(days, now),),
            ).fetchone()[0]
            print(f"would anonymise {count} message(s) older than {days} days")
            return 0
        total = purge_old_messages(store, days, now_utc=now)
    print(f"anonymised {total} message(s) older than {days} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
