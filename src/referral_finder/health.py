"""Health checks and the morning summary, sent by the alert bot.

Runs as a separate, scheduled process (systemd timer / Windows Task Scheduler),
so it notices even when the main program is not running at all::

    python -m referral_finder.health            # checks, every 15 minutes
    python -m referral_finder.health --summary  # yesterday's summary, 09:00 МСК
    python -m referral_finder.health --dry-run  # print instead of sending

Checks (problems are reported once when they start, repeated every
``REMIND_SECONDS`` while they last, and once more when they are resolved):

* ``collector``: no message stored for ``HEALTH_SILENCE_HOURS`` (default 3);
* ``ai_budget``: today's LLM request budget is used up;
* ``ai_stalled``: messages that should be analysed waited longer than
  ``HEALTH_AI_STALL_MINUTES`` (default 15) without any AI result;
* ``alerts``: alerts that could not be delivered for over 10 minutes.

The owner's test chats (``TEST_CHATS``) are left out of the summary.
The database is opened read-only; the only file written is the small state
file ``health_state.json`` next to the database.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .selftest_chats import SelfTestChats

MSK = timezone(timedelta(hours=3))
DEFAULT_SILENCE_HOURS = 3.0
DEFAULT_AI_STALL_MINUTES = 15.0
ALERT_FAILURE_GRACE_SECONDS = 600
REMIND_SECONDS = 6 * 3600
STATE_FILENAME = "health_state.json"


def _truthy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _float(env, name, default) -> float:
    try:
        return float((env.get(name) or "").strip())
    except ValueError:
        return default


def _open_read_only(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    conn.execute("PRAGMA query_only = ON")
    return conn


def _hhmm(ts: Optional[int]) -> str:
    if not ts:
        return "—"
    return datetime.fromtimestamp(int(ts), MSK).strftime("%d.%m %H:%M")


def _table_exists(conn, name) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def check(conn: sqlite3.Connection, env, now: int) -> Dict[str, str]:
    """Return ``{problem_key: human_text}`` for every current problem."""
    problems: Dict[str, str] = {}
    silence = _float(env, "HEALTH_SILENCE_HOURS", DEFAULT_SILENCE_HOURS)
    stall = _float(env, "HEALTH_AI_STALL_MINUTES", DEFAULT_AI_STALL_MINUTES)

    last = conn.execute("SELECT MAX(received_at_utc) FROM messages").fetchone()[0]
    if last is None or now - int(last) > silence * 3600:
        problems["collector"] = (
            f"Сборщик молчит больше {silence:g} ч: последнее сообщение получено {_hhmm(last)} МСК. "
            "Проверьте, запущена ли программа и есть ли интернет."
        )

    if _truthy(env.get("LLM_ENABLED")) and _table_exists(conn, "ai_bootstrap_state"):
        limit = int(_float(env, "LLM_MAX_API_REQUESTS_PER_DAY", 0) or 0)
        today = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
        used_row = conn.execute(
            "SELECT used FROM api_request_budget WHERE day_utc = ?", (today,)
        ).fetchone() if _table_exists(conn, "api_request_budget") else None
        used = int(used_row[0]) if used_row else 0
        if limit and used >= limit:
            problems["ai_budget"] = (
                f"Исчерпан дневной лимит запросов к ИИ ({used} из {limit}). "
                "Новые сообщения ждут следующих суток (UTC)."
            )
        waiting = conn.execute(
            """
            SELECT COUNT(DISTINCT m.rowid), MIN(m.received_at_utc)
            FROM messages AS m
            JOIN ai_bootstrap_state AS s ON s.chat_id = m.chat_id
            LEFT JOIN message_prefilter AS p
                ON p.chat_id = m.chat_id AND p.message_id = m.message_id
            LEFT JOIN message_ai_analysis AS a
                ON a.chat_id = m.chat_id AND a.message_id = m.message_id
            WHERE m.text IS NOT NULL
              AND m.message_id > s.steady_after_message_id
              AND m.received_at_utc BETWEEN ? AND ?
              AND (p.chat_id IS NULL OR p.matched = 1)
              AND a.chat_id IS NULL
            """,
            (now - 24 * 3600, now - int(stall * 60)),
        ).fetchone()
        if waiting and waiting[0] and "ai_budget" not in problems:
            problems["ai_stalled"] = (
                f"ИИ не разобрал {waiting[0]} сообщ. дольше {stall:g} мин "
                f"(самое старое получено {_hhmm(waiting[1])} МСК). Возможно, DeepSeek недоступен "
                "или ИИ-обработчик остановился."
            )

    if _truthy(env.get("ALERTS_ENABLED")) and _table_exists(conn, "message_notifications"):
        failed = conn.execute(
            """
            SELECT COUNT(*), MAX(error)
            FROM message_notifications
            WHERE status = 'failed' AND created_at_utc >= ? AND updated_at_utc <= ?
            """,
            (now - 24 * 3600, now - ALERT_FAILURE_GRACE_SECONDS),
        ).fetchone()
        if failed and failed[0]:
            problems["alerts"] = (
                f"Не доставлено алертов: {failed[0]} (последняя ошибка: {failed[1] or 'неизвестно'}). "
                "Программа продолжает повторять отправку."
            )
    return problems


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def plan_notifications(problems: Dict[str, str], state: dict, now: int) -> List[str]:
    """Decide what to send and update ``state`` in place."""
    active = state.setdefault("active", {})
    messages = []
    for key, text in problems.items():
        entry = active.get(key)
        if entry is None:
            active[key] = {"since": now, "notified": now}
            messages.append("⚠️ " + text)
        elif now - int(entry.get("notified", 0)) >= REMIND_SECONDS:
            entry["notified"] = now
            messages.append(f"⚠️ Всё ещё (с {_hhmm(entry.get('since'))} МСК): " + text)
    for key in list(active):
        if key not in problems:
            since = active.pop(key).get("since")
            messages.append(f"✅ Восстановлено: {_LABELS.get(key, key)} (проблема с {_hhmm(since)} МСК).")
    return messages


_LABELS = {
    "collector": "сбор сообщений",
    "ai_budget": "лимит запросов к ИИ",
    "ai_stalled": "ИИ-анализ",
    "alerts": "доставка алертов",
}


def build_summary(db_path: Path, env, now: int) -> str:
    """Yesterday (МСК) in numbers, with the same definitions as the dashboard."""
    from .analytics.metrics import collect
    from .analytics.snapshot import open_snapshot

    with open_snapshot(db_path) as conn:
        data = collect(conn, show_chat_titles=True, test_chats=SelfTestChats.from_env(env))
    day = (datetime.fromtimestamp(now, MSK) - timedelta(days=1)).strftime("%Y-%m-%d")
    d = next((row for row in data["daily"] if row["day"] == day), None) or {}
    leads = int(d.get("leads") or 0)
    lines = [f"<b>Referral Finder: итоги {day[8:10]}.{day[5:7]}</b>", ""]
    lines.append(f"Сообщений: {int(d.get('messages') or 0)} · в ИИ: {int(d.get('sent_to_ai') or 0)}")
    lines.append(
        f"Лидов (просят ссылку): <b>{leads}</b> · алертов отправлено: {int(d.get('alerts_sent') or 0)}"
        f" · повторов склеено: {int(d.get('alerts_suppressed') or 0)}"
        f" · не доставлено: {int(d.get('alerts_failed') or 0)}"
    )
    latencies = sorted(
        a["processing_s"] for a in data["alerts"]
        if a["day"] == day and a["status"] == "sent" and not a["is_bootstrap"]
        and a["processing_s"] is not None
    )
    if latencies:
        lines.append(f"Задержка алерта: медиана {statistics.median(latencies):.0f} с")
    chats: Dict[str, int] = {}
    for row in data["chats"]:
        if row["day"] == day and row["leads"]:
            chats[row["chat"]] = chats.get(row["chat"], 0) + int(row["leads"])
    if chats:
        top = sorted(chats.items(), key=lambda item: -item[1])[:3]
        lines.append("Больше всего лидов: " + ", ".join(f"{_esc(name)} ({n})" for name, n in top))
    hours: Dict[int, int] = {}
    for row in data["hourly"]:
        if row["day"] == day and row["leads"]:
            hours[row["hour"]] = hours.get(row["hour"], 0) + int(row["leads"])
    if hours:
        peak = max(hours, key=hours.get)
        lines.append(f"Пик лидов: {peak}:00–{peak + 1}:00 МСК ({hours[peak]})")
    if data["overview"].get("excluded_test_chats"):
        lines.append("Тестовые чаты не учитываются.")
    return "\n".join(lines)


def _esc(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _send(env, text: str, dry_run: bool) -> bool:
    if dry_run:
        print(text)
        return True
    from .llm.notifications import AlertBotClient, NotificationError

    token = (env.get("ALERT_BOT_TOKEN") or "").strip()
    chat_id = (env.get("ALERT_CHAT_ID") or "").strip()
    if not token or not chat_id:
        # Nowhere to send: the scheduler's log is the delivery channel.
        print(text)
        print("(ALERT_BOT_TOKEN/ALERT_CHAT_ID not set: printed instead of sent)", file=sys.stderr)
        return True
    try:
        AlertBotClient(token, int(chat_id)).send_message(text, parse_mode="HTML")
    except (NotificationError, ValueError) as exc:
        print(f"error: could not send ({exc})", file=sys.stderr)
        return False
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .config import resolve_environment

    env = resolve_environment()
    parser = argparse.ArgumentParser(
        prog="python -m referral_finder.health",
        description="Health checks and the daily summary, delivered by the alert bot.",
    )
    parser.add_argument("--db", default=None, help="SQLite database (default: DB_PATH from .env)")
    parser.add_argument("--summary", action="store_true", help="send yesterday's summary instead of checks")
    parser.add_argument("--dry-run", action="store_true", help="print messages instead of sending them")
    parser.add_argument("--state", default=None, help=f"state file (default: {STATE_FILENAME} next to the database)")
    args = parser.parse_args(argv)

    db_path = Path(args.db or env.get("DB_PATH") or "data/messages.db").expanduser()
    now = int(time.time())
    if args.summary:
        if not db_path.is_file():
            print(f"error: database not found: {db_path}", file=sys.stderr)
            return 2
        _send(env, build_summary(db_path, env, now), args.dry_run)
        return 0

    state_path = Path(args.state) if args.state else db_path.parent / STATE_FILENAME
    if db_path.is_file():
        conn = _open_read_only(db_path)
        try:
            problems = check(conn, env, now)
        finally:
            conn.close()
    else:
        problems = {"collector": f"База данных не найдена: {db_path}. Сборщик не запускался?"}

    state = _load_state(state_path)
    messages = plan_notifications(problems, state, now)
    sent_all = all([_send(env, "<b>Referral Finder</b>\n" + _esc(m), args.dry_run) for m in messages])
    if not args.dry_run and sent_all:
        _save_state(state_path, state)  # unsent messages are retried next run
    print("ok" if not problems else "problems: " + ", ".join(sorted(problems)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
