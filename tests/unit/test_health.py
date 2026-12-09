"""Health checks, incident notifications and the daily summary (offline)."""

import json
import sqlite3
import time
from datetime import datetime, timezone

from referral_finder.classifier import REFERRAL_REQUEST
from referral_finder.health import MSK, REMIND_SECONDS, build_summary, check, main, plan_notifications
from referral_finder.llm.schema import AnalysisResult, ai_analysis_row
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

NOW = 1_800_000_000
CHAT = -1001


def save(store, message_id, received, *, chat=CHAT, title="Курьеры", text="скиньте рефку"):
    store.save(IncomingMessage(chat_id=chat, message_id=message_id, date_utc=received,
                               received_at_utc=received, text=text, sender_id=message_id,
                               sender_kind="user", chat_title=title))


def run_check(path, env, now):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return check(conn, env, now)
    finally:
        conn.close()


def test_all_clear(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        save(store, 1, NOW - 60)
    assert run_check(tmp_path / "db", {}, NOW) == {}


def test_silent_collector(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        save(store, 1, NOW - 4 * 3600)
    problems = run_check(tmp_path / "db", {"HEALTH_SILENCE_HOURS": "3"}, NOW)
    assert set(problems) == {"collector"} and "молчит" in problems["collector"]


def test_ai_stalled_and_budget(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        save(store, 1, NOW - 3600)
        store.initialize_steady_boundary([CHAT])
        save(store, 2, NOW - 30 * 60)        # waiting 30 min, no AI result
        save(store, 3, NOW - 60)             # too fresh to complain about
    env = {"LLM_ENABLED": "true", "HEALTH_AI_STALL_MINUTES": "15"}
    problems = run_check(tmp_path / "db", env, NOW)
    assert set(problems) == {"ai_stalled"} and "1 сообщ" in problems["ai_stalled"]
    with MessageStore(tmp_path / "db") as store:
        day = datetime.fromtimestamp(NOW, timezone.utc).strftime("%Y-%m-%d")
        store._conn.execute("INSERT INTO api_request_budget VALUES (?, 100, 0)", (day,))
        store._conn.commit()
    env["LLM_MAX_API_REQUESTS_PER_DAY"] = "100"
    assert set(run_check(tmp_path / "db", env, NOW)) == {"ai_budget"}


def test_failed_alerts(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        save(store, 1, NOW - 60)
        store.mark_notification_failed(CHAT, 1, REFERRAL_REQUEST, "Bot API connection failed",
                                       failed_at_utc=NOW - 1200, count_attempt=False)
    problems = run_check(tmp_path / "db", {"ALERTS_ENABLED": "true"}, NOW)
    assert "alerts" in problems and "connection failed" in problems["alerts"]


def test_incidents_are_reported_once_reminded_and_resolved():
    state = {}
    assert len(plan_notifications({"collector": "x"}, state, NOW)) == 1
    assert plan_notifications({"collector": "x"}, state, NOW + 60) == []
    reminder = plan_notifications({"collector": "x"}, state, NOW + REMIND_SECONDS)
    assert len(reminder) == 1 and "Всё ещё" in reminder[0]
    resolved = plan_notifications({}, state, NOW + REMIND_SECONDS + 60)
    assert len(resolved) == 1 and "Восстановлено" in resolved[0]
    assert state["active"] == {}


def test_cli_dry_run_writes_no_state(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "db"
    with MessageStore(db) as store:
        save(store, 1, int(time.time()) - 10 * 3600)
    assert main(["--db", str(db), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Сборщик молчит" in out and "problems: collector" in out
    assert not (tmp_path / "health_state.json").exists()


def test_cli_without_bot_prints_and_remembers(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("ALERT_BOT_TOKEN", "ALERT_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    db = tmp_path / "db"
    with MessageStore(db) as store:
        save(store, 1, int(time.time()) - 10 * 3600)
    main(["--db", str(db)])
    main(["--db", str(db)])
    assert capsys.readouterr().out.count("Сборщик молчит") == 1
    state = json.loads((tmp_path / "health_state.json").read_text(encoding="utf-8"))
    assert "collector" in state["active"]


def test_summary_counts_yesterday_and_skips_test_chats(tmp_path):
    now = int(datetime(2026, 12, 10, 9, 0, tzinfo=MSK).timestamp())
    yesterday = int((datetime(2026, 12, 9, 20, 0, tzinfo=MSK)).timestamp())
    db = tmp_path / "db"
    with MessageStore(db) as store:
        save(store, 1, yesterday)
        save(store, 2, yesterday + 60, chat=-1009, title="referral test")
        save(store, 3, yesterday + 120)
        for chat, mid in ((CHAT, 1), (-1009, 2)):
            store.upsert_ai_analysis([ai_analysis_row(
                chat, mid, AnalysisResult(REFERRAL_REQUEST, True, 0.9, "x"), provider="f",
                model="m", prompt_version="v", prompt_hash="h", analyzed_at_utc=yesterday + 5)])
        store.mark_notification_sent(CHAT, 1, REFERRAL_REQUEST, sent_at_utc=yesterday + 9)
    text = build_summary(db, {}, now)
    assert "итоги 09.12" in text
    assert "Сообщений: 2" in text and "<b>1</b>" in text
    assert "Курьеры (1)" in text and "referral test" not in text
    assert "Пик лидов: 20:00–21:00" in text
