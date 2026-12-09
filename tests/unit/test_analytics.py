"""Analytics: exact metric values, privacy of the HTML, read-only snapshots."""

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from referral_finder.analytics.__main__ import build, main
from referral_finder.analytics.quality import evaluate_labels, load_labels, wilson_interval
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

MSK = timezone(timedelta(hours=3))
CHAT_A = -1001111111111   # busy chat
CHAT_B = -1002222222222   # quiet chat
SECRET_TEXT = "Скиньте рефку пожалуйста, мой номер +79991234567"
SECRET_USER = "very_secret_username"
SECRET_TITLE = "Секретный чат курьеров"


def ts(day, hour, minute=0):
    return int(datetime(2026, 11, day, hour, minute, tzinfo=MSK).timestamp())


def save(store, chat, message_id, when, text="обычное сообщение", sender=1):
    store.save(IncomingMessage(
        chat_id=chat, message_id=message_id, date_utc=when, received_at_utc=when + 5,
        text=text, sender_id=sender, sender_kind="user", sender_username=SECRET_USER,
        chat_title=SECRET_TITLE, message_url=f"https://t.me/c/1/{message_id}",
    ))


def ai(store, chat, message_id, category, *, status="ok", at, version="v1", relevant=None):
    if relevant is None:
        relevant = category not in ("irrelevant", "uncertain", "payout_status_inquiry")
    store.upsert_ai_analysis([(
        chat, message_id, "deepseek", "m", version, "hash", status,
        int(relevant) if status == "ok" else None, category if status == "ok" else None,
        0.9 if status == "ok" else None, "", None if status == "ok" else "err", at,
    )])


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "app.db"
    with MessageStore(path) as store:
        # Day 1 (Nov 10, MSK): chat A has 4 messages, chat B has 1.
        save(store, CHAT_A, 1, ts(10, 9), SECRET_TEXT, sender=101)
        save(store, CHAT_A, 2, ts(10, 9, 30), "ищу работу курьером", sender=102)
        save(store, CHAT_A, 3, ts(10, 20), "дайте реферальную ссылку", sender=101)
        save(store, CHAT_A, 4, ts(10, 21), "погода", sender=103)
        save(store, CHAT_B, 1, ts(10, 22), "рефералка нужна", sender=201)
        # 01:30 MSK on Nov 11 is still Nov 10 in UTC: must count on Nov 11.
        save(store, CHAT_A, 5, ts(11, 1, 30), "кто даст рефку", sender=104)
        store.save(IncomingMessage(chat_id=CHAT_A, message_id=6, date_utc=ts(11, 2),
                                   received_at_utc=ts(11, 2), text=None))  # no text: ignored

        store.save_prefilter_results([
            (CHAT_A, 1, "pv", 1, '["prefilter.referral"]', ts(10, 9)),
            (CHAT_A, 2, "pv", 1, '["prefilter.courier", "prefilter.generic_job"]', ts(10, 9)),
            (CHAT_A, 3, "pv", 1, '["prefilter.referral"]', ts(10, 20)),
            (CHAT_A, 4, "pv", 0, "[]", ts(10, 21)),
            (CHAT_B, 1, "pv", 1, '["prefilter.referral"]', ts(10, 22)),
            (CHAT_A, 5, "pv", 1, '["prefilter.referral"]', ts(11, 1, 30)),
        ])
        ai(store, CHAT_A, 1, "referral_request", at=ts(10, 9, 1))
        ai(store, CHAT_A, 2, "job_interest", at=ts(10, 9, 31))
        # Message 3: an old failed version and a newer successful one.
        ai(store, CHAT_A, 3, None, status="error", at=ts(10, 20, 1), version="v0")
        ai(store, CHAT_A, 3, "referral_request", at=ts(10, 20, 2), version="v1")
        # Chat B: the only attempt failed.
        ai(store, CHAT_B, 1, None, status="error", at=ts(10, 22, 1))
        ai(store, CHAT_A, 5, "referral_request", at=ts(11, 1, 31))

        store.mark_notification_sent(CHAT_A, 1, "referral_request", sent_at_utc=ts(10, 9, 1) + 4)
        store.mark_notification_failed(CHAT_A, 3, "referral_request", "boom", failed_at_utc=ts(10, 20, 3))
        store.mark_notification_sent(CHAT_A, 5, "referral_request", sent_at_utc=ts(11, 1, 30) + 65)
        store.save_classifications([
            (CHAT_A, 1, "rules-x", "referral_request", 0.5, "[]", ts(10, 9)),
            (CHAT_A, 2, "rules-x", "uncertain", 0.0, "[]", ts(10, 9)),
        ])
        store._conn.execute(
            "INSERT INTO api_request_budget (day_utc, used, updated_at_utc) VALUES ('2026-11-10', 7, 0)"
        )
        store._conn.commit()
    return path


def build_data(db, tmp_path, **kwargs):
    return build(db, tmp_path / "out" / "dashboard.html", api_daily_limit=100, **kwargs)


def test_daily_funnel_is_exact(db, tmp_path):
    data = build_data(db, tmp_path)
    daily = {row["day"]: row for row in data["daily"]}
    assert sorted(daily) == ["2026-11-10", "2026-11-11"]
    d10 = daily["2026-11-10"]
    assert d10["messages"] == 5
    assert d10["prefilter_checked"] == 5 and d10["prefilter_passed"] == 4
    assert d10["sent_to_ai"] == 4          # A1, A2, A3, B1
    assert d10["ai_ok"] == 3 and d10["ai_failed"] == 1
    assert d10["relevant"] == 3
    assert d10["leads"] == 2               # A1 and A3 (newest successful version)
    assert d10["alerts_sent"] == 1 and d10["alerts_failed"] == 1
    d11 = daily["2026-11-11"]
    assert d11["messages"] == 1 and d11["leads"] == 1 and d11["alerts_sent"] == 1


def test_breakdowns(db, tmp_path):
    data = build_data(db, tmp_path)
    hours = {(r["day"], r["hour"]): r for r in data["hourly"]}
    assert hours[("2026-11-11", 1)]["leads"] == 1
    assert hours[("2026-11-10", 20)]["leads"] == 1
    chats = {r["chat"]: r for r in data["chats"] if r["day"] == "2026-11-10"}
    assert set(chats) == {"Чат 1", "Чат 2"}           # ordered by volume, ids hidden
    assert chats["Чат 1"]["messages"] == 4 and chats["Чат 1"]["leads"] == 2
    rules = {(r["day"], r["rule_id"]): r for r in data["rules"]}
    referral = rules[("2026-11-10", "prefilter.referral")]
    assert referral["passed"] == 3 and referral["leads"] == 2 and referral["ai_ok"] == 2
    cats = {(r["day"], r["category"]): r["n"] for r in data["categories"]}
    assert cats[("2026-11-10", "referral_request")] == 2
    assert cats[("2026-11-10", "job_interest")] == 1
    agreement = {(r["rule_category"], r["ai_category"]): r["n"] for r in data["agreement"]}
    assert agreement == {("referral_request", "referral_request"): 1, ("uncertain", "job_interest"): 1}
    assert data["api"] == [{"day": "2026-11-10", "used": 7, "used_total": 7}]


def test_alert_latency_and_authors(db, tmp_path):
    data = build_data(db, tmp_path)
    sent = sorted((a["processing_s"], a["reaction_s"]) for a in data["alerts"] if a["status"] == "sent")
    assert sent == [(60 - 5 + 4, 60 + 4), (65 - 5, 65)]
    assert [a["author"] for a in data["lead_authors"]] == [1, 1, 2]  # sender 101 asked twice


def test_html_contains_no_private_data(db, tmp_path):
    build_data(db, tmp_path)
    page = (tmp_path / "out" / "dashboard.html").read_text(encoding="utf-8")
    for secret in (SECRET_TEXT, "+79991234567", SECRET_USER, SECRET_TITLE, str(CHAT_A), str(CHAT_B),
                   "t.me/c/1", "101", "201"):
        assert secret not in page, secret
    payload = json.loads(re.search(r'id="dashboard-data">(.*?)</script>', page, re.S).group(1))
    assert payload["meta"]["chat_names"] == "anonymous"
    assert payload["meta"]["demo"] is False


def test_chat_titles_only_on_request(db, tmp_path):
    build_data(db, tmp_path, show_chat_titles=True)
    page = (tmp_path / "out" / "dashboard.html").read_text(encoding="utf-8")
    assert SECRET_TITLE in page


def test_live_database_is_not_modified(db, tmp_path):
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    build_data(db, tmp_path)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith("referral-dashboard-")]
    assert leftovers == []


def test_old_schema_database_works(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE messages (chat_id INTEGER, message_id INTEGER, date_utc INTEGER, "
        "received_at_utc INTEGER, text TEXT, sender_id INTEGER, PRIMARY KEY (chat_id, message_id))"
    )
    conn.execute("INSERT INTO messages VALUES (-1, 1, ?, ?, 'привет', 5)", (ts(12, 10), ts(12, 10)))
    conn.commit()
    conn.close()
    before = path.read_bytes()
    data = build(path, tmp_path / "d.html")
    assert data["daily"][0]["messages"] == 1 and data["daily"][0]["leads"] == 0
    assert path.read_bytes() == before  # the copy was migrated, not the original


def test_empty_database(tmp_path):
    path = tmp_path / "empty.db"
    MessageStore(path).close()
    data = build(path, tmp_path / "d.html")
    assert data["daily"] == []
    assert (tmp_path / "d.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_cli(db, tmp_path, capsys):
    out = tmp_path / "cli.html"
    assert main(["--db", str(db), "--out", str(out)]) == 0
    assert out.is_file() and "dashboard written" in capsys.readouterr().out
    assert main(["--db", str(tmp_path / "missing.db"), "--out", str(out)]) == 2


def test_wilson_interval_known_values():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(0, 5)
    assert low == 0.0 and high == pytest.approx(0.4345, abs=1e-4)


def test_quality_from_labels(tmp_path, db):
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "sample_id,text_redacted,gold_category,predicted_category,gold_relevant,predicted_relevant,notes\n"
        "1,секретный текст один,referral_request,referral_request,true,true,\n"
        "2,секретный текст два,referral_request,referral_inquiry,true,true,\n"
        "3,секретный текст три,irrelevant,irrelevant,false,false,\n"
        "4,секретный текст четыре,irrelevant,referral_request,false,true,\n",
        encoding="utf-8",
    )
    result = evaluate_labels(load_labels(labels))
    request = next(c for c in result["classes"] if c["category"] == "referral_request")
    assert request["recall"]["k"] == 1 and request["recall"]["n"] == 2
    assert request["precision"]["k"] == 1 and request["precision"]["n"] == 2
    assert result["relevance"]["recall"]["value"] == 1.0
    build_data(db, tmp_path, labels=labels)
    page = (tmp_path / "out" / "dashboard.html").read_text(encoding="utf-8")
    assert "секретный текст" not in page
    assert '"quality":{"total":4' in page


def test_demo_database_is_flagged(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    demo = tmp_path / "demo.db"
    subprocess.run(
        [sys.executable, str(root / "scripts" / "make_demo_db.py"), "--out", str(demo),
         "--days", "4", "--per-day", "60", "--chats", "3", "--end-date", "2026-11-20"],
        check=True, capture_output=True, timeout=120,
    )
    data = build(demo, tmp_path / "demo.html")
    assert data["meta"]["demo"] is True
    assert sum(row["messages"] for row in data["daily"]) > 150
    assert "Демо-данные" in (tmp_path / "demo.html").read_text(encoding="utf-8")
