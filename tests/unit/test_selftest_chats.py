"""The owner's test chats: tolerant title matching, the check command, and
proof that they leave no trace in any analytics block."""

import shutil
import sqlite3

from referral_finder.analytics.__main__ import build
from referral_finder.models import IncomingMessage
from referral_finder.selftest_chats import SelfTestChats, main, report_lines
from referral_finder.storage import MessageStore

from test_analytics import ai, db, ts  # noqa: F401  (db is a fixture)

TEST_A = -1009000000001
TEST_B = -1009000000002


def test_titles_match_by_words_only():
    chats = SelfTestChats.parse(None)
    for title in ("referral test", "Referral Test", "  referral   test ", "Referral_Test 🧪",
                  "REFERRAL-TEST", "referral test super group", "Referral Test: Super Group!"):
        assert chats.matches(title=title), title
    for title in ("referral testing", "referral", "Курьеры referral test чат", "test referral"):
        assert not chats.matches(title=title), title
    assert SelfTestChats.parse("-100123; Мой тест").matches(chat_id=-100123)
    assert SelfTestChats.parse("-100123; Мой тест").matches(title="мой  ТЕСТ")
    assert not SelfTestChats.parse("")


def _message(chat, message_id, when, title, sender=101):
    return IncomingMessage(
        chat_id=chat, message_id=message_id, date_utc=when, received_at_utc=when + 5,
        text="дайте рефку, проверка бота", sender_id=sender, sender_kind="user",
        sender_username="owner", chat_title=title,
    )


def _add_test_chat_activity(path):
    """Leads, alerts, AI attempts and API requests in two test chats, newer
    than anything real, by an author who also wrote a real lead."""
    with MessageStore(path) as store:
        messages = [
            (TEST_A, 1, ts(10, 23), "Referral Test"),
            (TEST_A, 2, ts(11, 23), "Referral Test"),
            (TEST_B, 1, ts(11, 23, 30), "referral_test super-group 🧪"),
        ]
        for chat, mid, when, title in messages:
            store.save(_message(chat, mid, when, title))
            store.save_prefilter_results([(chat, mid, "pv", 1, '["prefilter.referral"]', when)])
            store.save_classifications([(chat, mid, "rules-x", "referral_request", 0.5, "[]", when)])
        ai(store, TEST_A, 1, "referral_request", at=ts(10, 23, 1))           # 1 request
        ai(store, TEST_A, 2, None, status="error", at=ts(11, 23, 1))         # 3 requests:
        ai(store, TEST_A, 2, None, status="error", at=ts(11, 23, 2))         # two failures
        ai(store, TEST_A, 2, "referral_request", at=ts(11, 23, 3))           # and a success
        ai(store, TEST_B, 1, "referral_request", at=ts(11, 23, 31))          # 1 request
        store.mark_notification_sent(TEST_A, 1, "referral_request", sent_at_utc=ts(10, 23, 2))
        store.mark_notification_sent(TEST_A, 2, "referral_request", sent_at_utc=ts(11, 23, 4))
        store.mark_notification_failed(TEST_B, 1, "referral_request", "x", failed_at_utc=ts(11, 23, 32))
        # 23:00 MSK is 20:00 UTC: Nov 10 gets 1 test request, Nov 11 gets 4.
        store._conn.execute("UPDATE api_request_budget SET used = used + 1 WHERE day_utc = '2026-11-10'")
        store._conn.execute(
            "INSERT INTO api_request_budget (day_utc, used, updated_at_utc) VALUES ('2026-11-11', 4, 0)"
        )
        store._conn.commit()


def _comparable(data):
    data = dict(data)
    data.pop("meta")
    overview = dict(data.pop("overview"))
    overview.pop("excluded_test_chats")
    api = {row["day"]: row["used"] for row in data.pop("api") if row["used"]}
    return data, overview, api


def test_test_chats_leave_no_trace_in_analytics(db, tmp_path):  # noqa: F811
    with_tests = tmp_path / "with_tests.db"
    shutil.copy(db, with_tests)
    _add_test_chat_activity(with_tests)

    real = build(db, tmp_path / "real.html", api_daily_limit=100)
    mixed = build(with_tests, tmp_path / "mixed.html", api_daily_limit=100,
                  test_chats=SelfTestChats.parse(None))

    assert mixed["overview"]["excluded_test_chats"] == 2
    assert _comparable(mixed) == _comparable(real)
    # The daily limit is shared, so the raw counter still includes test requests.
    totals = {row["day"]: row["used_total"] for row in mixed["api"]}
    assert totals == {"2026-11-10": 8, "2026-11-11": 4}

    # Sanity check: without the exclusion the same data would have leaked.
    leaked = build(with_tests, tmp_path / "leaked.html", api_daily_limit=100,
                   test_chats=SelfTestChats.parse(""))
    assert sum(r["leads"] for r in leaked["daily"]) == sum(r["leads"] for r in real["daily"]) + 3
    assert leaked["overview"]["last_received_utc"] > real["overview"]["last_received_utc"]


def test_check_command_lists_chats_and_warns_about_missing_titles(tmp_path, capsys):
    path = tmp_path / "app.db"
    with MessageStore(path) as store:
        store.save(_message(TEST_A, 1, ts(10, 9), "Referral_Test 🧪"))
        store.save(_message(-1001, 1, ts(10, 9), "Курьеры Москва"))
        store.save(_message(-1001, 2, ts(10, 10), "Курьеры Москва"))
    conn = sqlite3.connect(path)
    try:
        lines = report_lines(conn, SelfTestChats.parse(None), None)
    finally:
        conn.close()
    text = "\n".join(lines)
    assert "[ТЕСТ] Referral_Test 🧪" in text
    assert "       Курьеры Москва" in text
    assert "Исключено чатов: 1" in text
    assert "«referral test super group» не найден" in text

    assert main(["--db", str(path)]) == 0
    assert "[ТЕСТ]" in capsys.readouterr().out
