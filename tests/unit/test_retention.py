"""Retention: messages older than N days lose text and author data, nothing
else; history sync cannot bring them back; analytics keep counting them and
leave the owner's test chats out."""

import asyncio

from referral_finder.analytics.__main__ import build
from referral_finder.classifier import REFERRAL_REQUEST
from referral_finder.llm.schema import AnalysisResult, ai_analysis_row
from referral_finder.models import IncomingMessage
from referral_finder.retention import RetentionWorker, main, purge_old_messages
from referral_finder.selftest_chats import SelfTestChats
from referral_finder.storage import MessageStore

DAY = 86400
NOW = 1_800_000_000
CHAT = -1001
TEST_CHAT = -1009


def message(chat_id, message_id, age_days, title="Курьеры"):
    date = NOW - int(age_days * DAY)
    return IncomingMessage(
        chat_id=chat_id, message_id=message_id, date_utc=date, received_at_utc=date,
        text=f"скиньте рефку {message_id}", sender_id=555, sender_kind="user",
        sender_username="ivan", sender_first_name="Иван", sender_last_name="П",
        sender_display_name="Иван П", chat_title=title,
        message_url=f"https://t.me/c/1/{message_id}",
    )


def lead(store, chat_id, message_id):
    store.upsert_ai_analysis([ai_analysis_row(
        chat_id, message_id, AnalysisResult(REFERRAL_REQUEST, True, 0.9, "цитата: скиньте рефку"),
        provider="fake", model="m", prompt_version="v", prompt_hash="h", analyzed_at_utc=NOW,
    )])


def row(store, chat_id, message_id):
    cursor = store._conn.execute(
        "SELECT text, sender_id, sender_username, sender_first_name, sender_last_name, "
        "sender_display_name, message_url, chat_title, date_utc, purged_at_utc, text_purged "
        "FROM messages WHERE chat_id = ? AND message_id = ?", (chat_id, message_id))
    return dict(zip([c[0] for c in cursor.description], cursor.fetchone()))


def test_old_messages_are_anonymised_and_recent_ones_kept(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        store.save(message(CHAT, 1, age_days=51))
        store.save(message(CHAT, 2, age_days=49))
        lead(store, CHAT, 1)
        assert purge_old_messages(store, 50, now_utc=NOW) == 1
        old, fresh = row(store, CHAT, 1), row(store, CHAT, 2)
        for column in ("text", "sender_id", "sender_username", "sender_first_name",
                       "sender_last_name", "sender_display_name", "message_url"):
            assert old[column] is None, column
        assert old["chat_title"] == "Курьеры" and old["date_utc"] == NOW - 51 * DAY
        assert old["purged_at_utc"] == NOW and old["text_purged"] == 1
        assert fresh["text"] and fresh["sender_username"] == "ivan" and fresh["purged_at_utc"] is None
        analysis = store._conn.execute(
            "SELECT category, explanation FROM message_ai_analysis WHERE message_id = 1").fetchone()
        assert analysis == (REFERRAL_REQUEST, None)
        assert purge_old_messages(store, 50, now_utc=NOW) == 0  # idempotent


def test_history_sync_cannot_restore_or_reimport_purged_messages(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        store.save(message(CHAT, 1, age_days=60))
        purge_old_messages(store, 50, now_utc=NOW)
        # The overlap scan delivers the same old message again.
        assert store.save(message(CHAT, 1, age_days=60)) is False
        restored = row(store, CHAT, 1)
        assert restored["text"] is None and restored["sender_username"] is None
        assert store._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 1


def test_purge_runs_in_batches(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        for message_id in range(1, 26):
            store.save(message(CHAT, message_id, age_days=70))
        assert purge_old_messages(store, 50, now_utc=NOW, batch_size=10) == 25


async def test_background_worker_purges_and_stops(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        store.save(message(CHAT, 1, age_days=80))
        worker = RetentionWorker(store, 50, interval=3600, clock=lambda: NOW)
        await worker.start()
        for _ in range(100):
            if worker.purged:
                break
            await asyncio.sleep(0.01)
        await worker.stop()
        assert worker.purged == 1


async def test_zero_days_disables_the_worker(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        store.save(message(CHAT, 1, age_days=800))
        worker = RetentionWorker(store, 0)
        await worker.start()
        await worker.stop()
        assert row(store, CHAT, 1)["text"] is not None


def test_cli_dry_run_and_run(tmp_path, capsys, monkeypatch):
    db = tmp_path / "db"
    with MessageStore(db) as store:
        store.save(message(CHAT, 1, age_days=10_000))
    monkeypatch.setenv("RETENTION_DAYS", "50")
    assert main(["--db", str(db), "--dry-run"]) == 0
    assert "would anonymise 1" in capsys.readouterr().out
    assert main(["--db", str(db)]) == 0
    assert "anonymised 1" in capsys.readouterr().out


def test_analytics_count_purged_messages_and_skip_test_chats(tmp_path):
    db = tmp_path / "db"
    with MessageStore(db) as store:
        store.save(message(CHAT, 1, age_days=60))
        store.save(message(CHAT, 2, age_days=1))
        store.save(message(TEST_CHAT, 1, age_days=1, title="referral test"))
        lead(store, CHAT, 1)
        lead(store, TEST_CHAT, 1)
        purge_old_messages(store, 50, now_utc=NOW)
    data = build(db, tmp_path / "d.html", test_chats=SelfTestChats.parse(None))
    assert sum(r["messages"] for r in data["daily"]) == 2   # purged one still counted
    assert sum(r["leads"] for r in data["daily"]) == 1      # test chat lead excluded
    assert data["overview"]["excluded_test_chats"] == 1
    assert data["overview"]["anonymised_total"] == 1
    assert {r["chat"] for r in data["chats"]} == {"Чат 1"}
