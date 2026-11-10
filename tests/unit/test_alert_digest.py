"""Offline tests for fixed Moscow-time AI-result digests (no network)."""

import asyncio
import sqlite3
from datetime import datetime

from referral_finder.classifier import (
    COMPANY_CONTACT_SEARCH,
    IRRELEVANT,
    JOB_INTEREST,
    PAYOUT_STATUS_INQUIRY,
    RECRUITMENT_OFFER,
    REFERRAL_INQUIRY,
    REFERRAL_OFFER,
    REFERRAL_REQUEST,
    UNCERTAIN,
)
from referral_finder.llm.digest import (
    DIGEST_CATEGORIES,
    AlertDigestWorker,
    build_digest_parts,
    latest_due_slot,
    next_due_slot,
)
from referral_finder.llm.notifications import MOSCOW_TZ, NotificationError
from referral_finder.llm.schema import AnalysisResult, ai_analysis_row
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

CHAT = -1001234567890
PROVIDER = "fake"
MODEL = "fake-model"
PROMPT_VERSION = "prompt-v1"


def msk(day, hour, minute=0):
    return int(
        datetime(2026, 10, day, hour, minute, tzinfo=MOSCOW_TZ).timestamp()
    )


SLOT_A_START = msk(22, 23)
SLOT_A_END = msk(23, 15)
SLOT_B_START = msk(23, 15)
SLOT_B_END = msk(23, 23)
ACTIVATION = msk(22, 20)
ACTIVATION_MID = msk(23, 0)


class Clock:
    def __init__(self, now):
        self.now = int(now)

    def __call__(self):
        return int(self.now)

    def advance(self, seconds):
        self.now += int(seconds)


class FakeDigestClient:
    def __init__(self, fail_calls=()):
        self.messages = []
        self.calls = 0
        self.fail_calls = set(fail_calls)

    def send_message(self, text, parse_mode=None):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise NotificationError("bot down")
        self.messages.append(text)


def seed_message(store, message_id, *, date_utc=None, text=None):
    store.save(
        IncomingMessage(
            chat_id=CHAT,
            message_id=message_id,
            date_utc=date_utc or message_id,
            received_at_utc=date_utc or message_id,
            text=text or f"quote text {message_id}",
            sender_id=7,
            chat_title="Тестовый чат",
            chat_username="testchat",
            message_url=f"https://t.me/testchat/{message_id}",
        )
    )


def seed_analysis(
    store,
    message_id,
    category,
    *,
    relevant=True,
    analyzed_at,
    status="ok",
    text=None,
    date_utc=None,
):
    seed_message(store, message_id, date_utc=date_utc, text=text)
    result = None
    if status == "ok":
        result = AnalysisResult(category, relevant, 0.9, "test")
    store.upsert_ai_analysis(
        [
            ai_analysis_row(
                CHAT,
                message_id,
                result,
                provider=PROVIDER,
                model=MODEL,
                prompt_version=PROMPT_VERSION,
                prompt_hash="hash",
                analyzed_at_utc=analyzed_at,
                status=status,
                error=None if status == "ok" else "provider_error",
            )
        ]
    )


def activate(store, activation):
    slot = next_due_slot(activation)
    return store.ensure_alert_digest_state(activation, slot.slot_end_utc)


def make_worker(store, client, clock, **kwargs):
    return AlertDigestWorker(store, client, clock=clock, **kwargs)


def all_text(client):
    return "\n".join(client.messages)


def pending_ids(store, lower, upper):
    return [
        row["message_id"]
        for row in store.fetch_alert_digest_pending(
            lower, upper, DIGEST_CATEGORIES
        )
    ]


async def test_digest_includes_only_referral_ambiguous_categories_with_details(
    tmp_path,
):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient()
        worker = make_worker(store, client, clock)

        seed_analysis(store, 1, REFERRAL_INQUIRY, analyzed_at=SLOT_A_START)
        seed_analysis(store, 2, REFERRAL_OFFER, analyzed_at=msk(23, 10))
        seed_analysis(store, 3, JOB_INTEREST, analyzed_at=msk(23, 11))
        seed_analysis(store, 4, RECRUITMENT_OFFER, analyzed_at=msk(23, 12))
        seed_analysis(store, 5, COMPANY_CONTACT_SEARCH, analyzed_at=msk(23, 13))
        seed_analysis(store, 6, REFERRAL_REQUEST, analyzed_at=msk(23, 5))
        seed_analysis(
            store, 7, IRRELEVANT, relevant=False, analyzed_at=msk(23, 6)
        )
        seed_analysis(
            store, 8, UNCERTAIN, relevant=None, analyzed_at=msk(23, 7)
        )
        seed_analysis(
            store, 9, JOB_INTEREST, status="error", analyzed_at=msk(23, 8)
        )
        seed_analysis(
            store, 10, REFERRAL_INQUIRY, relevant=False, analyzed_at=msk(23, 9)
        )
        seed_analysis(
            store, 11, PAYOUT_STATUS_INQUIRY, relevant=False, analyzed_at=msk(23, 9)
        )
        seed_analysis(store, 12, REFERRAL_INQUIRY, analyzed_at=msk(22, 22, 59))
        seed_analysis(store, 13, REFERRAL_INQUIRY, analyzed_at=SLOT_A_END)

        result = await worker.run_once()

        assert result.status == "sent"
        assert result.messages == 1
        text = all_text(client)
        assert "https://t.me/testchat/1" in text
        assert "quote text 1" in text
        for message_id in range(2, 14):
            assert f"https://t.me/testchat/{message_id}" not in text
        assert REFERRAL_INQUIRY in text
        for category in (
            REFERRAL_OFFER,
            JOB_INTEREST,
            RECRUITMENT_OFFER,
            COMPANY_CONTACT_SEARCH,
            PAYOUT_STATUS_INQUIRY,
            REFERRAL_REQUEST,
        ):
            assert category not in text
        assert "Тестовый чат" in text
        assert "МСК" in text
        slot = latest_due_slot(SLOT_A_END, after_utc=ACTIVATION)
        stored_slot = store.get_alert_digest_slot(slot.slot_id)
        assert stored_slot["status"] == "sent"
        assert store.get_alert_digest_state()["last_slot_end_utc"] == SLOT_A_END
    finally:
        store.close()


async def test_fixed_slots_cover_boundaries_without_gaps_or_repeats(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient()
        worker = make_worker(store, client, clock)

        seed_analysis(store, 1, REFERRAL_INQUIRY, analyzed_at=SLOT_A_START)
        seed_analysis(store, 2, REFERRAL_INQUIRY, analyzed_at=msk(22, 23, 30))
        seed_analysis(store, 3, REFERRAL_INQUIRY, analyzed_at=SLOT_B_START)
        seed_analysis(store, 4, REFERRAL_INQUIRY, analyzed_at=msk(23, 15, 30))
        seed_analysis(store, 5, REFERRAL_INQUIRY, analyzed_at=SLOT_B_END)

        first = await worker.run_once()
        first_text = all_text(client)
        assert first.status == "sent"
        assert "https://t.me/testchat/1" in first_text
        assert "https://t.me/testchat/2" in first_text
        assert "https://t.me/testchat/3" not in first_text
        assert "https://t.me/testchat/5" not in first_text
        first_parts = len(client.messages)

        clock.now = SLOT_B_END
        second = await worker.run_once()
        second_text = "\n".join(client.messages[first_parts:])
        assert second.status == "sent"
        assert "https://t.me/testchat/3" in second_text  # start inclusive
        assert "https://t.me/testchat/4" in second_text
        assert "https://t.me/testchat/5" not in second_text  # end exclusive
        assert "https://t.me/testchat/1" not in second_text
        assert "https://t.me/testchat/2" not in second_text
        second_parts = len(client.messages)

        # The exact 23:00 boundary starts the next period and is not lost.
        clock.now = msk(24, 15)
        third = await worker.run_once()
        third_text = "\n".join(client.messages[second_parts:])
        assert third.status == "sent"
        assert "https://t.me/testchat/5" in third_text
        assert "https://t.me/testchat/3" not in third_text
        assert "https://t.me/testchat/4" not in third_text
    finally:
        store.close()


async def test_no_digest_before_fixed_slot(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(msk(23, 14, 59))
        client = FakeDigestClient()
        worker = make_worker(store, client, clock)
        seed_analysis(store, 1, REFERRAL_INQUIRY, analyzed_at=msk(23, 10))

        assert (await worker.run_once()).status == "not_due"
        assert client.messages == []

        clock.now = SLOT_A_END
        assert (await worker.run_once()).status == "sent"
        assert "https://t.me/testchat/1" in all_text(client)
    finally:
        store.close()


async def test_empty_slot_is_not_sent_but_is_consumed(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient()
        worker = make_worker(store, client, clock)

        result = await worker.run_once()

        assert result.status == "empty"
        assert client.messages == []
        state = store.get_alert_digest_state()
        assert state["last_slot_end_utc"] == SLOT_A_END
        slot = latest_due_slot(SLOT_A_END, after_utc=ACTIVATION_MID)
        assert store.get_alert_digest_slot(slot.slot_id)["status"] == "empty"
    finally:
        store.close()


async def test_restart_does_not_resend_delivered_slot(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient()
        first = make_worker(store, client, clock)
        seed_analysis(store, 1, REFERRAL_INQUIRY, analyzed_at=msk(23, 10))

        assert (await first.run_once()).status == "sent"
        assert len(client.messages) == 1

        restarted = make_worker(store, client, clock)
        assert (await restarted.run_once()).status == "not_due"
        assert len(client.messages) == 1

        seed_analysis(store, 2, REFERRAL_INQUIRY, analyzed_at=msk(23, 18))
        clock.now = SLOT_B_END
        assert (await restarted.run_once()).status == "sent"
        assert "https://t.me/testchat/2" in client.messages[-1]
        assert "https://t.me/testchat/1" not in client.messages[-1]
    finally:
        store.close()


async def test_bot_api_error_keeps_slot_and_items_for_retry(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient(fail_calls={1})
        worker = make_worker(store, client, clock)
        seed_analysis(store, 1, REFERRAL_INQUIRY, analyzed_at=msk(23, 10))
        seed_analysis(store, 2, REFERRAL_INQUIRY, analyzed_at=msk(23, 11))

        failed = await worker.run_once()
        assert failed.status == "failed"
        assert failed.error.startswith("NotificationError")
        assert "bot down" in failed.error
        assert client.messages == []
        assert pending_ids(store, ACTIVATION_MID, SLOT_A_END) == [1, 2]
        state = store.get_alert_digest_state()
        assert state["last_slot_end_utc"] is None
        assert "bot down" in state["last_error"]
        slot = latest_due_slot(SLOT_A_END, after_utc=ACTIVATION_MID)
        assert store.get_alert_digest_slot(slot.slot_id)["status"] == "failed"
        assert "bot down" in store.get_alert_digest_slot(slot.slot_id)["error"]

        client.fail_calls = set()
        retry = await worker.run_once()
        assert retry.status == "sent"
        assert retry.messages == 2
        assert "https://t.me/testchat/1" in all_text(client)
        assert "https://t.me/testchat/2" in all_text(client)
        assert pending_ids(store, ACTIVATION_MID, SLOT_A_END) == []
    finally:
        store.close()


async def test_failed_slot_is_retried_after_clock_moves_to_a_newer_slot(
    tmp_path,
):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient(fail_calls={1})
        worker = make_worker(store, client, clock)
        seed_analysis(store, 1, REFERRAL_INQUIRY, analyzed_at=msk(23, 10))

        failed = await worker.run_once()
        assert failed.status == "failed"
        failed_slot = store.get_alert_digest_slot(failed.slot_id)
        assert failed_slot["status"] == "failed"

        # A later due slot must not cause the failed one to be orphaned.
        clock.now = msk(24, 15)
        client.fail_calls = set()
        retry = await worker.run_once()
        assert retry.status == "sent"
        assert retry.slot_id == failed.slot_id
        assert retry.messages == 1
        assert store.get_alert_digest_slot(failed.slot_id)["status"] == "sent"
        assert store.get_alert_digest_state()["last_slot_end_utc"] == SLOT_A_END
    finally:
        store.close()


async def test_large_digest_parts_and_partial_failure_tracking(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient(fail_calls={2})
        worker = make_worker(store, client, clock, max_chars=700)
        for message_id in range(1, 7):
            seed_analysis(
                store,
                message_id,
                REFERRAL_INQUIRY,
                analyzed_at=msk(23, message_id),
            )

        partial = await worker.run_once()

        assert partial.status == "failed"
        assert partial.parts >= 1
        assert partial.messages >= 1
        assert len(client.messages) == partial.parts
        for text in client.messages:
            assert len(text) <= 700
        sent_after_partial = 6 - len(
            pending_ids(store, ACTIVATION_MID, SLOT_A_END)
        )
        assert sent_after_partial == partial.messages
        first_text = client.messages[0]

        client.fail_calls = set()
        retry = await worker.run_once()

        assert retry.status == "sent"
        assert retry.messages == 6 - sent_after_partial
        assert len(client.messages) > 1
        for text in client.messages:
            assert len(text) <= 700
        assert pending_ids(store, ACTIVATION_MID, SLOT_A_END) == []
        for message_id in range(1, 7):
            assert store.alert_digest_item_sent(CHAT, message_id) is True
        assert first_text not in client.messages[1:]
    finally:
        store.close()


async def test_private_chat_digest_still_has_safe_link_and_quote(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        activate(store, ACTIVATION_MID)
        clock = Clock(SLOT_A_END)
        client = FakeDigestClient()
        worker = make_worker(store, client, clock)
        store.save(
            IncomingMessage(
                chat_id=CHAT,
                message_id=1,
                date_utc=msk(23, 10),
                received_at_utc=msk(23, 10),
                text="нужна работа <срочно> & рядом",
                sender_id=7,
                chat_title=None,
                chat_username=None,
                message_url="https://t.me/c/123456/1",
            )
        )
        store.upsert_ai_analysis(
            [
                ai_analysis_row(
                    CHAT,
                    1,
                    AnalysisResult(REFERRAL_INQUIRY, True, 0.9, "test"),
                    provider=PROVIDER,
                    model=MODEL,
                    prompt_version=PROMPT_VERSION,
                    prompt_hash="hash",
                    analyzed_at_utc=msk(23, 10),
                )
            ]
        )

        result = await worker.run_once()

        assert result.status == "sent"
        text = all_text(client)
        assert 'href="https://t.me/c/123456"' in text
        assert 'href="https://t.me/c/123456/1"' in text
        assert "название чата недоступно" in text
        assert "&lt;срочно&gt; &amp; рядом" in text
    finally:
        store.close()


def test_old_interval_state_is_migrated_without_reset(tmp_path):
    db_path = tmp_path / "old.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE alert_digest_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            activated_at_utc INTEGER NOT NULL,
            next_due_at_utc INTEGER NOT NULL,
            last_sent_at_utc INTEGER,
            last_error TEXT,
            updated_at_utc INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO alert_digest_state VALUES (1, 100, 200, 150, NULL, 150)"
    )
    conn.commit()
    conn.close()

    store = MessageStore(db_path)
    try:
        state = store.get_alert_digest_state()
        assert state["activated_at_utc"] == 100
        assert state["last_sent_at_utc"] == 150
        assert state["last_slot_id"] is None
        assert state["last_slot_end_utc"] is None
        columns = {
            row[1]
            for row in store._conn.execute(
                "PRAGMA table_info(alert_digest_state)"
            )
        }
        assert "last_slot_id" in columns
        assert "last_slot_end_utc" in columns
        assert store.get_alert_digest_slot("missing") is None
    finally:
        store.close()
