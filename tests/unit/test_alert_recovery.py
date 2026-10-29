"""Offline tests for historical and recovered Telegram alerts."""

from __future__ import annotations

import asyncio

import pytest

from referral_finder.classifier import (
    IRRELEVANT,
    JOB_INTEREST,
    REFERRAL_REQUEST,
    UNCERTAIN,
)
from referral_finder.llm import (
    AnalysisResult,
    BootstrapSteadyWorker,
    FakeProvider,
)
from referral_finder.llm.notifications import AlertNotifier
from referral_finder.llm.prompt import PROMPT_HASH, PROMPT_VERSION
from referral_finder.llm.schema import ai_analysis_row
from referral_finder.llm.service import MessageAnalysisService
from referral_finder.llm.versioning import effective_analysis_version
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

CHAT = -1004417365402
REFERRAL_TEXT = "Нужен реферальный код, подскажите пожалуйста"


class FakeAlertClient:
    def __init__(self):
        self.messages = []

    def send_message(self, text, parse_mode=None):
        self.messages.append(text)


class CycleWait:
    async def __call__(self):
        await asyncio.sleep(0)


async def wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition was not met before the timeout")


def seed(store, message_id, text=REFERRAL_TEXT, chat_id=CHAT):
    store.save(
        IncomingMessage(
            chat_id=chat_id,
            message_id=message_id,
            date_utc=message_id,
            received_at_utc=message_id,
            text=text,
            sender_id=7,
            chat_title="Source chat",
            chat_username="source_chat",
            message_url=f"https://t.me/source_chat/{message_id}",
        )
    )


def provider_for(category, relevant=True):
    return FakeProvider(
        handler=lambda request: AnalysisResult(
            category, relevant, 0.9, "test"
        )
    )


def seed_ai(store, message_id, category=REFERRAL_REQUEST, relevant=True):
    version = effective_analysis_version(PROMPT_VERSION, "")
    store.upsert_ai_analysis(
        [
            ai_analysis_row(
                CHAT,
                message_id,
                AnalysisResult(category, relevant, 0.9, "test"),
                provider="fake",
                model="fake-model",
                prompt_version=version,
                prompt_hash=PROMPT_HASH,
                analyzed_at_utc=message_id,
            )
        ]
    )


async def run_bootstrap(store, provider, client, clock=lambda: 10):
    notifier = AlertNotifier(store, client, clock=clock)
    worker = BootstrapSteadyWorker(
        store,
        provider,
        [CHAT],
        enabled=True,
        notifier=notifier,
        wait=CycleWait(),
        clock=clock,
    )
    await worker.start()
    try:
        await wait_until(lambda: worker.bootstrap_done)
    finally:
        await worker.stop()
    return notifier


# --- bootstrap history -----------------------------------------------------


async def test_bootstrap_referral_request_sends_notification(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        client = FakeAlertClient()

        await run_bootstrap(store, provider_for(REFERRAL_REQUEST), client)

        assert len(client.messages) == 1
        stored = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert stored["status"] == "sent"
        assert stored["attempts"] == 1
    finally:
        store.close()


@pytest.mark.parametrize(
    "category,relevant",
    [
        (JOB_INTEREST, True),
        (IRRELEVANT, False),
        (UNCERTAIN, None),
    ],
)
async def test_bootstrap_non_referral_results_do_not_notify(
    tmp_path, category, relevant
):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        client = FakeAlertClient()

        await run_bootstrap(store, provider_for(category, relevant), client)

        assert client.messages == []
        assert store.get_notification(CHAT, 1, REFERRAL_REQUEST) is None
    finally:
        store.close()


async def test_bootstrap_restart_does_not_duplicate_notification(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        client = FakeAlertClient()
        await run_bootstrap(store, provider_for(REFERRAL_REQUEST), client)

        second_provider = provider_for(REFERRAL_REQUEST)
        await run_bootstrap(store, second_provider, client, clock=lambda: 20)

        assert second_provider.calls == []
        assert len(client.messages) == 1
        stored = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert stored["status"] == "sent"
        assert stored["attempts"] == 1
    finally:
        store.close()


# --- crash / pending marker ------------------------------------------------


async def test_crash_after_ai_save_is_resumed_without_llm(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        provider = provider_for(REFERRAL_REQUEST)
        service = MessageAnalysisService(
            store,
            provider,
            enabled=True,
            notification_pending=True,
            clock=lambda: 10,
        )

        outcome = await service.analyze(
            CHAT, 1, REFERRAL_TEXT, bypass_prefilter=True
        )
        assert outcome.status == "saved"
        assert len(provider.calls) == 1

        pending = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert pending["status"] == "pending"
        assert pending["attempts"] == 0
        assert pending["sent_at_utc"] is None

        client = FakeAlertClient()
        notifier = AlertNotifier(store, client, clock=lambda: 11)
        worker = BootstrapSteadyWorker(
            store,
            provider,
            [CHAT],
            enabled=True,
            bootstrap_enabled=False,
            notifier=notifier,
            wait=CycleWait(),
            clock=lambda: 11,
        )
        await worker.start()
        try:
            await wait_until(
                lambda: notifier._store.notification_is_sent(
                    CHAT, 1, REFERRAL_REQUEST
                )
            )
        finally:
            await worker.stop()

        assert len(provider.calls) == 1  # no second LLM call
        assert len(client.messages) == 1
        sent = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert sent["status"] == "sent"
        assert sent["attempts"] == 1
    finally:
        store.close()


# --- explicit historical recovery -----------------------------------------


async def test_missing_historical_notification_is_recovered_without_llm(
    tmp_path,
):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 10)
        seed_ai(store, 10)
        client = FakeAlertClient()
        notifier = AlertNotifier(store, client, clock=lambda: 99)

        assert store.get_notification(CHAT, 10, REFERRAL_REQUEST) is None
        assert await notifier.recover_missing(limit=10, chat_ids=[CHAT]) == 1

        assert len(client.messages) == 1
        stored = store.get_notification(CHAT, 10, REFERRAL_REQUEST)
        assert stored["status"] == "sent"
        assert stored["attempts"] == 1
    finally:
        store.close()


async def test_recovery_preserves_sent_and_failed_notifications(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        for message_id in (1, 2, 3):
            seed(store, message_id)
            seed_ai(store, message_id)

        store.mark_notification_sent(
            CHAT, 1, REFERRAL_REQUEST, sent_at_utc=100
        )
        store.mark_notification_failed(
            CHAT,
            2,
            REFERRAL_REQUEST,
            "NotificationError: failed",
            failed_at_utc=200,
        )
        before_sent = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        before_failed = store.get_notification(CHAT, 2, REFERRAL_REQUEST)

        client = FakeAlertClient()
        notifier = AlertNotifier(store, client, clock=lambda: 300)
        assert await notifier.recover_missing(limit=10, chat_ids=[CHAT]) == 1

        assert len(client.messages) == 1
        assert store.get_notification(CHAT, 1, REFERRAL_REQUEST) == before_sent
        assert store.get_notification(CHAT, 2, REFERRAL_REQUEST) == before_failed
        assert store.get_notification(CHAT, 3, REFERRAL_REQUEST)["status"] == "sent"

        # A second explicit recovery finds nothing and does not resend.
        assert await notifier.recover_missing(limit=10, chat_ids=[CHAT]) == 0
        assert len(client.messages) == 1
    finally:
        store.close()


async def test_recovery_only_uses_successful_relevant_referral_rows(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        seed(store, 2)
        seed(store, 3)
        seed_ai(store, 1, category=REFERRAL_REQUEST, relevant=True)
        seed_ai(store, 2, category=REFERRAL_REQUEST, relevant=False)
        seed_ai(store, 3, category=JOB_INTEREST, relevant=True)

        client = FakeAlertClient()
        notifier = AlertNotifier(store, client, clock=lambda: 99)
        assert await notifier.recover_missing(limit=10, chat_ids=[CHAT]) == 1

        assert len(client.messages) == 1
        assert store.get_notification(CHAT, 2, REFERRAL_REQUEST) is None
        assert store.get_notification(CHAT, 3, REFERRAL_REQUEST) is None
    finally:
        store.close()


def test_pending_marker_does_not_overwrite_sent_or_failed_rows(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        seed(store, 2)
        store.mark_notification_sent(
            CHAT, 1, REFERRAL_REQUEST, sent_at_utc=100
        )
        store.mark_notification_failed(
            CHAT,
            2,
            REFERRAL_REQUEST,
            "NotificationError: failed",
            failed_at_utc=200,
        )
        before_sent = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        before_failed = store.get_notification(CHAT, 2, REFERRAL_REQUEST)

        store.mark_notification_pending(CHAT, 1, REFERRAL_REQUEST, 300)
        store.mark_notification_pending(CHAT, 2, REFERRAL_REQUEST, 300)

        assert store.get_notification(CHAT, 1, REFERRAL_REQUEST) == before_sent
        assert store.get_notification(CHAT, 2, REFERRAL_REQUEST) == before_failed
    finally:
        store.close()


# --- normal live path ------------------------------------------------------


async def test_live_new_message_still_sends_alert(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        store.initialize_steady_boundary([CHAT], clock=lambda: 1)
        seed(store, 2)
        client = FakeAlertClient()
        notifier = AlertNotifier(store, client, clock=lambda: 10)
        provider = provider_for(REFERRAL_REQUEST)

        worker = BootstrapSteadyWorker(
            store,
            provider,
            [CHAT],
            enabled=True,
            bootstrap_enabled=False,
            notifier=notifier,
            wait=CycleWait(),
            clock=lambda: 10,
        )
        await worker.start()
        try:
            await wait_until(
                lambda: store.notification_is_sent(
                    CHAT, 2, REFERRAL_REQUEST
                )
            )
        finally:
            await worker.stop()

        assert len(client.messages) == 1
        assert store.get_notification(
            CHAT, 2, REFERRAL_REQUEST
        )["status"] == "sent"
    finally:
        store.close()


# --- explicit CLI safety ---------------------------------------------------


def test_recovery_cli_dry_run_does_not_send(tmp_path, capsys):
    from referral_finder.llm import recover_alerts

    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 10)
        seed_ai(store, 10)
    finally:
        store.close()

    exit_code = recover_alerts.run(["--db", str(tmp_path / "m.db")])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "mode=dry_run candidates=1" in captured.out


def test_recovery_cli_live_requires_explicit_scope(tmp_path, capsys):
    from referral_finder.llm import recover_alerts

    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 10)
        seed_ai(store, 10)
    finally:
        store.close()

    exit_code = recover_alerts.run(
        ["--db", str(tmp_path / "m.db"), "--live"]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "--chat-id" in captured.err
