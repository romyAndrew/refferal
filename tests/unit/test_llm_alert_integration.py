"""Offline tests for referral-request alert integration with the AI worker."""

import asyncio

from referral_finder.classifier import JOB_INTEREST, REFERRAL_REQUEST
from referral_finder.llm import AiWorker, AnalysisResult, FakeProvider
from referral_finder.llm.notifications import (
    AlertNotifier,
    NotificationError,
)
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

CHAT = -1001234567890
MATCHING = "Ищу подработку курьером, подскажите про реферальную программу"
UNRELATED = "Сегодня отличная погода, идём гулять"


def seed(store, message_id, text=MATCHING):
    store.save(
        IncomingMessage(
            chat_id=CHAT,
            message_id=message_id,
            date_utc=message_id,
            received_at_utc=message_id,
            text=text,
            sender_id=7,
            chat_title="Job Chat",
            chat_username="jobchat",
            message_url=f"https://t.me/jobchat/{message_id}",
        )
    )


class CycleWait:
    def __init__(self):
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        await asyncio.sleep(0)


class FakeAlertClient:
    def __init__(self, error=None):
        self.messages = []
        self.error = error

    def send_message(self, text, parse_mode=None):
        if self.error is not None:
            raise self.error
        self.messages.append(text)


def referral_provider():
    return FakeProvider(
        handler=lambda request: AnalysisResult(
            REFERRAL_REQUEST, True, 0.9, "ok"
        )
    )


async def wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition was not met before the timeout")


async def test_referral_request_sends_exactly_one_alert(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        client = FakeAlertClient()
        worker = AiWorker(
            store,
            referral_provider(),
            enabled=True,
            wait=CycleWait(),
            notifier=AlertNotifier(store, client),
        )

        await worker.start()
        try:
            await wait_until(lambda: worker.processed >= 1)
        finally:
            await worker.stop()

        assert len(client.messages) == 1
        text = client.messages[0]
        assert "Новый запрос реферальной ссылки" in text
        assert "Job Chat" in text
        assert 'href="https://t.me/jobchat"' in text
        assert 'href="https://t.me/jobchat/1"' in text
        assert MATCHING in text
        assert store.notification_is_sent(CHAT, 1, REFERRAL_REQUEST) is True
    finally:
        store.close()


async def test_non_referral_category_does_not_send_alert(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        client = FakeAlertClient()
        provider = FakeProvider(
            handler=lambda request: AnalysisResult(
                JOB_INTEREST, True, 0.9, "ok"
            )
        )
        worker = AiWorker(
            store,
            provider,
            enabled=True,
            wait=CycleWait(),
            notifier=AlertNotifier(store, client),
        )

        await worker.start()
        try:
            await wait_until(lambda: worker.processed >= 1)
        finally:
            await worker.stop()

        assert client.messages == []
        assert store.get_notification(CHAT, 1, REFERRAL_REQUEST) is None
    finally:
        store.close()


async def test_repeated_notification_after_restart_is_not_resent(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        client = FakeAlertClient()
        analysis = AnalysisResult(REFERRAL_REQUEST, True, 0.9, "ok")

        first = AlertNotifier(store, client)
        assert await first.notify(CHAT, 1, analysis) is True
        assert len(client.messages) == 1

        # A fresh notifier simulates an application restart.
        second = AlertNotifier(store, client)
        assert await second.notify(CHAT, 1, analysis) is False
        assert len(client.messages) == 1
        assert store.notification_is_sent(CHAT, 1, REFERRAL_REQUEST) is True
    finally:
        store.close()


async def test_bot_api_error_does_not_break_classification_or_worker(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        seed(store, 2)
        client = FakeAlertClient(error=NotificationError("bot down"))
        worker = AiWorker(
            store,
            referral_provider(),
            enabled=True,
            wait=CycleWait(),
            notifier=AlertNotifier(store, client),
        )

        await worker.start()
        try:
            await wait_until(lambda: worker.processed >= 2)
        finally:
            await worker.stop()

        assert client.messages == []
        assert store.count() == 2
        for message_id in (1, 2):
            assert store.get_notification(
                CHAT, message_id, REFERRAL_REQUEST
            )["status"] == "failed"
        # Both messages were still classified successfully.
        assert worker.last_error is None
        assert worker.processed == 2
    finally:
        store.close()
