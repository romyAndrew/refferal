"""Offline tests for referral-request alert integration with the AI worker.

The worker is the production :class:`BootstrapSteadyWorker`; the seeded
messages form its bootstrap snapshot, so they are analysed and routed through
the same notifier as live messages.
"""

import asyncio

from referral_finder.classifier import JOB_INTEREST, REFERRAL_REQUEST
from referral_finder.llm import AnalysisResult, BootstrapSteadyWorker, FakeProvider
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


def make_worker(store, provider, notifier):
    return BootstrapSteadyWorker(
        store,
        provider,
        [CHAT],
        enabled=True,
        wait=CycleWait(),
        notifier=notifier,
    )


class Clock:
    def __init__(self, now):
        self.now = int(now)

    def __call__(self):
        return int(self.now)

    def advance(self, seconds):
        self.now += int(seconds)


class FlakyAlertClient:
    def __init__(self):
        self.messages = []
        self.calls = 0

    def send_message(self, text, parse_mode=None):
        self.calls += 1
        if self.calls == 1:
            raise NotificationError(
                "Bot API sendMessage failed with HTTP 400: chat not found"
            )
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
        worker = make_worker(store, referral_provider(), AlertNotifier(store, client))

        await worker.start()
        try:
            await wait_until(lambda: worker.bootstrap_processed >= 1)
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
        worker = make_worker(store, provider, AlertNotifier(store, client))

        await worker.start()
        try:
            await wait_until(lambda: worker.bootstrap_processed >= 1)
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
        worker = make_worker(store, referral_provider(), AlertNotifier(store, client))

        await worker.start()
        try:
            await wait_until(lambda: worker.bootstrap_processed >= 2)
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
        assert worker.bootstrap_processed == 2
    finally:
        store.close()


async def test_failed_alert_stores_root_cause_and_is_retried(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        clock = Clock(1000)
        client = FlakyAlertClient()
        notifier = AlertNotifier(
            store,
            client,
            clock=clock,
            max_attempts=3,
            retry_interval_seconds=60,
        )
        analysis = AnalysisResult(REFERRAL_REQUEST, True, 0.9, "ok")

        assert await notifier.notify(CHAT, 1, analysis) is False
        failed = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert failed["status"] == "failed"
        assert failed["attempts"] == 1
        assert failed["sent_at_utc"] is None
        assert "HTTP 400" in failed["error"]
        assert "chat not found" in failed["error"]
        assert "NotificationError" in failed["error"]

        # Rate-limited: no retry before the configured interval.
        assert await notifier.retry_failed() == 0
        assert client.calls == 1

        clock.advance(61)
        assert await notifier.retry_failed() == 1
        sent = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert sent["status"] == "sent"
        assert sent["attempts"] == 2
        assert sent["sent_at_utc"] == clock.now
        assert len(client.messages) == 1
    finally:
        store.close()


async def test_failed_alert_retries_stop_at_attempt_cap(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        clock = Clock(1000)
        client = FakeAlertClient(error=NotificationError("bot down"))
        notifier = AlertNotifier(
            store,
            client,
            clock=clock,
            max_attempts=2,
            retry_interval_seconds=0,
        )
        analysis = AnalysisResult(REFERRAL_REQUEST, True, 0.9, "ok")

        assert await notifier.notify(CHAT, 1, analysis) is False
        assert await notifier.retry_failed() == 0
        failed = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert failed["status"] == "failed"
        assert failed["attempts"] == 2
        assert failed["sent_at_utc"] is None

        # At the cap the row is preserved but no further request is made.
        assert await notifier.retry_failed() == 0
        assert notifier._store.get_notification(
            CHAT, 1, REFERRAL_REQUEST
        )["attempts"] == 2
    finally:
        store.close()
