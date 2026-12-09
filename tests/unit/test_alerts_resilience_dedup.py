"""Alerts: retries survive outages, one alert per author, readable details,
and the owner's test chats are excluded from the digest."""

from datetime import datetime

from referral_finder.classifier import REFERRAL_INQUIRY, REFERRAL_REQUEST
from referral_finder.llm.digest import AlertDigestWorker, next_due_slot
from referral_finder.llm.notifications import (
    MOSCOW_TZ,
    AlertBotClient,
    AlertNotifier,
    BotApiResponse,
    NotificationError,
    format_referral_request_alert,
)
from referral_finder.llm.schema import AnalysisResult, ai_analysis_row
from referral_finder.models import IncomingMessage
from referral_finder.selftest_chats import SelfTestChats
from referral_finder.storage import MessageStore

CHAT = -1001
OTHER_CHAT = -1002
TEST_CHAT = -1003
LEAD = AnalysisResult(REFERRAL_REQUEST, True, 0.9, "ok")


class Clock:
    def __init__(self, now):
        self.now = int(now)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += int(seconds)


class Client:
    def __init__(self, error=None):
        self.error = error
        self.messages = []
        self.calls = 0

    def send_message(self, text, parse_mode=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        self.messages.append(text)


def seed(store, chat_id, message_id, *, sender=42, title="Курьеры Москвы", date=1000):
    store.save(IncomingMessage(
        chat_id=chat_id, message_id=message_id, date_utc=date, received_at_utc=date,
        text="скиньте рефку", sender_id=sender, sender_kind="user",
        sender_username="ivan_courier", sender_display_name="Иван",
        chat_title=title, message_url=f"https://t.me/c/1/{message_id}",
    ))


# --- transient failures ------------------------------------------------------

async def test_transient_failures_do_not_use_up_attempts(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        seed(store, CHAT, 1)
        clock = Clock(10_000)
        client = Client(NotificationError("Bot API connection failed", transient=True))
        notifier = AlertNotifier(store, client, clock=clock, max_attempts=3,
                                 retry_interval_seconds=60)
        assert await notifier.notify(CHAT, 1, LEAD) is False
        for _ in range(10):  # far more than max_attempts
            clock.advance(61)
            await notifier.retry_failed()
        row = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert row["status"] == "failed" and row["attempts"] == 0
        client.error = None  # connection is back
        clock.advance(61)
        assert await notifier.retry_failed() == 1
        assert store.get_notification(CHAT, 1, REFERRAL_REQUEST)["status"] == "sent"


async def test_failed_alerts_stop_retrying_after_the_window(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        seed(store, CHAT, 1)
        clock = Clock(10_000)
        client = Client(NotificationError("down", transient=True))
        notifier = AlertNotifier(store, client, clock=clock, retry_interval_seconds=60,
                                 retry_window_seconds=3600)
        await notifier.notify(CHAT, 1, LEAD)
        client.error = None
        clock.advance(3601)
        assert await notifier.retry_failed() == 0  # a day-old lead is not re-sent


class StatusTransport:
    def __init__(self, status):
        self.status = status

    def request(self, method, token, payload, timeout):
        return BotApiResponse(self.status, b'{"ok": false, "description": "x"}')


def test_bot_api_status_codes_are_classified():
    for status, transient in ((429, True), (500, True), (502, True), (400, False), (403, False)):
        client = AlertBotClient("123:abc", 1, transport=StatusTransport(status))
        try:
            client.send_message("hi")
        except NotificationError as exc:
            assert exc.transient is transient, status
            assert "123:abc" not in str(exc)


# --- one alert per author ------------------------------------------------------

async def test_same_author_in_another_chat_is_suppressed_for_a_day(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        seed(store, CHAT, 1)
        seed(store, OTHER_CHAT, 1)
        seed(store, OTHER_CHAT, 2)
        clock = Clock(10_000)
        client = Client()
        notifier = AlertNotifier(store, client, clock=clock)
        assert await notifier.notify(CHAT, 1, LEAD) is True
        assert await notifier.notify(OTHER_CHAT, 1, LEAD) is False
        assert store.get_notification(OTHER_CHAT, 1, REFERRAL_REQUEST)["status"] == "suppressed"
        assert len(client.messages) == 1
        clock.advance(24 * 3600 + 1)
        assert await notifier.notify(OTHER_CHAT, 2, LEAD) is True


async def test_different_authors_and_test_chats_are_never_suppressed(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        seed(store, CHAT, 1, sender=1)
        seed(store, CHAT, 2, sender=2)
        seed(store, TEST_CHAT, 1, sender=1, title="Referral Test")
        seed(store, TEST_CHAT, 2, sender=1, title="Referral Test")
        client = Client()
        notifier = AlertNotifier(store, client, clock=Clock(10_000),
                                 test_chats=SelfTestChats.parse(None))
        assert await notifier.notify(CHAT, 1, LEAD) is True
        assert await notifier.notify(CHAT, 2, LEAD) is True
        assert await notifier.notify(TEST_CHAT, 1, LEAD) is True
        assert await notifier.notify(TEST_CHAT, 2, LEAD) is True
        assert len(client.messages) == 4


async def test_suppressed_pending_marker_is_not_resumed(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        seed(store, CHAT, 1)
        seed(store, OTHER_CHAT, 1)
        store.mark_notification_pending(OTHER_CHAT, 1, REFERRAL_REQUEST, created_at_utc=1)
        client = Client()
        notifier = AlertNotifier(store, client, clock=Clock(10_000))
        await notifier.notify(CHAT, 1, LEAD)
        await notifier.notify(OTHER_CHAT, 1, LEAD)
        assert await notifier.resume_pending() == 0
        assert len(client.messages) == 1


# --- alert text ------------------------------------------------------------------

def test_alert_shows_author_and_message_time():
    now = int(datetime(2026, 12, 9, 20, 44, tzinfo=MOSCOW_TZ).timestamp())
    text = format_referral_request_alert({
        "chat_title": "Курьеры", "text": "дайте рефку", "date_utc": now - 180,
        "sender_username": "ivan_courier", "sender_display_name": "Иван <3",
        "sender_kind": "user",
    }, now_utc=now)
    assert 'Автор: <a href="https://t.me/ivan_courier">@ivan_courier</a> (Иван &lt;3)' in text
    assert "Написано: 20:41 МСК, 3 мин назад" in text
    assert "старое" not in text


def test_old_message_is_marked_and_dated():
    now = int(datetime(2026, 12, 9, 20, 0, tzinfo=MOSCOW_TZ).timestamp())
    text = format_referral_request_alert({
        "chat_title": "Курьеры", "text": "q", "date_utc": now - 26 * 3600,
    }, now_utc=now)
    assert "08.12 18:00 МСК" in text and "старое сообщение" in text
    assert "Автор: скрыт" in text


# --- digest excludes the owner's test chats ----------------------------------------

async def test_digest_skips_test_chats(tmp_path):
    activation = int(datetime(2026, 10, 22, 20, tzinfo=MOSCOW_TZ).timestamp())
    slot_end = int(datetime(2026, 10, 23, 15, tzinfo=MOSCOW_TZ).timestamp())
    analysed = int(datetime(2026, 10, 23, 10, tzinfo=MOSCOW_TZ).timestamp())
    with MessageStore(tmp_path / "db") as store:
        store.ensure_alert_digest_state(activation, next_due_slot(activation).slot_end_utc)
        for chat_id, title in ((CHAT, "Курьеры Москвы"), (TEST_CHAT, "referral test super group")):
            seed(store, chat_id, 1, title=title, date=analysed)
            store.upsert_ai_analysis([ai_analysis_row(
                chat_id, 1, AnalysisResult(REFERRAL_INQUIRY, True, 0.9, "t"),
                provider="fake", model="m", prompt_version="v", prompt_hash="h",
                analyzed_at_utc=analysed,
            )])
        client = Client()
        worker = AlertDigestWorker(store, client, clock=Clock(slot_end),
                                   test_chats=SelfTestChats.parse(None))
        result = await worker.run_once()
        assert result.status == "sent"
        text = "\n".join(client.messages)
        assert "Курьеры Москвы" in text
        assert "referral test" not in text.lower()


def test_test_chat_setting_parsing():
    default = SelfTestChats.parse(None)
    assert default.matches(title="  Referral   TEST ")
    assert default.matches(title="referral test super group")
    assert not default.matches(title="referral testing")
    custom = SelfTestChats.parse("-100123; title:Мой тест\nДругой чат")
    assert custom.matches(chat_id=-100123)
    assert custom.matches(title="мой тест") and custom.matches(title="другой чат")
    assert not SelfTestChats.parse("")
