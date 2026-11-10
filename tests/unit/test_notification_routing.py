"""Focused routing tests for referral alerts and digests (no network)."""

from __future__ import annotations

import pytest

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
from referral_finder.llm.digest import DIGEST_CATEGORIES
from referral_finder.llm.prompt import system_instructions
from referral_finder.llm.routing import (
    ROUTE_DIGEST,
    ROUTE_IGNORE,
    ROUTE_INSTANT,
    route_analysis,
    route_category,
)
from referral_finder.llm.schema import AnalysisResult
from referral_finder.llm.service import MessageAnalysisService
from referral_finder.llm.fake import FakeProvider
from referral_finder.models import IncomingMessage
from referral_finder.prefilter import matches
from referral_finder.storage import MessageStore

CHAT = -1001234567890

JOB_AND_PARK_ADS = (
    "С 01.11.26 по 30.11.26 стартовал розыгрыш нового электровелосипеда "
    "среди курьеров нашего парка! Подключение к ФЛАКС — Я.Еда Авто...",
    "Подработка на 2 часа, оплата 5500",
    "Нужен курьер 20к день",
    "Ребята курьеры нужны в пиццерии за заказ 300-350",
    "Срочно требуются водители, оплата от 30000 до 100000 рублей за рейс",
    "Ищем ответственных и надежных водителей для регулярных междугородних рейсов",
)

PAYOUT_QUESTIONS = (
    "Пришла кому рефка за 25?",
    "Рефералка 26-01 пришла кому-нибудь?",
    "Кому-нибудь начислили реферальные за прошлую неделю?",
    "Когда придёт рефералка?",
    "Кто получил выплату за приглашённого друга?",
    "Выплаты за рефералов уже пришли?",
)

EXPLICIT_REQUESTS = (
    "Есть у кого реферальный код Яндекс Еды?",
    "Киньте рефку для регистрации курьером",
    "Нужна ссылка для регистрации по приглашению",
    "У кого есть промокод для новых курьеров?",
    "Можно чей-нибудь реферальный код?",
    "Ищу рефералку для подключения к Яндекс Доставке",
    "Дайте ссылку, чтобы зарегистрироваться по рефералке",
)

LIKELY_REQUESTS = (
    "Есть код для подключения?",
    "Кто может пригласить?",
    "Нужна рефка, куда обратиться?",
)

AUDIT_EXPECTATIONS = (
    ("Есть код для подключения?", REFERRAL_REQUEST, True, ROUTE_INSTANT),
    ("Кто может пригласить?", REFERRAL_REQUEST, True, ROUTE_INSTANT),
    ("Нужна рефка, куда обратиться?", REFERRAL_REQUEST, True, ROUTE_INSTANT),
    ("Ищу рефералку для регистрации", REFERRAL_REQUEST, True, ROUTE_INSTANT),
    ("Киньте реферальную ссылку", REFERRAL_REQUEST, True, ROUTE_INSTANT),
)

DIGEST_ONLY = (
    "Где-то тут обсуждали реферальную программу, не помню подробностей",
    "Можно ли зарегистрироваться по приглашению?",
    "Кто-то скидывал реферальную ссылку, но не уверен, для чего",
)

IRRELEVANT_MESSAGES = (
    "Сегодня отличная погода, идём гулять",
    "Продаю детскую коляску, недорого",
    "Кто смотрел вчерашний матч?",
)


@pytest.mark.parametrize(
    "category,relevant,expected",
    [
        (REFERRAL_REQUEST, True, ROUTE_INSTANT),
        (REFERRAL_INQUIRY, True, ROUTE_DIGEST),
        (REFERRAL_OFFER, True, ROUTE_IGNORE),
        (JOB_INTEREST, True, ROUTE_IGNORE),
        (RECRUITMENT_OFFER, True, ROUTE_IGNORE),
        (COMPANY_CONTACT_SEARCH, True, ROUTE_IGNORE),
        (PAYOUT_STATUS_INQUIRY, False, ROUTE_IGNORE),
        (IRRELEVANT, False, ROUTE_IGNORE),
        (UNCERTAIN, None, ROUTE_IGNORE),
        ("vendor_new_category", True, ROUTE_IGNORE),
        (None, None, ROUTE_IGNORE),
    ],
)
def test_route_table(category, relevant, expected):
    assert route_category(category, relevant) == expected


def test_referral_inquiry_is_digest_only_and_never_instant():
    assert route_analysis(AnalysisResult(REFERRAL_INQUIRY, True, 0.99, "")) == ROUTE_DIGEST


@pytest.mark.parametrize("text,category,relevant,expected_route", AUDIT_EXPECTATIONS)
def test_audit_examples_are_instant_requests(text, category, relevant, expected_route):
    # Fixed expected LLM responses: no API call is made.
    analysis = AnalysisResult(category, relevant, 0.55, "")
    assert route_analysis(analysis) == expected_route
    assert matches(text) is True


@pytest.mark.parametrize("text", EXPLICIT_REQUESTS + LIKELY_REQUESTS)
def test_likely_referral_requests_are_instant_even_at_medium_confidence(text):
    # Routing deliberately ignores confidence: the category is the decision.
    assert text  # the examples are documented in the prompt and below
    analysis = AnalysisResult(REFERRAL_REQUEST, True, 0.55, "")
    assert route_analysis(analysis) == ROUTE_INSTANT


@pytest.mark.parametrize("text", DIGEST_ONLY)
def test_ambiguous_referral_messages_go_to_digest(text):
    assert text
    analysis = AnalysisResult(REFERRAL_INQUIRY, True, 0.4, "")
    assert route_analysis(analysis) == ROUTE_DIGEST


@pytest.mark.parametrize("text", JOB_AND_PARK_ADS)
def test_job_park_and_recruitment_examples_are_never_notified(text):
    assert text
    for category in (JOB_INTEREST, RECRUITMENT_OFFER):
        assert route_category(category, True) == ROUTE_IGNORE


@pytest.mark.parametrize("text", PAYOUT_QUESTIONS)
def test_payout_question_examples_are_never_notified(text):
    assert text
    assert route_category(PAYOUT_STATUS_INQUIRY, False) == ROUTE_IGNORE
    # Defense in depth: even a stale/malformed digest-eligible category row with
    # relevant=False must not reach notifications.
    assert route_category(REFERRAL_INQUIRY, False) == ROUTE_IGNORE


@pytest.mark.parametrize("text", IRRELEVANT_MESSAGES)
def test_irrelevant_messages_go_nowhere(text):
    assert text
    assert route_category(IRRELEVANT, False) == ROUTE_IGNORE


def test_digest_allowlist_is_referral_only():
    assert set(DIGEST_CATEGORIES) == {REFERRAL_INQUIRY}
    for forbidden in (
        REFERRAL_OFFER,
        JOB_INTEREST,
        RECRUITMENT_OFFER,
        COMPANY_CONTACT_SEARCH,
        PAYOUT_STATUS_INQUIRY,
        REFERRAL_REQUEST,
        IRRELEVANT,
        UNCERTAIN,
    ):
        assert forbidden not in DIGEST_CATEGORIES


def test_referral_offer_is_not_a_seeker_lead():
    # Someone sharing their own code is not the person we are looking for.
    assert route_analysis(AnalysisResult(REFERRAL_OFFER, True, 0.99, "")) == ROUTE_IGNORE


@pytest.mark.parametrize("text", LIKELY_REQUESTS)
def test_prefilter_does_not_drop_indirect_referral_requests(text):
    assert matches(text) is True


def test_prefilter_ignores_unrelated_code_context():
    assert matches("Нужен код от домофона") is False


def test_prompt_contains_routing_categories_and_negative_examples():
    text = system_instructions()
    assert "referral_inquiry" in text
    assert "payout_status_inquiry" in text
    assert "Пришла кому рефка за 25?" in text
    assert "Когда придёт рефералка?" in text
    assert "recruitment" in text
    assert "парк" in text
    assert "relevant=false" in text


async def test_service_and_digest_store_follow_the_same_routing(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        # Seed source rows and use a deterministic fake provider (no API calls).
        messages = [
            (1, "Есть код для подключения?"),
            (2, "Можно ли зарегистрироваться по приглашению?"),
            (3, "Когда придёт рефералка?"),
            (4, "Нужен курьер 20к день"),
            (5, "Срочно требуются водители, оплата за рейс"),
        ]
        for message_id, text in messages:
            store.save(
                IncomingMessage(
                    chat_id=CHAT,
                    message_id=message_id,
                    date_utc=message_id,
                    received_at_utc=message_id,
                    text=text,
                    sender_id=7,
                    chat_title="Chat",
                    chat_username="chat",
                    message_url=f"https://t.me/chat/{message_id}",
                )
            )

        responses = {
            messages[0][1]: AnalysisResult(REFERRAL_REQUEST, True, 0.55, ""),
            messages[1][1]: AnalysisResult(REFERRAL_INQUIRY, True, 0.4, ""),
            messages[2][1]: AnalysisResult(PAYOUT_STATUS_INQUIRY, False, 0.9, ""),
            messages[3][1]: AnalysisResult(JOB_INTEREST, True, 0.9, ""),
            messages[4][1]: AnalysisResult(RECRUITMENT_OFFER, True, 0.9, ""),
        }
        provider = FakeProvider.from_mapping(responses)
        service = MessageAnalysisService(
            store, provider, enabled=True, notification_pending=True
        )

        for message_id, text in messages:
            await service.analyze(CHAT, message_id, text)

        # Only the explicit request gets a durable instant-notification marker.
        pending = store.get_notification(CHAT, 1, REFERRAL_REQUEST)
        assert pending is not None and pending["status"] == "pending"
        for message_id in (2, 3, 4, 5):
            assert store.get_notification(CHAT, message_id, REFERRAL_REQUEST) is None

        # Only the ambiguous referral message is eligible for the digest.
        digest_rows = store.fetch_alert_digest_pending(
            0, 2 ** 63 - 1, DIGEST_CATEGORIES
        )
        assert [row["message_id"] for row in digest_rows] == [2]

        # Stored categories remain readable, including the payout inquiry.
        assert store.get_ai_analysis(
            CHAT, 3, provider.provider_name, provider.model,
            service._effective_version(),
        )["category"] == PAYOUT_STATUS_INQUIRY
    finally:
        store.close()
