"""Regression tests: short cues must not fire inside unrelated words.

Each case below was misclassified before the word-boundary fix (for example
"here" inside "where", "мой" inside "домой", "вело" inside "привело", "кин"
inside "кино", "можно" inside "возможно", "был" inside "прибыль"). The intended
matches (compounds and inflections the rules were written for) must keep
working, so both directions are covered.
"""

import pytest

from referral_finder.classifier import (
    IRRELEVANT,
    JOB_INTEREST,
    REFERRAL_OFFER,
    REFERRAL_REQUEST,
    UNCERTAIN,
    classify,
)
from referral_finder.prefilter import prefilter


@pytest.mark.parametrize(
    "text, expected",
    [
        # Former false positives / wrong categories.
        ("where to get referral code?", REFERRAL_REQUEST),
        ("Еду домой, кто знает реферальную программу?", UNCERTAIN),
        ("Это привело к тому что я хочу уйти", UNCERTAIN),
        ("Кино смотрел, рефералку получил вчера", UNCERTAIN),
        ("Возможно, рефералка придёт завтра", UNCERTAIN),
        ("Прибыль от рефералки неплохая", UNCERTAIN),
        ("Пишите в вотсап насчёт рефералки", UNCERTAIN),
        ("my network of referral partners", UNCERTAIN),
        ("I would preferably work remotely", IRRELEVANT),
        ("Дело велось долго", IRRELEVANT),
        # Intended matches that must keep working.
        ("Подкиньте реферальную ссылку", REFERRAL_REQUEST),
        ("Закиньте рефку в лс", REFERRAL_REQUEST),
        ("Кинь рефку", REFERRAL_REQUEST),
        ("Передайте реферальный код, пожалуйста", REFERRAL_REQUEST),
        ("скинь рефку", REFERRAL_REQUEST),
        ("Отдам реферальную ссылку бесплатно", REFERRAL_OFFER),
        ("Продам реферальный код", REFERRAL_OFFER),
        ("Держите мою рефку", REFERRAL_OFFER),
        ("here is my referral link", REFERRAL_OFFER),
        ("Хочу подрабатывать велокурьером", JOB_INTEREST),
    ],
)
def test_classifier_word_boundaries(text, expected):
    assert classify(text).category == expected


@pytest.mark.parametrize(
    "text",
    ["Дело велось долго", "Это привело к ссорам", "всё вело к увольнению"],
)
def test_prefilter_ignores_vel_verbs(text):
    assert prefilter(text).matched is False


@pytest.mark.parametrize(
    "text",
    ["Ищу работу велокурьером", "велосипед для доставки", "нужен велодоставщик"],
)
def test_prefilter_keeps_bike_courier_words(text):
    result = prefilter(text)
    assert result.matched is True
    assert "prefilter.job_kind" in result.rule_ids
