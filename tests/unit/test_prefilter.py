"""Tests for the independent keyword prefilter (no network, no DB)."""

from referral_finder.prefilter import (
    PREFILTER_VERSION,
    PrefilterResult,
    matches,
    prefilter,
)


# --- contract / boundary cases -------------------------------------------


def test_version_is_explicit():
    assert isinstance(PREFILTER_VERSION, str) and PREFILTER_VERSION


def test_empty_text_is_not_matched():
    result = prefilter("")
    assert result == PrefilterResult(False, ())
    assert result.matched is False
    assert result.rule_ids == ()
    assert result.version == PREFILTER_VERSION


def test_none_and_whitespace_are_not_matched():
    assert prefilter(None).matched is False
    assert prefilter("   \t\n ").matched is False


def test_punctuation_only_is_not_matched():
    assert prefilter("!!! ??? ... — ()").matched is False


def test_not_matched_result_has_no_rule_ids():
    result = prefilter("Сегодня отличная погода, идём гулять")
    assert result.matched is False
    assert result.rule_ids == ()


def test_matches_wrapper_mirrors_prefilter():
    assert matches("дайте реферальную ссылку") is True
    assert matches("просто болтаем о погоде") is False


def test_deterministic():
    text = "Ищу подработку курьером, дайте рефку"
    assert prefilter(text) == prefilter(text)


# --- positive matches -----------------------------------------------------


def test_referral_russian_matches():
    result = prefilter("Кто может скинуть реферальную ссылку?")
    assert result.matched is True
    assert "prefilter.referral" in result.rule_ids


def test_referral_transliteration_matches():
    result = prefilter("gde vzyat refku, podskazhite")
    assert result.matched is True
    assert "prefilter.referral" in result.rule_ids


def test_courier_word_form_matches():
    result = prefilter("Ищу подработку курьером")
    assert result.matched is True
    assert "prefilter.courier" in result.rule_ids


def test_delivery_matches():
    result = prefilter("Есть вакансии в доставке рядом с домом")
    assert result.matched is True
    assert "prefilter.delivery" in result.rule_ids


def test_job_kind_matches():
    assert "prefilter.job_kind" in prefilter("нужен пеший курьер").rule_ids
    assert "prefilter.job_kind" in prefilter("катаюсь велокурьером").rule_ids


def test_generic_job_phrase_matches():
    assert "prefilter.generic_job" in prefilter("Ищу работу, подскажите").rule_ids
    assert "prefilter.generic_job" in prefilter("Предлагаю работу с оплатой").rule_ids
    assert "prefilter.generic_job" in prefilter("Ищем подработку на вечер").rule_ids
    assert "prefilter.generic_job" in prefilter("Открыта вакансия").rule_ids


def test_generic_job_english_phrase_matches():
    assert "prefilter.generic_job" in prefilter("looking for a job in the city").rule_ids
    assert "prefilter.generic_job" in prefilter("hiring couriers, weekly pay").rule_ids


def test_case_and_punctuation_are_irrelevant():
    result = prefilter("КУРЬЕР!!! СРОЧНО???")
    assert result.matched is True
    assert "prefilter.courier" in result.rule_ids


def test_mixed_script_referral_matches():
    # "рeфералку" mixes Cyrillic with a Latin 'e'; normalization folds it.
    result = prefilter("рeфералку дадите?")
    assert result.matched is True
    assert "prefilter.referral" in result.rule_ids


def test_company_person_search_matches():
    for text in (
        "Кто работает в Яндексе?",
        "Есть знакомые в Яндекс Еде?",
        "Кто-нибудь работает курьером в Самокате?",
        "Есть тут сотрудники Озона?",
        "Кто может подсказать, как связаться с человеком из этой компании?",
        "Who works at Yandex?",
        "Do you know anyone at Ozon?",
        "kto rabotaet v yandeks",
        "est znakomye v ozon",
    ):
        result = prefilter(text)
        assert result.matched is True, text
        assert "prefilter.company_person" in result.rule_ids, text


def test_company_work_word_orders_match():
    for text in (
        "Кто-то в Пятерочке работает? Как там? Тяжёлых заказов много?",
        "Кто в Купере работал?",
        "В Еде кто-нибудь работает?",
        "В Пятерочке норм работать?",
    ):
        result = prefilter(text)
        assert result.matched is True, text
        assert "prefilter.company_work" in result.rule_ids, text


def test_company_stem_inflections_match():
    for text in (
        "Работал в Пятерочке",
        "В Пятерочке работа",
        "Работаю в Купере",
        "В Купере трудится знакомый",
        "В Лавке работают",
        "Работа в Лавке",
        "В Самокате работал",
        "Работаю в Самокате",
        "В Яндекс.Еде работал",
        "В Яндексе Еде работают?",
        "Яндекс Еда: кто работает?",
    ):
        result = prefilter(text)
        assert result.matched is True, text
        assert "prefilter.company_work" in result.rule_ids, text


def test_eda_shorthand_job_search_context_matches():
    for text in (
        "есть парк в Еде, чтобы можно было работать?",
        "как устроиться в Еду",
        "перейти работать в Еду",
        "В Еде кто-нибудь работает?",
        "В Еде норм работать?",
    ):
        result = prefilter(text)
        assert result.matched is True, text
        assert "prefilter.company_work" in result.rule_ids, text


def test_eda_current_job_report_alone_is_not_matched():
    text = (
        "Казань, вчера и позавчера работал, все заказы были минимум 150 руб, "
        "даже если кэфов нет, а сегодня все по 70 руб, только под вечер когда "
        "спрос был, стали по 100 руб, что за ерунда? Я сегодня 3-ий день "
        "работаю в еде"
    )
    assert prefilter(text).matched is False


def test_eda_current_job_with_switch_intent_still_matches():
    for text in (
        "Я сегодня 3-ий день работаю в Еде, но хочу перейти работать в Яндекс Лавку",
        "работаю в Еде, хочу перейти на другую работу",
    ):
        result = prefilter(text)
        assert result.matched is True, text
        assert "prefilter.company_work" in result.rule_ids, text


def test_company_mention_or_support_contact_is_not_person_search():
    for text in (
        "Яндекс доставил заказ",
        "Какой телефон службы поддержки Яндекса?",
        "Оставьте свои контакты",
    ):
        result = prefilter(text)
        assert "prefilter.company_person" not in result.rule_ids, text
        assert result.matched is False, text


def test_bare_company_mentions_are_not_matched():
    # A company name alone (or with unrelated words) must not open the gate.
    for text in (
        "Пятерочка рядом с домом",
        "Купил продукты в Пятерочке",
        "Люблю Купер",
        "В Лавке свежие продукты",
        "В Еде много калорий",
        "Яндекс Еда доставила заказ",
        "В Пятерочке хорошие условия",
        "Кто-то в Пятерочке?",
    ):
        result = prefilter(text)
        assert result.matched is False, text
        assert result.rule_ids == (), text


# --- negative / precision guardrails --------------------------------------


def test_unrelated_topics_are_not_matched():
    for text in (
        "Кто смотрел вчерашний матч?",
        "Завтра едем на дачу, кто с нами?",
        "Продаю детскую коляску, недорого",
    ):
        assert prefilter(text).matched is False, text


def test_bare_work_words_are_not_matched():
    # Generic words alone must not open the gate; only precise phrases do.
    for text in (
        "Работа над проектом идёт полным ходом",
        "Это хорошая работа, мне нравится",
        "Nice work!",
        "That is a good job",
        "work in progress",
    ):
        assert prefilter(text).matched is False, text


def test_referral_negation_still_opens_the_gate():
    # The prefilter is recall-oriented: it does not resolve intent, so a
    # referral word is still routed onward (the AI stage decides later).
    assert prefilter("Рефералка не нужна, спасибо").matched is True
