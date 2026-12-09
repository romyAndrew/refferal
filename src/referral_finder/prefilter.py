"""Independent keyword/template prefilter.

A pure, deterministic gate: no network, no Telegram, no AI, no database. It
decides whether a message text is *potentially* related to the courier-job /
referral domain, so that only a reduced set of messages is later sent for a
semantic (AI) classification.

This module is intentionally independent of
:func:`referral_finder.classifier.classify`: it reuses only the shared
:func:`~referral_finder.classifier.normalize` text normalization and never
consults the classifier's category. The rule-based classifier stays a separate
baseline for comparison.

The gate favours recall (missing a relevant message is worse than a few extra
false positives); every rule has a stable id so False Positive/False Negative
analysis can be done per rule without storing the message text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Tuple

from .classifier import normalize

# Deliberately pinned to the pre-upgrade value. The selection joins a message's
# stored decision by this version; incrementing it would make every message
# without a row for the new version eligible again and re-check historical
# history. The current rules below still apply to all new incoming messages,
# which have no stored decision yet. A future history migration must be explicit
# and use its own cutoff/state.
PREFILTER_VERSION = "prefilter-2026.11.1"


@dataclass(frozen=True)
class PrefilterResult:
    """Outcome of the prefilter for one message text.

    ``matched`` is ``True`` when at least one rule fired (the message should be
    considered for the next stage). ``rule_ids`` are the stable ids of the fired
    rules (no message text). ``version`` identifies the rule set used.
    """

    matched: bool
    rule_ids: Tuple[str, ...]
    version: str = PREFILTER_VERSION


@dataclass(frozen=True)
class PrefilterRule:
    id: str
    pattern: "re.Pattern[str]"


# --- recognition fragments -----------------------------------------------
# Distributed domain terms that are distinctive enough to fire on their own.
_REFERRAL = (
    r"(?:реферал\w*|рефк\w*|реф[-\s]?код\w*|пригласительн\w*|приглаш\w*|"
    r"приглас\w*|инвайт\w*|refer\w*|refk\w*|invite\w*)"
)
_COURIER = r"(?:курьер\w*|курер\w*|courier\w*|kuryer\w*|kurier\w*)"
_DELIVERY = r"(?:доставк\w*|развоз\w*|deliver\w*|dostavk\w*)"
# ``вело`` must start a longer word (велокурьер, велосипед, велодоставка), so
# verbs such as "привело", "вело", "велось", "развело" do not open the gate.
_JOB_KIND = r"(?:пеш(?:ий|ем|ком|еход\w*)|(?<!\w)вело(?!сь(?!\w))\w+|самокат\w*|водител\w*)"

# A code/link request can be phrased without any explicit referral word, for
# example "Есть код для подключения?" or "Нужна ссылка для регистрации". Such
# messages must still reach the AI stage; otherwise a likely lead would be
# dropped before classification. The code/link word must sit next to an access
# context so bare mentions (e.g. "код от домофона") do not open the gate.
_ACCESS_CODE = r"(?:промокод\w*|купон\w*|код\w*|ссылк\w*|link\w*|code\w*)"
_ACCESS_CONTEXT = (
    r"(?:подключ\w*|регистрац\w*|зарегистр\w*|оформл\w*|приглаш\w*|"
    r"приглас\w*|инвайт\w*|invite\w*|register\w*|sign[\s-]?up)"
)
_REFERRAL_CODE_REQUEST = (
    r"(?:"
    + _ACCESS_CODE
    + r"[^.!?]{0,40}?"
    + _ACCESS_CONTEXT
    + r"|"
    + _ACCESS_CONTEXT
    + r"[^.!?]{0,40}?"
    + _ACCESS_CODE
    + r")"
)

# Delivery-company names recognized by their stems, independent of inflection.
# Bare mentions are deliberately not enough: the stem must co-occur with a work
# cue (see ``_COMPANY_WORK``). The ambiguous shorthand "в Еде" is handled
# separately below.
_COMPANY_ROOT = (
    r"(?<!\w)(?:"
    r"пятероч\w*|купер\w*|лавк\w*|самокат\w*|"
    r"яндекс\w*[\s.]?ед\w*|yandex[\s.]?e(?:da|ats)\w*"
    r")"
)
_WORK_CUE = r"(?:работ\w*|подработ\w*|труд(?:ится|ятся|ился|илась|иться))"

# "в Еде" is a common shorthand for Yandex Eda, but it also appears in ordinary
# current-job reports ("работаю в Еде"). Fire only when a work/transition cue
# sits around it; this keeps job-search and park/work questions while avoiding a
# bare first-person status mention. No negative exclusion is used, so a message
# that also expresses an intent to switch jobs is still routed onward.
_EDA_SHORTHAND = r"(?<!\w)в\s+ед(?:е|у)\b"
_EDA_TRANSITION = (
    r"(?:перейти|перехожу|переходить|перейду|уйти|ухожу|уходить|"
    r"устро\w*|устраива\w*)"
)
_EDA_CONTEXT = (
    r"(?:"
    + _EDA_SHORTHAND
    + r"[^.!?]{0,40}?(?:"
    + _WORK_CUE
    + r"|"
    + _EDA_TRANSITION
    + r")"
    + r"|"
    + _EDA_TRANSITION
    + r"[^.!?]{0,40}?"
    + _EDA_SHORTHAND
    + r")"
)

# Company + work cue in either order. This catches word orders the more
# person-oriented ``_COMPANY_PERSON`` rule misses, while still requiring an
# explicit work word so a bare brand mention does not open the gate.
_COMPANY_WORK = (
    r"(?:"
    + _COMPANY_ROOT
    + r"[^.!?]{0,40}?"
    + _WORK_CUE
    + r"|"
    + _WORK_CUE
    + r"[^.!?]{0,40}?"
    + _COMPANY_ROOT
    + r"|"
    + _EDA_CONTEXT
    + r")"
)

# Person/employee/acquaintance search tied to a company or service. This is a
# *weak* lead signal: the author looks for someone who works (or might know
# someone) in a company, without asking for a referral or a job. Deliberately
# not triggered by a bare company mention or by a request for the company's own
# contact details (phone/site/requisites).
_COMPANY_PERSON = (
    r"(?:"
    # RU: "кто (нибудь/то) работает ... в <...>"
    r"кто[\s-]?(?:нибудь|то)?\s*(?:тут\s+|здесь\s+|сейчас\s+)?"
    r"(?:работает|работают|трудится|трудятся)\b[^.!?]{0,40}\bв\s+\S+"
    # RU: "<person> из (этой) компании"
    r"|(?:человек\w*|сотрудник\w*|работник\w*|коллег\w*|знаком\w*)\s+из\s+"
    r"(?:этой\s+|этого\s+)?(?:компани\w*|фирм\w*|сервис\w*|организац\w*|работодател\w*)"
    # RU: "есть (ли) (тут) знакомые/сотрудники/..."
    r"|(?:есть|имеются|ищу|найти|найду)\s+(?:ли\s+)?(?:тут\s+|здесь\s+)?"
    r"(?:знаком\w*|сотрудник\w*|человек\w*|работник\w*)"
    # RU: "знакомые/сотрудники ... в/из/с <...>"
    r"|(?:знаком\w*|сотрудник\w*|человек\w*|работник\w*)\s+(?:в|из|с)\s+\S+"
    # EN
    r"|who\s+(?:here\s+|else\s+)?works\s+(?:at|for|in)\s+\S+"
    r"|(?:anyone|anybody)\s+(?:here\s+)?works\s+(?:at|for|in)\s+\S+"
    r"|(?:know|knows)\s+(?:anyone|someone|somebody|a\s+person)\s+(?:at|from|in)\s+\S+"
    r"|any\s+(?:employees?|staff|people)\s+(?:at|from|in)\s+\S+"
    r"|(?:someone|a\s+person|an?\s+employee)\s+works\s+(?:at|for|in)\s+\S+"
    r"|contact\s+(?:someone|a\s+person|an?\s+employee)\s+(?:at|from|in)\s+\S+"
    # translit
    r"|kto[\s-]?nibud\s+rabotaet\s+v\s+\S+"
    r"|kto\s+rabotaet\s+v\s+\S+"
    r"|est\s+(?:li\s+)?(?:tut\s+)?znakomye?\s+v\s+\S+"
    r"|znakomye?\s+v\s+\S+"
    r"|sotrudniki?\s+\S+"
    r")"
)

# Generic job-search phrasing. Deliberately *not* bare "работ"/"work"/"job":
# those words alone are too broad. A generic term fires only inside a precise
# phrase or collocation (a search/intent verb plus a work noun, or a distinct
# job-search word such as "подработка"/"вакансия").
_GENERIC_JOB = (
    r"(?:подработ\w*|подрабатыва\w*|ваканси\w*|"
    r"(?:ищу|ищем|найти|найду|поиск|в\s+поиске)\s+(?:работ\w*|заработ\w*)|"
    r"предлага\w*\s+работ\w*|"
    r"нужн\w*\s+работ\w*|"
    r"looking\s+for\s+(?:a\s+|an\s+)?(?:job|work)|"
    r"need\s+(?:a\s+)?(?:job|work)|"
    r"part[-\s]?time\s+(?:job|work)|"
    r"hiring|vacanc(?:y|ies)|recruit\w*)"
)


def _rule(rule_id: str, pattern: str) -> PrefilterRule:
    return PrefilterRule(rule_id, re.compile(pattern, re.IGNORECASE))


# Order is stable and defines the order of ``rule_ids`` in a result.
RULES: Tuple[PrefilterRule, ...] = (
    _rule("prefilter.referral", _REFERRAL),
    _rule("prefilter.referral_code_request", _REFERRAL_CODE_REQUEST),
    _rule("prefilter.courier", _COURIER),
    _rule("prefilter.delivery", _DELIVERY),
    _rule("prefilter.job_kind", _JOB_KIND),
    _rule("prefilter.company_person", _COMPANY_PERSON),
    _rule("prefilter.company_work", _COMPANY_WORK),
    _rule("prefilter.generic_job", _GENERIC_JOB),
)


def prefilter(text: str, catalog=None) -> PrefilterResult:
    """Return whether ``text`` potentially matches the target domain.

    Empty/whitespace-only text (or ``None``) yields ``matched=False`` with no
    rules. The decision is a plain union of independent rule matches and never
    depends on :func:`referral_finder.classifier.classify`.

    When a company ``catalog`` is provided, an additional catalog-assisted rule
    (``prefilter.company_alias_person``) fires if a known company alias appears
    next to a person/employee cue. The universal ``prefilter.company_person``
    rule still detects employee/acquaintance search for companies not in the
    catalog; neither rule treats a bare brand mention as a match.
    """
    normalized = normalize(text)
    if not normalized:
        return PrefilterResult(False, ())
    matched = [rule.id for rule in RULES if rule.pattern.search(normalized)]
    if catalog is not None and "prefilter.company_person" not in matched:
        if catalog.has_person_search(normalized):
            matched.append("prefilter.company_alias_person")
    return PrefilterResult(bool(matched), tuple(matched))


def matches(text: str) -> bool:
    """Convenience boolean wrapper around :func:`prefilter`."""
    return prefilter(text).matched


def effective_prefilter_version(catalog=None) -> str:
    """Effective prefilter version: rules version + catalog content hash.

    Changing ``config/companies.yaml`` changes the hash and therefore the
    effective version, so previously stored decisions (including rejections)
    are re-checked under the new version instead of being reused.
    """
    if catalog is None:
        return PREFILTER_VERSION
    content_hash = getattr(catalog, "content_hash", "") or ""
    if not content_hash:
        return PREFILTER_VERSION
    return f"{PREFILTER_VERSION}+c{content_hash[:12]}"
