"""Single notification-routing decision for an AI analysis result.

Two questions are kept separate:

* whether a message belongs to the referral domain at all (``category`` and
  ``relevant`` in :mod:`referral_finder.llm.schema`);
* where it must go: an urgent alert, the scheduled digest, or nowhere.

Only explicit allow-lists are used. A message never falls into the digest just
because it failed to qualify for an urgent alert: job offers, recruitment,
park advertisements, payout-timing questions and ordinary chatter are ignored.

Routing is intentionally independent of ``confidence``. A likely referral-code
request must reach the urgent alert even at medium confidence; the LLM expresses
that by choosing ``referral_request``.
"""

from __future__ import annotations

from typing import Optional

from ..classifier import (
    REFERRAL_INQUIRY,
    REFERRAL_REQUEST,
)

ROUTE_INSTANT = "instant"
ROUTE_DIGEST = "digest"
ROUTE_IGNORE = "ignore"
ROUTES = (ROUTE_INSTANT, ROUTE_DIGEST, ROUTE_IGNORE)

# Only an explicit request for a referral code/link is urgent.
INSTANT_CATEGORIES = (REFERRAL_REQUEST,)

# Referral-related but ambiguous. A referral offer (someone sharing their own
# code/link) is not a person seeking a code, so it is intentionally absent.
DIGEST_CATEGORIES = (REFERRAL_INQUIRY,)


def route_category(category: Optional[str], relevant: Optional[bool]) -> str:
    """Return ``instant``, ``digest`` or ``ignore`` for one stored result.

    ``relevant`` must be ``True``: an old or malformed row that marks a digest
    category as irrelevant is still ignored. Unknown categories and ``None``
    are ignored.
    """
    if category is None or relevant is not True:
        return ROUTE_IGNORE
    if category in INSTANT_CATEGORIES:
        return ROUTE_INSTANT
    if category in DIGEST_CATEGORIES:
        return ROUTE_DIGEST
    return ROUTE_IGNORE


def route_analysis(analysis) -> str:
    """Route an :class:`~referral_finder.llm.schema.AnalysisResult` (or None)."""
    if analysis is None:
        return ROUTE_IGNORE
    return route_category(
        getattr(analysis, "category", None),
        getattr(analysis, "relevant", None),
    )
