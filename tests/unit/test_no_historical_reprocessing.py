"""Audit tests: deploy new rules without re-processing historical messages.

These tests use only a tiny temporary SQLite database (at most four messages).
They do not read the working database and never contact Telegram or an LLM.
"""

from __future__ import annotations

from referral_finder.classifier import REFERRAL_REQUEST
from referral_finder.llm.prompt import PROMPT_VERSION
from referral_finder.llm.schema import AnalysisResult, ai_analysis_row
from referral_finder.llm.versioning import effective_analysis_version
from referral_finder.models import IncomingMessage
from referral_finder.prefilter import PREFILTER_VERSION
from referral_finder.storage import MessageStore

CHAT = -1001234567890
PROVIDER = "fake"
MODEL = "fake-model"


def seed(store, message_id, text="text"):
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


def selected_ids(store, *, steady_only=False, prefilter_version=PREFILTER_VERSION):
    version = effective_analysis_version(PROMPT_VERSION, "")
    return sorted(
        message_id
        for batch in store.iter_ai_unprocessed(
            PROVIDER,
            MODEL,
            version,
            prefilter_version=prefilter_version,
            steady_only=steady_only,
            chat_ids=[CHAT],
        )
        for _, message_id, _ in batch
    )


def test_rule_versions_are_pinned_to_avoid_automatic_history_reprocessing():
    # Deliberate deployment guard. Bumping either version makes old rows
    # eligible again: prefilter rows are keyed by PREFILTER_VERSION and AI rows
    # by the prompt version. A future re-analysis must be an explicit migration.
    assert PREFILTER_VERSION == "prefilter-2026.11.1"
    assert PROMPT_VERSION == "prompt-2026.12"


def test_old_rejected_messages_are_skipped_under_the_pinned_prefilter_version(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        seed(store, 2)
        store.save_prefilter_results(
            [
                (CHAT, 1, PREFILTER_VERSION, 0, "[]", 1),
                (CHAT, 2, PREFILTER_VERSION, 0, "[]", 1),
            ]
        )

        # Even the non-steady/manual selection path does not re-check them,
        # because the rule version is pinned rather than incremented.
        assert selected_ids(store) == []
    finally:
        store.close()


def test_steady_watermark_protects_old_history_from_a_prefilter_version_change(
    tmp_path,
):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1)
        seed(store, 2)
        # A pre-upgrade snapshot boundary: messages 1-2 are historical.
        store.initialize_steady_boundary([CHAT], clock=lambda: 100)
        # Simulate decisions stored under a different prefilter version.
        store.save_prefilter_results(
            [
                (CHAT, 1, "prefilter-old", 0, "[]", 1),
                (CHAT, 2, "prefilter-old", 0, "[]", 2),
            ]
        )
        # New incoming messages after the boundary must use the new rules.
        seed(store, 3, "Есть код для подключения?")
        seed(store, 4, "Кто может пригласить?")

        ids = selected_ids(store, steady_only=True, prefilter_version="prefilter-new")
        assert ids == [3, 4]

        count = store.count_ai_unprocessed(
            PROVIDER,
            MODEL,
            effective_analysis_version(PROMPT_VERSION, ""),
            prefilter_version="prefilter-new",
            steady_only=True,
            chat_ids=[CHAT],
        )
        assert count == 2
    finally:
        store.close()


def test_bootstrap_selection_is_prompt_version_keyed_so_pinning_matters(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, 1, "old historical message")
        store.snapshot_bootstrap([CHAT], limit=10, clock=lambda: 100)
        version = effective_analysis_version(PROMPT_VERSION, "")
        store.upsert_ai_analysis(
            [
                ai_analysis_row(
                    CHAT,
                    1,
                    AnalysisResult(REFERRAL_REQUEST, True, 0.9, "test"),
                    provider=PROVIDER,
                    model=MODEL,
                    prompt_version=version,
                    prompt_hash="hash",
                    analyzed_at_utc=100,
                )
            ]
        )

        # Under the pinned current version the old bootstrap item is already
        # done, so it is not re-analysed or re-notified.
        assert list(
            store.iter_ai_bootstrap(PROVIDER, MODEL, version, chat_ids=[CHAT])
        ) == []

        # This demonstrates the hazard the pin avoids: a different prompt
        # version would make the same historical item eligible again.
        other = effective_analysis_version(PROMPT_VERSION + "-next", "")
        other_ids = [
            message_id
            for batch in store.iter_ai_bootstrap(
                PROVIDER, MODEL, other, chat_ids=[CHAT]
            )
            for _, message_id, _ in batch
        ]
        assert other_ids == [1]
    finally:
        store.close()
