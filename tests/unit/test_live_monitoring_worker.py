"""Live-only monitoring tests (no bootstrap history, no network).

These tests use a temporary SQLite database and the deterministic FakeProvider.
They verify that disabling bootstrap fixes a persistent per-chat boundary, never
analyses old history, and still routes new messages through the production
prefilter before the provider.
"""

import asyncio

from referral_finder.classifier import JOB_INTEREST
from referral_finder.llm import AnalysisResult, BootstrapSteadyWorker, FakeProvider
from referral_finder.llm.versioning import effective_analysis_version
from referral_finder.models import IncomingMessage
from referral_finder.prefilter import PREFILTER_VERSION
from referral_finder.storage import MessageStore

CHAT_A = -1001
MATCHING = "Ищу подработку курьером, подскажите про реферальную программу"
UNRELATED = "Сегодня отличная погода, идём гулять"


def seed(store, chat_id, message_id, text=MATCHING):
    store.save(
        IncomingMessage(
            chat_id=chat_id,
            message_id=message_id,
            date_utc=message_id,
            received_at_utc=message_id,
            text=text,
            sender_id=7,
        )
    )


def provider_ok():
    return FakeProvider(
        handler=lambda request: AnalysisResult(JOB_INTEREST, True, 0.9, "ok")
    )


class CycleWait:
    def __init__(self):
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        await asyncio.sleep(0)


def build(store, provider, **kwargs):
    kwargs.setdefault("enabled", True)
    kwargs.setdefault("bootstrap_enabled", False)
    kwargs.setdefault("wait", CycleWait())
    return BootstrapSteadyWorker(store, provider, [CHAT_A], **kwargs)


async def wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition was not met before the timeout")


async def test_live_only_skips_old_history_and_sets_boundary(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        for message_id in (1, 2, 3):
            seed(store, CHAT_A, message_id)
        provider = provider_ok()
        worker = build(store, provider)

        await worker.start()
        try:
            state = store.get_bootstrap_state(CHAT_A)
            assert state["status"] == "done"
            assert state["selected_count"] == 0
            assert state["steady_after_message_id"] == 3
            assert worker.bootstrap_done is True
            assert worker.phase == "steady"
            await wait_until(lambda: worker.cycles >= 2)
        finally:
            await worker.stop()

        assert provider.calls == []
        version = effective_analysis_version(provider.prompt_version, "")
        assert list(
            store.iter_ai_bootstrap("fake", "fake-model", version)
        ) == []
        for message_id in (1, 2, 3):
            assert (
                store.get_ai_analysis(
                    CHAT_A, message_id, "fake", "fake-model", version
                )
                is None
            )
    finally:
        store.close()


async def test_live_only_new_messages_use_prefilter(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, CHAT_A, 1)
        provider = provider_ok()
        worker = build(store, provider)

        await worker.start()
        try:
            seed(store, CHAT_A, 2, text=UNRELATED)
            await wait_until(
                lambda: store.get_prefilter_result(
                    CHAT_A, 2, PREFILTER_VERSION
                )
                is not None
            )
            await wait_until(lambda: worker.steady_processed >= 1)
            assert provider.calls == []

            seed(store, CHAT_A, 3, text=MATCHING)
            await wait_until(lambda: worker.steady_processed >= 2)
        finally:
            await worker.stop()

        assert len(provider.calls) == 1
        version = effective_analysis_version(provider.prompt_version, "")
        assert (
            store.get_ai_analysis(CHAT_A, 2, "fake", "fake-model", version)
            is None
        )
        assert (
            store.get_ai_analysis(CHAT_A, 3, "fake", "fake-model", version)
            is not None
        )
        rejected = store.get_prefilter_result(CHAT_A, 2, PREFILTER_VERSION)
        assert rejected["matched"] is False
    finally:
        store.close()


async def test_live_only_restart_keeps_boundary_and_processes_offline_messages(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        for message_id in (1, 2):
            seed(store, CHAT_A, message_id)
        first = provider_ok()
        worker = build(store, first)
        await worker.start()
        try:
            await wait_until(lambda: worker.cycles >= 1)
        finally:
            await worker.stop()
        assert store.get_bootstrap_state(CHAT_A)["steady_after_message_id"] == 2

        # Arrived while the application was offline: they must not be absorbed
        # into a new boundary on restart.
        seed(store, CHAT_A, 3)
        seed(store, CHAT_A, 4)

        second = provider_ok()
        restarted = build(store, second)
        await restarted.start()
        try:
            state = store.get_bootstrap_state(CHAT_A)
            assert state["steady_after_message_id"] == 2
            await wait_until(lambda: restarted.steady_processed >= 2)
        finally:
            await restarted.stop()

        assert len(second.calls) == 2
        version = effective_analysis_version(second.prompt_version, "")
        for message_id in (3, 4):
            assert (
                store.get_ai_analysis(
                    CHAT_A, message_id, "fake", "fake-model", version
                )
                is not None
            )
        for message_id in (1, 2):
            assert (
                store.get_ai_analysis(
                    CHAT_A, message_id, "fake", "fake-model", version
                )
                is None
            )
    finally:
        store.close()


async def test_disabled_live_only_worker_takes_no_boundary_and_calls_no_provider(tmp_path):
    store = MessageStore(tmp_path / "m.db")
    try:
        seed(store, CHAT_A, 1)
        provider = provider_ok()
        worker = build(store, provider, enabled=False)

        await worker.start()
        await worker.stop()

        assert provider.calls == []
        assert store.get_bootstrap_state(CHAT_A) is None
    finally:
        store.close()
