"""AI worker: provider outages lose nothing, and new messages are fast.

Offline only: temporary SQLite, fake providers, no network.
"""

import asyncio

from referral_finder.classifier import JOB_INTEREST
from referral_finder.ingest import MessageWriter
from referral_finder.llm import (
    AnalysisResult,
    BootstrapSteadyWorker,
    FakeProvider,
    LLMConnectionError,
    LLMTimeoutError,
)
from referral_finder.llm.versioning import effective_analysis_version
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

CHAT = -1001
MATCHING = "Ищу подработку курьером, подскажите про реферальную программу"
OK = AnalysisResult(JOB_INTEREST, True, 0.9, "ok")


def seed(store, message_id, text=MATCHING):
    store.save(IncomingMessage(chat_id=CHAT, message_id=message_id, date_utc=message_id,
                               received_at_utc=message_id, text=text, sender_id=7))


def ok_rows(store):
    return store._conn.execute(
        "SELECT message_id FROM message_ai_analysis WHERE status = 'ok' ORDER BY message_id"
    ).fetchall()


async def wait_until(predicate, timeout=3.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.002)
    raise AssertionError("condition was not met before the timeout")


class CycleWait:
    def __init__(self):
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        await asyncio.sleep(0)


def live_worker(store, provider, **kwargs):
    """Steady-only worker: messages saved after start() are analysed."""
    kwargs.setdefault("wait", CycleWait())
    return BootstrapSteadyWorker(store, provider, [CHAT], enabled=True,
                                 bootstrap_enabled=False, **kwargs)


async def test_outage_backs_off_and_loses_nothing(tmp_path):
    down = {"value": True}

    def handler(request):
        if down["value"]:
            return LLMConnectionError("network down")
        return OK

    with MessageStore(tmp_path / "db") as store:
        worker = live_worker(store, FakeProvider(handler))
        await worker.start()
        for message_id in (1, 2, 3):
            seed(store, message_id)
        await wait_until(lambda: worker.transient_errors >= 3)
        assert worker.backoff_seconds > 0
        assert ok_rows(store) == []
        # Nothing was recorded as a failed attempt during the outage.
        failures = store._conn.execute("SELECT COUNT(*) FROM message_ai_analysis").fetchone()[0]
        assert failures == 0
        down["value"] = False
        await wait_until(lambda: len(ok_rows(store)) == 3)
        assert worker.backoff_seconds == 0
        await worker.stop()


async def test_backoff_grows_and_caps():
    worker = BootstrapSteadyWorker(None, FakeProvider(), [CHAT], enabled=True,
                                   transient_backoff=(30, 60, 120, 300))
    seen = []
    for _ in range(6):
        worker._enter_backoff("timeout")
        seen.append(worker.backoff_seconds)
    assert seen == [30, 60, 120, 300, 300, 300]
    worker._leave_backoff()
    assert worker.backoff_seconds == 0


async def test_poisoned_message_is_recorded_after_cap(tmp_path):
    def handler(request):
        if "ядовитое" in request.text:
            return LLMTimeoutError("always times out")
        return OK

    with MessageStore(tmp_path / "db") as store:
        provider = FakeProvider(handler)
        worker = live_worker(store, provider, transient_cap=2, concurrency=1)
        await worker.start()
        seed(store, 1, MATCHING + " ядовитое")
        seed(store, 2)
        version = effective_analysis_version(provider.prompt_version, "")

        def poisoned_recorded():
            row = store.get_ai_analysis(CHAT, 1, "fake", "fake-model", version)
            return row is not None and row["status"] == "error"

        # Backoff waits are skipped by the injected CycleWait.
        await wait_until(poisoned_recorded)
        await wait_until(lambda: len(ok_rows(store)) == 1)
        await worker.stop()
        row = store.get_ai_analysis(CHAT, 1, "fake", "fake-model", version)
        assert row["attempts"] >= 1 and row["error"] == "timeout"


async def test_one_bad_message_does_not_pause_the_queue(tmp_path):
    def handler(request):
        if "ядовитое" in request.text:
            return LLMTimeoutError("always times out")
        return OK

    with MessageStore(tmp_path / "db") as store:
        # Real waits: a 30 s outage pause would make this test time out.
        worker = BootstrapSteadyWorker(store, FakeProvider(handler), [CHAT], enabled=True,
                                       bootstrap_enabled=False, poll_interval=60.0,
                                       concurrency=3, transient_cap=100)
        await worker.start()
        await asyncio.sleep(0.02)
        seed(store, 1, MATCHING + " ядовитое")
        for message_id in range(2, 8):
            seed(store, message_id)
        worker.wake()
        # Others got answers in the same chunks, so this is not an outage and
        # the queue is not paused because of the one bad message.
        await wait_until(lambda: len(ok_rows(store)) == 6, timeout=3.0)
        await worker.stop()


async def test_wake_starts_a_cycle_without_waiting_for_the_poll(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        worker = BootstrapSteadyWorker(store, FakeProvider(lambda r: OK), [CHAT], enabled=True,
                                       bootstrap_enabled=False, poll_interval=60.0)
        await worker.start()
        await asyncio.sleep(0.05)          # worker is now sleeping for 60 s
        seed(store, 1)
        worker.wake()
        await wait_until(lambda: len(ok_rows(store)) == 1, timeout=2.0)
        await worker.stop()


async def test_writer_wakes_listeners_after_a_successful_write(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        writer = MessageWriter(store)
        calls = []
        writer.add_listener(lambda: calls.append(1))
        await writer.start()
        message = IncomingMessage(chat_id=CHAT, message_id=1, date_utc=1, received_at_utc=1, text="x")
        await writer.submit(message)
        await writer.submit(message)  # duplicate: no new data, no signal
        await writer.flush()
        assert calls == [1]
        await writer.stop()


class SlowProvider(FakeProvider):
    """Async provider that records how many calls run at the same time."""

    def __init__(self):
        super().__init__(lambda r: OK)
        self.in_flight = 0
        self.max_in_flight = 0

    async def analyze(self, request):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.03)
        self.in_flight -= 1
        return OK


async def test_parallel_requests_and_queue_drained_without_poll_waits(tmp_path):
    with MessageStore(tmp_path / "db") as store:
        provider = SlowProvider()
        worker = BootstrapSteadyWorker(store, provider, [CHAT], enabled=True,
                                       bootstrap_enabled=False, poll_interval=60.0,
                                       batch_size=4, concurrency=3)
        await worker.start()
        await asyncio.sleep(0.02)
        for message_id in range(1, 11):
            seed(store, message_id)
        worker.wake()
        # 10 messages in batches of 4 without 60 s poll pauses between them.
        await wait_until(lambda: len(ok_rows(store)) == 10, timeout=3.0)
        assert provider.max_in_flight == 3
        await worker.stop()
