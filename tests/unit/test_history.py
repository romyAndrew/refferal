"""Tests for bounded history reconciliation.

All tests use a fake Telethon-like client, a temporary SQLite database, and the
real :class:`MessageWriter`. No network access and no real Telegram account are
used.
"""

import asyncio
import sqlite3
from datetime import datetime, timezone

import pytest

from referral_finder.classifier import JOB_INTEREST, REFERRAL_REQUEST
from referral_finder.config import Config
from referral_finder.history import sync_history
from referral_finder.ingest import MessageWriter
from referral_finder.llm import AnalysisResult, BootstrapSteadyWorker
from referral_finder.llm.prompt import PROMPT_HASH, PROMPT_VERSION
from referral_finder.llm.schema import ai_analysis_row
from referral_finder.llm.versioning import effective_analysis_version
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore
from referral_finder.telegram_client import TelegramRunner, handle_new_message

SAMPLE_DATE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
CHAT = -1001234567890


def make_message(**overrides) -> IncomingMessage:
    data = {
        "chat_id": CHAT,
        "message_id": 1,
        "date_utc": int(SAMPLE_DATE.timestamp()),
        "received_at_utc": 1767224005,
        "text": "history text",
        "sender_id": 777,
    }
    data.update(overrides)
    return IncomingMessage(**data)


class FakeMessage:
    """Structural stand-in for a Telethon ``Message``."""

    def __init__(
        self,
        chat_id=CHAT,
        message_id=1,
        text="hi",
        out=False,
        sender_id=5,
        date=SAMPLE_DATE,
    ):
        self.chat_id = chat_id
        self.id = message_id
        self.raw_text = text
        self.out = out
        self.sender_id = sender_id
        self.date = date


class FakeHistoryClient:
    """Fake client exposing an async ``iter_messages`` with Telethon semantics."""

    def __init__(self, histories, error=None, error_at_index=None):
        self._histories = {
            int(chat): sorted(messages, key=lambda m: m.id)
            for chat, messages in histories.items()
        }
        self._error = error
        self._error_at_index = error_at_index
        self.calls = []

    def iter_messages(self, entity, limit=None, *, min_id=0, reverse=False, **kwargs):
        self.calls.append(
            {"entity": int(entity), "limit": limit, "min_id": min_id, "reverse": reverse}
        )
        messages = list(self._histories.get(int(entity), []))
        if reverse:
            seq = [m for m in messages if m.id > min_id]
        else:
            seq = list(reversed(messages))
        if limit is not None:
            seq = seq[:limit]
        return self._generate(seq)

    async def _generate(self, seq):
        if self._error is not None and self._error_at_index is None:
            raise self._error
        for index, message in enumerate(seq):
            if self._error is not None and index >= self._error_at_index:
                raise self._error
            yield message


class FailingWriteStore:
    """Delegating store whose ``save`` always fails (for error-path tests)."""

    def __init__(self, real):
        self._real = real

    def get_checkpoint(self, chat_id):
        return self._real.get_checkpoint(chat_id)

    def set_checkpoint(self, chat_id, last_message_id, updated_at_utc):
        self._real.set_checkpoint(chat_id, last_message_id, updated_at_utc)

    def save(self, message):
        raise sqlite3.OperationalError("disk I/O error")

    def save_many(self, messages):
        raise sqlite3.OperationalError("disk I/O error")


class RecordingWriter:
    """Delegate to the real writer while recording submitted batches."""

    def __init__(self, inner):
        self._inner = inner
        self.batches = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def submit_batch(self, messages):
        messages = list(messages)
        self.batches.append(messages)
        await self._inner.submit_batch(messages)


class CycleWait:
    async def __call__(self):
        await asyncio.sleep(0)


class RecordingProvider:
    provider_name = "record"
    model = "record-model"
    prompt_version = PROMPT_VERSION
    prompt_hash = PROMPT_HASH

    def __init__(self):
        self.calls = []

    async def analyze(self, request):
        self.calls.append(request.text)
        return AnalysisResult(JOB_INTEREST, True, 0.9, "ok")


async def wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition was not met before the timeout")


def make_config(tmp_path, chats=(str(CHAT),)) -> Config:
    return Config(
        api_id=123456,
        api_hash="fake_api_hash_value",
        session_path=tmp_path / "referral.session",
        db_path=tmp_path / "messages.db",
        log_level="INFO",
        chats_file=tmp_path / "chats.txt",
        chats=tuple(chats),
    )


# --- initial bounded reconciliation --------------------------------------


async def test_initial_sync_fills_gap_even_when_higher_id_present(tmp_path):
    db_path = tmp_path / "messages.db"
    store = MessageStore(db_path)
    # A previously stored message with a higher ID; 26 and 27 are missing.
    store.save(make_message(message_id=28, text="existing 28"))
    writer = MessageWriter(store)
    await writer.start()

    client = FakeHistoryClient(
        {CHAT: [FakeMessage(message_id=i) for i in (26, 27, 28)]}
    )
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 1000.0)
    await writer.stop()

    assert result[0].initial is True
    assert result[0].ok
    assert result[0].stored == 2  # 26, 27; 28 is a duplicate
    assert result[0].checkpoint_before is None
    assert result[0].checkpoint_after == 28
    assert store.get_checkpoint(CHAT) == 28
    assert store.count() == 3
    assert store.fetch(CHAT, 26) is not None
    assert store.fetch(CHAT, 27) is not None
    assert store.fetch(CHAT, 28)[4] == "existing 28"  # not overwritten
    store.close()


async def test_initial_sync_is_bounded(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    writer = MessageWriter(store)
    await writer.start()

    history = [FakeMessage(message_id=i) for i in range(1, 301)]
    client = FakeHistoryClient({CHAT: history})
    result = await sync_history(
        client, [CHAT], store, writer, initial_limit=200, clock=lambda: 1.0
    )
    await writer.stop()

    # Only the newest 200 (101..300) are examined, not the whole archive.
    assert result[0].examined == 200
    assert store.fetch(CHAT, 100) is None
    assert store.fetch(CHAT, 101) is not None
    assert store.get_checkpoint(CHAT) == 300
    assert client.calls[0]["limit"] == 200
    store.close()


# --- subsequent reconciliation -------------------------------------------


async def test_subsequent_sync_saves_everything_after_checkpoint(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 30, 1)
    writer = MessageWriter(store)
    await writer.start()

    history = [FakeMessage(message_id=i) for i in range(28, 34)]  # 28..33
    client = FakeHistoryClient({CHAT: history})
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 2.0)
    await writer.stop()

    assert result[0].initial is False
    # 31..33 come from the checkpoint scan; the recent overlap also fills the
    # pre-checkpoint holes 28..30.
    assert store.fetch(CHAT, 28) is not None
    assert store.fetch(CHAT, 29) is not None
    assert store.fetch(CHAT, 30) is not None
    assert result[0].stored == 6
    assert store.get_checkpoint(CHAT) == 33
    assert store.fetch(CHAT, 31) is not None
    store.close()


@pytest.mark.parametrize(
    "count,expected_batches",
    [
        (50, [50]),
        (200, [200]),
        (450, [200, 200, 50]),
    ],
)
async def test_missed_history_is_recovered_in_bounded_pages(
    tmp_path, count, expected_batches
):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 0, 1)
    real_writer = MessageWriter(store)
    writer = RecordingWriter(real_writer)
    await writer.start()

    history = [FakeMessage(message_id=i) for i in range(1, count + 1)]
    client = FakeHistoryClient({CHAT: history})
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)

    assert result[0].ok
    assert result[0].stored == count
    assert [len(batch) for batch in writer.batches] == expected_batches
    assert store.count() == count
    assert store.get_checkpoint(CHAT) == count

    # A restart after a successful recovery must not duplicate or re-submit
    # already stored messages through the pipeline.
    second = await sync_history(client, [CHAT], store, writer, clock=lambda: 2.0)
    await writer.stop()

    assert second[0].ok
    assert second[0].stored == 0
    assert store.count() == count
    assert [len(batch) for batch in writer.batches] == expected_batches
    store.close()


async def test_failure_mid_page_resumes_from_last_complete_page(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 0, 1)
    writer = RecordingWriter(MessageWriter(store))
    await writer.start()

    history = [FakeMessage(message_id=i) for i in range(1, 451)]
    client = FakeHistoryClient(
        {CHAT: history}, error=RuntimeError("network down"), error_at_index=250
    )
    first = await sync_history(
        client, [CHAT], store, writer, page_size=200, clock=lambda: 1.0
    )

    assert first[0].error == "RuntimeError"
    assert store.get_checkpoint(CHAT) == 200
    assert [len(batch) for batch in writer.batches] == [200]
    assert store.fetch(CHAT, 200) is not None
    assert store.fetch(CHAT, 201) is None

    client._error = None
    second = await sync_history(
        client, [CHAT], store, writer, page_size=200, clock=lambda: 2.0
    )
    await writer.stop()

    assert second[0].ok
    assert store.get_checkpoint(CHAT) == 450
    assert store.count() == 450
    assert store.fetch(CHAT, 201) is not None
    assert store.fetch(CHAT, 450) is not None
    store.close()


async def test_overlap_scan_fills_holes_below_checkpoint(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.save(make_message(message_id=10, text="existing 10"))
    store.save(make_message(message_id=12, text="existing 12"))
    store.set_checkpoint(CHAT, 12, 1)
    writer = RecordingWriter(MessageWriter(store))
    await writer.start()

    client = FakeHistoryClient(
        {
            CHAT: [
                FakeMessage(message_id=10),
                FakeMessage(message_id=11),
                FakeMessage(message_id=12),
            ]
        }
    )
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)
    await writer.stop()

    assert result[0].ok
    assert store.get_checkpoint(CHAT) == 12
    assert store.fetch(CHAT, 11) is not None
    assert store.count() == 3
    # Only the missing pre-checkpoint message is submitted to the pipeline.
    assert [[m.message_id for m in batch] for batch in writer.batches] == [[11]]
    store.close()


async def test_live_message_during_recovery_is_saved_without_duplicate(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 50, 1)
    writer = MessageWriter(store)
    await writer.start()

    class LiveDuringRecoveryClient(FakeHistoryClient):
        def __init__(self, histories, live_message):
            super().__init__(histories)
            self._live_message = live_message
            self._live_delivered = False

        async def _generate(self, seq):
            for message in seq:
                yield message
                if not self._live_delivered:
                    self._live_delivered = True
                    await handle_new_message(
                        self._live_message, writer=writer
                    )

    live = FakeMessage(message_id=60, text="live during recovery")
    client = LiveDuringRecoveryClient(
        {CHAT: [FakeMessage(message_id=i) for i in range(51, 61)]}, live
    )
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)

    assert result[0].ok
    assert store.count() == 10
    assert store.fetch(CHAT, 60) is not None
    assert store.get_checkpoint(CHAT) == 60

    second = await sync_history(client, [CHAT], store, writer, clock=lambda: 2.0)
    await writer.stop()

    assert second[0].stored == 0
    assert store.count() == 10
    store.close()


async def test_overlap_scan_does_not_touch_delivered_notification(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.save(
        make_message(message_id=20, text="need referral")
    )
    version = effective_analysis_version(PROMPT_VERSION, "")
    store.upsert_ai_analysis(
        [
            ai_analysis_row(
                CHAT,
                20,
                AnalysisResult(REFERRAL_REQUEST, True, 0.9, "ok"),
                provider="record",
                model="record-model",
                prompt_version=version,
                prompt_hash=PROMPT_HASH,
                analyzed_at_utc=1,
            )
        ]
    )
    store.mark_notification_sent(
        CHAT, 20, REFERRAL_REQUEST, sent_at_utc=2
    )
    store.set_checkpoint(CHAT, 20, 1)
    writer = RecordingWriter(MessageWriter(store))
    await writer.start()

    client = FakeHistoryClient({CHAT: [FakeMessage(message_id=20)]})
    await sync_history(client, [CHAT], store, writer, clock=lambda: 3.0)
    await writer.stop()

    notification = store.get_notification(CHAT, 20, REFERRAL_REQUEST)
    assert notification["status"] == "sent"
    assert notification["attempts"] == 1
    assert notification["sent_at_utc"] == 2
    assert writer.batches == []
    store.close()


async def test_recovered_new_message_enters_steady_ai_only_once(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.save(
        make_message(message_id=10, text="referral старое сообщение")
    )
    store.set_checkpoint(CHAT, 10, 1)
    store.initialize_steady_boundary([CHAT], clock=lambda: 1.0)
    version = effective_analysis_version(PROMPT_VERSION, "")
    store.upsert_ai_analysis(
        [
            ai_analysis_row(
                CHAT,
                10,
                AnalysisResult(JOB_INTEREST, True, 0.9, "already analysed"),
                provider="record",
                model="record-model",
                prompt_version=version,
                prompt_hash=PROMPT_HASH,
                analyzed_at_utc=1,
            )
        ]
    )

    writer = MessageWriter(store)
    await writer.start()
    client = FakeHistoryClient(
        {
            CHAT: [
                FakeMessage(message_id=10, text="referral старое сообщение"),
                FakeMessage(message_id=11, text="referral новое сообщение"),
            ]
        }
    )
    await sync_history(client, [CHAT], store, writer, clock=lambda: 2.0)
    await writer.stop()

    provider = RecordingProvider()
    worker = BootstrapSteadyWorker(
        store,
        provider,
        [CHAT],
        enabled=True,
        bootstrap_enabled=False,
        wait=CycleWait(),
        clock=lambda: 3,
    )
    await worker.start()
    try:
        await wait_until(lambda: worker.steady_processed >= 1)
    finally:
        await worker.stop()

    assert provider.calls == ["referral новое сообщение"]
    assert store.fetch(CHAT, 11) is not None
    store.close()


async def test_repeated_sync_creates_no_duplicates(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    writer = MessageWriter(store)
    await writer.start()

    client = FakeHistoryClient({CHAT: [FakeMessage(message_id=i) for i in (1, 2, 3)]})
    await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)
    count_after_first = store.count()

    second = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)
    await writer.stop()

    assert count_after_first == 3
    assert store.count() == 3
    assert second[0].stored == 0  # already present, no new rows
    store.close()


async def test_checkpoints_are_isolated_per_chat(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    writer = MessageWriter(store)
    await writer.start()

    client = FakeHistoryClient(
        {
            -1001: [FakeMessage(chat_id=-1001, message_id=5)],
            -1002: [FakeMessage(chat_id=-1002, message_id=9)],
        }
    )
    await sync_history(client, [-1001, -1002], store, writer, clock=lambda: 1.0)
    await writer.stop()

    assert store.get_checkpoint(-1001) == 5
    assert store.get_checkpoint(-1002) == 9
    store.close()


# --- reliability ---------------------------------------------------------


async def test_fetch_error_does_not_advance_checkpoint(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 30, 1)
    writer = MessageWriter(store)
    await writer.start()

    client = FakeHistoryClient({CHAT: []}, error=RuntimeError("network down"))
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)
    await writer.stop()

    assert result[0].error == "RuntimeError"
    assert result[0].checkpoint_after == 30
    assert store.get_checkpoint(CHAT) == 30
    store.close()


async def test_fetch_error_then_restart_recovers_all_messages(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 0, 1)
    writer = MessageWriter(store)
    await writer.start()

    history = [FakeMessage(message_id=i) for i in range(1, 51)]
    client = FakeHistoryClient({CHAT: history}, error=RuntimeError("network down"))
    first = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)

    assert first[0].error == "RuntimeError"
    assert store.get_checkpoint(CHAT) == 0
    assert store.count() == 0

    client._error = None
    second = await sync_history(client, [CHAT], store, writer, clock=lambda: 2.0)
    await writer.stop()

    assert second[0].ok
    assert store.get_checkpoint(CHAT) == 50
    assert store.count() == 50
    store.close()


async def test_partial_failure_commits_only_processed_pages(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    store.set_checkpoint(CHAT, 0, 1)
    writer = MessageWriter(store)
    await writer.start()

    history = [FakeMessage(message_id=i) for i in range(1, 6)]  # 1..5
    # First page (1, 2) is yielded, then the iterator raises.
    client = FakeHistoryClient(
        {CHAT: history}, error=RuntimeError("boom"), error_at_index=2
    )
    result = await sync_history(
        client, [CHAT], store, writer, page_size=2, clock=lambda: 1.0
    )
    await writer.stop()

    assert result[0].error == "RuntimeError"
    assert store.get_checkpoint(CHAT) == 2  # committed first page only
    assert store.fetch(CHAT, 1) is not None
    assert store.fetch(CHAT, 2) is not None
    assert store.fetch(CHAT, 3) is None
    store.close()


async def test_persistence_error_does_not_advance_checkpoint(tmp_path):
    real = MessageStore(tmp_path / "messages.db")
    real.set_checkpoint(CHAT, 0, 1)
    writer = MessageWriter(FailingWriteStore(real))
    await writer.start()

    client = FakeHistoryClient(
        {CHAT: [FakeMessage(message_id=1), FakeMessage(message_id=2)]}
    )
    result = await sync_history(client, [CHAT], real, writer, clock=lambda: 1.0)
    await writer.stop()

    assert result[0].error is not None
    assert real.get_checkpoint(CHAT) == 0  # not advanced over unpersisted range
    assert real.count() == 0
    real.close()


# --- filtering -----------------------------------------------------------


async def test_outgoing_and_textless_messages_are_skipped(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    writer = MessageWriter(store)
    await writer.start()

    client = FakeHistoryClient(
        {
            CHAT: [
                FakeMessage(message_id=10, text="mine", out=True),
                FakeMessage(message_id=11, text=None),
                FakeMessage(message_id=12, text="real incoming"),
            ]
        }
    )
    result = await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)
    await writer.stop()

    assert result[0].examined == 3
    assert result[0].submitted == 1
    assert result[0].skipped == 2
    assert result[0].stored == 1
    assert store.fetch(CHAT, 10) is None
    assert store.fetch(CHAT, 11) is None
    assert store.fetch(CHAT, 12)[4] == "real incoming"
    assert store.get_checkpoint(CHAT) == 12  # skipped ids are still "seen"
    store.close()


# --- live handler interplay ----------------------------------------------


async def test_history_and_live_delivery_do_not_duplicate(tmp_path):
    db_path = tmp_path / "messages.db"
    store = MessageStore(db_path)
    writer = MessageWriter(store)
    await writer.start()

    client = FakeHistoryClient({CHAT: [FakeMessage(message_id=40, text="once")]})
    await sync_history(client, [CHAT], store, writer, clock=lambda: 1.0)

    # A live re-delivery of the same message must not add a row.
    await handle_new_message(FakeMessage(message_id=40, text="once"), writer=writer)
    await writer.flush()
    await writer.stop()

    assert store.count() == 1
    store.close()


# --- runner integration --------------------------------------------------


class FakeRunnerClient:
    def __init__(self, histories):
        self._history = FakeHistoryClient(histories)
        self.handlers = []
        self.calls = []

    def add_event_handler(self, handler, builder):
        self.calls.append("add_event_handler")
        self.handlers.append((handler, builder))

    async def start(self, *args, **kwargs):
        self.calls.append("start")

    async def catch_up(self):
        self.calls.append("catch_up")

    async def run_until_disconnected(self):
        self.calls.append("run_until_disconnected")

    def is_connected(self):
        return True

    async def disconnect(self):
        self.calls.append("disconnect")

    def iter_messages(self, entity, **kwargs):
        return self._history.iter_messages(entity, **kwargs)


async def test_runner_runs_history_sync_when_enabled(tmp_path):
    db_path = tmp_path / "messages.db"
    store = MessageStore(db_path)
    writer = MessageWriter(store)
    client = FakeRunnerClient(
        {CHAT: [FakeMessage(message_id=1), FakeMessage(message_id=2)]}
    )
    runner = TelegramRunner(
        make_config(tmp_path), client=client, writer=writer, store=store, history_sync=True
    )

    await runner.start()

    assert store.count() == 2
    assert store.get_checkpoint(CHAT) == 2
    assert "catch_up" in client.calls

    await runner.shutdown()
    # Closed by shutdown; reopening proves the data was committed.
    reopened = MessageStore(db_path)
    assert reopened.count() == 2
    reopened.close()


async def test_runner_exposes_failed_history_chat_ids(tmp_path):
    db_path = tmp_path / "messages.db"
    store = MessageStore(db_path)
    writer = MessageWriter(store)
    client = FakeRunnerClient({CHAT: [FakeMessage(message_id=1)]})
    client._history._error = RuntimeError("fetch failed")
    runner = TelegramRunner(
        make_config(tmp_path), client=client, writer=writer, store=store, history_sync=True
    )

    await runner.start()

    assert runner.history_failed_chat_ids() == frozenset({CHAT})
    assert runner.history_results[0].ok is False
    assert store.get_checkpoint(CHAT) is None
    assert store.count() == 0

    await runner.shutdown()


async def test_runner_skips_history_sync_when_disabled(tmp_path):
    db_path = tmp_path / "messages.db"
    store = MessageStore(db_path)
    writer = MessageWriter(store)
    client = FakeRunnerClient({CHAT: [FakeMessage(message_id=1)]})
    runner = TelegramRunner(
        make_config(tmp_path), client=client, writer=writer, store=store
    )

    await runner.start()

    assert store.count() == 0
    assert store.get_checkpoint(CHAT) is None
    assert client._history.calls == []

    await runner.shutdown()


# --- writer flush --------------------------------------------------------


async def test_writer_flush_waits_for_persistence(tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    writer = MessageWriter(store)
    await writer.start()
    for message_id in range(1, 6):
        await writer.submit(make_message(message_id=message_id))
    await writer.flush()
    assert store.count() == 5
    await writer.stop()
    store.close()
