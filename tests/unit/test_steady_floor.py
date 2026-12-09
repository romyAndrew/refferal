"""The steady selection must return exactly what a full scan would return.

The rowid floor is a pure performance optimisation (a poll no longer re-reads
every already-processed steady message). These tests pin the cases where a
naive "high-water mark" would lose messages.
"""

import referral_finder.storage.ai as storage_module
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

CHAT = -1001000000001
OTHER = -1001000000002
PROVIDER, MODEL, VERSION, PREFILTER = "fake", "m", "v1", "pv1"


def _save(store, chat_id, message_id, text="ищу реферальную ссылку"):
    store.save(
        IncomingMessage(
            chat_id=chat_id,
            message_id=message_id,
            date_utc=message_id,
            received_at_utc=message_id,
            text=text,
        )
    )


def _ai(store, chat_id, message_id, status="ok"):
    store.upsert_ai_analysis(
        [
            (
                chat_id, message_id, PROVIDER, MODEL, VERSION, "hash",
                status, 0, "irrelevant" if status == "ok" else None,
                0.5 if status == "ok" else None, "", None if status == "ok" else "err", 1,
            )
        ]
    )


def _pending(store, chat_ids=(CHAT,), max_attempts=3):
    result = []
    for chunk in store.iter_ai_unprocessed(
        PROVIDER, MODEL, VERSION,
        max_attempts=max_attempts, batch_size=100,
        prefilter_version=PREFILTER, steady_only=True, chat_ids=chat_ids,
    ):
        result.extend((c, m) for c, m, _ in chunk)
    return result


def _count(store, chat_ids=(CHAT,), max_attempts=3):
    return store.count_ai_unprocessed(
        PROVIDER, MODEL, VERSION, max_attempts=max_attempts,
        prefilter_version=PREFILTER, steady_only=True, chat_ids=chat_ids,
    )


def _setup(tmp_path):
    store = MessageStore(tmp_path / "db.sqlite")
    _save(store, CHAT, 1)  # history: below the watermark
    store.initialize_steady_boundary([CHAT])
    return store


def test_processed_messages_are_skipped_and_new_ones_found(tmp_path):
    with _setup(tmp_path) as store:
        for message_id in range(2, 7):
            _save(store, CHAT, message_id)
        assert _pending(store) == [(CHAT, m) for m in range(2, 7)]
        for message_id in range(2, 7):
            _ai(store, CHAT, message_id)
        assert _pending(store) == []
        _save(store, CHAT, 7)
        assert _pending(store) == [(CHAT, 7)]
        assert _count(store) == 1


def test_late_insert_with_lower_message_id_is_not_lost(tmp_path):
    with _setup(tmp_path) as store:
        for message_id in (10, 11, 12):
            _save(store, CHAT, message_id)
            _ai(store, CHAT, message_id)
        assert _pending(store) == []  # floor advanced past 10..12
        # History reconciliation fills a gap below the processed messages.
        _save(store, CHAT, 5)
        assert _pending(store) == [(CHAT, 5)]


def test_retryable_failure_keeps_floor_below_it(tmp_path):
    with _setup(tmp_path) as store:
        for message_id in (2, 3, 4):
            _save(store, CHAT, message_id)
        _ai(store, CHAT, 2, status="error")  # attempt 1 of 3
        _ai(store, CHAT, 3)
        _ai(store, CHAT, 4)
        assert _pending(store) == [(CHAT, 2)]
        assert _pending(store) == [(CHAT, 2)]
        _ai(store, CHAT, 2, status="error")
        _ai(store, CHAT, 2, status="error")  # attempts exhausted
        assert _pending(store) == []


def test_prefilter_rejection_is_terminal_and_match_is_pending(tmp_path):
    with _setup(tmp_path) as store:
        _save(store, CHAT, 2)
        _save(store, CHAT, 3)
        store.save_prefilter_results(
            [(CHAT, 2, PREFILTER, 0, "[]", 1), (CHAT, 3, PREFILTER, 1, "[]", 1)]
        )
        assert _pending(store) == [(CHAT, 3)]


def test_chat_filter_has_its_own_floor(tmp_path):
    with _setup(tmp_path) as store:
        store.initialize_steady_boundary([OTHER])
        _save(store, CHAT, 2)
        _save(store, OTHER, 2)
        _ai(store, CHAT, 2)
        assert _pending(store, chat_ids=(CHAT,)) == []
        # A different selection identity must not reuse CHAT's floor.
        assert _pending(store, chat_ids=(CHAT, OTHER)) == [(OTHER, 2)]


def test_periodic_full_rescan(tmp_path, monkeypatch):
    with _setup(tmp_path) as store:
        _save(store, CHAT, 2)
        _ai(store, CHAT, 2)
        assert _pending(store) == []
        # Simulate an external change that the floor cannot see (rowid reuse).
        store._conn.execute(
            "DELETE FROM message_ai_analysis WHERE chat_id = ? AND message_id = ?",
            (CHAT, 2),
        )
        assert _pending(store) == []  # still hidden below the floor
        clock = [0.0]
        monkeypatch.setattr(storage_module.time, "monotonic", lambda: clock[0])
        store._steady_floors.clear()
        assert _pending(store) == [(CHAT, 2)]  # first scan after reset
        _ai(store, CHAT, 2)
        assert _pending(store) == []
        store._conn.execute(
            "DELETE FROM message_ai_analysis WHERE chat_id = ? AND message_id = ?",
            (CHAT, 2),
        )
        clock[0] += storage_module._STEADY_FULL_RESCAN_SECONDS + 1
        assert _pending(store) == [(CHAT, 2)]
