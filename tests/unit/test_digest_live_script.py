"""Offline tests for scripts/test_digest_live.py (dry-run only, no network)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from referral_finder.classifier import REFERRAL_INQUIRY
from referral_finder.llm.schema import AnalysisResult, ai_analysis_row
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "test_digest_live.py"
CHAT = -1001234567890


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "scripts_test_digest_live", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load scripts/test_digest_live.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _seed_source(path):
    store = MessageStore(path)
    try:
        store.save(
            IncomingMessage(
                chat_id=CHAT,
                message_id=1,
                date_utc=1_700_000_000,
                received_at_utc=1_700_000_000,
                text="Ищу работу курьером",
                sender_id=7,
                chat_title="Source Chat",
                chat_username="sourcechat",
                message_url="https://t.me/sourcechat/1",
            )
        )
        store.upsert_ai_analysis(
            [
                ai_analysis_row(
                    CHAT,
                    1,
                    AnalysisResult(REFERRAL_INQUIRY, True, 0.9, "test"),
                    provider="fake",
                    model="fake-model",
                    prompt_version="prompt-v1",
                    prompt_hash="hash",
                    analyzed_at_utc=1_700_000_100,
                )
            ]
        )
    finally:
        store.close()


def test_dry_run_copies_database_and_never_touches_source(tmp_path, capsys):
    source = tmp_path / "source.db"
    _seed_source(source)
    before = source.read_bytes()

    exit_code = script.main(
        [
            "--source-db",
            str(source),
            "--chat-id",
            str(CHAT),
            "--chat-title",
            "Test Chat",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Mode: dry-run" in captured.out
    assert "Verification: category, chat title, message link, quote, test marker" in captured.out
    assert source.read_bytes() == before

    source_store = MessageStore(source)
    try:
        assert source_store.get_alert_digest_state() is None
        assert source_store.alert_digest_item_sent(CHAT, 1) is False
    finally:
        source_store.close()


def test_dry_run_explains_when_no_digest_eligible_result_exists(tmp_path, capsys):
    source = tmp_path / "empty.db"
    MessageStore(source).close()

    exit_code = script.main(
        ["--source-db", str(source), "--chat-id", str(CHAT)]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "No successful relevant digest-eligible" in captured.err


def test_live_requires_expected_recipient_before_any_network(tmp_path, capsys):
    source = tmp_path / "source.db"
    _seed_source(source)
    before = source.read_bytes()

    exit_code = script.main(
        ["--source-db", str(source), "--chat-id", str(CHAT), "--live"]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "--expect-chat-id" in captured.err
    assert source.read_bytes() == before
