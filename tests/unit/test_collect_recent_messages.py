"""Unit tests for the standalone recent-message collector.

Everything here uses fake Telethon-like objects. No Telegram connection, HTTP
request, real session, or application database is touched.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "evaluation" / "collect_recent_messages.py"
CHAT = -1001234567890


def _load_collector_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_collect_recent_messages", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load evaluation/collect_recent_messages.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


collect = _load_collector_module()


class FakeMessage:
    """Structural stand-in for a Telethon ``Message``."""

    def __init__(self, message_id, text="hello", out=False):
        self.id = message_id
        self.raw_text = text
        self.out = out


class FakeClient:
    """Fake client returning the newest messages first, like Telethon."""

    def __init__(self, messages, *, start_error=None, fetch_error=None):
        self._messages = sorted(messages, key=lambda message: message.id)
        self._start_error = start_error
        self._fetch_error = fetch_error
        self.connected = False
        self.disconnect_calls = 0
        self.calls = []

    async def start(self):
        self.calls.append("start")
        self.connected = True
        if self._start_error is not None:
            raise self._start_error

    def is_connected(self):
        return self.connected

    async def disconnect(self):
        self.calls.append("disconnect")
        self.disconnect_calls += 1
        self.connected = False

    def iter_messages(self, entity, limit=None, **kwargs):
        self.calls.append(("iter_messages", int(entity), limit))
        return self._generate(limit)

    async def _generate(self, limit):
        if self._fetch_error is not None:
            raise self._fetch_error
        sequence = list(reversed(self._messages))
        if limit is not None:
            sequence = sequence[:limit]
        for message in sequence:
            yield message


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def _install_fakes(monkeypatch, client):
    monkeypatch.setattr(collect, "load_telegram_settings", lambda: object())
    monkeypatch.setattr(collect, "create_client", lambda config: client)


# --- CLI contract --------------------------------------------------------


def test_live_flag_is_required(tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(
        collect, "load_telegram_settings", lambda: loaded.append("config")
    )
    output = tmp_path / "out.csv"

    exit_code = collect.main(
        ["--chat-id", str(CHAT), "--output", str(output)]
    )

    assert exit_code != 0
    assert loaded == []
    assert not output.exists()


def test_connection_error_returns_nonzero_and_creates_no_csv(
    tmp_path, monkeypatch, capsys
):
    client = FakeClient([FakeMessage(1)], start_error=OSError("no network"))
    _install_fakes(monkeypatch, client)
    output = tmp_path / "out.csv"

    exit_code = collect.main(
        ["--chat-id", str(CHAT), "--live", "--output", str(output)]
    )

    assert exit_code == 1
    assert client.disconnect_calls == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert "Экспортировано" not in captured.out
    assert "Статус: ошибка" in captured.err


def test_main_success_reports_counts_and_hides_text(
    tmp_path, monkeypatch, capsys
):
    client = FakeClient(
        [
            FakeMessage(1, "private incoming text"),
            FakeMessage(2, "outgoing", out=True),
            FakeMessage(3, None),
        ]
    )
    _install_fakes(monkeypatch, client)
    output = tmp_path / "out.csv"

    exit_code = collect.main(
        [
            "--chat-id",
            str(CHAT),
            "--live",
            "--limit",
            "3",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert output.is_file()
    captured = capsys.readouterr()
    assert "Просмотрено: 3" in captured.out
    assert "Экспортировано: 1" in captured.out
    assert "Пропущено: 2" in captured.out
    assert f"CSV: {output.resolve()}" in captured.out
    assert "Статус: ok" in captured.out
    assert "private incoming text" not in captured.out


# --- fetching window and filtering ---------------------------------------


async def test_only_the_last_window_is_examined():
    messages = [FakeMessage(index, f"text {index}") for index in range(1, 11)]
    client = FakeClient(messages)

    result = await collect.collect_recent_messages(client, CHAT, 3)

    assert result.examined == 3
    assert result.texts == ("text 8", "text 9", "text 10")
    assert client.calls[-1] == ("iter_messages", CHAT, 3)


async def test_outgoing_and_empty_messages_are_skipped():
    client = FakeClient(
        [
            FakeMessage(1, "my own message", out=True),
            FakeMessage(2, None),
            FakeMessage(3, ""),
            FakeMessage(4, "   \n\t"),
            FakeMessage(5, "keep me"),
        ]
    )

    result = await collect.collect_recent_messages(client, CHAT, 10)

    assert result.examined == 5
    assert result.exported == 1
    assert result.skipped == 4
    assert result.texts == ("keep me",)


async def test_exported_order_is_oldest_to_newest():
    client = FakeClient(
        [
            FakeMessage(10, "oldest"),
            FakeMessage(11, "middle"),
            FakeMessage(12, "newest"),
        ]
    )

    result = await collect.collect_recent_messages(client, CHAT, 3)

    assert result.texts == ("oldest", "middle", "newest")


# --- redaction and privacy -----------------------------------------------


def test_redaction_replaces_links_usernames_phones_and_email():
    text = (
        "Звоните +7 (999) 123-45-67, пишите mail@example.com или "
        "@manager_alice. Сайт https://example.com/join и t.me/secret_channel."
    )

    redacted = collect.redact_text(text)

    assert collect.LINK_MARKER in redacted
    assert collect.EMAIL_MARKER in redacted
    assert collect.PHONE_MARKER in redacted
    assert collect.USERNAME_MARKER in redacted
    for forbidden in (
        "https://",
        "example.com",
        "t.me",
        "secret_channel",
        "@manager_alice",
        "123-45-67",
        "mail@example.com",
    ):
        assert forbidden not in redacted
    assert "Звоните" in redacted
    assert "Сайт" in redacted


async def test_csv_has_synthetic_ids_and_no_personal_identifiers(tmp_path):
    client = FakeClient(
        [
            FakeMessage(
                9001,
                "Пишите @bob, звоните +79991234567, "
                "почта a@b.com, сайт https://secret.example/chat",
            )
        ]
    )
    output = tmp_path / "sample.csv"

    summary = await collect.run_live_collection(
        object(), CHAT, 10, output, client_factory=lambda config: client
    )

    fieldnames, rows = _read_csv(output)
    assert fieldnames == ["sample_id", "text_redacted"]
    assert [row["sample_id"] for row in rows] == ["HIST000001"]
    assert summary.status == "ok"
    assert summary.exported == 1

    raw = output.read_text(encoding="utf-8")
    for forbidden in (
        str(CHAT),
        "9001",
        "@bob",
        "79991234567",
        "a@b.com",
        "secret.example",
    ):
        assert forbidden not in raw


# --- lifecycle -----------------------------------------------------------


async def test_client_is_closed_on_success(tmp_path):
    client = FakeClient([FakeMessage(1, "one")])
    output = tmp_path / "out.csv"

    await collect.run_live_collection(
        object(), CHAT, 10, output, client_factory=lambda config: client
    )

    assert client.disconnect_calls == 1
    assert client.connected is False


async def test_client_is_closed_on_fetch_error(tmp_path):
    client = FakeClient(
        [FakeMessage(1, "one")], fetch_error=RuntimeError("fetch failed")
    )
    output = tmp_path / "out.csv"

    with pytest.raises(RuntimeError):
        await collect.run_live_collection(
            object(), CHAT, 10, output, client_factory=lambda config: client
        )

    assert client.disconnect_calls == 1
    assert client.connected is False
    assert not output.exists()
