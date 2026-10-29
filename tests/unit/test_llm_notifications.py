"""Offline tests for Bot API notifications and the alert-bot CLI.

All HTTP is replaced by fakes; no token, Telegram session, or network is used.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from referral_finder.config import AlertConfig, Config
from referral_finder.llm.notifications import (
    AlertBotClient,
    BotApiResponse,
    NotificationConfigError,
    NotificationError,
    UrllibBotApiTransport,
    alert_client_from_config,
    chat_link_from_metadata,
    format_referral_request_alert,
    truncate_quote,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "test_alert_bot.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "test_alert_bot_cli", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load scripts/test_alert_bot.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cli = _load_cli()

TOKEN = "123456:SUPER_SECRET_BOT_TOKEN"


class FakeTransport:
    def __init__(self, result=None, status=200, error=None):
        self.result = result
        self.status = status
        self.error = error
        self.calls = []

    def request(self, method, token, payload, timeout):
        self.calls.append((method, token, payload, timeout))
        if self.error is not None:
            raise self.error
        body = json.dumps({"ok": True, "result": self.result}).encode("utf-8")
        return BotApiResponse(self.status, body)


class FakeCliClient:
    instances = []

    def __init__(self, token, chat_id=None):
        self.token = token
        self.chat_id = chat_id
        self.sent = 0
        FakeCliClient.instances.append(self)

    def send_test_message(self):
        self.sent += 1

    def get_chat_ids(self):
        return (111, 222)


def test_send_test_message_uses_configured_chat_exactly_once():
    transport = FakeTransport(result={"message_id": 1})
    client = AlertBotClient(TOKEN, 42, transport=transport)

    client.send_test_message()

    assert len(transport.calls) == 1
    method, token, payload, _ = transport.calls[0]
    assert method == "sendMessage"
    assert token == TOKEN
    assert payload["chat_id"] == 42
    assert "test" in payload["text"].lower()
    assert TOKEN not in repr(client)


def test_send_test_message_does_not_log_token(caplog):
    transport = FakeTransport(result={"message_id": 1})
    client = AlertBotClient(TOKEN, 42, transport=transport)

    with caplog.at_level(logging.DEBUG):
        client.send_test_message()

    assert TOKEN not in caplog.text


def test_get_chat_ids_returns_only_numeric_ids():
    transport = FakeTransport(
        result=[
            {"message": {"chat": {"id": 111}, "text": "private user text"}},
            {"message": {"chat": {"id": 222}, "text": "another text"}},
            {"message": {"chat": {"id": 111}, "text": "duplicate"}},
        ]
    )
    client = AlertBotClient(TOKEN, 42, transport=transport)

    assert client.get_chat_ids() == (111, 222)
    assert len(transport.calls) == 1
    assert transport.calls[0][0] == "getUpdates"


def test_missing_token_or_chat_id_makes_no_request():
    with pytest.raises(NotificationConfigError):
        AlertBotClient(None, 42)

    transport = FakeTransport()
    client = AlertBotClient(TOKEN, None, transport=transport)
    with pytest.raises(NotificationConfigError):
        client.send_test_message()
    assert transport.calls == []


def test_transport_errors_do_not_expose_token():
    transport = FakeTransport(error=RuntimeError(f"failed {TOKEN}"))
    client = AlertBotClient(TOKEN, 42, transport=transport)

    with pytest.raises(NotificationError) as excinfo:
        client.send_test_message()

    assert TOKEN not in str(excinfo.value)
    assert TOKEN not in repr(excinfo.value)


def test_http_error_keeps_status_and_safe_telegram_description():
    class ErrorTransport:
        def request(self, method, token, payload, timeout):
            body = json.dumps(
                {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: chat not found",
                }
            ).encode("utf-8")
            return BotApiResponse(400, body)

    client = AlertBotClient(TOKEN, 42, transport=ErrorTransport())

    with pytest.raises(NotificationError) as excinfo:
        client.send_test_message()

    message = str(excinfo.value)
    assert "HTTP 400" in message
    assert "chat not found" in message
    assert TOKEN not in message


def test_telegram_ok_false_response_keeps_error_code_and_description():
    class RejectedTransport:
        def request(self, method, token, payload, timeout):
            body = json.dumps(
                {
                    "ok": False,
                    "error_code": 403,
                    "description": "Forbidden: bot was blocked by the user",
                }
            ).encode("utf-8")
            return BotApiResponse(200, body)

    client = AlertBotClient(TOKEN, 42, transport=RejectedTransport())

    with pytest.raises(NotificationError) as excinfo:
        client.send_test_message()

    message = str(excinfo.value)
    assert "error_code=403" in message
    assert "bot was blocked" in message
    assert TOKEN not in message


def test_connection_error_reports_type_without_token(monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError(
            ConnectionRefusedError(f"could not connect using {TOKEN}")
        )

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    client = AlertBotClient(
        TOKEN, 42, transport=UrllibBotApiTransport()
    )

    with pytest.raises(NotificationError) as excinfo:
        client.send_test_message()

    message = str(excinfo.value)
    assert "URLError" in message
    assert "ConnectionRefusedError" in message
    assert TOKEN not in message


def test_disabled_alerts_do_not_create_a_client():
    config = Config(
        api_id=1,
        api_hash="fake",
        session_path=Path("s.session"),
        db_path=Path("m.db"),
        log_level="INFO",
        chats_file=Path("chats.txt"),
        chats=(),
        alerts_enabled=False,
        alert_bot_token=TOKEN,
        alert_chat_id=42,
    )

    class BombTransport:
        def request(self, *args, **kwargs):
            raise AssertionError("Bot API must not be called")

    assert alert_client_from_config(config, transport=BombTransport()) is None


def test_enabled_alerts_create_a_client_without_calling_it():
    config = AlertConfig(
        enabled=True, bot_token=TOKEN, chat_id=42
    )
    transport = FakeTransport()

    client = alert_client_from_config(config, transport=transport)

    assert isinstance(client, AlertBotClient)
    assert transport.calls == []


def test_cli_without_live_makes_no_request(monkeypatch, capsys):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("config must not be loaded without --live")

    monkeypatch.setattr(cli, "load_alert_config", fail_if_called)

    assert cli.main(["--send-test"]) == 2
    captured = capsys.readouterr()
    assert "no requests were made" in captured.err
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_cli_live_send_test_sends_one_message_without_leaking_token(
    monkeypatch, capsys
):
    FakeCliClient.instances = []
    monkeypatch.setattr(
        cli,
        "load_alert_config",
        lambda: AlertConfig(enabled=True, bot_token=TOKEN, chat_id=42),
    )
    monkeypatch.setattr(cli, "AlertBotClient", FakeCliClient)

    assert cli.main(["--live", "--send-test"]) == 0
    captured = capsys.readouterr()

    assert len(FakeCliClient.instances) == 1
    assert FakeCliClient.instances[0].sent == 1
    assert FakeCliClient.instances[0].chat_id == 42
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_cli_live_get_updates_prints_only_ids(monkeypatch, capsys):
    FakeCliClient.instances = []
    monkeypatch.setattr(
        cli,
        "load_alert_config",
        lambda: AlertConfig(enabled=True, bot_token=TOKEN, chat_id=42),
    )
    monkeypatch.setattr(cli, "AlertBotClient", FakeCliClient)

    assert cli.main(["--live", "--get-updates"]) == 0
    captured = capsys.readouterr()

    assert "111" in captured.out
    assert "222" in captured.out
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_send_message_can_request_html_parse_mode():
    transport = FakeTransport(result={"message_id": 1})
    client = AlertBotClient(TOKEN, 42, transport=transport)

    client.send_message("<b>hello</b>", parse_mode="HTML")

    payload = transport.calls[0][2]
    assert payload["parse_mode"] == "HTML"
    assert payload["text"] == "<b>hello</b>"


def test_urgent_alert_public_chat_has_title_links_quote_and_escaping():
    text = format_referral_request_alert(
        {
            "chat_title": "Job <Chat>",
            "chat_username": "jobchat",
            "message_url": "https://t.me/jobchat/5/123",
            "text": "<b>Hello</b> & quote",
        }
    )

    assert "Новый запрос реферальной ссылки" in text
    assert "Job &lt;Chat&gt;" in text
    assert 'href="https://t.me/jobchat"' in text
    assert 'href="https://t.me/jobchat/5/123"' in text
    assert "&lt;b&gt;Hello&lt;/b&gt; &amp; quote" in text


def test_urgent_alert_private_chat_links_and_missing_title():
    text = format_referral_request_alert(
        {
            "chat_title": None,
            "chat_username": None,
            "message_url": "https://t.me/c/123456/77",
            "text": "private quote",
        }
    )

    assert "название чата недоступно" in text
    assert 'href="https://t.me/c/123456"' in text
    assert 'href="https://t.me/c/123456/77"' in text
    assert "private quote" in text


def test_urgent_alert_without_link_is_explicit_about_unavailable_url():
    text = format_referral_request_alert(
        {"chat_title": "Basic", "text": "quote"}
    )

    assert text.count("ссылка недоступна") == 2
    assert "quote" in text


def test_quote_truncation_has_clear_marker_and_short_length():
    quote = truncate_quote("а" * 500, limit=50)

    assert quote.endswith("…")
    assert len(quote) == 50


def test_chat_link_helpers_do_not_fabricate_links():
    assert chat_link_from_metadata("jobchat", None) == "https://t.me/jobchat"
    assert (
        chat_link_from_metadata(None, "https://t.me/c/123456/77")
        == "https://t.me/c/123456"
    )
    assert chat_link_from_metadata(None, "https://example.com/x") is None
