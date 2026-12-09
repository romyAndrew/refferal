"""Telegram Bot API notifications.

This module is intentionally separate from the Telethon **user** session: it
uses a bot token and the HTTP Bot API only. It is inert until a caller with an
explicit token/chat id invokes it; importing it performs no network access.

The bot token is kept out of ``repr``/logs and every error raised here is
generic (no token, no message text, no request URL).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Protocol, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..classifier import REFERRAL_REQUEST
from .routing import ROUTE_INSTANT, route_analysis

logger = logging.getLogger(__name__)

try:
    MOSCOW_TZ = ZoneInfo("Europe/Moscow")
except ZoneInfoNotFoundError:  # Windows without the optional tzdata package.
    MOSCOW_TZ = timezone(timedelta(hours=3), name="Europe/Moscow")
MAX_QUOTE_CHARS = 300
DEFAULT_BOT_API_BASE_URL = "https://api.telegram.org"
DEFAULT_BOT_TIMEOUT = 10.0
TEST_MESSAGE = "Referral Finder: test notification"

_PUBLIC_TME_RE = re.compile(r"^https://t\.me/([^/]+)(?:/.*)?$")
_PRIVATE_TME_RE = re.compile(r"^https://t\.me/c/(\d+)(?:/.*)?$")
_MAX_ERROR_DETAIL_CHARS = 300


class NotificationError(RuntimeError):
    """Bot API failure with a safe, non-secret root-cause description.

    ``transient`` marks failures that say nothing about the alert itself
    (no network, timeout, HTTP 429/5xx): they are retried without using up the
    attempt cap, for up to :data:`DEFAULT_ALERT_RETRY_WINDOW_SECONDS`.
    """

    def __init__(self, message: str = "", *, transient: bool = False):
        super().__init__(message)
        self.transient = bool(transient)


class NotificationConfigError(NotificationError):
    """Raised when the bot token or target chat is missing."""


def _one_line(value: str, limit: int = _MAX_ERROR_DETAIL_CHARS) -> str:
    cleaned = " ".join(str(value).split())
    return cleaned[:limit]


def _api_error_description(body: bytes) -> Optional[str]:
    """Extract Telegram's safe ``description`` from an error response body."""
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        return None
    return _one_line(description)


def format_error_detail(exc: BaseException) -> str:
    """Short error text used for logs and durable notification state.

    Messages produced by this module are already sanitized. This helper keeps
    the specific root cause (HTTP status, Telegram description, connection
    type) instead of collapsing every failure to just ``NotificationError``.
    """
    message = str(exc).strip()
    detail = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return _one_line(detail)


@dataclass(frozen=True)
class BotApiResponse:
    status: int
    body: bytes


class BotApiTransport(Protocol):
    def request(
        self, method: str, token: str, payload: Dict[str, Any], timeout: float
    ) -> BotApiResponse:
        """Perform one Bot API method call."""


class UrllibBotApiTransport:
    """Standard-library Bot API transport (no extra dependency)."""

    def __init__(self, base_url: str = DEFAULT_BOT_API_BASE_URL):
        self._base_url = base_url.rstrip("/")

    def request(
        self, method: str, token: str, payload: Dict[str, Any], timeout: float
    ) -> BotApiResponse:
        url = f"{self._base_url}/bot{token}/{method}"
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return BotApiResponse(int(response.status), response.read())
        except urllib.error.HTTPError as exc:
            return BotApiResponse(int(exc.code), exc.read())
        except urllib.error.URLError as exc:
            # Never include the URL (it contains the token). The reason type is
            # enough to distinguish DNS, refused connection, TLS and timeouts.
            reason = getattr(exc, "reason", None)
            reason_name = type(reason).__name__ if reason is not None else type(exc).__name__
            raise NotificationError(
                f"Bot API connection failed ({type(exc).__name__}: {reason_name})",
                transient=True,
            ) from None
        except TimeoutError:
            raise NotificationError("Bot API connection timed out", transient=True) from None
        except OSError as exc:
            raise NotificationError(
                f"Bot API connection failed ({type(exc).__name__})", transient=True
            ) from None
        except Exception as exc:
            raise NotificationError(
                f"Bot API transport failed ({type(exc).__name__})"
            ) from None


class AlertBotClient:
    """Small Bot API client used by the alert-bot diagnostic CLI."""

    def __init__(
        self,
        token: Optional[str],
        chat_id: Optional[int] = None,
        *,
        base_url: str = DEFAULT_BOT_API_BASE_URL,
        timeout: float = DEFAULT_BOT_TIMEOUT,
        transport: Optional[BotApiTransport] = None,
    ):
        token = (token or "").strip()
        if not token:
            raise NotificationConfigError("ALERT_BOT_TOKEN is not configured")
        self._token = token
        self._chat_id = None if chat_id is None else int(chat_id)
        self._timeout = float(timeout)
        self._transport = transport or UrllibBotApiTransport(base_url)

    @property
    def chat_id(self) -> Optional[int]:
        return self._chat_id

    def __repr__(self) -> str:
        return f"AlertBotClient(chat_id={self._chat_id!r}, token='***')"

    def _sanitize(self, text: str) -> str:
        """Remove the bot token from any diagnostic text."""
        return _one_line(str(text).replace(self._token, "***"))

    def safe_error_detail(self, exc: BaseException) -> str:
        """Root-cause text safe for logs and SQLite (never the token)."""
        return self._sanitize(format_error_detail(exc))

    def send_test_message(self) -> None:
        """Send exactly one test message to the configured ``ALERT_CHAT_ID``."""
        self.send_message(TEST_MESSAGE)

    def send_message(self, text: str, parse_mode: Optional[str] = None) -> None:
        """Send one text message to the configured ``ALERT_CHAT_ID``."""
        if self._chat_id is None:
            raise NotificationConfigError("ALERT_CHAT_ID is not configured")
        payload = {
            "chat_id": self._chat_id,
            "text": str(text),
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = str(parse_mode)
        self._call("sendMessage", payload)

    def get_chat_ids(self) -> Tuple[int, ...]:
        """Return numeric chat ids visible in pending Bot API updates.

        This is the diagnostic path for ``/start``: the user starts the bot, the
        caller reads the update, and only the numeric chat id is returned. No
        message text is exposed by this method.
        """
        result = self._call(
            "getUpdates", {"timeout": 0, "allowed_updates": ["message"]}
        )
        if not isinstance(result, list):
            return ()

        chat_ids = []
        for update in result:
            if not isinstance(update, dict):
                continue
            for key in ("message", "edited_message", "channel_post"):
                payload = update.get(key)
                if not isinstance(payload, dict):
                    continue
                chat = payload.get("chat")
                if not isinstance(chat, dict):
                    continue
                chat_id = chat.get("id")
                if isinstance(chat_id, int) and not isinstance(chat_id, bool):
                    if chat_id not in chat_ids:
                        chat_ids.append(chat_id)
        return tuple(chat_ids)

    def _call(self, method: str, payload: Dict[str, Any]) -> Any:
        try:
            response = self._transport.request(
                method, self._token, payload, self._timeout
            )
        except NotificationError as exc:
            # The transport already produced a safe, specific explanation.
            raise NotificationError(
                self._sanitize(str(exc)), transient=getattr(exc, "transient", False)
            ) from None
        except Exception as exc:
            raise NotificationError(
                self._sanitize(
                    f"Bot API {method} transport failed "
                    f"({type(exc).__name__})"
                )
            ) from None

        description = _api_error_description(response.body)
        if response.status != 200:
            message = f"Bot API {method} failed with HTTP {response.status}"
            if description:
                message = f"{message}: {description}"
            transient = response.status == 429 or response.status >= 500
            raise NotificationError(self._sanitize(message), transient=transient)

        try:
            data = json.loads(response.body.decode("utf-8"))
        except (UnicodeError, ValueError):
            raise NotificationError(
                self._sanitize(
                    f"Bot API {method} returned invalid JSON "
                    f"(HTTP {response.status})"
                )
            ) from None

        if not isinstance(data, dict) or not data.get("ok"):
            message = f"Bot API {method} rejected the request"
            error_code = data.get("error_code") if isinstance(data, dict) else None
            if isinstance(error_code, int):
                message = f"{message} (error_code={error_code})"
            if description:
                message = f"{message}: {description}"
            raise NotificationError(self._sanitize(message))
        return data.get("result")


def escape_html(text: Optional[str]) -> str:
    if not text:
        return ""
    return html.escape(str(text), quote=False)


def truncate_quote(text: Optional[str], limit: int = MAX_QUOTE_CHARS) -> str:
    """Return a short single quote with a visible truncation marker."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "текст сообщения недоступен"
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def format_message_time(date_utc: Optional[int]) -> str:
    if date_utc is None:
        return "время недоступно"
    try:
        moment = datetime.fromtimestamp(int(date_utc), tz=timezone.utc)
        return moment.astimezone(MOSCOW_TZ).strftime("%d.%m.%Y %H:%M МСК")
    except (OverflowError, OSError, ValueError):
        return "время недоступно"


def chat_link_from_metadata(
    chat_username: Optional[str], message_url: Optional[str]
) -> Optional[str]:
    """Return a real t.me chat link, or ``None`` when it cannot be derived."""
    if chat_username:
        return f"https://t.me/{str(chat_username).lstrip('@')}"
    if not message_url:
        return None
    match = _PRIVATE_TME_RE.match(str(message_url))
    if match:
        return f"https://t.me/c/{match.group(1)}"
    match = _PUBLIC_TME_RE.match(str(message_url))
    if match and match.group(1) not in ("c", "s", "joinchat"):
        return f"https://t.me/{match.group(1)}"
    return None


def message_link_from_metadata(message_url: Optional[str]) -> Optional[str]:
    if not message_url:
        return None
    value = str(message_url)
    if value.startswith("https://t.me/") or value.startswith("https://telegram.me/"):
        return value
    return None


def chat_display_name(metadata: Dict[str, Any]) -> str:
    title = metadata.get("chat_title")
    if title:
        return str(title)
    username = metadata.get("chat_username")
    if username:
        return f"@{str(username).lstrip('@')}"
    return "название чата недоступно"


def html_link(url: Optional[str], label: str) -> str:
    if not url:
        return "ссылка недоступна"
    return f'<a href="{html.escape(url, quote=True)}">{escape_html(label)}</a>'


def _age_text(seconds: int) -> str:
    if seconds < 90:
        return "только что"
    if seconds < 5400:
        return f"{round(seconds / 60)} мин назад"
    if seconds < 172800:
        return f"{round(seconds / 3600)} ч назад"
    return f"{round(seconds / 86400)} дн назад"


# Alerts about messages older than this get an explicit "old message" mark
# (history caught up after downtime or the startup snapshot).
STALE_ALERT_SECONDS = 3600


def format_message_time(date_utc: Optional[int], now_utc: Optional[int] = None) -> str:
    """``"14:05 МСК, 3 мин назад"``; date added when not today; stale marked."""
    if not date_utc:
        return "время неизвестно"
    now = int(time.time() if now_utc is None else now_utc)
    moment = datetime.fromtimestamp(int(date_utc), MOSCOW_TZ)
    today = datetime.fromtimestamp(now, MOSCOW_TZ).date()
    stamp = moment.strftime("%H:%M") if moment.date() == today else moment.strftime("%d.%m %H:%M")
    age = max(0, now - int(date_utc))
    text = f"{stamp} МСК, {_age_text(age)}"
    if age >= STALE_ALERT_SECONDS:
        text += " — старое сообщение"
    return text


def author_text(metadata: Dict[str, Any]) -> str:
    """``@username (Имя)`` / ``Имя`` / ``скрыт``; HTML-escaped."""
    kind = metadata.get("sender_kind")
    username = metadata.get("sender_username")
    name = metadata.get("sender_display_name") or " ".join(
        part for part in (metadata.get("sender_first_name"), metadata.get("sender_last_name")) if part
    )
    if kind == "anonymous" and not username:
        return "анонимный администратор"
    parts = []
    if username:
        handle = str(username).lstrip("@")
        parts.append(f'<a href="https://t.me/{html.escape(handle, quote=True)}">@{escape_html(handle)}</a>')
    if name:
        parts.append(f"({escape_html(name)})" if parts else escape_html(name))
    return " ".join(parts) if parts else "скрыт"


def format_referral_request_alert(
    metadata: Dict[str, Any], now_utc: Optional[int] = None
) -> str:
    """Build the urgent referral alert from real source metadata (HTML)."""
    chat_title = escape_html(chat_display_name(metadata))
    chat_link = chat_link_from_metadata(
        metadata.get("chat_username"), metadata.get("message_url")
    )
    message_link = message_link_from_metadata(metadata.get("message_url"))
    quote = escape_html(truncate_quote(metadata.get("text")))
    return "\n".join(
        (
            "<b>Новый запрос реферальной ссылки</b>",
            "",
            "Категория: <code>referral_request</code>",
            f"Чат: {chat_title}",
            f"Автор: {author_text(metadata)}",
            f"Написано: {escape_html(format_message_time(metadata.get('date_utc'), now_utc))}",
            f"Открыть чат: {html_link(chat_link, 'открыть чат')}",
            f"Открыть сообщение: {html_link(message_link, 'открыть сообщение')}",
            "",
            "<b>Цитата:</b>",
            f"<blockquote>{quote}</blockquote>",
        )
    )


async def send_html_message(client, text: str) -> None:
    """Send HTML via the client, tolerating older test/fake clients."""
    try:
        await asyncio.to_thread(
            client.send_message, text, parse_mode="HTML"
        )
    except TypeError:
        # Backward-compatible fallback for simple fake clients.
        await asyncio.to_thread(client.send_message, text)


DEFAULT_ALERT_MAX_ATTEMPTS = 3
DEFAULT_ALERT_RETRY_INTERVAL_SECONDS = 60
# Failed alerts are retried for this long after the first failure. Transient
# failures (network, 429, 5xx) do not count toward the attempt cap, so a
# multi-hour outage still delivers the alert once the connection is back.
DEFAULT_ALERT_RETRY_WINDOW_SECONDS = 24 * 3600
# One person asking in several chats within this window gets one alert.
DEFAULT_ALERT_DEDUP_WINDOW_SECONDS = 24 * 3600


class AlertNotifier:
    """Send and persist at most one alert per message/category.

    Only successful ``referral_request`` analyses are eligible. Bot API errors
    are contained here (the caller's classification/worker continues); a failed
    attempt is recorded with its safe root cause and retried later, while a sent
    alert is skipped forever, including after a restart.
    """

    def __init__(
        self,
        store,
        client: AlertBotClient,
        *,
        clock: Optional[Callable[[], int]] = None,
        max_attempts: int = DEFAULT_ALERT_MAX_ATTEMPTS,
        retry_interval_seconds: int = DEFAULT_ALERT_RETRY_INTERVAL_SECONDS,
        retry_window_seconds: int = DEFAULT_ALERT_RETRY_WINDOW_SECONDS,
        test_chats=None,
        dedup_window_seconds: int = DEFAULT_ALERT_DEDUP_WINDOW_SECONDS,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if retry_interval_seconds < 0:
            raise ValueError("retry_interval_seconds must not be negative")
        self._store = store
        self._client = client
        self._clock = clock or (lambda: int(time.time()))
        self._max_attempts = int(max_attempts)
        self._retry_interval_seconds = int(retry_interval_seconds)
        self._retry_window_seconds = int(retry_window_seconds)
        self._test_chats = test_chats
        self._dedup_window_seconds = int(dedup_window_seconds)

    def _error_detail(self, exc: BaseException) -> str:
        safe = getattr(self._client, "safe_error_detail", None)
        if callable(safe):
            return safe(exc)
        return format_error_detail(exc)

    async def _send_and_record(
        self, chat_id: int, message_id: int, metadata: Dict[str, Any]
    ) -> bool:
        text = format_referral_request_alert(metadata, now_utc=self._clock())
        try:
            await send_html_message(self._client, text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error = self._error_detail(exc)
            transient = bool(getattr(exc, "transient", False))
            logger.warning(
                "Alert notification failed (%s%s); classification is unaffected.",
                error,
                ", will retry" if transient else "",
            )
            try:
                self._store.mark_notification_failed(
                    chat_id,
                    message_id,
                    REFERRAL_REQUEST,
                    error,
                    failed_at_utc=self._clock(),
                    count_attempt=not transient,
                )
            except Exception:
                logger.exception("Failed to store alert notification failure")
            return False

        try:
            self._store.mark_notification_sent(
                chat_id,
                message_id,
                REFERRAL_REQUEST,
                sent_at_utc=self._clock(),
            )
        except Exception:
            logger.exception("Failed to store alert notification status")
            return False
        return True

    async def notify(self, chat_id: int, message_id: int, analysis) -> bool:
        if analysis is None:
            return False
        if route_analysis(analysis) != ROUTE_INSTANT:
            return False

        try:
            stored = self._store.get_notification(
                chat_id, message_id, REFERRAL_REQUEST
            )
        except Exception:
            # If the durable state cannot be read, do not risk a duplicate.
            logger.exception("Failed to read alert notification state")
            return False
        if stored is not None:
            if stored["status"] == "sent":
                return False
            if int(stored.get("attempts", 0)) >= self._max_attempts:
                return False

        try:
            metadata = self._store.fetch_alert_message(chat_id, message_id) or {}
        except Exception:
            metadata = {}
        if self._is_repeat_author(chat_id, metadata):
            try:
                self._store.mark_notification_suppressed(
                    chat_id, message_id, REFERRAL_REQUEST, at_utc=self._clock()
                )
            except Exception:
                logger.exception("Failed to store a suppressed alert")
            logger.info("Alert suppressed: the same author was alerted recently.")
            return False
        return await self._send_and_record(chat_id, message_id, metadata)

    def _is_repeat_author(self, chat_id: int, metadata: Dict[str, Any]) -> bool:
        """Same person already alerted within the dedup window (test chats exempt)."""
        if self._dedup_window_seconds <= 0:
            return False
        sender_id = metadata.get("sender_id")
        if sender_id is None or metadata.get("sender_kind") in ("anonymous", "channel", "chat"):
            return False
        if self._test_chats is not None and self._test_chats.matches(
            chat_id, metadata.get("chat_title")
        ):
            return False  # the owner tests alerts there and must get every one
        finder = getattr(self._store, "sender_alerted_since", None)
        if not callable(finder):
            return False
        try:
            return finder(sender_id, int(self._clock()) - self._dedup_window_seconds)
        except Exception:
            logger.exception("Failed to check recent alerts for the author")
            return False

    async def retry_failed(self, *, limit: int = 25) -> int:
        """Retry durable failed alerts that are due and below the attempt cap.

        A failure is never deleted or marked sent without a confirmed Bot API
        success. Retries are rate-limited by ``retry_interval_seconds`` so a
        multi-hour outage does not burn through the cap on every poll.
        """
        now = int(self._clock())
        cutoff = now - self._retry_interval_seconds
        try:
            rows = self._store.list_failed_notifications(
                cutoff,
                self._max_attempts,
                limit,
                created_after_utc=now - self._retry_window_seconds,
            )
        except Exception:
            logger.exception("Failed to read pending alert notifications")
            return 0

        sent = 0
        for row in rows:
            chat_id = int(row["chat_id"])
            message_id = int(row["message_id"])
            try:
                metadata = self._store.fetch_alert_message(chat_id, message_id) or {}
            except Exception:
                logger.exception("Failed to read alert message metadata")
                metadata = {}
            if await self._send_and_record(chat_id, message_id, metadata):
                sent += 1
        if sent:
            logger.info("Retried and delivered %d alert notification(s).", sent)
        return sent

    async def resume_pending(self, *, limit: int = 25) -> int:
        """Deliver durable pending markers left by an interrupted process.

        Only rows explicitly created together with a successful AI result are
        considered. Existing ``sent``/``failed`` rows are never changed here.
        """
        try:
            rows = self._store.list_pending_notifications(limit)
        except Exception:
            logger.exception("Failed to read pending alert markers")
            return 0

        sent = 0
        for row in rows:
            chat_id = int(row["chat_id"])
            message_id = int(row["message_id"])
            try:
                stored = self._store.get_notification(
                    chat_id, message_id, REFERRAL_REQUEST
                )
            except Exception:
                logger.exception("Failed to read alert notification state")
                continue
            if stored is None or stored["status"] != "pending":
                continue
            if int(stored.get("attempts", 0)) >= self._max_attempts:
                continue
            try:
                metadata = self._store.fetch_alert_message(chat_id, message_id) or {}
            except Exception:
                logger.exception("Failed to read alert message metadata")
                metadata = {}
            if await self._send_and_record(chat_id, message_id, metadata):
                sent += 1
        if sent:
            logger.info("Resumed and delivered %d pending alert(s).", sent)
        return sent

    async def recover_missing(
        self,
        *,
        limit: int = 25,
        chat_ids=None,
        message_ids=None,
    ) -> int:
        """Send alerts for saved referral results that have no notification row.

        This is the explicit historical recovery path: it reads existing
        ``message_ai_analysis`` rows and never calls the LLM provider. Existing
        notification rows of any status are left untouched.
        """
        try:
            rows = self._store.list_missing_referral_notifications(
                limit, chat_ids=chat_ids, message_ids=message_ids
            )
        except Exception:
            logger.exception("Failed to read missing alert candidates")
            return 0

        sent = 0
        for row in rows:
            chat_id = int(row["chat_id"])
            message_id = int(row["message_id"])
            try:
                if self._store.get_notification(
                    chat_id, message_id, REFERRAL_REQUEST
                ) is not None:
                    continue
                metadata = self._store.fetch_alert_message(chat_id, message_id) or {}
            except Exception:
                logger.exception("Failed to read missing alert metadata")
                continue
            if await self._send_and_record(chat_id, message_id, metadata):
                sent += 1
        if sent:
            logger.info("Recovered and delivered %d missing alert(s).", sent)
        return sent


def alert_client_from_config(config, *, transport=None) -> Optional[AlertBotClient]:
    """Return a client only when alerts are explicitly enabled.

    This is the gate the application can use later without importing or calling
    the Bot API while ``ALERTS_ENABLED`` is false.
    """
    enabled = getattr(config, "alerts_enabled", None)
    if enabled is None:
        enabled = getattr(config, "enabled", False)
    if not enabled:
        return None
    token = getattr(config, "alert_bot_token", None)
    if token is None:
        token = getattr(config, "bot_token", None)
    chat_id = getattr(config, "alert_chat_id", None)
    if chat_id is None:
        chat_id = getattr(config, "chat_id", None)
    return AlertBotClient(token, chat_id, transport=transport)
