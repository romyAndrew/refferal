"""DeepSeek API adapter (no real calls in tests).

Implements the documented DeepSeek chat-completions call behind an injectable
HTTP transport, so tests can exercise request building, headers, error mapping,
retries and JSON parsing without any DNS or network access. The default
transport keeps one HTTPS connection per worker thread open between requests
(standard-library :mod:`http.client`, no extra dependency), so a request does
not pay for a new TCP + TLS handshake to a distant server each time. When a
proxy is configured in the environment the :mod:`urllib` transport is used
instead, because it honours ``HTTPS_PROXY``.

Privacy: the adapter only ever sends the already-scrubbed message text and the
configured search criteria. It never receives or forwards Telegram identifiers
or source links. Logs never contain the text, the API key, or message content.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import socket
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Tuple

from .base import (
    LLMBudgetExceededError,
    LLMConfigError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponseError,
    LLMServerError,
    LLMTimeoutError,
)
from .prompt import PROMPT_HASH, PROMPT_VERSION, build_messages
from .schema import AnalysisResult, ValidationError, validate_analysis

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
_CHAT_PATH = "/chat/completions"


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: Tuple[Tuple[str, str], ...]
    body: bytes


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes


class HttpTransport(Protocol):
    """Minimal async HTTP surface; substitutable in tests."""

    async def send(self, request: HttpRequest) -> HttpResponse:
        ...


class UrllibHttpTransport:
    """Default transport using the standard library (no extra dependency)."""

    def __init__(self, timeout: float = 30.0):
        self._timeout = timeout

    async def send(self, request: HttpRequest) -> HttpResponse:
        return await asyncio.to_thread(self._send_sync, request)

    def _send_sync(self, request: HttpRequest) -> HttpResponse:
        urllib_request = urllib.request.Request(
            request.url,
            data=request.body,
            headers=dict(request.headers),
            method=request.method,
        )
        try:
            with urllib.request.urlopen(urllib_request, timeout=self._timeout) as resp:
                return HttpResponse(int(resp.status), resp.read())
        except urllib.error.HTTPError as exc:
            # HTTP errors still carry a body/status; let the caller map them.
            return HttpResponse(int(exc.code), exc.read())
        except (TimeoutError, socket.timeout) as exc:
            raise LLMTimeoutError("provider request timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeoutError("provider request timed out") from exc
            raise LLMConnectionError("provider connection failed") from exc


class KeepAliveHttpTransport:
    """Reuse one connection per worker thread instead of reconnecting.

    ``send`` runs in :func:`asyncio.to_thread`; each worker thread keeps its
    own ``http.client`` connection, so parallel requests never share a socket.
    A request that fails on a *reused* connection the server already closed is
    retried once on a fresh connection; any other failure is mapped to the
    usual timeout/connection errors.
    """

    def __init__(self, timeout: float = 30.0):
        self._timeout = timeout
        self._local = threading.local()
        self._ssl_context = ssl.create_default_context()
        self._all = set()
        self._lock = threading.Lock()

    def close(self) -> None:
        """Close every open connection (all worker threads)."""
        with self._lock:
            connections, self._all = self._all, set()
        for conn in connections:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    async def send(self, request: HttpRequest) -> HttpResponse:
        return await asyncio.to_thread(self._send_sync, request)

    def _drop(self) -> None:
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            with self._lock:
                self._all.discard(conn)
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - closing a broken socket
                pass

    def _connection(self, scheme: str, host: str, port: Optional[int]):
        key = (scheme, host, port)
        conn = getattr(self._local, "conn", None)
        if conn is not None and getattr(self._local, "key", None) == key:
            return conn
        self._drop()
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=self._timeout, context=self._ssl_context
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self._timeout)
        self._local.conn = conn
        self._local.key = key
        with self._lock:
            self._all.add(conn)
        return conn

    def _send_sync(self, request: HttpRequest) -> HttpResponse:
        parts = urllib.parse.urlsplit(request.url)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        for attempt in (0, 1):
            conn = self._connection(parts.scheme, parts.hostname or "", parts.port)
            reused = getattr(conn, "sock", None) is not None
            try:
                conn.request(
                    request.method, path, body=request.body, headers=dict(request.headers)
                )
                response = conn.getresponse()
                body = response.read()
                if response.will_close:
                    self._drop()
                return HttpResponse(int(response.status), body)
            except (TimeoutError, socket.timeout) as exc:
                self._drop()
                raise LLMTimeoutError("provider request timed out") from exc
            except (
                http.client.RemoteDisconnected,
                http.client.CannotSendRequest,
                http.client.BadStatusLine,
                ConnectionResetError,
                BrokenPipeError,
            ) as exc:
                self._drop()
                if reused and attempt == 0:
                    continue  # stale keep-alive connection: one fresh retry
                raise LLMConnectionError("provider connection failed") from exc
            except (OSError, http.client.HTTPException) as exc:
                self._drop()
                raise LLMConnectionError("provider connection failed") from exc
        raise LLMConnectionError("provider connection failed")  # pragma: no cover


def default_transport(timeout: float = 30.0) -> HttpTransport:
    """Keep-alive transport, or the urllib one when a proxy is configured."""
    proxies = urllib.request.getproxies()
    if proxies.get("https") or proxies.get("all"):
        return UrllibHttpTransport(timeout)
    return KeepAliveHttpTransport(timeout)


class DeepSeekProvider:
    """Analysis provider for the DeepSeek chat-completions API.

    Online by construction, but performs no call until :meth:`analyze` is
    awaited with a real transport. Bounded input, bounded output, and a limited
    (never infinite) retry policy for timeouts/rate limits/server errors.
    """

    provider_name = "deepseek"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        transport: Optional[HttpTransport] = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        max_input_chars: int = 4000,
        max_output_tokens: int = 400,
        temperature: float = 0.0,
        thinking_type: str = "disabled",
        backoff_seconds: float = 0.5,
        sleep: Optional[Callable[[float], "asyncio.Future"]] = None,
        budget,
    ):
        if budget is None:
            # A live provider must never be able to send an HTTP request without
            # reserving the shared daily budget first.
            raise LLMConfigError("a request budget is required for DeepSeekProvider")
        if not api_key:
            raise LLMConfigError("DeepSeek API key is required")
        if max_retries < 0:
            raise LLMConfigError("max_retries must not be negative")
        self._api_key = api_key
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._transport: HttpTransport = transport or default_transport(timeout)
        self._budget = budget
        self._max_retries = max_retries
        self._max_input_chars = max_input_chars
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        # Classification does not need chain-of-thought; DeepSeek defaults to
        # thinking mode, so it is disabled explicitly.
        self._thinking_type = thinking_type
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep or asyncio.sleep
        self.prompt_version = PROMPT_VERSION
        self.prompt_hash = PROMPT_HASH
        # Token usage of the most recent successful call (safe to display).
        self.last_usage: Optional[dict] = None

    async def analyze(self, request: LLMRequest) -> AnalysisResult:
        bounded = LLMRequest(
            text=(request.text or "")[: self._max_input_chars],
            criteria=request.criteria,
        )
        http_request = self._build_http_request(build_messages(bounded))

        attempts = self._max_retries + 1
        last_error: Optional[LLMError] = None
        for attempt in range(attempts):
            if not self._budget.reserve():
                # Reserve before every actual send (each retry counts). No HTTP
                # request is made when the daily UTC budget is exhausted.
                raise LLMBudgetExceededError("daily API request budget exhausted")
            try:
                response = await self._transport.send(http_request)
            except LLMTimeoutError as exc:
                last_error = exc
                if attempt < self._max_retries:
                    await self._backoff(attempt)
                    continue
                raise

            retryable: Optional[LLMError] = None
            if response.status == 429:
                retryable = LLMRateLimitError("provider rate limit")
            elif response.status >= 500:
                retryable = LLMServerError(f"provider server error ({response.status})")

            if retryable is not None:
                last_error = retryable
                if attempt < self._max_retries:
                    await self._backoff(attempt)
                    continue
                raise retryable

            if response.status in (401, 403):
                raise LLMConfigError("provider authentication failed")
            if not 200 <= response.status < 300:
                raise LLMResponseError(f"unexpected provider status ({response.status})")

            result, usage = self._parse_response(response.body)
            self.last_usage = usage
            return result

        # Unreachable: the loop either returns or raises. Kept for clarity.
        raise last_error or LLMError("provider analysis failed")

    async def _backoff(self, attempt: int) -> None:
        await self._sleep(self._backoff_seconds * (2 ** attempt))

    def _build_http_request(self, messages) -> HttpRequest:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_output_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
            "thinking": {"type": self._thinking_type},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = (
            ("Content-Type", "application/json"),
            ("Authorization", f"Bearer {self._api_key}"),
        )
        return HttpRequest(
            method="POST",
            url=f"{self._base_url}{_CHAT_PATH}",
            headers=headers,
            body=body,
        )

    @staticmethod
    def _parse_response(body: bytes) -> Tuple[AnalysisResult, Optional[dict]]:
        try:
            data = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise LLMResponseError("provider response is not valid JSON") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("provider response is missing choices") from exc

        try:
            payload = json.loads(content)
        except (ValueError, TypeError) as exc:
            raise LLMResponseError("model content is not valid JSON") from exc

        try:
            result = validate_analysis(payload)
        except ValidationError as exc:
            raise LLMResponseError(f"model content failed validation: {exc}") from exc

        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = None
        return result, usage
