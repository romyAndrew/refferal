"""KeepAliveHttpTransport against a local HTTP server (127.0.0.1 only)."""

import asyncio
import http.server
import threading

import pytest

from referral_finder.llm.base import LLMConnectionError
from referral_finder.llm.deepseek import HttpRequest, KeepAliveHttpTransport


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive
    connections = set()
    close_next = False

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        type(self).connections.add(self.client_address)
        payload = b'{"echo": ' + str(len(body)).encode() + b"}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if type(self).close_next:
            type(self).close_next = False
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence test output
        pass


@pytest.fixture
def server():
    _Handler.connections = set()
    _Handler.close_next = False
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _request(httpd):
    host, port = httpd.server_address
    return HttpRequest(
        method="POST",
        url=f"http://{host}:{port}/chat/completions",
        headers=(("Content-Type", "application/json"),),
        body=b'{"x": 1}',
    )


def test_connection_is_reused_between_requests(server):
    transport = KeepAliveHttpTransport(timeout=5)
    for _ in range(3):
        response = transport._send_sync(_request(server))
        assert response.status == 200 and response.body == b'{"echo": 8}'
    assert len(_Handler.connections) == 1
    transport.close()


def test_server_closed_connection_is_reopened(server):
    transport = KeepAliveHttpTransport(timeout=5)
    _Handler.close_next = True
    assert transport._send_sync(_request(server)).status == 200
    assert transport._send_sync(_request(server)).status == 200
    assert len(_Handler.connections) == 2
    transport.close()


def test_unreachable_server_is_a_connection_error():
    transport = KeepAliveHttpTransport(timeout=2)
    request = HttpRequest(method="POST", url="http://127.0.0.1:9/x", headers=(), body=b"{}")
    with pytest.raises(LLMConnectionError):
        transport._send_sync(request)


async def test_async_send_runs_in_a_thread(server):
    transport = KeepAliveHttpTransport(timeout=5)
    responses = await asyncio.gather(*(transport.send(_request(server)) for _ in range(3)))
    assert all(r.status == 200 for r in responses)
    transport.close()
