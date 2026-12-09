"""Isolated tests for SIGTERM-driven shutdown and writer draining."""

from __future__ import annotations

import asyncio
import importlib
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from referral_finder.ingest import MessageWriter
from referral_finder.models import IncomingMessage
from referral_finder.storage import MessageStore

ROOT = Path(__file__).resolve().parents[2]
main_module = importlib.import_module("referral_finder.__main__")


def _message() -> IncomingMessage:
    return IncomingMessage(
        chat_id=-1001,
        message_id=1,
        date_utc=1_700_000_000,
        received_at_utc=1_700_000_000,
        text="queued before SIGTERM",
        sender_id=7,
    )


async def test_sigterm_cancels_main_task_and_runs_cleanup(monkeypatch):
    started = asyncio.Event()
    cleaned = asyncio.Event()
    removed = asyncio.Event()
    installed = {}

    async def fake_run(_config):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    def fake_install(callback):
        installed["callback"] = callback

        def remove():
            removed.set()

        return remove

    monkeypatch.setattr(main_module, "_run", fake_run)
    monkeypatch.setattr(main_module, "_install_sigterm_handler", fake_install)

    task = asyncio.create_task(main_module._run_with_sigterm(object()))
    await asyncio.wait_for(started.wait(), timeout=2)
    installed["callback"]()
    await asyncio.wait_for(task, timeout=2)

    assert cleaned.is_set()
    assert removed.is_set()


async def test_unexpected_cancellation_is_not_silently_swallowed(monkeypatch):
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def fake_run(_config):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    monkeypatch.setattr(main_module, "_run", fake_run)
    monkeypatch.setattr(
        main_module, "_install_sigterm_handler", lambda _callback: lambda: None
    )

    task = asyncio.create_task(main_module._run_with_sigterm(object()))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


async def test_sigterm_shutdown_drains_writer_queue(monkeypatch, tmp_path):
    store = MessageStore(tmp_path / "messages.db")
    writer = MessageWriter(store)
    started = asyncio.Event()
    installed = {}

    async def fake_run(_config):
        await writer.start()
        await writer.submit(_message())
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await writer.stop()

    def fake_install(callback):
        installed["callback"] = callback
        return lambda: None

    monkeypatch.setattr(main_module, "_run", fake_run)
    monkeypatch.setattr(main_module, "_install_sigterm_handler", fake_install)

    try:
        task = asyncio.create_task(main_module._run_with_sigterm(object()))
        await asyncio.wait_for(started.wait(), timeout=2)
        installed["callback"]()
        await asyncio.wait_for(task, timeout=2)

        assert writer.running is False
        assert store.count() == 1
    finally:
        if writer.running:
            await writer.stop()
        store.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal behavior")
def test_real_sigterm_in_subprocess_runs_cleanup():
    script = r"""
import asyncio
import importlib

main = importlib.import_module("referral_finder.__main__")

async def fake_run(_config):
    print("READY", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        print("CLEANED", flush=True)

main._run = fake_run
asyncio.run(main._run_with_sigterm(None))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        ready, _writable, _errors = select.select([proc.stdout], [], [], 10)
        assert ready, "subprocess did not report readiness"
        line = proc.stdout.readline()
        assert "READY" in line
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    assert proc.returncode == 0, stderr
    assert "CLEANED" in stdout


async def test_lost_connection_restarts_with_growing_pauses(monkeypatch):
    """A network failure restarts the app in-process instead of exiting."""
    runs = []
    pauses = []

    async def fake_run(_config):
        runs.append(1)
        if len(runs) <= 4:
            raise ConnectionError("Connection to Telegram failed 10 time(s)")
        raise asyncio.CancelledError  # stop the loop for the test

    async def fake_sleep(delay):
        pauses.append(delay)

    monkeypatch.setattr(main_module, "_run", fake_run)
    with pytest.raises(asyncio.CancelledError):
        await main_module._supervise(object(), sleep=fake_sleep, clock=lambda: 0.0,
                                     backoff=(10, 30, 60))
    assert len(runs) == 5
    assert pauses == [10, 30, 60, 60]


async def test_long_healthy_run_resets_the_pause(monkeypatch):
    times = iter([0, 5, 1000, 2000, 2001, 2002])
    pauses = []
    calls = []

    async def fake_run(_config):
        calls.append(1)
        if len(calls) == 3:
            raise asyncio.CancelledError
        raise OSError("network unreachable")

    async def fake_sleep(delay):
        pauses.append(delay)

    monkeypatch.setattr(main_module, "_run", fake_run)
    with pytest.raises(asyncio.CancelledError):
        await main_module._supervise(object(), sleep=fake_sleep, clock=lambda: next(times),
                                     backoff=(10, 30, 60))
    # 1st run lasted 5 s -> 10 s pause; 2nd ran 1000 s (healthy) -> reset to 10 s.
    assert pauses == [10, 10]


async def test_configuration_errors_are_not_retried(monkeypatch):
    async def fake_run(_config):
        raise ValueError("bad setting")

    monkeypatch.setattr(main_module, "_run", fake_run)
    with pytest.raises(ValueError):
        await main_module._supervise(object(), sleep=lambda d: asyncio.sleep(0))
