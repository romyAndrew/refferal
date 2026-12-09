"""Command-line entry point.

Loads configuration and, when it is valid, runs the Telethon client until it
disconnects. No Telegram/network access happens at import time; a connection is
only opened when this module is executed.

Note (stage 2): actually running this opens a real Telegram connection and may
prompt for the login code on first use. That live run is performed separately
after explicit approval.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import time
from typing import Callable, Optional, Sequence

from .app import run_application
from .classify import ClassifierService
from .config import Config, ConfigError, load_config
from .ingest import MessageWriter
from .logging_setup import setup_logging
from .storage import MessageStore
from .telegram_client import TelegramRunner

logger = logging.getLogger(__name__)


async def _run(config: Config) -> None:
    # The database is created only here, i.e. only when the application actually
    # runs with a configured DB_PATH; importing the package never touches it.
    store = MessageStore(config.db_path)
    # Online classification is opt-in (CLASSIFY_ON_INGEST, default off) and runs
    # as a post-persist hook in the single writer; it never blocks collection.
    on_saved = ClassifierService(store).classify_saved if config.classify_on_ingest else None
    writer = MessageWriter(store, on_saved=on_saved)
    # history_sync=True: reconcile missed messages on startup (bounded first
    # scan, then everything after the per-chat checkpoint).
    runner = TelegramRunner(config, writer=writer, store=store, history_sync=True)
    # run_application starts Telegram, then (only after a successful history
    # sync) the AI worker, and shuts both down in a safe order on exit.
    await run_application(config, store=store, runner=runner)


# Pauses before reconnecting after the Telegram connection is lost for good
# (Telethon's own short reconnect attempts already failed). The last value
# repeats; a run that stayed up for HEALTHY_RUN_SECONDS resets the sequence.
RECONNECT_BACKOFF = (10.0, 30.0, 60.0, 120.0, 300.0)
HEALTHY_RUN_SECONDS = 600.0
# Network-level failures that mean "try again later", not "the setup is wrong".
_RECONNECTABLE = (ConnectionError, OSError, TimeoutError, asyncio.TimeoutError, EOFError)


async def _supervise(
    config: Config,
    *,
    sleep=asyncio.sleep,
    clock=time.monotonic,
    backoff=RECONNECT_BACKOFF,
) -> None:
    """Run the application and restart it in-process after a lost connection.

    A long internet outage used to end the process (and on Windows nobody
    restarted it). Now every component is shut down in the usual safe order,
    the process waits with a growing pause, and starts again: the startup
    history sync then fills the gap, so no message is lost. The growing pause
    keeps reconnect attempts (and the history requests that follow them) rare,
    so an outage never turns into a burst of requests to Telegram.
    Configuration errors, Ctrl+C and SIGTERM still end the process.
    """
    level = 0
    while True:
        started = clock()
        try:
            await _run(config)
            reason = "disconnected"
        except _RECONNECTABLE as exc:
            reason = type(exc).__name__
        if clock() - started >= HEALTHY_RUN_SECONDS:
            level = 0
        delay = backoff[min(level, len(backoff) - 1)]
        level += 1
        logger.warning("Telegram connection lost (%s); reconnecting in %d s.", reason, int(delay))
        await sleep(delay)


def _install_sigterm_handler(callback: Callable[[], None]) -> Callable[[], None]:
    """Install ``SIGTERM`` on the running event loop.

    Returns a restore callable. Signal handlers are POSIX-only; on Windows or
    when the running loop does not support them this is a no-op, preserving the
    previous behavior. The handler only requests cancellation; the existing
    ``run_application`` cleanup path remains the single shutdown implementation.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return lambda: None

    try:
        loop.add_signal_handler(signal.SIGTERM, callback)
    except (NotImplementedError, RuntimeError, ValueError):
        return lambda: None

    def remove() -> None:
        try:
            loop.remove_signal_handler(signal.SIGTERM)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    return remove


async def _run_with_sigterm(config: Config) -> None:
    """Run the application and cancel it cleanly on ``SIGTERM``.

    Systemd and other supervisors stop services with ``SIGTERM`` by default.
    Cancelling the main task lets ``run_application`` run its existing ordered
    cleanup: stop workers, disconnect Telegram, drain the writer, close SQLite.
    A cancellation that was not requested through ``SIGTERM`` is re-raised so it
    is never silently swallowed.
    """
    stop_requested = False
    task = asyncio.current_task()
    if task is None:  # pragma: no cover - always true inside asyncio.run
        await _supervise(config)
        return

    def request_stop() -> None:
        nonlocal stop_requested
        if stop_requested:
            # Do not cancel cleanup repeatedly if the supervisor sends SIGTERM
            # more than once; systemd escalates to SIGKILL after TimeoutStopSec.
            return
        stop_requested = True
        logger.info("SIGTERM received; shutting down.")
        task.cancel()

    remove_handler = _install_sigterm_handler(request_stop)
    try:
        await _supervise(config)
    except asyncio.CancelledError:
        if not stop_requested:
            raise
        logger.info("SIGTERM shutdown completed.")
    finally:
        remove_handler()


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        print(
            "Create a .env file (copy .env.example) or export the required "
            "environment variables before running.",
            file=sys.stderr,
        )
        return 2

    setup_logging(
        config.log_level,
        secrets=(config.api_hash, str(config.session_path)),
    )
    logger = logging.getLogger("referral_finder")
    logger.info("%s", config.safe_repr())

    if not config.chats:
        logger.error(
            "No chats configured in %s. Add one numeric chat ID per line.",
            config.chats_file,
        )
        return 2

    try:
        asyncio.run(_run_with_sigterm(config))
    except KeyboardInterrupt:
        logger.info("Interrupted by user; shutting down.")
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    except Exception:
        logger.exception("Fatal error while running the Telegram client.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
