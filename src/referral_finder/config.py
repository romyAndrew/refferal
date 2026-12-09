"""Application configuration.

Loads settings from environment variables (optionally from a local ``.env``
file via python-dotenv) and from a plain-text chat list. No Telegram or network
access happens here.

Stage 1 note: the required Telegram variables are validated, but nothing is
connected. Real credentials are only needed from stage 2 onward.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Tuple

try:  # python-dotenv is a declared dependency; guard keeps imports robust.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


DEFAULT_DB_PATH = "data/messages.db"
DEFAULT_CHATS_FILE = "config/chats.txt"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_CLASSIFY_ON_INGEST = False

# LLM (DeepSeek) integration. Offline by default: online calls must be enabled
# explicitly. The API key is read from the environment only and never logged.
DEFAULT_LLM_ENABLED = False
DEFAULT_LLM_PROVIDER = "deepseek"
DEFAULT_LLM_MODEL = "deepseek-flash"
DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
DEFAULT_LLM_TIMEOUT = 30.0
DEFAULT_LLM_MAX_RETRIES = 2
DEFAULT_LLM_MAX_INPUT_CHARS = 4000
DEFAULT_LLM_MAX_OUTPUT_TOKENS = 400

# Background AI worker settings (see llm/bootstrap.py). Conservative defaults:
# poll every 5s, analyse at most 25 messages per cycle, retry a failure up to 3
# times. Criteria default to empty (the user must opt in explicitly).
DEFAULT_LLM_CRITERIA = ""
DEFAULT_LLM_POLL_INTERVAL = 5.0
DEFAULT_LLM_BATCH_SIZE = 25
# Parallel requests to the LLM provider (1 = one at a time).
DEFAULT_LLM_CONCURRENCY = 3
DEFAULT_LLM_MAX_ATTEMPTS = 3

# Hard limit of outgoing HTTP requests per UTC calendar day (shared by
# bootstrap, the steady worker, manual backfill and the smoke command).
DEFAULT_LLM_MAX_API_REQUESTS_PER_DAY = 10000

# Number of most recent text messages captured as the fixed per-chat bootstrap
# snapshot (analysed without prefilter; older history is never auto-analysed).
DEFAULT_LLM_BOOTSTRAP_LIMIT = 200

# Keep the historical bootstrap behavior by default. When disabled, startup
# fixes only a per-chat steady boundary (after history sync) and never sends old
# history to the provider.
DEFAULT_LLM_BOOTSTRAP_ENABLED = True

# Telegram Bot API alerts (not connected to the classifier in this stage).
DEFAULT_ALERTS_ENABLED = False
DEFAULT_ALERT_DIGEST_INTERVAL_HOURS = 12.0

ENV_FILE_OVERRIDE = "REFERRAL_FINDER_ENV_FILE"
# src/referral_finder/config.py -> repository root. Anchoring the default .env
# here makes startup independent of the current working directory and of
# python-dotenv's stack-frame search (which falls back to cwd in a debugger/REPL).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ENV_FILE = _PROJECT_ROOT / ".env"

REQUIRED_VARS = ("TG_API_ID", "TG_API_HASH", "TG_SESSION_PATH")

TITLE_PREFIX = "title:"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ConfigError(f"Invalid boolean value: {value!r}")


def _as_int(value: Optional[str], default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid integer value: {value!r}") from exc


def _as_float(value: Optional[str], default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid number value: {value!r}") from exc


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class ChatEntries:
    """Configured chats split into numeric ids and exact-title entries."""

    ids: Tuple[int, ...]
    titles: Tuple[str, ...]

    @property
    def has_titles(self) -> bool:
        return bool(self.titles)


def parse_chat_entries(chats: Iterable[str]) -> ChatEntries:
    """Parse ``config/chats.txt`` entries.

    Each entry is either a numeric chat id or ``title:<exact supergroup name>``.
    Non-numeric entries without the ``title:`` prefix are rejected.
    """
    ids = []
    titles = []
    for raw in chats:
        entry = raw.strip()
        if not entry:
            raise ConfigError(
                "Invalid chat entry in config/chats.txt: empty line "
                "(numeric ID or 'title:Name' expected)"
            )
        if entry.lower().startswith(TITLE_PREFIX):
            title = entry[len(TITLE_PREFIX):].strip()
            if not title:
                raise ConfigError(
                    "Invalid chat entry in config/chats.txt: 'title:' without a name"
                )
            titles.append(title)
        else:
            try:
                ids.append(int(entry))
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"Invalid chat id in config/chats.txt: {raw!r} "
                    "(numeric ID or 'title:Name' expected)"
                ) from exc
    return ChatEntries(ids=tuple(ids), titles=tuple(titles))


@dataclass(frozen=True)
class AlertConfig:
    """Telegram Bot API alert settings, independent of Telegram user config.

    The bot token never appears in the automatic dataclass repr. ``enabled`` is
    false by default, so importing/loading the application never contacts the
    Bot API.
    """

    enabled: bool = DEFAULT_ALERTS_ENABLED
    bot_token: Optional[str] = field(default=None, repr=False)
    chat_id: Optional[int] = None
    digest_interval_hours: float = DEFAULT_ALERT_DIGEST_INTERVAL_HOURS

    def safe_repr(self) -> str:
        token_state = "'***'" if self.bot_token else "None"
        return (
            "AlertConfig("
            f"enabled={self.enabled}, "
            f"chat_id={self.chat_id}, "
            f"digest_interval_hours={self.digest_interval_hours}, "
            f"bot_token={token_state})"
        )


@dataclass(frozen=True)
class Config:
    """Validated application configuration."""

    api_id: int
    api_hash: str
    session_path: Path
    db_path: Path
    log_level: str
    chats_file: Path
    chats: Tuple[str, ...]
    classify_on_ingest: bool = DEFAULT_CLASSIFY_ON_INGEST
    llm_enabled: bool = DEFAULT_LLM_ENABLED
    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_model: str = DEFAULT_LLM_MODEL
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    # Keep the secret out of the automatic dataclass repr.
    llm_api_key: Optional[str] = field(default=None, repr=False)
    llm_timeout: float = DEFAULT_LLM_TIMEOUT
    llm_max_retries: int = DEFAULT_LLM_MAX_RETRIES
    llm_max_input_chars: int = DEFAULT_LLM_MAX_INPUT_CHARS
    llm_max_output_tokens: int = DEFAULT_LLM_MAX_OUTPUT_TOKENS
    llm_criteria: str = DEFAULT_LLM_CRITERIA
    llm_poll_interval: float = DEFAULT_LLM_POLL_INTERVAL
    llm_batch_size: int = DEFAULT_LLM_BATCH_SIZE
    llm_concurrency: int = DEFAULT_LLM_CONCURRENCY
    llm_max_attempts: int = DEFAULT_LLM_MAX_ATTEMPTS
    llm_max_api_requests_per_day: int = DEFAULT_LLM_MAX_API_REQUESTS_PER_DAY
    llm_bootstrap_limit: int = DEFAULT_LLM_BOOTSTRAP_LIMIT
    llm_bootstrap_enabled: bool = DEFAULT_LLM_BOOTSTRAP_ENABLED
    alerts_enabled: bool = DEFAULT_ALERTS_ENABLED
    # Raw TEST_CHATS value (None = defaults); see selftest_chats.py.
    test_chats: Optional[str] = None
    # Days to keep message text and author data (0 = keep forever). load_config
    # defaults to 50 (RETENTION_DAYS); a Config built in code keeps everything.
    retention_days: int = 0
    # Keep the bot token out of the automatic dataclass repr.
    alert_bot_token: Optional[str] = field(default=None, repr=False)
    alert_chat_id: Optional[int] = None
    alert_digest_interval_hours: float = DEFAULT_ALERT_DIGEST_INTERVAL_HOURS

    def safe_repr(self) -> str:
        """Representation that never exposes the API hash or secret tokens."""
        key_state = "'***'" if self.llm_api_key else "None"
        alert_token_state = "'***'" if self.alert_bot_token else "None"
        return (
            "Config("
            f"api_id={self.api_id}, "
            "api_hash='***', "
            f"session_path='{self.session_path}', "
            f"db_path='{self.db_path}', "
            f"log_level='{self.log_level}', "
            f"chats_file='{self.chats_file}', "
            f"chats={len(self.chats)} entries, "
            f"classify_on_ingest={self.classify_on_ingest}, "
            f"llm_enabled={self.llm_enabled}, "
            f"llm_provider='{self.llm_provider}', "
            f"llm_model='{self.llm_model}', "
            f"llm_bootstrap_enabled={self.llm_bootstrap_enabled}, "
            f"llm_api_key={key_state}, "
            f"alerts_enabled={self.alerts_enabled}, "
            f"alert_bot_token={alert_token_state})"
        )


def _get(env: Mapping[str, str], key: str) -> Optional[str]:
    value = env.get(key)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _require(env: Mapping[str, str], key: str) -> str:
    value = _get(env, key)
    if value is None:
        raise ConfigError(f"Missing required environment variable: {key}")
    return value


def default_env_file() -> Path:
    """Return the single ``.env`` path used by automatic loading.

    Priority: an explicit ``REFERRAL_FINDER_ENV_FILE`` override, then the
    repository root ``.env`` (when present), then ``.env`` in the current
    working directory. This does not use python-dotenv's implicit search, which
    depends on the call stack and silently falls back to the cwd in a debugger
    or an interactive session.
    """
    override = (os.environ.get(ENV_FILE_OVERRIDE) or "").strip()
    if override:
        return Path(override).expanduser()
    if _PROJECT_ENV_FILE.is_file():
        return _PROJECT_ENV_FILE
    return Path.cwd() / ".env"


def resolve_environment(
    env: Optional[Mapping[str, str]] = None, *, env_file: Optional[str] = None
) -> Mapping[str, str]:
    """Return an explicit environment or load the local ``.env`` source.

    When ``env_file`` is omitted the path from :func:`default_env_file` is used.
    Process-level variables keep their normal precedence over ``.env`` values
    (python-dotenv's default), so a one-off PowerShell ``$env:...`` override is
    still possible. Live commands use this without requiring Telegram
    credentials; :func:`load_config` performs its own Telegram validation.
    """
    if env is not None:
        return env
    if load_dotenv is not None:
        path = Path(env_file).expanduser() if env_file is not None else default_env_file()
        if path.is_file():
            load_dotenv(str(path))
    return os.environ


def resolve_llm_max_api_requests_per_day(env: Mapping[str, str]) -> int:
    """Single validated source for the shared daily HTTP-request limit."""
    value = _as_int(
        _get(env, "LLM_MAX_API_REQUESTS_PER_DAY"),
        DEFAULT_LLM_MAX_API_REQUESTS_PER_DAY,
    )
    if value < 1:
        raise ConfigError("LLM_MAX_API_REQUESTS_PER_DAY must be at least 1")
    return value


def _alert_config_from_env(env: Mapping[str, str]) -> AlertConfig:
    enabled = _as_bool(_get(env, "ALERTS_ENABLED"), DEFAULT_ALERTS_ENABLED)

    raw_chat_id = _get(env, "ALERT_CHAT_ID")
    chat_id = None
    if raw_chat_id is not None:
        try:
            chat_id = int(raw_chat_id)
        except (TypeError, ValueError) as exc:
            raise ConfigError("ALERT_CHAT_ID must be an integer") from exc

    digest_interval_hours = _as_float(
        _get(env, "ALERT_DIGEST_INTERVAL_HOURS"),
        DEFAULT_ALERT_DIGEST_INTERVAL_HOURS,
    )
    if digest_interval_hours <= 0:
        raise ConfigError("ALERT_DIGEST_INTERVAL_HOURS must be positive")

    bot_token = _get(env, "ALERT_BOT_TOKEN")
    if enabled:
        # Never silently turn alerts off when the operator explicitly enabled
        # them: missing mandatory values are a configuration error.
        if bot_token is None:
            raise ConfigError(
                "ALERTS_ENABLED=true requires ALERT_BOT_TOKEN to be set"
            )
        if chat_id is None:
            raise ConfigError(
                "ALERTS_ENABLED=true requires ALERT_CHAT_ID to be set"
            )

    return AlertConfig(
        enabled=enabled,
        bot_token=bot_token,
        chat_id=chat_id,
        digest_interval_hours=digest_interval_hours,
    )


def load_alert_config(
    env: Optional[Mapping[str, str]] = None, *, env_file: Optional[str] = None
) -> AlertConfig:
    """Load only the Bot API alert settings (no Telegram user credentials)."""
    if env is None:
        env = resolve_environment(env_file=env_file)
    return _alert_config_from_env(env)


def parse_chats_file(path: Path) -> Tuple[str, ...]:
    """Read chat identifiers, one per line.

    Blank lines and lines starting with ``#`` are ignored. A missing file
    yields an empty tuple (no chats configured yet).
    """
    if not path.exists():
        return ()
    entries = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return tuple(entries)


def load_config(
    env: Optional[Mapping[str, str]] = None,
    *,
    env_file: Optional[str] = None,
    chats_file: Optional[Path] = None,
) -> Config:
    """Build a :class:`Config` from environment variables.

    When ``env`` is ``None`` a local ``.env`` file is loaded (if present) and
    ``os.environ`` is used. Passing an explicit mapping (used by tests) skips
    ``.env`` loading entirely, so tests never touch real local settings.
    """
    if env is None:
        env = resolve_environment(env_file=env_file)

    raw_api_id = _require(env, "TG_API_ID")
    try:
        api_id = int(raw_api_id)
    except ValueError as exc:
        raise ConfigError("TG_API_ID must be an integer") from exc
    if api_id <= 0:
        raise ConfigError("TG_API_ID must be a positive integer")

    api_hash = _require(env, "TG_API_HASH")
    session_path = Path(_require(env, "TG_SESSION_PATH")).expanduser()

    db_path = Path(_get(env, "DB_PATH") or DEFAULT_DB_PATH).expanduser()
    log_level = (_get(env, "LOG_LEVEL") or DEFAULT_LOG_LEVEL).upper()
    classify_on_ingest = _as_bool(
        _get(env, "CLASSIFY_ON_INGEST"), DEFAULT_CLASSIFY_ON_INGEST
    )

    llm_enabled = _as_bool(_get(env, "LLM_ENABLED"), DEFAULT_LLM_ENABLED)
    llm_timeout = _as_float(_get(env, "LLM_TIMEOUT"), DEFAULT_LLM_TIMEOUT)
    if llm_timeout <= 0:
        raise ConfigError("LLM_TIMEOUT must be positive")
    llm_max_retries = _as_int(_get(env, "LLM_MAX_RETRIES"), DEFAULT_LLM_MAX_RETRIES)
    if llm_max_retries < 0:
        raise ConfigError("LLM_MAX_RETRIES must not be negative")
    llm_max_input_chars = _as_int(
        _get(env, "LLM_MAX_INPUT_CHARS"), DEFAULT_LLM_MAX_INPUT_CHARS
    )
    if llm_max_input_chars <= 0:
        raise ConfigError("LLM_MAX_INPUT_CHARS must be positive")
    llm_max_output_tokens = _as_int(
        _get(env, "LLM_MAX_OUTPUT_TOKENS"), DEFAULT_LLM_MAX_OUTPUT_TOKENS
    )
    if llm_max_output_tokens <= 0:
        raise ConfigError("LLM_MAX_OUTPUT_TOKENS must be positive")

    llm_poll_interval = _as_float(
        _get(env, "LLM_POLL_INTERVAL"), DEFAULT_LLM_POLL_INTERVAL
    )
    if llm_poll_interval <= 0:
        raise ConfigError("LLM_POLL_INTERVAL must be positive")
    llm_batch_size = _as_int(_get(env, "LLM_BATCH_SIZE"), DEFAULT_LLM_BATCH_SIZE)
    if llm_batch_size < 1:
        raise ConfigError("LLM_BATCH_SIZE must be at least 1")
    retention_days = _as_int(_get(env, "RETENTION_DAYS"), 50)
    if retention_days < 0:
        raise ConfigError("RETENTION_DAYS must not be negative (0 disables retention)")
    llm_concurrency = _as_int(_get(env, "LLM_CONCURRENCY"), DEFAULT_LLM_CONCURRENCY)
    if not 1 <= llm_concurrency <= 10:
        raise ConfigError("LLM_CONCURRENCY must be between 1 and 10")
    llm_max_attempts = _as_int(
        _get(env, "LLM_MAX_ATTEMPTS"), DEFAULT_LLM_MAX_ATTEMPTS
    )
    if llm_max_attempts < 1:
        raise ConfigError("LLM_MAX_ATTEMPTS must be at least 1")

    llm_max_api_requests_per_day = resolve_llm_max_api_requests_per_day(env)

    llm_bootstrap_limit = _as_int(
        _get(env, "LLM_BOOTSTRAP_LIMIT"), DEFAULT_LLM_BOOTSTRAP_LIMIT
    )
    if llm_bootstrap_limit < 1:
        raise ConfigError("LLM_BOOTSTRAP_LIMIT must be at least 1")

    llm_bootstrap_enabled = _as_bool(
        _get(env, "LLM_BOOTSTRAP_ENABLED"), DEFAULT_LLM_BOOTSTRAP_ENABLED
    )
    alert_config = _alert_config_from_env(env)

    if chats_file is not None:
        chats_path = Path(chats_file).expanduser()
    else:
        chats_path = Path(_get(env, "TG_CHATS_FILE") or DEFAULT_CHATS_FILE).expanduser()

    chats = parse_chats_file(chats_path)

    return Config(
        test_chats=env.get("TEST_CHATS"),
        retention_days=retention_days,
        api_id=api_id,
        api_hash=api_hash,
        session_path=session_path,
        db_path=db_path,
        log_level=log_level,
        chats_file=chats_path,
        chats=chats,
        classify_on_ingest=classify_on_ingest,
        llm_enabled=llm_enabled,
        llm_provider=(_get(env, "LLM_PROVIDER") or DEFAULT_LLM_PROVIDER),
        llm_model=(_get(env, "LLM_MODEL") or DEFAULT_LLM_MODEL),
        llm_base_url=(_get(env, "LLM_BASE_URL") or DEFAULT_LLM_BASE_URL),
        # The application provider reads DEEPSEEK_API_KEY. Keep LLM_API_KEY as
        # a backward-compatible fallback for the stored Config field.
        llm_api_key=(
            _get(env, "DEEPSEEK_API_KEY") or _get(env, "LLM_API_KEY")
        ),
        llm_timeout=llm_timeout,
        llm_max_retries=llm_max_retries,
        llm_max_input_chars=llm_max_input_chars,
        llm_max_output_tokens=llm_max_output_tokens,
        llm_criteria=(_get(env, "LLM_CRITERIA") or DEFAULT_LLM_CRITERIA),
        llm_poll_interval=llm_poll_interval,
        llm_batch_size=llm_batch_size,
        llm_concurrency=llm_concurrency,
        llm_max_attempts=llm_max_attempts,
        llm_max_api_requests_per_day=llm_max_api_requests_per_day,
        llm_bootstrap_limit=llm_bootstrap_limit,
        llm_bootstrap_enabled=llm_bootstrap_enabled,
        alerts_enabled=alert_config.enabled,
        alert_bot_token=alert_config.bot_token,
        alert_chat_id=alert_config.chat_id,
        alert_digest_interval_hours=alert_config.digest_interval_hours,
    )
