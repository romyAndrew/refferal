"""Tests for configuration loading.

All tests use fake environment variable mappings and temporary files. They
never read real local settings and require no Telegram credentials.
"""

import logging
import os
from pathlib import Path

import pytest

import referral_finder.config as config_module
from referral_finder.config import (
    ENV_FILE_OVERRIDE,
    ConfigError,
    default_env_file,
    load_config,
    parse_chats_file,
    resolve_environment,
    resolve_llm_max_api_requests_per_day,
)


def make_env(**overrides: str) -> dict:
    env = {
        "TG_API_ID": "123456",
        "TG_API_HASH": "fake_api_hash_value",
        "TG_SESSION_PATH": "C:/secrets/referral.session",
    }
    env.update(overrides)
    return env


def test_load_config_valid_values(tmp_path):
    # Pass an explicit (non-existent) chats file so the test never reads the
    # developer's real config/chats.txt.
    config = load_config(make_env(), chats_file=tmp_path / "chats.txt")
    assert config.api_id == 123456
    assert config.api_hash == "fake_api_hash_value"
    assert config.session_path == Path("C:/secrets/referral.session")
    assert config.log_level == "INFO"
    assert config.chats == ()


def test_load_config_missing_required_raises():
    with pytest.raises(ConfigError):
        load_config({})
    with pytest.raises(ConfigError):
        load_config({"TG_API_ID": "123456"})


def test_api_id_must_be_integer():
    with pytest.raises(ConfigError):
        load_config(make_env(TG_API_ID="not-a-number"))


def test_api_id_must_be_positive():
    with pytest.raises(ConfigError):
        load_config(make_env(TG_API_ID="0"))


def test_optional_defaults_and_overrides():
    config = load_config(make_env(DB_PATH="C:/tmp/other.db", LOG_LEVEL="debug"))
    assert config.db_path == Path("C:/tmp/other.db")
    assert config.log_level == "DEBUG"


def test_classify_on_ingest_defaults_false(tmp_path):
    config = load_config(make_env(), chats_file=tmp_path / "chats.txt")
    assert config.classify_on_ingest is False


def test_classify_on_ingest_truthy_and_falsy(tmp_path):
    chats = tmp_path / "chats.txt"
    assert load_config(make_env(CLASSIFY_ON_INGEST="true"), chats_file=chats).classify_on_ingest is True
    assert load_config(make_env(CLASSIFY_ON_INGEST="ON"), chats_file=chats).classify_on_ingest is True
    assert load_config(make_env(CLASSIFY_ON_INGEST="0"), chats_file=chats).classify_on_ingest is False


def test_classify_on_ingest_invalid_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(make_env(CLASSIFY_ON_INGEST="maybe"), chats_file=tmp_path / "chats.txt")


def test_safe_repr_hides_api_hash():
    config = load_config(make_env(TG_API_HASH="SUPERSECRET"))
    text = config.safe_repr()
    assert "SUPERSECRET" not in text
    assert "***" in text


def test_parse_chats_file_ignores_blanks_and_comments(tmp_path):
    chats_file = tmp_path / "chats.txt"
    chats_file.write_text(
        "# a comment\n\n   -1001234567890   \n-1009876543210\n@example_public_group\n",
        encoding="utf-8",
    )
    config = load_config(make_env(), chats_file=chats_file)
    assert config.chats == ("-1001234567890", "-1009876543210", "@example_public_group")


def test_missing_chats_file_yields_empty(tmp_path):
    config = load_config(make_env(), chats_file=tmp_path / "missing.txt")
    assert config.chats == ()


def test_parse_chats_file_direct(tmp_path):
    chats_file = tmp_path / "chats.txt"
    chats_file.write_text("1\n2\n", encoding="utf-8")
    assert parse_chats_file(chats_file) == ("1", "2")
    assert parse_chats_file(tmp_path / "nope.txt") == ()


def test_llm_defaults_are_off_but_configured(tmp_path):
    config = load_config(make_env(), chats_file=tmp_path / "chats.txt")
    assert config.llm_enabled is False
    assert config.llm_provider == "deepseek"
    assert config.llm_model == "deepseek-flash"
    assert config.llm_api_key is None


def test_llm_values_can_be_overridden(tmp_path):
    config = load_config(
        make_env(
            LLM_ENABLED="true",
            LLM_MODEL="deepseek-chat",
            LLM_API_KEY="secret-key-value",
            LLM_MAX_RETRIES="0",
        ),
        chats_file=tmp_path / "chats.txt",
    )
    assert config.llm_enabled is True
    assert config.llm_model == "deepseek-chat"
    assert config.llm_api_key == "secret-key-value"
    assert config.llm_max_retries == 0


def test_llm_invalid_numbers_raise(tmp_path):
    chats = tmp_path / "chats.txt"
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_TIMEOUT="nope"), chats_file=chats)
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_MAX_RETRIES="-1"), chats_file=chats)


def test_safe_repr_hides_llm_key(tmp_path):
    config = load_config(
        make_env(LLM_API_KEY="SUPERSECRETLLMKEY"), chats_file=tmp_path / "chats.txt"
    )
    text = config.safe_repr()
    assert "SUPERSECRETLLMKEY" not in text
    assert "llm_model='deepseek-flash'" in text


def test_deepseek_api_key_loaded_and_not_exposed(tmp_path, caplog):
    secret = "synthetic-deepseek-key"
    config = load_config(
        make_env(LLM_ENABLED="true", DEEPSEEK_API_KEY=secret),
        chats_file=tmp_path / "chats.txt",
    )

    assert config.llm_enabled is True
    assert config.llm_provider == "deepseek"
    assert config.llm_api_key == secret
    assert secret not in config.safe_repr()
    assert secret not in repr(config)

    logger = logging.getLogger("unit.config")
    with caplog.at_level(logging.INFO):
        logger.info("config=%s", config.safe_repr())
    assert secret not in caplog.text


def test_process_environment_wins_over_temp_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "synthetic.env"
    env_file.write_text("DEEPSEEK_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "process-key")

    env = resolve_environment(env_file=str(env_file))

    assert env["DEEPSEEK_API_KEY"] == "process-key"


def test_llm_worker_defaults(tmp_path):
    config = load_config(make_env(), chats_file=tmp_path / "chats.txt")
    assert config.llm_criteria == ""
    assert config.llm_poll_interval == 5.0
    assert config.llm_batch_size == 25
    assert config.llm_max_attempts == 3


def test_llm_worker_settings_from_env(tmp_path):
    config = load_config(
        make_env(
            LLM_CRITERIA="курьер, доставка",
            LLM_POLL_INTERVAL="1.5",
            LLM_BATCH_SIZE="10",
            LLM_MAX_ATTEMPTS="5",
        ),
        chats_file=tmp_path / "chats.txt",
    )
    assert config.llm_criteria == "курьер, доставка"
    assert config.llm_poll_interval == 1.5
    assert config.llm_batch_size == 10
    assert config.llm_max_attempts == 5


def test_llm_worker_invalid_values_raise(tmp_path):
    chats = tmp_path / "chats.txt"
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_POLL_INTERVAL="0"), chats_file=chats)
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_POLL_INTERVAL="-1"), chats_file=chats)
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_POLL_INTERVAL="nope"), chats_file=chats)
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_BATCH_SIZE="0"), chats_file=chats)
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_MAX_ATTEMPTS="0"), chats_file=chats)
    with pytest.raises(ConfigError):
        load_config(make_env(LLM_BATCH_SIZE="many"), chats_file=chats)


def test_missing_worker_vars_keep_old_config(tmp_path):
    # An environment without any of the new variables still loads fine.
    env = {
        "TG_API_ID": "123456",
        "TG_API_HASH": "fake_api_hash_value",
        "TG_SESSION_PATH": "C:/secrets/referral.session",
    }
    config = load_config(env, chats_file=tmp_path / "chats.txt")
    assert config.llm_criteria == ""
    assert config.llm_poll_interval == 5.0
    assert config.llm_batch_size == 25
    assert config.llm_max_attempts == 3


def test_llm_api_request_budget_default_and_override(tmp_path):
    chats = tmp_path / "chats.txt"
    assert load_config(make_env(), chats_file=chats).llm_max_api_requests_per_day == 10000
    config = load_config(make_env(LLM_MAX_API_REQUESTS_PER_DAY="250"), chats_file=chats)
    assert config.llm_max_api_requests_per_day == 250


def test_llm_api_request_budget_invalid_raises(tmp_path):
    chats = tmp_path / "chats.txt"
    for bad in ("0", "-1", "many"):
        with pytest.raises(ConfigError):
            load_config(make_env(LLM_MAX_API_REQUESTS_PER_DAY=bad), chats_file=chats)


def test_llm_bootstrap_limit_default_and_override(tmp_path):
    chats = tmp_path / "chats.txt"
    assert load_config(make_env(), chats_file=chats).llm_bootstrap_limit == 200
    config = load_config(make_env(LLM_BOOTSTRAP_LIMIT="50"), chats_file=chats)
    assert config.llm_bootstrap_limit == 50


def test_llm_bootstrap_limit_invalid_raises(tmp_path):
    chats = tmp_path / "chats.txt"
    for bad in ("0", "-1", "not-a-number"):
        with pytest.raises(ConfigError):
            load_config(make_env(LLM_BOOTSTRAP_LIMIT=bad), chats_file=chats)


def test_llm_bootstrap_enabled_default_and_override(tmp_path):
    chats = tmp_path / "chats.txt"
    assert load_config(make_env(), chats_file=chats).llm_bootstrap_enabled is True
    config = load_config(
        make_env(LLM_BOOTSTRAP_ENABLED="false"), chats_file=chats
    )
    assert config.llm_bootstrap_enabled is False
    with pytest.raises(ConfigError):
        load_config(
            make_env(LLM_BOOTSTRAP_ENABLED="maybe"), chats_file=chats
        )


def test_alert_defaults_overrides_and_secret_repr(tmp_path):
    chats = tmp_path / "chats.txt"
    default = load_config(make_env(), chats_file=chats)
    assert default.alerts_enabled is False
    assert default.alert_bot_token is None
    assert default.alert_chat_id is None
    assert default.alert_digest_interval_hours == 12.0

    config = load_config(
        make_env(
            ALERTS_ENABLED="true",
            ALERT_BOT_TOKEN="BOT_SECRET_TOKEN",
            ALERT_CHAT_ID="123456",
            ALERT_DIGEST_INTERVAL_HOURS="6",
        ),
        chats_file=chats,
    )
    assert config.alerts_enabled is True
    assert config.alert_bot_token == "BOT_SECRET_TOKEN"
    assert config.alert_chat_id == 123456
    assert config.alert_digest_interval_hours == 6.0
    assert "BOT_SECRET_TOKEN" not in repr(config)
    assert "BOT_SECRET_TOKEN" not in config.safe_repr()
    assert "***" in config.safe_repr()


def test_load_alert_config_does_not_require_telegram_credentials():
    from referral_finder.config import load_alert_config

    settings = load_alert_config(
        {
            "ALERTS_ENABLED": "true",
            "ALERT_BOT_TOKEN": "BOT_SECRET_TOKEN",
            "ALERT_CHAT_ID": "-100123",
        }
    )
    assert settings.enabled is True
    assert settings.bot_token == "BOT_SECRET_TOKEN"
    assert settings.chat_id == -100123
    assert settings.digest_interval_hours == 12.0
    assert "BOT_SECRET_TOKEN" not in repr(settings)
    assert "BOT_SECRET_TOKEN" not in settings.safe_repr()


def test_alert_id_and_interval_validation():
    from referral_finder.config import load_alert_config

    with pytest.raises(ConfigError):
        load_alert_config({"ALERT_CHAT_ID": "not-a-number"})
    with pytest.raises(ConfigError):
        load_alert_config({"ALERT_DIGEST_INTERVAL_HOURS": "0"})


def test_enabled_alerts_require_bot_token_and_chat_id():
    from referral_finder.config import load_alert_config

    with pytest.raises(ConfigError, match="ALERT_BOT_TOKEN"):
        load_alert_config(
            {"ALERTS_ENABLED": "true", "ALERT_CHAT_ID": "-100123"}
        )
    with pytest.raises(ConfigError, match="ALERT_CHAT_ID"):
        load_alert_config(
            {"ALERTS_ENABLED": "true", "ALERT_BOT_TOKEN": "token"}
        )
    with pytest.raises(ConfigError, match="ALERT_BOT_TOKEN"):
        load_config(
            make_env(ALERTS_ENABLED="true", ALERT_CHAT_ID="-100123")
        )


def test_disabled_alerts_do_not_require_bot_credentials(tmp_path):
    config = load_config(
        make_env(ALERTS_ENABLED="false"), chats_file=tmp_path / "chats.txt"
    )
    assert config.alerts_enabled is False
    assert config.alert_bot_token is None
    assert config.alert_chat_id is None


def test_resolve_llm_max_api_requests_per_day_default_and_override():
    assert resolve_llm_max_api_requests_per_day({}) == 10000
    assert (
        resolve_llm_max_api_requests_per_day(
            {"LLM_MAX_API_REQUESTS_PER_DAY": "7"}
        )
        == 7
    )


def test_resolve_llm_max_api_requests_per_day_invalid_raises():
    for bad in ("0", "-1", "many"):
        with pytest.raises(ConfigError):
            resolve_llm_max_api_requests_per_day(
                {"LLM_MAX_API_REQUESTS_PER_DAY": bad}
            )


def test_resolve_environment_reads_explicit_temp_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "synthetic.env"
    env_file.write_text("LLM_MAX_API_REQUESTS_PER_DAY=3\n", encoding="utf-8")
    monkeypatch.delenv("LLM_MAX_API_REQUESTS_PER_DAY", raising=False)

    env = resolve_environment(env_file=str(env_file))

    assert env["LLM_MAX_API_REQUESTS_PER_DAY"] == "3"
    assert resolve_llm_max_api_requests_per_day(env) == 3


def test_default_env_file_is_project_root_not_current_directory(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    project_env = project / ".env"
    project_env.write_text(
        "REFERRAL_AUDIT_ENV_MARKER=from-project\n", encoding="utf-8"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ".env").write_text(
        "REFERRAL_AUDIT_ENV_MARKER=from-cwd\n", encoding="utf-8"
    )

    monkeypatch.delenv(ENV_FILE_OVERRIDE, raising=False)
    monkeypatch.delenv("REFERRAL_AUDIT_ENV_MARKER", raising=False)
    monkeypatch.setattr(config_module, "_PROJECT_ENV_FILE", project_env)
    monkeypatch.chdir(elsewhere)

    try:
        assert default_env_file() == project_env
        environment = resolve_environment()
        assert environment["REFERRAL_AUDIT_ENV_MARKER"] == "from-project"
    finally:
        os.environ.pop("REFERRAL_AUDIT_ENV_MARKER", None)


def test_env_file_override_is_honored_from_any_directory(tmp_path, monkeypatch):
    env_file = tmp_path / "custom.env"
    env_file.write_text(
        "REFERRAL_AUDIT_OVERRIDE_MARKER=custom\n", encoding="utf-8"
    )
    monkeypatch.setenv(ENV_FILE_OVERRIDE, str(env_file))
    monkeypatch.delenv("REFERRAL_AUDIT_OVERRIDE_MARKER", raising=False)

    try:
        assert default_env_file() == env_file
        environment = resolve_environment()
        assert environment["REFERRAL_AUDIT_OVERRIDE_MARKER"] == "custom"
    finally:
        os.environ.pop("REFERRAL_AUDIT_OVERRIDE_MARKER", None)
