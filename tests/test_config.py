"""Tests for application configuration via pydantic-settings."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults load cleanly without hardcoded secrets."""
    for key in ("ANTHROPIC_API_KEY", "API_KEY", "DATABASE_URL", "LOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.app_name == "ai-career-agent"
    assert settings.app_env == "development"
    assert settings.anthropic_api_key is None
    assert settings.api_key is None
    assert settings.agent_max_steps == 6
    assert settings.log_level == "INFO"


def test_settings_env_override_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment overrides apply and SecretStr values are masked in repr."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret-value")
    monkeypatch.setenv("API_KEY", "my-secret-api-key")
    monkeypatch.setenv("AGENT_MAX_STEPS", "8")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = Settings(_env_file=None)
    assert settings.agent_max_steps == 8
    assert settings.log_level == "DEBUG"
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-ant-super-secret-value"
    assert "sk-ant-super-secret-value" not in repr(settings)
    assert "my-secret-api-key" not in repr(settings)


def test_invalid_log_level_rejected() -> None:
    """Invalid log levels fail validation cleanly."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="VERBOSE")
