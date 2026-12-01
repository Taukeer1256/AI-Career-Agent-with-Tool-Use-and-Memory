"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings via environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "ai-career-agent"
    app_env: Literal["development", "test", "production"] = "development"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/career_agent",
        description="Async SQLAlchemy database connection URL.",
    )
    db_echo: bool = False

    # LLM Provider
    anthropic_api_key: SecretStr | None = Field(default=None)
    anthropic_model: str = "claude-sonnet-4-20250514"
    llm_timeout_seconds: float = Field(default=45.0, gt=0.0)
    llm_max_tokens: int = Field(default=2048, ge=1)

    # API Auth
    api_key: SecretStr | None = Field(default=None)

    # Agent Reliability & Memory
    agent_max_steps: int = Field(default=6, ge=1, le=20)
    agent_tool_timeout_seconds: float = Field(default=15.0, gt=0.0)
    agent_max_validation_retries: int = Field(default=2, ge=0, le=5)
    short_term_history_limit: int = Field(default=20, ge=1, le=200)
    memory_summary_token_threshold: int = Field(default=6000, ge=100)
    rate_limit_requests_per_minute: int = Field(default=30, ge=1)

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in valid:
            raise ValueError(f"log_level must be one of {sorted(valid)}")
        return normalized


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
