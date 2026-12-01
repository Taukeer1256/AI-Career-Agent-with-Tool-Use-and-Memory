"""FastAPI dependencies for v1 authentication, user resolution, LLM, and tools."""

from __future__ import annotations

import secrets

from fastapi import Depends, Header, HTTPException, status
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.registry import ToolRegistry, build_default_registry
from app.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_db
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMProvider, LLMProviderError


async def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Validate X-API-Key header when API_KEY is configured."""
    if settings.api_key is None:
        return
    expected = (
        settings.api_key.get_secret_value()
        if isinstance(settings.api_key, SecretStr)
        else str(settings.api_key)
    )
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


async def get_current_user(
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Resolve or lazily provision the user record identified by X-User-Id."""
    external_id = (x_user_id or "default-user").strip()
    if not external_id or len(external_id) > 128:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-User-Id must be between 1 and 128 characters.",
        )

    existing = (
        await db.execute(select(User).where(User.external_id == external_id))
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    user = User(external_id=external_id)
    try:
        async with db.begin_nested():
            db.add(user)
            await db.flush()
    except IntegrityError:
        existing = (
            await db.execute(select(User).where(User.external_id == external_id))
        ).scalar_one()
        return existing

    await db.commit()
    await db.refresh(user)
    return user


def get_llm_provider(settings: Settings = Depends(get_settings)) -> LLMProvider:
    """Instantiate the configured LLMProvider implementation."""
    if settings.anthropic_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ANTHROPIC_API_KEY is not configured.",
        )
    try:
        return AnthropicProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.anthropic_model,
            default_max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def get_tool_registry() -> ToolRegistry:
    """Return the active ToolRegistry instance."""
    return build_default_registry()
