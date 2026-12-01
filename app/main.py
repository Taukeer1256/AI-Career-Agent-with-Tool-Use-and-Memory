"""FastAPI application factory, middleware, error handlers, and lifespan configuration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.applications import router as applications_router
from app.api.chat import router as chat_router
from app.api.errors import register_exception_handlers
from app.api.health import router as health_router
from app.api.memory import router as memory_router
from app.api.resume import router as resume_router
from app.config import Settings, get_settings
from app.db.session import build_async_engine, build_session_maker
from app.logging_config import configure_logging
from app.middleware import RequestContextMiddleware
from app.rate_limit import SlidingWindowRateLimiter


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        engine = build_async_engine(
            resolved_settings.database_url,
            echo=resolved_settings.db_echo,
        )
        fastapi_app.state.settings = resolved_settings
        fastapi_app.state.engine = engine
        fastapi_app.state.session_maker = build_session_maker(engine)
        fastapi_app.state.rate_limiter = SlidingWindowRateLimiter(
            requests_per_minute=resolved_settings.rate_limit_requests_per_minute
        )
        try:
            yield
        finally:
            await engine.dispose()

    fastapi_app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    fastapi_app.state.rate_limiter = SlidingWindowRateLimiter(
        requests_per_minute=resolved_settings.rate_limit_requests_per_minute
    )
    fastapi_app.dependency_overrides[get_settings] = lambda: resolved_settings
    fastapi_app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(fastapi_app)

    fastapi_app.include_router(health_router)
    fastapi_app.include_router(chat_router)
    fastapi_app.include_router(resume_router)
    fastapi_app.include_router(applications_router)
    fastapi_app.include_router(memory_router)
    return fastapi_app


app = create_app()
