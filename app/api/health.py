"""Health check route."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.session import check_db_health, get_db
from app.schemas.health import HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service and database health check",
)
async def health_check(
    response: Response,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Verify the API service and database connection are responsive."""
    db_ok = False
    try:
        db_ok = await check_db_health(db)
    except Exception as exc:
        logger.warning("Database health check failed: %s", type(exc).__name__)

    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            database="unavailable",
            version=settings.app_version,
            environment=settings.app_env,
            timestamp=datetime.now(UTC),
        )

    return HealthResponse(
        status="ok",
        database="connected",
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(UTC),
    )
