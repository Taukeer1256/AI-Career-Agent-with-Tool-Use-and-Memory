"""Pydantic schemas for health check responses."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Structured response returned by GET /health."""

    status: Literal["ok", "degraded"]
    database: Literal["connected", "unavailable"]
    version: str
    environment: str
    timestamp: datetime
