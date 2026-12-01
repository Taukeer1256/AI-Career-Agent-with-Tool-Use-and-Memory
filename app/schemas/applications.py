"""Pydantic v2 schemas for application tracking tools and GET /applications."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import ApplicationStatus


class SaveApplicationInput(BaseModel):
    """Input schema for idempotent save_application tool."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Target job UUID or external_id from search_jobs.",
    )
    status: ApplicationStatus = Field(
        default=ApplicationStatus.SAVED,
        description="Application status: saved, applied, interview, offer, or rejected.",
    )
    notes: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional candidate notes for this application.",
    )
    cover_letter: str | None = Field(
        default=None,
        max_length=20000,
        description="Optional cover letter draft text to attach.",
    )


class ListApplicationsInput(BaseModel):
    """Input schema for list_applications tool."""

    model_config = ConfigDict(extra="forbid")

    status: ApplicationStatus | None = Field(
        default=None,
        description="Optional status filter (saved, applied, interview, offer, rejected).",
    )


class UpdateApplicationInput(BaseModel):
    """Input schema for update_application tool."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID = Field(
        ...,
        description="Application UUID returned by save_application or list_applications.",
    )
    status: ApplicationStatus = Field(
        ...,
        description="Updated status: saved, applied, interview, offer, or rejected.",
    )
    notes: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional updated notes.",
    )


class ApplicationItem(BaseModel):
    """Structured job application record returned by tools and GET /applications."""

    id: uuid.UUID
    job_id: uuid.UUID
    job_external_id: str | None = None
    job_title: str
    company: str
    location: str
    status: ApplicationStatus
    notes: str | None = None
    has_cover_letter: bool = False
    applied_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    created: bool | None = Field(
        default=None,
        description="True when inserted by save_application; False when idempotently updated.",
    )


class ListApplicationsOutput(BaseModel):
    """Response model for list_applications tool and GET /applications."""

    applications: list[ApplicationItem] = Field(default_factory=list)
    total: int
