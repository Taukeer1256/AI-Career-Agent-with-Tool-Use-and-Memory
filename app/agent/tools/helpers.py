"""Shared database resolution helpers used across agent tools."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Job
from app.db.models import Resume as ResumeORM
from app.schemas.resume import Resume


class ToolLookupError(ValueError):
    """Raised when a requested domain object (job or active resume) cannot be found."""


async def resolve_job(db: AsyncSession, job_identifier: str) -> Job:
    """Resolve a Job row by UUID or external_id string."""
    cleaned = job_identifier.strip()
    try:
        job_uuid = uuid.UUID(cleaned)
    except ValueError:
        job_uuid = None

    if job_uuid is not None:
        job = (await db.execute(select(Job).where(Job.id == job_uuid))).scalar_one_or_none()
        if job is not None:
            return job

    job = (await db.execute(select(Job).where(Job.external_id == cleaned))).scalar_one_or_none()
    if job is None:
        raise ToolLookupError(
            f"Job '{job_identifier}' was not found. Use search_jobs to find valid job IDs."
        )
    return job


async def resolve_resume(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    explicit_resume: Resume | None,
) -> Resume:
    """Return the explicitly supplied Resume or fall back to the user's active parsed resume."""
    if explicit_resume is not None:
        return explicit_resume

    stmt = (
        select(ResumeORM)
        .where(
            ResumeORM.user_id == user_id,
            ResumeORM.is_active.is_(True),
            ResumeORM.parsed_data.is_not(None),
        )
        .order_by(ResumeORM.created_at.desc())
        .limit(1)
    )
    row = (await db.execute(stmt)).scalar_one_or_none()
    if row is None or row.parsed_data is None:
        raise ToolLookupError(
            "No parsed resume provided and no active uploaded resume found. "
            "Upload a resume via POST /resume or call parse_resume first."
        )
    return Resume.model_validate(row.parsed_data)
