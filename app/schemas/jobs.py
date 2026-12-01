"""Pydantic v2 schemas for job search and skill gap analysis tools."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.resume import Resume


class JobSchema(BaseModel):
    """Structured job posting returned by search_jobs."""

    id: uuid.UUID
    external_id: str | None = None
    title: str
    company: str
    location: str
    is_remote: bool
    job_type: str
    experience_level: str | None = None
    salary_min: int | None = None
    salary_max: int | None = None
    currency: str | None = "INR"
    description: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    apply_url: str | None = None
    posted_at: datetime | None = None
    relevance_score: float = Field(
        default=0.0,
        description="Search relevance score assigned by the active JobSearchBackend.",
    )


class SearchJobsInput(BaseModel):
    """Input schema for the search_jobs tool."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Role title, skill, or topic to search for (e.g. 'ML internship PyTorch').",
    )
    location: str | None = Field(
        default=None,
        max_length=120,
        description="Optional city or region filter (e.g. 'Bangalore', 'Remote', 'Hyderabad').",
    )
    remote: bool | None = Field(
        default=None,
        description="Optional filter: true for remote positions, false for onsite/hybrid.",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of matching jobs to return (1-50).",
    )


class SearchJobsOutput(BaseModel):
    """Output schema for the search_jobs tool."""

    jobs: list[JobSchema] = Field(default_factory=list)
    total_returned: int
    backend: str


class SkillGapInput(BaseModel):
    """Input schema for the skill_gap tool."""

    model_config = ConfigDict(extra="forbid")

    resume: Resume | None = Field(
        default=None,
        description=(
            "Structured Resume object to evaluate. Omit to use the user's active uploaded resume."
        ),
    )
    job_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Target job UUID or external_id (e.g. 'job-001') from search_jobs.",
    )


class SkillGap(BaseModel):
    """Structured skill gap evaluation between a resume and a target job."""

    job_id: uuid.UUID
    job_title: str
    company: str
    matched: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    priority_to_learn: list[str] = Field(default_factory=list)
    estimated_fit_score: int = Field(..., ge=0, le=100)
    summary: str
