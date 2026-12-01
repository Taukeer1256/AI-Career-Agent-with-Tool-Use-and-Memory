"""Pydantic v2 schemas for structured resume parsing and /resume API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EducationItem(BaseModel):
    """Structured education entry extracted from a resume."""

    institution: str = Field(..., min_length=1, description="School, college, or university name.")
    degree: str | None = Field(default=None, description="Degree name, e.g. B.Tech, B.S., M.S.")
    field_of_study: str | None = Field(
        default=None, description="Major or specialization, e.g. Computer Science."
    )
    dates: str | None = Field(default=None, description="Attendance or graduation dates.")
    gpa: str | None = Field(default=None, description="GPA or percentage if listed.")


class ExperienceItem(BaseModel):
    """Structured work or internship experience entry extracted from a resume."""

    company: str = Field(..., min_length=1, description="Organization or company name.")
    role: str = Field(..., min_length=1, description="Job or internship title.")
    dates: str | None = Field(default=None, description="Employment duration.")
    bullets: list[str] = Field(
        default_factory=list,
        description="Achievement and responsibility bullet points from the resume.",
    )


class ProjectItem(BaseModel):
    """Structured technical or academic project entry extracted from a resume."""

    name: str = Field(..., min_length=1, description="Project title.")
    description: str | None = Field(default=None, description="Concise project overview.")
    technologies: list[str] = Field(
        default_factory=list,
        description="Languages, frameworks, and tools used in the project.",
    )
    bullets: list[str] = Field(
        default_factory=list,
        description="Key implementation details or outcomes.",
    )
    url: str | None = Field(default=None, description="Repository or demo URL if present.")


class Resume(BaseModel):
    """Canonical structured resume schema produced by parse_resume."""

    name: str | None = Field(default=None, description="Candidate full name.")
    email: str | None = Field(default=None, description="Candidate email address.")
    education: list[EducationItem] = Field(
        default_factory=list,
        description="Academic background entries.",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Technical and domain skills explicitly mentioned in the resume.",
    )
    experience: list[ExperienceItem] = Field(
        default_factory=list,
        description="Work, research, or internship experiences.",
    )
    projects: list[ProjectItem] = Field(
        default_factory=list,
        description="Personal, open-source, or academic projects.",
    )

    @field_validator("skills")
    @classmethod
    def _clean_skills(cls, value: list[str]) -> list[str]:
        """Strip whitespace and deduplicate skills case-insensitively while preserving order."""
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in value:
            skill = item.strip()
            if not skill:
                continue
            key = skill.casefold()
            if key not in seen:
                seen.add(key)
                cleaned.append(skill)
        return cleaned


class ParseResumeInput(BaseModel):
    """Input schema for the parse_resume agent tool."""

    model_config = ConfigDict(extra="forbid")

    resume_text: str = Field(
        ...,
        min_length=20,
        max_length=50000,
        description="Raw resume text to parse into structured sections.",
    )


class ResumeTextRequest(BaseModel):
    """Optional JSON body accepted by POST /resume for raw text uploads."""

    resume_text: str = Field(..., min_length=20, max_length=50000)
    filename: str | None = Field(default="pasted_resume.txt", max_length=255)


class ResumeUploadResponse(BaseModel):
    """Response returned by POST /resume and GET /resume."""

    resume_id: uuid.UUID
    filename: str | None
    content_type: str | None
    parsed: Resume
    raw_text_length: int
    is_active: bool
    created_at: datetime
