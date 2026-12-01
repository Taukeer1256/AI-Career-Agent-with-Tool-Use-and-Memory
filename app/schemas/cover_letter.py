"""Pydantic v2 schemas for draft_cover_letter and grounding verification."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.resume import Resume

CoverLetterTone = Literal["professional", "enthusiastic", "concise", "technical", "formal"]


class DraftCoverLetterInput(BaseModel):
    """Input schema for the draft_cover_letter tool."""

    model_config = ConfigDict(extra="forbid")

    resume: Resume | None = Field(
        default=None,
        description=(
            "Candidate structured Resume. Omit to automatically use the user's active resume."
        ),
    )
    job_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Target job UUID or external_id from search_jobs.",
    )
    tone: CoverLetterTone = Field(
        default="professional",
        description="Tone: professional, enthusiastic, concise, technical, or formal.",
    )


class ClaimGroundingIssue(BaseModel):
    """Represents a single ungrounded or suspicious claim flagged by the post-check."""

    claim: str
    reason: str
    category: Literal["skill", "organization", "metric", "claim"]


class CoverLetter(BaseModel):
    """Structured cover letter draft paired with factual grounding verification."""

    job_id: uuid.UUID
    job_title: str
    company: str
    tone: str
    subject: str
    body: str
    grounded_facts_used: list[str] = Field(default_factory=list)
    is_grounded: bool
    ungrounded_claims: list[ClaimGroundingIssue] = Field(default_factory=list)
    grounding_summary: str
