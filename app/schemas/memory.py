"""Pydantic v2 schemas for long-term user profile facts, summaries, and /memory API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class UserProfileMemory(BaseModel):
    """Structured long-term user profile facts and job-search preferences."""

    target_roles: list[str] = Field(
        default_factory=list,
        description="Desired roles or internships, e.g. 'ML Intern', 'Backend Engineer'.",
    )
    preferred_locations: list[str] = Field(
        default_factory=list,
        description="Preferred cities or regions, e.g. 'Bangalore', 'Remote'.",
    )
    remote_preference: Literal["remote", "onsite", "hybrid", "any"] | None = Field(
        default=None,
        description="Work mode preference if stated.",
    )
    salary_expectation: str | None = Field(
        default=None,
        description="Target compensation or stipend expectation if stated.",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Skills the candidate mentioned or confirmed across sessions.",
    )
    experience_level: str | None = Field(
        default=None,
        description="Career stage such as student, intern, new_grad, or junior.",
    )
    other_preferences: list[str] = Field(
        default_factory=list,
        description="Other durable job preferences (company stage, domain, timeline).",
    )

    @field_validator("target_roles", "preferred_locations", "skills", "other_preferences")
    @classmethod
    def _clean_list_fields(cls, value: list[str]) -> list[str]:
        return _dedupe_preserve_order(value)

    def is_empty(self) -> bool:
        """Return True when no profile facts or preferences are populated."""
        return not (
            self.target_roles
            or self.preferred_locations
            or self.remote_preference
            or self.salary_expectation
            or self.skills
            or self.experience_level
            or self.other_preferences
        )


def merge_user_profiles(
    existing: UserProfileMemory | None,
    incoming: UserProfileMemory,
) -> UserProfileMemory:
    """Merge newly extracted profile facts into an existing profile without losing prior items."""
    if existing is None:
        return incoming

    return UserProfileMemory(
        target_roles=_dedupe_preserve_order([*existing.target_roles, *incoming.target_roles]),
        preferred_locations=_dedupe_preserve_order(
            [*existing.preferred_locations, *incoming.preferred_locations]
        ),
        remote_preference=incoming.remote_preference or existing.remote_preference,
        salary_expectation=incoming.salary_expectation or existing.salary_expectation,
        skills=_dedupe_preserve_order([*existing.skills, *incoming.skills]),
        experience_level=incoming.experience_level or existing.experience_level,
        other_preferences=_dedupe_preserve_order(
            [*existing.other_preferences, *incoming.other_preferences]
        ),
    )


class MemoryViewResponse(BaseModel):
    """Response returned by GET /memory."""

    user_id: uuid.UUID
    external_id: str
    profile: UserProfileMemory | None = None
    profile_version: int | None = None
    profile_updated_at: datetime | None = None
    rolling_summary: str | None = None
    summary_version: int | None = None
    summary_updated_at: datetime | None = None


class MemoryDeleteResponse(BaseModel):
    """Response returned by DELETE /memory."""

    deleted_count: int
    message: str


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned
