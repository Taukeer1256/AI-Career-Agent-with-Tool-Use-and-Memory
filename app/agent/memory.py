"""Long-term user memory extraction, rolling session summaries, and Postgres persistence."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Memory, MemoryType, Message, Session, User, utc_now
from app.llm.base import LLMMessage, LLMProvider, LLMProviderError, ToolDefinition
from app.schemas.memory import UserProfileMemory, merge_user_profiles

logger = logging.getLogger(__name__)

_PROFILE_TOOL_NAME = "submit_user_profile"
_SUMMARY_TOOL_NAME = "submit_session_summary"

_PROFILE_SYSTEM_PROMPT = """You extract durable user career preferences from conversation turns.

Rules:
- Call `submit_user_profile` with ONLY facts explicitly stated by the user.
- Extract target roles, preferred locations, remote preference, salary expectations,
  skills mentioned by the user, experience level, and other durable preferences.
- Leave fields empty or null if the user has not stated them."""

_SUMMARY_SYSTEM_PROMPT = """You maintain a concise rolling summary of a job-seeker's sessions.

Rules:
- Call `submit_session_summary` with a crisp, factual 3-6 sentence summary.
- Include the user's career goal, jobs explored or saved, skill gaps identified,
  cover letters drafted, and concrete next steps.
- Preserve important facts from the previous summary while incorporating new turns."""


class _SummaryPayload(BaseModel):
    """Forced structured output schema for rolling conversation summaries."""

    summary: str = Field(..., min_length=10, max_length=2500)


@dataclass(slots=True)
class LoadedUserMemory:
    """Latest long-term profile and rolling summary loaded for a user."""

    profile: dict[str, Any] | None
    profile_row: Memory | None
    summary: str | None
    summary_row: Memory | None


async def load_user_memory(db: AsyncSession, user_id: uuid.UUID) -> LoadedUserMemory:
    """Load the user's latest profile facts JSON and rolling conversation summary."""
    profile_row = (
        await db.execute(
            select(Memory)
            .where(Memory.user_id == user_id, Memory.memory_type == MemoryType.PROFILE.value)
            .order_by(Memory.updated_at.desc(), Memory.version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    summary_row = (
        await db.execute(
            select(Memory)
            .where(Memory.user_id == user_id, Memory.memory_type == MemoryType.SUMMARY.value)
            .order_by(Memory.updated_at.desc(), Memory.version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    return LoadedUserMemory(
        profile=profile_row.structured_data if profile_row else None,
        profile_row=profile_row,
        summary=summary_row.content_text if summary_row else None,
        summary_row=summary_row,
    )


async def delete_user_memory(db: AsyncSession, user_id: uuid.UUID) -> int:
    """Delete all long-term memories for a user and clear session summaries."""
    res = await db.execute(delete(Memory).where(Memory.user_id == user_id))
    await db.execute(update(Session).where(Session.user_id == user_id).values(summary=None))
    await db.commit()
    return int(res.rowcount or 0)


class MemoryService:
    """Extracts structured user profile facts and regenerates rolling session summaries."""

    async def update_after_turn(
        self,
        *,
        db: AsyncSession,
        user: User,
        session_id: uuid.UUID,
        llm: LLMProvider,
        settings: Settings,
    ) -> None:
        """Update long-term profile facts and regenerate rolling summary if threshold reached."""
        session = (
            await db.execute(
                select(Session).where(Session.id == session_id, Session.user_id == user.id)
            )
        ).scalar_one_or_none()
        if session is None:
            return

        turns = list(
            (
                await db.execute(
                    select(Message)
                    .where(Message.session_id == session.id)
                    .order_by(Message.sequence.asc())
                )
            )
            .scalars()
            .all()
        )
        transcript = _format_text_transcript(turns[-settings.short_term_history_limit :])
        if not transcript:
            return

        loaded = await load_user_memory(db, user.id)
        existing_profile = (
            UserProfileMemory.model_validate(loaded.profile) if loaded.profile else None
        )

        extracted = await self._extract_profile_facts(
            llm=llm,
            existing_profile=existing_profile,
            transcript=transcript,
        )
        if extracted is not None and not extracted.is_empty():
            merged = merge_user_profiles(existing_profile, extracted)
            await self._upsert_profile_memory(
                db=db,
                user_id=user.id,
                session_id=session.id,
                existing_row=loaded.profile_row,
                profile=merged,
            )

        if self._should_regenerate_summary(
            session=session,
            summary_row=loaded.summary_row,
            threshold=settings.memory_summary_token_threshold,
        ):
            new_summary = await self._generate_rolling_summary(
                llm=llm,
                previous_summary=loaded.summary,
                transcript=transcript,
            )
            if new_summary:
                await self._upsert_summary_memory(
                    db=db,
                    user_id=user.id,
                    session=session,
                    existing_row=loaded.summary_row,
                    summary_text=new_summary,
                )

        await db.commit()

    def _should_regenerate_summary(
        self,
        *,
        session: Session,
        summary_row: Memory | None,
        threshold: int,
    ) -> bool:
        """Determine whether session token usage warrants generating/updating the summary."""
        if session.total_tokens < threshold:
            return False
        if summary_row is None or not summary_row.structured_data:
            return True
        if str(summary_row.session_id or "") != str(session.id):
            return True
        last_tokens = int(summary_row.structured_data.get("summarized_at_tokens", 0) or 0)
        return (session.total_tokens - last_tokens) >= threshold

    async def _extract_profile_facts(
        self,
        *,
        llm: LLMProvider,
        existing_profile: UserProfileMemory | None,
        transcript: str,
    ) -> UserProfileMemory | None:
        """Use forced structured tool output to extract profile facts safely."""
        schema = UserProfileMemory.model_json_schema()
        schema.pop("title", None)
        tool_def = ToolDefinition(
            name=_PROFILE_TOOL_NAME,
            description="Submit extracted user profile facts and career preferences.",
            input_schema=schema,
        )
        existing_json = (
            json.dumps(existing_profile.model_dump(mode="json"), indent=2)
            if existing_profile
            else "{}"
        )
        prompt = (
            f"Existing profile:\n{existing_json}\n\n"
            f"Recent conversation turns:\n{transcript}\n\n"
            "Extract any user career facts or preferences stated."
        )
        try:
            response = await llm.generate(
                system=_PROFILE_SYSTEM_PROMPT,
                messages=[LLMMessage(role="user", content=prompt)],
                tools=[tool_def],
                tool_choice={"type": "tool", "name": _PROFILE_TOOL_NAME},
                temperature=0.0,
            )
        except LLMProviderError as exc:
            logger.warning("Profile extraction LLM call failed: %s", exc)
            return None

        tool_call = next(
            (tc for tc in response.tool_calls if tc.name == _PROFILE_TOOL_NAME),
            None,
        )
        if tool_call is None:
            return None

        try:
            return UserProfileMemory.model_validate(tool_call.input)
        except ValidationError as exc:
            logger.warning("Profile extraction failed Pydantic validation: %s", exc)
            return None

    async def _generate_rolling_summary(
        self,
        *,
        llm: LLMProvider,
        previous_summary: str | None,
        transcript: str,
    ) -> str | None:
        """Generate an updated rolling conversation summary."""
        schema = _SummaryPayload.model_json_schema()
        schema.pop("title", None)
        tool_def = ToolDefinition(
            name=_SUMMARY_TOOL_NAME,
            description="Submit the updated rolling summary of the user's career conversation.",
            input_schema=schema,
        )
        prompt = (
            f"Previous rolling summary:\n{previous_summary or 'None'}\n\n"
            f"Recent session conversation:\n{transcript}\n\n"
            "Produce an updated rolling summary."
        )
        try:
            response = await llm.generate(
                system=_SUMMARY_SYSTEM_PROMPT,
                messages=[LLMMessage(role="user", content=prompt)],
                tools=[tool_def],
                tool_choice={"type": "tool", "name": _SUMMARY_TOOL_NAME},
                temperature=0.1,
            )
        except LLMProviderError as exc:
            logger.warning("Rolling summary LLM call failed: %s", exc)
            return None

        tool_call = next(
            (tc for tc in response.tool_calls if tc.name == _SUMMARY_TOOL_NAME),
            None,
        )
        if tool_call is not None:
            try:
                return _SummaryPayload.model_validate(tool_call.input).summary.strip()
            except ValidationError as exc:
                logger.warning("Rolling summary failed validation: %s", exc)
                return None
        return None

    async def _upsert_profile_memory(
        self,
        *,
        db: AsyncSession,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        existing_row: Memory | None,
        profile: UserProfileMemory,
    ) -> None:
        """Create or update the user's long-term profile Memory row."""
        payload = profile.model_dump(mode="json")
        if existing_row is None:
            db.add(
                Memory(
                    user_id=user_id,
                    session_id=session_id,
                    memory_type=MemoryType.PROFILE.value,
                    structured_data=payload,
                    version=1,
                )
            )
        else:
            if existing_row.structured_data == payload:
                return
            existing_row.session_id = session_id
            existing_row.structured_data = payload
            existing_row.version += 1
            existing_row.updated_at = utc_now()
        await db.flush()

    async def _upsert_summary_memory(
        self,
        *,
        db: AsyncSession,
        user_id: uuid.UUID,
        session: Session,
        existing_row: Memory | None,
        summary_text: str,
    ) -> None:
        """Create or update the user's rolling summary Memory row and Session.summary."""
        meta = {"summarized_at_tokens": session.total_tokens}
        if existing_row is None:
            db.add(
                Memory(
                    user_id=user_id,
                    session_id=session.id,
                    memory_type=MemoryType.SUMMARY.value,
                    content_text=summary_text,
                    structured_data=meta,
                    version=1,
                )
            )
        else:
            existing_row.session_id = session.id
            existing_row.content_text = summary_text
            existing_row.structured_data = meta
            existing_row.version += 1
            existing_row.updated_at = utc_now()
        session.summary = summary_text
        session.updated_at = utc_now()
        await db.flush()


def _format_text_transcript(messages: list[Message]) -> str:
    """Extract human-readable user and assistant text turns for memory summarization."""
    lines: list[str] = []
    for msg in messages:
        text = (msg.content or "").strip()
        if not text:
            continue
        speaker = "Assistant" if msg.role == "assistant" else "User"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)
