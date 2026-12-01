"""Tests for short-term history, long-term memory extraction, summaries, and /memory API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import _sanitize_history_window
from app.agent.memory import MemoryService, load_user_memory
from app.agent.tools.registry import ToolRegistry
from app.api.deps import get_llm_provider, get_tool_registry
from app.config import Settings
from app.db.models import Memory, MemoryType, Message, Session, User
from app.db.session import get_db
from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
)
from app.main import create_app
from app.schemas.memory import UserProfileMemory, merge_user_profiles


class MemoryAwareMockLLM(LLMProvider):
    """Mock LLM responding appropriately to chat turns, profile extraction, and summarization."""

    def __init__(self, *, tokens_per_chat: tuple[int, int] = (60, 40)) -> None:
        self.tokens_per_chat = tokens_per_chat
        self.chat_systems: list[str] = []
        self.summary_calls: int = 0
        self.profile_calls: int = 0
        self.raise_on_memory: bool = False

    @property
    def model_name(self) -> str:
        return "mock-claude-memory"

    async def generate(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        tool_choice: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        forced_name = tool_choice.get("name") if tool_choice else None
        if forced_name == "submit_user_profile":
            self.profile_calls += 1
            if self.raise_on_memory:
                raise LLMProviderError("Transient outage")
            last_text = str(messages[-1].content)
            roles = ["ML Intern"] if "ml" in last_text.lower() else []
            locs = ["Bangalore"] if "bangalore" in last_text.lower() else []
            skills = ["PyTorch"] if "pytorch" in last_text.lower() else []
            salary = "50,000 INR/month" if "50k" in last_text.lower() else None
            payload = {
                "target_roles": roles,
                "preferred_locations": locs,
                "skills": skills,
                "salary_expectation": salary,
                "experience_level": "student",
            }
            return LLMResponse(
                tool_calls=[ToolUseBlock(id="tu_prof", name="submit_user_profile", input=payload)],
                raw_content_blocks=[
                    {
                        "type": "tool_use",
                        "id": "tu_prof",
                        "name": "submit_user_profile",
                        "input": payload,
                    }
                ],
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=20, output_tokens=20),
            )

        if forced_name == "submit_session_summary":
            self.summary_calls += 1
            if self.raise_on_memory:
                raise LLMProviderError("Transient outage")
            summary = (
                f"Rolling summary v{self.summary_calls}: Candidate seeks ML Intern in Bangalore."
            )
            return LLMResponse(
                tool_calls=[
                    ToolUseBlock(
                        id="tu_sum",
                        name="submit_session_summary",
                        input={"summary": summary},
                    )
                ],
                raw_content_blocks=[
                    {
                        "type": "tool_use",
                        "id": "tu_sum",
                        "name": "submit_session_summary",
                        "input": {"summary": summary},
                    }
                ],
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=20, output_tokens=20),
            )

        self.chat_systems.append(system)
        reply = "I've noted your ML internship goal in Bangalore!"
        return LLMResponse(
            text=reply,
            raw_content_blocks=[{"type": "text", "text": reply}],
            stop_reason="end_turn",
            usage=TokenUsage(
                input_tokens=self.tokens_per_chat[0],
                output_tokens=self.tokens_per_chat[1],
            ),
            model="mock-claude-memory",
        )


def test_sanitize_history_window_drops_orphan_tool_results() -> None:
    """History window never starts with an unpaired tool_result or assistant turn."""
    msgs = [
        Message(sequence=1, role="assistant", content=None, content_blocks=[{"type": "tool_use"}]),
        Message(
            sequence=2,
            role="user",
            content=None,
            content_blocks=[{"type": "tool_result", "tool_use_id": "1", "content": "{}"}],
        ),
        Message(sequence=3, role="assistant", content="Done."),
        Message(
            sequence=4, role="user", content="Next question", content_blocks=[{"type": "text"}]
        ),
        Message(sequence=5, role="assistant", content="Next answer"),
    ]
    cleaned = _sanitize_history_window(msgs)
    assert [m.sequence for m in cleaned] == [4, 5]


def test_merge_user_profiles_unions_lists_and_updates_scalars() -> None:
    """Profile merge preserves prior list items case-insensitively and updates scalars."""
    existing = UserProfileMemory(
        target_roles=["ML Intern"],
        preferred_locations=["Bangalore"],
        skills=["Python"],
        salary_expectation="40,000 INR",
    )
    incoming = UserProfileMemory(
        target_roles=["ml intern", "AI Engineer"],
        preferred_locations=["Remote"],
        skills=["PyTorch", "python"],
        remote_preference="remote",
    )
    merged = merge_user_profiles(existing, incoming)
    assert merged.target_roles == ["ML Intern", "AI Engineer"]
    assert merged.preferred_locations == ["Bangalore", "Remote"]
    assert merged.skills == ["Python", "PyTorch"]
    assert merged.salary_expectation == "40,000 INR"
    assert merged.remote_preference == "remote"


async def test_memory_service_threshold_regeneration_and_error_resilience(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """MemoryService extracts profile and triggers rolling summary only past token threshold."""
    threshold_settings = test_settings.model_copy(update={"memory_summary_token_threshold": 500})
    user = User(external_id="mem-svc-user")
    db_session.add(user)
    await db_session.flush()

    session = Session(user_id=user.id, title="Goal", total_tokens=300)
    db_session.add(session)
    await db_session.flush()
    db_session.add_all(
        [
            Message(
                session_id=session.id,
                sequence=1,
                role="user",
                content="I want an ML role in Bangalore using PyTorch.",
            ),
            Message(session_id=session.id, sequence=2, role="assistant", content="Great goal!"),
        ]
    )
    await db_session.commit()

    llm = MemoryAwareMockLLM()
    svc = MemoryService()

    # Below 500 tokens -> profile saved, summary NOT generated yet
    await svc.update_after_turn(
        db=db_session, user=user, session_id=session.id, llm=llm, settings=threshold_settings
    )
    loaded = await load_user_memory(db_session, user.id)
    assert loaded.profile is not None
    assert loaded.profile["target_roles"] == ["ML Intern"]
    assert loaded.summary is None
    assert llm.summary_calls == 0

    # Cross 500 tokens -> summary generated (version 1)
    session.total_tokens = 550
    await db_session.commit()
    await svc.update_after_turn(
        db=db_session, user=user, session_id=session.id, llm=llm, settings=threshold_settings
    )
    loaded = await load_user_memory(db_session, user.id)
    assert loaded.summary is not None
    assert "v1" in loaded.summary
    assert loaded.summary_row is not None and loaded.summary_row.version == 1

    # Small increase (700 - 550 = 150 < 500) -> skip redundant regeneration
    session.total_tokens = 700
    await db_session.commit()
    await svc.update_after_turn(
        db=db_session, user=user, session_id=session.id, llm=llm, settings=threshold_settings
    )
    assert llm.summary_calls == 1

    # Cross another 500-token delta (1100 - 550 = 550 >= 500) -> regenerate (version 2)
    session.total_tokens = 1100
    await db_session.commit()
    await svc.update_after_turn(
        db=db_session, user=user, session_id=session.id, llm=llm, settings=threshold_settings
    )
    loaded = await load_user_memory(db_session, user.id)
    assert loaded.summary is not None and "v2" in loaded.summary
    assert loaded.summary_row is not None and loaded.summary_row.version == 2

    # LLM failure during extraction/summarization does not raise
    llm.raise_on_memory = True
    session.total_tokens = 2000
    await db_session.commit()
    await svc.update_after_turn(
        db=db_session, user=user, session_id=session.id, llm=llm, settings=threshold_settings
    )


async def test_cross_session_injection_and_memory_endpoints(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """New sessions inject saved profile & summary; GET and DELETE /memory manage records."""
    mem_settings = test_settings.model_copy(
        update={
            "api_key": SecretStr("mem-key"),
            "memory_summary_token_threshold": 100,
        }
    )
    app = create_app(mem_settings)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    mock_llm = MemoryAwareMockLLM(tokens_per_chat=(70, 50))  # 120 >= 100 triggers summary
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_tool_registry] = lambda: ToolRegistry()

    headers = {"X-API-Key": "mem-key", "X-User-Id": "returning-student"}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Unauthenticated GET/DELETE rejected
        assert (await client.get("/memory")).status_code == 401
        assert (await client.delete("/memory")).status_code == 401

        # Session 1 establishes preferences and exceeds 100-token summary threshold
        s1 = await client.post(
            "/chat",
            headers=headers,
            json={"message": "I want an ML internship in Bangalore with PyTorch and 50k stipend."},
        )
        assert s1.status_code == 200
        s1_id = s1.json()["session_id"]

        # GET /memory exposes both extracted profile and rolling summary
        mem_resp = await client.get("/memory", headers=headers)
        assert mem_resp.status_code == 200
        mem_data = mem_resp.json()
        assert mem_data["profile"]["target_roles"] == ["ML Intern"]
        assert mem_data["profile"]["preferred_locations"] == ["Bangalore"]
        assert mem_data["profile"]["salary_expectation"] == "50,000 INR/month"
        assert "Candidate seeks ML Intern in Bangalore" in mem_data["rolling_summary"]

        # Session 2 (brand new session_id=None) receives BOTH profile & summary in system prompt
        s2 = await client.post(
            "/chat",
            headers=headers,
            json={"message": "Show me matching roles."},
        )
        assert s2.status_code == 200
        assert s2.json()["session_id"] != s1_id
        s2_system = mock_llm.chat_systems[1]
        assert "User Profile & Preferences" in s2_system
        assert "Previous Conversation Summary" in s2_system
        assert "Bangalore" in s2_system

        # DELETE /memory removes all memory records for the user
        del_resp = await client.delete("/memory", headers=headers)
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted_count"] == 2

        empty_mem = await client.get("/memory", headers=headers)
        assert empty_mem.status_code == 200
        assert empty_mem.json()["profile"] is None
        assert empty_mem.json()["rolling_summary"] is None

    remaining = (
        (
            await db_session.execute(
                select(Memory).join(User).where(User.external_id == "returning-student")
            )
        )
        .scalars()
        .all()
    )
    assert remaining == []
    assert MemoryType.PROFILE.value == "profile"
