"""Tests for the manual AgentLoop, reliability guards, persistence, and JSON logging."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentLoop
from app.agent.tools.echo import EchoTool
from app.agent.tools.registry import BaseTool, ToolContext, ToolRegistry
from app.config import Settings
from app.db.models import Message, Session, ToolCall, ToolCallStatus, User
from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
)


class ScriptedLLM(LLMProvider):
    """Deterministic mock LLMProvider that returns scripted responses or raises errors."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "mock-claude"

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
        self.calls.append(
            {
                "system": system,
                "messages": [m.model_dump() for m in messages],
                "tools": [t.name for t in (tools or [])],
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _EmptyInput(BaseModel):
    pass


class _SimpleOutput(BaseModel):
    ok: bool


class SlowTool(BaseTool[_EmptyInput, _SimpleOutput]):
    name = "slow_tool"
    description = "Simulates a slow tool exceeding timeout."
    input_model = _EmptyInput
    output_model = _SimpleOutput
    timeout_seconds = 0.05

    async def execute(self, args: _EmptyInput, ctx: ToolContext) -> _SimpleOutput:
        await asyncio.sleep(0.5)
        return _SimpleOutput(ok=True)


class FailingTool(BaseTool[_EmptyInput, _SimpleOutput]):
    name = "failing_tool"
    description = "Simulates an unexpected runtime exception."
    input_model = _EmptyInput
    output_model = _SimpleOutput

    async def execute(self, args: _EmptyInput, ctx: ToolContext) -> _SimpleOutput:
        raise RuntimeError("Database shard exploded")


def _tool_response(
    tool_id: str,
    name: str,
    tool_input: dict[str, Any],
    *,
    tokens: tuple[int, int] = (20, 10),
) -> LLMResponse:
    return LLMResponse(
        text=None,
        tool_calls=[ToolUseBlock(id=tool_id, name=name, input=tool_input)],
        raw_content_blocks=[{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}],
        stop_reason="tool_use",
        usage=TokenUsage(input_tokens=tokens[0], output_tokens=tokens[1]),
        model="mock-claude",
        latency_ms=12,
    )


def _text_response(text: str, *, tokens: tuple[int, int] = (30, 15)) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[],
        raw_content_blocks=[{"type": "text", "text": text}],
        stop_reason="end_turn",
        usage=TokenUsage(input_tokens=tokens[0], output_tokens=tokens[1]),
        model="mock-claude",
        latency_ms=10,
    )


async def _create_user(db_session: AsyncSession, external_id: str = "u-1") -> User:
    user = User(external_id=external_id)
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user


def _echo_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(EchoTool())
    return registry


async def test_loop_direct_answer_persists_turns_and_logs_json(
    db_session: AsyncSession,
    test_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Direct response without tool use persists messages, tokens, and JSON step logs."""
    user = await _create_user(db_session)
    llm = ScriptedLLM([_text_response("Start by tailoring your ML projects.")])
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=test_settings)

    with caplog.at_level(logging.INFO, logger="app.agent.steps"):
        result = await loop.run(
            db=db_session,
            user=user,
            user_message="How do I prepare for ML internships?",
            request_id="req-direct-1",
        )

    assert result.status == "completed"
    assert result.steps_taken == 1
    assert result.total_tokens == 45
    assert result.reply == "Start by tailoring your ML projects."
    assert result.tool_calls == []

    messages = (
        (
            await db_session.execute(
                select(Message)
                .where(Message.session_id == result.session_id)
                .order_by(Message.sequence)
            )
        )
        .scalars()
        .all()
    )
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].input_tokens == 30
    assert messages[1].output_tokens == 15

    step_records = [r for r in caplog.records if r.name == "app.agent.steps"]
    assert len(step_records) == 1
    parsed = json.loads(step_records[0].message)
    assert parsed["request_id"] == "req-direct-1"
    assert parsed["step"] == 1
    assert parsed["tool"] is None
    assert isinstance(parsed["duration_ms"], int)


async def test_loop_executes_echo_tool_and_persists_trace(
    db_session: AsyncSession,
    test_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tool call executes, returns structured output to LLM, and persists ToolCall row."""
    user = await _create_user(db_session)
    llm = ScriptedLLM(
        [
            _tool_response("tu_1", "echo", {"message": "bangalore ml", "uppercase": True}),
            _text_response("Echoed: BANGALORE ML"),
        ]
    )
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=test_settings)

    with caplog.at_level(logging.INFO, logger="app.agent.steps"):
        result = await loop.run(
            db=db_session,
            user=user,
            user_message="Please echo bangalore ml in uppercase",
            request_id="req-echo-1",
        )

    assert result.status == "completed"
    assert result.steps_taken == 2
    assert result.total_tokens == 75
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "echo"
    assert result.tool_calls[0].status == ToolCallStatus.SUCCESS.value

    tool_rows = (
        (await db_session.execute(select(ToolCall).where(ToolCall.session_id == result.session_id)))
        .scalars()
        .all()
    )
    assert len(tool_rows) == 1
    assert tool_rows[0].result["echoed"] == "BANGALORE ML"
    assert tool_rows[0].tokens == 30

    second_call_messages = llm.calls[1]["messages"]
    assert second_call_messages[-1]["role"] == "user"
    tool_result_block = second_call_messages[-1]["content"][0]
    assert tool_result_block["is_error"] is False
    assert json.loads(tool_result_block["content"])["echoed"] == "BANGALORE ML"


async def test_loop_self_corrects_on_invalid_args_and_unknown_tool(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Unknown tools and Pydantic validation errors return structured errors for self-correction."""
    user = await _create_user(db_session)
    llm = ScriptedLLM(
        [
            _tool_response("tu_1", "hallucinated_tool", {"x": 1}),
            _tool_response("tu_2", "echo", {"message": ""}),
            _tool_response("tu_3", "echo", {"message": "recovered"}),
            _text_response("All fixed: recovered"),
        ]
    )
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=test_settings)

    result = await loop.run(db=db_session, user=user, user_message="Test recovery")

    assert result.status == "completed"
    assert result.steps_taken == 4
    assert [tc.status for tc in result.tool_calls] == [
        ToolCallStatus.UNKNOWN_TOOL.value,
        ToolCallStatus.VALIDATION_ERROR.value,
        ToolCallStatus.SUCCESS.value,
    ]

    unknown_error = json.loads(llm.calls[1]["messages"][-1]["content"][0]["content"])
    assert unknown_error["error"] == "unknown_tool"
    assert unknown_error["available_tools"] == ["echo"]

    validation_error = json.loads(llm.calls[2]["messages"][-1]["content"][0]["content"])
    assert validation_error["error"] == "validation_error"
    assert validation_error["details"]


async def test_loop_fails_gracefully_after_validation_retry_limit(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Exhausting 2 validation retries stops cleanly without crashing."""
    user = await _create_user(db_session)
    llm = ScriptedLLM(
        [
            _tool_response("tu_1", "echo", {"wrong": "field"}),
            _tool_response("tu_2", "echo", {"wrong": "again"}),
            _tool_response("tu_3", "echo", {"wrong": "third"}),
        ]
    )
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=test_settings)

    result = await loop.run(db=db_session, user=user, user_message="Broken loop")

    assert result.status == "failed_validation"
    assert result.steps_taken == 3
    assert len(result.tool_calls) == 3
    assert all(tc.status == ToolCallStatus.VALIDATION_ERROR.value for tc in result.tool_calls)

    messages = (
        (
            await db_session.execute(
                select(Message)
                .where(Message.session_id == result.session_id)
                .order_by(Message.sequence)
            )
        )
        .scalars()
        .all()
    )
    assert messages[-1].role == "assistant"
    assert "invalid" in (messages[-1].content or "").lower()


async def test_loop_handles_tool_timeout_and_exception_without_crashing(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Timeouts and exceptions inside tools return structured errors so LLM can continue."""
    user = await _create_user(db_session)
    registry = ToolRegistry()
    registry.register(SlowTool())
    registry.register(FailingTool())

    llm = ScriptedLLM(
        [
            _tool_response("tu_slow", "slow_tool", {}),
            _tool_response("tu_fail", "failing_tool", {}),
            _text_response("Both tools failed safely, so here is a fallback answer."),
        ]
    )
    loop = AgentLoop(llm=llm, registry=registry, settings=test_settings)

    result = await loop.run(db=db_session, user=user, user_message="Run unstable tools")

    assert result.status == "completed"
    assert result.steps_taken == 3
    assert [tc.status for tc in result.tool_calls] == [
        ToolCallStatus.TIMEOUT.value,
        ToolCallStatus.ERROR.value,
    ]
    assert "fallback answer" in result.reply


async def test_loop_enforces_max_steps(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Loop terminates cleanly when MAX_STEPS is reached."""
    capped_settings = test_settings.model_copy(update={"agent_max_steps": 2})
    user = await _create_user(db_session)
    llm = ScriptedLLM(
        [
            _tool_response("tu_1", "echo", {"message": "step1"}),
            _tool_response("tu_2", "echo", {"message": "step2"}),
            _text_response("Should never be reached"),
        ]
    )
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=capped_settings)

    result = await loop.run(db=db_session, user=user, user_message="Keep looping")

    assert result.status == "max_steps"
    assert result.steps_taken == 2
    assert len(llm.calls) == 2
    assert "maximum number of reasoning steps" in result.reply


async def test_loop_handles_llm_provider_error_gracefully(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Upstream LLMProviderError returns llm_error status instead of unhandled 500."""
    user = await _create_user(db_session)
    llm = ScriptedLLM([LLMProviderError("Upstream Anthropic 503")])
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=test_settings)

    result = await loop.run(db=db_session, user=user, user_message="Hello")

    assert result.status == "llm_error"
    assert result.steps_taken == 1
    session = (
        await db_session.execute(select(Session).where(Session.id == result.session_id))
    ).scalar_one()
    assert session.total_tokens == 0


async def test_loop_replays_short_term_history_across_turns(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Subsequent turn in the same session receives prior conversation messages."""
    user = await _create_user(db_session)
    llm = ScriptedLLM(
        [
            _text_response("Got it, ML internships in Bangalore."),
            _text_response("Yes, we are targeting Bangalore ML internships."),
        ]
    )
    loop = AgentLoop(llm=llm, registry=_echo_registry(), settings=test_settings)

    first = await loop.run(db=db_session, user=user, user_message="I want ML internships in BLR.")
    second = await loop.run(
        db=db_session,
        user=user,
        user_message="What city did I say?",
        session_id=first.session_id,
    )

    assert second.session_id == first.session_id
    second_prompt_msgs = llm.calls[1]["messages"]
    assert len(second_prompt_msgs) == 3
    assert second_prompt_msgs[0]["role"] == "user"
    assert second_prompt_msgs[1]["role"] == "assistant"
    assert second_prompt_msgs[2]["role"] == "user"
