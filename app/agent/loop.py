"""Manual tool-use agent loop with Pydantic validation, timeouts, and DB persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.memory import load_user_memory
from app.agent.prompts import PROMPT_VERSION, build_system_prompt
from app.agent.tools.registry import BaseTool, ToolContext, ToolRegistry
from app.config import Settings
from app.db.models import Message, Resume, Session, ToolCall, ToolCallStatus, User, utc_now
from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ToolResultBlock,
    ToolUseBlock,
)
from app.logging_config import log_agent_step

logger = logging.getLogger(__name__)


class SessionNotFoundError(Exception):
    """Raised when a requested chat session does not exist for the current user."""


class ExecutedToolTrace(BaseModel):
    """Summary of an executed tool call within an agent run."""

    name: str
    status: str
    latency_ms: int | None = None
    step: int


class AgentRunResult(BaseModel):
    """Structured result returned by AgentLoop.run."""

    session_id: uuid.UUID
    request_id: str
    reply: str
    status: Literal["completed", "max_steps", "failed_validation", "llm_error"]
    steps_taken: int
    total_tokens: int
    tool_calls: list[ExecutedToolTrace] = Field(default_factory=list)


class AgentStreamEvent(BaseModel):
    """Server-Sent Event emitted during AgentLoop.stream_events execution."""

    event: Literal["session", "step_start", "token", "tool_call", "tool_result", "done"]
    data: dict[str, Any]

    def to_sse(self) -> str:
        """Format event in standard Server-Sent Events wire syntax."""
        return f"event: {self.event}\ndata: {json.dumps(self.data, default=str)}\n\n"


class AgentLoop:
    """Manual tool-use loop orchestrating LLM calls, tool execution, and persistence."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        registry: ToolRegistry,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._settings = settings

    async def run(
        self,
        *,
        db: AsyncSession,
        user: User,
        user_message: str,
        session_id: uuid.UUID | None = None,
        request_id: str | None = None,
        user_profile: dict[str, Any] | None = None,
        memory_summary: str | None = None,
        active_resume_summary: dict[str, Any] | None = None,
    ) -> AgentRunResult:
        """Run the manual agent loop until final answer, retry exhaustion, or MAX_STEPS."""
        final_result: AgentRunResult | None = None
        async for evt in self.stream_events(
            db=db,
            user=user,
            user_message=user_message,
            session_id=session_id,
            request_id=request_id,
            user_profile=user_profile,
            memory_summary=memory_summary,
            active_resume_summary=active_resume_summary,
            stream_tokens=False,
        ):
            if evt.event == "done":
                final_result = AgentRunResult.model_validate(evt.data)

        if final_result is None:
            raise AssertionError(
                "AgentLoop stream exited without emitting a terminal 'done' event."
            )
        return final_result

    async def stream_events(
        self,
        *,
        db: AsyncSession,
        user: User,
        user_message: str,
        session_id: uuid.UUID | None = None,
        request_id: str | None = None,
        user_profile: dict[str, Any] | None = None,
        memory_summary: str | None = None,
        active_resume_summary: dict[str, Any] | None = None,
        stream_tokens: bool = True,
    ) -> AsyncIterator[AgentStreamEvent]:
        """Execute the manual agent loop while yielding granular SSE progress events."""
        req_id = request_id or uuid.uuid4().hex
        session = await self._get_or_create_session(
            db=db,
            user=user,
            session_id=session_id,
            title_hint=user_message,
        )
        yield AgentStreamEvent(
            event="session",
            data={"session_id": str(session.id), "request_id": req_id},
        )

        history = await self._load_recent_history(
            db=db,
            session_id=session.id,
            limit=self._settings.short_term_history_limit,
        )
        next_seq = await self._get_next_sequence(db=db, session_id=session.id)

        user_msg_row = Message(
            session_id=session.id,
            sequence=next_seq,
            role="user",
            content=user_message,
            content_blocks=[{"type": "text", "text": user_message}],
        )
        db.add(user_msg_row)
        await db.flush()
        next_seq += 1

        resolved_resume_summary = (
            active_resume_summary
            if active_resume_summary is not None
            else await self._load_active_resume_data(db=db, user_id=user.id)
        )
        loaded_memory = (
            await load_user_memory(db, user.id)
            if (user_profile is None or memory_summary is None)
            else None
        )
        resolved_profile = (
            user_profile
            if user_profile is not None
            else (loaded_memory.profile if loaded_memory else None)
        )
        resolved_summary = (
            memory_summary
            if memory_summary is not None
            else (loaded_memory.summary if loaded_memory else None)
        )

        system_prompt = build_system_prompt(
            user_profile=resolved_profile,
            memory_summary=resolved_summary,
            active_resume_summary=resolved_resume_summary,
        )
        llm_messages = _build_llm_messages(history, user_message)
        tool_defs = self._registry.to_llm_tools()

        total_tokens = 0
        validation_errors = 0
        executed_traces: list[ExecutedToolTrace] = []
        tool_ctx = ToolContext(
            db=db,
            user_id=user.id,
            session_id=session.id,
            request_id=req_id,
            llm=self._llm,
        )

        max_steps = self._settings.agent_max_steps
        max_retries = self._settings.agent_max_validation_retries

        for step in range(1, max_steps + 1):
            yield AgentStreamEvent(event="step_start", data={"step": step})
            llm_start = time.perf_counter()
            llm_resp: LLMResponse | None = None

            try:
                if stream_tokens:
                    async for stream_evt in self._llm.generate_stream(
                        system=system_prompt,
                        messages=llm_messages,
                        tools=tool_defs or None,
                        max_tokens=self._settings.llm_max_tokens,
                    ):
                        if stream_evt.type == "text_delta" and stream_evt.text_delta:
                            yield AgentStreamEvent(
                                event="token",
                                data={"step": step, "text": stream_evt.text_delta},
                            )
                        elif stream_evt.type == "completed":
                            llm_resp = stream_evt.response
                else:
                    llm_resp = await self._llm.generate(
                        system=system_prompt,
                        messages=llm_messages,
                        tools=tool_defs or None,
                        max_tokens=self._settings.llm_max_tokens,
                    )
                if llm_resp is None:
                    raise LLMProviderError("LLM stream finished without a response payload.")
            except LLMProviderError as exc:
                duration_ms = _elapsed_ms(llm_start)
                log_agent_step(
                    request_id=req_id,
                    session_id=str(session.id),
                    step=step,
                    tool=None,
                    duration_ms=duration_ms,
                    event="llm_step",
                    status="error",
                    extra={"error": str(exc)},
                )
                fallback = (
                    "I encountered an error communicating with the language model. "
                    "Please try again in a moment."
                )
                await self._persist_assistant_text(
                    db=db,
                    session=session,
                    sequence=next_seq,
                    text=fallback,
                    total_tokens_delta=total_tokens,
                )
                await db.commit()
                if stream_tokens:
                    yield AgentStreamEvent(event="token", data={"step": step, "text": fallback})
                terminal = AgentRunResult(
                    session_id=session.id,
                    request_id=req_id,
                    reply=fallback,
                    status="llm_error",
                    steps_taken=step,
                    total_tokens=total_tokens,
                    tool_calls=executed_traces,
                )
                yield AgentStreamEvent(event="done", data=terminal.model_dump(mode="json"))
                return

            step_duration_ms = llm_resp.latency_ms or _elapsed_ms(llm_start)
            step_tokens = llm_resp.usage.total_tokens
            total_tokens += step_tokens

            log_agent_step(
                request_id=req_id,
                session_id=str(session.id),
                step=step,
                tool=None,
                duration_ms=step_duration_ms,
                event="llm_step",
                status="ok",
                tokens=step_tokens,
            )

            assistant_blocks = llm_resp.raw_content_blocks or (
                [{"type": "text", "text": llm_resp.text}] if llm_resp.text else []
            )
            assistant_msg = Message(
                session_id=session.id,
                sequence=next_seq,
                role="assistant",
                content=llm_resp.text,
                content_blocks=assistant_blocks,
                model=llm_resp.model or self._llm.model_name,
                input_tokens=llm_resp.usage.input_tokens,
                output_tokens=llm_resp.usage.output_tokens,
                latency_ms=step_duration_ms,
            )
            db.add(assistant_msg)
            await db.flush()
            next_seq += 1

            llm_messages.append(
                LLMMessage(
                    role="assistant",
                    content=assistant_blocks if assistant_blocks else (llm_resp.text or ""),
                )
            )

            if not llm_resp.tool_calls:
                session.total_tokens += total_tokens
                session.updated_at = utc_now()
                await db.commit()
                terminal = AgentRunResult(
                    session_id=session.id,
                    request_id=req_id,
                    reply=llm_resp.text or "",
                    status="completed",
                    steps_taken=step,
                    total_tokens=total_tokens,
                    tool_calls=executed_traces,
                )
                yield AgentStreamEvent(event="done", data=terminal.model_dump(mode="json"))
                return

            for tc in llm_resp.tool_calls:
                yield AgentStreamEvent(
                    event="tool_call",
                    data={"step": step, "id": tc.id, "name": tc.name, "args": tc.input},
                )

            trace_start_idx = len(executed_traces)
            tool_results, step_has_schema_error = await self._run_tool_calls(
                db=db,
                session=session,
                assistant_msg_id=assistant_msg.id,
                tool_calls=llm_resp.tool_calls,
                step=step,
                step_tokens=step_tokens,
                request_id=req_id,
                ctx=tool_ctx,
                traces=executed_traces,
            )
            for trace in executed_traces[trace_start_idx:]:
                yield AgentStreamEvent(
                    event="tool_result",
                    data=trace.model_dump(mode="json"),
                )

            result_blocks = [res.to_anthropic_block() for res in tool_results]
            tool_result_msg = Message(
                session_id=session.id,
                sequence=next_seq,
                role="user",
                content=None,
                content_blocks=result_blocks,
            )
            db.add(tool_result_msg)
            await db.flush()
            next_seq += 1

            llm_messages.append(LLMMessage(role="user", content=result_blocks))

            if step_has_schema_error:
                validation_errors += 1
            else:
                validation_errors = 0

            if validation_errors > max_retries:
                fallback = (
                    "I could not complete your request because tool arguments remained invalid "
                    f"after {max_retries} retry attempts. Please rephrase or clarify your request."
                )
                await self._persist_assistant_text(
                    db=db,
                    session=session,
                    sequence=next_seq,
                    text=fallback,
                    total_tokens_delta=total_tokens,
                )
                await db.commit()
                if stream_tokens:
                    yield AgentStreamEvent(event="token", data={"step": step, "text": fallback})
                terminal = AgentRunResult(
                    session_id=session.id,
                    request_id=req_id,
                    reply=fallback,
                    status="failed_validation",
                    steps_taken=step,
                    total_tokens=total_tokens,
                    tool_calls=executed_traces,
                )
                yield AgentStreamEvent(event="done", data=terminal.model_dump(mode="json"))
                return

            if step == max_steps:
                fallback = (
                    f"I reached the maximum number of reasoning steps ({max_steps}) before "
                    "completing the request. Please ask a more specific follow-up to continue."
                )
                await self._persist_assistant_text(
                    db=db,
                    session=session,
                    sequence=next_seq,
                    text=fallback,
                    total_tokens_delta=total_tokens,
                )
                await db.commit()
                if stream_tokens:
                    yield AgentStreamEvent(event="token", data={"step": step, "text": fallback})
                terminal = AgentRunResult(
                    session_id=session.id,
                    request_id=req_id,
                    reply=fallback,
                    status="max_steps",
                    steps_taken=step,
                    total_tokens=total_tokens,
                    tool_calls=executed_traces,
                )
                yield AgentStreamEvent(event="done", data=terminal.model_dump(mode="json"))
                return

    async def _run_tool_calls(
        self,
        *,
        db: AsyncSession,
        session: Session,
        assistant_msg_id: uuid.UUID,
        tool_calls: list[ToolUseBlock],
        step: int,
        step_tokens: int,
        request_id: str,
        ctx: ToolContext,
        traces: list[ExecutedToolTrace],
    ) -> tuple[list[ToolResultBlock], bool]:
        """Validate and execute all tool calls emitted in a single assistant turn."""
        results: list[ToolResultBlock] = []
        any_schema_error = False
        per_call_tokens = _split_tokens(step_tokens, len(tool_calls))

        for idx, call in enumerate(tool_calls):
            tool_start = time.perf_counter()
            status, payload, error_msg = await self._execute_one_tool(call=call, ctx=ctx)
            duration_ms = _elapsed_ms(tool_start)

            if status in (ToolCallStatus.UNKNOWN_TOOL, ToolCallStatus.VALIDATION_ERROR):
                any_schema_error = True

            is_error = status != ToolCallStatus.SUCCESS
            db_tool_call = ToolCall(
                session_id=session.id,
                message_id=assistant_msg_id,
                request_id=request_id,
                step=step,
                llm_call_id=call.id,
                name=call.name,
                args=call.input if isinstance(call.input, dict) else {"raw": call.input},
                result=payload,
                status=status.value,
                error_message=error_msg,
                latency_ms=duration_ms,
                tokens=per_call_tokens[idx],
            )
            db.add(db_tool_call)
            await db.flush()

            log_agent_step(
                request_id=request_id,
                session_id=str(session.id),
                step=step,
                tool=call.name,
                duration_ms=duration_ms,
                event="tool_execution",
                status=status.value,
                tokens=per_call_tokens[idx],
            )

            traces.append(
                ExecutedToolTrace(
                    name=call.name,
                    status=status.value,
                    latency_ms=duration_ms,
                    step=step,
                )
            )
            results.append(
                ToolResultBlock(
                    tool_use_id=call.id,
                    content=json.dumps(payload, default=str),
                    is_error=is_error,
                )
            )

        return results, any_schema_error

    async def _execute_one_tool(
        self,
        *,
        call: ToolUseBlock,
        ctx: ToolContext,
    ) -> tuple[ToolCallStatus, dict[str, Any], str | None]:
        """Validate tool existence/arguments and execute with timeout and exception isolation."""
        tool = self._registry.get(call.name)
        if tool is None:
            payload = {
                "error": "unknown_tool",
                "tool": call.name,
                "message": f"Unknown tool '{call.name}'. Choose from available_tools.",
                "available_tools": self._registry.list_names(),
            }
            return ToolCallStatus.UNKNOWN_TOOL, payload, payload["message"]

        return await self._validate_and_run_tool(tool=tool, call=call, ctx=ctx)

    async def _validate_and_run_tool(
        self,
        *,
        tool: BaseTool[Any, Any],
        call: ToolUseBlock,
        ctx: ToolContext,
    ) -> tuple[ToolCallStatus, dict[str, Any], str | None]:
        """Validate arguments against the tool's Pydantic model and run with timeout."""
        try:
            validated_args = tool.input_model.model_validate(call.input)
        except ValidationError as exc:
            details = [
                {"loc": [str(part) for part in err["loc"]], "msg": err["msg"], "type": err["type"]}
                for err in exc.errors()
            ]
            payload = {
                "error": "validation_error",
                "tool": call.name,
                "message": f"Arguments for '{call.name}' failed validation. Fix details and retry.",
                "details": details,
            }
            return ToolCallStatus.VALIDATION_ERROR, payload, str(exc)[:1000]

        timeout = (
            tool.timeout_seconds
            if tool.timeout_seconds is not None
            else self._settings.agent_tool_timeout_seconds
        )
        try:
            output = await asyncio.wait_for(tool.execute(validated_args, ctx), timeout=timeout)
        except TimeoutError:
            msg = f"Tool '{call.name}' timed out after {timeout:.1f}s."
            payload = {"error": "timeout", "tool": call.name, "message": msg}
            return ToolCallStatus.TIMEOUT, payload, msg
        except Exception as exc:
            logger.exception("Tool '%s' raised an unhandled exception", call.name)
            err_name = type(exc).__name__
            payload = {
                "error": "tool_execution_error",
                "tool": call.name,
                "message": f"Tool '{call.name}' failed with {err_name}.",
            }
            return ToolCallStatus.ERROR, payload, f"{err_name}: {exc}"[:1000]

        if isinstance(output, BaseModel):
            return ToolCallStatus.SUCCESS, output.model_dump(mode="json"), None
        if isinstance(output, dict):
            return ToolCallStatus.SUCCESS, output, None
        return ToolCallStatus.SUCCESS, {"result": output}, None

    async def _get_or_create_session(
        self,
        *,
        db: AsyncSession,
        user: User,
        session_id: uuid.UUID | None,
        title_hint: str,
    ) -> Session:
        """Fetch an owned session by ID or create a new session for the user."""
        if session_id is None:
            session = Session(
                user_id=user.id,
                title=title_hint.strip()[:80] or "Career Chat",
                prompt_version=PROMPT_VERSION,
            )
            db.add(session)
            await db.flush()
            return session

        result = await db.execute(
            select(Session).where(Session.id == session_id, Session.user_id == user.id)
        )
        session = result.scalar_one_or_none()
        if session is None:
            raise SessionNotFoundError(f"Session '{session_id}' was not found.")
        return session

    async def _load_recent_history(
        self,
        *,
        db: AsyncSession,
        session_id: uuid.UUID,
        limit: int,
    ) -> list[Message]:
        """Load the most recent N persisted messages ordered chronologically."""
        stmt = (
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.sequence.desc())
            .limit(limit)
        )
        rows = list((await db.execute(stmt)).scalars().all())
        rows.reverse()
        return _sanitize_history_window(rows)

    async def _load_active_resume_data(
        self,
        *,
        db: AsyncSession,
        user_id: uuid.UUID,
    ) -> dict[str, Any] | None:
        """Load the user's currently active parsed resume JSON if available."""
        stmt = (
            select(Resume.parsed_data)
            .where(
                Resume.user_id == user_id,
                Resume.is_active.is_(True),
                Resume.parsed_data.is_not(None),
            )
            .order_by(Resume.created_at.desc())
            .limit(1)
        )
        return (await db.execute(stmt)).scalar_one_or_none()

    async def _get_next_sequence(self, *, db: AsyncSession, session_id: uuid.UUID) -> int:
        """Compute the next monotonic message sequence number within a session."""
        max_seq = (
            await db.execute(
                select(func.coalesce(func.max(Message.sequence), 0)).where(
                    Message.session_id == session_id
                )
            )
        ).scalar_one()
        return int(max_seq) + 1

    async def _persist_assistant_text(
        self,
        *,
        db: AsyncSession,
        session: Session,
        sequence: int,
        text: str,
        total_tokens_delta: int,
    ) -> None:
        """Persist a terminal assistant fallback message and update session totals."""
        db.add(
            Message(
                session_id=session.id,
                sequence=sequence,
                role="assistant",
                content=text,
                content_blocks=[{"type": "text", "text": text}],
                model=self._llm.model_name,
            )
        )
        session.total_tokens += total_tokens_delta
        session.updated_at = utc_now()
        await db.flush()


def _sanitize_history_window(messages: list[Message]) -> list[Message]:
    """Ensure the history slice begins on a plain user message, avoiding orphan tool_results."""
    start = 0
    while start < len(messages):
        msg = messages[start]
        if msg.role == "user" and not _contains_tool_result(msg.content_blocks):
            break
        start += 1
    return messages[start:]


def _contains_tool_result(content_blocks: Any) -> bool:
    """Return True when a message's blocks represent tool_result responses."""
    if not isinstance(content_blocks, list):
        return False
    return any(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in content_blocks
    )


def _build_llm_messages(history: list[Message], current_user_message: str) -> list[LLMMessage]:
    """Convert persisted history rows + incoming user message into LLMMessage items."""
    llm_messages: list[LLMMessage] = []
    for msg in history:
        role: Literal["user", "assistant"] = "assistant" if msg.role == "assistant" else "user"
        content: str | list[dict[str, Any]]
        if isinstance(msg.content_blocks, list) and msg.content_blocks:
            content = msg.content_blocks
        else:
            content = msg.content or ""
        llm_messages.append(LLMMessage(role=role, content=content))

    llm_messages.append(LLMMessage(role="user", content=current_user_message))
    return llm_messages


def _split_tokens(total: int, count: int) -> list[int]:
    """Distribute step token count across parallel tool calls so the sum matches step_tokens."""
    if count <= 0:
        return []
    base, rem = divmod(total, count)
    return [base + (1 if idx < rem else 0) for idx in range(count)]


def _elapsed_ms(start_time: float) -> int:
    """Return elapsed milliseconds from a perf_counter timestamp."""
    return max(0, round((time.perf_counter() - start_time) * 1000))
