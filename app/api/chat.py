"""Chat endpoint supporting both synchronous JSON and SSE streaming responses."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentLoop, AgentStreamEvent, SessionNotFoundError
from app.agent.memory import MemoryService
from app.agent.tools.registry import ToolRegistry
from app.api.deps import get_current_user, get_llm_provider, get_tool_registry, verify_api_key
from app.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_db
from app.llm.base import LLMProvider
from app.rate_limit import RateLimitDecision, check_rate_limit
from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message to the AI Career Agent (JSON or SSE stream)",
)
async def chat(
    payload: ChatRequest,
    request: Request,
    rate_decision: RateLimitDecision = Depends(check_rate_limit),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
    llm: LLMProvider = Depends(get_llm_provider),
    registry: ToolRegistry = Depends(get_tool_registry),
    settings: Settings = Depends(get_settings),
) -> ChatResponse | StreamingResponse:
    """Execute one user turn via the manual agent loop (JSON or text/event-stream SSE)."""
    loop = AgentLoop(llm=llm, registry=registry, settings=settings)
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    accept_header = (request.headers.get("accept") or "").lower()
    wants_stream = payload.stream or "text/event-stream" in accept_header

    if not wants_stream:
        try:
            result = await loop.run(
                db=db,
                user=user,
                user_message=payload.message,
                session_id=payload.session_id,
                request_id=request_id,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        await _safe_update_memory(
            status_val=result.status,
            db=db,
            user=user,
            session_id=result.session_id,
            llm=llm,
            settings=settings,
        )
        return ChatResponse(
            session_id=result.session_id,
            request_id=result.request_id,
            reply=result.reply,
            status=result.status,
            steps_taken=result.steps_taken,
            total_tokens=result.total_tokens,
            tool_calls=result.tool_calls,
        )

    event_iter = loop.stream_events(
        db=db,
        user=user,
        user_message=payload.message,
        session_id=payload.session_id,
        request_id=request_id,
        stream_tokens=True,
    )
    try:
        first_event = await anext(event_iter)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except StopAsyncIteration as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Agent stream terminated before yielding session event.",
        ) from exc

    async def _sse_generator() -> AsyncIterator[str]:
        yield first_event.to_sse()
        try:
            async for evt in event_iter:
                if evt.event == "done":
                    await _safe_update_memory(
                        status_val=str(evt.data.get("status", "")),
                        db=db,
                        user=user,
                        session_id=uuid.UUID(str(evt.data["session_id"])),
                        llm=llm,
                        settings=settings,
                    )
                yield evt.to_sse()
        except Exception as exc:
            logger.exception("Unhandled error in SSE stream (request_id=%s)", request_id)
            err_evt = AgentStreamEvent(
                event="done",
                data={
                    "session_id": first_event.data.get("session_id"),
                    "request_id": request_id,
                    "reply": "An internal streaming error occurred. Please retry.",
                    "status": "llm_error",
                    "steps_taken": 0,
                    "total_tokens": 0,
                    "tool_calls": [],
                    "error": type(exc).__name__,
                },
            )
            err_json = json.dumps({"message": type(exc).__name__, "request_id": request_id})
            yield f"event: error\ndata: {err_json}\n\n"
            yield err_evt.to_sse()

    sse_headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "X-RateLimit-Limit": str(rate_decision.limit),
        "X-RateLimit-Remaining": str(rate_decision.remaining),
    }
    return StreamingResponse(_sse_generator(), media_type="text/event-stream", headers=sse_headers)


async def _safe_update_memory(
    *,
    status_val: str,
    db: AsyncSession,
    user: User,
    session_id: uuid.UUID,
    llm: LLMProvider,
    settings: Settings,
) -> None:
    """Trigger post-turn memory maintenance without failing the chat response."""
    if status_val == "llm_error":
        return
    try:
        await MemoryService().update_after_turn(
            db=db,
            user=user,
            session_id=session_id,
            llm=llm,
            settings=settings,
        )
    except Exception:
        logger.exception("Post-turn memory update failed for session %s", session_id)
