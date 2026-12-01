"""Pydantic request and response schemas for POST /chat."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field

from app.agent.loop import ExecutedToolTrace


class ChatRequest(BaseModel):
    """Incoming chat turn request."""

    session_id: uuid.UUID | None = Field(
        default=None,
        description="Existing session ID to continue; omit to start a new session.",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="User message to send to the career agent.",
    )
    stream: bool = Field(
        default=False,
        description="If true, stream Server-Sent Events (SSE) incrementally.",
    )


class ChatResponse(BaseModel):
    """Structured non-streaming response from POST /chat."""

    session_id: uuid.UUID
    request_id: str
    reply: str
    status: Literal["completed", "max_steps", "failed_validation", "llm_error"]
    steps_taken: int
    total_tokens: int
    tool_calls: list[ExecutedToolTrace] = Field(default_factory=list)
