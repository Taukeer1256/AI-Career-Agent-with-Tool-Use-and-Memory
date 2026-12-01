"""Abstract LLM provider interface and canonical message/tool/stream schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMProviderError(Exception):
    """Raised when an LLM provider call fails or is misconfigured."""


class ToolDefinition(BaseModel):
    """Tool specification passed to the LLM provider."""

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolUseBlock(BaseModel):
    """Structured tool call requested by the model."""

    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    """Structured tool execution result returned to the model."""

    tool_use_id: str
    content: str
    is_error: bool = False

    def to_anthropic_block(self) -> dict[str, Any]:
        """Convert to Anthropic tool_result content block format."""
        return {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
            "is_error": self.is_error,
        }


class LLMMessage(BaseModel):
    """Normalized conversation turn passed to an LLM provider."""

    role: Literal["user", "assistant"]
    content: str | list[dict[str, Any]]


class TokenUsage(BaseModel):
    """Token counts returned from a single LLM invocation."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Return total input + output tokens."""
        return self.input_tokens + self.output_tokens


class LLMResponse(BaseModel):
    """Normalized response returned by any LLMProvider implementation."""

    text: str | None = None
    tool_calls: list[ToolUseBlock] = Field(default_factory=list)
    raw_content_blocks: list[dict[str, Any]] = Field(default_factory=list)
    stop_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    latency_ms: int = 0


class LLMStreamEvent(BaseModel):
    """Incremental event yielded by LLMProvider.generate_stream."""

    type: Literal["text_delta", "completed"]
    text_delta: str | None = None
    response: LLMResponse | None = None


class LLMProvider(ABC):
    """Thin provider interface so underlying LLM models/vendors can be swapped."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model identifier."""

    @abstractmethod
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
        """Invoke the LLM and return a normalized LLMResponse."""

    async def generate_stream(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        tool_choice: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Stream incremental text deltas and a final LLMResponse.

        Providers without native streaming fall back cleanly to generate().
        """
        response = await self.generate(
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if response.text:
            yield LLMStreamEvent(type="text_delta", text_delta=response.text)
        yield LLMStreamEvent(type="completed", response=response)
