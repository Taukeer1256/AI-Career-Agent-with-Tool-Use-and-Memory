"""Tests for the LLMProvider abstraction and AnthropicProvider wrapper."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import anthropic
import httpx
import pytest

from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMMessage, LLMProviderError, ToolDefinition


def test_anthropic_provider_requires_api_key() -> None:
    """Empty API key raises LLMProviderError immediately."""
    with pytest.raises(LLMProviderError):
        AnthropicProvider(api_key="   ")


async def test_anthropic_provider_normalizes_text_and_tool_use() -> None:
    """AnthropicProvider parses text, tool_use blocks, and token usage cleanly."""
    provider = AnthropicProvider(api_key="test-key", model="claude-test")

    fake_response = SimpleNamespace(
        model="claude-test",
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=42, output_tokens=18),
        content=[
            SimpleNamespace(type="text", text="Checking via echo tool."),
            SimpleNamespace(
                type="tool_use",
                id="toolu_123",
                name="echo",
                input={"message": "hello"},
            ),
        ],
    )

    mock_create = AsyncMock(return_value=fake_response)
    if provider._native_tools_supported:
        provider._client.messages.create = mock_create  # type: ignore[method-assign]
    else:
        provider._client.beta.tools.messages.create = mock_create  # type: ignore[method-assign]

    resp = await provider.generate(
        system="You are helpful.",
        messages=[LLMMessage(role="user", content="Say hello")],
        tools=[
            ToolDefinition(
                name="echo",
                description="Echo message",
                input_schema={"type": "object", "properties": {"message": {"type": "string"}}},
            )
        ],
    )

    assert resp.text == "Checking via echo tool."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "toolu_123"
    assert resp.tool_calls[0].name == "echo"
    assert resp.tool_calls[0].input == {"message": "hello"}
    assert resp.usage.input_tokens == 42
    assert resp.usage.output_tokens == 18
    assert resp.usage.total_tokens == 60
    assert resp.stop_reason == "tool_use"
    mock_create.assert_awaited_once()


async def test_anthropic_provider_wraps_timeout_error() -> None:
    """Anthropic timeout exceptions are translated into LLMProviderError."""
    provider = AnthropicProvider(api_key="test-key", model="claude-test")
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    provider._client.messages.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=anthropic.APITimeoutError(request=req)
    )

    with pytest.raises(LLMProviderError, match="timed out"):
        await provider.generate(
            system="sys",
            messages=[LLMMessage(role="user", content="hi")],
        )
