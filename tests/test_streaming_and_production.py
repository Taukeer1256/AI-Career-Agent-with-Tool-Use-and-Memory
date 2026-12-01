"""Tests for SSE streaming, Anthropic stream parsing, rate limiting, logging, and error handling."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.echo import EchoTool
from app.agent.tools.registry import ToolRegistry
from app.api.deps import get_llm_provider, get_tool_registry
from app.config import Settings
from app.db.session import get_db
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    LLMStreamEvent,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
)
from app.logging_config import JsonLogFormatter, redact_secrets
from app.main import create_app
from app.rate_limit import SlidingWindowRateLimiter


class StreamingMockLLM(LLMProvider):
    """Mock LLM yielding real multi-chunk token deltas during generate_stream."""

    @property
    def model_name(self) -> str:
        return "mock-stream-claude"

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
        return LLMResponse(
            text="Non-streaming fallback",
            raw_content_blocks=[{"type": "text", "text": "Non-streaming fallback"}],
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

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
        last_msg = messages[-1].content
        if isinstance(last_msg, str) and "echo" in last_msg.lower():
            resp = LLMResponse(
                tool_calls=[
                    ToolUseBlock(id="tu_sse_1", name="echo", input={"message": "stream-ok"})
                ],
                raw_content_blocks=[
                    {
                        "type": "tool_use",
                        "id": "tu_sse_1",
                        "name": "echo",
                        "input": {"message": "stream-ok"},
                    }
                ],
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=20, output_tokens=15),
                model=self.model_name,
            )
            yield LLMStreamEvent(type="completed", response=resp)
            return

        for chunk in ["Hello ", "from ", "SSE!"]:
            yield LLMStreamEvent(type="text_delta", text_delta=chunk)
        yield LLMStreamEvent(
            type="completed",
            response=LLMResponse(
                text="Hello from SSE!",
                raw_content_blocks=[{"type": "text", "text": "Hello from SSE!"}],
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=30, output_tokens=12),
                model=self.model_name,
            ),
        )


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        events.append((event_name, json.loads(data_line)))
    return events


async def test_anthropic_provider_generate_stream_parses_deltas_and_tool_json() -> None:
    """AnthropicProvider.generate_stream assembles text deltas and partial tool JSON."""
    provider = AnthropicProvider(api_key="test-key", model="claude-stream-test")

    raw_events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                model="claude-stream-test",
                usage=SimpleNamespace(input_tokens=25),
            ),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text", text=""),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="Thinking "),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="now."),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="tool_use", id="tu_1", name="echo", input={}),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"message": '),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='"hi"}'),
        ),
        SimpleNamespace(type="content_block_stop", index=1),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=19),
        ),
    ]

    async def _fake_stream() -> AsyncIterator[Any]:
        for item in raw_events:
            yield item

    mock_create = AsyncMock(return_value=_fake_stream())
    if provider._native_tools_supported:
        provider._client.messages.create = mock_create  # type: ignore[method-assign]
    else:
        provider._client.beta.tools.messages.create = mock_create  # type: ignore[method-assign]

    deltas: list[str] = []
    final_resp: LLMResponse | None = None
    async for evt in provider.generate_stream(
        system="sys",
        messages=[LLMMessage(role="user", content="hi")],
        tools=[ToolDefinition(name="echo", description="echo", input_schema={"type": "object"})],
    ):
        if evt.type == "text_delta" and evt.text_delta:
            deltas.append(evt.text_delta)
        elif evt.type == "completed":
            final_resp = evt.response

    assert deltas == ["Thinking ", "now."]
    assert final_resp is not None
    assert final_resp.text == "Thinking now."
    assert final_resp.tool_calls[0].input == {"message": "hi"}
    assert final_resp.usage.input_tokens == 25
    assert final_resp.usage.output_tokens == 19


async def test_chat_sse_streaming_events_and_missing_session_404(
    test_settings: Settings,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """POST /chat stream=true emits SSE events with request_id correlation and 404 handling."""
    secured = test_settings.model_copy(update={"api_key": SecretStr("sse-key")})
    app = create_app(secured)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    registry = ToolRegistry()
    registry.register(EchoTool())
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: StreamingMockLLM()
    app.dependency_overrides[get_tool_registry] = lambda: registry

    headers = {
        "X-API-Key": "sse-key",
        "X-User-Id": "sse-user",
        "X-Request-Id": "req-sse-trace-99",
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        with caplog.at_level(logging.INFO, logger="app.http"):
            async with client.stream(
                "POST",
                "/chat",
                headers=headers,
                json={"message": "Please echo something", "stream": True},
            ) as resp:
                assert resp.status_code == 200
                assert resp.headers["content-type"].startswith("text/event-stream")
                assert resp.headers["x-request-id"] == "req-sse-trace-99"
                assert "x-ratelimit-limit" in resp.headers
                body = (await resp.aread()).decode("utf-8")

        events = _parse_sse_events(body)
        event_names = [name for name, _ in events]
        assert event_names[0] == "session"
        assert "tool_call" in event_names
        assert "tool_result" in event_names
        assert event_names.count("token") == 3
        assert event_names[-1] == "done"

        token_text = "".join(data["text"] for name, data in events if name == "token")
        assert token_text == "Hello from SSE!"

        done_data = events[-1][1]
        assert done_data["status"] == "completed"
        assert done_data["request_id"] == "req-sse-trace-99"
        assert done_data["steps_taken"] == 2
        assert done_data["tool_calls"][0]["name"] == "echo"

        # Nonexistent session_id returns 404 before streaming starts
        missing_resp = await client.post(
            "/chat",
            headers=headers,
            json={
                "session_id": "00000000-0000-0000-0000-000000000000",
                "message": "Hi",
                "stream": True,
            },
        )
        assert missing_resp.status_code == 404
        assert missing_resp.json()["error"]["code"] == "not_found"
        assert missing_resp.json()["error"]["request_id"] == "req-sse-trace-99"

    http_logs = [json.loads(r.message) for r in caplog.records if r.name == "app.http"]
    assert any(
        log["request_id"] == "req-sse-trace-99" and log["path"] == "/chat" for log in http_logs
    )


async def test_sliding_window_rate_limiter_unit_and_http_429(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """Rate limiter enforces per-window limits, sets headers, and exempts /health."""
    now = 100.0
    limiter = SlidingWindowRateLimiter(
        requests_per_minute=2,
        window_seconds=60.0,
        clock=lambda: now,
    )
    assert (await limiter.check("u1")).allowed is True
    assert (await limiter.check("u1")).remaining == 0
    blocked = await limiter.check("u1")
    assert blocked.allowed is False
    assert blocked.retry_after_seconds == 60

    now = 161.0
    assert (await limiter.check("u1")).allowed is True

    limited_settings = test_settings.model_copy(
        update={"api_key": SecretStr("rl-key"), "rate_limit_requests_per_minute": 2}
    )
    app = create_app(limited_settings)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    headers = {"X-API-Key": "rl-key", "X-User-Id": "burst-user"}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r1 = await client.get("/applications", headers=headers)
        r2 = await client.get("/applications", headers=headers)
        r3 = await client.get("/applications", headers=headers)
        assert r1.status_code == 200
        assert r1.headers["x-ratelimit-remaining"] == "1"
        assert r2.status_code == 200
        assert r2.headers["x-ratelimit-remaining"] == "0"
        assert r3.status_code == 429
        assert "retry-after" in r3.headers
        assert r3.json()["error"]["code"] == "rate_limit_exceeded"

        # Health endpoint remains reachable even when user is rate-limited.
        health = await client.get("/health")
        assert health.status_code == 200


def test_secret_redaction_and_json_log_formatter() -> None:
    """JsonLogFormatter emits structured JSON and redacts API keys and bearer tokens."""
    raw = "Failed calling Anthropic with sk-ant-secret123456 and Bearer tok_abc987"
    redacted = redact_secrets(raw)
    assert "sk-ant-secret123456" not in redacted
    assert "tok_abc987" not in redacted

    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg=raw,
        args=(),
        exc_info=None,
    )
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "ERROR"
    assert "[REDACTED_ANTHROPIC_KEY]" in parsed["message"]
    assert "Bearer [REDACTED]" in parsed["message"]


async def test_standardized_error_envelopes_for_validation_and_500(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """422 validation errors and unhandled 500s return clean JSON error envelopes."""
    app: FastAPI = create_app(test_settings)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: StreamingMockLLM()

    @app.get("/boom")
    async def _boom() -> None:
        raise RuntimeError("sensitive internal detail")

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        bad_req = await client.post("/chat", json={"message": ""})
        assert bad_req.status_code == 422
        assert bad_req.json()["error"]["code"] == "validation_error"
        assert bad_req.json()["error"]["request_id"]

        err_resp = await client.get("/boom", headers={"X-Request-Id": "req-500-check"})
        assert err_resp.status_code == 500
        err_json = err_resp.json()
        assert err_json["error"]["code"] == "internal_error"
        assert err_json["error"]["request_id"] == "req-500-check"
        assert "sensitive internal detail" not in json.dumps(err_json)
