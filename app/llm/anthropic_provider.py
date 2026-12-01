"""Anthropic Claude implementation of the LLMProvider interface."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    LLMStreamEvent,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
)


class AnthropicProvider(LLMProvider):
    """Claude API provider using native tool use and streaming."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        default_max_tokens: int = 2048,
        timeout_seconds: float = 45.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMProviderError("ANTHROPIC_API_KEY is required to invoke AnthropicProvider.")
        self._model = model
        self._default_max_tokens = default_max_tokens
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            timeout=timeout_seconds,
        )
        # anthropic >=0.28 exposes `tools` on messages.create; 0.26.x uses beta.tools.
        messages_params = inspect.signature(self._client.messages.create).parameters
        self._native_tools_supported = "tools" in messages_params

    @property
    def model_name(self) -> str:
        """Return the active Claude model name."""
        return self._model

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
        """Send messages and tool definitions to Claude and normalize the response."""
        kwargs = self._build_request_kwargs(
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        start = time.perf_counter()
        try:
            raw_response = await self._call_create(kwargs, has_tools=bool(tools or tool_choice))
        except anthropic.APITimeoutError as exc:
            raise LLMProviderError("LLM request timed out.") from exc
        except anthropic.APIError as exc:
            raise LLMProviderError(f"LLM API error: {type(exc).__name__}") from exc
        except Exception as exc:
            raise LLMProviderError(f"Unexpected LLM error: {type(exc).__name__}") from exc

        latency_ms = max(0, round((time.perf_counter() - start) * 1000))
        return _parse_anthropic_response(
            raw_response, default_model=self._model, latency_ms=latency_ms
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
        """Stream text deltas from Claude and yield a final normalized LLMResponse."""
        kwargs = self._build_request_kwargs(
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )

        start = time.perf_counter()
        try:
            stream = await self._call_create(kwargs, has_tools=bool(tools or tool_choice))
            async for event in _consume_anthropic_stream(
                stream, default_model=self._model, start_time=start
            ):
                yield event
        except LLMProviderError:
            raise
        except anthropic.APITimeoutError as exc:
            raise LLMProviderError("LLM stream timed out.") from exc
        except anthropic.APIError as exc:
            raise LLMProviderError(f"LLM API stream error: {type(exc).__name__}") from exc
        except Exception as exc:
            raise LLMProviderError(f"Unexpected LLM stream error: {type(exc).__name__}") from exc

    def _build_request_kwargs(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None,
        tool_choice: dict[str, Any] | None,
        max_tokens: int | None,
        temperature: float,
        stream: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens or self._default_max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                }
                for t in tools
            ]
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if stream:
            kwargs["stream"] = True
        return kwargs

    async def _call_create(self, kwargs: dict[str, Any], *, has_tools: bool) -> Any:
        if has_tools and not self._native_tools_supported:
            return await self._client.beta.tools.messages.create(**kwargs)
        return await self._client.messages.create(**kwargs)


async def _consume_anthropic_stream(
    stream: Any,
    *,
    default_model: str,
    start_time: float,
) -> AsyncIterator[LLMStreamEvent]:
    """Assemble text deltas, tool_use blocks, and usage from Anthropic SSE events."""
    blocks_by_index: dict[int, dict[str, Any]] = {}
    partial_json_by_index: dict[int, list[str]] = {}
    text_parts: list[str] = []
    input_tokens = 0
    output_tokens = 0
    stop_reason: str | None = None
    model_used = default_model

    async for event in stream:
        etype = getattr(event, "type", None)
        if etype == "message_start":
            msg = getattr(event, "message", None)
            if msg is not None:
                model_used = str(getattr(msg, "model", None) or model_used)
                usage = getattr(msg, "usage", None)
                if usage is not None:
                    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        elif etype == "content_block_start":
            idx = int(getattr(event, "index", 0))
            cb = getattr(event, "content_block", None)
            cb_type = getattr(cb, "type", None)
            if cb_type == "text":
                blocks_by_index[idx] = {"type": "text", "text": getattr(cb, "text", "") or ""}
            elif cb_type == "tool_use":
                initial_input = getattr(cb, "input", None)
                blocks_by_index[idx] = {
                    "type": "tool_use",
                    "id": str(getattr(cb, "id", "")),
                    "name": str(getattr(cb, "name", "")),
                    "input": dict(initial_input) if isinstance(initial_input, dict) else {},
                }
                partial_json_by_index[idx] = []
        elif etype == "content_block_delta":
            idx = int(getattr(event, "index", 0))
            delta = getattr(event, "delta", None)
            dtype = getattr(delta, "type", None)
            if dtype == "text_delta":
                piece = getattr(delta, "text", "") or ""
                if piece:
                    text_parts.append(piece)
                    if idx in blocks_by_index:
                        blocks_by_index[idx]["text"] = blocks_by_index[idx]["text"] + piece
                    yield LLMStreamEvent(type="text_delta", text_delta=piece)
            elif dtype == "input_json_delta":
                piece = getattr(delta, "partial_json", "") or ""
                if piece:
                    partial_json_by_index.setdefault(idx, []).append(piece)
        elif etype == "content_block_stop":
            idx = int(getattr(event, "index", 0))
            if idx in partial_json_by_index and idx in blocks_by_index:
                joined = "".join(partial_json_by_index[idx]).strip()
                if joined:
                    try:
                        parsed = json.loads(joined)
                        if isinstance(parsed, dict):
                            blocks_by_index[idx]["input"] = parsed
                    except json.JSONDecodeError:
                        pass
        elif etype == "message_delta":
            delta = getattr(event, "delta", None)
            if delta is not None:
                stop_reason = getattr(delta, "stop_reason", stop_reason)
            usage = getattr(event, "usage", None)
            if usage is not None:
                output_tokens = int(getattr(usage, "output_tokens", output_tokens) or output_tokens)

    ordered_blocks = [blocks_by_index[idx] for idx in sorted(blocks_by_index)]
    tool_calls = [
        ToolUseBlock(id=b["id"], name=b["name"], input=b.get("input", {}))
        for b in ordered_blocks
        if b.get("type") == "tool_use"
    ]
    full_text = "".join(text_parts).strip() or None
    latency_ms = max(0, round((time.perf_counter() - start_time) * 1000))

    yield LLMStreamEvent(
        type="completed",
        response=LLMResponse(
            text=full_text,
            tool_calls=tool_calls,
            raw_content_blocks=ordered_blocks,
            stop_reason=stop_reason,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            model=model_used,
            latency_ms=latency_ms,
        ),
    )


def _parse_anthropic_response(
    raw_response: Any,
    *,
    default_model: str,
    latency_ms: int,
) -> LLMResponse:
    """Normalize an Anthropic Message or ToolsBetaMessage into LLMResponse."""
    text_parts: list[str] = []
    tool_calls: list[ToolUseBlock] = []
    raw_blocks: list[dict[str, Any]] = []

    for block in getattr(raw_response, "content", []):
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text = getattr(block, "text", "")
            text_parts.append(text)
            raw_blocks.append({"type": "text", "text": text})
        elif block_type == "tool_use":
            block_input = getattr(block, "input", {})
            if not isinstance(block_input, dict):
                block_input = {}
            tool_call = ToolUseBlock(
                id=str(getattr(block, "id", "")),
                name=str(getattr(block, "name", "")),
                input=block_input,
            )
            tool_calls.append(tool_call)
            raw_blocks.append(
                {
                    "type": "tool_use",
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "input": tool_call.input,
                }
            )

    usage_obj = getattr(raw_response, "usage", None)
    usage = TokenUsage(
        input_tokens=int(getattr(usage_obj, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage_obj, "output_tokens", 0) or 0),
    )

    return LLMResponse(
        text="\n".join(part for part in text_parts if part).strip() or None,
        tool_calls=tool_calls,
        raw_content_blocks=raw_blocks,
        stop_reason=getattr(raw_response, "stop_reason", None),
        usage=usage,
        model=str(getattr(raw_response, "model", None) or default_model),
        latency_ms=latency_ms,
    )
