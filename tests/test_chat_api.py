"""End-to-end tests for POST /chat and v1 API authentication."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.echo import EchoTool
from app.agent.tools.registry import ToolRegistry
from app.api.deps import get_llm_provider, get_tool_registry
from app.config import Settings
from app.db.session import get_db
from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
)
from app.main import create_app


class FakeChatLLM(LLMProvider):
    """Fake LLM executing echo tool on first call, then returning text."""

    @property
    def model_name(self) -> str:
        return "fake-claude"

    async def generate(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        tool_choice: dict[str, object] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        last_content = messages[-1].content
        if isinstance(last_content, str) and "echo" in last_content.lower():
            return LLMResponse(
                tool_calls=[ToolUseBlock(id="tu_chat_1", name="echo", input={"message": "ready"})],
                raw_content_blocks=[
                    {
                        "type": "tool_use",
                        "id": "tu_chat_1",
                        "name": "echo",
                        "input": {"message": "ready"},
                    }
                ],
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=15, output_tokens=10),
                model="fake-claude",
            )
        return LLMResponse(
            text="Your AI Career Agent is ready!",
            raw_content_blocks=[{"type": "text", "text": "Your AI Career Agent is ready!"}],
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=20, output_tokens=12),
            model="fake-claude",
        )


async def test_chat_endpoint_with_auth_and_tool_trace(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """POST /chat enforces API key, runs echo tool, and returns session + trace."""
    secured_settings = test_settings.model_copy(update={"api_key": SecretStr("secret-v1-key")})
    app = create_app(secured_settings)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    registry = ToolRegistry()
    registry.register(EchoTool())

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: FakeChatLLM()
    app.dependency_overrides[get_tool_registry] = lambda: registry

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        unauth = await client.post("/chat", json={"message": "Please echo ready"})
        assert unauth.status_code == 401

        resp = await client.post(
            "/chat",
            headers={"X-API-Key": "secret-v1-key", "X-User-Id": "student-42"},
            json={"message": "Please echo ready"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["reply"] == "Your AI Career Agent is ready!"
        assert data["steps_taken"] == 2
        assert data["total_tokens"] == 57
        assert data["tool_calls"][0]["name"] == "echo"
        assert data["tool_calls"][0]["status"] == "success"

        # Another user cannot access student-42's session.
        other_user_resp = await client.post(
            "/chat",
            headers={"X-API-Key": "secret-v1-key", "X-User-Id": "other-student"},
            json={"session_id": data["session_id"], "message": "Hi"},
        )
        assert other_user_resp.status_code == 404

        missing_session = await client.post(
            "/chat",
            headers={"X-API-Key": "secret-v1-key", "X-User-Id": "student-42"},
            json={"session_id": str(uuid.uuid4()), "message": "Hi"},
        )
        assert missing_session.status_code == 404
