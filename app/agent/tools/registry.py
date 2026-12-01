"""Tool base abstraction, execution context, and JSON-schema registry."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.base import LLMProvider, ToolDefinition

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


@dataclass(slots=True)
class ToolContext:
    """Runtime dependencies passed to every tool execution."""

    db: AsyncSession
    user_id: uuid.UUID
    session_id: uuid.UUID
    request_id: str
    llm: LLMProvider | None = None


class BaseTool(ABC, Generic[InputT, OutputT]):
    """Abstract base class for agent tools with strict Pydantic input/output schemas."""

    name: str
    description: str
    input_model: type[InputT]
    output_model: type[OutputT]
    timeout_seconds: float | None = None

    @abstractmethod
    async def execute(self, args: InputT, ctx: ToolContext) -> OutputT:
        """Execute the tool with validated arguments and return a Pydantic output model."""

    def json_schema(self) -> dict[str, Any]:
        """Generate a clean JSON Schema from the tool's Pydantic input model."""
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def to_definition(self) -> ToolDefinition:
        """Convert this tool into an LLM-ready ToolDefinition."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.json_schema(),
        )


class ToolRegistry:
    """Registry storing tools by name and exporting schemas for LLM tool use."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool[Any, Any]] = {}

    def register(self, tool: BaseTool[Any, Any]) -> None:
        """Register a tool instance, rejecting duplicate tool names."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool[Any, Any] | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        """Return sorted registered tool names."""
        return sorted(self._tools.keys())

    def to_llm_tools(self) -> list[ToolDefinition]:
        """Return ToolDefinitions for all registered tools."""
        return [tool.to_definition() for tool in self._tools.values()]


def build_default_registry() -> ToolRegistry:
    """Build the default application ToolRegistry."""
    from app.agent.tools.applications import (
        ListApplicationsTool,
        SaveApplicationTool,
        UpdateApplicationTool,
    )
    from app.agent.tools.cover_letter import DraftCoverLetterTool
    from app.agent.tools.parse_resume import ParseResumeTool
    from app.agent.tools.search_jobs import SearchJobsTool
    from app.agent.tools.skill_gap import SkillGapTool

    registry = ToolRegistry()
    registry.register(ParseResumeTool())
    registry.register(SearchJobsTool())
    registry.register(SkillGapTool())
    registry.register(DraftCoverLetterTool())
    registry.register(SaveApplicationTool())
    registry.register(ListApplicationsTool())
    registry.register(UpdateApplicationTool())
    return registry
