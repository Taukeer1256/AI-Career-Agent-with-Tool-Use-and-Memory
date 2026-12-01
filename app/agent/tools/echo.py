"""Dummy echo tool used in Phase 2 to verify the manual agent loop."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.agent.tools.registry import BaseTool, ToolContext


class EchoInput(BaseModel):
    """Input schema for the echo tool."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Non-empty message text to echo back.",
    )
    uppercase: bool = Field(
        default=False,
        description="If true, transform the echoed message to uppercase.",
    )


class EchoOutput(BaseModel):
    """Output schema for the echo tool."""

    echoed: str
    user_id: str
    length: int


class EchoTool(BaseTool[EchoInput, EchoOutput]):
    """Lightweight dummy tool used to exercise validation, execution, and tracing."""

    name = "echo"
    description = (
        "Echo back a short message. Useful for connectivity and tool-calling verification."
    )
    input_model = EchoInput
    output_model = EchoOutput

    async def execute(self, args: EchoInput, ctx: ToolContext) -> EchoOutput:
        """Return the echoed text along with user context."""
        text = args.message.upper() if args.uppercase else args.message
        return EchoOutput(
            echoed=text,
            user_id=str(ctx.user_id),
            length=len(text),
        )
