"""Resume text extraction (PDF/text) and LLM-backed parse_resume tool."""

from __future__ import annotations

import io
import json
import re
import uuid
from typing import Any

from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.registry import BaseTool, ToolContext
from app.db.models import Resume as ResumeORM
from app.llm.base import LLMMessage, LLMProvider, LLMProviderError, ToolDefinition, ToolResultBlock
from app.schemas.resume import ParseResumeInput, Resume

MAX_RESUME_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_RESUME_TEXT_CHARS = 50000
MIN_RESUME_TEXT_CHARS = 20

_EXTRACTION_TOOL_NAME = "submit_parsed_resume"

_RESUME_PARSER_SYSTEM_PROMPT = """You are a precise resume parser.
Extract structured candidate information strictly from the provided resume text.

Rules:
- Call the `submit_parsed_resume` tool with the extracted fields.
- Only include facts explicitly written in the resume text. Do not infer, extrapolate, or invent
  skills, dates, companies, degrees, or project details.
- If a field is absent (e.g., email or GPA), omit it or set it to null/empty list."""


class ResumeExtractionError(Exception):
    """Raised when uploaded file bytes cannot be read as a valid PDF or text resume."""


class ResumeParseError(Exception):
    """Raised when the LLM fails to return a valid structured Resume payload."""


def normalize_resume_text(text: str) -> str:
    """Remove null bytes and normalize excessive blank lines in extracted resume text."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > MAX_RESUME_TEXT_CHARS:
        cleaned = cleaned[:MAX_RESUME_TEXT_CHARS]
    return cleaned


def extract_text_from_pdf(data: bytes) -> str:
    """Extract and clean text from PDF bytes using pypdf."""
    if not data:
        raise ResumeExtractionError("Uploaded PDF file is empty.")
    try:
        reader = PdfReader(io.BytesIO(data))
        pages_text = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise ResumeExtractionError("Uploaded file is not a readable PDF.") from exc
    except Exception as exc:
        raise ResumeExtractionError(f"Failed to parse PDF: {type(exc).__name__}") from exc

    normalized = normalize_resume_text("\n\n".join(pages_text))
    if len(normalized) < MIN_RESUME_TEXT_CHARS:
        raise ResumeExtractionError(
            "No sufficient readable text could be extracted from the PDF "
            "(scanned image-only PDFs are not supported)."
        )
    return normalized


def extract_text_from_upload(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
) -> tuple[str, str]:
    """Validate and extract resume text from an uploaded PDF or plain-text file."""
    if len(data) > MAX_RESUME_FILE_BYTES:
        max_mb = MAX_RESUME_FILE_BYTES // (1024 * 1024)
        raise ResumeExtractionError(f"Resume file exceeds maximum allowed size of {max_mb} MB.")
    if not data:
        raise ResumeExtractionError("Uploaded resume file is empty.")

    lower_name = (filename or "").lower()
    lower_ct = (content_type or "").lower().split(";")[0].strip()

    is_pdf = lower_name.endswith(".pdf") or lower_ct == "application/pdf"
    is_text = lower_name.endswith((".txt", ".md")) or lower_ct.startswith("text/")

    if is_pdf:
        return extract_text_from_pdf(data), "application/pdf"

    if is_text or (not lower_name and not lower_ct):
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError:
            decoded = data.decode("latin-1", errors="replace")
        normalized = normalize_resume_text(decoded)
        if len(normalized) < MIN_RESUME_TEXT_CHARS:
            raise ResumeExtractionError(
                f"Resume text must be at least {MIN_RESUME_TEXT_CHARS} characters."
            )
        return normalized, lower_ct or "text/plain"

    raise ResumeExtractionError(
        "Unsupported resume format. Upload a .pdf or plain text (.txt/.md) file."
    )


async def parse_resume_with_llm(
    *,
    resume_text: str,
    llm: LLMProvider,
    max_retries: int = 2,
) -> Resume:
    """Force structured Resume JSON output from the LLM and validate with Pydantic v2."""
    normalized = normalize_resume_text(resume_text)
    if len(normalized) < MIN_RESUME_TEXT_CHARS:
        raise ResumeParseError(f"Resume text must be at least {MIN_RESUME_TEXT_CHARS} characters.")

    schema = Resume.model_json_schema()
    schema.pop("title", None)
    extraction_tool = ToolDefinition(
        name=_EXTRACTION_TOOL_NAME,
        description="Submit the structured resume extracted strictly from the user's text.",
        input_schema=schema,
    )

    messages: list[LLMMessage] = [
        LLMMessage(
            role="user",
            content=f"Parse this resume into structured fields:\n\n{normalized}",
        )
    ]

    last_error: str = "Unknown validation error."
    for attempt in range(max_retries + 1):
        try:
            response = await llm.generate(
                system=_RESUME_PARSER_SYSTEM_PROMPT,
                messages=messages,
                tools=[extraction_tool],
                tool_choice={"type": "tool", "name": _EXTRACTION_TOOL_NAME},
                temperature=0.0,
            )
        except LLMProviderError as exc:
            raise ResumeParseError(f"LLM failed while parsing resume: {exc}") from exc

        tool_call = next(
            (tc for tc in response.tool_calls if tc.name == _EXTRACTION_TOOL_NAME),
            response.tool_calls[0] if response.tool_calls else None,
        )

        raw_payload: dict[str, Any] | None = None
        if tool_call is not None:
            raw_payload = tool_call.input
        elif response.text:
            raw_payload = _try_parse_json_text(response.text)

        if raw_payload is not None:
            try:
                return Resume.model_validate(raw_payload)
            except ValidationError as exc:
                last_error = _format_validation_error(exc)
        else:
            last_error = "Model did not invoke submit_parsed_resume or return valid JSON."

        if attempt == max_retries:
            break

        assistant_blocks = response.raw_content_blocks or (
            [{"type": "text", "text": response.text}] if response.text else []
        )
        if assistant_blocks:
            messages.append(LLMMessage(role="assistant", content=assistant_blocks))
        if tool_call is not None:
            err_result = ToolResultBlock(
                tool_use_id=tool_call.id,
                content=json.dumps({"error": "validation_error", "message": last_error}),
                is_error=True,
            )
            messages.append(LLMMessage(role="user", content=[err_result.to_anthropic_block()]))
        else:
            messages.append(
                LLMMessage(
                    role="user",
                    content=(
                        f"Your previous output failed schema validation: {last_error}. "
                        f"Call `{_EXTRACTION_TOOL_NAME}` with valid JSON matching the schema."
                    ),
                )
            )

    raise ResumeParseError(f"Failed to parse resume into valid schema: {last_error}")


async def save_user_resume(
    *,
    db: AsyncSession,
    user_id: uuid.UUID,
    raw_text: str,
    parsed: Resume,
    filename: str | None = None,
    content_type: str | None = None,
) -> ResumeORM:
    """Persist a parsed resume and mark it as the user's active resume."""
    await db.execute(
        update(ResumeORM)
        .where(ResumeORM.user_id == user_id, ResumeORM.is_active.is_(True))
        .values(is_active=False)
    )
    resume_row = ResumeORM(
        user_id=user_id,
        filename=filename,
        content_type=content_type,
        raw_text=raw_text,
        parsed_data=parsed.model_dump(mode="json"),
        is_active=True,
    )
    db.add(resume_row)
    await db.flush()
    return resume_row


class ParseResumeTool(BaseTool[ParseResumeInput, Resume]):
    """Agent tool parsing raw resume text into the structured Resume schema."""

    name = "parse_resume"
    description = (
        "Parse raw resume text into structured JSON (name, email, education, skills, "
        "experience, and projects) and save it as the user's active resume."
    )
    input_model = ParseResumeInput
    output_model = Resume
    timeout_seconds = 45.0

    async def execute(self, args: ParseResumeInput, ctx: ToolContext) -> Resume:
        """Invoke forced structured extraction on resume_text and persist the active resume."""
        if ctx.llm is None:
            raise RuntimeError("LLM provider is required to execute parse_resume.")
        parsed = await parse_resume_with_llm(resume_text=args.resume_text, llm=ctx.llm)
        await save_user_resume(
            db=ctx.db,
            user_id=ctx.user_id,
            raw_text=normalize_resume_text(args.resume_text),
            parsed=parsed,
            filename="chat_resume.txt",
            content_type="text/plain",
        )
        return parsed


def _try_parse_json_text(text: str) -> dict[str, Any] | None:
    """Attempt to parse a JSON object from text, stripping optional code fences."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _format_validation_error(exc: ValidationError) -> str:
    """Produce a compact human-readable Pydantic validation summary."""
    parts = [
        f"{'.'.join(str(p) for p in err['loc']) or 'root'}: {err['msg']}" for err in exc.errors()
    ]
    return "; ".join(parts)
