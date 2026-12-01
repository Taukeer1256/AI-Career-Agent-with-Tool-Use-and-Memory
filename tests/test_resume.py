"""Tests for resume schemas, PDF extraction, parse_resume tool, and /resume endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentLoop
from app.agent.tools.parse_resume import (
    MAX_RESUME_FILE_BYTES,
    ParseResumeTool,
    ResumeExtractionError,
    ResumeParseError,
    extract_text_from_pdf,
    extract_text_from_upload,
    parse_resume_with_llm,
)
from app.agent.tools.registry import ToolRegistry
from app.api.deps import get_llm_provider
from app.config import Settings
from app.db.models import Resume as ResumeORM
from app.db.models import User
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
from app.schemas.resume import Resume


def _build_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF byte stream containing text readable by pypdf."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("latin-1")
            + stream_body
            + b"endstream\nendobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n").encode(
            "latin-1"
        )
    )
    return bytes(pdf)


class MockStructuredResumeLLM(LLMProvider):
    """Mock LLM capturing tool_choice and emitting scripted structured resume responses."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.tool_choices: list[dict[str, Any] | None] = []
        self.systems: list[str] = []

    @property
    def model_name(self) -> str:
        return "mock-claude-resume"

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
        self.systems.append(system)
        self.tool_choices.append(tool_choice)
        if not self._responses:
            raise AssertionError("MockStructuredResumeLLM ran out of scripted responses.")
        return self._responses.pop(0)


def _valid_resume_dict() -> dict[str, Any]:
    return {
        "name": "Riya Sharma",
        "email": "riya@example.com",
        "education": [
            {
                "institution": "IIIT Bangalore",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "dates": "2022 - 2026",
                "gpa": "8.9/10",
            }
        ],
        "skills": ["Python", "PyTorch", "python", "FastAPI", "PostgreSQL"],
        "experience": [
            {
                "company": "DataLabs",
                "role": "ML Research Intern",
                "dates": "May 2025 - Aug 2025",
                "bullets": ["Built RAG evaluation harness in Python and FastAPI."],
            }
        ],
        "projects": [
            {
                "name": "Career Copilot",
                "description": "Agentic job assistant",
                "technologies": ["Python", "Claude", "Postgres"],
                "bullets": ["Implemented tool-use loop with Pydantic schemas."],
            }
        ],
    }


def _forced_resume_tool_response(payload: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolUseBlock(id="tu_parse_1", name="submit_parsed_resume", input=payload)],
        raw_content_blocks=[
            {
                "type": "tool_use",
                "id": "tu_parse_1",
                "name": "submit_parsed_resume",
                "input": payload,
            }
        ],
        stop_reason="tool_use",
        usage=TokenUsage(input_tokens=120, output_tokens=80),
        model="mock-claude-resume",
    )


def test_resume_schema_deduplicates_skills() -> None:
    """Resume validator cleans whitespace and deduplicates skills case-insensitively."""
    parsed = Resume.model_validate(_valid_resume_dict())
    assert parsed.skills == ["Python", "PyTorch", "FastAPI", "PostgreSQL"]
    assert parsed.education[0].institution == "IIIT Bangalore"
    assert parsed.experience[0].company == "DataLabs"


def test_pdf_and_upload_extraction() -> None:
    """Valid PDF bytes extract text cleanly and invalid uploads raise ResumeExtractionError."""
    sample = "Riya Sharma - Machine Learning Intern candidate with Python and PyTorch experience."
    pdf_bytes = _build_minimal_pdf(sample)

    extracted = extract_text_from_pdf(pdf_bytes)
    assert "Riya Sharma" in extracted
    assert "PyTorch" in extracted

    text_from_upload, ct = extract_text_from_upload(
        filename="riya_resume.pdf",
        content_type="application/pdf",
        data=pdf_bytes,
    )
    assert ct == "application/pdf"
    assert "Riya Sharma" in text_from_upload

    with pytest.raises(ResumeExtractionError, match="readable PDF"):
        extract_text_from_pdf(b"not-a-pdf")

    with pytest.raises(ResumeExtractionError, match="Unsupported resume format"):
        extract_text_from_upload(
            filename="photo.png", content_type="image/png", data=b"\x89PNG\r\n"
        )

    with pytest.raises(ResumeExtractionError, match="maximum allowed size"):
        extract_text_from_upload(
            filename="huge.txt",
            content_type="text/plain",
            data=b"x" * (MAX_RESUME_FILE_BYTES + 1),
        )


async def test_parse_resume_with_llm_forces_tool_and_retries_invalid_output() -> None:
    """parse_resume_with_llm forces submit_parsed_resume and self-corrects on schema error."""
    bad_payload = {"education": [{"institution": ""}], "skills": ["Python"]}
    good_payload = _valid_resume_dict()
    llm = MockStructuredResumeLLM(
        [
            _forced_resume_tool_response(bad_payload),
            _forced_resume_tool_response(good_payload),
        ]
    )

    parsed = await parse_resume_with_llm(
        resume_text="Riya Sharma, B.Tech CS IIIT Bangalore, Python, PyTorch, FastAPI.",
        llm=llm,
    )

    assert parsed.name == "Riya Sharma"
    assert llm.tool_choices[0] == {"type": "tool", "name": "submit_parsed_resume"}
    assert len(llm.tool_choices) == 2

    failing_llm = MockStructuredResumeLLM(
        [
            _forced_resume_tool_response(bad_payload),
            _forced_resume_tool_response(bad_payload),
        ]
    )
    with pytest.raises(ResumeParseError):
        await parse_resume_with_llm(
            resume_text="Riya Sharma, B.Tech CS IIIT Bangalore, Python, PyTorch, FastAPI.",
            llm=failing_llm,
            max_retries=1,
        )


async def test_parse_resume_tool_inside_agent_loop_persists_and_injects_context(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Running parse_resume via AgentLoop saves active resume and injects it on next turn."""
    user = User(external_id="resume-student")
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    raw_resume = "Riya Sharma | riya@example.com | Skills: Python, PyTorch, FastAPI, Postgres"
    llm = MockStructuredResumeLLM(
        [
            # Turn 1, Step 1: Agent decides to call parse_resume tool
            LLMResponse(
                tool_calls=[
                    ToolUseBlock(
                        id="tu_loop_1",
                        name="parse_resume",
                        input={"resume_text": raw_resume},
                    )
                ],
                raw_content_blocks=[
                    {
                        "type": "tool_use",
                        "id": "tu_loop_1",
                        "name": "parse_resume",
                        "input": {"resume_text": raw_resume},
                    }
                ],
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=40, output_tokens=20),
            ),
            # Turn 1, inside ParseResumeTool: forced structured extraction
            _forced_resume_tool_response(_valid_resume_dict()),
            # Turn 1, Step 2: Final assistant answer
            LLMResponse(
                text="I parsed and saved your resume, Riya!",
                raw_content_blocks=[
                    {"type": "text", "text": "I parsed and saved your resume, Riya!"}
                ],
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=50, output_tokens=15),
            ),
            # Turn 2, Step 1: Subsequent turn receives active resume in system prompt
            LLMResponse(
                text="Based on your resume, you have Python, PyTorch, FastAPI, and PostgreSQL.",
                raw_content_blocks=[
                    {
                        "type": "text",
                        "text": (
                            "Based on your resume, you have Python, PyTorch, FastAPI, "
                            "and PostgreSQL."
                        ),
                    }
                ],
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=60, output_tokens=20),
            ),
        ]
    )

    registry = ToolRegistry()
    registry.register(ParseResumeTool())
    loop = AgentLoop(llm=llm, registry=registry, settings=test_settings)

    turn1 = await loop.run(
        db=db_session,
        user=user,
        user_message=f"Here is my resume:\n{raw_resume}",
    )
    assert turn1.status == "completed"
    assert turn1.tool_calls[0].name == "parse_resume"
    assert turn1.tool_calls[0].status == "success"

    turn2 = await loop.run(
        db=db_session,
        user=user,
        user_message="What skills are on my resume?",
        session_id=turn1.session_id,
    )
    assert turn2.status == "completed"
    assert "Active Parsed Resume" in llm.systems[-1]
    assert "Riya Sharma" in llm.systems[-1]


async def test_resume_upload_and_get_endpoints(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """POST /resume accepts PDF, form text, and JSON; GET /resume returns active resume."""
    secured = test_settings.model_copy(update={"api_key": SecretStr("resume-key")})
    app = create_app(secured)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    mock_llm = MockStructuredResumeLLM(
        [
            _forced_resume_tool_response(_valid_resume_dict()),
            _forced_resume_tool_response({**_valid_resume_dict(), "name": "Riya Updated"}),
        ]
    )
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm

    headers = {"X-API-Key": "resume-key", "X-User-Id": "candidate-1"}
    pdf_bytes = _build_minimal_pdf(
        "Riya Sharma riya@example.com Python PyTorch FastAPI DataLabs ML Intern"
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Missing resume initially -> 404
        empty_get = await client.get("/resume", headers=headers)
        assert empty_get.status_code == 404

        # Upload PDF -> 201
        pdf_resp = await client.post(
            "/resume",
            headers=headers,
            files={"file": ("riya.pdf", pdf_bytes, "application/pdf")},
        )
        assert pdf_resp.status_code == 201
        pdf_data = pdf_resp.json()
        assert pdf_data["parsed"]["name"] == "Riya Sharma"
        assert pdf_data["is_active"] is True
        first_id = pdf_data["resume_id"]

        # Upload JSON text -> 201 and deactivates first resume
        json_resp = await client.post(
            "/resume",
            headers=headers,
            json={
                "resume_text": (
                    "Riya Updated | riya@example.com | Python, PyTorch, FastAPI, Postgres"
                ),
                "filename": "updated.txt",
            },
        )
        assert json_resp.status_code == 201
        assert json_resp.json()["parsed"]["name"] == "Riya Updated"

        # GET /resume returns latest active resume
        get_resp = await client.get("/resume", headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.json()["parsed"]["name"] == "Riya Updated"
        assert get_resp.json()["resume_id"] != first_id

        # Bad upload -> 400
        bad_resp = await client.post(
            "/resume",
            headers=headers,
            files={"file": ("corrupt.pdf", b"bad-pdf-data", "application/pdf")},
        )
        assert bad_resp.status_code == 400

    rows = (await db_session.execute(select(ResumeORM))).scalars().all()
    assert len(rows) == 2
    assert sum(1 for r in rows if r.is_active) == 1
