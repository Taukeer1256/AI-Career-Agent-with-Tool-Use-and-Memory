"""End-to-end workflow tests exercising PDF upload, multi-tool chat, memory, and SSE."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_llm_provider
from app.config import Settings
from app.db.models import Message, ToolCall, ToolCallStatus, User
from app.db.seed_jobs import seed_jobs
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


def _make_pdf_bytes(text: str) -> bytes:
    """Create a minimal single-page PDF readable by pypdf."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"endstream\nendobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(buf)


def _tool_resp(
    call_id: str,
    name: str,
    tool_input: dict[str, Any],
    *,
    tokens: tuple[int, int] = (40, 25),
) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolUseBlock(id=call_id, name=name, input=tool_input)],
        raw_content_blocks=[{"type": "tool_use", "id": call_id, "name": name, "input": tool_input}],
        stop_reason="tool_use",
        usage=TokenUsage(input_tokens=tokens[0], output_tokens=tokens[1]),
        model="mock-claude-e2e",
        latency_ms=15,
    )


def _text_resp(text: str, *, tokens: tuple[int, int] = (50, 30)) -> LLMResponse:
    return LLMResponse(
        text=text,
        raw_content_blocks=[{"type": "text", "text": text}],
        stop_reason="end_turn",
        usage=TokenUsage(input_tokens=tokens[0], output_tokens=tokens[1]),
        model="mock-claude-e2e",
        latency_ms=12,
    )


class JourneyE2ELLM(LLMProvider):
    """Stateful mocked LLM simulating full multi-tool career workflows + memory extraction."""

    def __init__(self) -> None:
        self.turn = 0
        self.recorded_systems: list[str] = []
        self.last_found_job_id: str | None = None
        self.last_application_id: str | None = None

    @property
    def model_name(self) -> str:
        return "mock-claude-e2e"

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
        forced = tool_choice.get("name") if tool_choice else None

        if forced == "submit_parsed_resume":
            return _tool_resp(
                "tu_resume_parse",
                "submit_parsed_resume",
                {
                    "name": "Meera Nair",
                    "email": "meera@example.com",
                    "education": [
                        {
                            "institution": "BMS College of Engineering",
                            "degree": "B.E.",
                            "field_of_study": "Computer Science",
                            "dates": "2022 - 2026",
                        }
                    ],
                    "skills": ["Python", "PyTorch", "FastAPI", "PostgreSQL", "Docker"],
                    "experience": [
                        {
                            "company": "FinSight",
                            "role": "Software Intern",
                            "dates": "May 2025 - Jul 2025",
                            "bullets": [
                                "Built FastAPI endpoints and PostgreSQL analytics queries."
                            ],
                        }
                    ],
                    "projects": [
                        {
                            "name": "AgentEval",
                            "technologies": ["Python", "PyTorch", "Docker"],
                            "bullets": ["Evaluated tool-calling reliability across 50 prompts."],
                        }
                    ],
                },
            )

        if forced == "submit_cover_letter":
            return _tool_resp(
                "tu_cl",
                "submit_cover_letter",
                {
                    "subject": "Application for Machine Learning Intern",
                    "body": (
                        "Dear Hiring Team,\n\n"
                        "I am applying for the Machine Learning Intern role. As a Computer Science "
                        "student at BMS College of Engineering and former Software Intern at "
                        "FinSight, I built FastAPI endpoints backed by PostgreSQL and created "
                        "AgentEval using Python, PyTorch, and Docker.\n\nSincerely,\nMeera Nair"
                    ),
                    "grounded_facts_used": [
                        "BMS College of Engineering",
                        "FinSight Software Intern",
                        "Python, PyTorch, FastAPI, PostgreSQL, Docker",
                    ],
                },
            )

        if forced == "submit_user_profile":
            return _tool_resp(
                "tu_prof",
                "submit_user_profile",
                {
                    "target_roles": ["ML Intern"],
                    "preferred_locations": ["Bangalore"],
                    "skills": ["Python", "PyTorch", "FastAPI", "PostgreSQL", "Docker"],
                    "experience_level": "student",
                },
            )

        if forced == "submit_session_summary":
            return _tool_resp(
                "tu_sum",
                "submit_session_summary",
                {
                    "summary": (
                        "Meera Nair uploaded her resume, searched ML internships in Bangalore, "
                        "evaluated skill gaps, drafted a grounded cover letter, and saved an "
                        "application."
                    )
                },
            )

        # Agent loop turns: inspect latest tool_result if any to chain real job_id / app_id.
        last_content = messages[-1].content
        if (
            isinstance(last_content, list)
            and last_content
            and last_content[0].get("type") == "tool_result"
        ):
            payload = json.loads(last_content[0]["content"])
            if "jobs" in payload and payload["jobs"]:
                self.last_found_job_id = payload["jobs"][0]["id"]
                return _tool_resp(
                    "tu_gap_1",
                    "skill_gap",
                    {"job_id": self.last_found_job_id},
                )
            if "estimated_fit_score" in payload:
                return _tool_resp(
                    "tu_cl_1",
                    "draft_cover_letter",
                    {"job_id": self.last_found_job_id or "", "tone": "professional"},
                )
            if "is_grounded" in payload:
                return _tool_resp(
                    "tu_save_1",
                    "save_application",
                    {
                        "job_id": self.last_found_job_id or "",
                        "status": "saved",
                        "notes": "Strong fit after skill gap check.",
                        "cover_letter": payload["body"],
                    },
                )
            if "created" in payload and "id" in payload:
                self.last_application_id = payload["id"]
                return _text_resp(
                    "I searched Bangalore ML internships, checked your skill gap, drafted a "
                    f"grounded cover letter, and saved application {self.last_application_id}."
                )
            if "applications" in payload and payload["applications"]:
                app_id = payload["applications"][0]["id"]
                return _tool_resp(
                    "tu_upd_1",
                    "update_application",
                    {"id": app_id, "status": "applied", "notes": "Submitted online!"},
                )
            if "status" in payload and payload["status"] == "applied":
                return _text_resp("Updated your application status to applied!")

        self.recorded_systems.append(system)
        self.turn += 1
        if self.turn == 1:
            return _tool_resp(
                "tu_search_1",
                "search_jobs",
                {"query": "ML internship", "location": "Bangalore", "limit": 3},
            )
        return _tool_resp("tu_list_1", "list_applications", {})


class ReliabilityE2ELLM(LLMProvider):
    """Mock LLM simulating hallucinated tool + invalid args + self-correction."""

    def __init__(self) -> None:
        self.step = 0

    @property
    def model_name(self) -> str:
        return "mock-claude-recovery"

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
        forced = tool_choice.get("name") if tool_choice else None
        if forced == "submit_user_profile":
            return _tool_resp("tu_p", "submit_user_profile", {"target_roles": ["Backend Intern"]})

        self.step += 1
        if self.step == 1:
            return _tool_resp("tu_bad_tool", "auto_apply_everywhere", {"city": "Bangalore"})
        if self.step == 2:
            return _tool_resp("tu_bad_args", "search_jobs", {"query": "", "limit": 999})
        if self.step == 3:
            return _tool_resp(
                "tu_good",
                "search_jobs",
                {"query": "Backend Python", "location": "Bangalore", "limit": 2},
            )
        return _text_resp("Recovered from tool errors and found Backend roles in Bangalore.")


async def test_e2e_full_student_career_journey(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """End-to-end journey: health -> PDF resume -> multi-tool chat -> memory -> new session."""
    await seed_jobs(db_session)

    e2e_settings = test_settings.model_copy(
        update={
            "api_key": SecretStr("e2e-secret"),
            "memory_summary_token_threshold": 150,
        }
    )
    app = create_app(e2e_settings)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    mock_llm = JourneyE2ELLM()
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm

    headers = {"X-API-Key": "e2e-secret", "X-User-Id": "meera-e2e"}
    pdf_bytes = _make_pdf_bytes(
        "Meera Nair meera@example.com BMS College Python PyTorch FastAPI PostgreSQL Docker"
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Health check
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 2. Upload PDF resume
        upload = await client.post(
            "/resume",
            headers=headers,
            files={"file": ("meera_resume.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        assert upload.json()["parsed"]["name"] == "Meera Nair"

        # 3. Session 1: search_jobs -> skill_gap -> draft_cover_letter -> save_application
        chat1 = await client.post(
            "/chat",
            headers={**headers, "X-Request-Id": "e2e-turn-1"},
            json={
                "message": (
                    "I want an ML internship in Bangalore. Find top roles, check skill gap, "
                    "draft a cover letter, and save the best job."
                )
            },
        )
        assert chat1.status_code == 200
        c1 = chat1.json()
        assert c1["status"] == "completed"
        assert c1["steps_taken"] == 5
        assert [tc["name"] for tc in c1["tool_calls"]] == [
            "search_jobs",
            "skill_gap",
            "draft_cover_letter",
            "save_application",
        ]
        assert all(tc["status"] == "success" for tc in c1["tool_calls"])

        # 4. Verify GET /applications and GET /memory
        apps_saved = await client.get("/applications?status=saved", headers=headers)
        assert apps_saved.status_code == 200
        assert apps_saved.json()["total"] == 1
        assert apps_saved.json()["applications"][0]["has_cover_letter"] is True

        mem = await client.get("/memory", headers=headers)
        assert mem.status_code == 200
        assert mem.json()["profile"]["target_roles"] == ["ML Intern"]
        assert "Meera Nair" in mem.json()["rolling_summary"]

        # 5. Session 2 (new session): verify profile, summary & resume injected; update -> applied
        chat2 = await client.post(
            "/chat",
            headers=headers,
            json={"message": "Mark my saved application as applied."},
        )
        assert chat2.status_code == 200
        assert chat2.json()["session_id"] != c1["session_id"]
        assert [tc["name"] for tc in chat2.json()["tool_calls"]] == [
            "list_applications",
            "update_application",
        ]

        s2_system = mock_llm.recorded_systems[1]
        assert "User Profile & Preferences" in s2_system
        assert "Previous Conversation Summary" in s2_system
        assert "Active Parsed Resume" in s2_system

        apps_applied = await client.get("/applications?status=applied", headers=headers)
        assert apps_applied.status_code == 200
        assert apps_applied.json()["total"] == 1

        # 6. Delete memory cleanly
        del_mem = await client.delete("/memory", headers=headers)
        assert del_mem.status_code == 200
        assert del_mem.json()["deleted_count"] == 2


async def test_e2e_reliability_recovery_and_sse_streaming(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """End-to-end HTTP test verifying self-correction after unknown tool & validation errors."""
    await seed_jobs(db_session)

    app = create_app(test_settings.model_copy(update={"api_key": SecretStr("rec-key")}))

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_provider] = lambda: ReliabilityE2ELLM()

    headers = {
        "X-API-Key": "rec-key",
        "X-User-Id": "recovery-student",
        "X-Request-Id": "e2e-recovery-1",
    }

    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        client.stream(
            "POST",
            "/chat",
            headers=headers,
            json={"message": "Find backend Python internships in Bangalore", "stream": True},
        ) as resp,
    ):
        assert resp.status_code == 200
        raw = (await resp.aread()).decode("utf-8")

    frames = [b for b in raw.strip().split("\n\n") if b.strip()]
    parsed = [
        (
            next(ln.split(":", 1)[1].strip() for ln in blk.splitlines() if ln.startswith("event:")),
            json.loads(
                next(
                    ln.split(":", 1)[1].strip() for ln in blk.splitlines() if ln.startswith("data:")
                )
            ),
        )
        for blk in frames
    ]

    assert parsed[0][0] == "session"
    assert parsed[-1][0] == "done"
    done = parsed[-1][1]
    assert done["status"] == "completed"
    assert [tc["status"] for tc in done["tool_calls"]] == [
        ToolCallStatus.UNKNOWN_TOOL.value,
        ToolCallStatus.VALIDATION_ERROR.value,
        ToolCallStatus.SUCCESS.value,
    ]

    session_uuid = uuid.UUID(done["session_id"])
    persisted_calls = (
        (
            await db_session.execute(
                select(ToolCall).where(ToolCall.session_id == session_uuid).order_by(ToolCall.step)
            )
        )
        .scalars()
        .all()
    )
    assert len(persisted_calls) == 3
    assert persisted_calls[0].request_id == "e2e-recovery-1"

    msg_count = (
        await db_session.execute(
            select(func.count(Message.id)).where(Message.session_id == session_uuid)
        )
    ).scalar_one()
    assert msg_count > 0

    user_row = (
        await db_session.execute(select(User).where(User.external_id == "recovery-student"))
    ).scalar_one()
    assert user_row is not None
