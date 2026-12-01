"""Tests for draft_cover_letter grounding checks and application tracking tools/API."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.applications import (
    ListApplicationsTool,
    SaveApplicationTool,
    UpdateApplicationTool,
)
from app.agent.tools.cover_letter import DraftCoverLetterTool, verify_cover_letter_grounding
from app.agent.tools.helpers import ToolLookupError
from app.agent.tools.parse_resume import save_user_resume
from app.agent.tools.registry import ToolContext, build_default_registry
from app.config import Settings
from app.db.models import Application, ApplicationStatus, Job, User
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
from app.schemas.applications import (
    ListApplicationsInput,
    SaveApplicationInput,
    UpdateApplicationInput,
)
from app.schemas.cover_letter import DraftCoverLetterInput
from app.schemas.resume import EducationItem, ExperienceItem, ProjectItem, Resume


class MockCoverLetterLLM(LLMProvider):
    """Mock LLM returning scripted submit_cover_letter tool payloads."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.last_tool_choice: dict[str, Any] | None = None

    @property
    def model_name(self) -> str:
        return "mock-claude-cl"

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
        self.last_tool_choice = tool_choice
        return LLMResponse(
            tool_calls=[
                ToolUseBlock(id="tu_cl_1", name="submit_cover_letter", input=self._payload)
            ],
            raw_content_blocks=[
                {
                    "type": "tool_use",
                    "id": "tu_cl_1",
                    "name": "submit_cover_letter",
                    "input": self._payload,
                }
            ],
            stop_reason="tool_use",
            usage=TokenUsage(input_tokens=80, output_tokens=90),
            model="mock-claude-cl",
        )


def _sample_resume() -> Resume:
    return Resume(
        name="Ananya Rao",
        email="ananya@example.com",
        education=[
            EducationItem(
                institution="NIT Surathkal",
                degree="B.Tech",
                field_of_study="Computer Science",
                dates="2022 - 2026",
            )
        ],
        skills=["Python", "PyTorch", "FastAPI", "PostgreSQL"],
        experience=[
            ExperienceItem(
                company="FinPulse",
                role="Backend Intern",
                dates="May 2025 - Jul 2025",
                bullets=["Built FastAPI services backed by PostgreSQL."],
            )
        ],
        projects=[
            ProjectItem(
                name="PaperFinder",
                technologies=["Python", "PyTorch"],
                bullets=["Built semantic search over academic abstracts."],
            )
        ],
    )


def _sample_job(job_id: uuid.UUID | None = None) -> Job:
    return Job(
        id=job_id or uuid.uuid4(),
        external_id="job-sample",
        title="Machine Learning Intern",
        company="Krutrim Labs",
        location="Bengaluru, India",
        is_remote=False,
        job_type="internship",
        description="Build LLM and ML pipelines.",
        required_skills=["Python", "PyTorch", "Docker"],
        preferred_skills=["Kubernetes", "FastAPI"],
    )


def test_grounding_post_check_passes_grounded_draft() -> None:
    """Grounded draft citing only resume facts and learning aspirations passes with 0 issues."""
    resume = _sample_resume()
    job = _sample_job()
    grounded_body = (
        "Dear Hiring Team,\n\n"
        "I am applying for the Machine Learning Intern role at Krutrim Labs. "
        "As a B.Tech student at NIT Surathkal and former Backend Intern at FinPulse, "
        "I built FastAPI services backed by PostgreSQL and developed PaperFinder using "
        "Python and PyTorch. I am eager to learn Docker and Kubernetes while contributing "
        "to your team.\n\nSincerely,\nAnanya Rao"
    )

    issues = verify_cover_letter_grounding(body=grounded_body, resume=resume, job=job)
    assert issues == []


def test_grounding_post_check_flags_ungrounded_skills_orgs_and_metrics() -> None:
    """Post-check flags hallucinated skills, companies/universities, and numeric claims."""
    resume = _sample_resume()
    job = _sample_job()
    hallucinated_body = (
        "I graduated from Stanford University and worked at Google for 4 years. "
        "I deployed distributed microservices with Kubernetes and Rust, reducing latency by 85%."
    )

    issues = verify_cover_letter_grounding(body=hallucinated_body, resume=resume, job=job)
    categories = {issue.category for issue in issues}
    claims_lower = {issue.claim.lower() for issue in issues}

    assert {"skill", "organization", "metric"}.issubset(categories)
    assert "kubernetes" in claims_lower
    assert "rust" in claims_lower
    assert "4 years" in claims_lower
    assert "85%" in claims_lower
    assert any("stanford" in c for c in claims_lower)
    assert any("google" in c for c in claims_lower)


async def test_draft_cover_letter_tool_returns_grounding_flags(
    db_session: AsyncSession,
) -> None:
    """DraftCoverLetterTool resolves active resume & job, forces schema, and flags issues."""
    await seed_jobs(db_session)
    user = User(external_id="cl-user")
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    resume = _sample_resume()
    await save_user_resume(
        db=db_session,
        user_id=user.id,
        raw_text="Ananya Rao NIT Surathkal FinPulse Python PyTorch FastAPI PostgreSQL",
        parsed=resume,
    )
    await db_session.commit()

    job = (await db_session.execute(select(Job).limit(1))).scalar_one()
    llm = MockCoverLetterLLM(
        {
            "subject": f"Application for {job.title}",
            "body": (
                f"I am excited to apply for {job.title} at {job.company}. "
                "At FinPulse, I built APIs with Python, FastAPI, and PostgreSQL, and I have "
                "3 years of production Terraform experience."
            ),
            "grounded_facts_used": ["FinPulse Backend Intern", "Python", "FastAPI"],
        }
    )

    tool = DraftCoverLetterTool()
    ctx = ToolContext(
        db=db_session,
        user_id=user.id,
        session_id=user.id,
        request_id="req-cl-1",
        llm=llm,
    )
    result = await tool.execute(
        DraftCoverLetterInput(job_id=str(job.id), tone="concise"),
        ctx,
    )

    assert llm.last_tool_choice == {"type": "tool", "name": "submit_cover_letter"}
    assert result.is_grounded is False
    assert any(i.claim.lower() == "terraform" for i in result.ungrounded_claims)
    assert any("3 years" in i.claim.lower() for i in result.ungrounded_claims)


async def test_application_tools_idempotency_and_ownership(
    db_session: AsyncSession,
) -> None:
    """save_application is idempotent per (user, job); update/list respect ownership."""
    await seed_jobs(db_session)
    user_a = User(external_id="app-user-a")
    user_b = User(external_id="app-user-b")
    db_session.add_all([user_a, user_b])
    await db_session.commit()
    await db_session.refresh(user_a)
    await db_session.refresh(user_b)

    jobs = list((await db_session.execute(select(Job).limit(2))).scalars().all())
    save_tool = SaveApplicationTool()
    list_tool = ListApplicationsTool()
    update_tool = UpdateApplicationTool()

    ctx_a = ToolContext(db=db_session, user_id=user_a.id, session_id=user_a.id, request_id="r1")
    ctx_b = ToolContext(db=db_session, user_id=user_b.id, session_id=user_b.id, request_id="r2")

    # 1. First save creates row
    first = await save_tool.execute(
        SaveApplicationInput(
            job_id=jobs[0].external_id or str(jobs[0].id),
            status=ApplicationStatus.SAVED,
            notes="Shortlisted",
        ),
        ctx_a,
    )
    assert first.created is True
    assert first.status == ApplicationStatus.SAVED
    assert first.applied_at is None

    # 2. Second save for same user + same job updates existing row (idempotent!)
    second = await save_tool.execute(
        SaveApplicationInput(
            job_id=str(jobs[0].id),
            status=ApplicationStatus.APPLIED,
            notes="Submitted via portal",
            cover_letter="Dear Team...",
        ),
        ctx_a,
    )
    assert second.created is False
    assert second.id == first.id
    assert second.status == ApplicationStatus.APPLIED
    assert second.notes == "Submitted via portal"
    assert second.has_cover_letter is True
    assert second.applied_at is not None

    # 3. Different user saving the same job creates their own separate record
    user_b_save = await save_tool.execute(
        SaveApplicationInput(job_id=str(jobs[0].id), status=ApplicationStatus.SAVED),
        ctx_b,
    )
    assert user_b_save.created is True
    assert user_b_save.id != first.id

    total_rows = (await db_session.execute(select(func.count(Application.id)))).scalar_one()
    assert total_rows == 2

    # 4. update_application transitions status and rejects cross-user access
    updated = await update_tool.execute(
        UpdateApplicationInput(id=first.id, status=ApplicationStatus.INTERVIEW, notes="Round 1"),
        ctx_a,
    )
    assert updated.status == ApplicationStatus.INTERVIEW
    assert updated.notes == "Round 1"

    with pytest.raises(ToolLookupError):
        await update_tool.execute(
            UpdateApplicationInput(id=first.id, status=ApplicationStatus.OFFER),
            ctx_b,
        )

    # 5. list_applications filters cleanly by status
    await save_tool.execute(
        SaveApplicationInput(job_id=str(jobs[1].id), status=ApplicationStatus.SAVED),
        ctx_a,
    )
    all_a = await list_tool.execute(ListApplicationsInput(), ctx_a)
    assert all_a.total == 2
    interview_a = await list_tool.execute(
        ListApplicationsInput(status=ApplicationStatus.INTERVIEW), ctx_a
    )
    assert interview_a.total == 1
    assert interview_a.applications[0].id == first.id


async def test_get_applications_endpoint_and_default_registry(
    test_settings: Settings,
    db_session: AsyncSession,
) -> None:
    """GET /applications enforces auth, filters by status, and registry exposes all 7 tools."""
    assert set(build_default_registry().list_names()) == {
        "parse_resume",
        "search_jobs",
        "skill_gap",
        "draft_cover_letter",
        "save_application",
        "list_applications",
        "update_application",
    }

    await seed_jobs(db_session)
    secured = test_settings.model_copy(update={"api_key": SecretStr("app-secret")})
    app = create_app(secured)

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db

    user = User(external_id="api-applicant")
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    job = (await db_session.execute(select(Job).limit(1))).scalar_one()
    await SaveApplicationTool().execute(
        SaveApplicationInput(job_id=str(job.id), status=ApplicationStatus.APPLIED, notes="Sent"),
        ToolContext(db=db_session, user_id=user.id, session_id=user.id, request_id="seed-app"),
    )
    await db_session.commit()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        unauth = await client.get("/applications")
        assert unauth.status_code == 401

        headers = {"X-API-Key": "app-secret", "X-User-Id": "api-applicant"}
        ok_resp = await client.get("/applications", headers=headers)
        assert ok_resp.status_code == 200
        assert ok_resp.json()["total"] == 1
        assert ok_resp.json()["applications"][0]["status"] == "applied"

        filtered_empty = await client.get("/applications?status=offer", headers=headers)
        assert filtered_empty.status_code == 200
        assert filtered_empty.json()["total"] == 0

        bad_status = await client.get("/applications?status=ghosted", headers=headers)
        assert bad_status.status_code == 422
