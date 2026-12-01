"""Tests for 200+ job seeding, search_jobs backend, and skill_gap analysis."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentLoop
from app.agent.tools.parse_resume import save_user_resume
from app.agent.tools.registry import ToolContext, ToolRegistry, build_default_registry
from app.agent.tools.search_jobs import JobSearchBackend, SearchJobsTool
from app.agent.tools.skill_gap import SkillGapTool
from app.config import Settings
from app.db.models import Job, User
from app.db.seed_jobs import load_seed_jobs, seed_jobs
from app.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
)
from app.schemas.jobs import JobSchema, SearchJobsInput, SkillGapInput
from app.schemas.resume import ExperienceItem, ProjectItem, Resume


class MockVectorBackend(JobSearchBackend):
    """Stub semantic backend proving JobSearchBackend is swappable cleanly."""

    name = "mock_vector"

    async def search(
        self,
        *,
        db: AsyncSession,
        query: str,
        location: str | None = None,
        remote: bool | None = None,
        limit: int = 10,
    ) -> list[JobSchema]:
        job = (await db.execute(select(Job).limit(1))).scalar_one()
        return [
            JobSchema(
                id=job.id,
                external_id=job.external_id,
                title=job.title,
                company=job.company,
                location=job.location,
                is_remote=job.is_remote,
                job_type=job.job_type,
                description=job.description,
                required_skills=list(job.required_skills),
                preferred_skills=list(job.preferred_skills),
                relevance_score=0.99,
            )
        ]


class ScriptedCareerLLM(LLMProvider):
    """Mock LLM driving search_jobs + skill_gap + graceful error recovery."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    @property
    def model_name(self) -> str:
        return "mock-claude"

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
        return self._responses.pop(0)


async def _setup_user(db_session: AsyncSession) -> User:
    user = User(external_id="job-seeker-1")
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user


async def test_seed_jobs_loads_over_200_and_is_idempotent(db_session: AsyncSession) -> None:
    """Seed script loads 200+ jobs and re-running updates without creating duplicates."""
    records = load_seed_jobs()
    assert len(records) >= 200

    inserted1, updated1 = await seed_jobs(db_session)
    assert inserted1 == len(records)
    assert updated1 == 0

    inserted2, updated2 = await seed_jobs(db_session)
    assert inserted2 == 0
    assert updated2 == len(records)

    total = (await db_session.execute(select(func.count(Job.id)))).scalar_one()
    assert total == len(records)


async def test_search_jobs_filters_by_query_location_aliases_and_remote(
    db_session: AsyncSession,
) -> None:
    """search_jobs matches Bangalore/Bengaluru aliases, keywords, remote flag, and limit."""
    await seed_jobs(db_session)
    user = await _setup_user(db_session)
    tool = SearchJobsTool()
    ctx = ToolContext(
        db=db_session,
        user_id=user.id,
        session_id=user.id,
        request_id="req-search-1",
    )

    blr_results = await tool.execute(
        SearchJobsInput(query="ML internship PyTorch", location="Bangalore", limit=5),
        ctx,
    )
    assert blr_results.backend == "sql_keyword"
    assert len(blr_results.jobs) == 5
    assert all(
        "bengaluru" in j.location.lower() or "bangalore" in j.location.lower()
        for j in blr_results.jobs
    )
    assert any("machine learning intern" in j.title.lower() for j in blr_results.jobs)
    scores = [j.relevance_score for j in blr_results.jobs]
    assert scores == sorted(scores, reverse=True)

    remote_results = await tool.execute(
        SearchJobsInput(query="Python FastAPI", remote=True, limit=10),
        ctx,
    )
    assert len(remote_results.jobs) > 0
    assert all(j.is_remote is True for j in remote_results.jobs)

    onsite_results = await tool.execute(
        SearchJobsInput(query="Python FastAPI", remote=False, limit=10),
        ctx,
    )
    assert len(onsite_results.jobs) > 0
    assert all(j.is_remote is False for j in onsite_results.jobs)


async def test_search_jobs_supports_swappable_backend(db_session: AsyncSession) -> None:
    """Swapping JobSearchBackend preserves the search_jobs tool contract."""
    await seed_jobs(db_session)
    user = await _setup_user(db_session)
    tool = SearchJobsTool(backend=MockVectorBackend())
    ctx = ToolContext(
        db=db_session,
        user_id=user.id,
        session_id=user.id,
        request_id="req-search-vec",
    )

    out = await tool.execute(SearchJobsInput(query="ML intern", limit=3), ctx)
    assert out.backend == "mock_vector"
    assert out.total_returned == 1
    assert out.jobs[0].relevance_score == 0.99


async def test_skill_gap_matching_aliases_prioritization_and_active_resume_fallback(
    db_session: AsyncSession,
) -> None:
    """skill_gap normalizes aliases, prioritizes required gaps, and reads active resume."""
    await seed_jobs(db_session)
    user = await _setup_user(db_session)

    target_job = (
        await db_session.execute(
            select(Job).where(Job.title.ilike("%LLM & AI Agents Engineering Intern%")).limit(1)
        )
    ).scalar_one()
    # Expected required: Python, FastAPI, LLM, PostgreSQL
    # Expected preferred: Anthropic Claude, Docker, Pydantic, PyTorch

    resume = Resume(
        name="Kabir Verma",
        skills=["Python", "Postgres", "FastAPI"],  # "Postgres" aliases to "PostgreSQL"
        experience=[
            ExperienceItem(
                company="StartupX",
                role="Backend Intern",
                bullets=["Containerized APIs with Docker and wrote unit tests."],
            )
        ],
        projects=[
            ProjectItem(
                name="Agent Box",
                technologies=["Pydantic"],
                bullets=["Built tool schemas."],
            )
        ],
    )
    await save_user_resume(
        db=db_session,
        user_id=user.id,
        raw_text="Kabir Verma Python Postgres FastAPI Docker Pydantic",
        parsed=resume,
    )
    await db_session.commit()

    tool = SkillGapTool()
    ctx = ToolContext(
        db=db_session,
        user_id=user.id,
        session_id=user.id,
        request_id="req-gap-1",
    )

    # Explicit resume call
    gap = await tool.execute(
        SkillGapInput(resume=resume, job_id=str(target_job.id)),
        ctx,
    )
    # Matched: Python, FastAPI, PostgreSQL (3/4 required), Docker, Pydantic (2/4 preferred)
    assert set(gap.matched) == {"Python", "FastAPI", "PostgreSQL", "Docker", "Pydantic"}
    assert "LLM" in gap.missing
    # Required missing ("LLM") must precede preferred missing ("Anthropic Claude", "PyTorch")
    assert gap.priority_to_learn[0] == "LLM"
    # Score: 75 * (3/4) + 25 * (2/4) = 56.25 + 12.5 = 68.75 -> 69
    assert gap.estimated_fit_score == 69

    # Fallback via external_id and omitted resume
    gap_fallback = await tool.execute(
        SkillGapInput(job_id=target_job.external_id or ""),
        ctx,
    )
    assert gap_fallback.job_id == target_job.id
    assert gap_fallback.estimated_fit_score == 69


async def test_agent_loop_handles_missing_job_id_in_skill_gap_safely(
    db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Calling skill_gap with a nonexistent job_id returns tool error without crashing."""
    await seed_jobs(db_session)
    user = await _setup_user(db_session)
    resume = Resume(name="Asha", skills=["Python", "PyTorch"])

    llm = ScriptedCareerLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolUseBlock(
                        id="tu_gap_bad",
                        name="skill_gap",
                        input={"resume": resume.model_dump(), "job_id": "nonexistent-job-999"},
                    )
                ],
                raw_content_blocks=[
                    {
                        "type": "tool_use",
                        "id": "tu_gap_bad",
                        "name": "skill_gap",
                        "input": {
                            "resume": resume.model_dump(),
                            "job_id": "nonexistent-job-999",
                        },
                    }
                ],
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=30, output_tokens=20),
            ),
            LLMResponse(
                text="That job ID was not found; let me search available roles instead.",
                raw_content_blocks=[
                    {
                        "type": "text",
                        "text": "That job ID was not found; let me search available roles instead.",
                    }
                ],
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=40, output_tokens=15),
            ),
        ]
    )

    registry: ToolRegistry = build_default_registry()
    assert {"parse_resume", "search_jobs", "skill_gap"}.issubset(set(registry.list_names()))

    loop = AgentLoop(llm=llm, registry=registry, settings=test_settings)
    result = await loop.run(db=db_session, user=user, user_message="Check my fit for job 999")

    assert result.status == "completed"
    assert result.tool_calls[0].name == "skill_gap"
    assert result.tool_calls[0].status == "error"
    assert "not found" in result.reply.lower()
