"""Tests for ORM models, constraints, and Alembic migrations."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Application,
    ApplicationStatus,
    Base,
    Job,
    Memory,
    MemoryType,
    Message,
    Resume,
    Session,
    ToolCall,
    ToolCallStatus,
    User,
)

EXPECTED_TABLES = {
    "users",
    "resumes",
    "sessions",
    "messages",
    "tool_calls",
    "memories",
    "jobs",
    "applications",
}


def test_all_expected_tables_registered() -> None:
    """All required portfolio tables exist in SQLAlchemy metadata."""
    assert EXPECTED_TABLES.issubset(set(Base.metadata.tables.keys()))


async def test_orm_crud_and_application_uniqueness(db_session: AsyncSession) -> None:
    """Verify ORM persistence across all 8 tables and unique (user, job) constraint."""
    user = User(external_id="student-001", email="student@example.com", name="Aarav")
    db_session.add(user)
    await db_session.flush()

    resume = Resume(
        user_id=user.id,
        filename="resume.pdf",
        content_type="application/pdf",
        raw_text="Python, PyTorch, FastAPI",
        parsed_data={"skills": ["Python", "PyTorch", "FastAPI"]},
    )
    session = Session(user_id=user.id, title="ML Internship Search", prompt_version="v1")
    job = Job(
        external_id="job-ml-blr-001",
        title="Machine Learning Intern",
        company="Acme AI",
        location="Bengaluru, India",
        is_remote=False,
        job_type="internship",
        description="Build and evaluate LLM workflows.",
        required_skills=["Python", "PyTorch"],
        preferred_skills=["FastAPI"],
    )
    db_session.add_all([resume, session, job])
    await db_session.flush()

    message = Message(
        session_id=session.id,
        sequence=1,
        role="user",
        content="Find ML internships in Bangalore",
    )
    db_session.add(message)
    await db_session.flush()

    tool_call = ToolCall(
        session_id=session.id,
        message_id=message.id,
        request_id="req-123",
        step=1,
        name="search_jobs",
        args={"query": "ML intern", "location": "Bangalore", "limit": 5},
        result={"count": 1},
        status=ToolCallStatus.SUCCESS.value,
        latency_ms=14,
        tokens=120,
    )
    memory = Memory(
        user_id=user.id,
        session_id=session.id,
        memory_type=MemoryType.PROFILE.value,
        structured_data={"target_roles": ["ML Intern"], "locations": ["Bangalore"]},
    )
    application = Application(
        user_id=user.id,
        job_id=job.id,
        status=ApplicationStatus.SAVED.value,
        notes="Strong match on PyTorch.",
    )
    db_session.add_all([tool_call, memory, application])
    await db_session.commit()

    saved_app = (
        await db_session.execute(
            select(Application).where(
                Application.user_id == user.id,
                Application.job_id == job.id,
            )
        )
    ).scalar_one()
    assert saved_app.status == "saved"

    duplicate_app = Application(
        user_id=user.id,
        job_id=job.id,
        status=ApplicationStatus.APPLIED.value,
    )
    db_session.add(duplicate_app)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


def test_alembic_upgrade_and_downgrade(tmp_path: Path) -> None:
    """Alembic 0001 migration cleanly upgrades, inspects all tables, and downgrades."""
    db_file = tmp_path / "migration_test.db"
    async_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    sync_url = f"sqlite:///{db_file.as_posix()}"

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", async_url)

    command.upgrade(alembic_cfg, "head")

    sync_engine = create_engine(sync_url)
    try:
        tables = set(inspect(sync_engine).get_table_names())
        assert EXPECTED_TABLES.issubset(tables)
        assert "alembic_version" in tables

        app_uniques = inspect(sync_engine).get_unique_constraints("applications")
        assert any(set(uc["column_names"]) == {"user_id", "job_id"} for uc in app_uniques)
    finally:
        sync_engine.dispose()

    command.downgrade(alembic_cfg, "base")

    sync_engine = create_engine(sync_url)
    try:
        remaining = set(inspect(sync_engine).get_table_names())
        assert EXPECTED_TABLES.isdisjoint(remaining)
    finally:
        sync_engine.dispose()

    command.upgrade(alembic_cfg, "head")
