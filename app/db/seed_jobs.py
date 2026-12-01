"""Idempotent job catalog seed loader for Postgres and test databases."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Job
from app.db.session import build_async_engine, build_session_maker

logger = logging.getLogger(__name__)

DEFAULT_SEED_PATH = Path(__file__).resolve().parent / "data" / "jobs_seed.json"


def deterministic_job_uuid(external_id: str) -> uuid.UUID:
    """Derive a stable UUID from an external_id so seeds are deterministic across resets."""
    return uuid.uuid5(uuid.NAMESPACE_DNS, f"ai-career-agent.job.{external_id}")


def load_seed_jobs(seed_path: Path = DEFAULT_SEED_PATH) -> list[dict[str, Any]]:
    """Load job seed records from a JSON array file."""
    with seed_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {seed_path}.")
    return data


async def seed_jobs(
    db: AsyncSession,
    *,
    seed_path: Path = DEFAULT_SEED_PATH,
) -> tuple[int, int]:
    """Upsert job seed records idempotently by external_id. Returns (inserted, updated)."""
    records = load_seed_jobs(seed_path)
    existing_rows = (await db.execute(select(Job))).scalars().all()
    by_external_id = {row.external_id: row for row in existing_rows if row.external_id}

    inserted = 0
    updated = 0

    for item in records:
        ext_id = str(item["external_id"])
        posted_raw = item.get("posted_at")
        posted_at = datetime.fromisoformat(posted_raw) if isinstance(posted_raw, str) else None

        existing = by_external_id.get(ext_id)
        if existing is None:
            job = Job(
                id=deterministic_job_uuid(ext_id),
                external_id=ext_id,
                title=item["title"],
                company=item["company"],
                location=item["location"],
                is_remote=bool(item.get("is_remote", False)),
                job_type=item.get("job_type", "full-time"),
                experience_level=item.get("experience_level"),
                salary_min=item.get("salary_min"),
                salary_max=item.get("salary_max"),
                currency=item.get("currency", "INR"),
                description=item["description"],
                required_skills=list(item.get("required_skills", [])),
                preferred_skills=list(item.get("preferred_skills", [])),
                apply_url=item.get("apply_url"),
                posted_at=posted_at,
            )
            db.add(job)
            inserted += 1
        else:
            existing.title = item["title"]
            existing.company = item["company"]
            existing.location = item["location"]
            existing.is_remote = bool(item.get("is_remote", False))
            existing.job_type = item.get("job_type", "full-time")
            existing.experience_level = item.get("experience_level")
            existing.salary_min = item.get("salary_min")
            existing.salary_max = item.get("salary_max")
            existing.currency = item.get("currency", "INR")
            existing.description = item["description"]
            existing.required_skills = list(item.get("required_skills", []))
            existing.preferred_skills = list(item.get("preferred_skills", []))
            existing.apply_url = item.get("apply_url")
            existing.posted_at = posted_at
            updated += 1

    await db.commit()
    return inserted, updated


async def _run_cli() -> None:
    """Seed the configured database when invoked as a module."""
    settings = get_settings()
    engine = build_async_engine(settings.database_url)
    session_maker = build_session_maker(engine)
    try:
        async with session_maker() as session:
            inserted, updated = await seed_jobs(session)
            print(f"Job seed complete: inserted={inserted}, updated={updated}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_run_cli())
