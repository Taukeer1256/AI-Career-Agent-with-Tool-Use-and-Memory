"""Swappable job search backend interface, SQL keyword implementation, and search_jobs tool."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from sqlalchemy import String, cast, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.registry import BaseTool, ToolContext
from app.db.models import Job
from app.schemas.jobs import JobSchema, SearchJobsInput, SearchJobsOutput

_STOPWORDS = frozenset(
    {
        "in",
        "at",
        "for",
        "the",
        "a",
        "an",
        "and",
        "or",
        "with",
        "of",
        "to",
        "job",
        "jobs",
        "role",
        "roles",
        "position",
        "positions",
    }
)

_LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("bangalore", "bengaluru"),
    "bengaluru": ("bengaluru", "bangalore"),
    "bombay": ("mumbai", "bombay"),
    "mumbai": ("mumbai", "bombay"),
    "delhi": ("delhi", "new delhi", "delhi ncr"),
    "new delhi": ("new delhi", "delhi", "delhi ncr"),
    "sf": ("san francisco", "sf"),
    "san francisco": ("san francisco", "sf"),
    "nyc": ("new york", "nyc"),
    "new york": ("new york", "nyc"),
}

_QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ml": ("ml", "machine learning"),
    "ai": ("ai", "artificial intelligence", "generative ai", "llm"),
    "llm": ("llm", "large language model", "generative ai"),
    "nlp": ("nlp", "natural language"),
    "cv": ("cv", "computer vision"),
    "intern": ("intern", "internship"),
    "internship": ("internship", "intern"),
    "swe": ("software engineer", "software development", "swe"),
    "backend": ("backend", "back-end"),
    "fullstack": ("fullstack", "full-stack"),
    "devops": ("devops", "mlops"),
    "mlops": ("mlops", "devops"),
}


class JobSearchBackend(ABC):
    """Abstract retrieval backend so semantic/vector search can swap in seamlessly."""

    name: str

    @abstractmethod
    async def search(
        self,
        *,
        db: AsyncSession,
        query: str,
        location: str | None = None,
        remote: bool | None = None,
        limit: int = 10,
    ) -> list[JobSchema]:
        """Search jobs matching query and filters, ordered by descending relevance."""


class SqlKeywordJobSearchBackend(JobSearchBackend):
    """Postgres/SQLAlchemy keyword + filter search backend."""

    name = "sql_keyword"

    async def search(
        self,
        *,
        db: AsyncSession,
        query: str,
        location: str | None = None,
        remote: bool | None = None,
        limit: int = 10,
    ) -> list[JobSchema]:
        """Filter jobs in SQL and rank candidates by weighted keyword relevance."""
        stmt = select(Job)

        if remote is not None:
            stmt = stmt.where(Job.is_remote.is_(remote))

        if location and location.strip():
            loc_variants = _expand_location_terms(location)
            stmt = stmt.where(or_(*(Job.location.ilike(f"%{loc}%") for loc in loc_variants)))

        token_groups = _extract_token_groups(query)
        flat_terms = sorted({term for group in token_groups for term in group})
        if flat_terms:
            req_text = cast(Job.required_skills, String)
            pref_text = cast(Job.preferred_skills, String)
            term_clauses = []
            for term in flat_terms:
                pattern = f"%{term}%"
                term_clauses.extend(
                    [
                        Job.title.ilike(pattern),
                        Job.description.ilike(pattern),
                        Job.company.ilike(pattern),
                        Job.job_type.ilike(pattern),
                        req_text.ilike(pattern),
                        pref_text.ilike(pattern),
                    ]
                )
            stmt = stmt.where(or_(*term_clauses))

        candidate_cap = max(limit * 10, 100)
        candidates = list((await db.execute(stmt.limit(candidate_cap))).scalars().all())

        normalized_query = query.strip().lower()
        scored: list[tuple[float, Job]] = []
        for job in candidates:
            score = _score_job(job, normalized_query=normalized_query, token_groups=token_groups)
            if token_groups and score <= 0.0:
                continue
            scored.append((score, job))

        scored.sort(key=lambda pair: (-pair[0], pair[1].title))
        return [_to_job_schema(job, relevance_score=score) for score, job in scored[:limit]]


class SearchJobsTool(BaseTool[SearchJobsInput, SearchJobsOutput]):
    """Agent tool querying the jobs catalog through a swappable JobSearchBackend."""

    name = "search_jobs"
    description = (
        "Search the jobs database by keywords, optional location, and optional remote filter. "
        "Returns matching jobs with IDs, skills, salary range, and relevance scores."
    )
    input_model = SearchJobsInput
    output_model = SearchJobsOutput

    def __init__(self, backend: JobSearchBackend | None = None) -> None:
        self._backend = backend or SqlKeywordJobSearchBackend()

    async def execute(self, args: SearchJobsInput, ctx: ToolContext) -> SearchJobsOutput:
        """Execute job search using the configured retrieval backend."""
        jobs = await self._backend.search(
            db=ctx.db,
            query=args.query,
            location=args.location,
            remote=args.remote,
            limit=args.limit,
        )
        return SearchJobsOutput(
            jobs=jobs,
            total_returned=len(jobs),
            backend=self._backend.name,
        )


def _expand_location_terms(location: str) -> list[str]:
    """Expand common city aliases such as Bangalore/Bengaluru."""
    cleaned = location.strip().lower()
    if cleaned in _LOCATION_ALIASES:
        return list(_LOCATION_ALIASES[cleaned])
    # Also support multi-word strings like "Bangalore, India" by checking first segment.
    first_part = cleaned.split(",")[0].strip()
    if first_part in _LOCATION_ALIASES:
        return list(_LOCATION_ALIASES[first_part])
    return [cleaned]


def _extract_token_groups(query: str) -> list[tuple[str, ...]]:
    """Tokenize query and group each keyword with its domain synonyms."""
    raw_tokens = re.findall(r"[a-z0-9\+\#\.]+", query.lower())
    groups: list[tuple[str, ...]] = []
    seen_tokens: set[str] = set()
    for token in raw_tokens:
        if token in _STOPWORDS or token in seen_tokens:
            continue
        seen_tokens.add(token)
        groups.append(_QUERY_SYNONYMS.get(token, (token,)))
    return groups


def _score_job(
    job: Job,
    *,
    normalized_query: str,
    token_groups: list[tuple[str, ...]],
) -> float:
    """Compute a transparent weighted keyword relevance score."""
    title_l = job.title.lower()
    desc_l = job.description.lower()
    company_l = job.company.lower()
    job_type_l = f"{job.job_type} {job.experience_level or ''}".lower()
    req_l = " ".join(s.lower() for s in (job.required_skills or []))
    pref_l = " ".join(s.lower() for s in (job.preferred_skills or []))

    score = 0.0
    if normalized_query and normalized_query in title_l:
        score += 6.0

    for variants in token_groups:
        if any(_contains_term(title_l, term) for term in variants):
            score += 4.0
        if any(_contains_term(req_l, term) for term in variants):
            score += 3.0
        if any(_contains_term(pref_l, term) for term in variants):
            score += 2.0
        if any(_contains_term(job_type_l, term) for term in variants):
            score += 2.0
        if any(
            _contains_term(desc_l, term) or _contains_term(company_l, term) for term in variants
        ):
            score += 1.0

    return round(score, 2)


def _contains_term(haystack: str, term: str) -> bool:
    """Match short alphanumeric abbreviations with word boundaries to avoid false positives."""
    if len(term) <= 2 and term.isalnum():
        return bool(re.search(rf"\b{re.escape(term)}\b", haystack))
    return term in haystack


def _to_job_schema(job: Job, *, relevance_score: float) -> JobSchema:
    """Convert ORM Job row into JobSchema."""
    return JobSchema(
        id=job.id,
        external_id=job.external_id,
        title=job.title,
        company=job.company,
        location=job.location,
        is_remote=job.is_remote,
        job_type=job.job_type,
        experience_level=job.experience_level,
        salary_min=job.salary_min,
        salary_max=job.salary_max,
        currency=job.currency,
        description=job.description,
        required_skills=list(job.required_skills or []),
        preferred_skills=list(job.preferred_skills or []),
        apply_url=job.apply_url,
        posted_at=job.posted_at,
        relevance_score=relevance_score,
    )
