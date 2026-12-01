"""Deterministic skill-gap comparison tool between a Resume and a target Job."""

from __future__ import annotations

import re

from app.agent.tools.helpers import resolve_job, resolve_resume
from app.agent.tools.registry import BaseTool, ToolContext
from app.db.models import Job
from app.schemas.jobs import SkillGap, SkillGapInput
from app.schemas.resume import Resume

_SKILL_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "fast api": "fastapi",
    "fastapi": "fastapi",
    "huggingface": "hugging face",
    "hugging face": "hugging face",
    "rest": "rest apis",
    "rest api": "rest apis",
    "rest apis": "rest apis",
    "llm": "llm",
    "llms": "llm",
    "large language model": "llm",
    "large language models": "llm",
    "anthropic": "anthropic claude",
    "claude": "anthropic claude",
    "anthropic claude": "anthropic claude",
    "cicd": "ci/cd",
    "ci/cd": "ci/cd",
    "github actions": "ci/cd",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "dl": "deep learning",
    "deep learning": "deep learning",
    "nlp": "nlp",
    "natural language processing": "nlp",
    "cv": "computer vision",
    "computer vision": "computer vision",
    "tf": "tensorflow",
    "tensorflow": "tensorflow",
    "torch": "pytorch",
    "pytorch": "pytorch",
}


def canonicalize_skill(skill: str) -> str:
    """Normalize a skill string to a canonical comparison key."""
    cleaned = re.sub(r"\s+", " ", skill.strip().lower())
    return _SKILL_ALIASES.get(cleaned, cleaned)


def compute_skill_gap(*, resume: Resume, job: Job) -> SkillGap:
    """Compare candidate resume skills/projects against a Job posting."""
    candidate_keys, corpus_text = _extract_candidate_signals(resume)

    required_unique = _dedupe_skills(list(job.required_skills or []))
    req_canon = {canonicalize_skill(s) for s in required_unique}
    preferred_unique = [
        s
        for s in _dedupe_skills(list(job.preferred_skills or []))
        if canonicalize_skill(s) not in req_canon
    ]

    matched_req: list[str] = []
    missing_req: list[str] = []
    for skill in required_unique:
        if _skill_present(skill, candidate_keys=candidate_keys, corpus_text=corpus_text):
            matched_req.append(skill)
        else:
            missing_req.append(skill)

    matched_pref: list[str] = []
    missing_pref: list[str] = []
    for skill in preferred_unique:
        if _skill_present(skill, candidate_keys=candidate_keys, corpus_text=corpus_text):
            matched_pref.append(skill)
        else:
            missing_pref.append(skill)

    matched = matched_req + matched_pref
    missing = missing_req + missing_pref
    priority_to_learn = missing_req + missing_pref
    score = _compute_fit_score(
        matched_req=len(matched_req),
        total_req=len(required_unique),
        matched_pref=len(matched_pref),
        total_pref=len(preferred_unique),
    )

    summary = (
        f"Matched {len(matched_req)}/{len(required_unique)} required skills and "
        f"{len(matched_pref)}/{len(preferred_unique)} preferred skills for "
        f"{job.title} at {job.company} (estimated fit: {score}/100)."
    )

    return SkillGap(
        job_id=job.id,
        job_title=job.title,
        company=job.company,
        matched=matched,
        missing=missing,
        priority_to_learn=priority_to_learn,
        estimated_fit_score=score,
        summary=summary,
    )


class SkillGapTool(BaseTool[SkillGapInput, SkillGap]):
    """Agent tool evaluating skill match and prioritized gaps for a target job."""

    name = "skill_gap"
    description = (
        "Compare a candidate's resume against a specific job posting (by job_id) and return "
        "matched skills, missing skills, prioritized learning order, and a 0-100 fit score."
    )
    input_model = SkillGapInput
    output_model = SkillGap

    async def execute(self, args: SkillGapInput, ctx: ToolContext) -> SkillGap:
        """Resolve the resume and job posting and compute the structured SkillGap."""
        resume = await resolve_resume(ctx.db, user_id=ctx.user_id, explicit_resume=args.resume)
        job = await resolve_job(ctx.db, args.job_id)
        return compute_skill_gap(resume=resume, job=job)


def _extract_candidate_signals(resume: Resume) -> tuple[set[str], str]:
    """Collect normalized explicit skill keys plus full lowercased project/experience text."""
    keys: set[str] = {canonicalize_skill(s) for s in resume.skills if s.strip()}
    text_parts: list[str] = []

    for edu in resume.education:
        if edu.field_of_study:
            text_parts.append(edu.field_of_study)
    for exp in resume.experience:
        text_parts.append(exp.role)
        text_parts.extend(exp.bullets)
    for proj in resume.projects:
        for tech in proj.technologies:
            if tech.strip():
                keys.add(canonicalize_skill(tech))
        text_parts.append(proj.name)
        if proj.description:
            text_parts.append(proj.description)
        text_parts.extend(proj.bullets)

    return keys, " ".join(text_parts).lower()


def _skill_present(skill: str, *, candidate_keys: set[str], corpus_text: str) -> bool:
    """Check canonical match in explicit skills or word-boundary match in resume text."""
    canon = canonicalize_skill(skill)
    if canon in candidate_keys:
        return True

    variants = {skill.strip().lower(), canon}
    for alias, target in _SKILL_ALIASES.items():
        if target == canon:
            variants.add(alias)

    for variant in variants:
        if not variant:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])"
        if re.search(pattern, corpus_text):
            return True
    return False


def _dedupe_skills(skills: list[str]) -> list[str]:
    """Deduplicate skill names case-insensitively while preserving display order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in skills:
        cleaned = item.strip()
        if not cleaned:
            continue
        canon = canonicalize_skill(cleaned)
        if canon not in seen:
            seen.add(canon)
            result.append(cleaned)
    return result


def _compute_fit_score(
    *,
    matched_req: int,
    total_req: int,
    matched_pref: int,
    total_pref: int,
) -> int:
    """Compute 0-100 weighted score (75% required skills, 25% preferred skills)."""
    if total_req > 0 and total_pref > 0:
        raw = 75.0 * (matched_req / total_req) + 25.0 * (matched_pref / total_pref)
    elif total_req > 0:
        raw = 100.0 * (matched_req / total_req)
    elif total_pref > 0:
        raw = 100.0 * (matched_pref / total_pref)
    else:
        raw = 50.0
    return max(0, min(100, round(raw)))
