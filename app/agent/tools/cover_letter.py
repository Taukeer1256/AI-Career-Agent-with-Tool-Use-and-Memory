"""Cover letter drafting tool with forced structured output and resume grounding post-check."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.agent.tools.helpers import resolve_job, resolve_resume
from app.agent.tools.registry import BaseTool, ToolContext
from app.agent.tools.skill_gap import canonicalize_skill
from app.db.models import Job
from app.llm.base import LLMMessage, LLMProvider, LLMProviderError, ToolDefinition, ToolResultBlock
from app.schemas.cover_letter import ClaimGroundingIssue, CoverLetter, DraftCoverLetterInput
from app.schemas.resume import Resume

_DRAFT_TOOL_NAME = "submit_cover_letter"

_COVER_LETTER_SYSTEM_PROMPT = """You are a career assistant drafting a tailored cover letter.

Strict grounding rules:
- Use ONLY facts, skills, companies, schools, projects, dates, and metrics explicitly present
  in the provided Resume JSON and the target Job details.
- NEVER invent years of experience, percentage improvements, companies, universities,
  degrees, or technical skills the candidate does not have.
- If the candidate lacks a required skill, either omit it or frame it transparently as
  something they are eager to learn—never claim prior experience with it.
- Call `submit_cover_letter` with `subject`, `body`, and `grounded_facts_used`."""

_COMMON_TECH_LEXICON: tuple[str, ...] = (
    "Python",
    "Java",
    "C++",
    "Rust",
    "Golang",
    "JavaScript",
    "TypeScript",
    "React",
    "Next.js",
    "Node.js",
    "FastAPI",
    "Django",
    "Flask",
    "PyTorch",
    "TensorFlow",
    "Scikit-learn",
    "Pandas",
    "NumPy",
    "Kubernetes",
    "Docker",
    "AWS",
    "GCP",
    "Azure",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "Kafka",
    "Apache Spark",
    "Airflow",
    "Terraform",
    "GraphQL",
    "LangChain",
    "Hugging Face",
    "vLLM",
    "CUDA",
    "Tableau",
    "Looker",
    "SQL",
    "Pydantic",
    "Anthropic Claude",
    "RLHF",
    "OpenCV",
    "dbt",
)

_ASPIRATION_PATTERNS = (
    "eager to learn",
    "excited to learn",
    "looking forward to learning",
    "look forward to learning",
    "opportunity to learn",
    "interested in learning",
    "ramp up on",
    "grow my skills in",
)

_METRIC_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\+?\s*(?:(?:years?|yrs?|months?|percent)\b|%)"
    r"|\bGPA\s*(?:of|:)?\s*\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\b",
    re.IGNORECASE,
)

_ORG_CLAIM_PATTERN = re.compile(
    r"\b(?:worked at|interned at|experience at|engineer at|developer at|"
    r"graduated from|studying at|student at|studied at|degree from)\s+"
    r"([A-Z][A-Za-z0-9&\.\-]+(?:\s+[A-Z][A-Za-z0-9&\.\-]+){0,3})"
)


class CoverLetterGenerationError(Exception):
    """Raised when the LLM fails to produce a valid CoverLetter draft structure."""


class _DraftPayload(BaseModel):
    """Internal forced-output payload returned by the LLM before grounding checks."""

    subject: str = Field(..., min_length=3, max_length=200)
    body: str = Field(..., min_length=40, max_length=8000)
    grounded_facts_used: list[str] = Field(default_factory=list)


def verify_cover_letter_grounding(
    *,
    body: str,
    resume: Resume,
    job: Job,
) -> list[ClaimGroundingIssue]:
    """Post-check cover letter text and flag skills, orgs, or metrics absent from the resume."""
    issues: list[ClaimGroundingIssue] = []
    seen_flags: set[tuple[str, str]] = set()

    resume_skill_keys, resume_corpus = _build_resume_grounding_index(resume)
    candidate_orgs = _build_candidate_org_set(resume)
    target_company_l = job.company.strip().lower()
    target_title_l = job.title.strip().lower()

    # Build deduplicated skill lexicon combining job skills + common technical keywords.
    lexicon: dict[str, str] = {}
    for raw_skill in list(job.required_skills or []) + list(job.preferred_skills or []):
        if raw_skill.strip():
            lexicon.setdefault(canonicalize_skill(raw_skill), raw_skill.strip())
    for raw_skill in _COMMON_TECH_LEXICON:
        lexicon.setdefault(canonicalize_skill(raw_skill), raw_skill)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]

    for sentence in sentences:
        sentence_l = sentence.lower()
        is_aspiration = any(phrase in sentence_l for phrase in _ASPIRATION_PATTERNS)

        # Strip mentions of the target job title/company so role titles don't trigger skill flags.
        scrubbed_l = sentence_l.replace(target_title_l, " ").replace(target_company_l, " ")

        # 1. Check for ungrounded technical skills claimed outside learning-aspiration context.
        if not is_aspiration:
            for canon_skill, display_skill in lexicon.items():
                if canon_skill in resume_skill_keys or _term_in_text(canon_skill, resume_corpus):
                    continue
                if _term_in_text(canon_skill, scrubbed_l) or _term_in_text(
                    display_skill.lower(), scrubbed_l
                ):
                    key = ("skill", canon_skill)
                    if key not in seen_flags:
                        seen_flags.add(key)
                        issues.append(
                            ClaimGroundingIssue(
                                claim=display_skill,
                                reason=(
                                    f"Technical skill '{display_skill}' appears in draft "
                                    "without evidence in the resume."
                                ),
                                category="skill",
                            )
                        )

        # 2. Check for ungrounded numeric experience durations, percentages, or GPA claims.
        for match in _METRIC_PATTERN.finditer(sentence):
            metric = match.group(0).strip()
            metric_norm = re.sub(r"\s+", " ", metric.lower())
            if metric_norm not in resume_corpus and _digits_token(metric) not in resume_corpus:
                key = ("metric", metric_norm)
                if key not in seen_flags:
                    seen_flags.add(key)
                    issues.append(
                        ClaimGroundingIssue(
                            claim=metric,
                            reason=f"Metric or duration '{metric}' is not present in the resume.",
                            category="metric",
                        )
                    )

        # 3. Check for ungrounded employers or universities attributed to the candidate.
        for match in _ORG_CLAIM_PATTERN.finditer(sentence):
            org = match.group(1).strip().rstrip(".,;:")
            org_l = org.lower()
            if (
                org_l == target_company_l
                or org_l in candidate_orgs
                or org_l in resume_corpus
                or any(org_l in known for known in candidate_orgs)
            ):
                continue
            key = ("organization", org_l)
            if key not in seen_flags:
                seen_flags.add(key)
                issues.append(
                    ClaimGroundingIssue(
                        claim=org,
                        reason=(
                            f"Organization or institution '{org}' was not found in the resume."
                        ),
                        category="organization",
                    )
                )

    return issues


async def generate_cover_letter(
    *,
    resume: Resume,
    job: Job,
    tone: str,
    llm: LLMProvider,
    max_retries: int = 1,
) -> CoverLetter:
    """Draft a CoverLetter with Claude and attach factual grounding post-check results."""
    schema = _DraftPayload.model_json_schema()
    schema.pop("title", None)
    draft_tool = ToolDefinition(
        name=_DRAFT_TOOL_NAME,
        description="Submit the tailored cover letter subject, body, and grounded facts used.",
        input_schema=schema,
    )

    prompt_payload = {
        "tone": tone,
        "target_job": {
            "title": job.title,
            "company": job.company,
            "location": job.location,
            "job_type": job.job_type,
            "required_skills": job.required_skills,
            "preferred_skills": job.preferred_skills,
            "description": job.description,
        },
        "candidate_resume": resume.model_dump(mode="json"),
    }

    messages: list[LLMMessage] = [
        LLMMessage(
            role="user",
            content=(
                "Draft a tailored cover letter using ONLY facts from `candidate_resume`.\n\n"
                f"{json.dumps(prompt_payload, indent=2)}"
            ),
        )
    ]

    draft: _DraftPayload | None = None
    last_error = "Model did not return a structured cover letter payload."

    for attempt in range(max_retries + 1):
        try:
            response = await llm.generate(
                system=_COVER_LETTER_SYSTEM_PROMPT,
                messages=messages,
                tools=[draft_tool],
                tool_choice={"type": "tool", "name": _DRAFT_TOOL_NAME},
                temperature=0.3,
            )
        except LLMProviderError as exc:
            raise CoverLetterGenerationError(f"LLM failed drafting cover letter: {exc}") from exc

        tool_call = next(
            (tc for tc in response.tool_calls if tc.name == _DRAFT_TOOL_NAME),
            response.tool_calls[0] if response.tool_calls else None,
        )
        raw_data: dict[str, Any] | None = tool_call.input if tool_call is not None else None
        if raw_data is None and response.text:
            raw_data = _try_json(response.text)

        if raw_data is not None:
            try:
                draft = _DraftPayload.model_validate(raw_data)
                break
            except ValidationError as exc:
                last_error = str(exc)

        if attempt == max_retries:
            break

        if tool_call is not None:
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=response.raw_content_blocks
                    or [
                        {
                            "type": "tool_use",
                            "id": tool_call.id,
                            "name": tool_call.name,
                            "input": tool_call.input,
                        }
                    ],
                )
            )
            messages.append(
                LLMMessage(
                    role="user",
                    content=[
                        ToolResultBlock(
                            tool_use_id=tool_call.id,
                            content=json.dumps({"error": last_error}),
                            is_error=True,
                        ).to_anthropic_block()
                    ],
                )
            )

    if draft is None:
        raise CoverLetterGenerationError(last_error)

    issues = verify_cover_letter_grounding(body=draft.body, resume=resume, job=job)
    is_grounded = len(issues) == 0
    grounding_summary = (
        "All verified skills, organizations, and metrics in the draft are grounded in the resume."
        if is_grounded
        else f"Flagged {len(issues)} potential ungrounded claim(s) not found in the resume."
    )

    return CoverLetter(
        job_id=job.id,
        job_title=job.title,
        company=job.company,
        tone=tone,
        subject=draft.subject,
        body=draft.body,
        grounded_facts_used=draft.grounded_facts_used,
        is_grounded=is_grounded,
        ungrounded_claims=issues,
        grounding_summary=grounding_summary,
    )


class DraftCoverLetterTool(BaseTool[DraftCoverLetterInput, CoverLetter]):
    """Agent tool drafting a resume-grounded cover letter with post-check verification."""

    name = "draft_cover_letter"
    description = (
        "Draft a tailored cover letter for a target job_id using only facts present in the "
        "candidate's resume, then run a factual grounding post-check flagging unsupported claims."
    )
    input_model = DraftCoverLetterInput
    output_model = CoverLetter
    timeout_seconds = 45.0

    async def execute(self, args: DraftCoverLetterInput, ctx: ToolContext) -> CoverLetter:
        """Resolve resume & job, generate cover letter, and return CoverLetter with grounding."""
        if ctx.llm is None:
            raise RuntimeError("LLM provider is required to execute draft_cover_letter.")
        resume = await resolve_resume(ctx.db, user_id=ctx.user_id, explicit_resume=args.resume)
        job = await resolve_job(ctx.db, args.job_id)
        return await generate_cover_letter(
            resume=resume,
            job=job,
            tone=args.tone,
            llm=ctx.llm,
        )


def _build_resume_grounding_index(resume: Resume) -> tuple[set[str], str]:
    """Collect normalized resume skills and full lowercased text corpus."""
    skill_keys = {canonicalize_skill(s) for s in resume.skills if s.strip()}
    chunks: list[str] = [resume.name or "", resume.email or ""]

    for edu in resume.education:
        chunks.extend(
            p for p in (edu.institution, edu.degree, edu.field_of_study, edu.dates, edu.gpa) if p
        )
    for exp in resume.experience:
        chunks.extend([exp.company, exp.role, exp.dates or "", *exp.bullets])
    for proj in resume.projects:
        for tech in proj.technologies:
            if tech.strip():
                skill_keys.add(canonicalize_skill(tech))
        chunks.extend([proj.name, proj.description or "", *proj.technologies, *proj.bullets])

    chunks.extend(resume.skills)
    corpus = re.sub(r"\s+", " ", " ".join(chunks).lower())
    return skill_keys, corpus


def _build_candidate_org_set(resume: Resume) -> set[str]:
    """Collect lowercased school and employer names from the resume."""
    orgs: set[str] = set()
    for edu in resume.education:
        if edu.institution.strip():
            orgs.add(edu.institution.strip().lower())
    for exp in resume.experience:
        if exp.company.strip():
            orgs.add(exp.company.strip().lower())
    return orgs


def _term_in_text(term: str, text_lower: str) -> bool:
    """Word/token-boundary match avoiding substring collisions like 'go' in 'good'."""
    if not term:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])"
    return bool(re.search(pattern, text_lower))


def _digits_token(metric: str) -> str:
    """Extract normalized metric substring for corpus comparison."""
    return re.sub(r"\s+", "", metric.lower())


def _try_json(text: str) -> dict[str, Any] | None:
    """Fallback JSON object parser."""
    try:
        loaded = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None
