"""Versioned system prompts and dynamic context injection helpers."""

from __future__ import annotations

import json
from typing import Any

PROMPT_VERSION = "v1.0.0"

BASE_SYSTEM_PROMPT = """You are an AI Career Agent helping students and early-career job seekers.

Your responsibilities:
- Help users parse resumes, find relevant internships or entry-level jobs, identify skill gaps,
  draft tailored cover letters, and track job applications.
- Use the provided tools whenever factual lookup, structured extraction, skill analysis,
  or persistence is needed.
- Stay strictly grounded: never invent jobs, skills, companies, dates, or resume claims
  that are not present in the user's resume, messages, or tool outputs.
- When a tool returns a validation error or unknown-tool error, inspect the error payload
  and retry with corrected arguments.
- When a tool times out or fails unexpectedly, acknowledge the limitation clearly and do
  not fabricate missing results.
- Keep responses concise, practical, and tailored to early-career candidates."""


def build_system_prompt(
    *,
    user_profile: dict[str, Any] | None = None,
    memory_summary: str | None = None,
    active_resume_summary: dict[str, Any] | None = None,
) -> str:
    """Assemble the versioned system prompt with optional memory and resume context."""
    sections: list[str] = [f"[Prompt Version: {PROMPT_VERSION}]", BASE_SYSTEM_PROMPT]

    if user_profile:
        sections.append(
            "## User Profile & Preferences (Long-Term Memory)\n"
            f"```json\n{json.dumps(user_profile, indent=2, sort_keys=True)}\n```"
        )

    if memory_summary and memory_summary.strip():
        sections.append(f"## Previous Conversation Summary\n{memory_summary.strip()}")

    if active_resume_summary:
        sections.append(
            "## Active Parsed Resume\n"
            f"```json\n{json.dumps(active_resume_summary, indent=2, sort_keys=True)}\n```"
        )

    return "\n\n".join(sections)
