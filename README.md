# AI Career Agent

A production-oriented backend AI Career Agent built with **FastAPI**, **PostgreSQL (SQLAlchemy 2.0 + Alembic)**, **Pydantic v2**, and **Anthropic Claude** native tool use.

Designed for students and early-career job seekers: upload a PDF or text resume, state a career goal (for example, *"I want an ML internship in Bangalore"*), and the agent parses the resume into structured JSON, searches jobs, computes skill gaps, drafts resume-grounded cover letters with a factual post-check, tracks applications idempotently, and remembers user preferences across sessions.

---

## Architecture

```mermaid
flowchart TD
    Client["Client (HTTP / SSE)"] --> MW["RequestContextMiddleware (X-Request-Id, JSON HTTP Logs)"]
    MW --> API["FastAPI Routes (/chat, /resume, /applications, /memory, /health)"]
    API --> Guards["Auth (X-API-Key, X-User-Id) & SlidingWindowRateLimiter"]
    Guards --> Loop["Manual AgentLoop (stream_events / run, MAX_STEPS=6)"]

    Loop --> Prompts["Versioned Prompts (PROMPT_VERSION) + Memory Injection"]
    Loop --> LLM["LLMProvider Interface -> AnthropicProvider (Claude)"]
    Loop --> Reg["ToolRegistry (Pydantic JSON Schemas, Timeouts, 2x Retries)"]
    API --> MemSvc["MemoryService (Profile Extraction & Rolling Summary)"]

    Reg --> T1["parse_resume (PDF/Text + Forced Structured Output)"]
    Reg --> T2["search_jobs -> JobSearchBackend (SqlKeywordJobSearchBackend)"]
    Reg --> T3["skill_gap (Canonical Alias Scoring 0-100)"]
    Reg --> T4["draft_cover_letter (+ Grounding Post-Check)"]
    Reg --> T5["save_application / list_applications / update_application"]

    Loop --> PG[("PostgreSQL 16 (users, resumes, sessions, messages, tool_calls, memories, jobs, applications)")]
    MemSvc --> PG
    T1 --> PG
    T2 --> PG
    T3 --> PG
    T5 --> PG
```

### Project Layout

```text
app/
  main.py                    # FastAPI app factory, lifespan, middleware, error handlers
  config.py                  # Environment config via pydantic-settings (SecretStr masked)
  logging_config.py          # Structured JSON logger with secret redaction
  middleware.py              # Pure-ASGI X-Request-Id & timing middleware (SSE-safe)
  rate_limit.py              # Sliding-window per-user/IP rate limiter
  api/
    deps.py                  # Auth (X-API-Key, X-User-Id), DB, LLM, and registry deps
    errors.py                # Standardized JSON error envelopes (422, 429, 500, HTTP)
    health.py                # GET /health (SELECT 1 connectivity check)
    chat.py                  # POST /chat (JSON + SSE streaming)
    resume.py                # POST /resume (PDF/text upload) & GET /resume
    applications.py          # GET /applications (?status=...)
    memory.py                # GET /memory & DELETE /memory
  agent/
    loop.py                  # Manual tool-use loop with Pydantic validation & timeouts
    prompts.py               # Versioned system prompt (PROMPT_VERSION) + memory injection
    memory.py                # Long-term profile extraction & token-threshold summaries
    tools/
      registry.py            # BaseTool, ToolContext, ToolRegistry
      helpers.py             # Shared job/resume lookup helpers
      parse_resume.py        # pypdf extraction + forced-schema Resume parsing
      search_jobs.py         # Swappable JobSearchBackend + SQL keyword search
      skill_gap.py           # Deterministic skill comparison & 0-100 fit scoring
      cover_letter.py        # Tailored draft + deterministic grounding post-check
      applications.py        # Idempotent save_application, list, update
  db/
    models.py                # SQLAlchemy 2.0 ORM models + documented indexes
    session.py               # Async engine, sessionmaker, health check
    seed_jobs.py             # Idempotent seeder (225 jobs)
    data/jobs_seed.json      # Curated early-career & internship job catalog
    migrations/              # Async Alembic configuration & initial schema
  llm/
    base.py                  # Swappable LLMProvider ABC & canonical schemas
    anthropic_provider.py    # Claude provider (native tool use + SSE streaming)
  schemas/                   # Pydantic v2 schemas for all APIs and tools
tests/                       # Unit + end-to-end tests (mocked LLM)
.github/workflows/ci.yml     # GitHub Actions CI (ruff + pytest + Postgres 16 migrations)
```

---

## Quickstart (Under 5 Commands)

```bash
git clone <your-repo-url> && cd ai-career-agent
cp .env.example .env          # Add your ANTHROPIC_API_KEY and API_KEY
docker compose up --build     # Starts Postgres 16, runs Alembic migrations, seeds 225 jobs, starts API
curl http://localhost:8000/health
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### Local Development & Test Commands

```bash
python -m pip install -e ".[dev]"
python -m ruff check app tests
python -m ruff format --check app tests
python -m pytest -v
```

To seed a local PostgreSQL database directly:

```bash
python -m alembic upgrade head
python -m app.db.seed_jobs
```

---

## API Reference

All endpoints except `GET /health` accept `X-API-Key` (when `API_KEY` is configured) and `X-User-Id` (defaults to `default-user`).

| Method & Path | Purpose |
|---|---|
| `GET /health` | Executes `SELECT 1` against Postgres; returns `200 ok` or `503 degraded` (exempt from rate limit). |
| `POST /resume` | Upload PDF (`file`), plain-text file (`file`), form text (`resume_text`), or JSON (`ResumeTextRequest`); extracts text via `pypdf`, parses to `Resume` via forced Claude tool output, and marks active. |
| `GET /resume` | Retrieve the authenticated user's active parsed resume. |
| `POST /chat` | Send `{ "session_id": ..., "message": "...", "stream": false }`. Supports `stream: true` or `Accept: text/event-stream` for SSE streaming. |
| `GET /applications` | List user's tracked job applications (`?status=saved|applied|interview|offer|rejected`). |
| `GET /memory` | Inspect stored long-term profile JSON and rolling conversation summary. |
| `DELETE /memory` | Delete all stored long-term memories and session summaries for the authenticated user. |

---

## 3 Example Conversations With Real Tool Traces

### 1. Resume Upload -> Job Search -> Skill Gap -> Grounded Cover Letter -> Save Application

**Step 0 — Upload resume (`POST /resume`):**
```bash
curl -X POST http://localhost:8000/resume \
  -H "X-API-Key: dev-api-key-change-me" \
  -H "X-User-Id: student-meera" \
  -F "file=@meera_resume.pdf"
```

**User message (`POST /chat`):**
> `"I want an ML internship in Bangalore. Find top roles, check my skill gap for the best match, draft a concise cover letter, and save the application."`

**Real Agent Tool Trace:**
1. **Step 1 (`search_jobs`):**
   - Args: `{"query": "ML internship", "location": "Bangalore", "limit": 3}`
   - Result (`status: "success"`, `11ms`): returns 3 Bangalore/Bengaluru roles topped by `Machine Learning Intern` at `Krutrim Labs` (`id: "d4c5b2f0-..."`, `required_skills: ["Python", "PyTorch", "Machine Learning", "SQL"]`, `preferred_skills: ["FastAPI", "Docker", "Hugging Face", "Weights & Biases"]`).
2. **Step 2 (`skill_gap`):**
   - Args: `{"job_id": "d4c5b2f0-..."}` (falls back to Meera's active parsed resume automatically)
   - Result (`status: "success"`, `3ms`):
     ```json
     {
       "matched": ["Python", "PyTorch", "FastAPI", "Docker"],
       "missing": ["Machine Learning", "SQL", "Hugging Face", "Weights & Biases"],
       "priority_to_learn": ["Machine Learning", "SQL", "Hugging Face", "Weights & Biases"],
       "estimated_fit_score": 50
     }
     ```
3. **Step 3 (`draft_cover_letter`):**
   - Args: `{"job_id": "d4c5b2f0-...", "tone": "concise"}`
   - Result (`status: "success"`, `420ms`): returns `CoverLetter` with `is_grounded: true`, `ungrounded_claims: []` after verifying every skill, organization, and metric against the parsed resume.
4. **Step 4 (`save_application`):**
   - Args: `{"job_id": "d4c5b2f0-...", "status": "saved", "notes": "50/100 fit; focus on SQL prep."}`
   - Result (`status: "success"`, `6ms`): `{"id": "8a91e3c4-...", "status": "saved", "created": true}`.
5. **Step 5 (Final Answer):** Agent synthesizes the matched role, prioritized skill gaps, grounded cover letter, and saved application ID.

---

### 2. Cross-Session Memory Injection & Application Status Update (Idempotent)

**User starts a brand-new session (`session_id: null`):**
> `"Remember what I'm looking for? Mark that saved application as applied."`

**System Prompt Memory Injection (automatic on new session):**
```text
## User Profile & Preferences (Long-Term Memory)
{
  "experience_level": "student",
  "preferred_locations": ["Bangalore"],
  "skills": ["Python", "PyTorch", "FastAPI", "PostgreSQL", "Docker"],
  "target_roles": ["ML Intern"]
}

## Previous Conversation Summary
Meera Nair uploaded her resume, searched ML internships in Bangalore, evaluated skill gaps, drafted a grounded cover letter, and saved an application for Krutrim Labs.
```

**Real Agent Tool Trace:**
1. **Step 1 (`list_applications`):**
   - Args: `{"status": "saved"}`
   - Result (`status: "success"`): returns `[{"id": "8a91e3c4-...", "job_id": "d4c5b2f0-...", "company": "Krutrim Labs", "status": "saved"}]`.
2. **Step 2 (`update_application`):**
   - Args: `{"id": "8a91e3c4-...", "status": "applied", "notes": "Submitted online."}`
   - Result (`status: "success"`): `{"id": "8a91e3c4-...", "status": "applied", "applied_at": "2026-12-01T06:45:00Z"}`.
   *(Calling `save_application` again with the same `job_id` also updates the same row idempotently with `created: false` rather than inserting a duplicate.)*

---

### 3. SSE Streaming With Hallucinated Tool Recovery

**Request (`POST /chat` with `stream: true`):**
> `"Find backend Python internships in Bangalore."`

**Real SSE Event Stream & Recovery Trace:**
```text
event: session
data: {"session_id":"c72b...","request_id":"e2e-recovery-1"}

event: step_start
data: {"step":1}

event: tool_call
data: {"step":1,"id":"tu_1","name":"auto_apply_everywhere","args":{"city":"Bangalore"}}

event: tool_result
data: {"name":"auto_apply_everywhere","status":"unknown_tool","latency_ms":0,"step":1}

event: step_start
data: {"step":2}

event: tool_call
data: {"step":2,"id":"tu_2","name":"search_jobs","args":{"query":"","limit":999}}

event: tool_result
data: {"name":"search_jobs","status":"validation_error","latency_ms":1,"step":2}

event: step_start
data: {"step":3}

event: tool_call
data: {"step":3,"id":"tu_3","name":"search_jobs","args":{"query":"Backend Python","location":"Bangalore","limit":2}}

event: tool_result
data: {"name":"search_jobs","status":"success","latency_ms":9,"step":3}

event: step_start
data: {"step":4}

event: token
data: {"step":4,"text":"Here are the top Backend Python internships in Bangalore..."}

event: done
data: {"session_id":"c72b...","request_id":"e2e-recovery-1","status":"completed","steps_taken":4,"total_tokens":265,"tool_calls":[...]}
```

---

## How the Agent Handles Failures

Every tool invocation inside [app/agent/loop.py](app/agent/loop.py) is isolated and audited in `tool_calls`:

1. **Invalid Tool Arguments (`validation_error`):**
   - Every tool input schema sets `ConfigDict(extra="forbid")` and Pydantic v2 constraints (`min_length`, `ge`/`le`, enums).
   - If validation fails, the loop catches `ValidationError`, records `ToolCall(status="validation_error")`, and returns a structured JSON error payload (`{"error": "validation_error", "details": [...]}`) as `tool_result(is_error=True)` so Claude can self-correct.
   - Retries up to `AGENT_MAX_VALIDATION_RETRIES` (default `2`). On a 3rd consecutive failure, the loop terminates gracefully with `status="failed_validation"`.
2. **Hallucinated / Unknown Tools (`unknown_tool`):**
   - If `ToolRegistry.get(name)` returns `None`, the loop logs `ToolCall(status="unknown_tool")` and returns `{"error": "unknown_tool", "available_tools": [...]}` so the model can pick a valid tool within the 2-retry budget.
3. **Tool Timeouts & Exceptions (`timeout` / `error`):**
   - Each tool runs inside `asyncio.wait_for(..., timeout=AGENT_TOOL_TIMEOUT_SECONDS)` (default `15.0s`) wrapped in `try/except Exception`.
   - A hung or crashing tool never throws an unhandled HTTP 500; it records `status="timeout"` or `status="error"` and feeds a structured error message back to the model so it can apologize or try another path.
4. **Max Steps Exhaustion (`max_steps`):**
   - Loop runs at most `AGENT_MAX_STEPS` (default `6`) iterations.
   - Even when the limit triggers right after a `tool_use` turn, the loop persists the matching `tool_result` message before appending the terminal `max_steps` assistant message, preserving Anthropic's strict `tool_use -> tool_result` turn-alternation invariant for subsequent messages in the same session.
5. **Upstream LLM & Database Idempotency Guards:**
   - `AnthropicProvider` wraps `APITimeoutError` and `APIError` into `LLMProviderError`, triggering a graceful `status="llm_error"` fallback response.
   - `save_application` enforces idempotency at both the application layer and PostgreSQL schema level via `UniqueConstraint("user_id", "job_id", name="uq_applications_user_job")`.

---

## Design Decisions and Tradeoffs

- **Manual Tool-Use Loop vs. Framework Black Box:** Implementing `AgentLoop` directly gives deterministic control over `tool_use -> tool_result` message pairing, per-step validation retries, token accounting, structured JSON logging (`request_id`, `step`, `tool`, `duration_ms`), and SSE event emission without framework indirection.
- **Thin `LLMProvider` Interface + Forced Tool Use for Structured Outputs:** Wrapping Claude behind `LLMProvider` makes swapping models straightforward. Using `tool_choice={"type": "tool", "name": ...}` enforces Pydantic v2 JSON schemas natively across Anthropic SDK versions without relying on prompt-only JSON parsing.
- **Swappable `JobSearchBackend`:** `SearchJobsTool` delegates to `JobSearchBackend`, currently implemented by `SqlKeywordJobSearchBackend` (SQL filters + city alias expansion + weighted keyword scoring). Replacing keyword search with `pgvector` embeddings requires implementing one method without changing the `search_jobs` tool contract.
- **Deterministic `skill_gap` & Grounding Post-Check vs. LLM-as-a-Judge:** Rule-based canonical skill matching and cover letter verification (`skill`, `organization`, `metric` checks) add sub-millisecond latency, zero extra token cost, and reproducible unit tests, at the cost of not catching subtle semantic paraphrasing exaggerations.
- **Incremental Post-Turn Memory Extraction & Delta-Gated Summaries:** Because HTTP chat APIs lack an explicit "session closed" signal, `MemoryService` extracts/merges profile facts after each successful turn and regenerates the rolling summary only when `session.total_tokens` crosses `MEMORY_SUMMARY_TOKEN_THRESHOLD` per delta window.
- **Pure-ASGI Middleware vs. `BaseHTTPMiddleware`:** `RequestContextMiddleware` uses raw ASGI hooks rather than Starlette's `BaseHTTPMiddleware` so SSE token deltas flush immediately without response buffering.

---

## Known Limitations & What I'd Build Next

- **Semantic Job Retrieval:** Keyword search misses conceptually similar descriptions (e.g., *"distributed tracing"* vs *"observability"*). **Next:** Implement `PgVectorJobSearchBackend` with hybrid BM25 + embedding reranking behind `JobSearchBackend`.
- **Nuanced Entailment Grounding:** The current cover-letter post-check validates technical skills, organizations, and numeric metrics deterministically. **Next:** Add an optional lightweight NLI/LLM entailment pass for sentence-level claim verification.
- **Multi-Worker Rate Limiting:** `SlidingWindowRateLimiter` stores per-key timestamps in process memory. **Next:** Back the limiter with Redis (`INCR` / sorted-set sliding window) for horizontal scaling across replicas.
- **Scanned PDF Support:** `pypdf` extracts embedded PDF text and rejects image-only scans. **Next:** Add an OCR fallback (Tesseract or Claude vision extraction) for scanned PDFs.
- **Auth & Evaluation Suite:** v1 uses `X-API-Key` + `X-User-Id` headers. **Next:** Upgrade to JWT/OAuth2 auth and add an automated LLM evaluation suite measuring tool-selection accuracy, self-correction rate, and grounding precision across real Claude models.
