# M0 — Scaffold

**Date:** 2026-10-25  
**Branch:** main

## What was done
Created the full project scaffold per CLAUDE.md §9:
- `backend/src/erudios/` package tree (all subpackages with `__init__.py`)
- `pyproject.toml` expanded with all M0 deps + optional groups `embeddings`, `analytics`
- `.env.example`, expanded `.gitignore`, `Makefile`, `.github/workflows/ci.yml`
- `docs/mini/{shared,llm,irs}/` with traceability `README.md` matrices (all rows `todo`)
- `scripts/check_traceability.py` (parses matrices, fails CI on any `done` row with missing paths)
- `data/sources.yml` stub (human fills before M1)
- `data/{corpus,labels,simulated,splits}/`, `prompts/`, `reports/`, `logs/agent_traces/`

## Conflict noted (§9 layout vs existing repo)
Three empty folders in the repo root were **not part of §9**: `frontend/`, `database/`, `evals/`.
- `frontend/` — §9 puts the web layer at `backend/src/erudios/web/`.
- `database/` — §9 puts DB at `backend/src/erudios/db/`.
- `evals/` — §9 uses `backend/src/erudios/eval/`.
- `docs/MILESTONES.md` — §9 expects `docs/mini/MILESTONES.md`. The file exists at the outer path; not duplicated.
- `main.py` (root) — §9 has no root `main.py`.

**Decision (M0.1):** All three empty folders and `main.py` removed; `.gitignore` and `.gitattributes`
cleaned up; CI triggers restricted to `main` and `pull_request`; `scripts/check_traceability.py`
tightened (done rows require non-empty Files + Tests + existing Evidence paths).

## Result
`make lint test trace` pass (matrices have zero `done` rows → traceability trivially passes).

## What I would do differently
Put `docs/MILESTONES.md` directly at `docs/mini/MILESTONES.md` from the start.

---

## M2 — LLM Topic Tagging

**Date:** 2026-11-06
**Branch:** main

## What was done

Implemented full LLM-based topic tagging pipeline per the M2 spec:

### Files created

| File | Purpose |
|------|---------|
| `data/taxonomy.yml` | 25-topic closed taxonomy with slugs + human labels |
| `backend/src/erudios/llm/client.py` | `LLMClient` Protocol, `OpenAIClient` (httpx, no SDK), `FakeLLM`, `Usage` dataclass |
| `backend/src/erudios/corpus/tagging.py` | `tag()`, `tag_corpus()`, `TagResponse` (Pydantic), truncation, retry logic |
| `prompts/tag_doc.v1.md` | Direct JSON response prompt with security delimiting notice |
| `prompts/tag_doc.v2.md` | Chain-of-thought prompt (Step 1–4 reasoning before JSON) |
| `backend/tests/llm/test_client.py` | 6 FakeLLM unit tests |
| `backend/tests/corpus/test_tagging.py` | 10 tagging tests (truncation, injection, retry, etc.) |
| `scripts/eval_tagging.py` | Eval script: micro-F1, per-topic P/R, schema rate, latency, cost |
| `scripts/sweep_temperature.py` | Temperature sweep {0, 0.3, 0.7, 1.0} × 3 runs, Jaccard stability |

### Design decisions

- **Truncation:** `MAX_CHARS = 4000` applied before building the prompt. Document sits inside `<document>…</document>` delimiters (untrusted-data boundary).
- **Retry:** Up to `MAX_RETRIES = 2` retries on JSON parse or Pydantic validation error. Returns `[]` on persistent failure — never raises in production path.
- **Pydantic validation:** `TagResponse.topics` validator silently filters any slug not in the taxonomy. Invalid slugs cannot be injected by document content (tested).
- **Cost tracking:** `OpenAIClient.usage` is a `Usage` dataclass with `input_tokens`, `output_tokens`, `estimated_cost_usd` (rates overridable via env vars).
- **FakeLLM:** Records all calls; `calls` property returns a copy. Satisfies `LLMClient` Protocol.
- **v2 prompt:** Uses `_extract_json()` to find the last `{…}` block — robust to chain-of-thought prose before the JSON.
- **Eval / sweep scripts:** Both gracefully exit with code 0 and a helpful message when prerequisites (labels or API key) are missing.

### Test results

52 tests passed (up from 36 in M1); `ruff check .` clean.

### LLM matrix

4 L4 rows updated to `done`:
- LLM for structured topic tagging
- Text generation / decoding strategies
- Prompt engineering (versioned prompts)
- Tokens and context window

### What to do next (human)

1. Provide `data/labels/topics.jsonl` with 60 hand-labelled documents.
2. Set `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `LLM_MODEL`).
3. Run `uv run python scripts/eval_tagging.py` → `reports/tagging_eval.md`
4. Run `uv run python scripts/sweep_temperature.py` → `reports/temperature_sweep.md`

---

## M3 — Web App: Accounts, Reader, Event Capture

**Date:** 2026-11-06  
**Branch:** main

## What was done

Built the complete web application and event logging system per M3 and v4 delta spec:

### Files created / updated

| File | Purpose |
|------|---------|
| `backend/src/erudios/db/schema.sql` | SQLite schema with `users`, `sessions`, `docs`, `events` (with `value`), `saved`, `interests`, `user_meta` |
| `backend/src/erudios/db/repo.py` | Data access layer for users, sessions, documents, events, saved items, interests, user metadata |
| `backend/src/erudios/web/app.py` | FastAPI application factory, router inclusion, static files mount |
| `backend/src/erudios/web/auth.py` | Argon2id password hashing, CSRF double-submit protection, session management, `resolve_ts` (simulation time guard) |
| `backend/src/erudios/web/routes/auth_routes.py` | Sign-up, login, logout routes with CSRF validation |
| `backend/src/erudios/web/routes/feed_routes.py` | Feed (impression logging), reader (open & heartbeat dwell logging), saved, onboarding, interests, trending, and `/event/action` (save/dismiss/rate) |
| `backend/src/erudios/web/templates/*.html` | Jinja2 templates: base, signup, login, onboarding (topics, level, languages), feed, reader (1–5 star rating), saved, interests, trending, error |
| `backend/src/erudios/recsys/interface.py` | `Recommender` Protocol and `RecencyBaseline` stub |
| `backend/tests/web/test_web.py` | 18 acceptance tests (auth flow, duplicate prevention, CSRF, impression logging, dwell, save, rate 1–5, latest-rating-wins, simulation clock guard) |
| `scripts/check_traceability.py` | Updated to recognize and enforce `justified` status |
| `backend/tests/scripts/test_check_traceability.py` | Added unit tests for `justified` status checking |
| `docs/mini/irs/README.md` | IRS traceability matrix updated (v4 CF row, onboarding and user activity rows marked `done`) |

### Key Decisions

- **Rating representation:** Events table includes a `value` column (integer 1–5). Events remain append-only, and `repo.get_latest_rating()` retrieves the latest rating per (user, doc).
- **Onboarding:** Captures topics (taxonomy), reading level (beginner/intermediate/advanced), and languages; stored in `interests` and `user_meta`.
- **Simulation Clock:** `X-Sim-Time` header overrides timestamps if and only if `SIMULATION=1`. Tested and guarded.
- **CSRF & Modern Starlette:** Explicitly pass `request` and set CSRF cookie directly on `TemplateResponse` to maintain session and CSRF integrity across all endpoints.

### Result

- 73 tests passing (`pytest` clean).
- `ruff check .` clean.
- `scripts/check_traceability.py` passes.

---

## M4 — Behaviour Bots through the Real API

**Date:** 2026-11-06  
**Branch:** main

## What was done

Implemented simulated user behaviour bots operating entirely through the real HTTP API per M4 and user amendments:

### Files created / updated

| File | Purpose |
|------|---------|
| `backend/src/erudios/bots/archetypes.py` | 4 archetypes (`focused_deep_reader`, `broad_explorer`, `skimmer`, `drifter`), pure relevance computation from hidden interest vectors vs taxonomy topic tags, zero DB/recsys imports |
| `backend/src/erudios/bots/runner.py` | Asynchronous simulation runner executing sessions via `httpx.AsyncClient` + `httpx.ASGITransport(app=app)` with `X-Sim-Time` |
| `backend/src/erudios/web/routes/auth_routes.py` | Support `is_simulated` flag on signup for bot registration |
| `backend/src/erudios/web/routes/feed_routes.py` | Corpus topic label enrichment from `data/labels/topics.jsonl` |
| `backend/tests/bots/test_bots.py` | AST forbidden-imports scan, config validation, pure relevance bounds, and deterministic event-hash reproducibility test |
| `data/simulated/README.md` | Generative model mathematical specification, archetypes table, drifter transition, and required caveats (in-process transport, recency baseline exposure bias, circularity) |
| `data/simulated/ground_truth.json` | 40 bot profiles with archetype and hidden interest vectors stored outside the database |
| `data/simulated/drifter_topic_share.png` | Weekly topic share visualization showing drifter transition from Backend to AI/LLM |
| `scripts/verify_simulated_bots.py` | Database verification script reporting per-archetype event counts, 1–5 star rating distribution, and canonical event hash |
| `scripts/run_simulation.py` | Standalone simulation runner CLI |

### Key Metrics & Verification

- **Bots & Scale:** 40 simulated accounts (10 per archetype), 21 simulated days, SEED=42.
- **Events:** 43,308 total simulated events logged via the HTTP API (impressions, opens, reads, saves, dismisses, ratings).
- **Rating distribution:** 321×1★, 140×2★, 334×3★, 380×4★, 90×5★ (1,265 total ratings reflecting interest relevance).
- **Canonical Event Hash:** Deterministic hash `52a3d73e5a1a8c06788db3d2ae6bf04ff6efb82a2b0e736a4392eb734b41a3cb` over `(user, doc, type, value, rank_position, shelf, sim_ts)`.
- **Pure Relevance & Isolation:** Bots have zero dependency on `erudios.db`, `repo`, or `recsys` code. AST test strictly enforces no forbidden imports.

### Result

- 77 tests passing (`pytest` clean).
- `ruff check .` clean.
- `scripts/check_traceability.py` passes.


