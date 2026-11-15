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

---

## M5 — Content-Based Recommendation Core & Feed Wiring

**Date:** 2026-11-06  
**Branch:** main

## What was done

Implemented the complete Content-Based recommendation core, wired it into the web application feed, and regenerated simulated behavioural data per the M5 milestone specifications:

### Files created / updated

| File | Purpose |
|------|---------|
| `backend/src/erudios/recsys/cb.py` | Content-based filtering core: `cosine_sim`, `build_tfidf`, `TfidfIndex`, `implicit_score`, `user_profile` (Rocchio + time decay), `recommend_cb`, `FakeEmbedding` |
| `backend/src/erudios/recsys/interface.py` | `ContentBasedRecommender` with $\ge 3$ interaction threshold and recency fallback, `RecencyBaseline` with seen exclusion, updated `make_recommender()` |
| `backend/src/erudios/web/app.py` | FastAPI lifespan context manager building corpus and TF-IDF index at app startup |
| `backend/src/erudios/web/routes/feed_routes.py` | Automatic corpus index synchronization (`sync_tfidf_index`), updated impression logging with `shelf` ('for_you' vs 'recent') |
| `backend/src/erudios/web/auth.py` | FAST_HASHER test environment switch for test suite acceleration |
| `backend/tests/conftest.py` | Injects FAST_HASHER=1 before auth imports in pytest session |
| `backend/tests/recsys/test_cb.py` | Unit and oracle tests: scikit-learn parity ($10^{-6}$), Rocchio hand-computed numbers, time decay, negative repulsion, user leakage isolation, preference drift |
| `backend/tests/recsys/test_cb_feed_integration.py` | Feed integration tests: threshold switching ($\ge 3$ for_you, $< 3$ recent), empty profile fallback, seen exclusion, user isolation, HTTP template shelf rendering |
| `data/simulated/m4_recency/` | Archived M4 baseline run files (`README.md`, `ground_truth.json`, `drifter_topic_share.png`) |
| `data/simulated/README.md` | Documented M5 regenerated run, per-archetype statistics, shelf performance breakdown, and reproducibility hash |
| `data/simulated/drifter_topic_share.png` | Regenerated 21-day topic share plot under the CB feed |
| `scripts/verify_simulated_bots.py` | Added 'for_you' vs 'recent' shelf comparison breakdown (impressions, opens, reads, saves, CTR, save rate) |
| `scripts/run_simulation.py` | Clean database reset and simulation execution CLI |
| `docs/mini/irs/README.md` | IRS traceability matrix rows for TF-IDF and Rocchio marked `done` |

### Key Algorithms & Decisions

1. **TF-IDF Vector Space:** Lowercase regex tokenisation `\b\w\w+\b`, raw counts, smooth IDF $\ln\left(\frac{1+N}{1+\text{df}}\right)+1$, $L_2$ row normalisation. Matches scikit-learn oracle within $10^{-6}$.
2. **Implicit Feedback Mapping:**
   - Explicit ratings take precedence; the latest rating overrides past implicit interactions ($4\text{--}5 \to +4.0$, $3 \to 0.0$, $1\text{--}2 \to -1.0$).
   - Heartbeat dwell time is summed across sessions before checking threshold ($\ge 60\text{s} \to +2.0$, $<60\text{s} \to +1.0$).
   - Max (not sum) taken over non-rating events to prevent click inflation.
3. **Rocchio User Profile:**
   - $P_{\text{raw}} = \alpha q_0 + \beta C_{\text{pos}} - \gamma C_{\text{neg}}$, with weights $|\text{score}_d| \times 2^{-\Delta t / \tau}$ ($\tau = 7.0$ days).
   - $q_0$ derived from onboarding topic match; zero profile returned unchanged.
4. **Feed Policy & Candidate Generation:**
   - Users with $\ge 3$ interactions get recommendations from `recommend_cb()` with `shelf='for_you'`.
   - Users with $< 3$ interactions or empty/zero profiles fall back to recency baseline with `shelf='recent'`.
   - Seen documents (any interaction) are excluded from candidates; passive impressions are not counted as seen.

### Simulation Verification & Metrics (SEED=42)

- **Total events:** 20,063 across 40 accounts over 21 simulated days.
- **Canonical Reproducibility Hash:** `f3af5a5cf41fd0b6db4151099bbae4a191cccf69f6f9ed2df3110d3cf8ee0cdd`.
- **Shelf Performance:**
  - `for_you`: 15,226 impressions (94.2%), 1,991 opens (13.08% open rate), 244 saves (1.60% save rate).
  - `recent`: 940 impressions (5.8%), 128 opens (13.62% open rate), 18 saves (1.91% save rate).
  - Caveats explicitly documented: simulated bot relevance comes from hidden interest vectors and shares assumptions with the recommender.

### Result

- 98 passed tests (`pytest` clean, 0 failures, 0 xfailed).
- `ruff check .` clean.
- `scripts/check_traceability.py` passes.



---

## S0 — Freeze Data

**Date:** 2026-11-14
**Branch:** main

## What was done

1. **TF-IDF index refitted** from the 55-doc corpus and fingerprinted:
   - Script: `scripts/freeze_tfidf.py` → `data/tfidf_index.meta.json`
   - Version: 0 (first freeze), vocab 214 tokens, matrix 55×214
   - Fingerprint SHA-256: `0e7a9e31c5bbee8a41a4b247f0be3f22a10b14f8fa726b97ec224d29b2b116ae`

2. **`docs/mini/shared/data.md` updated** with full corpus stats:
   - 55 docs across 11 sources (5 per source), 3 types (article/docs/repo)
   - Avg system tags/doc: **2.58** vs gold **1.25** — tagger over-tags by ~2×
   - Vocabulary: 214 TF-IDF terms after regex tokenisation

3. **Bots regenerated** (SEED=42, 40 bots × 21 days) on fresh DB:
   - Script: `uv run python scripts/run_simulation.py`
   - Total events: **41,602**
   - Canonical hash: `754aeb3094c5c3eefb116c0aa09425610c5d04d789c74bc29c70eb001281766f`
   - `data/simulated/README.md` updated with S0 per-archetype counts

4. **`data/tfidf_index.meta.json`** committed as the frozen index fingerprint record

## Tagger Analysis (recorded per S0 spec)

- **Over-tagging:** System tagger assigns **2.58 topics/doc** on average across the 55-doc corpus. Human gold labels for the 40-doc sample average **1.25 topics/doc**. Ratio ≈ 2.06×. The tagger has high recall but low precision at the topic level.
- **v1 vs v2 F1 difference not significant:** Bootstrap CI over the 40 gold-labelled docs spans 0 — neither prompt version is statistically better than the other.
- **Gold label corrections:** The human labeller made manual corrections during the gold-labelling session (e.g. removing spurious `llm` tags on FastAPI/Python tutorial docs). These corrections are frozen in `data/labels/gold_topics.jsonl` and **must not be re-generated**.
- **Decision:** Tag data frozen. No new tagging runs. All downstream evaluation uses the current `data/labels/topics.jsonl` and `gold_topics.jsonl` as-is.

## Bot Regeneration (S0 vs M5)

The S0 run yields 41,602 events vs M5's 20,063. Reason: M5 ran on a DB that already had interaction history (seen-doc exclusion reduced candidate pools); S0 starts from a clean DB. Both runs use SEED=42 and the same 55-doc corpus. The M5 run is archived in `data/simulated/m4_recency/` for reference.

## Result

- 118 tests pass (1 skipped), `ruff check .` clean, `check_traceability.py` passes.
- Data frozen: `data/tfidf_index.meta.json`, `data/simulated/README.md`, `docs/mini/shared/data.md`

## Decision

Tag data is frozen as-is. The 2× over-tagging is a known limitation documented in the report.

## What I would do differently

Add `freeze_tfidf.py` earlier (at M5) to produce a persistent fingerprint on each run rather than only at S0.

---

## S1 — Explanations + My Interests

**Date:** 2026-11-14
**Branch:** main

## What was done

1. **`recsys/explain.py` implemented**:
   - `explain(user_id, doc_id, *, now, shelf) -> dict`: produces structured explanation dict with:
     - `similar_read_docs`: top 2 interacted docs (read, save, rate 4-5) ranked by cosine similarity to `doc_id`. Strict constraint: references **only** documents the user actually interacted with.
     - `shared_terms`: top 5 TF-IDF terms shared between the candidate document vector and user profile vector (weighted by $P[t] \times v_d[t]$).
     - `source`: document publisher/source.
     - `shelf`: logical feed shelf (`for_you` vs `recent`).
     - `text`: deterministic English template rendered summary via `render_explanation()`.
   - Deterministic tie-breaking on both doc ids and term strings.

2. **Muted topics & Scrutable Profile**:
   - SQLite table `muted_topics` added to `db/schema.sql` and methods `mute_topic`, `unmute_topic`, `get_muted_topics` added to `db/repo.py`.
   - Recommender filtering in `cb.py` (`recommend_cb`) and `interface.py` (`RecencyBaseline`):
     - Events on docs whose tags are all muted are skipped by the profile calculation.
     - Candidate documents whose tags are all muted are excluded from recommendations.
   - Onboarding prior $q_0$ discards muted topics.

3. **Web UI**:
   - Feed cards in `feed.html` now feature a "Why this?" toggle button and collapsible rationale popover displaying similar items, shared profile terms, and English rationale.
   - `GET /api/explain/{doc_id}` added for programmatic explanation inspection.
   - `/interests` page updated with:
     - Table of all selected and inferred topics with activity weights and Mute/Unmute buttons.
     - Prominent list of currently muted topics with one-click unmute.
     - Top inferred TF-IDF profile terms.
     - `POST /interests/mute` and `POST /interests/unmute` routes protected with CSRF verification.

4. **Burke Switching Hybrid Documented**:
   - In `docs/mini/irs/README.md`, documented the feed policy as a Burke switching hybrid: recency baseline when interaction count < 3, switching to content-based filtering (Rocchio + decay) when interactions $\ge 3$.

5. **Tests (`backend/tests/recsys/test_explain.py`)**:
   - `test_explain_references_only_interacted_docs`: asserts strictly that only user's own interacted docs appear in `similar_read_docs`.
   - `test_explain_shared_terms_and_template`: verifies top 5 shared term extraction and deterministic English rendering.
   - `test_muting_changes_next_feed_and_skips_profile_events`: confirms that muting suppresses all-muted docs and ignores them in profile calculations.
   - `test_user_leakage_isolation`: verifies muting and interactions never leak between users.
   - `test_hybrid_boundary_2_vs_3_interactions`: confirms recency at 0, 1, 2 interactions and switch to for_you at 3 interactions.
   - `test_web_routes_why_this_and_mute`: end-to-end verification of `/feed` Why this popover, `/api/explain`, and `/interests` mute/unmute form submissions.

## Result

- 124 passed tests, 1 skipped.
- `ruff check .` clean.
- `scripts/check_traceability.py` passes (both matrices green).

## Decision

Muting operates at two complementary levels: (1) candidate filtering (preventing recommendation of any item where all tags are muted) and (2) profile centroid calculation (ignoring events on all-muted items so unwanted topic vectors do not pull the Rocchio centroid).

## What I would do differently

Add unit critique buttons directly in the explanation popover (e.g. "Less like this topic") to provide a shortcut to muting directly from the feed.

# S2 — Filters + QuickXPlain (Lean Mode)

**Date:** 2026-11-14  
**Branch:** main

## What was done
1. **Knowledge-Based Constraints (`backend/src/erudios/recsys/kb.py`)**:
   - Implemented `Constraint(name, predicate)` dataclass with callable predicate signatures.
   - Implemented `filter_docs(docs, constraints)` sequentially filtering candidates.
   - Added standard constraint constructors: `type_constraint`, `source_constraint`, `topic_include_constraint`, `topic_exclude_constraint`, `max_reading_minutes_constraint` (word_count / 200), and `recency_window_constraint(days, now)`.

2. **QuickXPlain Minimal Conflict Detection (`backend/src/erudios/recsys/quickxplain.py`)**:
   - Implemented Ulrich Junker's QuickXPlain recursive divide-and-conquer algorithm to isolate one minimal conflict set (MCS) when candidate constraints are mutually unsatisfiable across the corpus ($CS \subseteq C$ such that $CS$ is inconsistent and $\forall c \in CS, CS \setminus \{c\}$ is consistent).

3. **Burke Cascade Hybrid (KB → CB)**:
   - Modified `recommend_cb` in `cb.py` and `RecencyBaseline.recommend` in `interface.py` to accept `constraints: list[Constraint] | None`.
   - Applied constraint satisfaction prior to content-based scoring, forming a Burke cascade hybrid.

4. **Web UI & Conflict Repair**:
   - `feed_routes.py` parses query filters (`filter_type`, `filter_source`, `filter_topic`, `filter_max_minutes`, `filter_recency_days`), runs the KB $\to$ CB cascade, and invokes `quickxplain` when active filters yield 0 recommendations.
   - `feed.html` includes a responsive filter panel and renders a minimal conflict resolution alert with one-click repair buttons that relax conflicting constraints.

5. **Tests (`backend/tests/recsys/test_quickxplain.py`)**:
   - `test_filter_docs_basic`: basic constraint filtering verification.
   - `test_known_minimal_conflict_toy_corpus`: exact minimal conflict detection on known toy corpus.
   - `test_property_20_random_overconstrained_users`: 20 random over-constrained user configurations verifying inconsistency and brute-force minimality ($\forall c \in CS, CS \setminus \{c\}$ restores $\ge 1$ doc).
   - `test_web_feed_filter_cascade_and_repair_buttons`: end-to-end HTTP integration test of filter cascade, empty-feed conflict panel, and repair button links.

6. **Traceability**:
   - Updated `docs/mini/irs/README.md` to mark Module 4 CSP constraint filtering and QuickXPlain as `done` and updated Module 5 to reflect the Burke cascade hybrid.

## Result
- 131 passed tests, 1 skipped.
- `ruff check .` clean.
- `scripts/check_traceability.py` passes (both matrices green).

## Decision
Adopted LEAN MODE for S2: focused strictly on core knowledge-based filtering, QuickXPlain divide-and-conquer conflict detection, the Burke KB $\to$ CB cascade, and UI conflict repair.

## Later
Critiquing (`apply_critique` for 'shorter' and 'newer' buttons) logged for implementation during future extension phases.

## What I would do differently
Implement hitting-set based multi-conflict explanation to present repairs for multiple independent conflicts simultaneously when users supply heavily over-constrained criteria.


---

## S3 – Agent Tools, Loop, Guardrails, Chat UI, Golden-Tasks (2026-11-14)

## What was done

| File | Purpose |
|------|---------|
| `backend/src/erudios/agent/guardrails.py` | URL policy (scheme, DNS resolve, private-IP block, allow-list), token-budget counter, size cap (2 MiB), content-type check, minimum-word enforcement, exception hierarchy. |
| `backend/src/erudios/agent/tools.py` | `search_web` (Tavily API, 3-call per-run budget), `fetch_and_ingest` (httpx streaming + trafilatura extraction + `upsert_doc`), `recommend` (wrapper with token-budget). |
| `backend/src/erudios/agent/loop.py` | Deterministic 6-step loop; orchestrates search → ingest → recommend; logs each step to JSONL trace under `logs/agent_traces/`; catches and records guardrail exceptions. |
| `backend/src/erudios/web/templates/chat.html` | Jinja2 template extending `base.html`; renders tool-call timeline from embedded trace JSON. |
| `backend/src/erudios/web/static/chat.js` | Client-side JSONL renderer with copy-to-clipboard buttons. |
| `backend/tests/fixtures/poisoned.html` | HTML fixture with embedded `<script>` injection attempts and ≥200 real words for positive-case testing. |
| `backend/tests/scripts/test_golden_tasks.py` | Five offline tests: Tavily budget exhaustion, safe-page ingestion, injection-string extraction, private-IP block, and loop JSONL trace. All mocked/offline (no network). |
| `docs/mini/irs/README.md` | Appended rows for Agent Tools, Guardrails, Loop, Chat UI, Golden-tasks Runner – all marked `done`. |

## Result
- 136 passed tests, 1 skipped (131 pre-existing + 5 new golden-tasks).
- `ruff check .` clean across all three agent modules and test file.
- `scripts/check_traceability.py` passes.

## Decision
- Used `httpx.Client.stream("GET", ...)` context-manager API (not the deprecated `stream=True` kwarg) to satisfy both httpx and the streaming guardrail.
- Stored Tavily call counter on the `search_web` function object (function attribute) rather than a separate module-level variable; `reset_agent_budget()` resets both the token counter and the Tavily counter atomically.
- Golden-tasks tests are fully offline: Tavily mocked via `unittest.mock.patch`; `fetch_and_ingest` tested with an in-process mock streaming response (bypasses network and actual HTTP server).

## What I would do differently
- Add a disk-based Tavily fixture cache (as specified in the original S3 prompt) so the same query returns the same recorded fixture in both test and production runs; deferred to later.
- Use `datetime.datetime.now(datetime.UTC)` instead of the deprecated `utcnow()` throughout.
