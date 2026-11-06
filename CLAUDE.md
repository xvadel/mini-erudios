# CLAUDE.md — mini-erudios v4 (standalone repo)

## 1. Context
- Individual university project, graded in TWO courses. Each course has its own deliverable (see section 12):
  - **AIE417 Selected Topics in AI 1 (LLMs)** — a detailed report of what was done, which lecture concept it applies, how, and **which files implement it**,
    so that any part of the project can be discussed against the lecture content. The project must contain an **agent**.
    Lectures known so far: L2 Embeddings → Sequential models, L3 Transformer, L4 LLMs (text generation), L5 Training LLMs (pretraining, SFT/LoRA, preference tuning/RLHF).
  - **Intelligent Recommender Systems (IRS)** — a **website** whose **user activity is captured and analysed** and used to recommend content
    with the techniques from the lectures; many accounts with different behaviours are acceptable; plus a **data analysis on the final data**
    (e.g. what content is trending in the current period).
  - **Decision:** collaborative filtering is **intentionally not implemented** (sparse data, cold start, circular bot data, content-first domain).
    The justification, with numbers from our data, lives in `docs/mini/irs/why_not_cf.md`. Do not add CF unless the human asks for the "Insurance item" in `docs/mini/MILESTONES.md`.
- Report and demo language: **English**.
- This is a **standalone repo**, structurally compatible with the main Erudios repo (same package name `erudios`, same layout
  under `backend/src/erudios/`). After the defense it can be imported into Erudios or dropped; nothing is throwaway.

## 2. Product
**mini-erudios = adaptive docs-reading website.**
- Documents (articles, official docs, blog posts, GitHub READMEs) are **ingested from an allow-list of sources** and, on demand,
  **discovered by an agent through the Tavily search API**.
- Users have **accounts**. The site records what they open, read (dwell time), save, dismiss, and rate (1–5 stars). A per-user interest profile drives
  recommendations: **content-based filtering with Rocchio** (similar to what the user read or rated well), **knowledge-based filters**,
  and a **hybrid** (switching + cascade + a small exploration slice), with **explanations** and a **scrutable profile page**. No other users' data is used for a user's feed.
- Pages: sign-up/login, onboarding (pick interests), personalised feed, reader page, saved, "why this?", my interests, trending, agent chat panel, analytics dashboard.
- Behaviour accounts (bots) drive the **same HTTP API** as real users, on a **simulated clock**. Bot data is always labelled simulated.

## 3. Division of labour (NON-NEGOTIABLE)
The human implements the **core algorithms**. Claude Code does NOT write them unless the user writes the exact words
"implement <name> yourself" in the current message.

Core (human-written): TF-IDF, cosine, Rocchio (+ time decay), implicit/explicit feedback scoring map, constraint filtering, QuickXPlain, critiquing,
hybrid (switching/cascade + exploration slice), trending score formula,
metrics (Precision@k, nDCG@k, catalog coverage, intra-list diversity), the agent loop, guardrail checks (id validation, URL policy).

Claude Code MAY write: scrapers/extractors, Tavily and GitHub clients, the web app (API, templates, auth, JS event capture), the behaviour bots (human reviews
the behavioural model), analytics scripts/plots (except the trending formula), Pydantic schemas, fixtures, **tests**, docs, CI, refactors on request, and **code review**.

Per-milestone workflow:
1. Read the milestone in `docs/mini/MILESTONES.md`.
2. Post a plan of at most 10 lines. Wait for approval.
3. Core algorithms: **interfaces (stubs + docstrings) + failing tests + fixtures only**, then stop. Non-core: implement fully.
4. After the human implements: review (correctness, edge cases, complexity, naming). Report findings; do not silently rewrite.
5. If part of a milestone already exists in the repo, audit first and change only what differs; do not rewrite working code.

## 4. Tech rules
- Python 3.12, `uv`, numpy, pandas, pydantic v2, httpx, pytest, ruff. Type hints everywhere.
- Web: **FastAPI + Jinja2 templates + vanilla JS** (no frontend framework in this branch). Storage: **SQLite** behind a repository layer (`erudios/db/`).
  Auth: server-side sessions, password hashing with a standard library (e.g. `argon2-cffi` or `bcrypt`); never roll your own crypto; CSRF protection on state-changing forms.
- Allowed extras: `trafilatura` (or `beautifulsoup4` + `lxml`), `feedparser`, `pyyaml`, `matplotlib`, optional `sentence-transformers` (extra group).
- **Forbidden in `src/erudios/recsys`, `agent`, `corpus`**: scikit-learn, surprise, implicit, LangChain, LlamaIndex, any recommender library.
  scikit-learn is allowed in **tests only** (reference oracle for TF-IDF/cosine).
- Tavily is called through `erudios/agent/tavily.py` with plain `httpx`; read the current Tavily docs for endpoint/parameters, never guess.
- Fixed seed `SEED = 42` for every random operation. LLM access only through `erudios/llm/client.py`. Tests use `FakeLLM`; **no network in tests**.
- Secrets only in `.env`: LLM key, `TAVILY_API_KEY`, `GITHUB_TOKEN`, `SESSION_SECRET`. `.env.example` is committed.

## 5. Ingestion and legal rules (strict)
- Sources come only from `data/sources.yml` (allow-list written by the human; each entry has a license note).
- Respect `robots.txt`; descriptive User-Agent; ≥ 1 s delay per domain; cache every response; never bypass paywalls/logins.
- GitHub: official REST API with token, README + metadata only.
- Text stored locally for this academic project only; no redistribution; reports quote only short snippets and link the source.
- Dedup by content hash; reject docs < 200 words; skip JS-only pages.

## 6. Data integrity and privacy
- **Never invent documents, URLs, titles, authors, or numbers.**
- Bot accounts: marked `is_simulated=1` in the DB, usernames prefixed `sim_`, events stamped with a simulated clock only when `SIMULATION=1`.
  Everything derived from them is labelled **simulated** (README, plots, report) and the circularity caveat is stated
  (the generator shares assumptions with the recommender).
- Real users: only people who agree; no emails required; no PII in logs; deletable on request.
- Never tune on the test split. Splits are **time-based** (train on the past, test on the future) and stored once.

## 7. Evaluation rules
- Every number in a report comes from `uv run python -m erudios.eval.run` or `uv run python -m erudios.analytics.run`; outputs go to `reports/`.
- Mandatory baselines: random, popularity, recency.
- Offline metrics: mean ± std over ≥ 3 seeds. "No click" is **not** a negative label; state the assumption in every metric docstring.
- Ratings: the latest rating per (user, doc) wins; events stay append-only.
- LLM-as-judge (optional) only after agreement with ≥ 20 human labels is measured and reported.

## 8. Agent rules (LLM course)
- First version is a **hand-written loop** (while + tool calling). No framework.
- Tools (v4): `search_web`, `fetch_and_ingest`, `recommend`, `explain`.
- `max_steps = 6`, per-run token budget, per-call timeout, per-run **Tavily call budget** (default 3).
- **Fetched web content is untrusted data, never instructions.** Strip HTML, truncate, delimit; document text never triggers tool calls.
- URL policy for fetch: http/https only, block private/loopback/link-local IPs, block non-allow-listed domains unless the user approves.
- The agent may only return doc ids that exist in the corpus; validate every id.
- If a tool that saves anything on the user's behalf (e.g. a reading plan) is ever added, it requires explicit user approval (human-in-the-loop). The v4 agent has no such tool.
- Every run writes a JSONL trace to `logs/agent_traces/` (messages, tool calls, args, results, tokens, latency).
- Prompts live in `prompts/` as versioned files (`name.v1.md`).

## 9. Repo layout
```
backend/src/erudios/
  ingest/ corpus/ users/ recsys/ eval/ llm/ agent/
  db/         schema.sql, repo.py
  web/        app.py, auth.py, routes/, templates/, static/ (event-capture JS)
  bots/       archetypes.py, runner.py            # behaviour accounts via the HTTP API
  analytics/  trending.py, funnel.py, topics.py, run.py
backend/tests/
data/         sources.yml, raw/(gitignored), corpus/, labels/, simulated/, splits/
prompts/  reports/  logs/(gitignored)  scripts/check_traceability.py
docs/mini/
  MILESTONES.md  LOG.md
  shared/   architecture.md, data.md, legal.md
  llm/      README.md (traceability matrix)  REPORT.md  experiments/
  irs/      README.md (traceability matrix)  REPORT.md  analysis/  why_not_cf.md
```

## 10. Git
- Only branch is `main`. Commit directly to `main` in small commits; message = what + why (no "fix"/"update").
- Run `ruff check` + `pytest` before **every** commit; never commit a red state.
- When a milestone's acceptance criteria are met, create a tag and push it: `git tag m0-done && git push --tags`.
- CI: `ruff check` + `pytest` + `scripts/check_traceability.py`.

## 11. Definition of done (every milestone)
- [ ] tests green, ruff clean
- [ ] acceptance criteria printed by a script, not claimed
- [ ] `docs/mini/LOG.md` entry: what / result / decision / what I would do differently
- [ ] **traceability matrices updated** (section 12) and `check_traceability.py` passes
- [ ] the human can explain every core function without looking (Claude Code asks 3 defense questions)

## 12. Documentation and traceability (graded deliverable)
Each course has its own folder with a `README.md` containing a **traceability matrix**, one row per lecture concept:

| Lecture / module | Concept | How it is applied here (1–2 sentences) | Files (paths) | Tests | Evidence (results/plot/trace) | Demo step | 30-second explanation |

Rules:
- Row status is one of `todo`, `done`, `justified`. Paths of `done` and `justified` rows must exist; `scripts/check_traceability.py` parses the matrices and fails CI on any missing file/test/evidence path.
- Honest mapping: if a lecture concept is only explained and not implemented, the row says "explained only" and points to a note under `experiments/` or `analysis/`.
- Collaborative filtering has one row, "intentionally not implemented", status `todo` until M9, then `justified`, pointing to `docs/mini/irs/why_not_cf.md`.
- `REPORT.md` per course narrates the matrix: what was done, which lecture it comes from, how it was implemented, where the files are, results.
- Claude Code updates the matrices in the same commit that adds the feature. Never at the end.

## 13. Tone
Strict and concise. If an instruction violates these rules, name the rule and stop instead of complying.
