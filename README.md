# mini-erudios

An adaptive docs-reading website serving as a university project for two courses:
**AIE417 Selected Topics in AI 1 (LLMs)** and **Intelligent Recommender Systems (IRS)**.

It ingests documents from an allow-listed set of sources, builds an evolving per-user
interest profile, and drives recommendations (content-based, collaborative filtering,
knowledge-based, hybrid) with explanations and a scrutable profile page.
An LLM-powered agent can discover new documents via the Tavily search API.

## How to run

```bash
# Install all dependencies (reads pyproject.toml and uv.lock)
uv sync

# Run the test suite
uv run pytest

# Check code style
uv run ruff check .

# Verify traceability matrices (CI gate)
uv run python scripts/check_traceability.py
```

## Repo layout (condensed)

```
backend/src/erudios/   # core Python package
  ingest/ corpus/ users/ recsys/ eval/ llm/ agent/
  db/        schema.sql, repo.py
  web/       app.py, auth.py, routes/, templates/, static/
  bots/      archetypes.py, runner.py
  analytics/ trending.py, funnel.py, segments.py, topics.py
backend/tests/         # pytest suite
data/                  # sources.yml allow-list; raw/corpus/labels/splits (gitignored or local)
docs/mini/             # MILESTONES.md, LOG.md, per-course traceability READMEs
prompts/               # versioned LLM prompt files (name.v1.md)
reports/               # eval outputs (gitignored)
scripts/               # check_traceability.py and other utilities
```

## Rules summary

- Core algorithms (TF-IDF, cosine, Rocchio, CF, SVD, agent loop …) are human-written.
  See `CLAUDE.md §3` for the full division of labour.
- No network calls in tests (`FakeLLM`; no-network policy enforced).
- Secrets live in `.env` only (see `.env.example`).
- Run `ruff check . && pytest` before every commit.
