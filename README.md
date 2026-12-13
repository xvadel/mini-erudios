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

## Local LLM Setup (Ollama — Default)

Mini-erudios defaults to local inference via **Ollama** (`llama3.2:3b`) with zero cloud API costs.

1. **Install Ollama:** Download from <https://ollama.com/download> and verify `ollama --version`.
2. **Pull the default model:**
   ```bash
   ollama pull llama3.2:3b
   ```
3. **Start the Ollama server** (if not already running as a background service):
   ```bash
   ollama serve
   ```
4. **Configure `.env`** (see `.env.example`):
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3.2:3b
   ```
5. **Switching back to a cloud provider:** Set `LLM_PROVIDER=cloud` along with `LLM_API_KEY` (and optional `LLM_BASE_URL`, `LLM_MODEL`, `LLM_ANALYSIS_MODEL`) in `.env`. Local mode never silently falls back to paid cloud providers.
6. **Structured outputs & local benchmark (M9/M9.1):**
   - `OllamaClient` enforces Pydantic JSON Schemas via Ollama's `/api/chat` `format` parameter (falling back to `"json"` on HTTP 400 if a model rejects complex schemas), with 1 bounded validation-error retry in production workflows.
   - Run the sequential local benchmark across `llama3.2:3b`, `phi4-mini`, and `qwen2.5` with:
     ```bash
     uv run python scripts/benchmark_ollama.py --models llama3.2:3b phi4-mini qwen2.5
     ```
7. **Troubleshooting:**
   - *Cannot connect to Ollama at http://localhost:11434*: verify `ollama serve` is running and `OLLAMA_BASE_URL` matches its port.
   - *Model not found*: run `ollama pull llama3.2:3b` (or verify `ollama list`).

## Rules summary

- Core algorithms (TF-IDF, cosine, Rocchio, CF, SVD, agent loop …) are human-written.
  See `CLAUDE.md §3` for the full division of labour.
- No network calls in tests (`FakeLLM`; no-network policy enforced).
- Secrets live in `.env` only (see `.env.example`).
- Run `ruff check . && pytest` before every commit.
