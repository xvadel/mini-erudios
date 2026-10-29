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
