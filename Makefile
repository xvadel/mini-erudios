.PHONY: test lint eval ingest serve bots analytics trace

# Run all tests
test:
	uv run pytest

# Lint with ruff
lint:
	uv run ruff check .

# Run offline evaluation
eval:
	uv run python -m erudios.eval.run

# Ingest corpus from sources.yml
ingest:
	uv run python -m erudios.ingest

# Start the web server (dev mode)
serve:
	uv run uvicorn erudios.web.app:app --reload --host 0.0.0.0 --port 8000

# Run behaviour bots simulation
bots:
	uv run python -m erudios.bots.runner

# Run analytics pipeline (generates plots + results.md)
analytics:
	uv run python -m erudios.analytics.run

# Check traceability matrices (CI gate)
trace:
	uv run python scripts/check_traceability.py

# Run all CI checks (same as GitHub Actions)
ci: lint test trace
