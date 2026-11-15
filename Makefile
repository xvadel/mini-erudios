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

# Seed demo accounts
seed-demo:
	uv run python scripts/seed_demo.py

# Launch demo (one-command setup and server start)
demo:
	mkdir -p backend/src/erudios/web/static/reports/analytics
	cp reports/analytics/*.png backend/src/erudios/web/static/reports/analytics/ 2>/dev/null || true
	cp reports/*.png backend/src/erudios/web/static/reports/ 2>/dev/null || true
	uv run python -c "from erudios.db import repo; repo.get_conn()"
	uv run python -c "from erudios.web.routes.feed_routes import _ensure_corpus_loaded; _ensure_corpus_loaded()"
	uv run python scripts/seed_demo.py
	@echo "=================================================="
	@echo "🌐 Server starting on http://localhost:8000"
	@echo "👉 Login with: demo_new    / demopass123"
	@echo "👉 Login with: demo_active / demopass123"
	@echo "=================================================="
	uv run uvicorn erudios.web.app:app --host 0.0.0.0 --port 8000

# Run all CI checks (same as GitHub Actions)
ci: lint test trace
