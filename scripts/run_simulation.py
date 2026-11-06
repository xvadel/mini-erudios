"""
scripts/run_simulation.py

Runs the complete 40-bot, 21-day behavioural simulation on mini-erudios
and prints the summary statistics + outputs from the database.

Usage:
    uv run python scripts/run_simulation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from erudios.bots.runner import run_simulation  # noqa: E402
from erudios.web.app import app  # noqa: E402

from scripts.verify_simulated_bots import generate_report  # noqa: E402


def main() -> None:
    from erudios.db import repo  # noqa: E402
    db_file = REPO_ROOT / "data" / "erudios.db"
    repo.reset_conn()
    if db_file.exists():
        db_file.unlink()

    print("Starting M5 Behaviour Bots Simulation with CB Recommender (40 bots × 21 days, SEED=42)...")
    stats = run_simulation(app=app, days=21, seed=42)
    print(f"Simulation completed: {stats['sessions_run']} sessions, {stats['actions_dispatched']} actions dispatched.")
    print("Generating database verification report and plots...")
    generate_report()


if __name__ == "__main__":
    main()
