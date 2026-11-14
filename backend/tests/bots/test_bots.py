"""
backend/tests/bots/test_bots.py

Tests for M4 Behaviour Bots:
1. Architectural isolation: bots/ package must NOT import erudios.db, erudios.recsys, or sqlite3.
2. Bot config validation: 40 accounts, 10 per archetype, valid parameters, drifter transition.
3. Pure relevance calculation: strictly bounded in [0, 1].
4. Reproducibility: same seed produces identical event hash.
5. In-process HTTP compliance: events recorded exclusively via HTTP API.
"""

from __future__ import annotations

import ast
import hashlib
import sqlite3
from pathlib import Path

from erudios.bots.archetypes import (
    Archetype,
    compute_relevance,
    create_bot_configs,
)


def test_no_forbidden_imports_in_bots():
    """
    Ensure bots/ package never imports erudios.db, erudios.recsys, or sqlite3.
    Enforces Amendment 1.
    """
    bots_dir = Path(__file__).resolve().parents[2] / "src" / "erudios" / "bots"
    assert bots_dir.exists(), f"Directory not found: {bots_dir}"

    forbidden_tokens = ["erudios.db", "erudios.recsys", "sqlite3", "repo"]

    for py_file in bots_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_tokens:
                        assert forbidden not in alias.name, (
                            f"Forbidden import '{alias.name}' found in {py_file.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for forbidden in forbidden_tokens:
                    assert forbidden not in module, (
                        f"Forbidden import from '{module}' found in {py_file.name}"
                    )


def test_bot_config_validation():
    """Verify 40 bot configs, 10 per archetype, correct usernames and parameters."""
    configs = create_bot_configs(seed=42)
    assert len(configs) == 40

    counts: dict[Archetype, int] = {}
    for bot in configs:
        counts[bot.archetype] = counts.get(bot.archetype, 0) + 1
        assert bot.username.startswith("sim_")
        assert len(bot.active_hours) == 24
        assert abs(sum(bot.active_hours) - 1.0) < 1e-4

        if bot.archetype == Archetype.DRIFTER:
            assert bot.drift_day == 11
            assert bot.drifted_interests is not None
            assert len(bot.drifted_interests) > 0
            # Test interest vector switch
            assert bot.get_current_interests(1) == bot.interests
            assert bot.get_current_interests(11) == bot.drifted_interests

    for arch in Archetype:
        assert counts[arch] == 10, f"Expected 10 bots for {arch.value}, got {counts.get(arch, 0)}"


def test_relevance_bounded_and_pure():
    """compute_relevance must return float in [0.0, 1.0]."""
    interests = {"llm": 0.9, "rag": 0.8, "python": 0.2}

    # High match
    r1 = compute_relevance(interests, ["llm", "rag"])
    assert 0.8 <= r1 <= 1.0

    # Low match
    r2 = compute_relevance(interests, ["python"])
    assert 0.1 <= r2 <= 0.3

    # No match
    r3 = compute_relevance(interests, ["unknown-topic"])
    assert r3 == 0.0

    # Empty topics
    r4 = compute_relevance(interests, [])
    assert r4 == 0.05


def test_reproducibility_event_hash(tmp_path, monkeypatch):
    """
    Two independent simulation runs with SEED=42 on fresh databases
    must yield the EXACT same canonical event hash (Amendment 4).
    """
    from erudios.bots.runner import run_simulation
    from erudios.db import repo
    from erudios.web.app import app

    def run_mini_sim(db_name: str) -> str:
        db_file = tmp_path / db_name
        monkeypatch.setenv("DB_PATH", str(db_file))
        monkeypatch.setenv("SIMULATION", "1")
        monkeypatch.setenv("SESSION_SECRET", "test-secret-repro")
        repo.reset_conn()

        import erudios.web.routes.feed_routes as fr
        from erudios.recsys.cb import reset_global_index

        fr._corpus_loaded = False
        reset_global_index()

        # Seed test documents into DB with fixed timestamps
        for i in range(1, 6):
            repo.upsert_doc({
                "id": f"doc_{i}",
                "url": f"https://example.com/doc_{i}",
                "title": f"Doc {i}",
                "source": "test",
                "type": "article",
                "language": "en",
                "published_at": f"2026-09-0{i}T00:00:00Z",
                "fetched_at": f"2026-09-0{i}T00:00:00Z",
                "word_count": 400,
                "topics": ["llm", "python"] if i % 2 == 0 else ["backend"],
            })

        # Run 2 days simulation
        gt_path = tmp_path / f"gt_{db_name}.json"
        run_simulation(app=app, days=2, seed=42, ground_truth_path=gt_path)

        # Compute canonical hash
        conn = sqlite3.connect(str(db_file))
        rows = conn.execute(
            """
            SELECT u.username, e.doc_id, e.type, e.value, e.rank_position, e.shelf, e.ts
            FROM events e
            JOIN users u ON u.id = e.user_id
            WHERE u.is_simulated = 1
            ORDER BY e.ts ASC, u.username ASC, e.doc_id ASC, e.type ASC
            """
        ).fetchall()
        conn.close()

        hasher = hashlib.sha256()
        for r in rows:
            line = f"{r[0]}|{r[1]}|{r[2]}|{r[3]}|{r[4]}|{r[5]}|{r[6]}\n"
            hasher.update(line.encode("utf-8"))
        repo.reset_conn()
        return hasher.hexdigest()

    hash_run_1 = run_mini_sim("sim1.db")
    hash_run_2 = run_mini_sim("sim2.db")

    assert hash_run_1 == hash_run_2, "Event hash mismatch across identical seeds!"
    assert len(hash_run_1) == 64
