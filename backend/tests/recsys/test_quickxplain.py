"""
backend/tests/recsys/test_quickxplain.py

Tests for S2: Knowledge-based constraints, filter_docs, and QuickXPlain minimal conflict sets.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime

from erudios.recsys.kb import (
    Constraint,
    filter_docs,
    max_reading_minutes_constraint,
    recency_window_constraint,
    source_constraint,
    topic_exclude_constraint,
    topic_include_constraint,
    type_constraint,
)
from erudios.recsys.quickxplain import quickxplain


def test_filter_docs_basic():
    """Verify filter_docs correctly applies constraints."""
    docs = [
        {"id": "d1", "type": "article", "source": "Blog A", "topics": ["python"], "word_count": 400, "published_at": "2026-01-01T00:00:00Z"},
        {"id": "d2", "type": "docs", "source": "Docs B", "topics": ["apis"], "word_count": 800, "published_at": "2026-01-05T00:00:00Z"},
        {"id": "d3", "type": "repo", "source": "GitHub C", "topics": ["llm"], "word_count": 2000, "published_at": "2026-01-10T00:00:00Z"},
    ]

    c_type = type_constraint("article")
    c_max_min = max_reading_minutes_constraint(3.0)  # 400 / 200 = 2.0 <= 3.0

    filtered = filter_docs(docs, [c_type, c_max_min])
    assert len(filtered) == 1
    assert filtered[0]["id"] == "d1"


def test_known_minimal_conflict_toy_corpus():
    """Verify QuickXPlain identifies exact minimal conflict on toy corpus."""
    docs = [
        {"id": "d1", "type": "article", "source": "Blog A", "topics": ["python"], "word_count": 400, "published_at": "2026-01-01T00:00:00Z"},
        {"id": "d2", "type": "docs", "source": "Docs B", "topics": ["apis"], "word_count": 800, "published_at": "2026-01-05T00:00:00Z"},
        {"id": "d3", "type": "repo", "source": "GitHub C", "topics": ["llm"], "word_count": 2000, "published_at": "2026-01-10T00:00:00Z"},
    ]

    # Known minimal conflict: type must be article AND type must be repo
    c_article = type_constraint("article")
    c_repo = type_constraint("repo")
    c_python = topic_include_constraint("python")

    constraints = [c_article, c_repo, c_python]

    def is_consistent(subset: list[Constraint]) -> bool:
        return len(filter_docs(docs, subset)) > 0

    assert not is_consistent(constraints)

    conflict = quickxplain(constraints, is_consistent)
    # The minimal conflict is {c_article, c_repo}
    assert set(conflict) == {c_article, c_repo}

    # Verify conflict properties:
    # 1. Inconsistent
    assert not is_consistent(conflict)
    # 2. Minimal: removing either constraint restores consistency
    for c in conflict:
        relaxed = [x for x in conflict if x != c]
        assert is_consistent(relaxed)


def test_property_20_random_overconstrained_users():
    """Property test on 20 random over-constrained users: conflict is inconsistent and minimal."""
    # Synthetic corpus with diverse attribute combinations
    rng = random.Random(42)
    types = ["article", "docs", "repo"]
    sources = ["Source A", "Source B", "Source C"]
    all_topics = ["python", "llm", "rag", "evals", "apis"]

    corpus = []
    for i in range(30):
        corpus.append({
            "id": f"doc_{i}",
            "type": rng.choice(types),
            "source": rng.choice(sources),
            "topics": rng.sample(all_topics, k=rng.randint(1, 3)),
            "word_count": rng.randint(200, 3000),
            "published_at": f"2026-01-{rng.randint(1, 25):02d}T00:00:00Z",
        })

    def is_consistent(subset: list[Constraint]) -> bool:
        return len(filter_docs(corpus, subset)) > 0

    now = datetime(2026, 1, 30, 0, 0, 0, tzinfo=UTC)

    tested_cases = 0
    attempts = 0

    while tested_cases < 20 and attempts < 200:
        attempts += 1
        # Generate random constraint candidate pool
        cand_pool: list[Constraint] = []
        if rng.random() > 0.3:
            cand_pool.append(type_constraint(rng.choice(types)))
        if rng.random() > 0.3:
            cand_pool.append(source_constraint(rng.choice(sources)))
        if rng.random() > 0.3:
            cand_pool.append(topic_include_constraint(rng.choice(all_topics)))
        if rng.random() > 0.3:
            cand_pool.append(topic_exclude_constraint(rng.choice(all_topics)))
        if rng.random() > 0.3:
            cand_pool.append(max_reading_minutes_constraint(rng.choice([1.0, 2.0, 3.0, 5.0])))
        if rng.random() > 0.3:
            cand_pool.append(recency_window_constraint(rng.choice([5.0, 10.0, 15.0]), now=now))

        # We need an OVER-CONSTRAINED set (inconsistent on corpus)
        if len(cand_pool) >= 2 and not is_consistent(cand_pool):
            conflict = quickxplain(cand_pool, is_consistent)

            # Property 1: Conflict must be non-empty and a subset of candidate pool
            assert len(conflict) > 0
            assert set(conflict).issubset(set(cand_pool))

            # Property 2: Conflict must be inconsistent
            assert not is_consistent(conflict), f"Conflict {conflict} is not inconsistent!"

            # Property 3: Minimality by brute force: removing ANY single constraint must restore >= 1 doc
            for c in conflict:
                relaxed = [x for x in conflict if x != c]
                assert is_consistent(relaxed), (
                    f"Conflict is not minimal! Removing {c} leaves {relaxed} which is still inconsistent."
                )

            tested_cases += 1

    assert tested_cases == 20, f"Expected 20 test cases, only found {tested_cases}"



def test_web_feed_filter_cascade_and_repair_buttons(tmp_path, monkeypatch):
    """Test web filter panel, KB -> CB cascade, QuickXPlain minimal conflict, and repair buttons."""
    test_db = tmp_path / "test_quickxplain_web.db"
    monkeypatch.setenv("DB_PATH", str(test_db))
    monkeypatch.setenv("FAST_HASHER", "1")

    from erudios.db import repo
    repo.reset_conn()
    repo.get_conn()

    # Seed test corpus with known attributes
    docs = [
        {
            "id": "doc_art_python",
            "url": "https://example.com/art_python",
            "title": "Python Deep Dive Article",
            "source": "TechBlog",
            "type": "article",
            "language": "en",
            "published_at": "2026-01-10T00:00:00Z",
            "fetched_at": "2026-01-10T00:00:00Z",
            "word_count": 600,
            "text": "Deep dive into python internals and memory management.",
            "content_hash": "h1",
            "topics": ["python"],
        },
        {
            "id": "doc_docs_api",
            "url": "https://example.com/docs_api",
            "title": "API Reference Documentation",
            "source": "DocsSite",
            "type": "docs",
            "language": "en",
            "published_at": "2026-01-15T00:00:00Z",
            "fetched_at": "2026-01-15T00:00:00Z",
            "word_count": 1200,
            "text": "Complete API documentation reference for developers.",
            "content_hash": "h2",
            "topics": ["apis"],
        },
    ]
    for d in docs:
        repo.upsert_doc(d)

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = True
    fr.sync_tfidf_index()

    from erudios.web.app import app
    from starlette.testclient import TestClient

    client = TestClient(app, follow_redirects=False)

    # Sign up
    r_get = client.get("/signup")
    csrf = r_get.cookies.get("csrf_token", "")
    signup_resp = client.post(
        "/signup",
        data={"username": "filter_tester", "password": "password123", "password_confirm": "password123", "csrf_token": csrf},
    )
    session_cookie = signup_resp.cookies.get("session") or signup_resp.cookies.get("session_token")
    if not session_cookie:
        r_login = client.get("/login")
        login_csrf = r_login.cookies.get("csrf_token", "")
        login_resp = client.post(
            "/login",
            data={"username": "filter_tester", "password": "password123", "csrf_token": login_csrf},
        )
        session_cookie = login_resp.cookies.get("session") or login_resp.cookies.get("session_token")
    client.cookies.set("session", session_cookie)

    # 1. Normal filter matching doc_art_python
    resp_match = client.get("/feed?filter_type=article")
    assert resp_match.status_code == 200
    assert "Python Deep Dive Article" in resp_match.text
    assert "API Reference Documentation" not in resp_match.text

    # 2. Conflicting filters: type=article AND source=DocsSite (no doc has both)
    resp_conflict = client.get("/feed?filter_type=article&filter_source=DocsSite")
    assert resp_conflict.status_code == 200
    assert "No documents match all selected filters" in resp_conflict.text
    assert "QuickXPlain Conflict Explanation" in resp_conflict.text

    # Verify repair buttons are present for both constraints
    assert 'Repair: Remove "type == article"' in resp_conflict.text
    assert 'Repair: Remove "source == DocsSite"' in resp_conflict.text

    # 3. Follow repair button to remove filter_type: should keep filter_source=DocsSite
    # Check that repair link for filter_type restores doc_docs_api
    resp_repaired = client.get("/feed?filter_source=DocsSite")
    assert resp_repaired.status_code == 200
    assert "API Reference Documentation" in resp_repaired.text
    assert "Python Deep Dive Article" not in resp_repaired.text
