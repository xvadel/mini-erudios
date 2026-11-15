"""
backend/tests/analytics/test_trending.py

Acceptance tests for trending_score calculation and /trending page.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from erudios.analytics.trending import (
    compute_trending_docs,
    compute_trending_topics,
    trending_score,
)
from fastapi.testclient import TestClient


def test_trending_score_event_weights():
    now = datetime(2026, 10, 21, 12, 0, 0, tzinfo=UTC)

    # Events happening exactly at 'now' (decay = 1.0)
    save_ev = {"doc_id": "doc1", "type": "save", "ts": now.isoformat()}
    read_ev = {"doc_id": "doc1", "type": "read", "ts": now.isoformat(), "dwell_seconds": 120}
    rate_ev = {"doc_id": "doc1", "type": "rate", "ts": now.isoformat(), "value": 5}
    open_ev = {"doc_id": "doc1", "type": "open", "ts": now.isoformat()}

    assert trending_score("doc1", [save_ev], now=now) == 3.0
    assert trending_score("doc1", [read_ev], now=now) == 2.0
    assert trending_score("doc1", [rate_ev], now=now) == 4.0
    assert trending_score("doc1", [open_ev], now=now) == 1.0


def test_trending_score_time_decay():
    now = datetime(2026, 10, 21, 12, 0, 0, tzinfo=UTC)

    # Event 3 days ago with half_life = 3.0 days -> decay = 0.5
    past_ts = (now - timedelta(days=3)).isoformat()
    ev = {"doc_id": "doc1", "type": "save", "ts": past_ts}

    score = trending_score("doc1", [ev], now=now, half_life_days=3.0)
    assert abs(score - 1.5) < 1e-4


def test_trending_score_window_cutoff():
    now = datetime(2026, 10, 21, 12, 0, 0, tzinfo=UTC)

    # Event 8 days ago: outside 7-day window, inside 30-day window
    past_8d = (now - timedelta(days=8)).isoformat()
    ev = {"doc_id": "doc1", "type": "save", "ts": past_8d}

    assert trending_score("doc1", [ev], now=now, window_days=7.0) == 0.0
    assert trending_score("doc1", [ev], now=now, window_days=30.0) > 0.0


def test_compute_trending_docs_and_topics():
    now = datetime(2026, 10, 21, 12, 0, 0, tzinfo=UTC)

    docs = [
        {"id": "docA", "title": "Doc A", "topics": ["python", "apis"]},
        {"id": "docB", "title": "Doc B", "topics": ["llm", "rag"]},
    ]

    events = [
        {"doc_id": "docA", "type": "open", "ts": now.isoformat()},
        {"doc_id": "docB", "type": "save", "ts": now.isoformat()},
    ]

    ranked_docs = compute_trending_docs(docs, events, now=now, window_days=7.0)
    assert len(ranked_docs) == 2
    assert ranked_docs[0]["id"] == "docB"
    assert ranked_docs[0]["trending_score"] == 3.0
    assert ranked_docs[1]["id"] == "docA"
    assert ranked_docs[1]["trending_score"] == 1.0

    ranked_topics = compute_trending_topics(docs, events, now=now, window_days=7.0)
    topic_map = {t["topic"]: t["score"] for t in ranked_topics}
    assert topic_map["llm"] == 3.0
    assert topic_map["python"] == 1.0


def test_trending_page_7_vs_30_days():
    import uuid

    from erudios.web.app import app

    client = TestClient(app)

    # First get CSRF token
    r = client.get("/signup")
    assert r.status_code == 200
    csrf = r.cookies.get("csrf_token", "")

    uname = f"trend_test_{uuid.uuid4().hex[:8]}"
    # Create session for a user
    resp_signup = client.post(
        "/signup",
        data={"username": uname, "password": "password123", "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp_signup.status_code == 200

    # 7-day request
    r7 = client.get("/trending?window=7")
    assert r7.status_code == 200
    assert "Trending (7-Day)" in r7.text
    assert "last 7 days" in r7.text

    # 30-day request
    r30 = client.get("/trending?window=30")
    assert r30.status_code == 200
    assert "Trending (30-Day)" in r30.text
    assert "last 30 days" in r30.text
