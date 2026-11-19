"""
backend/tests/recsys/test_cb_feed_integration.py

Integration tests for Content-Based Recommender feed wiring (M5 Phase E.2):
1. Users with >= 3 interactions get recommend_cb with shelf='for_you'.
2. Users with < 3 interactions keep recency with shelf='recent'.
3. Empty or zero profile falls back to recency with shelf='recent'.
4. Seen documents (interacted with) are never returned in the feed.
5. Isolation: User A's feed is unaffected by User B's events.
6. M3/M4 behaviour intact (auth, CSRF, feed rendering, event logging).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _reset_env(tmp_path, monkeypatch):
    """Each test gets an isolated temporary SQLite DB and resets index."""
    db_file = tmp_path / "test_cb_feed.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-do-not-use")
    monkeypatch.setenv("SIMULATION", "0")

    from erudios.db import repo
    repo.reset_conn()

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = False

    from erudios.recsys.cb import reset_global_index
    reset_global_index()

    yield

    repo.reset_conn()
    reset_global_index()


@pytest.fixture()
def client():
    from erudios.web.app import app
    return TestClient(app, raise_server_exceptions=True)


def _populate_test_corpus():
    """Populate repository with a small known corpus and fit the TF-IDF index."""
    from erudios.db import repo
    from erudios.recsys.cb import build_tfidf

    now_iso = datetime.now(UTC).isoformat()
    docs = [
        {
            "id": "doc_py_1",
            "url": "https://example.com/py1",
            "title": "FastAPI Web Architecture in Python",
            "text": "fastapi python async backend web services sql",
            "source": "test",
            "type": "article",
            "language": "en",
            "published_at": now_iso,
            "fetched_at": now_iso,
            "word_count": 400,
            "topics": ["python", "backend"],
        },
        {
            "id": "doc_py_2",
            "url": "https://example.com/py2",
            "title": "Python Concurrency and Asyncio Internals",
            "text": "python asyncio concurrency backend performance",
            "source": "test",
            "type": "article",
            "language": "en",
            "published_at": now_iso,
            "fetched_at": now_iso,
            "word_count": 550,
            "topics": ["python", "backend"],
        },
        {
            "id": "doc_ai_1",
            "url": "https://example.com/ai1",
            "title": "Large Language Models and Transformer Evals",
            "text": "llm transformer evals rag prompt engineering",
            "source": "test",
            "type": "article",
            "language": "en",
            "published_at": now_iso,
            "fetched_at": now_iso,
            "word_count": 600,
            "topics": ["llm", "evals"],
        },
        {
            "id": "doc_ai_2",
            "url": "https://example.com/ai2",
            "title": "RAG Pipelines and Vector Retrieval Systems",
            "text": "rag retrieval vector embeddings search llm",
            "source": "test",
            "type": "article",
            "language": "en",
            "published_at": now_iso,
            "fetched_at": now_iso,
            "word_count": 450,
            "topics": ["rag", "llm"],
        },
        {
            "id": "doc_sec_1",
            "url": "https://example.com/sec1",
            "title": "Network Security and Cryptographic Protocols",
            "text": "security cryptography network protocols auth",
            "source": "test",
            "type": "article",
            "language": "en",
            "published_at": now_iso,
            "fetched_at": now_iso,
            "word_count": 500,
            "topics": ["security"],
        },
    ]

    for d in docs:
        repo.upsert_doc(d)

    build_tfidf(docs)
    return docs


def _signup(client: TestClient, username: str, password: str = "pass123") -> int:
    from erudios.db import repo

    r_get = client.get("/signup", follow_redirects=False)
    csrf = r_get.cookies.get("csrf_token", "")
    r_post = client.post(
        "/signup",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r_post.status_code == 303
    row = repo.get_user_by_username(username)
    assert row is not None
    return int(row["id"])


def test_recency_below_threshold(client: TestClient):
    """User with < 3 interactions receives recency baseline with shelf='recent'."""
    _populate_test_corpus()
    user_id = _signup(client, "alice")

    from erudios.db import repo
    now_iso = datetime.now(UTC).isoformat()
    # Log only 2 interactions (below threshold of 3)
    repo.log_event(user_id=user_id, doc_id="doc_py_1", event_type="open", ts=now_iso)
    repo.log_event(user_id=user_id, doc_id="doc_py_2", event_type="open", ts=now_iso)

    from erudios.recsys.interface import make_recommender
    recommender = make_recommender()
    recs = recommender.recommend(user_id, k=5)

    assert len(recs) > 0
    # Every recommended document must have shelf='recent'
    for r in recs:
        assert r["shelf"] == "recent"


def test_cb_above_threshold(client: TestClient):
    """User with >= 3 interactions receives CB recommendations with shelf='for_you'."""
    _populate_test_corpus()
    user_id = _signup(client, "bob")

    from erudios.db import repo
    now_iso = datetime.now(UTC).isoformat()
    # Log 3 positive interactions on python/backend docs
    repo.log_event(user_id=user_id, doc_id="doc_py_1", event_type="open", ts=now_iso)
    repo.log_event(user_id=user_id, doc_id="doc_py_1", event_type="save", ts=now_iso)
    repo.log_event(user_id=user_id, doc_id="doc_py_2", event_type="rate", ts=now_iso, value=5)

    from erudios.recsys.interface import make_recommender
    recommender = make_recommender()
    recs = recommender.recommend(user_id, k=5)

    assert len(recs) > 0
    # Shelf must be 'for_you'
    for r in recs:
        assert r["shelf"] == "for_you"


def test_seen_docs_never_returned(client: TestClient):
    """Interacted documents are never returned in candidate recommendations."""
    _populate_test_corpus()
    user_id = _signup(client, "charlie")

    from erudios.db import repo
    now_iso = datetime.now(UTC).isoformat()
    interacted_docs = {"doc_py_1", "doc_py_2", "doc_ai_1"}
    for did in interacted_docs:
        repo.log_event(user_id=user_id, doc_id=did, event_type="open", ts=now_iso)

    from erudios.recsys.interface import make_recommender
    recommender = make_recommender()
    recs = recommender.recommend(user_id, k=10)

    returned_ids = {r["id"] for r in recs}
    # None of the interacted documents may appear
    assert returned_ids.isdisjoint(interacted_docs)


def test_fallback_on_empty_profile(client: TestClient):
    """If CB produces no recommendations, recommender gracefully falls back to recency."""
    _populate_test_corpus()
    user_id = _signup(client, "dave")

    from erudios.db import repo
    now_iso = datetime.now(UTC).isoformat()
    # Log 3 neutral ratings (value 3 -> 0.0), which are excluded from centroids
    # This leaves an empty profile (zero vector), which triggers the recency fallback
    repo.log_event(user_id=user_id, doc_id="doc_sec_1", event_type="rate", ts=now_iso, value=3)
    repo.log_event(user_id=user_id, doc_id="doc_sec_1", event_type="rate", ts=now_iso, value=3)
    repo.log_event(user_id=user_id, doc_id="doc_sec_1", event_type="rate", ts=now_iso, value=3)

    from erudios.recsys.interface import make_recommender
    recommender = make_recommender()
    recs = recommender.recommend(user_id, k=5)

    assert len(recs) > 0
    # Fallback shelf must be 'recent'
    for r in recs:
        assert r["shelf"] == "recent"


def test_user_feed_isolation(client: TestClient):
    """User A's feed is completely unaffected by User B's interaction events."""
    _populate_test_corpus()
    user_a = _signup(client, "user_a")
    user_b = _signup(client, "user_b")

    from erudios.db import repo
    now_iso = datetime.now(UTC).isoformat()
    # User A has 3 interactions on Python docs
    repo.log_event(user_id=user_a, doc_id="doc_py_1", event_type="save", ts=now_iso)
    repo.log_event(user_id=user_a, doc_id="doc_py_1", event_type="open", ts=now_iso)
    repo.log_event(user_id=user_a, doc_id="doc_py_2", event_type="rate", ts=now_iso, value=5)

    from erudios.recsys.interface import make_recommender
    recommender = make_recommender()
    recs_a_before = recommender.recommend(user_a, k=5)

    # User B arrives and floods the DB with opposing events on all docs
    for did in ["doc_py_1", "doc_py_2", "doc_ai_1", "doc_ai_2", "doc_sec_1"]:
        repo.log_event(user_id=user_b, doc_id=did, event_type="dismiss", ts=now_iso)
        repo.log_event(user_id=user_b, doc_id=did, event_type="rate", ts=now_iso, value=1)

    recs_a_after = recommender.recommend(user_a, k=5)

    # User A's recommendations must remain identical in ID, ranking, and shelf
    ids_before = [r["id"] for r in recs_a_before]
    ids_after = [r["id"] for r in recs_a_after]
    shelves_before = [r["shelf"] for r in recs_a_before]
    shelves_after = [r["shelf"] for r in recs_a_after]

    assert ids_before == ids_after
    assert shelves_before == shelves_after


def test_feed_route_renders_shelves(client: TestClient):
    """Feed HTTP endpoint correctly renders 'recent' and 'for_you' shelf labels."""
    _populate_test_corpus()
    _signup(client, "emma")

    # Brand new user -> feed renders with shelf 'recent'
    r1 = client.get("/feed")
    assert r1.status_code == 200
    assert "recent" in r1.text

    # Log 3 positive interactions for user emma
    from erudios.db import repo
    now_iso = datetime.now(UTC).isoformat()
    emma_row = repo.get_user_by_username("emma")
    assert emma_row is not None
    user_id = emma_row["id"]

    repo.log_event(user_id=user_id, doc_id="doc_py_1", event_type="save", ts=now_iso)
    repo.log_event(user_id=user_id, doc_id="doc_py_1", event_type="open", ts=now_iso)
    repo.log_event(user_id=user_id, doc_id="doc_py_2", event_type="rate", ts=now_iso, value=5)

    # Feed now renders with 'for_you'
    r2 = client.get("/feed")
    assert r2.status_code == 200
    assert "for_you" in r2.text


def test_cold_start_onboarding_topics_different_feeds(client: TestClient):
    """Users with < 3 interactions and different onboarding topics get different top feeds."""
    from erudios.db import repo
    from erudios.recsys.interface import make_recommender

    _populate_test_corpus()
    u1_id = _signup(client, "cold_user_1")
    u2_id = _signup(client, "cold_user_2")

    repo.set_interests(u1_id, ["python", "backend"], source="onboarding")
    repo.set_interests(u2_id, ["llm", "rag"], source="onboarding")

    recommender = make_recommender()
    recs_1 = recommender.recommend(u1_id, k=10)
    recs_2 = recommender.recommend(u2_id, k=10)

    assert len(recs_1) > 0
    assert len(recs_2) > 0
    assert any(r["shelf"] == "for_you_topics" for r in recs_1)
    assert any(r["shelf"] == "for_you_topics" for r in recs_2)
    # Different onboarding topics must produce different top-10 document rankings
    assert [r["id"] for r in recs_1] != [r["id"] for r in recs_2]

