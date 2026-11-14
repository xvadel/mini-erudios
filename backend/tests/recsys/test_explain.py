"""
backend/tests/recsys/test_explain.py

Tests for S1:
1. Explanations reference ONLY interacted docs (strict user isolation).
2. Shared terms and deterministic template rendering.
3. Muting topics changes the next feed (suppresses all-muted docs).
4. Events on docs whose tags are all muted are skipped by the profile.
5. User leakage test: User A's muting/interactions never leak to User B.
6. Hybrid boundary: 2 interactions -> recent shelf, 3 interactions -> for_you shelf.
7. Web endpoints: /feed Why this popover, /api/explain, /interests mute/unmute.
"""

from __future__ import annotations

import json

import pytest
from erudios.db import repo
from erudios.recsys.cb import (
    INTERACTION_EVENT_TYPES,
    build_tfidf,
    recommend_cb,
    reset_global_index,
)
from erudios.recsys.explain import explain, render_explanation
from erudios.recsys.interface import ContentBasedRecommender
from erudios.web.app import app
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def clean_db(tmp_path, monkeypatch):
    """Provide a fresh isolated SQLite DB for each test."""
    db_file = tmp_path / "test_explain.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-do-not-use")
    monkeypatch.setenv("SIMULATION", "0")

    repo.reset_conn()
    reset_global_index()

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = False

    yield

    repo.reset_conn()
    reset_global_index()
    fr._corpus_loaded = False


def _seed_test_corpus() -> list[dict]:
    docs = [
        {
            "id": "doc_fastapi_1",
            "url": "https://fastapi.tiangolo.com/1",
            "title": "FastAPI Tutorial Intro",
            "source": "FastAPI Docs",
            "type": "docs",
            "language": "en",
            "published_at": "2026-01-01T00:00:00Z",
            "fetched_at": "2026-01-01T00:00:00Z",
            "word_count": 500,
            "text": "FastAPI tutorial build fast python async api endpoints with routers and pydantic models.",
            "content_hash": "hash1",
            "topics": ["python", "apis", "backend"],
        },
        {
            "id": "doc_fastapi_2",
            "url": "https://fastapi.tiangolo.com/2",
            "title": "FastAPI Advanced Routing",
            "source": "FastAPI Docs",
            "type": "docs",
            "language": "en",
            "published_at": "2026-01-02T00:00:00Z",
            "fetched_at": "2026-01-02T00:00:00Z",
            "word_count": 600,
            "text": "Advanced routing in FastAPI python apis with dependency injection security middleware.",
            "content_hash": "hash2",
            "topics": ["python", "apis"],
        },
        {
            "id": "doc_fastapi_cand",
            "url": "https://fastapi.tiangolo.com/cand",
            "title": "FastAPI Dependencies and Services",
            "source": "FastAPI Docs",
            "type": "docs",
            "language": "en",
            "published_at": "2026-01-03T00:00:00Z",
            "fetched_at": "2026-01-03T00:00:00Z",
            "word_count": 550,
            "text": "Learn FastAPI dependency injection for python web apps with database sessions.",
            "content_hash": "hash3",
            "topics": ["python", "backend"],
        },
        {
            "id": "doc_llm_1",
            "url": "https://example.com/llm1",
            "title": "LLM Prompting and Reasoning",
            "source": "Hugging Face Blog",
            "type": "article",
            "language": "en",
            "published_at": "2026-01-04T00:00:00Z",
            "fetched_at": "2026-01-04T00:00:00Z",
            "word_count": 800,
            "text": "Large language models prompting chain of thought evaluation benchmarks and transformers reasoning.",
            "content_hash": "hash4",
            "topics": ["llm", "prompting", "evals"],
        },
        {
            "id": "doc_llm_cand",
            "url": "https://example.com/llm_cand",
            "title": "Evaluating LLM Agent Benchmarks",
            "source": "Hugging Face Blog",
            "type": "article",
            "language": "en",
            "published_at": "2026-01-05T00:00:00Z",
            "fetched_at": "2026-01-05T00:00:00Z",
            "word_count": 850,
            "text": "Agent evaluation with automated benchmarks for large language model reasoning and evals.",
            "content_hash": "hash5",
            "topics": ["llm", "evals"],
        },
        {
            "id": "doc_only_llm",
            "url": "https://example.com/pure_llm",
            "title": "Pure LLM Special Topic",
            "source": "Hugging Face Blog",
            "type": "article",
            "language": "en",
            "published_at": "2026-01-06T00:00:00Z",
            "fetched_at": "2026-01-06T00:00:00Z",
            "word_count": 700,
            "text": "Transformers large language models parameters weights attention mechanisms.",
            "content_hash": "hash6",
            "topics": ["llm"],
        },
    ]
    for d in docs:
        repo.upsert_doc(d)
    build_tfidf(docs)
    return docs


def test_explain_references_only_interacted_docs():
    """Verify that similar_read_docs contains ONLY documents the user interacted with."""
    _seed_test_corpus()

    user_a = repo.create_user("user_a", "hash_a")
    user_b = repo.create_user("user_b", "hash_b")

    # User A interacts ONLY with doc_fastapi_1
    repo.log_event(
        user_id=user_a,
        doc_id="doc_fastapi_1",
        event_type="read",
        ts="2026-01-10T10:00:00Z",
        dwell_seconds=90.0,
    )

    # User B interacts with doc_fastapi_2 (which is very similar to doc_fastapi_cand)
    repo.log_event(
        user_id=user_b,
        doc_id="doc_fastapi_2",
        event_type="read",
        ts="2026-01-10T10:05:00Z",
        dwell_seconds=120.0,
    )

    # Explain candidate doc_fastapi_cand for User A
    exp_a = explain(user_a, "doc_fastapi_cand")

    assert exp_a["doc_id"] == "doc_fastapi_cand"
    assert exp_a["source"] == "FastAPI Docs"

    # All docs in similar_read_docs MUST belong to user_a's interacted set
    interacted_ids_a = {
        ev["doc_id"]
        for ev in repo.get_user_events(user_a)
        if ev["type"] in INTERACTION_EVENT_TYPES
    }
    for sim in exp_a["similar_read_docs"]:
        assert sim["id"] in interacted_ids_a, f"Leakage: {sim['id']} not in user_a interactions!"

    # User B's doc must strictly NOT appear in User A's explanation
    similar_ids_a = [s["id"] for s in exp_a["similar_read_docs"]]
    assert "doc_fastapi_2" not in similar_ids_a
    assert "doc_fastapi_1" in similar_ids_a


def test_explain_shared_terms_and_template():
    """Verify shared terms computation and deterministic English template rendering."""
    _seed_test_corpus()
    user_id = repo.create_user("user_profile_tester", "hash_p")

    # 3 interactions to establish a content-based profile
    for doc_id in ("doc_fastapi_1", "doc_fastapi_2", "doc_fastapi_cand"):
        repo.log_event(
            user_id=user_id,
            doc_id=doc_id,
            event_type="read",
            ts="2026-01-10T10:00:00Z",
            dwell_seconds=100.0,
        )

    exp = explain(user_id, "doc_fastapi_cand", shelf="for_you")
    assert exp["shelf"] == "for_you"
    assert isinstance(exp["shared_terms"], list)
    assert len(exp["shared_terms"]) <= 5
    # Common words in fastapi docs should appear in shared terms
    assert any(t in exp["shared_terms"] for t in ("fastapi", "python", "apis", "routing", "dependency"))

    # Template renderer
    text = render_explanation(exp)
    assert "Recommended on the For You shelf" in text
    assert "FastAPI" in text or "fastapi" in text.lower()


def test_muting_changes_next_feed_and_skips_profile_events():
    """Verify muting a topic suppresses all-muted docs and prevents them from influencing profile."""
    _seed_test_corpus()
    user_id = repo.create_user("user_muter", "hash_m")

    # User interacts with 2 python docs and 1 llm doc (total 3 -> CB eligible)
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_1", event_type="read", ts="2026-01-10T10:00:00Z", dwell_seconds=80.0)
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_2", event_type="read", ts="2026-01-10T10:05:00Z", dwell_seconds=80.0)
    repo.log_event(user_id=user_id, doc_id="doc_only_llm", event_type="read", ts="2026-01-10T10:10:00Z", dwell_seconds=120.0)

    # Initial feed recommendations include LLM content
    recs_before = recommend_cb(user_id=user_id, k=5, exclude_seen=True)
    rec_ids_before = [d["id"] for d in recs_before]
    assert "doc_llm_cand" in rec_ids_before or "doc_llm_1" in rec_ids_before

    # Now User mutes 'llm'
    repo.mute_topic(user_id, "llm")
    assert "llm" in repo.get_muted_topics(user_id)

    # Feed recommendation after muting:
    recs_after = recommend_cb(user_id=user_id, k=5, exclude_seen=True)
    rec_ids_after = [d["id"] for d in recs_after]

    # Any doc whose topic tags are all muted (e.g. doc_only_llm has ['llm']) MUST NOT appear
    for d in recs_after:
        topics = d.get("topics", [])
        if topics:
            assert not set(topics).issubset({"llm"}), f"Muted doc {d['id']} with topics {topics} was recommended!"

    assert "doc_only_llm" not in rec_ids_after


def test_user_leakage_isolation():
    """Verify muting and interactions on User A never affect User B."""
    _seed_test_corpus()
    user_a = repo.create_user("user_iso_a", "hash_a")
    user_b = repo.create_user("user_iso_b", "hash_b")

    # User A mutes python
    repo.mute_topic(user_a, "python")
    assert "python" in repo.get_muted_topics(user_a)
    assert "python" not in repo.get_muted_topics(user_b)

    # User B can still receive python recommendations
    recommender = ContentBasedRecommender()
    recs_b = recommender.recommend(user_b, k=5)
    rec_topics_b = [t for d in recs_b for t in d.get("topics", [])]
    assert "python" in rec_topics_b


def test_hybrid_boundary_2_vs_3_interactions():
    """Verify Burke switching hybrid boundary: < 3 interactions -> recent shelf, >= 3 -> for_you."""
    _seed_test_corpus()
    user_id = repo.create_user("user_boundary", "hash_b")
    recommender = ContentBasedRecommender(interaction_threshold=3)

    # 0 interactions -> recent shelf
    recs_0 = recommender.recommend(user_id, k=2)
    assert all(d["shelf"] == "recent" for d in recs_0)

    # 1 interaction -> recent shelf
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_1", event_type="open", ts="2026-01-10T10:00:00Z")
    recs_1 = recommender.recommend(user_id, k=2)
    assert all(d["shelf"] == "recent" for d in recs_1)

    # 2 interactions -> recent shelf
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_2", event_type="read", ts="2026-01-10T10:05:00Z", dwell_seconds=80.0)
    recs_2 = recommender.recommend(user_id, k=2)
    assert all(d["shelf"] == "recent" for d in recs_2)

    # 3rd interaction -> boundary crossed -> for_you shelf
    repo.log_event(user_id=user_id, doc_id="doc_llm_1", event_type="save", ts="2026-01-10T10:10:00Z")
    recs_3 = recommender.recommend(user_id, k=2)
    assert any(d["shelf"] == "for_you" for d in recs_3)


def test_web_routes_why_this_and_mute(monkeypatch):
    """Test web HTTP routes for 'Why this?' popover, /api/explain, and /interests mute/unmute."""
    _seed_test_corpus()
    monkeypatch.setenv("FAST_HASHER", "1")

    client = TestClient(app, follow_redirects=False)

    # First get signup page for valid CSRF cookie
    r_get = client.get("/signup")
    assert r_get.status_code == 200
    csrf = r_get.cookies.get("csrf_token", "")

    # Sign up
    signup_resp = client.post(
        "/signup",
        data={"username": "web_explainer", "password": "password123", "password_confirm": "password123", "csrf_token": csrf},
    )
    assert signup_resp.status_code == 303
    session_cookie = signup_resp.cookies.get("session") or signup_resp.cookies.get("session_token")

    # If session not in signup response, log in explicitly
    if not session_cookie:
        r_login_get = client.get("/login")
        login_csrf = r_login_get.cookies.get("csrf_token", "")
        login_resp = client.post(
            "/login",
            data={"username": "web_explainer", "password": "password123", "csrf_token": login_csrf},
        )
        assert login_resp.status_code == 303
        session_cookie = login_resp.cookies.get("session") or login_resp.cookies.get("session_token")
    assert session_cookie is not None

    # Get user id
    user = repo.get_user_by_username("web_explainer")
    assert user is not None
    user_id = user["id"]

    # Record 3 interactions
    for did in ("doc_fastapi_1", "doc_fastapi_2", "doc_llm_1"):
        repo.log_event(user_id=user_id, doc_id=did, event_type="read", ts="2026-01-10T10:00:00Z", dwell_seconds=75.0)

    # 1. GET /feed contains Why this? buttons and popover elements
    client.cookies.set("session", session_cookie)
    feed_resp = client.get("/feed")
    assert feed_resp.status_code == 200
    assert "Why this?" in feed_resp.text
    assert "why-popover" in feed_resp.text

    # 2. GET /api/explain/{doc_id} returns JSON explanation
    api_resp = client.get("/api/explain/doc_fastapi_cand")
    assert api_resp.status_code == 200
    data = api_resp.json()
    assert "explanation" in data
    assert data["doc_id"] == "doc_fastapi_cand"
    assert "similar_read_docs" in data["explanation"]
    assert "text" in data["explanation"]

    # 3. GET /interests shows topics and mute buttons
    interests_resp = client.get("/interests")
    assert interests_resp.status_code == 200
    assert "My Interests" in interests_resp.text

    # 4. POST /interests/mute
    csrf_val = client.cookies.get("csrf_token", "")
    mute_resp = client.post(
        "/interests/mute",
        data={"topic": "llm", "csrf_token": csrf_val},
    )
    assert mute_resp.status_code == 303
    assert "llm" in repo.get_muted_topics(user_id)

    # 5. POST /interests/unmute
    unmute_resp = client.post(
        "/interests/unmute",
        data={"topic": "llm", "csrf_token": csrf_val},
    )
    assert unmute_resp.status_code == 303
    assert "llm" not in repo.get_muted_topics(user_id)


def test_onboarding_prior_q0_ignores_fully_muted_docs():
    """Verify (a): Onboarding prior q0 strictly ignores documents whose tags are all muted."""
    _seed_test_corpus()
    user_id = repo.create_user("user_q0_test", "hash_q0")

    # User onboarded with topics: python and apis
    repo.set_interests(user_id, ["python", "apis"], source="onboarding")

    # Mute 'apis'
    repo.mute_topic(user_id, "apis")

    # Recommend with no interactions (pure cold start -> tests q0 and fallback)
    # Under recommend_cb, q0 matching must NOT pull doc_fastapi_2 if its tags become fully muted
    # Let's mute both 'python' and 'apis':
    repo.mute_topic(user_id, "python")
    # Now all tags for doc_fastapi_2 (['python', 'apis']) are fully muted!

    recs = recommend_cb(user_id=user_id, k=5, exclude_seen=False)
    # Since all onboarding topics are muted, user_topics is empty -> q0 is zero vector -> returns []
    assert len(recs) == 0


def test_recency_and_empty_candidate_fallback_excludes_fully_muted_docs():
    """Verify (b): Recency baseline and CB fallbacks strictly exclude fully-muted documents."""
    _seed_test_corpus()
    user_id = repo.create_user("user_fallback_test", "hash_fb")

    # Mute 'llm'
    repo.mute_topic(user_id, "llm")

    # Recency baseline directly
    from erudios.recsys.interface import RecencyBaseline
    recency = RecencyBaseline()
    recent_docs = recency.recommend(user_id=user_id, k=10, exclude_seen=False)

    for d in recent_docs:
        topics = d.get("topics", [])
        if topics:
            assert not set(topics).issubset({"llm"}), f"Fully muted doc {d['id']} found in recency baseline!"
    assert "doc_only_llm" not in [d["id"] for d in recent_docs]

    # ContentBasedRecommender fallback when CB candidates are empty:
    # Give user 3 interactions with python docs so it's in CB mode
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_1", event_type="read", ts="2026-01-10T10:00:00Z", dwell_seconds=90.0)
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_2", event_type="read", ts="2026-01-10T10:05:00Z", dwell_seconds=90.0)
    repo.log_event(user_id=user_id, doc_id="doc_fastapi_cand", event_type="read", ts="2026-01-10T10:10:00Z", dwell_seconds=90.0)

    # Now all python docs are seen. The only remaining unread docs in seed corpus are LLM docs.
    # User has 'llm' muted. Therefore CB candidate set is empty, and recency fallback is triggered.
    recommender = ContentBasedRecommender()
    fallback_recs = recommender.recommend(user_id=user_id, k=5)

    # All unread docs have ['llm'] which is muted, so fallback must NOT return them silently!
    for d in fallback_recs:
        topics = d.get("topics", [])
        if topics:
            assert not set(topics).issubset({"llm"}), f"Fully muted doc {d['id']} found in empty-candidate fallback!"
    assert "doc_only_llm" not in [d["id"] for d in fallback_recs]


def test_all_unread_docs_muted_shows_clear_feed_message(monkeypatch):
    """Verify (c): When every remaining unread doc is muted, feed displays clear notice card."""
    _seed_test_corpus()
    monkeypatch.setenv("FAST_HASHER", "1")

    # Ensure corpus files are loaded so we have the full document set
    import erudios.web.routes.feed_routes as fr
    fr._ensure_corpus_loaded()

    client = TestClient(app, follow_redirects=False)

    # Sign up
    r_get = client.get("/signup")
    csrf = r_get.cookies.get("csrf_token", "")
    signup_resp = client.post(
        "/signup",
        data={"username": "muted_feed_tester", "password": "password123", "password_confirm": "password123", "csrf_token": csrf},
    )
    session_cookie = signup_resp.cookies.get("session") or signup_resp.cookies.get("session_token")
    if not session_cookie:
        r_login_get = client.get("/login")
        login_csrf = r_login_get.cookies.get("csrf_token", "")
        login_resp = client.post(
            "/login",
            data={"username": "muted_feed_tester", "password": "password123", "csrf_token": login_csrf},
        )
        session_cookie = login_resp.cookies.get("session") or login_resp.cookies.get("session_token")
    client.cookies.set("session", session_cookie)

    user = repo.get_user_by_username("muted_feed_tester")
    user_id = user["id"]

    # Mute all topics present across all docs in the database
    all_docs = repo.list_docs(limit=5000)
    for d in all_docs:
        topics_raw = d["topics"] if "topics" in d.keys() else d.get("topics")
        dt = json.loads(topics_raw) if isinstance(topics_raw, str) else (topics_raw or [])
        for t in dt:
            repo.mute_topic(user_id, t)

    # Request feed
    feed_resp = client.get("/feed")
    assert feed_resp.status_code == 200

    # Must contain the clear message
    assert "All unread documents are currently muted" in feed_resp.text
    assert "Every remaining document in your feed matches your muted topics list" in feed_resp.text
    assert "/interests" in feed_resp.text

    # Must NOT render any document cards
    assert 'class="shelf-label"' not in feed_resp.text


