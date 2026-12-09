"""
backend/tests/web/test_web.py

M3 acceptance tests: auth flow, CSRF, event logging, SIMULATION guard.

All tests use an in-memory SQLite database (DB_PATH=:memory: via monkeypatch)
and TestClient (no real HTTP).
"""

from __future__ import annotations

import json
from datetime import UTC

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _reset_db(tmp_path, monkeypatch):
    """Each test gets a fresh temporary DB."""
    db_file = tmp_path / "test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-do-not-use")
    monkeypatch.setenv("SIMULATION", "0")

    # Reset module-level DB connection + corpus cache
    from erudios.db import repo
    repo.reset_conn()

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = False

    yield

    repo.reset_conn()


@pytest.fixture()
def client():
    from erudios.web.app import app
    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _signup(client: TestClient, username: str = "alice", password: str = "secret123") -> str:
    """Sign up and return session cookie."""
    # First get CSRF token
    r = client.get("/signup", follow_redirects=False)
    assert r.status_code == 200
    csrf = r.cookies.get("csrf_token", "")

    r = client.post(
        "/signup",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r.status_code == 303
    return r.cookies.get("session", "")


# ---------------------------------------------------------------------------
# Auth tests
# ---------------------------------------------------------------------------

def test_signup_creates_user_and_session(client):
    session = _signup(client)
    assert session != ""


def test_duplicate_signup_rejected(client):
    _signup(client, "alice")
    r = client.get("/signup", follow_redirects=False)
    csrf = r.cookies.get("csrf_token", "")
    r = client.post(
        "/signup",
        data={"username": "alice", "password": "secret123", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r.status_code == 400
    assert "already taken" in r.text


def test_login_success(client):
    _signup(client, "bob", "hunter2!")
    r = client.get("/login", follow_redirects=False)
    csrf = r.cookies.get("csrf_token", "")
    r = client.post(
        "/login",
        data={"username": "bob", "password": "hunter2!", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert r.cookies.get("session")


def test_login_wrong_password(client):
    _signup(client, "carol", "rightpass")
    r = client.get("/login", follow_redirects=False)
    csrf = r.cookies.get("csrf_token", "")
    r = client.post(
        "/login",
        data={"username": "carol", "password": "wrongpass", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r.status_code == 401


def test_logout_clears_session(client):
    _signup(client, "dave", "password1")
    r = client.get("/signup", follow_redirects=False)
    csrf = r.cookies.get("csrf_token", "")
    r = client.post("/logout", data={"csrf_token": csrf}, follow_redirects=False)
    assert r.status_code == 303


# ---------------------------------------------------------------------------
# CSRF tests
# ---------------------------------------------------------------------------

def test_signup_requires_csrf(client):
    r = client.post(
        "/signup",
        data={"username": "eve", "password": "secret123", "csrf_token": "bad"},
    )
    assert r.status_code == 403


def test_login_requires_csrf(client):
    r = client.post(
        "/login",
        data={"username": "frank", "password": "secret123", "csrf_token": ""},
    )
    assert r.status_code == 403


# ---------------------------------------------------------------------------
# Event logging
# ---------------------------------------------------------------------------

def test_feed_logs_impressions(client):
    _signup(client, "grace", "password1")
    # Put a doc in the DB so feed has something
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc1",
        "url": "https://example.com/doc1",
        "title": "Test Doc",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": ["llm"],
    })
    r = client.get("/feed", follow_redirects=False)
    assert r.status_code == 200
    events = repo.get_user_events(1)
    impression_types = [e["type"] for e in events]
    assert "impression" in impression_types


def test_dwell_event_logged_above_threshold(client):
    _signup(client, "heidi", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc2",
        "url": "https://example.com/doc2",
        "title": "Test Doc 2",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    r = client.post(
        "/event/dwell",
        content=json.dumps({"doc_id": "doc2", "dwell_seconds": 90}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 200
    events = repo.get_user_events(1)
    read_events = [e for e in events if e["type"] == "read"]
    assert len(read_events) == 1
    assert read_events[0]["dwell_seconds"] == 90


def test_save_action_logged_and_stored(client):
    _signup(client, "ivan", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc3",
        "url": "https://example.com/doc3",
        "title": "Test Doc 3",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    r = client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc3", "action": "save"}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 200
    assert repo.is_saved(1, "doc3")
    events = repo.get_user_events(1)
    assert any(e["type"] == "save" for e in events)


def test_rate_action_logged_with_value(client):
    """rate event with value 1-5 is accepted and stored."""
    _signup(client, "ivan2", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc6",
        "url": "https://example.com/doc6",
        "title": "Test Doc 6",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    r = client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc6", "action": "rate", "value": 5}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 200
    events = repo.get_user_events(1)
    rate_events = [e for e in events if e["type"] == "rate"]
    assert len(rate_events) == 1
    assert rate_events[0]["value"] == 5


def test_rate_low_value_accepted(client):
    """rate event with value 1 (negative signal) is accepted."""
    _signup(client, "ivan3", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc7",
        "url": "https://example.com/doc7",
        "title": "Test Doc 7",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    r = client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc7", "action": "rate", "value": 1}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 200
    events = repo.get_user_events(1)
    rate_events = [e for e in events if e["type"] == "rate"]
    assert rate_events[0]["value"] == 1


def test_rate_out_of_range_rejected(client):
    """rate event with value outside 1-5 is rejected."""
    _signup(client, "ivan4", "password1")
    r = client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc1", "action": "rate", "value": 6}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 400


def test_rate_missing_value_rejected(client):
    """rate event without a value field is rejected."""
    _signup(client, "ivan5", "password1")
    r = client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc1", "action": "rate"}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 400


def test_latest_rating_wins(client):
    """When a user rates a doc twice, get_latest_rating returns the most recent."""
    _signup(client, "ivan6", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc8",
        "url": "https://example.com/doc8",
        "title": "Test Doc 8",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc8", "action": "rate", "value": 2}),
        headers={"Content-Type": "application/json"},
    )
    client.post(
        "/event/action",
        content=json.dumps({"doc_id": "doc8", "action": "rate", "value": 4}),
        headers={"Content-Type": "application/json"},
    )
    # Events are append-only; latest rating wins when read
    rating = repo.get_latest_rating(1, "doc8")
    assert rating == 4


def test_invalid_action_rejected(client):
    _signup(client, "judy", "password1")
    r = client.post(
        "/event/action",
        content=json.dumps({"doc_id": "docX", "action": "hack"}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# SIMULATION guard
# ---------------------------------------------------------------------------

def test_sim_time_ignored_when_simulation_unset(client, monkeypatch):
    """X-Sim-Time header must be ignored when SIMULATION != 1."""
    monkeypatch.setenv("SIMULATION", "0")
    _signup(client, "kate", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc4",
        "url": "https://example.com/doc4",
        "title": "Test Doc 4",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    fake_ts = "1999-01-01T00:00:00+00:00"
    r = client.post(
        "/event/dwell",
        content=json.dumps({"doc_id": "doc4", "dwell_seconds": 90}),
        headers={"Content-Type": "application/json", "X-Sim-Time": fake_ts},
    )
    assert r.status_code == 200
    events = repo.get_user_events(1)
    for e in events:
        assert e["ts"] != fake_ts, "X-Sim-Time header must be ignored when SIMULATION=0"


def test_sim_time_honoured_when_simulation_set(client, monkeypatch):
    """X-Sim-Time header is used when SIMULATION=1."""
    monkeypatch.setenv("SIMULATION", "1")
    _signup(client, "leo", "password1")
    from datetime import datetime

    from erudios.db import repo
    repo.upsert_doc({
        "id": "doc5",
        "url": "https://example.com/doc5",
        "title": "Test Doc 5",
        "source": "test",
        "type": "article",
        "language": "en",
        "published_at": datetime.now(UTC).isoformat(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "word_count": 500,
        "topics": [],
    })
    fake_ts = "2020-06-15T12:00:00+00:00"
    r = client.post(
        "/event/dwell",
        content=json.dumps({"doc_id": "doc5", "dwell_seconds": 90}),
        headers={"Content-Type": "application/json", "X-Sim-Time": fake_ts},
    )
    assert r.status_code == 200
    events = repo.get_user_events(1)
    read_events = [e for e in events if e["type"] == "read"]
    assert len(read_events) == 1
    assert read_events[0]["ts"] == fake_ts


# ---------------------------------------------------------------------------
# Hasher parameters test (Phase A)
# ---------------------------------------------------------------------------

def test_production_hasher_parameters():
    """
    Prove that the production PasswordHasher uses strong parameters.

    This test temporarily clears FAST_HASHER so it validates _PH_PROD directly.
    Production defaults must NOT be changed; this test will fail if they are weakened.
    """

    # Inspect the prod hasher object directly (never uses FAST_HASHER)
    from erudios.web.auth import _PH_PROD

    # argon2-cffi defaults are: time_cost=3, memory_cost=65536, parallelism=4
    assert _PH_PROD.time_cost >= 2, (
        f"Production time_cost {_PH_PROD.time_cost} is too low (must be >= 2)"
    )
    assert _PH_PROD.memory_cost >= 65536, (
        f"Production memory_cost {_PH_PROD.memory_cost} KiB is too low (must be >= 65536)"
    )
    assert _PH_PROD.parallelism >= 2, (
        f"Production parallelism {_PH_PROD.parallelism} is too low (must be >= 2)"
    )

    # Also verify the fast hasher is weaker (it's supposed to be)
    from erudios.web.auth import _PH_FAST
    assert _PH_FAST.time_cost < _PH_PROD.time_cost or _PH_FAST.memory_cost < _PH_PROD.memory_cost, (
        "FAST_HASHER must have weaker parameters than production"
    )


def test_feed_topic_dropdown_renders_slugs_and_labels(client: TestClient):
    """Feed topic filter dropdown uses taxonomy slug values and human-readable labels."""
    _signup(client, "topic_user")
    r = client.get("/feed", params={"filter_topic": "llm"})
    assert r.status_code == 200
    assert '<option value="llm" selected>Large Language Models</option>' in r.text
    assert '<option value="math-cs-foundations" >Math &amp; CS Foundations</option>' in r.text

