"""Tests for taxonomy-decoupled full-text search, index sync, and external discovery."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import pytest
from erudios.agent import tools
from erudios.db import repo
from erudios.recsys.kb import topic_include_constraint
from erudios.search import fts
from fastapi.testclient import TestClient


class _MockHTTPResponse:
    def __init__(self, body: bytes, content_type: str = "text/html; charset=utf-8"):
        self.status_code = 200
        self.headers = {"content-type": content_type}
        self._body = body

    def iter_bytes(self, chunk_size: int = 8192):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _MockHTTPClient:
    def __init__(self, body: bytes):
        self._body = body

    def stream(self, method: str, url: str):
        return _MockHTTPResponse(self._body)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_doc(
    doc_id: str,
    title: str,
    text: str,
    *,
    topics: list[str] | None = None,
    source: str = "Test Docs",
    doc_type: str = "docs",
    url: str | None = None,
    word_count: int | None = None,
    published_at: str = "2026-01-15T00:00:00Z",
    summary: str = "",
) -> dict:
    return {
        "id": doc_id,
        "url": url or f"https://example.com/{doc_id}",
        "title": title,
        "source": source,
        "type": doc_type,
        "language": "en",
        "published_at": published_at,
        "fetched_at": "2026-01-16T00:00:00Z",
        "word_count": word_count if word_count is not None else len(text.split()),
        "topics": topics if topics is not None else ["agents"],
        "summary": summary,
        "text": text,
    }


@pytest.fixture(autouse=True)
def _reset_state(tmp_path, monkeypatch):
    db_file = tmp_path / "search_test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-do-not-use")
    monkeypatch.setenv("SIMULATION", "0")
    repo.reset_conn()

    import erudios.web.routes.feed_routes as fr

    fr._corpus_loaded = False
    yield
    repo.reset_conn()


@pytest.fixture()
def client() -> TestClient:
    from erudios.web.app import app

    return TestClient(app, raise_server_exceptions=True)


def _signup_and_get_csrf(client: TestClient, username: str = "searcher") -> str:
    r = client.get("/signup", follow_redirects=False)
    assert r.status_code == 200
    csrf = r.cookies.get("csrf_token", "")
    r2 = client.post(
        "/signup",
        data={"username": username, "password": "secret123", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r2.status_code == 303
    return r2.cookies.get("csrf_token", csrf)


def test_non_taxonomy_term_and_body_only_search():
    """Terms absent from the 25-topic taxonomy and found only in body are searchable."""
    repo.upsert_doc(
        _make_doc(
            "doc-pydantic",
            "Building Type-Safe APIs with FastAPI",
            "Learn how Pydantic models validate incoming JSON payloads automatically.",
            topics=["agents"],
        )
    )
    repo.upsert_doc(
        _make_doc(
            "doc-sqlalchemy",
            "Database Sessions in Python",
            "Use SQLAlchemy async engine with connection pooling and declarative models.",
            topics=["evals"],
        )
    )

    pydantic_hits = fts.search_library("pydantic")
    assert [d["id"] for d in pydantic_hits] == ["doc-pydantic"]

    sqlalchemy_hits = fts.search_library("sqlalchemy")
    assert [d["id"] for d in sqlalchemy_hits] == ["doc-sqlalchemy"]


def test_exact_title_ranks_above_body_match():
    """An exact title match outranks a document mentioning the term only in the body."""
    repo.upsert_doc(
        _make_doc(
            "doc-body-only",
            "Modern Backend Architecture",
            "In this section we examine LangGraph orchestration in production pipelines.",
            topics=["agents"],
        )
    )
    repo.upsert_doc(
        _make_doc(
            "doc-exact-title",
            "LangGraph",
            "Stateful multi-actor workflows for agent applications.",
            topics=["agents"],
        )
    )

    hits = fts.search_library("LangGraph")
    assert len(hits) == 2
    assert hits[0]["id"] == "doc-exact-title"


def test_multiword_phrase_and_case_insensitive_search():
    """Multi-word technical phrases and mixed-case queries match cleanly."""
    repo.upsert_doc(
        _make_doc(
            "doc-di",
            "FastAPI Dependency Injection Patterns",
            "FastAPI dependency injection lets routes declare shared database sessions cleanly.",
            topics=["agents"],
        )
    )
    repo.upsert_doc(
        _make_doc(
            "doc-other",
            "Docker Compose Networking",
            "Configure multi-container Docker Compose bridges and JWT authentication.",
            topics=["agents"],
        )
    )

    phrase_hits = fts.search_library("FastAPI dependency injection")
    assert phrase_hits
    assert phrase_hits[0]["id"] == "doc-di"

    case_hits = fts.search_library("jWt AuThEnTiCaTiOn")
    assert [d["id"] for d in case_hits] == ["doc-other"]


def test_topic_filter_optional_explicit_and_clearable(client: TestClient):
    """Search works without filters; explicit topic filter restricts and can be cleared."""
    _signup_and_get_csrf(client)
    import erudios.web.routes.feed_routes as fr

    fr._corpus_loaded = True

    repo.upsert_doc(
        _make_doc(
            "doc-jwt",
            "Stateless JWT Authentication Guide",
            "Verify signed JSON Web Tokens cleanly in middleware.",
            topics=["security"],
        )
    )

    # 1. No active topic filter -> finds the document
    r_unfiltered = client.get("/search", params={"q": "JWT authentication"})
    assert r_unfiltered.status_code == 200
    assert "Stateless JWT Authentication Guide" in r_unfiltered.text
    assert "Active filters:" not in r_unfiltered.text

    # 2. Explicit topic filter that excludes "security" -> shows helpful empty state + clear option
    r_filtered = client.get(
        "/search",
        params={"q": "JWT authentication", "filter_topic_include": "agents"},
    )
    assert r_filtered.status_code == 200
    assert 'No documents about "JWT authentication" were found in your current library' in r_filtered.text
    assert "Active filters may be hiding 1 matching document(s)." in r_filtered.text
    assert "Clear Filters &amp; Retry" in r_filtered.text

    # 3. Direct unit check with explicit matching constraint
    matched = fts.search_library(
        "JWT authentication",
        constraints=[topic_include_constraint("security")],
    )
    assert [d["id"] for d in matched] == ["doc-jwt"]


def test_newly_ingested_updated_deleted_and_rebuilt_index(tmp_path: Path, monkeypatch):
    """Upserts, updates, deletions, fetch_and_ingest, and rebuild_fts_index keep FTS synced."""
    long_html = (
        "<html><head><title>PyTorch Lightning Training Loops</title></head>"
        "<body><article><p>"
        + " ".join(["PyTorch Lightning Trainer automates distributed GPU loops cleanly."] * 40)
        + "</p></article></body></html>"
    ).encode("utf-8")
    monkeypatch.setattr(tools.httpx, "Client", lambda *a, **kw: _MockHTTPClient(long_html))
    monkeypatch.setattr(
        "erudios.agent.guardrails.socket.getaddrinfo",
        lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )

    tools.reset_agent_budget()
    doc_id = tools.fetch_and_ingest(
        "https://example.com/lightning-guide",
        allow_all_domains=True,
    )
    assert isinstance(doc_id, str) and len(doc_id) == 40

    # Newly ingested document is immediately searchable
    hits = fts.search_library("PyTorch Lightning")
    assert [d["id"] for d in hits] == [doc_id]
    assert repo.fts_doc_count() == 1

    # Updating document body replaces old text cleanly without duplicating FTS rows
    repo.upsert_doc(
        _make_doc(
            doc_id,
            "PyTorch Lightning Updated",
            "Migrated guide covering Python decorators and Fabric callbacks.",
            url="https://example.com/lightning-guide",
        )
    )
    assert repo.fts_doc_count() == 1
    assert fts.search_library("Trainer") == []
    assert [d["id"] for d in fts.search_library("Python decorators")] == [doc_id]

    # Deleting document removes it from FTS index
    repo.delete_doc(doc_id)
    assert repo.fts_doc_count() == 0
    assert fts.search_library("Python decorators") == []

    # Rebuild from synthetic corpus JSONL
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    doc_line = _make_doc(
        "rebuilt-doc",
        "PostgreSQL Indexing Deep Dive",
        "GIN and B-tree indexes accelerate PostgreSQL indexing workloads.",
        topics=["evals"],
    )
    (corpus_dir / "sample.jsonl").write_text(json.dumps(doc_line) + "\n", encoding="utf-8")

    # Wipe FTS rows manually, then rebuild safely without duplicating docs
    with repo.get_conn() as conn:
        repo.upsert_doc(doc_line)
        conn.execute("DELETE FROM docs_fts")
        conn.commit()
    assert repo.fts_doc_count() == 0

    rebuilt = repo.rebuild_fts_index(corpus_dir=corpus_dir)
    assert rebuilt == 1
    assert repo.fts_doc_count() == 1
    assert [d["id"] for d in fts.search_library("PostgreSQL indexing")] == ["rebuilt-doc"]


def test_fallback_like_search_when_fts5_unavailable(monkeypatch):
    """If SQLite FTS5 is unavailable, LIKE fallback still searches full document content."""
    repo.upsert_doc(
        _make_doc(
            "doc-hf",
            "Fine-Tuning Vision Encoders",
            "Load pretrained weights using Hugging Face Transformers AutoModel.",
            topics=["training"],
        )
    )
    monkeypatch.setattr(repo, "has_fts5", lambda: False)

    hits = fts.search_library("Hugging Face Transformers")
    assert [d["id"] for d in hits] == ["doc-hf"]


def test_no_results_and_explicit_discover_more_separation(client: TestClient, monkeypatch):
    """Normal search never triggers Tavily; Discover More shows separate external results and ingests safely."""
    csrf = _signup_and_get_csrf(client)
    import erudios.web.routes.feed_routes as fr

    fr._corpus_loaded = True

    tavily_calls: list[str] = []

    def fake_tavily_search(query: str, *, max_results: int = 10, _client=None):
        tavily_calls.append(query)
        return [
            {
                "title": "External Pydantic V2 Docs",
                "url": "https://example.com/pydantic-v2",
                "content": "Official guide to BaseModel validation.",
            }
        ]

    monkeypatch.setattr("erudios.agent.tavily.search", fake_tavily_search)

    # 1. Normal library search does NOT call Tavily and shows helpful empty message
    r_local = client.get("/search", params={"q": "pydantic"})
    assert r_local.status_code == 200
    assert tavily_calls == []
    assert 'No documents about "pydantic" were found in your current library' in r_local.text
    assert "does not need to be a predefined topic" in r_local.text
    assert "Discover More on Web" in r_local.text
    assert "Discover More — External Web Results" not in r_local.text

    # 2. Explicit Discover More calls Tavily and keeps external results visibly separate
    r_disc = client.get("/search", params={"q": "pydantic", "discover": "1"})
    assert r_disc.status_code == 200
    assert tavily_calls == ["pydantic"]
    assert "Discover More — External Web Results" in r_disc.text
    assert "Not in Library" in r_disc.text
    assert "External Pydantic V2 Docs" in r_disc.text

    # Extract CSRF token from form
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', r_disc.text)
    form_csrf = m.group(1) if m else csrf

    # 3. Selecting "Add to Library" runs ingestion pipeline and indexes the document
    ext_html = (
        "<html><head><title>External Pydantic V2 Docs</title></head><body><article><p>"
        + " ".join(["Pydantic V2 validates nested schemas rapidly with Rust core."] * 45)
        + "</p></article></body></html>"
    ).encode("utf-8")
    monkeypatch.setattr(tools.httpx, "Client", lambda *a, **kw: _MockHTTPClient(ext_html))
    monkeypatch.setattr(
        "erudios.agent.guardrails.socket.getaddrinfo",
        lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
    tools.reset_agent_budget()

    r_ingest = client.post(
        "/search/ingest",
        data={
            "csrf_token": form_csrf,
            "url": "https://example.com/pydantic-v2",
            "q": "pydantic",
        },
        follow_redirects=False,
    )
    assert r_ingest.status_code == 303
    assert "ingested_id=" in r_ingest.headers["location"]

    # Now local library search finds the ingested document WITHOUT calling Tavily again
    r_after = client.get("/search", params={"q": "pydantic"})
    assert r_after.status_code == 200
    assert tavily_calls == ["pydantic"]
    assert "External Pydantic V2 Docs" in r_after.text


def test_real_corpus_pydantic_searchable(client: TestClient):
    """End-to-end check against real data/corpus/*.jsonl via /search finds pydantic docs."""
    _signup_and_get_csrf(client)
    r = client.get("/search", params={"q": "pydantic"})
    assert r.status_code == 200
    assert "library results" in r.text
    assert 'No documents about "pydantic" were found' not in r.text
