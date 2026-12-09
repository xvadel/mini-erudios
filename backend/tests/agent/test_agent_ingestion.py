"""M1.2 tests: deterministic agent ingestion IDs, deduplication, and TF-IDF sync."""

from __future__ import annotations

import json
import socket
from datetime import UTC, datetime
from pathlib import Path

import pytest
from erudios.agent import loop as loop_mod
from erudios.agent import tools
from erudios.corpus.schema import Document, canonicalize_url, sha1
from erudios.db import repo
from erudios.recsys import cb


class _MockResponse:
    def __init__(self, body: bytes, status_code: int = 200) -> None:
        self.status_code = status_code
        self.headers = {"content-type": "text/html; charset=utf-8"}
        self._body = body

    def iter_bytes(self, chunk_size: int = 8192):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _MockClient:
    def __init__(self, body: bytes, status_code: int = 200) -> None:
        self._body = body
        self._status = status_code

    def stream(self, method: str, url: str):
        return _MockResponse(self._body, status_code=self._status)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "m12_test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    monkeypatch.setenv("SIMULATION", "0")
    repo.reset_conn()
    cb.reset_global_index()
    monkeypatch.setattr(
        "erudios.agent.guardrails.socket.getaddrinfo",
        lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
    yield
    repo.reset_conn()
    cb.reset_global_index()


def _sample_html(title: str, phrase: str) -> bytes:
    body = " ".join([phrase] * 45)
    return (
        f"<html><head><title>{title}</title></head>"
        f"<body><article><p>{body}</p></article></body></html>"
    ).encode()


def test_same_and_equivalent_canonical_urls_produce_identical_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    html = _sample_html("Vector Indexing", "HNSW graph indexing accelerates similarity search.")
    monkeypatch.setattr(tools.httpx, "Client", lambda *a, **kw: _MockClient(html))
    tools.reset_agent_budget()

    url1 = "https://example.com/vector-guide"
    url2 = "HTTPS://Example.COM/vector-guide/?utm_source=newsletter&fbclid=123#top"
    expected_id = sha1(canonicalize_url(url1))

    id1 = tools.fetch_and_ingest(url1, allow_all_domains=True)
    id2 = tools.fetch_and_ingest(url2, allow_all_domains=True)

    assert id1 == expected_id
    assert id2 == expected_id
    assert repo.count_docs() == 1


def test_duplicate_ingestion_preserves_canonical_metadata_and_user_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-ingesting an existing canonical doc returns its ID without overwriting metadata or events."""
    canon_doc = Document.from_text(
        url="https://example.com/canonical-rag",
        source="Canonical Source",
        doc_type="docs",
        title="Canonical RAG Guide",
        language="en",
        published_at=datetime(2026, 10, 1, tzinfo=UTC),
        fetched_at=datetime(2026, 10, 2, tzinfo=UTC),
        text=" ".join(["Canonical RAG documentation text for testing preservation."] * 40),
    )
    doc_dict = canon_doc.model_dump()
    doc_dict["published_at"] = canon_doc.published_at.isoformat() if canon_doc.published_at else None
    doc_dict["fetched_at"] = canon_doc.fetched_at.isoformat()
    doc_dict["topics"] = ["rag", "llm"]
    repo.upsert_doc(doc_dict)
    uid = repo.create_user("reader1", "hash")
    repo.save_doc(uid, canon_doc.id)
    repo.log_event(user_id=uid, doc_id=canon_doc.id, event_type="save", ts="2026-10-03T00:00:00Z")

    def _must_not_fetch(*a, **kw):
        raise AssertionError("HTTP fetch should not run for already-stored canonical doc")

    monkeypatch.setattr(tools.httpx, "Client", _must_not_fetch)
    tools.reset_agent_budget()

    returned_id = tools.fetch_and_ingest(
        "https://example.com/canonical-rag/?utm_medium=social#intro",
        allow_all_domains=True,
    )
    assert returned_id == canon_doc.id
    assert repo.count_docs() == 1

    stored = repo.get_doc(canon_doc.id)
    assert stored is not None
    assert stored["title"] == "Canonical RAG Guide"
    assert stored["source"] == "Canonical Source"
    assert json.loads(stored["topics"]) == ["rag", "llm"]
    assert repo.is_saved(uid, canon_doc.id) is True
    assert len(repo.get_user_events(uid)) == 1


def test_new_ingestion_triggers_tfidf_sync_once_and_duplicate_skips_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = _sample_html("Agentic Retrieval", "Agentic retrieval combines planning with search.")
    monkeypatch.setattr(tools.httpx, "Client", lambda *a, **kw: _MockClient(html))
    monkeypatch.setattr(loop_mod, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(
        loop_mod,
        "search_web",
        lambda q, k=5: [{"title": "Agentic Retrieval", "url": "https://example.com/agentic-retrieval"}],
    )

    sync_calls = 0
    real_sync = cb.sync_tfidf_index

    def _counting_sync():
        nonlocal sync_calls
        sync_calls += 1
        return real_sync()

    monkeypatch.setattr(loop_mod, "sync_tfidf_index", _counting_sync)

    # First run: new document ingested -> sync_tfidf_index called exactly once
    res1 = loop_mod.run_agent_loop(user_id=1, query="Agentic Retrieval")
    assert res1["error"] is None
    assert sync_calls == 1
    expected_id = sha1("https://example.com/agentic-retrieval")
    idx = cb.get_global_index()
    assert idx is not None and expected_id in idx.doc_ids

    # Second run with same canonical URL variant -> duplicate skipped, no redundant TF-IDF rebuild
    monkeypatch.setattr(
        loop_mod,
        "search_web",
        lambda q, k=5: [
            {"title": "Agentic Retrieval", "url": "https://example.com/agentic-retrieval/?utm_source=x"}
        ],
    )
    res2 = loop_mod.run_agent_loop(user_id=1, query="Agentic Retrieval")
    assert res2["error"] is None
    assert sync_calls == 1


def test_failed_ingestion_does_not_trigger_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools.httpx, "Client", lambda *a, **kw: _MockClient(b"", status_code=500))
    monkeypatch.setattr(loop_mod, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(
        loop_mod,
        "search_web",
        lambda q, k=5: [{"title": "Broken", "url": "https://example.com/broken"}],
    )

    sync_calls = 0

    def _forbid_sync():
        nonlocal sync_calls
        sync_calls += 1

    monkeypatch.setattr(loop_mod, "sync_tfidf_index", _forbid_sync)

    res = loop_mod.run_agent_loop(user_id=1, query="broken")
    assert res["ingested_docs"] == []
    assert sync_calls == 0


def test_sync_failure_reported_explicitly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = _sample_html("Sync Failure Test", "Testing explicit TF-IDF synchronization failure handling.")
    monkeypatch.setattr(tools.httpx, "Client", lambda *a, **kw: _MockClient(html))
    monkeypatch.setattr(loop_mod, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(
        loop_mod,
        "search_web",
        lambda q, k=5: [{"title": "Sync Failure Test", "url": "https://example.com/sync-fail"}],
    )

    def _boom():
        raise RuntimeError("TF-IDF index build exploded")

    monkeypatch.setattr(loop_mod, "sync_tfidf_index", _boom)

    res = loop_mod.run_agent_loop(user_id=1, query="Sync Failure Test")
    assert res["error"] is not None
    assert "TF-IDF synchronization failed" in res["error"]

    trace_entries = [
        json.loads(line)
        for line in Path(res["trace_file"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        e.get("type") == "error" and "TF-IDF synchronization failed" in e.get("thinking", "")
        for e in trace_entries
    )
