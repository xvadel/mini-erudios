# backend/tests/agent/test_chat_resilience.py
"""Tests for agent loop resilience and chat notice rendering.

Requirements:
1. Blocked first result then allowed second result gets ingested.
2. All blocked results still finish normally with web results and corpus matches shown.
3. Notice text differentiates between missing API key and other errors.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient


def test_blocked_first_result_allowed_second_result_ingested(tmp_path, monkeypatch):
    """When the 1st search result has a disallowed domain, it is skipped and the 2nd (allowed) is ingested."""
    import erudios.agent.loop as loop_mod
    from erudios.recsys import cb

    cb.reset_global_index()
    monkeypatch.setattr(loop_mod, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(loop_mod, "reset_agent_budget", lambda: None)
    monkeypatch.setattr(loop_mod, "sync_tfidf_index", lambda: None)

    fake_search_results = [
        {"title": "Blocked 1", "url": "https://disallowed-corp.com/docs", "content": "Snippet 1"},
        {"title": "Allowed 2", "url": "https://wikipedia.org/wiki/RAG", "content": "Snippet 2"},
    ]
    fake_recs = [{"id": "corpus-doc-1", "title": "Corpus Doc 1"}]

    monkeypatch.setattr(loop_mod, "search_web", lambda q, k=5: fake_search_results)
    monkeypatch.setattr(loop_mod, "fetch_and_ingest", lambda url: "ingest:test:doc1")
    monkeypatch.setattr(loop_mod, "recommend", lambda user_id, k=10, now=None, constraints=None: fake_recs)

    # Mock repo.get_doc
    from erudios.db import repo
    monkeypatch.setattr(repo, "get_doc", lambda doc_id: {"id": doc_id, "title": "Allowed 2"})

    result = loop_mod.run_agent_loop(user_id=1, query="test query")

    assert result["error"] is None
    assert len(result["ingested_docs"]) == 1
    assert result["ingested_docs"][0]["url"] == "https://wikipedia.org/wiki/RAG"
    assert len(result["recommendations"]) == 1
    assert len(result["web_results"]) == 2

    # Check trace file contents
    trace_path = Path(result["trace_file"])
    assert trace_path.exists()
    trace_entries = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Verify skipped entry for disallowed domain
    skipped = [e for e in trace_entries if "skipped: domain not allowed" in e.get("thinking", "")]
    assert len(skipped) >= 1
    assert "disallowed-corp.com" in skipped[0]["thinking"]

    # Verify fetch_and_ingest entry for allowed domain
    ingested_steps = [e for e in trace_entries if e.get("type") == "tool_call" and any(tc.get("tool") == "fetch_and_ingest" for tc in e.get("tool_calls", []))]
    assert len(ingested_steps) == 1
    assert ingested_steps[0]["tool_calls"][0]["args"]["url"] == "https://wikipedia.org/wiki/RAG"


def test_all_blocked_results_still_finish_with_web_list(tmp_path, monkeypatch):
    """When all search results have disallowed domains, the run does not abort and returns web results."""
    import erudios.agent.loop as loop_mod
    from erudios.recsys import cb

    cb.reset_global_index()
    monkeypatch.setattr(loop_mod, "TRACE_DIR", tmp_path)
    monkeypatch.setattr(loop_mod, "reset_agent_budget", lambda: None)
    monkeypatch.setattr(loop_mod, "sync_tfidf_index", lambda: None)

    fake_search_results = [
        {"title": "IBM RAG", "url": "https://www.ibm.com/think/topics/rag", "content": "IBM snippet"},
        {"title": "Meilisearch RAG", "url": "https://www.meilisearch.com/blog/rag", "content": "Meilisearch snippet"},
    ]
    fake_recs = [{"id": "corpus-doc-1", "title": "Corpus Doc 1", "score": 0.42}]

    monkeypatch.setattr(loop_mod, "search_web", lambda q, k=5: fake_search_results)
    # fetch_and_ingest should not be called since all domains are blocked
    def _must_not_call(url):
        raise AssertionError("fetch_and_ingest called on disallowed domain!")
    monkeypatch.setattr(loop_mod, "fetch_and_ingest", _must_not_call)
    monkeypatch.setattr(loop_mod, "recommend", lambda user_id, k=10, now=None, constraints=None: fake_recs)

    result = loop_mod.run_agent_loop(user_id=1, query="test query")

    # The run must NOT abort
    assert result["error"] is None
    assert len(result["ingested_docs"]) == 0
    assert len(result["web_results"]) == 2
    assert len(result["recommendations"]) == 1

    # Verify trace entries
    trace_path = Path(result["trace_file"])
    trace_entries = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    skipped = [e for e in trace_entries if "skipped: domain not allowed" in e.get("thinking", "")]
    assert len(skipped) == 2
    assert "www.ibm.com" in skipped[0]["thinking"]
    assert "www.meilisearch.com" in skipped[1]["thinking"]


def test_notice_text_for_blocked_domain_vs_missing_key(monkeypatch, tmp_path):
    """Notice text differentiates between missing API key and other errors (like blocked domains or limits)."""
    db_file = tmp_path / "test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-do-not-use")
    monkeypatch.setenv("SIMULATION", "0")

    from erudios.db import repo
    repo.reset_conn()

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = True

    from erudios.web.app import app
    client = TestClient(app, raise_server_exceptions=True)

    # 1. Sign up user
    signup_csrf = client.get("/signup").cookies.get("csrf_token", "")
    client.post("/signup", data={"username": "bob", "password": "password123", "csrf_token": signup_csrf})

    # Case A: Missing TAVILY_API_KEY
    import erudios.agent.loop as loop_mod
    monkeypatch.setattr(
        loop_mod,
        "run_agent_loop",
        lambda user_id, now=None, query=None: {
            "recommendations": [],
            "ingested_docs": [],
            "web_results": [],
            "trace_file": "",
            "error": "TAVILY_API_KEY is not set in the environment. Export it before starting the agent.",
        },
    )

    resp_a = client.get("/chat?q=rag")
    assert resp_a.status_code == 200
    assert "Missing API Key" in resp_a.text
    assert "TAVILY_API_KEY is not set" in resp_a.text
    assert "Agent Notice" not in resp_a.text

    # Case B: Other error (e.g. timeout or download limit)
    monkeypatch.setattr(
        loop_mod,
        "run_agent_loop",
        lambda user_id, now=None, query=None: {
            "recommendations": [{"id": "doc1", "title": "Corpus Doc 1"}],
            "ingested_docs": [],
            "web_results": [{"title": "Web Doc 1", "url": "https://example.com", "content": "Web snippet"}],
            "trace_file": "",
            "error": "Tavily rate limit exceeded (HTTP 429). Wait a moment and try again.",
        },
    )

    resp_b = client.get("/chat?q=rag")
    assert resp_b.status_code == 200
    assert "Agent Notice" in resp_b.text
    assert "Tavily rate limit exceeded (HTTP 429)" in resp_b.text
    assert "Missing API Key" not in resp_b.text
    assert "To enable live external search and ingestion, set" not in resp_b.text
    # Web results and corpus matches must still be shown
    assert "Found on the web" in resp_b.text
    assert "Web Doc 1" in resp_b.text
    assert "Matching Technical Documents" in resp_b.text
    assert "Corpus Doc 1" in resp_b.text
