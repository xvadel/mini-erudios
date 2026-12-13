"""M2 tests for research upload UI integration, LLM topic analysis, validation, and RAG."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from erudios.db import repo
from erudios.ingest.research_files import ingest_research_upload
from erudios.llm import client as llm_client
from erudios.llm.client import FakeLLM
from erudios.rag.research_analysis import (
    MAX_ANALYSIS_CHARS,
    analyze_research_upload,
    select_analysis_excerpt,
)
from erudios.rag.retriever import retrieve_relevant_chunks
from erudios.rag.service import answer_question
from erudios.recsys import cb
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "research_m2.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-m2-analysis")
    monkeypatch.setenv("SIMULATION", "0")
    repo.reset_conn()
    cb.reset_global_index()

    import erudios.web.routes.feed_routes as fr

    fr._corpus_loaded = True
    yield
    repo.reset_conn()
    cb.reset_global_index()


def _signup(client: TestClient, username: str) -> str:
    r = client.get("/signup", follow_redirects=False)
    assert r.status_code == 200
    csrf = r.cookies.get("csrf_token", "")
    r2 = client.post(
        "/signup",
        data={"username": username, "password": "password123", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r2.status_code == 303
    return r2.cookies.get("csrf_token", csrf)


def _valid_analysis_json(*, verified_quote: str, fake_quote: str | None = None) -> str:
    evidence = [verified_quote]
    if fake_quote:
        evidence.append(fake_quote)
    return json.dumps(
        {
            "title": "Hybrid Retrieval Study",
            "summary": "This paper examines lexical BM25 retrieval paired with citation checks.",
            "main_subject": "Retrieval-Augmented Generation",
            "topics": [
                {
                    "topic_name": "BM25 Lexical Scoring",
                    "taxonomy_slug": "rag",
                    "explanation": "BM25 ranks documents by term frequency and inverse document frequency.",
                    "relevance_in_document": "Forms the primary sparse retrieval baseline in the paper.",
                    "difficulty": "intermediate",
                    "prerequisites": ["Information retrieval basics"],
                    "evidence_passages": evidence,
                    "confidence": 0.91,
                },
                {
                    "topic_name": "Citation Verification",
                    "taxonomy_slug": "non-existent-slug",
                    "explanation": "Checks that generated answers reference actually retrieved document IDs.",
                    "relevance_in_document": "Prevents fabricated references in RAG outputs.",
                    "difficulty": "beginner",
                    "prerequisites": [],
                    "evidence_passages": [verified_quote],
                    "confidence": 0.84,
                },
            ],
        }
    )


def test_section_aware_excerpt_is_bounded_and_preserves_intro_and_conclusion() -> None:
    long_middle = "Middle experimental detail sentence. " * 400
    full_text = (
        "# Abstract\nThis work introduces adaptive chunking for long research PDFs.\n\n"
        "# Introduction\nAccurate retrieval depends on keeping coherent paragraphs intact.\n\n"
        f"# Experiments\n{long_middle}\n\n"
        "# Conclusion\nAdaptive chunking improved recall while reducing context token usage."
    )
    excerpt = select_analysis_excerpt("Adaptive Chunking Paper", full_text, max_chars=2500)
    assert len(excerpt) <= 2600
    assert len(excerpt) <= MAX_ANALYSIS_CHARS
    assert "Adaptive Chunking Paper" in excerpt
    assert "adaptive chunking for long research PDFs" in excerpt
    assert "improved recall while reducing context token usage" in excerpt


def test_valid_analysis_verifies_evidence_validates_taxonomy_and_caches() -> None:
    uid = repo.create_user("analyst_ok", "hash")
    quote = "BM25 lexical scoring ranks stored documents without requiring dense embeddings."
    md_bytes = (
        f"# Hybrid Retrieval Study\n\n{quote}\n\n"
        "Strict citation checks verify every cited document ID before returning an answer.\n"
    ).encode()
    up = ingest_research_upload(user_id=uid, filename="hybrid_rag.md", raw_bytes=md_bytes)

    fake_llm = FakeLLM(
        [
            _valid_analysis_json(
                verified_quote=quote,
                fake_quote="This fabricated sentence never appears anywhere in the uploaded document.",
            )
        ]
    )
    out1 = analyze_research_upload(uid, up.doc_id, llm_client=fake_llm)
    assert out1.ok is True
    assert out1.status == "analyzed"
    assert out1.cached is False
    assert out1.analysis is not None
    assert out1.analysis.topics[0].taxonomy_slug == "rag"
    # Invalid taxonomy slug is normalized to None (no invented taxonomy)
    assert out1.analysis.topics[1].taxonomy_slug is None
    # Deterministic evidence verification flags unsupported quotes
    assert out1.analysis.topics[0].verified_evidence[0].verified is True
    assert out1.analysis.topics[0].verified_evidence[1].verified is False
    assert out1.analysis.unverified_evidence_count == 1
    assert len(fake_llm.calls) == 1

    # Second call reuses cached analysis without calling LLM again
    out2 = analyze_research_upload(uid, up.doc_id, llm_client=fake_llm)
    assert out2.ok is True
    assert out2.cached is True
    assert len(fake_llm.calls) == 1

    # Explicit force=True re-runs LLM
    fake_llm_2 = FakeLLM([_valid_analysis_json(verified_quote=quote)])
    out3 = analyze_research_upload(uid, up.doc_id, llm_client=fake_llm_2, force=True)
    assert out3.ok is True
    assert out3.cached is False
    assert len(fake_llm_2.calls) == 1


def test_analysis_retries_malformed_json_then_succeeds() -> None:
    uid = repo.create_user("analyst_retry", "hash")
    quote = "Token-level verification checks draft completions in parallel batches."
    up = ingest_research_upload(
        user_id=uid,
        filename="retry.md",
        raw_bytes=f"# Speculative Decoding\n\n{quote}\n".encode(),
    )
    fake_llm = FakeLLM(["NOT VALID JSON AT ALL", _valid_analysis_json(verified_quote=quote)])
    out = analyze_research_upload(uid, up.doc_id, llm_client=fake_llm)
    assert out.ok is True
    assert out.status == "analyzed"
    assert len(fake_llm.calls) == 2


def test_analysis_handles_invalid_schema_provider_error_and_empty_text() -> None:
    uid = repo.create_user("analyst_fail", "hash")
    quote = "Deterministic validation catches missing fields in structured outputs."
    up = ingest_research_upload(
        user_id=uid,
        filename="errors.md",
        raw_bytes=f"# Validation Notes\n\n{quote}\n".encode(),
    )

    # Missing required fields -> failed after retry
    bad_schema_llm = FakeLLM(['{"title": "Only title"}', '{"title": "Still incomplete"}'])
    out_schema = analyze_research_upload(uid, up.doc_id, llm_client=bad_schema_llm)
    assert out_schema.ok is False
    assert out_schema.status == "failed"
    assert repo.get_doc_content(up.doc_id) is not None  # upload remains intact

    # Provider timeout / exception -> failed gracefully
    class _TimeoutLLM:
        def complete(self, messages, *, temperature=0.0, max_tokens=512, response_format=None):  # noqa: ARG002
            raise TimeoutError("Provider timed out")

        def token_count(self, text):  # noqa: ARG002
            return 1

    out_timeout = analyze_research_upload(uid, up.doc_id, llm_client=_TimeoutLLM(), force=True)
    assert out_timeout.ok is False
    assert out_timeout.status == "failed"
    assert "timed out" in (out_timeout.error or "").lower()

    # Empty extracted text -> failed without calling LLM
    repo.get_conn().execute(
        "UPDATE doc_contents SET content = '' WHERE doc_id = ?",
        (up.doc_id,),
    )
    repo.get_conn().commit()
    never_called = FakeLLM([])
    out_empty = analyze_research_upload(uid, up.doc_id, llm_client=never_called, force=True)
    assert out_empty.ok is False
    assert out_empty.status == "failed"
    assert len(never_called.calls) == 0


def test_analysis_model_config_keeps_chat_model_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("LLM_ANALYSIS_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("LLM_API_KEY", "test-groq-key")

    assert llm_client.get_analysis_model_name() == "gemini-2.5-flash"
    analysis_client = llm_client.make_analysis_client()
    assert getattr(analysis_client, "_model", None) == "gemini-2.5-flash"
    # Chat model env var remains completely untouched
    import os

    assert os.getenv("LLM_MODEL") == "qwen/qwen3.8-27b"


def test_chat_upload_analyze_select_topics_ui_and_rag_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from erudios.web.app import app

    client_a = TestClient(app, raise_server_exceptions=True)
    client_b = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "m2_alice")
    csrf_b = _signup(client_b, "m2_bob")

    # Chat UI exposes attachment button, file input, preview container, and docs panel
    chat_html = client_a.get("/chat").text
    assert 'id="research-attach-btn"' in chat_html
    assert 'id="research-file-input"' in chat_html
    assert 'accept=".pdf,.docx,.md"' in chat_html
    assert 'id="research-docs-panel"' in chat_html

    quote = "Hierarchical graph indexing accelerates multi-hop reasoning across technical papers."
    md_bytes = f"# Graph RAG Paper\n\n{quote}\n".encode()

    # Upload with CSRF
    r_up = client_a.post(
        "/api/research/upload",
        data={"csrf_token": csrf_a},
        files={"file": ("graph_rag.md", md_bytes, "text/markdown")},
    )
    assert r_up.status_code == 201
    doc_id = r_up.json()["doc_id"]

    # Missing CSRF rejected on analyze & topics
    assert client_a.post(f"/api/research/{doc_id}/analyze").status_code == 403
    assert client_a.post(f"/api/research/{doc_id}/topics", json={"topics": ["Graph RAG"]}).status_code == 403

    # Failing analysis returns 502 but preserves uploaded document
    def _fail_client():
        class _Boom:
            def complete(self, messages, *, temperature=0.0, max_tokens=512):  # noqa: ARG002
                raise RuntimeError("Upstream 503")

            def token_count(self, text):  # noqa: ARG002
                return 1

        return _Boom()

    monkeypatch.setattr("erudios.rag.research_analysis.make_analysis_client", _fail_client)
    r_fail = client_a.post(
        f"/api/research/{doc_id}/analyze",
        headers={"X-CSRF-Token": csrf_a},
        json={"force": False},
    )
    assert r_fail.status_code == 502
    assert r_fail.json()["status"] == "failed"
    assert client_a.get(f"/doc/{doc_id}").status_code == 200

    # Retry analysis with valid mocked LLM succeeds
    monkeypatch.setattr(
        "erudios.rag.research_analysis.make_analysis_client",
        lambda: FakeLLM([_valid_analysis_json(verified_quote=quote)]),
    )
    r_ok = client_a.post(
        f"/api/research/{doc_id}/analyze",
        headers={"X-CSRF-Token": csrf_a},
        json={"force": True},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["ok"] is True
    assert body["status"] == "analyzed"
    assert len(body["analysis"]["topics"]) == 2

    # Second call without force returns cached analysis
    r_cached = client_a.post(
        f"/api/research/{doc_id}/analyze",
        headers={"X-CSRF-Token": csrf_a},
        json={"force": False},
    )
    assert r_cached.status_code == 200
    assert r_cached.json()["cached"] is True

    # Multiple topic selection persists and renders in /chat bootstrap data
    r_sel = client_a.post(
        f"/api/research/{doc_id}/topics",
        headers={"X-CSRF-Token": csrf_a},
        json={"topics": ["BM25 Lexical Scoring", "Citation Verification"]},
    )
    assert r_sel.status_code == 200
    assert r_sel.json()["selected_topics"] == ["BM25 Lexical Scoring", "Citation Verification"]

    reloaded_chat = client_a.get("/chat").text
    assert "BM25 Lexical Scoring" in reloaded_chat
    assert "Citation Verification" in reloaded_chat

    # Cross-user isolation: Bob cannot analyze or select topics on Alice's upload
    assert (
        client_b.post(
            f"/api/research/{doc_id}/analyze",
            headers={"X-CSRF-Token": csrf_b},
            json={},
        ).status_code
        == 404
    )
    assert (
        client_b.post(
            f"/api/research/{doc_id}/topics",
            headers={"X-CSRF-Token": csrf_b},
            json={"topics": ["Hijack"]},
        ).status_code
        == 404
    )

    # RAG retrieval: Alice can retrieve & cite her uploaded doc; Bob cannot
    user_a = repo.get_user_by_username("m2_alice")
    user_b = repo.get_user_by_username("m2_bob")
    assert user_a is not None and user_b is not None
    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()

    rag_llm = FakeLLM(
        [
            json.dumps(
                {
                    "answer": "Hierarchical graph indexing speeds up multi-hop reasoning.",
                    "cited_document_ids": [doc_id],
                    "knowledge_usage": "library",
                }
            )
        ]
    )
    rag_res = answer_question(
        int(user_a["id"]),
        "How does hierarchical graph indexing help?",
        llm_client=rag_llm,
        corpus_dir=empty_corpus,
    )
    assert rag_res.ok is True
    assert [s.document_id for s in rag_res.sources] == [doc_id]

    bob_chunks = retrieve_relevant_chunks(
        int(user_b["id"]),
        "hierarchical graph indexing multi-hop",
        corpus_dir=empty_corpus,
    )
    assert all(c.chunk.document_id != doc_id for c in bob_chunks)
