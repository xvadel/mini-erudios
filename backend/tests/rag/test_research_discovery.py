"""M3 tests for query generation, Tavily discovery, safe extraction, saving, security, and scoped RAG."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from erudios.analytics.trending import get_trending
from erudios.db import repo
from erudios.ingest.research_files import ingest_research_upload
from erudios.llm.client import FakeLLM, FallbackClient, RoundRobinClient
from erudios.rag.research_analysis import (
    _analysis_max_tokens,
    _extract_json_object,
    analyze_research_upload,
)
from erudios.rag.research_discovery import (
    MAX_QUERIES,
    discover_research_sources,
    generate_research_queries,
    save_discovered_source_to_library,
)
from erudios.rag.retriever import retrieve_relevant_chunks
from erudios.rag.service import answer_question
from erudios.recsys import cb
from erudios.search.fts import search_library
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "research_m3.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-m3-discovery")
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


def _article_html(title: str, body_topic: str, *, pub_date: str | None = "2026-10-15") -> bytes:
    date_meta = f'<meta property="article:published_time" content="{pub_date}" />' if pub_date else ""
    para = (
        f"{body_topic} combines lexical retrieval, dense reranking, and deterministic citation "
        "verification to improve factual grounding across technical learning libraries. "
    )
    return (
        "<!doctype html><html><head>"
        f"<title>{title}</title>{date_meta}"
        "</head><body><article>"
        f"<h1>{title}</h1>"
        f"<p>{para * 10}</p>"
        "</article></body></html>"
    ).encode()


def _valid_query_plan_json(topic: str = "Hybrid Retrieval", *, extra_queries: int = 0) -> str:
    queries = [
        {"query": f"{topic} foundational concepts", "intent": "foundations", "preferred_source_type": "tutorial"},
        {"query": f"{topic} recent benchmark papers", "intent": "research", "preferred_source_type": "research_paper"},
        {"query": f"{topic} foundational concepts", "intent": "duplicate", "preferred_source_type": "other"},
    ]
    for i in range(extra_queries):
        queries.append(
            {
                "query": f"{topic} extension aspect {i}",
                "intent": f"aspect-{i}",
                "preferred_source_type": "technical_article",
            }
        )
    return json.dumps(
        {
            "selected_topic": topic,
            "research_objective": f"Explore foundational and recent work on {topic}.",
            "queries": queries,
        }
    )


def _seed_analyzed_upload(user_id: int, topic: str = "Hybrid Retrieval") -> str:
    quote = "Hybrid retrieval merges sparse BM25 matching with citation checks for reliable answers."
    up = ingest_research_upload(
        user_id=user_id,
        filename="hybrid_paper.md",
        raw_bytes=f"# Hybrid Retrieval Paper\n\n{quote}\n".encode(),
    )
    analysis_json = json.dumps(
        {
            "title": "Hybrid Retrieval Paper",
            "summary": "A study of hybrid retrieval with deterministic citation checks.",
            "main_subject": "Information Retrieval",
            "topics": [
                {
                    "topic_name": topic,
                    "taxonomy_slug": "rag",
                    "explanation": "Combines lexical scoring with structured verification.",
                    "relevance_in_document": "Core method evaluated by the paper.",
                    "difficulty": "intermediate",
                    "prerequisites": ["BM25 basics"],
                    "evidence_passages": [quote],
                    "confidence": 0.9,
                }
            ],
        }
    )
    analyze_research_upload(user_id, up.doc_id, llm_client=FakeLLM([analysis_json]))
    return up.doc_id


def test_m2_client_wrappers_forward_response_format_and_preserve_json_think_text() -> None:
    # FakeLLM, FallbackClient, and RoundRobinClient all accept and forward response_format
    primary = FakeLLM([])
    secondary = FakeLLM(['{"ok": true}'])
    fb = FallbackClient(primary, secondary)  # primary raises StopIteration -> fallback runs
    res_fb = fb.complete([{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    assert res_fb == '{"ok": true}'
    assert secondary.calls[0]["response_format"] == {"type": "json_object"}

    rr_client = FakeLLM(['{"ok": "rr"}'])
    rr = RoundRobinClient([rr_client])  # type: ignore[list-item]
    res_rr = rr.complete([{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    assert res_rr == '{"ok": "rr"}'
    assert rr_client.calls[0]["response_format"] == {"type": "json_object"}

    # Leading <think> stripped without corrupting literal "<think>" inside JSON string values
    raw_with_think = (
        "<think>planning output</think>\n"
        '{"explanation": "Reasoning models emit <think>internal thoughts</think> before JSON."}'
    )
    extracted = _extract_json_object(raw_with_think)
    parsed = json.loads(extracted)
    assert "<think>internal thoughts</think>" in parsed["explanation"]

    # Token budget gives extra room to thinking models while staying bounded
    assert _analysis_max_tokens("gemini-3.8-flash", 4000) > _analysis_max_tokens("gpt-4o-mini", 4000)
    assert _analysis_max_tokens("gemini-3.8-flash", 50_000) <= 8192


def test_query_generation_deduplicates_caps_retries_and_handles_timeout() -> None:
    # Deduplicates duplicate queries and caps at MAX_QUERIES
    llm_ok = FakeLLM([_valid_query_plan_json("Graph RAG", extra_queries=5)])
    out = generate_research_queries(topic_name="Graph RAG", llm_client=llm_ok)
    assert out.ok is True and out.plan is not None
    assert len(out.plan.queries) == MAX_QUERIES
    lower_qs = [q.query.lower() for q in out.plan.queries]
    assert len(lower_qs) == len(set(lower_qs))

    # Retry on malformed JSON succeeds on second attempt
    llm_retry = FakeLLM(["not-json", _valid_query_plan_json("Graph RAG")])
    out_retry = generate_research_queries(topic_name="Graph RAG", llm_client=llm_retry)
    assert out_retry.ok is True
    assert len(llm_retry.calls) == 2

    # Missing required fields -> fails gracefully
    llm_bad = FakeLLM(['{"selected_topic": "X"}', '{"selected_topic": "X"}'])
    assert generate_research_queries(topic_name="X", llm_client=llm_bad).ok is False

    # Timeout -> fails immediately without burning extra retries
    class _TimeoutLLM:
        def __init__(self):
            self.calls = 0

        def complete(self, messages, *, temperature=0.0, max_tokens=512, response_format=None):  # noqa: ARG002
            self.calls += 1
            raise TimeoutError("Timed out")

        def token_count(self, text):  # noqa: ARG002
            return 1

    tllm = _TimeoutLLM()
    out_t = generate_research_queries(topic_name="Graph RAG", llm_client=tllm)
    assert out_t.ok is False and "timed out" in (out_t.error or "").lower()
    assert tllm.calls == 1


def test_discovery_deduplicates_validates_dates_rejects_bad_pages_and_saves() -> None:
    uid = repo.create_user("disc_alice", "hash")
    origin_id = _seed_analyzed_upload(uid, topic="Hybrid Retrieval")

    def fake_search(query: str, max_results: int):  # noqa: ARG001
        return [
            {
                "title": "ArXiv Hybrid Retrieval Benchmark",
                "url": "https://arxiv.org/abs/2610.12345?utm_source=tavily",
                "content": "A benchmark comparing BM25 and hybrid retrieval pipelines.",
                "published_date": None,
            },
            # Duplicate canonical URL (same path without utm param)
            {
                "title": "Duplicate URL",
                "url": "https://arxiv.org/abs/2610.12345",
                "content": "Duplicate entry.",
            },
            # Duplicate content hash at a different URL
            {
                "title": "Mirror Copy",
                "url": "https://blog.example.org/hybrid-mirror",
                "content": "Mirror copy.",
            },
            # Empty/short page -> extraction failed
            {
                "title": "Short Stub",
                "url": "https://blog.example.org/too-short",
                "content": "Too short snippet only.",
            },
            # Unrelated page -> extraction failed
            {
                "title": "Sourdough Bread Guide",
                "url": "https://cooking.example.org/bread",
                "content": "Unrelated topic.",
            },
            # Unsafe SSRF URL (non-http scheme skipped; loopback rejected by validator)
            {
                "title": "Local Secret",
                "url": "http://127.0.0.1/admin",
                "content": "Internal endpoint.",
            },
        ]

    shared_html = _article_html(
        "ArXiv Hybrid Retrieval Benchmark",
        "Hybrid retrieval benchmarking",
        pub_date=None,
    )

    def fake_fetch(url: str) -> bytes:
        if "127.0.0.1" in url:
            from erudios.agent.guardrails import URLPolicyError

            raise URLPolicyError("Resolved IP 127.0.0.1 is private/loopback")
        if "too-short" in url:
            return b"<html><body><p>Hello world.</p></body></html>"
        if "bread" in url:
            bread_para = (
                "Sourdough fermentation relies on wild yeast, flour hydration, oven steam, "
                "and slow cold proofing to develop crust texture and open crumb structure. "
            )
            return (
                "<!doctype html><html><head><title>Sourdough Bread Guide</title></head>"
                f"<body><article><h1>Sourdough Bread Guide</h1><p>{bread_para * 10}</p></article></body></html>"
            ).encode()
        return shared_html

    outcome = discover_research_sources(
        uid,
        origin_id,
        selected_topic="Hybrid Retrieval",
        instructions="Focus on recent benchmarks",
        llm_client=FakeLLM([_valid_query_plan_json("Hybrid Retrieval")]),
        search_fn=fake_search,
        fetch_fn=fake_fetch,
        min_words=80,
    )
    assert outcome.ok is True
    by_url = {s["url"]: s for s in outcome.sources}

    # Extracted valid source preserves Unknown (None) publication date
    arxiv_url = "https://arxiv.org/abs/2610.12345"
    assert arxiv_url in by_url
    assert by_url[arxiv_url]["extraction_status"] == "extracted"
    assert by_url[arxiv_url]["published_at"] is None
    assert by_url[arxiv_url]["source_type"] == "research_paper"
    assert by_url[arxiv_url]["save_status"] == "unsaved"

    # Mirror with identical content hash was deduplicated
    assert "https://blog.example.org/hybrid-mirror" not in by_url

    # Short, unrelated, and SSRF URLs are flagged failed (never saved as full docs)
    assert by_url["https://blog.example.org/too-short"]["extraction_status"] == "failed"
    assert by_url["https://cooking.example.org/bread"]["extraction_status"] == "failed"
    assert by_url["http://127.0.0.1/admin"]["extraction_status"] == "failed"

    # Explicit save succeeds for extracted source; duplicate save returns duplicate=True
    saved1 = save_discovered_source_to_library(uid, int(by_url[arxiv_url]["id"]))
    assert saved1.ok is True and saved1.saved_doc_id is not None and saved1.duplicate is False
    saved2 = save_discovered_source_to_library(uid, int(by_url[arxiv_url]["id"]))
    assert saved2.ok is True and saved2.saved_doc_id == saved1.saved_doc_id and saved2.duplicate is True

    # Refuses to save snippet-only failed source
    bad_save = save_discovered_source_to_library(uid, int(by_url["https://blog.example.org/too-short"]["id"]))
    assert bad_save.ok is False


def test_discovered_source_isolation_csrf_and_topic_scoped_rag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from erudios.web.app import app

    client_a = TestClient(app, raise_server_exceptions=True)
    client_b = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "m3_alice")
    csrf_b = _signup(client_b, "m3_bob")

    user_a = repo.get_user_by_username("m3_alice")
    user_b = repo.get_user_by_username("m3_bob")
    assert user_a is not None and user_b is not None
    uid_a, uid_b = int(user_a["id"]), int(user_b["id"])

    # Seed an unrelated public doc
    repo.upsert_doc(
        {
            "id": "public-unrelated-doc",
            "url": "https://example.com/public-sql",
            "title": "Public SQL Indexing Guide",
            "source": "Docs",
            "type": "docs",
            "language": "en",
            "published_at": "2026-10-01T00:00:00Z",
            "fetched_at": "2026-10-02T00:00:00Z",
            "word_count": 200,
            "topics": ["backend"],
            "text": "B-tree indexes accelerate hybrid retrieval queries in relational databases.",
        }
    )

    origin_id = _seed_analyzed_upload(uid_a, topic="Hybrid Retrieval")
    secret_phrase = "QuartzCitationVerifier882"

    # Mock LLM, Tavily search, and fetch for API endpoint
    monkeypatch.setattr(
        "erudios.rag.research_discovery.make_analysis_client",
        lambda: FakeLLM([_valid_query_plan_json("Hybrid Retrieval")]),
    )
    monkeypatch.setattr(
        "erudios.rag.research_discovery.tavily.search",
        lambda q, max_results=5: [  # noqa: ARG005
            {
                "title": f"Private Discovery {secret_phrase}",
                "url": "https://papers.example.org/quartz-hybrid",
                "content": f"Notes on {secret_phrase} and hybrid retrieval.",
            }
        ],
    )
    monkeypatch.setattr(
        "erudios.rag.research_discovery._default_fetch_html",
        lambda url: _article_html(  # noqa: ARG005
            f"Private Discovery {secret_phrase}",
            f"Hybrid retrieval using {secret_phrase}",
        ),
    )

    # CSRF enforced
    assert (
        client_a.post(f"/api/research/{origin_id}/discover", json={"topic": "Hybrid Retrieval"}).status_code
        == 403
    )

    # User A discovers and explicitly saves source
    r_disc = client_a.post(
        f"/api/research/{origin_id}/discover",
        headers={"X-CSRF-Token": csrf_a},
        json={"topic": "Hybrid Retrieval", "instructions": "Focus on verification"},
    )
    assert r_disc.status_code == 200
    sources = r_disc.json()["sources"]
    assert len(sources) == 1
    source_id = int(sources[0]["id"])

    # Bob cannot run discovery or save Alice's source
    assert (
        client_b.post(
            f"/api/research/{origin_id}/discover",
            headers={"X-CSRF-Token": csrf_b},
            json={"topic": "Hybrid Retrieval"},
        ).status_code
        == 404
    )
    assert (
        client_b.post(
            f"/api/research/sources/{source_id}/save",
            headers={"X-CSRF-Token": csrf_b},
        ).status_code
        == 404
    )

    r_save = client_a.post(
        f"/api/research/sources/{source_id}/save",
        headers={"X-CSRF-Token": csrf_a},
    )
    assert r_save.status_code == 201
    saved_doc_id = r_save.json()["saved_doc_id"]

    # Security: Bob cannot see Alice's saved discovered source in Search, Feed, Trending, Doc, or RAG
    assert any(d["id"] == saved_doc_id for d in search_library(secret_phrase, user_id=uid_a))
    assert search_library(secret_phrase, user_id=uid_b) == []
    bob_search_html = client_b.get(f"/search?q={secret_phrase}").text
    assert saved_doc_id not in bob_search_html
    assert "Private Discovery" not in bob_search_html
    assert "No documents about" in bob_search_html
    assert secret_phrase not in client_b.get("/feed").text
    t_docs, _ = get_trending(window_days=30, limit=50)
    assert all(row["id"] != saved_doc_id for row in t_docs)
    assert client_b.get(f"/doc/{saved_doc_id}").status_code == 404
    assert client_a.get(f"/doc/{saved_doc_id}").status_code == 200

    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    bob_chunks = retrieve_relevant_chunks(uid_b, secret_phrase, corpus_dir=empty_corpus)
    assert all(c.chunk.document_id != saved_doc_id for c in bob_chunks)

    # Session-scoped RAG for Alice cites both uploaded_paper and discovered_source, excludes unrelated doc
    rag_llm = FakeLLM(
        [
            json.dumps(
                {
                    "answer": "Both your uploaded paper and saved source confirm hybrid retrieval checks.",
                    "cited_document_ids": [origin_id, saved_doc_id, "public-unrelated-doc"],
                    "knowledge_usage": "library",
                }
            )
        ]
    )
    rag_res = answer_question(
        uid_a,
        f"How does {secret_phrase} work with hybrid retrieval?",
        llm_client=rag_llm,
        corpus_dir=empty_corpus,
        research_doc_id=origin_id,
        focus_topic="Hybrid Retrieval",
        scope_mode="session_only",
    )
    assert rag_res.ok is True
    kinds_by_id = {s.document_id: s.source_kind for s in rag_res.sources}
    assert kinds_by_id == {
        origin_id: "uploaded_paper",
        saved_doc_id: "discovered_source",
    }
    assert "public-unrelated-doc" not in kinds_by_id

    # Session persistence: reloading /chat includes queries and discovered source
    reloaded = client_a.get("/chat").text
    assert secret_phrase in reloaded
    assert "Hybrid Retrieval" in reloaded
