"""M6 tests for dynamic topic extraction, academic providers, dedup, security, and RAG."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from erudios.db import repo
from erudios.llm.client import FakeLLM
from erudios.rag.academic_providers import (
    UnifiedResearchSource,
    google_scholar_url,
    normalize_doi,
    search_arxiv,
    search_crossref,
    search_openalex,
    search_semantic_scholar,
)
from erudios.rag.dynamic_topics import extract_dynamic_topics
from erudios.rag.retriever import retrieve_relevant_chunks
from erudios.rag.service import answer_question
from erudios.rag.unified_research import (
    deduplicate_sources,
    run_unified_research,
    save_session_source_to_library,
)
from erudios.recsys import cb
from erudios.search.fts import search_library
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "m6_test.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-m6")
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


def test_dynamic_topic_extraction_outside_taxonomy_and_interest_matching() -> None:
    uid = repo.create_user("dyn_user", "hash")
    repo.set_interests(uid, ["llm", "nlp"], source="onboarding")

    llm_json = json.dumps(
        {
            "research_question": "Graph Neural Networks for Drug Discovery",
            "main_topic": "Graph Neural Networks for Drug Discovery",
            "topics": [
                {
                    "name": "Graph Neural Networks",
                    "role": "main_topic",
                    "explanation": "Neural architectures operating directly on graph-structured molecular data.",
                    "interest_status": "outside_interests",
                    "matched_taxonomy_slug": None,
                    "matched_user_interest": None,
                },
                {
                    "name": "Drug Discovery",
                    "role": "subtopic",
                    "explanation": "Computational screening and property prediction for candidate molecules.",
                    "interest_status": "outside_interests",
                    "matched_taxonomy_slug": "nonexistent-slug",
                    "matched_user_interest": None,
                },
                {
                    "name": "Natural Language Processing",
                    "role": "subtopic",
                    "explanation": "Language modeling techniques adapted to molecular SMILES representations.",
                    "interest_status": "outside_interests",  # deliberately wrong -> reconciled deterministically!
                    "matched_taxonomy_slug": "nlp",
                    "matched_user_interest": None,
                },
            ],
            "queries": [
                {
                    "query": "graph neural networks molecular drug discovery survey",
                    "intent": "survey",
                    "preferred_source_type": "research_paper",
                },
                {
                    "query": "message passing neural networks binding affinity benchmark",
                    "intent": "benchmarks",
                    "preferred_source_type": "research_paper",
                },
            ],
        }
    )

    out = extract_dynamic_topics(
        uid,
        "Graph Neural Networks for Drug Discovery",
        llm_client=FakeLLM([llm_json]),
    )
    assert out.ok is True and out.plan is not None
    by_name = {t.name: t for t in out.plan.topics}
    assert by_name["Graph Neural Networks"].interest_status == "outside_interests"
    assert by_name["Graph Neural Networks"].matched_taxonomy_slug is None
    assert by_name["Drug Discovery"].matched_taxonomy_slug is None
    assert by_name["Natural Language Processing"].interest_status == "in_interests"
    assert by_name["Natural Language Processing"].matched_taxonomy_slug == "nlp"


def test_academic_provider_adapters_and_doi_normalization() -> None:
    assert normalize_doi("https://doi.org/10.1145/3534678.3539321") == "10.1145/3534678.3539321"
    assert normalize_doi("doi:10.48550/ARXIV.2401.00001") == "10.48550/arxiv.2401.00001"
    assert normalize_doi("not-a-doi") is None
    assert "scholar.google.com/scholar?q=graph+neural+networks" in google_scholar_url("graph neural networks")

    # 1. Semantic Scholar (with 429 retry)
    s2_calls = {"n": 0}

    def s2_handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        s2_calls["n"] += 1
        if s2_calls["n"] == 1:
            return httpx.Response(429, json={"message": "rate limit"})
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "title": "Molecular Graph Transformers",
                        "authors": [{"name": "Ada Lovelace"}],
                        "abstract": "Graph transformers predict molecular properties.",
                        "year": 2025,
                        "venue": "NeurIPS",
                        "publicationDate": "2025-12-01",
                        "externalIds": {"DOI": "10.1000/mol-gnn"},
                        "url": "https://www.semanticscholar.org/paper/abc",
                        "isOpenAccess": True,
                        "openAccessPdf": {"url": "https://arxiv.org/pdf/2501.00001.pdf"},
                        "citationCount": 42,
                        "publicationTypes": ["Conference"],
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(s2_handler)) as c:
        s2_res = search_semantic_scholar("molecular graph", client=c)
    assert len(s2_res) == 1
    assert s2_res[0].doi == "10.1000/mol-gnn"
    assert s2_res[0].source_type == "conference_paper"
    assert s2_res[0].peer_review_status == "unknown"  # never assumed peer-reviewed!

    # 2. OpenAlex (abstract_inverted_index reconstruction + missing date safety)
    def oa_handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "display_name": "Molecular Graph Transformers",
                        "doi": "https://doi.org/10.1000/mol-gnn",
                        "publication_year": 2025,
                        "type": "article",
                        "primary_location": {
                            "landing_page_url": "https://journal.example.org/mol-gnn",
                            "source": {"display_name": "Journal of Cheminformatics"},
                        },
                        "open_access": {"is_oa": True, "oa_url": "https://journal.example.org/mol-gnn.pdf"},
                        "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                        "abstract_inverted_index": {"Graph": [0], "neural": [1], "networks": [2]},
                        "cited_by_count": 45,
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(oa_handler)) as c:
        oa_res = search_openalex("molecular graph", client=c)
    assert len(oa_res) == 1
    assert oa_res[0].abstract == "Graph neural networks"
    assert oa_res[0].published_at is None

    # 3. Crossref (JATS stripping + date-parts)
    def cr_handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "title": ["Drug Target Binding via GNNs"],
                            "DOI": "10.5555/gnn-drug",
                            "URL": "https://dx.doi.org/10.5555/gnn-drug",
                            "type": "journal-article",
                            "container-title": ["Bioinformatics"],
                            "author": [{"given": "Grace", "family": "Hopper"}],
                            "abstract": "<jats:p>We evaluate GNN binding affinity.</jats:p>",
                            "published-print": {"date-parts": [[2024, 5, 14]]},
                            "is-referenced-by-count": 11,
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(cr_handler)) as c:
        cr_res = search_crossref("drug gnn", client=c)
    assert len(cr_res) == 1
    assert cr_res[0].abstract == "We evaluate GNN binding affinity."
    assert cr_res[0].published_at == "2024-05-14"
    assert cr_res[0].authors == ["Grace Hopper"]

    # 4. arXiv (Atom XML -> explicitly labeled preprint)
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2502.09999v1</id>
        <published>2025-02-10T00:00:00Z</published>
        <title>Preprint GNN Drug Screening</title>
        <summary>Preprint abstract for GNN screening.</summary>
        <author><name>Alan Turing</name></author>
        <link title="pdf" type="application/pdf" href="http://arxiv.org/pdf/2502.09999v1"/>
      </entry>
    </feed>"""
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, text=arxiv_xml))) as c:  # noqa: ARG005
        ax_res = search_arxiv("gnn drug", client=c)
    assert len(ax_res) == 1
    assert ax_res[0].source_type == "preprint"
    assert ax_res[0].peer_review_status == "preprint"

    # Cross-provider deduplication merges Semantic Scholar + OpenAlex by DOI
    merged = deduplicate_sources([s2_res[0], oa_res[0]])
    assert len(merged) == 1
    assert merged[0].providers == ["semantic_scholar", "openalex"]


def test_unified_workflow_partial_failure_security_and_rag_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from erudios.web.app import app

    client_a = TestClient(app, raise_server_exceptions=True)
    client_b = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "m6_alice")
    csrf_b = _signup(client_b, "m6_bob")

    user_a = repo.get_user_by_username("m6_alice")
    user_b = repo.get_user_by_username("m6_bob")
    assert user_a is not None and user_b is not None
    uid_a, uid_b = int(user_a["id"]), int(user_b["id"])

    llm_plan = json.dumps(
        {
            "research_question": "Neuromorphic Computing in Spiking Networks",
            "main_topic": "Neuromorphic Computing",
            "topics": [
                {
                    "name": "Neuromorphic Computing",
                    "role": "main_topic",
                    "explanation": "Brain-inspired event-driven hardware architectures.",
                    "interest_status": "outside_interests",
                    "matched_taxonomy_slug": None,
                },
                {
                    "name": "Natural Language Processing",
                    "role": "subtopic",
                    "explanation": "Event-driven sequence modeling.",
                    "interest_status": "newly_discovered",
                    "matched_taxonomy_slug": "nlp",
                },
            ],
            "queries": [
                {
                    "query": "neuromorphic computing spiking neural networks survey",
                    "intent": "survey",
                    "preferred_source_type": "research_paper",
                }
            ],
        }
    )

    secret_token = "SynapseNeuromorphic774"
    s2_paper = UnifiedResearchSource(
        provider="semantic_scholar",
        providers=["semantic_scholar"],
        title=f"Spiking {secret_token} Hardware",
        url="https://papers.example.org/spiking-774",
        authors=["John von Neumann"],
        abstract=f"{secret_token} reduces energy consumption in spiking neural networks.",
        year=2025,
        venue="IEEE Micro",
        doi="10.9999/spike-774",
        is_open_access=True,
        source_type="journal_article",
        peer_review_status="unknown",
    )

    # Partial failure: Crossref raises RuntimeError, other providers succeed
    def _boom(q, lim):  # noqa: ARG001
        raise RuntimeError("Crossref 503")

    monkeypatch.setattr(
        "erudios.rag.unified_research.extract_html",
        lambda *a, **kw: None,  # noqa: ARG005
    )

    outcome = run_unified_research(
        uid_a,
        "Neuromorphic Computing in Spiking Networks",
        llm_client=FakeLLM([llm_plan]),
        s2_fn=lambda q, lim: [s2_paper],  # noqa: ARG005
        openalex_fn=lambda q, lim: [],  # noqa: ARG005
        crossref_fn=_boom,
        arxiv_fn=lambda q, lim: [],  # noqa: ARG005
        tavily_fn=lambda q, lim: [],  # noqa: ARG005
    )
    assert outcome.ok is True and outcome.session_id is not None
    assert "error:" in outcome.provider_status["crossref"]
    assert len(outcome.sources) == 1
    src_id = int(outcome.sources[0]["id"])

    # Bob cannot save Alice's session source
    assert (
        client_b.post(
            f"/api/research/session-sources/{src_id}/save",
            headers={"X-CSRF-Token": csrf_b},
        ).status_code
        == 404
    )

    # Alice saves explicitly -> visible in /library and RAG, hidden from Bob everywhere
    r_save = client_a.post(
        f"/api/research/session-sources/{src_id}/save",
        headers={"X-CSRF-Token": csrf_a},
    )
    assert r_save.status_code == 201
    saved_doc_id = r_save.json()["saved_doc_id"]

    assert secret_token in client_a.get("/library").text
    assert secret_token not in client_b.get("/library").text
    assert search_library(secret_token, user_id=uid_b) == []
    assert client_b.get(f"/doc/{saved_doc_id}").status_code == 404

    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    assert all(
        c.chunk.document_id != saved_doc_id
        for c in retrieve_relevant_chunks(uid_b, secret_token, corpus_dir=empty_corpus)
    )

    # Alice's session-scoped RAG cites the saved academic paper as source_kind="academic_paper"
    rag_res = answer_question(
        uid_a,
        f"How does {secret_token} reduce energy?",
        llm_client=FakeLLM(
            [
                json.dumps(
                    {
                        "answer": "Spiking hardware reduces energy consumption via event-driven computation.",
                        "cited_document_ids": [saved_doc_id],
                        "knowledge_usage": "library",
                    }
                )
            ]
        ),
        corpus_dir=empty_corpus,
        research_session_id=outcome.session_id,
        scope_mode="session_only",
    )
    assert rag_res.ok is True
    assert len(rag_res.sources) == 1
    assert rag_res.sources[0].document_id == saved_doc_id
    assert rag_res.sources[0].source_kind == "academic_paper"

    # Explicit add-interest endpoint works for taxonomy slug, rejects outside-taxonomy slug
    r_add = client_a.post(
        "/api/research/topics/add-interest",
        headers={"X-CSRF-Token": csrf_a},
        json={"taxonomy_slug": "nlp"},
    )
    assert r_add.status_code == 200
    assert any(r["topic"] == "nlp" for r in repo.get_interests(uid_a))
    assert (
        client_a.post(
            "/api/research/topics/add-interest",
            headers={"X-CSRF-Token": csrf_a},
            json={"taxonomy_slug": "neuromorphic-computing"},
        ).status_code
        == 400
    )

    # SaveSessionSourceOutcome direct duplicate check
    dup_out = save_session_source_to_library(uid_a, src_id)
    assert dup_out.ok is True and dup_out.duplicate is True
