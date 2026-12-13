"""Security regression tests for private research_uploads isolation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from erudios.analytics.trending import get_trending
from erudios.db import repo
from erudios.ingest.research_files import ingest_research_upload
from erudios.llm.client import FakeLLM
from erudios.rag.retriever import retrieve_relevant_chunks
from erudios.rag.service import answer_question
from erudios.recsys import cb
from erudios.recsys.interface import ContentBasedRecommender, RecencyBaseline
from erudios.search.fts import search_library
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "isolation_test.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-upload-isolation")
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
    assert r2.status_code in (302, 303)
    return r2.cookies.get("csrf_token", csrf)


def _seed_public_docs(corpus_dir: Path | None = None) -> list[str]:
    """Seed canonical/public documents in SQLite (and optional corpus JSONL)."""
    now = datetime.now(UTC)
    public_docs = [
        {
            "id": "pub-doc-1",
            "url": "https://example.com/public-python",
            "title": "Public Python Async Patterns",
            "source": "Python Docs",
            "type": "docs",
            "language": "en",
            "published_at": (now - timedelta(days=2)).isoformat(),
            "fetched_at": now.isoformat(),
            "word_count": 320,
            "topics": ["python", "backend"],
            "text": "Asyncio event loops, coroutines, and structured concurrency in Python.",
        },
        {
            "id": "pub-doc-2",
            "url": "https://example.com/public-rag",
            "title": "Public Hybrid RAG Architecture",
            "source": "Engineering Blog",
            "type": "article",
            "language": "en",
            "published_at": (now - timedelta(days=1)).isoformat(),
            "fetched_at": now.isoformat(),
            "word_count": 410,
            "topics": ["rag", "llm-apps"],
            "text": "BM25 and TF-IDF retrieval combined with citation verification.",
        },
        {
            "id": "pub-doc-3",
            "url": "https://example.com/public-pydantic",
            "title": "Public Pydantic Validation Guide",
            "source": "Engineering Blog",
            "type": "article",
            "language": "en",
            "published_at": (now - timedelta(days=3)).isoformat(),
            "fetched_at": now.isoformat(),
            "word_count": 280,
            "topics": ["python", "llm-apps"],
            "text": "Strict schema validation with Pydantic BaseModel and Field validators.",
        },
        {
            "id": "pub-doc-4",
            "url": "https://example.com/public-eval",
            "title": "Public Recommender Evaluation Metrics",
            "source": "Research Notes",
            "type": "paper",
            "language": "en",
            "published_at": (now - timedelta(days=4)).isoformat(),
            "fetched_at": now.isoformat(),
            "word_count": 500,
            "topics": ["evals", "recsys"],
            "text": "Precision@K, Recall@K, nDCG@K, and coverage evaluation for recommenders.",
        },
    ]
    if corpus_dir is not None:
        corpus_dir.mkdir(parents=True, exist_ok=True)
        (corpus_dir / "public.jsonl").write_text(
            "\n".join(json.dumps(d) for d in public_docs) + "\n",
            encoding="utf-8",
        )
    for d in public_docs:
        repo.upsert_doc(d)
    return [d["id"] for d in public_docs]


def test_private_upload_isolated_across_search_feed_trending_doc_and_rag(
    tmp_path: Path, monkeypatch
) -> None:
    from erudios.web.app import app

    corpus_dir = tmp_path / "corpus"
    pub_ids = _seed_public_docs(corpus_dir)

    client_a = TestClient(app, raise_server_exceptions=True)
    client_b = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "sec_alice")
    _signup(client_b, "sec_bob")

    user_a = repo.get_user_by_username("sec_alice")
    user_b = repo.get_user_by_username("sec_bob")
    assert user_a is not None and user_b is not None
    uid_a = int(user_a["id"])
    uid_b = int(user_b["id"])

    # Alice uploads a private document with a unique secret term in both title and body
    secret_term = "ZephyrQuantumSecret991"
    secret_title = f"Confidential {secret_term} Architecture"
    md_bytes = (
        f"# {secret_title}\n\n"
        f"This internal memo describes {secret_term} and private token rotation keys.\n"
    ).encode()

    r_up = client_a.post(
        "/api/research/upload",
        data={"csrf_token": csrf_a},
        files={"file": ("secret_memo.md", md_bytes, "text/markdown")},
    )
    assert r_up.status_code == 201
    priv_doc_id = r_up.json()["doc_id"]

    # Give Alice >=3 positive events AND interactions on her private upload so it would
    # otherwise be popular/trending and eligible for CB recommendations.
    ts_now = datetime.now(UTC).isoformat()
    for pid in pub_ids[:3]:
        repo.log_event(user_id=uid_a, doc_id=pid, event_type="save", ts=ts_now)
    repo.log_event(user_id=uid_a, doc_id=priv_doc_id, event_type="open", ts=ts_now)
    repo.log_event(user_id=uid_a, doc_id=priv_doc_id, event_type="save", ts=ts_now)
    repo.log_event(user_id=uid_a, doc_id=priv_doc_id, event_type="rate", ts=ts_now, value=5)

    # Give Bob >=3 positive events so Bob exercises warm CB recommendation path too
    for pid in pub_ids[:3]:
        repo.log_event(user_id=uid_b, doc_id=pid, event_type="save", ts=ts_now)

    # 1. Owner (Alice) CAN find and access her private upload
    alice_search = client_a.get(f"/search?q={secret_term}")
    assert alice_search.status_code == 200
    assert priv_doc_id in alice_search.text
    assert secret_title in alice_search.text

    assert client_a.get(f"/doc/{priv_doc_id}").status_code == 200
    assert len(client_a.get("/api/research/uploads").json()["uploads"]) == 1

    # 2. Bob CANNOT find Alice's private upload via /search (metadata OR body snippet)
    bob_search = client_b.get(f"/search?q={secret_term}")
    assert bob_search.status_code == 200
    assert priv_doc_id not in bob_search.text
    assert secret_title not in bob_search.text
    assert "private token rotation keys" not in bob_search.text

    # Also test LIKE fallback path directly (when FTS5 is unavailable)
    monkeypatch.setattr(repo, "has_fts5", lambda: False)
    assert any(d["id"] == priv_doc_id for d in search_library(secret_term, user_id=uid_a))
    assert search_library(secret_term, user_id=uid_b) == []
    assert search_library(secret_term, user_id=None) == []
    monkeypatch.undo()

    # 3. Bob CANNOT receive Alice's private upload via /feed (cold-start or warm CB)
    bob_feed = client_b.get("/feed")
    assert bob_feed.status_code == 200
    assert priv_doc_id not in bob_feed.text
    assert secret_title not in bob_feed.text

    # 4. Bob CANNOT discover Alice's private upload via /trending (7d or 30d)
    for days in (7, 30):
        bob_trending = client_b.get(f"/trending?days={days}")
        assert bob_trending.status_code == 200
        assert priv_doc_id not in bob_trending.text
        assert secret_title not in bob_trending.text
        trending_docs, _ = get_trending(window_days=days, limit=50)
        assert all(row["id"] != priv_doc_id for row in trending_docs)

    # 5. Bob CANNOT access /doc/{id} or /api/research/uploads
    r_doc_b = client_b.get(f"/doc/{priv_doc_id}")
    assert r_doc_b.status_code == 404
    assert secret_title not in r_doc_b.text
    assert client_b.get("/api/research/uploads").json()["uploads"] == []

    # 6. Bob CANNOT retrieve Alice's private upload through conversational RAG
    bob_chunks = retrieve_relevant_chunks(uid_b, secret_term, corpus_dir=corpus_dir)
    assert all(c.chunk.document_id != priv_doc_id for c in bob_chunks)

    fake_llm = FakeLLM(
        [
            json.dumps(
                {
                    "answer": "Attempted citation.",
                    "cited_document_ids": [priv_doc_id],
                    "knowledge_usage": "library",
                }
            )
        ]
    )
    rag_res = answer_question(
        uid_b,
        f"Explain {secret_term}",
        llm_client=fake_llm,
        corpus_dir=corpus_dir,
    )
    assert all(s.document_id != priv_doc_id for s in rag_res.sources)

    # 7. Public/canonical docs remain accessible to Bob in Search, Feed, Trending, DocDetail, and RAG
    bob_pub_search = client_b.get("/search?q=Pydantic")
    assert bob_pub_search.status_code == 200
    assert "Public Pydantic Validation Guide" in bob_pub_search.text
    assert client_b.get("/doc/pub-doc-1").status_code == 200
    trending_pub_docs, _ = get_trending(window_days=7, limit=50)
    assert any(row["id"] == "pub-doc-1" for row in trending_pub_docs)
    bob_pub_chunks = retrieve_relevant_chunks(uid_b, "Pydantic BaseModel", corpus_dir=corpus_dir)
    assert any(c.chunk.document_id == "pub-doc-3" for c in bob_pub_chunks)


def test_recsys_and_global_tfidf_exclude_other_users_private_uploads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pub_ids = _seed_public_docs()
    uid_a = repo.create_user("rec_alice", "hash")
    uid_b = repo.create_user("rec_bob", "hash")

    up = ingest_research_upload(
        user_id=uid_a,
        filename="private_recsys.md",
        raw_bytes=(
            b"# Private Vector Quantization Notes\n\n"
            b"Product quantization compresses embeddings for fast approximate search.\n"
        ),
    )

    # Global sync_tfidf_index must exclude private research uploads
    synced = cb.sync_tfidf_index()
    assert up.doc_id not in synced.doc_ids
    for pid in pub_ids:
        assert pid in synced.doc_ids

    # Even if a TF-IDF index were manually built including the private doc,
    # recommend_cb and Recommender implementations must never return it to User B.
    all_rows = [dict(r) for r in repo.list_docs(limit=100, user_id=uid_a)]
    manual_index = cb.build_tfidf(all_rows)
    assert up.doc_id in manual_index.doc_ids

    ts_now = datetime.now(UTC).isoformat()
    for pid in pub_ids[:3]:
        repo.log_event(user_id=uid_b, doc_id=pid, event_type="save", ts=ts_now)

    monkeypatch.setattr(cb, "_GLOBAL_INDEX", manual_index)
    cb_recs = cb.recommend_cb(uid_b, k=20)
    assert all(r["id"] != up.doc_id for r in cb_recs)
    assert any(r["id"] == "pub-doc-4" for r in cb_recs)

    recency_recs = RecencyBaseline().recommend(uid_b, k=20)
    assert all(r["id"] != up.doc_id for r in recency_recs)
    assert any(r["id"] == "pub-doc-4" for r in recency_recs)

    hybrid_recs = ContentBasedRecommender().recommend(uid_b, k=20)
    assert all(r["id"] != up.doc_id for r in hybrid_recs)
    assert any(r["id"] == "pub-doc-4" for r in hybrid_recs)
