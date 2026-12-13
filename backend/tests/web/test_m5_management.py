"""M5 tests for Library management, safe deletion, Chat History CRUD, and Interests CRUD."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from erudios.db import repo
from erudios.ingest.research_files import ingest_research_upload
from erudios.llm.client import FakeLLM
from erudios.rag.research_discovery import (
    discover_research_sources,
    save_discovered_source_to_library,
)
from erudios.rag.service import answer_question
from erudios.recsys import cb
from erudios.web.routes.feed_routes import _safe_unlink_upload
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "m5_test.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-m5")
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


def test_library_listing_filters_safe_deletion_and_cross_user_isolation(tmp_path: Path) -> None:
    from erudios.web.app import app

    client_a = TestClient(app, raise_server_exceptions=True)
    client_b = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "lib_alice")
    csrf_b = _signup(client_b, "lib_bob")

    user_a = repo.get_user_by_username("lib_alice")
    assert user_a is not None
    uid_a = int(user_a["id"])

    # Seed a canonical/public doc (must NEVER be deletable by users, and can still be Saved)
    repo.upsert_doc(
        {
            "id": "canon-public-doc",
            "url": "https://example.com/canon-public",
            "title": "Canonical Public Guide",
            "source": "Docs",
            "type": "docs",
            "language": "en",
            "published_at": "2026-10-01T00:00:00Z",
            "fetched_at": "2026-10-02T00:00:00Z",
            "word_count": 300,
            "topics": ["python"],
            "text": "Canonical public Python documentation.",
        }
    )
    repo.save_doc(uid_a, "canon-public-doc")

    # Upload a research file for Alice
    up = ingest_research_upload(
        user_id=uid_a,
        filename="attention_notes.md",
        raw_bytes=b"# Attention Mechanism Notes\n\nScaled dot-product attention computes QK^T.\n",
    )
    stored_file = Path(up.storage_path)
    assert stored_file.is_file()

    # Discover and save an external source linked to Alice's upload
    plan_json = json.dumps(
        {
            "selected_topic": "Attention",
            "research_objective": "Find attention tutorials.",
            "queries": [
                {"query": "scaled dot product attention", "intent": "foundations", "preferred_source_type": "tutorial"}
            ],
        }
    )
    html_bytes = (
        b"<!doctype html><html><head><title>Attention Tutorial</title></head>"
        b"<body><article><h1>Attention Tutorial</h1><p>"
        + (b"Scaled dot-product attention and multi-head self-attention weights. " * 25)
        + b"</p></article></body></html>"
    )
    disc = discover_research_sources(
        uid_a,
        up.doc_id,
        selected_topic="Attention",
        llm_client=FakeLLM([plan_json]),
        search_fn=lambda q, k: [{"title": "Attention Tutorial", "url": "https://ml.example.org/attn"}],  # noqa: ARG005
        fetch_fn=lambda url: html_bytes,  # noqa: ARG005
        min_words=50,
    )
    assert disc.ok is True and len(disc.sources) == 1
    saved_src = save_discovered_source_to_library(uid_a, int(disc.sources[0]["id"]))
    assert saved_src.ok is True and saved_src.saved_doc_id is not None

    # /library lists both items for Alice, and neither for Bob; Saved still shows canonical bookmark
    lib_html = client_a.get("/library").text
    assert "Attention Mechanism Notes" in lib_html
    assert "Attention Tutorial" in lib_html
    assert "Canonical Public Guide" not in lib_html
    assert "Canonical Public Guide" in client_a.get("/saved").text

    bob_lib = client_b.get("/library").text
    assert "Attention Mechanism Notes" not in bob_lib
    assert "Attention Tutorial" not in bob_lib

    # Search & origin filters on /library
    assert "Attention Tutorial" not in client_a.get("/library?origin=upload").text
    assert "Attention Mechanism Notes" in client_a.get("/library?origin=upload").text
    assert "Attention Tutorial" in client_a.get("/library?q=Tutorial").text

    # Cannot delete canonical doc or another user's doc
    assert (
        client_a.delete("/api/library/canon-public-doc", headers={"X-CSRF-Token": csrf_a}).status_code
        == 404
    )
    assert repo.get_doc("canon-public-doc") is not None

    assert (
        client_b.delete(f"/api/library/{up.doc_id}", headers={"X-CSRF-Token": csrf_b}).status_code
        == 404
    )
    assert stored_file.is_file()

    # Path traversal safety: _safe_unlink_upload refuses files outside UPLOAD_DIR
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("do not delete", encoding="utf-8")
    assert _safe_unlink_upload(str(outside_file)) is False
    assert outside_file.is_file()

    # Owner can delete the saved discovered source via form endpoint
    r_del2 = client_a.post(
        f"/library/{saved_src.saved_doc_id}/delete",
        data={"csrf_token": csrf_a},
        follow_redirects=True,
    )
    assert r_del2.status_code == 200
    assert "Document deleted" in r_del2.text
    assert repo.get_doc(saved_src.saved_doc_id) is None

    # Owner deletes uploaded doc -> DB rows + stored file removed cleanly
    r_del = client_a.delete(f"/api/library/{up.doc_id}", headers={"X-CSRF-Token": csrf_a})
    assert r_del.status_code == 200
    assert r_del.json()["file_removed"] is True
    assert not stored_file.exists()
    assert repo.get_doc(up.doc_id) is None
    assert repo.get_doc_content(up.doc_id) is None
    assert repo.get_research_upload_for_doc(uid_a, up.doc_id) is None


def test_chat_history_rename_delete_clear_and_cross_user_isolation(tmp_path: Path) -> None:
    from erudios.web.app import app

    client_a = TestClient(app, raise_server_exceptions=True)
    client_b = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "chat_alice")
    csrf_b = _signup(client_b, "chat_bob")

    user_a = repo.get_user_by_username("chat_alice")
    assert user_a is not None
    uid_a = int(user_a["id"])

    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()

    # Create two conversations with messages
    r1 = answer_question(
        uid_a,
        "What is BM25?",
        llm_client=FakeLLM(['{"answer": "BM25 is a lexical ranking formula.", "cited_document_ids": [], "knowledge_usage": "general"}']),
        corpus_dir=empty_corpus,
    )
    r2 = answer_question(
        uid_a,
        "What is TF-IDF?",
        llm_client=FakeLLM(['{"answer": "TF-IDF weights terms by rarity.", "cited_document_ids": [], "knowledge_usage": "general"}']),
        corpus_dir=empty_corpus,
    )
    cid1, cid2 = r1.conversation_id, r2.conversation_id

    # CSRF enforced
    assert client_a.patch(f"/api/chat/conversations/{cid1}", json={"title": "X"}).status_code == 403
    assert client_a.delete(f"/api/chat/conversations/{cid1}").status_code == 403

    # Cross-user rename/delete/read blocked with 404
    assert (
        client_b.patch(
            f"/api/chat/conversations/{cid1}",
            headers={"X-CSRF-Token": csrf_b},
            json={"title": "Hijacked"},
        ).status_code
        == 404
    )
    assert (
        client_b.delete(
            f"/api/chat/conversations/{cid1}",
            headers={"X-CSRF-Token": csrf_b},
        ).status_code
        == 404
    )
    assert client_b.get(f"/api/chat/conversations/{cid1}").status_code == 404

    # Rename persists and preserves message history
    r_ren = client_a.patch(
        f"/api/chat/conversations/{cid1}",
        headers={"X-CSRF-Token": csrf_a},
        json={"title": "BM25 Deep Dive"},
    )
    assert r_ren.status_code == 200
    assert r_ren.json()["title"] == "BM25 Deep Dive"
    recalled = client_a.get(f"/api/chat/conversations/{cid1}").json()
    assert recalled["conversation"]["title"] == "BM25 Deep Dive"
    assert len(recalled["messages"]) == 2

    # Delete removes conversation and its messages
    r_del = client_a.delete(f"/api/chat/conversations/{cid1}", headers={"X-CSRF-Token": csrf_a})
    assert r_del.status_code == 200
    assert repo.get_conversation(cid1, uid_a) is None
    assert repo.get_conversation_messages(cid1, uid_a) == []

    # Clear removes remaining conversations for Alice
    r_clr = client_a.post("/api/chat/conversations/clear", headers={"X-CSRF-Token": csrf_a})
    assert r_clr.status_code == 200
    assert r_clr.json()["deleted_count"] == 1
    assert repo.get_conversation(cid2, uid_a) is None


def test_interests_add_remove_mute_unmute_preserves_inferred() -> None:
    from erudios.web.app import app

    client = TestClient(app, raise_server_exceptions=True)
    csrf = _signup(client, "int_alice")
    user = repo.get_user_by_username("int_alice")
    assert user is not None
    uid = int(user["id"])

    # Seed an inferred interaction event on a doc with topic "evals"
    repo.upsert_doc(
        {
            "id": "eval-doc-1",
            "url": "https://example.com/eval-doc",
            "title": "Eval Doc",
            "source": "Blog",
            "type": "article",
            "language": "en",
            "published_at": "2026-10-01T00:00:00Z",
            "fetched_at": "2026-10-02T00:00:00Z",
            "word_count": 200,
            "topics": ["evals"],
        }
    )
    repo.log_event(user_id=uid, doc_id="eval-doc-1", event_type="save", ts="2026-10-03T00:00:00Z")

    # Add onboarding interest "rag"
    assert client.post("/interests/add", data={"topic": "rag"}).status_code == 403  # CSRF required
    r_add = client.post("/interests/add", data={"csrf_token": csrf, "topic": "rag"}, follow_redirects=True)
    assert r_add.status_code == 200
    assert any(r["topic"] == "rag" and r["source"] == "onboarding" for r in repo.get_interests(uid))

    # Mute and unmute "evals"
    client.post("/interests/mute", data={"csrf_token": csrf, "topic": "evals"}, follow_redirects=False)
    assert "evals" in repo.get_muted_topics(uid)
    client.post("/interests/unmute", data={"csrf_token": csrf, "topic": "evals"}, follow_redirects=False)
    assert "evals" not in repo.get_muted_topics(uid)

    # Remove onboarding interest "rag" -> inferred "evals" activity remains untouched!
    r_rem = client.post(
        "/interests/remove",
        data={"csrf_token": csrf, "topic": "rag"},
        follow_redirects=True,
    )
    assert r_rem.status_code == 200
    assert all(r["topic"] != "rag" for r in repo.get_interests(uid))
    assert "evals" in r_rem.text
