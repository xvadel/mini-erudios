"""Tests for Personalized Conversational RAG Chat (chunking, retrieval, memory, UI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from erudios.db import repo
from erudios.llm.client import FakeLLM
from erudios.rag.chunking import chunk_document
from erudios.rag.retriever import retrieve_relevant_chunks
from erudios.rag.service import answer_question
from fastapi.testclient import TestClient


def _setup_test_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_file = tmp_path / "rag_test.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-key-for-rag")
    monkeypatch.setenv("SIMULATION", "0")
    repo.reset_conn()
    repo.get_conn()


def _seed_doc(
    doc_id: str,
    title: str,
    url: str,
    source: str,
    topics: list[str],
    text: str,
    doc_texts: dict[str, str],
) -> dict[str, Any]:
    doc = {
        "id": doc_id,
        "url": url,
        "title": title,
        "source": source,
        "type": "article",
        "language": "en",
        "published_at": "2026-11-01T00:00:00Z",
        "fetched_at": "2026-11-02T00:00:00Z",
        "word_count": len(text.split()),
        "topics": topics,
    }
    repo.upsert_doc(doc)
    doc_texts[doc_id] = text
    return {**doc, "text": text}


def _create_user(username: str, interests: list[str] | None = None) -> int:
    uid = repo.create_user(username, "fake-hash")
    if interests:
        repo.set_interests(uid, interests, source="onboarding")
    return uid


# ---------------------------------------------------------------------------
# 1 & 3. Chunking preserves IDs/metadata; relevant docs retrieve chunks
# ---------------------------------------------------------------------------


def test_chunk_document_paragraph_aware_and_metadata_preserved():
    para1 = "Self-attention lets transformers weigh every token against every other token. " * 6
    para2 = "Query, Key, and Value projections map embeddings into attention subspaces. " * 6
    para3 = "Multi-head attention runs scaled dot-product attention in parallel heads. " * 6
    doc = {
        "id": "doc-attn",
        "title": "Transformer Self-Attention Guide",
        "url": "https://example.com/attn",
        "source": "Lil'Log",
        "topics": ["transformers", "llm"],
        "text": f"{para1}\n\n{para2}\n\n{para3}",
    }

    chunks = chunk_document(doc, target_chars=600, max_chars=900, overlap_chars=120)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.chunk_id == f"doc-attn#c{idx}"
        assert ch.document_id == "doc-attn"
        assert ch.chunk_index == idx
        assert ch.title == "Transformer Self-Attention Guide"
        assert ch.url == "https://example.com/attn"
        assert ch.source == "Lil'Log"
        assert ch.topics == ["transformers", "llm"]
        assert ch.text.strip()


def test_relevant_question_retrieves_matching_library_chunks(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid = _create_user("alice", interests=["rag"])
    doc_texts: dict[str, str] = {}

    _seed_doc(
        "doc-rag",
        "Retrieval-Augmented Generation Patterns",
        "https://example.com/rag",
        "Eugene Yan",
        ["rag", "llm"],
        (
            "Retrieval-Augmented Generation grounds language models using external passages.\n\n"
            "Hybrid retrieval combines lexical matching and semantic ranking before chunk assembly."
        ),
        doc_texts,
    )
    _seed_doc(
        "doc-py",
        "Asyncio Event Loops in Python",
        "https://example.com/asyncio",
        "Python Docs",
        ["python", "backend"],
        "Coroutines and tasks run cooperatively on an asyncio event loop.",
        doc_texts,
    )

    chunks = retrieve_relevant_chunks(
        uid,
        "How does retrieval-augmented generation ground models with passages?",
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )
    assert len(chunks) >= 1
    assert chunks[0].chunk.document_id == "doc-rag"
    assert chunks[0].chunk.title == "Retrieval-Augmented Generation Patterns"
    assert chunks[0].chunk.url == "https://example.com/rag"


# ---------------------------------------------------------------------------
# 2. Personalization improves ranking without hiding external docs or forcing irrelevant ones
# ---------------------------------------------------------------------------


def test_personalization_boosts_matching_interests_without_excluding_external(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid = _create_user("bob", interests=["evals"])
    doc_texts: dict[str, str] = {}

    # Both documents equally relevant to chunking, one aligned with user interest 'evals' & saved
    _seed_doc(
        "doc-evals",
        "Chunking Strategies Guide A",
        "https://example.com/eval-chunk",
        "Hamel Husain",
        ["evals", "rag"],
        "Paragraph chunking strategies preserve semantic context during retrieval evaluation.",
        doc_texts,
    )
    repo.save_doc(uid, "doc-evals")

    _seed_doc(
        "doc-other",
        "Chunking Strategies Guide B",
        "https://example.com/other-chunk",
        "Blog",
        ["nlp"],
        "Paragraph chunking strategies preserve semantic context during retrieval evaluation.",
        doc_texts,
    )
    # Completely irrelevant doc matching user's 'evals' interest
    _seed_doc(
        "doc-irrel",
        "Unit Testing Mock Databases",
        "https://example.com/db-tests",
        "Blog",
        ["evals"],
        "SQLite fixtures and temporary directories make database testing deterministic.",
        doc_texts,
    )

    ranked = retrieve_relevant_chunks(
        uid,
        "paragraph chunking strategies semantic context",
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )
    ranked_ids = [r.chunk.document_id for r in ranked]
    assert "doc-evals" in ranked_ids
    assert "doc-other" in ranked_ids  # external-to-profile doc still discoverable
    assert "doc-irrel" not in ranked_ids  # irrelevant interest doc NOT included
    assert ranked_ids.index("doc-evals") < ranked_ids.index("doc-other")

    # External-to-profile query still retrieves 'nlp' doc when relevant
    ext_ranked = retrieve_relevant_chunks(
        uid,
        "asyncio cooperative coroutines",
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts={
            **doc_texts,
            "doc-ext": "Asyncio cooperative coroutines run on an event loop.",
        },
        docs=[
            {
                "id": "doc-ext",
                "title": "Asyncio Coroutines",
                "url": "https://example.com/ext",
                "source": "Python Docs",
                "topics": ["python"],
                "text": "Asyncio cooperative coroutines run on an event loop.",
            },
            {
                "id": "doc-evals",
                "title": "Evaluating Chunking Strategies in Practice",
                "url": "https://example.com/eval-chunk",
                "source": "Hamel Husain",
                "topics": ["evals"],
                "text": "Paragraph chunking strategies.",
            },
        ],
    )
    assert [r.chunk.document_id for r in ext_ranked] == ["doc-ext"]


# ---------------------------------------------------------------------------
# 4, 5, 6, 7. Library vs General vs Combined & Anti-Fabrication
# ---------------------------------------------------------------------------


def test_library_answer_cites_valid_sources_and_drops_fabricated_ids(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid = _create_user("carol", interests=["transformers"])
    doc_texts: dict[str, str] = {}
    _seed_doc(
        "doc-real",
        "Attention Mechanisms Explained",
        "https://example.com/attention",
        "Lil'Log",
        ["transformers"],
        "Scaled dot-product attention computes weights via Query, Key, and Value matrices.",
        doc_texts,
    )

    llm = FakeLLM([
        json.dumps({
            "answer": "Scaled dot-product attention projects tokens into Query, Key, and Value.",
            "cited_document_ids": ["doc-real", "fabricated-doc-999"],
            "knowledge_usage": "library",
        })
    ])

    res = answer_question(
        uid,
        "How does scaled dot-product attention work?",
        llm_client=llm,
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )

    assert res.ok is True
    assert res.knowledge_usage == "library"
    assert [s.document_id for s in res.sources] == ["doc-real"]
    assert res.sources[0].title == "Attention Mechanisms Explained"
    assert "fabricated-doc-999" not in [s.document_id for s in res.sources]


def test_partial_library_evidence_uses_combined_attribution(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid = _create_user("dave", interests=["rag"])
    doc_texts: dict[str, str] = {}
    _seed_doc(
        "doc-partial",
        "RAG Overview",
        "https://example.com/rag-overview",
        "Blog",
        ["rag"],
        "RAG systems pair a dense or sparse retriever with a generator model.",
        doc_texts,
    )

    llm = FakeLLM([
        json.dumps({
            "answer": (
                "From your library (RAG Overview): RAG pairs a retriever with a generator. "
                "From general knowledge: in production, reciprocal rank fusion is often added."
            ),
            "cited_document_ids": ["doc-partial"],
            "knowledge_usage": "combined",
        })
    ])

    res = answer_question(
        uid,
        "How does RAG combine retrieval with ranking fusion?",
        llm_client=llm,
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )

    assert res.ok is True
    assert res.knowledge_usage == "combined"
    assert len(res.sources) == 1
    assert res.sources[0].document_id == "doc-partial"


def test_no_relevant_sources_uses_general_knowledge_without_fabrication(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid = _create_user("erin", interests=["python"])
    doc_texts: dict[str, str] = {}
    _seed_doc(
        "doc-py-only",
        "Python Packaging",
        "https://example.com/pkg",
        "Python Docs",
        ["python"],
        "Use pyproject.toml and uv to manage Python packages cleanly.",
        doc_texts,
    )

    # Even if LLM hallucinated a citation, empty retrieval blocks it
    llm = FakeLLM([
        json.dumps({
            "answer": "Photosynthesis converts light energy into chemical energy in plants.",
            "cited_document_ids": ["doc-py-only"],
            "knowledge_usage": "library",
        })
    ])

    res = answer_question(
        uid,
        "Explain photosynthesis in chloroplasts.",
        llm_client=llm,
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )

    assert res.ok is True
    assert res.knowledge_usage == "general"
    assert res.sources == []
    assert "no relevant sources" in res.answer.lower()


# ---------------------------------------------------------------------------
# 8 & 9. Conversational Memory & Conversation Isolation
# ---------------------------------------------------------------------------


def test_followup_questions_use_history_and_isolate_conversations(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid1 = _create_user("frank", interests=["transformers"])
    uid2 = _create_user("grace", interests=["python"])
    doc_texts: dict[str, str] = {}
    _seed_doc(
        "doc-qkv",
        "Self-Attention QKV Explained",
        "https://example.com/qkv",
        "Lil'Log",
        ["transformers"],
        "Self-attention projects tokens into Query, Key, and Value vectors for attention weights.",
        doc_texts,
    )

    llm = FakeLLM([
        json.dumps({
            "answer": "Self-attention relates tokens across a sequence.",
            "cited_document_ids": ["doc-qkv"],
            "knowledge_usage": "library",
        }),
        json.dumps({
            "answer": "Query searches for matches, Key advertises content, Value holds information.",
            "cited_document_ids": ["doc-qkv"],
            "knowledge_usage": "library",
        }),
        json.dumps({
            "answer": "In a separate topic, Python uses asyncio.",
            "cited_document_ids": [],
            "knowledge_usage": "general",
        }),
    ])

    turn1 = answer_question(
        uid1,
        "Explain self-attention.",
        llm_client=llm,
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )
    turn2 = answer_question(
        uid1,
        "Why do we need Query, Key, and Value?",
        conversation_id=turn1.conversation_id,
        llm_client=llm,
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )

    assert turn2.conversation_id == turn1.conversation_id
    # Second LLM call received turn 1 history
    second_call_messages = llm.calls[1]["messages"]
    roles_and_text = [(m["role"], m["content"]) for m in second_call_messages]
    assert any(r == "user" and "Explain self-attention." in c for r, c in roles_and_text)
    assert any(
        r == "assistant" and "Self-attention relates tokens across a sequence." in c
        for r, c in roles_and_text
    )

    # Separate conversation for user 1 (and passing user 1's conv_id as user 2) must NOT leak
    other_conv = answer_question(
        uid2,
        "How does packaging work?",
        conversation_id=turn1.conversation_id,  # belongs to uid1, must be ignored for uid2
        llm_client=llm,
        corpus_dir=tmp_path / "empty_corpus",
        doc_texts=doc_texts,
    )
    assert other_conv.conversation_id != turn1.conversation_id
    third_call_messages = llm.calls[2]["messages"]
    assert not any("self-attention" in m["content"].lower() for m in third_call_messages)


# ---------------------------------------------------------------------------
# 10 & 11. Empty Library & Graceful LLM Failure
# ---------------------------------------------------------------------------


def test_empty_library_and_llm_failure_handled_gracefully(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)
    uid = _create_user("heidi")

    # Empty library with working FakeLLM -> general knowledge answer
    llm = FakeLLM([
        json.dumps({
            "answer": "Gradient descent updates weights against the loss gradient.",
            "cited_document_ids": [],
            "knowledge_usage": "general",
        })
    ])
    res_empty = answer_question(
        uid,
        "What is gradient descent?",
        llm_client=llm,
        corpus_dir=tmp_path / "nonexistent",
        doc_texts={},
    )
    assert res_empty.ok is True
    assert res_empty.knowledge_usage == "general"
    assert res_empty.sources == []
    assert "no relevant sources" in res_empty.answer.lower()

    # Failing LLM client -> no exception raised, no API key leaked
    class BrokenLLM:
        def complete(self, messages, *, temperature=0.0, max_tokens=512) -> str:
            raise RuntimeError("Upstream 503 error; secret sk-fake-12345")

        def token_count(self, text: str) -> int:
            return len(text) // 4

    res_err = answer_question(
        uid,
        "Follow up?",
        conversation_id=res_empty.conversation_id,
        llm_client=BrokenLLM(),
        corpus_dir=tmp_path / "nonexistent",
        doc_texts={},
    )
    assert res_err.ok is False
    assert res_err.error is not None
    assert "sk-fake-12345" not in res_err.error
    assert "sk-fake-12345" not in res_err.answer


# ---------------------------------------------------------------------------
# 12. Web UI Integration & No Automatic Web Search in Normal Chat Flow
# ---------------------------------------------------------------------------


def test_web_chat_conversational_ui_and_no_auto_search_web(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = True

    doc_texts: dict[str, str] = {}
    _seed_doc(
        "doc-web-rag",
        "Conversational RAG Design",
        "https://example.com/conv-rag",
        "Eugene Yan",
        ["rag"],
        "Conversational RAG combines retrieved library passages with dialog history.",
        doc_texts,
    )

    # Guard: search_web / run_agent_loop MUST NOT be called in normal chat flow
    import erudios.agent.loop as loop_mod
    import erudios.agent.tools as tools_mod

    def _forbid(*args, **kwargs):
        raise AssertionError("Web search / agent loop must not run in normal Chat flow!")

    monkeypatch.setattr(loop_mod, "run_agent_loop", _forbid)
    monkeypatch.setattr(tools_mod, "search_web", _forbid)

    fake_llm = FakeLLM([
        json.dumps({
            "answer": "Conversational RAG combines retrieved library chunks with conversation turns.",
            "cited_document_ids": ["doc-web-rag"],
            "knowledge_usage": "library",
        }),
        json.dumps({
            "answer": "Combining library passages with general context handles partial coverage.",
            "cited_document_ids": ["doc-web-rag"],
            "knowledge_usage": "combined",
        }),
    ])
    monkeypatch.setattr("erudios.rag.service.make_client", lambda: fake_llm)
    monkeypatch.setattr(
        "erudios.rag.retriever._load_corpus_text_map",
        lambda corpus_dir=None: doc_texts,
    )

    from erudios.web.app import app

    client = TestClient(app, raise_server_exceptions=True)
    signup_csrf = client.get("/signup").cookies.get("csrf_token", "")
    client.post(
        "/signup",
        data={"username": "ivan_rag", "password": "password123", "csrf_token": signup_csrf},
    )

    # GET /chat shows conversational assistant UI
    chat_page = client.get("/chat")
    assert chat_page.status_code == 200
    assert "Personalized Study Chat" in chat_page.text

    # Turn 1 via JSON /api/chat
    api_r1 = client.post("/api/chat", json={"message": "How does conversational RAG work?"})
    assert api_r1.status_code == 200
    d1 = api_r1.json()
    assert d1["ok"] is True
    assert d1["knowledge_usage"] == "library"
    assert d1["sources"][0]["document_id"] == "doc-web-rag"
    conv_id = d1["conversation_id"]

    # Turn 2 via HTML form POST /chat + redirect render
    page_csrf = client.get(f"/chat?conversation_id={conv_id}").cookies.get("csrf_token", "")
    form_r2 = client.post(
        "/chat",
        data={
            "message": "What if library coverage is partial?",
            "conversation_id": str(conv_id),
            "csrf_token": page_csrf,
        },
        follow_redirects=True,
    )
    assert form_r2.status_code == 200
    assert "From Your Library" in form_r2.text
    assert "Combined (Library + General)" in form_r2.text
    assert "/doc/doc-web-rag" in form_r2.text
    assert "Conversational RAG Design" in form_r2.text

    # Analytics UI page is removed (returns 404) and absent from navbar
    assert client.get("/analytics").status_code == 404
    assert "/analytics" not in chat_page.text


def test_chat_history_persists_every_new_chat_and_recalls_it(monkeypatch, tmp_path):
    _setup_test_db(monkeypatch, tmp_path)

    import erudios.web.routes.feed_routes as fr
    fr._corpus_loaded = True

    fake_llm = FakeLLM([
        json.dumps({
            "answer": "First chat response on transformers.",
            "cited_document_ids": [],
            "knowledge_usage": "general",
        }),
        json.dumps({
            "answer": "Second chat response on Python.",
            "cited_document_ids": [],
            "knowledge_usage": "general",
        }),
    ])
    monkeypatch.setattr("erudios.rag.service.make_client", lambda: fake_llm)
    monkeypatch.setattr("erudios.rag.retriever._load_corpus_text_map", lambda corpus_dir=None: {})

    from erudios.web.app import app

    client = TestClient(app, raise_server_exceptions=True)
    signup_csrf = client.get("/signup").cookies.get("csrf_token", "")
    client.post(
        "/signup",
        data={"username": "history_user", "password": "password123", "csrf_token": signup_csrf},
    )

    # Start chat 1
    r1 = client.post("/api/chat", json={"message": "Explain transformers"}).json()
    c1 = r1["conversation_id"]

    # Create a new chat explicitly via POST /chat/new and send a message in it
    csrf = client.get("/chat").cookies.get("csrf_token", "")
    new_resp = client.post("/chat/new", data={"csrf_token": csrf}, follow_redirects=False)
    assert new_resp.status_code == 303
    c2 = int(new_resp.headers["location"].split("conversation_id=")[1])
    assert c2 != c1

    r2 = client.post("/api/chat", json={"message": "Explain Python asyncio", "conversation_id": c2}).json()
    assert r2["conversation_id"] == c2

    # Chat history endpoint lists both stored conversations
    hist_resp = client.get("/api/chat/conversations")
    assert hist_resp.status_code == 200
    convs = hist_resp.json()["conversations"]
    assert {c["id"] for c in convs} == {c1, c2}

    # Recalling chat 1 via /chat?conversation_id=c1 renders chat 1 messages in Chat History
    recall_html = client.get(f"/chat?conversation_id={c1}")
    assert recall_html.status_code == 200
    assert "Chat History" in recall_html.text
    assert "Explain transformers" in recall_html.text
    assert "First chat response on transformers." in recall_html.text
    assert "Explain Python asyncio" in recall_html.text  # visible in Chat History title list

    # Recalling chat 1 via JSON API returns exact messages
    recall_json = client.get(f"/api/chat/conversations/{c1}").json()
    assert recall_json["messages"][0]["content"] == "Explain transformers"
    assert recall_json["messages"][1]["content"] == r1["answer"]
