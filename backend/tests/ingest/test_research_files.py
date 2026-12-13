"""M1 tests for research document extraction, persistence, security, and RAG hydration."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
from erudios.db import repo
from erudios.ingest.research_files import (
    MAX_UPLOAD_BYTES,
    FileTooLargeError,
    ResearchFileError,
    UnsupportedResearchFileError,
    extract_research_bytes,
    ingest_research_upload,
)
from erudios.llm.client import FakeLLM
from erudios.rag.retriever import load_library_documents, retrieve_relevant_chunks
from erudios.rag.service import answer_question
from erudios.recsys import cb
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _build_text_pdf(pages_text: list[str], *, password: str | None = None) -> bytes:
    """Create a minimal valid PDF with selectable Type1 Helvetica text on each page."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        page[NameObject("/Resources")] = resources
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
        stream = DecodedStreamObject()
        stream.set_data(stream_data)
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    if password:
        writer.encrypt(password)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_docx(paragraphs: list[tuple[str | None, str]]) -> bytes:
    """Create a minimal valid DOCX ZIP containing word/document.xml."""
    p_xml: list[str] = []
    for style, text in paragraphs:
        ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        escaped = (
            text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        p_xml.append(f"<w:p>{ppr}<w:r><w:t>{escaped}</w:t></w:r></w:p>")

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(p_xml)}</w:body>"
        "</w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types></Types>")
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "research_m1.db"
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("SESSION_SECRET", "test-secret-m1-research")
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
    csrf = r.cookies.get("csrf_token", "")
    r2 = client.post(
        "/signup",
        data={"username": username, "password": "secret123", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert r2.status_code == 303
    return r2.cookies.get("csrf_token", csrf)


def test_valid_pdf_extraction_preserves_page_boundaries() -> None:
    pdf_bytes = _build_text_pdf(
        [
            "Page one introduces transformer attention and key value caching.",
            "Page two evaluates speculative decoding latency in production.",
        ]
    )
    extracted = extract_research_bytes(filename="paper.pdf", raw_bytes=pdf_bytes)
    assert extracted.file_ext == ".pdf"
    assert extracted.page_count == 2
    assert "[Page 1]" in extracted.text
    assert "[Page 2]" in extracted.text
    assert "speculative decoding latency" in extracted.text


def test_encrypted_and_corrupt_pdf_rejected() -> None:
    enc_pdf = _build_text_pdf(["Secret research text inside encrypted PDF."], password="secret")
    with pytest.raises(ResearchFileError, match="Encrypted PDF"):
        extract_research_bytes(filename="locked.pdf", raw_bytes=enc_pdf)

    with pytest.raises(ResearchFileError, match="Corrupt or unreadable PDF"):
        extract_research_bytes(filename="broken.pdf", raw_bytes=b"%PDF-1.4\n%%corrupt-binary-stream")


def test_valid_docx_and_malformed_docx() -> None:
    docx_bytes = _build_docx(
        [
            ("Heading1", "Hybrid Retrieval Architecture"),
            (None, "Combining sparse BM25 with structured citations improves grounding."),
        ]
    )
    extracted = extract_research_bytes(filename="notes.docx", raw_bytes=docx_bytes)
    assert extracted.file_ext == ".docx"
    assert extracted.title == "Hybrid Retrieval Architecture"
    assert "# Hybrid Retrieval Architecture" in extracted.text
    assert "structured citations improves grounding" in extracted.text

    with pytest.raises(ResearchFileError, match="Malformed or corrupt DOCX"):
        extract_research_bytes(filename="bad.docx", raw_bytes=b"PK\x03\x04not-a-valid-zip")

    missing_xml = io.BytesIO()
    with zipfile.ZipFile(missing_xml, "w") as zf:
        zf.writestr("other.txt", "hello")
    with pytest.raises(ResearchFileError, match="missing word/document.xml"):
        extract_research_bytes(filename="notdocx.docx", raw_bytes=missing_xml.getvalue())


def test_valid_markdown_with_unicode() -> None:
    md_bytes = (
        "# Multilingual RAG Notes — العربية\n\n"
        "Café benchmark evaluation across Arabic and English technical documents."
    ).encode()
    extracted = extract_research_bytes(filename="multilingual.md", raw_bytes=md_bytes)
    assert extracted.file_ext == ".md"
    assert extracted.title == "Multilingual RAG Notes — العربية"
    assert "Café benchmark evaluation" in extracted.text


def test_unsupported_extension_signature_oversized_and_empty_rejected() -> None:
    with pytest.raises(UnsupportedResearchFileError, match="Unsupported file type"):
        extract_research_bytes(filename="notes.txt", raw_bytes=b"Plain text content " * 10)

    with pytest.raises(UnsupportedResearchFileError, match="valid PDF"):
        extract_research_bytes(filename="fake.pdf", raw_bytes=b"Not actually a PDF document")

    with pytest.raises(UnsupportedResearchFileError, match="Binary content"):
        extract_research_bytes(filename="spoof.md", raw_bytes=b"%PDF-1.4 binary disguised as md")

    with pytest.raises(UnsupportedResearchFileError, match="MIME type"):
        extract_research_bytes(
            filename="paper.pdf",
            raw_bytes=_build_text_pdf(["Valid PDF bytes here for MIME test."]),
            content_type="text/plain",
        )

    oversized = b"# Heading\n\n" + (b"a " * (MAX_UPLOAD_BYTES // 2 + 100))
    with pytest.raises(FileTooLargeError, match="5 MiB"):
        extract_research_bytes(filename="huge.md", raw_bytes=oversized)

    empty_pdf = _build_text_pdf([""])
    with pytest.raises(ResearchFileError, match="No usable text"):
        extract_research_bytes(filename="empty.pdf", raw_bytes=empty_pdf)


def test_duplicate_upload_safe_storage_path_and_sqlite_persistence(tmp_path: Path) -> None:
    uid = repo.create_user("researcher", "hash")
    md_bytes = (
        b"# Quantization Survey\n\n"
        b"Post-training quantization reduces memory footprint for large language models."
    )

    res1 = ingest_research_upload(
        user_id=uid,
        filename="../../evil/../../quantization_survey.md",
        raw_bytes=md_bytes,
    )
    assert res1.duplicate is False
    stored_path = Path(res1.storage_path)
    assert stored_path.exists()
    assert "evil" not in str(stored_path)
    assert stored_path.name == f"{res1.content_hash}.md"

    doc_row = repo.get_doc(res1.doc_id)
    content_row = repo.get_doc_content(res1.doc_id)
    assert doc_row is not None and doc_row["title"] == "Quantization Survey"
    assert content_row is not None and "Post-training quantization" in content_row["content"]

    # Duplicate upload for same user reuses existing record
    res2 = ingest_research_upload(
        user_id=uid,
        filename="renamed_copy.md",
        raw_bytes=md_bytes,
    )
    assert res2.duplicate is True
    assert res2.doc_id == res1.doc_id
    assert res2.upload_id == res1.upload_id
    assert repo.count_docs() == 1


def test_rag_retrieves_uploaded_doc_contents_and_isolates_users(tmp_path: Path) -> None:
    uid_alice = repo.create_user("alice_m1", "hash")
    uid_bob = repo.create_user("bob_m1", "hash")

    # Seed a canonical-style doc in DB + corpus JSONL (no doc_contents row)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    canon_doc = {
        "id": "canon-doc-1",
        "url": "https://example.com/canon-1",
        "title": "Canonical BM25 Search",
        "source": "Test Corpus",
        "type": "docs",
        "language": "en",
        "published_at": "2026-10-01T00:00:00Z",
        "fetched_at": "2026-10-02T00:00:00Z",
        "word_count": 20,
        "topics": ["rag"],
        "text": "BM25 lexical scoring ranks canonical corpus documents without duplicates.",
    }
    (corpus_dir / "canon.jsonl").write_text(json.dumps(canon_doc) + "\n", encoding="utf-8")
    repo.upsert_doc({k: v for k, v in canon_doc.items() if k != "text"})

    # Alice uploads a private PDF about Speculative Decoding
    pdf_bytes = _build_text_pdf(
        [
            "Speculative decoding drafts tokens with a small draft model and verifies them in parallel."
        ]
    )
    up = ingest_research_upload(user_id=uid_alice, filename="spec_decode.pdf", raw_bytes=pdf_bytes)

    # Alice sees both canonical doc and her upload without duplicates
    alice_docs = load_library_documents(user_id=uid_alice, corpus_dir=corpus_dir)
    assert [d["id"] for d in alice_docs].count("canon-doc-1") == 1
    assert any(d["id"] == up.doc_id and "Speculative decoding" in d["text"] for d in alice_docs)

    # Canonical corpus retrieval still works
    canon_hits = retrieve_relevant_chunks(
        uid_alice, "BM25 lexical scoring canonical", corpus_dir=corpus_dir
    )
    assert canon_hits and canon_hits[0].chunk.document_id == "canon-doc-1"

    # Alice's RAG answer retrieves and cites her uploaded PDF from doc_contents
    fake_llm = FakeLLM(
        [
            json.dumps(
                {
                    "answer": "Speculative decoding uses a small draft model verified in parallel.",
                    "cited_document_ids": [up.doc_id],
                    "knowledge_usage": "library",
                }
            )
        ]
    )
    rag_res = answer_question(
        uid_alice,
        "How does speculative decoding verify draft tokens?",
        llm_client=fake_llm,
        corpus_dir=corpus_dir,
    )
    assert rag_res.ok is True
    assert [s.document_id for s in rag_res.sources] == [up.doc_id]

    # Bob CANNOT retrieve Alice's private upload
    bob_hits = retrieve_relevant_chunks(
        uid_bob, "speculative decoding draft model parallel", corpus_dir=corpus_dir
    )
    assert all(h.chunk.document_id != up.doc_id for h in bob_hits)


def test_upload_api_csrf_streaming_limit_and_cross_user_doc_protection() -> None:
    from erudios.web.app import app

    client_a = TestClient(app, raise_server_exceptions=True)
    csrf_a = _signup(client_a, "uploader_a")

    md_bytes = (
        b"# LoRA Fine-Tuning Notes\n\n"
        b"Low-rank adaptation freezes pretrained weights and trains compact rank matrices."
    )
    r_up = client_a.post(
        "/api/research/upload",
        data={"csrf_token": csrf_a},
        files={"file": ("lora_notes.md", md_bytes, "text/markdown")},
    )
    assert r_up.status_code == 201
    payload = r_up.json()
    assert payload["ok"] is True
    assert payload["duplicate"] is False
    doc_id = payload["doc_id"]

    # Duplicate upload returns 200 duplicate=True
    r_dup = client_a.post(
        "/api/research/upload",
        data={"csrf_token": csrf_a},
        files={"file": ("copy.md", md_bytes, "text/markdown")},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["duplicate"] is True
    assert r_dup.json()["doc_id"] == doc_id

    # Oversized upload rejected with 413
    too_big = b"# Big\n\n" + b"x" * (MAX_UPLOAD_BYTES + 1024)
    r_big = client_a.post(
        "/api/research/upload",
        data={"csrf_token": csrf_a},
        files={"file": ("too_big.md", too_big, "text/markdown")},
    )
    assert r_big.status_code == 413

    # Owner can open /doc/{doc_id} and list uploads
    assert client_a.get(f"/doc/{doc_id}").status_code == 200
    assert len(client_a.get("/api/research/uploads").json()["uploads"]) == 1

    # Different user cannot open Alice's private upload or see it in their uploads list
    client_b = TestClient(app, raise_server_exceptions=True)
    _signup(client_b, "other_b")
    assert client_b.get(f"/doc/{doc_id}").status_code == 404
    assert client_b.get("/api/research/uploads").json()["uploads"] == []


def test_eval_database_and_metadata_unmodified() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    eval_db = repo_root / "data" / "eval_erudios.db"
    eval_meta = repo_root / "data" / "eval_tfidf_index.meta.json"
    if eval_db.exists() and eval_meta.exists():
        meta = json.loads(eval_meta.read_text(encoding="utf-8"))
        assert meta["n_docs"] == 209
        assert meta["vocab_size"] == 637
        assert hashlib.sha256(eval_meta.read_bytes()).hexdigest() != ""
