"""Paragraph-aware document chunking for conversational RAG."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class DocumentChunk:
    """A bounded text chunk with source document metadata intact."""

    chunk_id: str
    document_id: str
    chunk_index: int
    title: str
    url: str
    source: str
    topics: list[str] = field(default_factory=list)
    text: str = ""


def _parse_topics(raw_topics: Any) -> list[str]:
    if isinstance(raw_topics, list):
        return [str(t) for t in raw_topics if str(t).strip()]
    if isinstance(raw_topics, str):
        try:
            parsed = json.loads(raw_topics)
            if isinstance(parsed, list):
                return [str(t) for t in parsed if str(t).strip()]
        except (json.JSONDecodeError, TypeError):
            pass
    return []


def _split_long_paragraph(para: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph along sentence/newline boundaries, then words."""
    if len(para) <= max_chars:
        return [para]

    pieces: list[str] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
    current = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            words = sent.split()
            buf = ""
            for w in words:
                candidate = f"{buf} {w}".strip() if buf else w
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        pieces.append(buf)
                    buf = w[:max_chars]
            if buf:
                pieces.append(buf)
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sent

    if current:
        pieces.append(current)
    return pieces


def chunk_document(
    doc: dict[str, Any],
    *,
    target_chars: int = 900,
    max_chars: int = 1200,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Split a document into paragraph-aware chunks preserving IDs and metadata."""
    doc_id = str(doc.get("id", "")).strip()
    if not doc_id:
        return []

    title = str(doc.get("title", "") or "").strip()
    url = str(doc.get("url", "") or "").strip()
    source = str(doc.get("source", "") or "").strip()
    topics = _parse_topics(doc.get("topics"))
    raw_text = str(doc.get("text", "") or "").strip()

    if not raw_text:
        if not title:
            return []
        fallback_text = title
        if topics:
            fallback_text = f"{title}\nTopics: {', '.join(topics)}"
        return [
            DocumentChunk(
                chunk_id=f"{doc_id}#c0",
                document_id=doc_id,
                chunk_index=0,
                title=title,
                url=url,
                source=source,
                topics=topics,
                text=fallback_text[:max_chars],
            )
        ]

    raw_paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(raw_text) if p.strip()]
    paragraphs: list[str] = []
    for p in raw_paragraphs:
        paragraphs.extend(_split_long_paragraph(p, max_chars=max_chars))

    raw_chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for para in paragraphs:
        added_len = len(para) + (2 if buf else 0)
        if buf and buf_len + added_len > target_chars:
            chunk_text = "\n\n".join(buf)
            raw_chunks.append(chunk_text)
            # Carry trailing overlap sentence/tail without duplicating the whole previous chunk
            if overlap_chars > 0 and len(buf[-1]) <= overlap_chars and len(buf) > 1:
                buf = [buf[-1], para]
                buf_len = len(buf[-1]) + 2 + len(para)
            else:
                buf = [para]
                buf_len = len(para)
        else:
            buf.append(para)
            buf_len += added_len

    if buf:
        final_chunk = "\n\n".join(buf)
        if not raw_chunks or final_chunk != raw_chunks[-1]:
            raw_chunks.append(final_chunk)

    chunks: list[DocumentChunk] = []
    seen_texts: set[str] = set()
    for chunk_text in raw_chunks:
        norm_key = chunk_text.strip()
        if not norm_key or norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)
        idx = len(chunks)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}#c{idx}",
                document_id=doc_id,
                chunk_index=idx,
                title=title,
                url=url,
                source=source,
                topics=topics,
                text=norm_key,
            )
        )
    return chunks
