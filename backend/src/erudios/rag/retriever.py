"""Personalized retrieval over stored library documents and chunks."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from erudios.db import repo
from erudios.rag.chunking import DocumentChunk, chunk_document
from erudios.recsys.cb import _TOKEN_RE, INTERACTION_EVENT_TYPES, get_global_index

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[4] / "data" / "corpus"

_STOP_QUERY_TOKENS = {
    "a", "an", "and", "are", "about", "can", "could", "did", "do", "does",
    "explain", "for", "from", "give", "how", "in", "is", "it", "me", "more",
    "of", "on", "or", "please", "tell", "that", "the", "this", "to", "use",
    "what", "when", "where", "which", "who", "why", "with", "you", "your",
}

_FOLLOWUP_HINTS = {
    "example", "elaborate", "clarify", "compare", "difference", "why", "how",
    "it", "this", "that", "those", "these", "they", "them", "more", "again",
}


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with base textual relevance and personalization boost."""

    chunk: DocumentChunk
    base_relevance: float
    personalization_boost: float
    relevance: float
    matched_interests: list[str] = field(default_factory=list)


def _load_corpus_text_map(corpus_dir: Path | None = None) -> dict[str, str]:
    """Read full document text keyed by doc ID from corpus JSONL files."""
    cdir = corpus_dir if corpus_dir is not None else DEFAULT_CORPUS_DIR
    texts: dict[str, str] = {}
    if not cdir.exists():
        return texts
    for path in sorted(cdir.glob("*.jsonl")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                doc_id = str(obj.get("id", "")).strip()
                if doc_id and obj.get("text"):
                    texts[doc_id] = str(obj["text"])
        except Exception:
            continue
    return texts


def load_library_documents(
    *,
    user_id: int | None = None,
    corpus_dir: Path | None = None,
    doc_texts: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Load stored SQLite documents hydrated with doc_contents and corpus JSONL text."""
    rows = repo.list_docs_with_contents(user_id=user_id, limit=5000)
    corpus_texts = _load_corpus_text_map(corpus_dir=corpus_dir)

    docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in rows:
        d = dict(row)
        doc_id = str(d.get("id", ""))
        if not doc_id or doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        if isinstance(d.get("topics"), str):
            try:
                d["topics"] = json.loads(d["topics"])
            except (json.JSONDecodeError, TypeError):
                d["topics"] = []

        db_content = str(d.pop("content", "") or "")
        d.pop("summary", None)

        if doc_texts and doc_id in doc_texts:
            d["text"] = doc_texts[doc_id]
        elif not d.get("text") and db_content:
            d["text"] = db_content
        elif not d.get("text") and doc_id in corpus_texts:
            d["text"] = corpus_texts[doc_id]
        docs.append(d)
    return docs


def _tokenize_content(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in _STOP_QUERY_TOKENS]
    return filtered or tokens


def build_retrieval_query(
    question: str,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """
    Build retrieval text driven primarily by *question*.

    Short or anaphoric follow-ups lightly inherit keywords from the most recent
    prior user turn while giving the current question twice the weight so topic
    shifts always follow the new question.
    """
    clean_q = question.strip()
    if not clean_q or not history:
        return clean_q

    q_tokens = _tokenize_content(clean_q)
    raw_lower_tokens = set(_TOKEN_RE.findall(clean_q.lower()))
    is_followup = len(q_tokens) <= 4 or bool(raw_lower_tokens & _FOLLOWUP_HINTS)
    if not is_followup:
        return clean_q

    prev_user_msgs = [
        str(m.get("content", "")).strip()
        for m in history
        if m.get("role") == "user" and str(m.get("content", "")).strip()
    ]
    if not prev_user_msgs:
        return clean_q

    prev_tokens = _tokenize_content(prev_user_msgs[-1])[:8]
    if not prev_tokens:
        return clean_q
    return f"{clean_q} {clean_q} {' '.join(prev_tokens)}"


def _sparse_tfidf_cosine(
    query_tokens: list[str],
    doc_token_lists: list[list[str]],
) -> list[float]:
    """Compute smooth-IDF L2-normalised cosine similarity sparsely (matching cb.py)."""
    n_docs = len(doc_token_lists)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    q_tf = Counter(query_tokens)
    q_terms = set(q_tf.keys())

    # Document frequencies over query terms only + full norm per doc
    df: Counter[str] = Counter()
    doc_tfs: list[Counter[str]] = []
    for toks in doc_token_lists:
        tf = Counter(toks)
        doc_tfs.append(tf)
        for t in tf:
            df[t] += 1

    def _idf(term: str) -> float:
        return math.log((1.0 + n_docs) / (1.0 + df.get(term, 0))) + 1.0

    q_weights = {t: float(cnt) * _idf(t) for t, cnt in q_tf.items()}
    q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
    if q_norm < 1e-12:
        return [0.0] * n_docs

    scores: list[float] = []
    for tf in doc_tfs:
        if not (q_terms & tf.keys()):
            scores.append(0.0)
            continue
        dot = 0.0
        d_sq = 0.0
        for term, cnt in tf.items():
            w = float(cnt) * _idf(term)
            d_sq += w * w
            if term in q_weights:
                dot += w * q_weights[term]
        d_norm = math.sqrt(d_sq)
        if d_norm < 1e-12:
            scores.append(0.0)
        else:
            scores.append(dot / (q_norm * d_norm))
    return scores


def _user_personalization_signals(
    user_id: int,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return (interest_topics, saved_doc_ids, positive_doc_ids, muted_topics)."""
    interest_rows = repo.get_interests(user_id)
    interest_topics = {str(r["topic"]) for r in interest_rows if r["topic"]}
    muted_topics = repo.get_muted_topics(user_id)
    interest_topics -= muted_topics

    saved_rows = repo.get_saved_docs(user_id)
    saved_ids = {str(r["id"]) for r in saved_rows}

    events = repo.get_user_events(user_id, limit=2000)
    positive_ids: set[str] = set()
    for ev in events:
        etype = ev["type"]
        if etype not in INTERACTION_EVENT_TYPES:
            continue
        if etype in {"save", "read"} or (etype == "rate" and (ev["value"] or 0) >= 4):
            positive_ids.add(str(ev["doc_id"]))

    return interest_topics, saved_ids, positive_ids, muted_topics


def retrieve_relevant_chunks(
    user_id: int,
    question: str,
    *,
    history: list[dict[str, Any]] | None = None,
    docs: list[dict[str, Any]] | None = None,
    corpus_dir: Path | None = None,
    doc_texts: dict[str, str] | None = None,
    top_k: int = 5,
    max_chunks_per_doc: int = 2,
    min_relevance: float = 0.08,
    scoped_doc_ids: set[str] | None = None,
    focus_topic: str | None = None,
) -> list[RetrievedChunk]:
    """
    Retrieve top-k personalized document chunks for *question*.

    Relevance to the current question is strictly primary: personalization boosts
    apply only after chunks pass *min_relevance* and are bounded so irrelevant
    profile-matching docs are never returned.
    """
    if not question.strip():
        return []

    library_docs = (
        docs
        if docs is not None
        else load_library_documents(
            user_id=user_id,
            corpus_dir=corpus_dir,
            doc_texts=doc_texts,
        )
    )
    if scoped_doc_ids is not None:
        library_docs = [d for d in library_docs if str(d.get("id", "")) in scoped_doc_ids]
    if not library_docs:
        return []

    retrieval_query = build_retrieval_query(question, history=history)
    if focus_topic and focus_topic.strip():
        retrieval_query = f"{retrieval_query} {retrieval_query} {focus_topic.strip()}"
    query_tokens = _tokenize_content(retrieval_query)
    if not query_tokens:
        return []

    # Optional doc-level TF-IDF signal from global recsys index (title + topics)
    global_idx = get_global_index()
    global_doc_scores: dict[str, float] = {}
    if global_idx is not None and len(global_idx.doc_ids) > 0:
        q_vec = global_idx.transform([retrieval_query])[0]
        raw_scores = global_idx.doc_matrix.dot(q_vec)
        for idx, did in enumerate(global_idx.doc_ids):
            val = float(raw_scores[idx])
            if val > 0.0:
                global_doc_scores[str(did)] = val

    # Stage 1: sparse full-text + metadata TF-IDF screening across all library docs
    doc_token_lists: list[list[str]] = []
    for d in library_docs:
        topics_str = " ".join(str(t) for t in (d.get("topics") or []))
        combined = f"{d.get('title', '')} {topics_str} {d.get('text', '')}"
        doc_token_lists.append(_tokenize_content(combined))

    doc_body_sims = _sparse_tfidf_cosine(query_tokens, doc_token_lists)
    doc_candidates: list[tuple[float, dict[str, Any]]] = []
    for d, body_sim in zip(library_docs, doc_body_sims):
        did = str(d.get("id", ""))
        g_sim = global_doc_scores.get(did, 0.0)
        # Keep base textual score bounded in [0, 1]
        base_doc_score = max(body_sim, 0.7 * body_sim + 0.3 * g_sim)
        if base_doc_score > 0.01:
            doc_candidates.append((base_doc_score, d))

    if not doc_candidates:
        return []

    doc_candidates.sort(key=lambda pair: (-pair[0], str(pair[1].get("id", ""))))
    top_docs = doc_candidates[:20]

    # Stage 2: paragraph-aware chunking over candidate docs & chunk-level scoring
    all_chunks: list[DocumentChunk] = []
    doc_score_by_id: dict[str, float] = {}
    for base_doc_score, d in top_docs:
        doc_score_by_id[str(d.get("id", ""))] = base_doc_score
        all_chunks.extend(chunk_document(d))

    if not all_chunks:
        return []

    chunk_token_lists = [
        _tokenize_content(f"{c.title} {' '.join(c.topics)} {c.text}")
        for c in all_chunks
    ]
    chunk_sims = _sparse_tfidf_cosine(query_tokens, chunk_token_lists)

    interest_topics, saved_ids, positive_ids, muted_topics = _user_personalization_signals(user_id)
    query_term_set = set(query_tokens)

    scored_chunks: list[RetrievedChunk] = []
    for chunk, c_sim in zip(all_chunks, chunk_sims):
        # Blend chunk similarity with document-level relevance while preserving chunk focus
        d_sim = doc_score_by_id.get(chunk.document_id, 0.0)
        base_rel = 0.75 * c_sim + 0.25 * d_sim

        # Also check strict lexical query coverage so unrelated docs with tiny IDF bleed drop out
        chunk_tok_set = set(_tokenize_content(f"{chunk.title} {' '.join(chunk.topics)} {chunk.text}"))
        overlap_count = len(query_term_set & chunk_tok_set)
        if overlap_count == 0 or base_rel < min_relevance:
            continue

        doc_topics = set(chunk.topics)
        if muted_topics and doc_topics and doc_topics.issubset(muted_topics):
            # Down-rank all-muted docs rather than promoting them via personalization
            final_rel = base_rel * 0.5
            if final_rel < min_relevance:
                continue
            scored_chunks.append(
                RetrievedChunk(
                    chunk=chunk,
                    base_relevance=round(base_rel, 4),
                    personalization_boost=0.0,
                    relevance=round(final_rel, 4),
                    matched_interests=[],
                )
            )
            continue

        matched_interests = sorted(doc_topics & interest_topics)
        raw_boost = 0.0
        if matched_interests:
            raw_boost += min(0.06, 0.03 * len(matched_interests))
        if chunk.document_id in saved_ids:
            raw_boost += 0.04
        elif chunk.document_id in positive_ids:
            raw_boost += 0.02

        # Scale boost by base relevance so weak matches cannot leapfrog strong matches
        bounded_boost = raw_boost * min(1.0, base_rel / 0.15)
        final_rel = base_rel + bounded_boost
        scored_chunks.append(
            RetrievedChunk(
                chunk=chunk,
                base_relevance=round(base_rel, 4),
                personalization_boost=round(bounded_boost, 4),
                relevance=round(final_rel, 4),
                matched_interests=matched_interests,
            )
        )

    scored_chunks.sort(key=lambda r: (-r.relevance, -r.base_relevance, r.chunk.chunk_id))

    selected: list[RetrievedChunk] = []
    per_doc_counts: dict[str, int] = {}
    for item in scored_chunks:
        did = item.chunk.document_id
        cnt = per_doc_counts.get(did, 0)
        if cnt >= max_chunks_per_doc:
            continue
        per_doc_counts[did] = cnt + 1
        selected.append(item)
        if len(selected) >= top_k:
            break

    return selected
