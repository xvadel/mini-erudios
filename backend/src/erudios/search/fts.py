"""SQLite FTS5 full-text search with BM25 ranking and non-FTS5 fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from erudios.db import repo

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[4] / "data" / "corpus"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FTS_RESERVED = {"and", "or", "not", "near"}


def _normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _normalize_tokens(query: str) -> list[str]:
    """Extract normalized search tokens safe for FTS5 MATCH queries."""
    tokens = _TOKEN_RE.findall(query.lower())
    seen: set[str] = set()
    cleaned: list[str] = []
    for tok in tokens:
        if tok in _FTS_RESERVED:
            continue
        if tok not in seen:
            seen.add(tok)
            cleaned.append(tok)
    return cleaned


def _build_fts_match(tokens: list[str], *, operator: str = "AND", prefix: bool = True) -> str:
    parts = [f'"{tok}"*' if prefix else f'"{tok}"' for tok in tokens]
    return f" {operator} ".join(parts)


def ensure_fts_synced(corpus_dir: Path | None = None) -> int:
    """Ensure docs_fts is populated if docs exist without FTS entries."""
    if not repo.has_fts5():
        return repo.count_docs()
    if repo.count_docs() > 0 and repo.fts_doc_count() == 0:
        cdir = corpus_dir if corpus_dir is not None else DEFAULT_CORPUS_DIR
        return repo.rebuild_fts_index(corpus_dir=cdir)
    return repo.fts_doc_count()


def _detect_matched_fields(
    tokens: list[str],
    norm_phrase: str,
    title: str,
    summary: str,
    topics: list[str],
    source: str,
    content: str,
) -> list[str]:
    matched: list[str] = []
    t_norm = _normalize_text(title)
    s_norm = _normalize_text(summary)
    tp_norm = _normalize_text(" ".join(t.replace("-", " ") + " " + t for t in topics))
    src_norm = _normalize_text(source)
    c_norm = _normalize_text(content)

    def _has_any(hay: str) -> bool:
        return bool(norm_phrase and norm_phrase in hay) or any(tok in hay for tok in tokens)

    if _has_any(t_norm):
        matched.append("title")
    if _has_any(s_norm):
        matched.append("summary")
    if _has_any(tp_norm):
        matched.append("topics")
    if _has_any(src_norm):
        matched.append("source")
    if _has_any(c_norm):
        matched.append("content")
    return matched


def _score_row(
    *,
    bm25_raw: float,
    all_terms_matched: bool,
    norm_phrase: str,
    tokens: list[str],
    title: str,
    summary: str,
    topics: list[str],
    source: str,
    content: str,
) -> float:
    """
    Compute final positive relevance score prioritizing:
    1. Exact title match
    2. Exact phrase in title
    3. Exact phrase in summary / content
    4. All query terms present (AND match)
    5. Weighted BM25 across (title, summary, topics, source, content)
    """
    score = max(0.0, -float(bm25_raw))
    if all_terms_matched:
        score += 4.0

    t_norm = _normalize_text(title)
    s_norm = _normalize_text(summary)
    c_norm = _normalize_text(content)
    tp_norm = _normalize_text(" ".join(t.replace("-", " ") + " " + t for t in topics))
    src_norm = _normalize_text(source)

    if norm_phrase:
        if t_norm == norm_phrase:
            score += 12.0
        elif norm_phrase in t_norm:
            score += 6.0
        if norm_phrase in s_norm or norm_phrase in c_norm:
            score += 3.0
        elif norm_phrase in src_norm:
            score += 1.5

    # Secondary boost if topic tags happen to match (never required for eligibility)
    if any(tok in tp_norm for tok in tokens):
        score += 0.5

    return score


def _fallback_like_search(
    tokens: list[str],
    norm_phrase: str,
    limit: int,
    user_id: int | None = None,
) -> list[tuple[dict[str, Any], float, str, list[str]]]:
    """Fallback search if SQLite build lacks FTS5."""
    conn = repo.get_conn()
    vis_sql, vis_params = repo.doc_visibility_sql("d", user_id)
    rows = conn.execute(
        f"""
        SELECT d.*, COALESCE(c.summary, '') AS summary, COALESCE(c.content, '') AS content
        FROM docs d
        LEFT JOIN doc_contents c ON c.doc_id = d.id
        WHERE {vis_sql}
        """,  # noqa: S608
        vis_params,
    ).fetchall()
    scored: list[tuple[dict[str, Any], float, str, list[str]]] = []
    for r in rows:
        d = dict(r)
        try:
            topics = json.loads(d.get("topics") or "[]")
        except Exception:
            topics = []
        d["topics"] = topics if isinstance(topics, list) else []
        hay = _normalize_text(
            f"{d.get('title', '')} {d.get('summary', '')} {' '.join(d['topics'])} "
            f"{d.get('source', '')} {d.get('content', '')}"
        )
        hits = sum(1 for tok in tokens if tok in hay)
        if hits == 0:
            continue
        all_matched = hits == len(tokens)
        sc = _score_row(
            bm25_raw=-float(hits),
            all_terms_matched=all_matched,
            norm_phrase=norm_phrase,
            tokens=tokens,
            title=str(d.get("title", "")),
            summary=str(d.get("summary", "")),
            topics=d["topics"],
            source=str(d.get("source", "")),
            content=str(d.get("content", "")),
        )
        matched = _detect_matched_fields(
            tokens,
            norm_phrase,
            str(d.get("title", "")),
            str(d.get("summary", "")),
            d["topics"],
            str(d.get("source", "")),
            str(d.get("content", "")),
        )
        snippet = str(d.get("summary") or d.get("content", "")[:220]).strip()
        scored.append((d, sc, snippet, matched))

    scored.sort(key=lambda item: (-item[1], str(item[0].get("id", ""))))
    return scored[:limit]


def search_library(
    query: str,
    *,
    constraints: list[Any] | None = None,
    limit: int = 30,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    """
    Full-text search across stored library documents without taxonomy dependency.

    Searches document title, summary, topic tags, source, and full content using
    SQLite FTS5 BM25 (or fallback when FTS5 is unavailable).
    """
    tokens = _normalize_tokens(query)
    if not tokens:
        return []
    norm_phrase = " ".join(tokens)

    ensure_fts_synced()

    raw_candidates: list[tuple[dict[str, Any], float, str, list[str]]] = []

    if not repo.has_fts5():
        raw_candidates = _fallback_like_search(
            tokens,
            norm_phrase,
            limit=max(limit * 3, 60),
            user_id=user_id,
        )
    else:
        conn = repo.get_conn()
        seen_ids: set[str] = set()
        fetch_limit = max(limit * 4, 80)

        queries_to_run: list[tuple[str, bool]] = [(_build_fts_match(tokens, operator="AND"), True)]
        if len(tokens) > 1:
            queries_to_run.append((_build_fts_match(tokens, operator="OR"), False))

        for match_expr, is_and_query in queries_to_run:
            if len(raw_candidates) >= fetch_limit:
                break
            vis_sql, vis_params = repo.doc_visibility_sql("d", user_id)
            sql = f"""
                SELECT d.*,
                       COALESCE(c.summary, '') AS summary,
                       COALESCE(c.content, '') AS content,
                       bm25(docs_fts, 10.0, 5.0, 4.0, 3.0, 1.0) AS bm25_score,
                       snippet(docs_fts, 5, '', '', '...', 28) AS fts_snippet
                FROM docs_fts
                JOIN docs d ON d.id = docs_fts.doc_id
                LEFT JOIN doc_contents c ON c.doc_id = d.id
                WHERE docs_fts MATCH ? AND {vis_sql}
                ORDER BY bm25_score ASC, d.id ASC
                LIMIT ?
            """  # noqa: S608
            rows = conn.execute(sql, (match_expr, *vis_params, fetch_limit)).fetchall()
            for r in rows:
                did = str(r["id"])
                if did in seen_ids:
                    continue
                seen_ids.add(did)
                d = dict(r)
                try:
                    topics = json.loads(d.get("topics") or "[]")
                except Exception:
                    topics = []
                d["topics"] = topics if isinstance(topics, list) else []

                sc = _score_row(
                    bm25_raw=float(r["bm25_score"]),
                    all_terms_matched=is_and_query,
                    norm_phrase=norm_phrase,
                    tokens=tokens,
                    title=str(d.get("title", "")),
                    summary=str(d.get("summary", "")),
                    topics=d["topics"],
                    source=str(d.get("source", "")),
                    content=str(d.get("content", "")),
                )
                matched = _detect_matched_fields(
                    tokens,
                    norm_phrase,
                    str(d.get("title", "")),
                    str(d.get("summary", "")),
                    d["topics"],
                    str(d.get("source", "")),
                    str(d.get("content", "")),
                )
                snippet = str(r["fts_snippet"] or d.get("summary") or "").strip()
                raw_candidates.append((d, sc, snippet, matched))

        raw_candidates.sort(key=lambda item: (-item[1], str(item[0].get("id", ""))))

    results: list[dict[str, Any]] = []
    for d, score, snippet, matched_fields in raw_candidates:
        if constraints and not all(c(d) for c in constraints):
            continue
        d.pop("content", None)
        d["shelf"] = "search"
        d["search_score"] = f"{score:.2f}"
        d["snippet"] = snippet
        d["matched_fields"] = matched_fields
        fields_label = ", ".join(matched_fields) if matched_fields else "full text"
        d["explanation"] = {
            "shelf": "search",
            "text": f"Matched '{query}' in {fields_label} (BM25 score {score:.2f}).",
        }
        results.append(d)
        if len(results) >= limit:
            break

    return results
