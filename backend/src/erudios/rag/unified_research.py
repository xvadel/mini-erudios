"""Unified dynamic topic + multi-provider academic & web research orchestration (M6.3)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from erudios.agent import tavily
from erudios.corpus.schema import canonicalize_url, sha1
from erudios.db import repo
from erudios.ingest.extract import extract_html
from erudios.rag.academic_providers import (
    AcademicSourceType,
    UnifiedResearchSource,
    google_scholar_url,
    normalize_doi,
    search_arxiv,
    search_crossref,
    search_openalex,
    search_semantic_scholar,
)
from erudios.rag.dynamic_topics import extract_dynamic_topics
from erudios.rag.research_discovery import (
    MAX_DESCRIPTION_CHARS,
    MIN_EXTRACTED_WORDS,
    _default_fetch_html,
    _parse_iso_date,
    classify_source_type,
)

if TYPE_CHECKING:
    from erudios.llm.client import LLMClient

logger = logging.getLogger(__name__)

DEFAULT_PROVIDERS = ("semantic_scholar", "openalex", "crossref", "arxiv", "tavily")
MAX_QUERIES_PER_PROVIDER = 2
RESULTS_PER_PROVIDER_QUERY = 4


@dataclass(frozen=True)
class UnifiedResearchOutcome:
    ok: bool
    session_id: int | None = None
    research_question: str = ""
    main_topic: str = ""
    dynamic_topics: list[dict[str, Any]] = field(default_factory=list)
    queries: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    provider_status: dict[str, str] = field(default_factory=dict)
    scholar_url: str = ""
    error: str | None = None


@dataclass(frozen=True)
class SaveSessionSourceOutcome:
    ok: bool
    source_id: int
    saved_doc_id: str | None = None
    duplicate: bool = False
    error: str | None = None


def _norm_title_key(title: str, year: int | None) -> str:
    slug = re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()
    if not slug:
        return ""
    return f"{slug}:{year}" if year else slug


def deduplicate_sources(items: list[UnifiedResearchSource]) -> list[UnifiedResearchSource]:
    """
    Deduplicate results across academic and web providers by DOI, URL, or title+year.

    Preserves provider provenance in ``providers`` and merges richer metadata.
    """
    merged: list[UnifiedResearchSource] = []
    by_doi: dict[str, int] = {}
    by_url: dict[str, int] = {}
    by_title: dict[str, int] = {}

    for item in items:
        doi_key = normalize_doi(item.doi)
        url_key = canonicalize_url(item.url)
        t_key = _norm_title_key(item.title, item.year)

        match_idx: int | None = None
        if doi_key and doi_key in by_doi:
            match_idx = by_doi[doi_key]
        elif url_key in by_url:
            match_idx = by_url[url_key]
        elif t_key and t_key in by_title:
            match_idx = by_title[t_key]

        if match_idx is None:
            idx = len(merged)
            merged.append(item)
            if doi_key:
                by_doi[doi_key] = idx
            by_url[url_key] = idx
            if t_key:
                by_title[t_key] = idx
            continue

        existing = merged[match_idx]
        for p in item.providers:
            if p not in existing.providers:
                existing.providers.append(p)
        if not existing.abstract and item.abstract:
            existing.abstract = item.abstract
        elif len(item.abstract) > len(existing.abstract) + 40:
            existing.abstract = item.abstract
        if not existing.authors and item.authors:
            existing.authors = item.authors
        if not existing.venue and item.venue:
            existing.venue = item.venue
        if not existing.doi and doi_key:
            existing.doi = doi_key
            by_doi[doi_key] = match_idx
        if not existing.open_access_url and item.open_access_url:
            existing.open_access_url = item.open_access_url
        existing.is_open_access = existing.is_open_access or item.is_open_access
        if existing.year is None and item.year is not None:
            existing.year = item.year
        if existing.published_at is None and item.published_at is not None:
            existing.published_at = item.published_at
        if existing.citation_count is None and item.citation_count is not None:
            existing.citation_count = item.citation_count
        if existing.source_type == "unknown" and item.source_type != "unknown":
            existing.source_type = item.source_type
        if existing.peer_review_status == "unknown" and item.peer_review_status != "unknown":
            existing.peer_review_status = item.peer_review_status
        if not existing.extracted_text and item.extracted_text:
            existing.extracted_text = item.extracted_text
        for rt in item.related_topics:
            if rt not in existing.related_topics:
                existing.related_topics.append(rt)

    return merged


def rank_sources(
    sources: list[UnifiedResearchSource],
    *,
    research_question: str,
    topic_names: list[str],
) -> list[UnifiedResearchSource]:
    """Rank deduplicated sources by lexical relevance and available metadata completeness."""
    q_terms = {
        t
        for t in re.findall(r"[a-z0-9]{3,}", f"{research_question} {' '.join(topic_names)}".lower())
    }

    for src in sources:
        text_sample = f"{src.title} {src.abstract[:1200]} {src.venue}".lower()
        s_terms = set(re.findall(r"[a-z0-9]{3,}", text_sample))
        overlap = len(q_terms & s_terms) / max(1, len(q_terms))
        bonus = 0.0
        if src.abstract or src.extracted_text:
            bonus += 0.12
        if src.is_open_access:
            bonus += 0.05
        if len(src.providers) > 1:
            bonus += 0.05
        src.relevance_score = round(min(1.0, overlap * 0.78 + bonus), 4)
        if not src.related_topics:
            matched_topics = [
                t
                for t in topic_names
                if any(tok in text_sample for tok in re.findall(r"[a-z0-9]{3,}", t.lower()))
            ]
            src.related_topics = matched_topics[:4] or topic_names[:2]

    sources.sort(key=lambda s: (-s.relevance_score, -(s.year or 0), s.title.lower()))
    return sources


def _map_web_source_type(url: str, title: str, text: str) -> AcademicSourceType:
    st = classify_source_type(url, title, text)
    if st == "research_paper":
        return "preprint" if "arxiv.org" in url.lower() else "journal_article"
    if st == "official_docs":
        return "technical_docs"
    if st == "tutorial":
        return "tutorial"
    if st == "technical_article":
        return "web_article"
    return "unknown"


def _serialize_session_source(row: Any) -> dict[str, Any]:
    d = dict(row)
    for json_col, out_col in (
        ("providers_json", "providers"),
        ("authors_json", "authors"),
        ("related_topics_json", "related_topics"),
    ):
        try:
            parsed = json.loads(d.pop(json_col, "[]") or "[]")
            d[out_col] = parsed if isinstance(parsed, list) else []
        except Exception:
            d[out_col] = []
    d["is_open_access"] = bool(d.get("is_open_access"))
    return d


def run_unified_research(
    user_id: int,
    research_question: str,
    *,
    origin_doc_id: str | None = None,
    instructions: str = "",
    providers: list[str] | tuple[str, ...] | None = None,
    llm_client: LLMClient | None = None,
    s2_fn: Callable[[str, int], list[UnifiedResearchSource]] | None = None,
    openalex_fn: Callable[[str, int], list[UnifiedResearchSource]] | None = None,
    crossref_fn: Callable[[str, int], list[UnifiedResearchSource]] | None = None,
    arxiv_fn: Callable[[str, int], list[UnifiedResearchSource]] | None = None,
    tavily_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    fetch_fn: Callable[[str], bytes] | None = None,
    min_web_words: int = MIN_EXTRACTED_WORDS,
) -> UnifiedResearchOutcome:
    """
    Execute M6 end-to-end discovery:
      1. Dynamic topic extraction + comparison against user's interests.
      2. Isolated multi-provider search (Semantic Scholar, OpenAlex, Crossref, arXiv, Tavily).
      3. Cross-provider deduplication and relevance ranking.
      4. Persist session & candidate sources (never auto-saved to Library).
    """
    clean_q = research_question.strip()
    if not clean_q:
        return UnifiedResearchOutcome(ok=False, error="Research question must not be empty.")

    doc_title = ""
    doc_summary = ""
    valid_origin: str | None = None
    if origin_doc_id:
        up = repo.get_research_upload_for_doc(user_id, origin_doc_id)
        if up is not None:
            valid_origin = origin_doc_id
            doc_title = str(up["title"] or up["original_name"] or "")
            raw_a = up["analysis_json"] if "analysis_json" in up.keys() else None
            if raw_a:
                try:
                    doc_summary = str(json.loads(raw_a).get("summary") or "")
                except Exception:
                    doc_summary = ""

    topic_out = extract_dynamic_topics(
        user_id,
        clean_q,
        doc_title=doc_title,
        doc_summary=doc_summary,
        instructions=instructions,
        llm_client=llm_client,
    )
    if not topic_out.ok or topic_out.plan is None:
        return UnifiedResearchOutcome(
            ok=False,
            research_question=clean_q,
            error=topic_out.error or "Failed to analyze research question.",
        )

    plan = topic_out.plan
    dynamic_topics_dicts = [t.model_dump() for t in plan.topics]
    queries_dicts = [q.model_dump() for q in plan.queries]
    topic_names = [t.name for t in plan.topics]

    enabled = set(providers or DEFAULT_PROVIDERS)
    provider_status: dict[str, str] = {}
    collected: list[UnifiedResearchSource] = []

    academic_dispatch: list[tuple[str, Callable[[str, int], list[UnifiedResearchSource]]]] = [
        ("semantic_scholar", s2_fn or (lambda q, lim: search_semantic_scholar(q, limit=lim))),
        ("openalex", openalex_fn or (lambda q, lim: search_openalex(q, limit=lim))),
        ("crossref", crossref_fn or (lambda q, lim: search_crossref(q, limit=lim))),
        ("arxiv", arxiv_fn or (lambda q, lim: search_arxiv(q, limit=lim))),
    ]

    for prov_name, fn in academic_dispatch:
        if prov_name not in enabled:
            continue
        prov_hits = 0
        prov_err: str | None = None
        for q_item in plan.queries[:MAX_QUERIES_PER_PROVIDER]:
            try:
                res = fn(q_item.query, RESULTS_PER_PROVIDER_QUERY)
                collected.extend(res)
                prov_hits += len(res)
            except Exception as exc:
                prov_err = str(exc)[:180]
                logger.warning("Provider %s failed for query %r: %s", prov_name, q_item.query, exc)
        if prov_hits > 0:
            provider_status[prov_name] = f"ok ({prov_hits} hits)"
        elif prov_err:
            provider_status[prov_name] = f"error: {prov_err}"
        else:
            provider_status[prov_name] = "ok (0 hits)"

    if "tavily" in enabled:
        if tavily_fn is None:
            tavily.reset_budget()
        web_fn = tavily_fn or (lambda q, lim: tavily.search(q, max_results=lim))
        fetcher = fetch_fn or _default_fetch_html
        web_hits = 0
        web_err: str | None = None
        seen_web_urls: set[str] = set()

        for q_item in plan.queries[:MAX_QUERIES_PER_PROVIDER]:
            try:
                hits = web_fn(q_item.query, RESULTS_PER_PROVIDER_QUERY)
            except Exception as exc:
                web_err = str(exc)[:180]
                logger.warning("Tavily failed for query %r: %s", q_item.query, exc)
                continue
            for hit in hits or []:
                if not isinstance(hit, dict):
                    continue
                raw_url = str(hit.get("url") or "").strip()
                parsed = urlparse(raw_url)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                    continue
                canon = canonicalize_url(raw_url)
                if canon in seen_web_urls:
                    continue
                seen_web_urls.add(canon)
                title = str(hit.get("title") or parsed.hostname or canon).strip()[:240]
                snippet = str(hit.get("content") or hit.get("snippet") or "").strip()[:MAX_DESCRIPTION_CHARS]
                pub_date = _parse_iso_date(hit.get("published_date"))
                extracted_text = ""
                try:
                    raw_bytes = fetcher(canon)
                    ext = extract_html(raw_bytes, canon, min_words=min_web_words)
                    if ext is not None and ext.text.strip():
                        extracted_text = ext.text.strip()
                        if ext.title:
                            title = ext.title.strip()[:240]
                        if ext.published_at:
                            pub_date = ext.published_at.date().isoformat()
                except Exception:
                    extracted_text = ""

                year = int(pub_date[:4]) if pub_date and pub_date[:4].isdigit() else None
                collected.append(
                    UnifiedResearchSource(
                        provider="tavily",
                        providers=["tavily"],
                        title=title,
                        url=canon,
                        authors=[],
                        abstract=snippet or (extracted_text[:MAX_DESCRIPTION_CHARS] if extracted_text else ""),
                        year=year,
                        published_at=pub_date,
                        venue=parsed.hostname.removeprefix("www."),
                        doi=None,
                        open_access_url=canon,
                        is_open_access=True,
                        source_type=_map_web_source_type(canon, title, extracted_text or snippet),
                        peer_review_status="unknown",
                        citation_count=None,
                        extracted_text=extracted_text,
                    )
                )
                web_hits += 1

        if web_hits > 0:
            provider_status["tavily"] = f"ok ({web_hits} hits)"
        elif web_err:
            provider_status["tavily"] = f"error: {web_err}"
        else:
            provider_status["tavily"] = "ok (0 hits)"

    deduped = deduplicate_sources(collected)
    ranked = rank_sources(deduped, research_question=clean_q, topic_names=topic_names)

    scholar_link = google_scholar_url(clean_q)
    session_id = repo.create_research_session(
        user_id=user_id,
        origin_doc_id=valid_origin,
        research_question=clean_q,
        main_topic=plan.main_topic,
        dynamic_topics=dynamic_topics_dicts,
        queries=queries_dicts,
        provider_status=provider_status,
        scholar_url=scholar_link,
    )

    repo.insert_research_session_sources(
        session_id,
        user_id,
        [
            {
                "provider": s.provider,
                "providers": s.providers,
                "title": s.title,
                "url": s.url,
                "authors": s.authors,
                "abstract": s.abstract,
                "year": s.year,
                "published_at": s.published_at,
                "venue": s.venue,
                "doi": s.doi,
                "open_access_url": s.open_access_url,
                "is_open_access": s.is_open_access,
                "source_type": s.source_type,
                "peer_review_status": s.peer_review_status,
                "citation_count": s.citation_count,
                "related_topics": s.related_topics,
                "relevance_score": s.relevance_score,
                "extracted_text": s.extracted_text,
            }
            for s in ranked
        ],
    )

    persisted_sources = [_serialize_session_source(r) for r in repo.list_research_session_sources(user_id, session_id)]
    return UnifiedResearchOutcome(
        ok=True,
        session_id=session_id,
        research_question=clean_q,
        main_topic=plan.main_topic,
        dynamic_topics=dynamic_topics_dicts,
        queries=queries_dicts,
        sources=persisted_sources,
        provider_status=provider_status,
        scholar_url=scholar_link,
    )


def save_session_source_to_library(
    user_id: int,
    source_id: int,
    *,
    now_iso: str | None = None,
) -> SaveSessionSourceOutcome:
    """Explicitly save a discovered academic/web session source into the user's private Library."""
    row = repo.get_research_session_source(user_id, source_id)
    if row is None:
        return SaveSessionSourceOutcome(ok=False, source_id=source_id, error="Source not found.")

    if row["save_status"] == "saved" and row["saved_doc_id"]:
        return SaveSessionSourceOutcome(
            ok=True,
            source_id=source_id,
            saved_doc_id=str(row["saved_doc_id"]),
            duplicate=True,
        )

    extracted = str(row["extracted_text"] or "").strip()
    abstract = str(row["abstract"] or "").strip()
    body = extracted or abstract
    if not body:
        return SaveSessionSourceOutcome(
            ok=False,
            source_id=source_id,
            error="Cannot save source without extracted text or an academic abstract.",
        )

    canon_url = canonicalize_url(str(row["url"]))
    doc_id = sha1(f"session_src:{user_id}:{canon_url}")
    ts = now_iso or datetime.now(UTC).isoformat()

    try:
        related = json.loads(row["related_topics_json"] or "[]")
        topics = [re.sub(r"[^a-z0-9]+", "-", str(t).lower()).strip("-") for t in related if t]
        topics = [t for t in topics if t][:5]
    except Exception:
        topics = []

    pub_date = row["published_at"] or (f"{int(row['year']):04d}-01-01" if row["year"] else None)
    repo.upsert_doc(
        {
            "id": doc_id,
            "url": canon_url,
            "title": str(row["title"] or canon_url),
            "source": str(row["venue"] or row["provider"] or "Research"),
            "type": str(row["source_type"] or "article"),
            "language": "en",
            "published_at": pub_date,
            "fetched_at": ts,
            "word_count": len(body.split()),
            "topics": topics,
            "summary": abstract[:350] or body[:350],
            "text": body,
        }
    )
    repo.mark_research_session_source_saved(user_id, source_id, doc_id)
    return SaveSessionSourceOutcome(ok=True, source_id=source_id, saved_doc_id=doc_id, duplicate=False)
