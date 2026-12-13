"""Academic search provider adapters (Semantic Scholar, OpenAlex, Crossref, arXiv) (M6.2)."""

from __future__ import annotations

import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote_plus

import httpx

from erudios.corpus.schema import canonicalize_url

logger = logging.getLogger(__name__)

PROVIDER_TIMEOUT_SEC = 6.0
MAX_PROVIDER_RETRIES = 1
USER_AGENT = "mini-erudios/1.0 (academic-research-assistant; mailto:research@example.com)"

AcademicSourceType = Literal[
    "journal_article",
    "conference_paper",
    "preprint",
    "book_chapter",
    "technical_docs",
    "web_article",
    "tutorial",
    "unknown",
]
PeerReviewStatus = Literal["verified_peer_reviewed", "preprint", "unknown"]


@dataclass
class UnifiedResearchSource:
    """Normalized internal representation for academic and web research results."""

    provider: str
    providers: list[str]
    title: str
    url: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    year: int | None = None
    published_at: str | None = None
    venue: str = ""
    doi: str | None = None
    open_access_url: str | None = None
    is_open_access: bool = False
    source_type: AcademicSourceType = "unknown"
    peer_review_status: PeerReviewStatus = "unknown"
    citation_count: int | None = None
    related_topics: list[str] = field(default_factory=list)
    relevance_score: float = 0.0
    extracted_text: str = ""


def normalize_doi(raw: Any) -> str | None:
    """Normalize a DOI string or doi.org URL to lowercase bare DOI."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned or "/" not in cleaned:
        return None
    return cleaned.lower()


def google_scholar_url(query: str) -> str:
    """Return a direct Google Scholar search URL (never scrapes Google Scholar)."""
    return f"https://scholar.google.com/scholar?q={quote_plus(query.strip())}"


def _get_json_with_retry(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    req_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    owns_client = client is None
    http = client if client is not None else httpx.Client(timeout=PROVIDER_TIMEOUT_SEC, follow_redirects=True)
    try:
        for attempt in range(MAX_PROVIDER_RETRIES + 1):
            resp = http.get(url, params=params, headers=req_headers)
            if resp.status_code in (429, 503) and attempt < MAX_PROVIDER_RETRIES:
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object from academic API.")
            return data
        raise RuntimeError("Provider retry budget exhausted.")
    finally:
        if owns_client:
            http.close()


def _get_text_with_retry(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> str:
    req_headers = {"User-Agent": USER_AGENT}
    owns_client = client is None
    http = client if client is not None else httpx.Client(timeout=PROVIDER_TIMEOUT_SEC, follow_redirects=True)
    try:
        for attempt in range(MAX_PROVIDER_RETRIES + 1):
            resp = http.get(url, params=params, headers=req_headers)
            if resp.status_code in (429, 503) and attempt < MAX_PROVIDER_RETRIES:
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.text
        raise RuntimeError("Provider retry budget exhausted.")
    finally:
        if owns_client:
            http.close()


def _safe_year(raw: Any) -> int | None:
    try:
        y = int(raw)
        return y if 1800 <= y <= 2100 else None
    except (TypeError, ValueError):
        return None


def _safe_int(raw: Any) -> int | None:
    try:
        v = int(raw)
        return v if v >= 0 else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# A. Semantic Scholar
# ---------------------------------------------------------------------------


def search_semantic_scholar(
    query: str,
    *,
    limit: int = 5,
    client: httpx.Client | None = None,
) -> list[UnifiedResearchSource]:
    """Search Semantic Scholar Graph API for papers and metadata."""
    clean_q = query.strip()
    if not clean_q:
        return []
    headers: dict[str, str] = {}
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    if api_key:
        headers["x-api-key"] = api_key

    data = _get_json_with_retry(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={
            "query": clean_q,
            "limit": max(1, min(limit, 10)),
            "fields": "title,authors,abstract,year,venue,publicationDate,externalIds,url,openAccessPdf,isOpenAccess,citationCount,publicationTypes",
        },
        headers=headers,
        client=client,
    )

    results: list[UnifiedResearchSource] = []
    for item in data.get("data") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        raw_url = str(item.get("url") or "").strip()
        ext_ids = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
        doi = normalize_doi(ext_ids.get("DOI"))
        if not raw_url and doi:
            raw_url = f"https://doi.org/{doi}"
        if not title or not raw_url:
            continue

        oa_pdf = item.get("openAccessPdf") if isinstance(item.get("openAccessPdf"), dict) else {}
        oa_url = str(oa_pdf.get("url") or "").strip() or None
        pub_types = [str(pt).lower() for pt in (item.get("publicationTypes") or [])]
        venue = str(item.get("venue") or "").strip()

        source_type: AcademicSourceType = "unknown"
        peer_status: PeerReviewStatus = "unknown"
        if "arxiv" in raw_url.lower() or ext_ids.get("ArXiv"):
            source_type = "preprint"
            peer_status = "preprint"
        elif "conference" in pub_types:
            source_type = "conference_paper"
        elif "journalarticle" in pub_types:
            source_type = "journal_article"
        elif "booksection" in pub_types or "book" in pub_types:
            source_type = "book_chapter"

        pub_date = str(item.get("publicationDate") or "").strip() or None
        year = _safe_year(item.get("year")) or (_safe_year(pub_date[:4]) if pub_date else None)
        authors = [
            str(a.get("name")).strip()
            for a in (item.get("authors") or [])
            if isinstance(a, dict) and a.get("name")
        ][:8]

        results.append(
            UnifiedResearchSource(
                provider="semantic_scholar",
                providers=["semantic_scholar"],
                title=title[:240],
                url=canonicalize_url(raw_url),
                authors=authors,
                abstract=str(item.get("abstract") or "").strip()[:2500],
                year=year,
                published_at=pub_date[:10] if pub_date else None,
                venue=venue[:160],
                doi=doi,
                open_access_url=canonicalize_url(oa_url) if oa_url else None,
                is_open_access=bool(item.get("isOpenAccess") or oa_url),
                source_type=source_type,
                peer_review_status=peer_status,
                citation_count=_safe_int(item.get("citationCount")),
            )
        )
    return results


# ---------------------------------------------------------------------------
# B. OpenAlex
# ---------------------------------------------------------------------------


def _reconstruct_openalex_abstract(inv_index: Any) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int):
                positions.append((pos, str(word)))
    if not positions:
        return ""
    positions.sort(key=lambda pair: pair[0])
    return " ".join(w for _, w in positions)[:2500]


def search_openalex(
    query: str,
    *,
    limit: int = 5,
    client: httpx.Client | None = None,
) -> list[UnifiedResearchSource]:
    """Search OpenAlex Works API for scholarly works and open-access locations."""
    clean_q = query.strip()
    if not clean_q:
        return []
    params: dict[str, Any] = {
        "search": clean_q,
        "per-page": max(1, min(limit, 10)),
    }
    mailto = os.getenv("OPENALEX_MAILTO", "").strip()
    if mailto:
        params["mailto"] = mailto

    data = _get_json_with_retry("https://api.openalex.org/works", params=params, client=client)

    results: list[UnifiedResearchSource] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("display_name") or item.get("title") or "").strip()
        doi = normalize_doi(item.get("doi"))
        primary_loc = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
        landing = str(primary_loc.get("landing_page_url") or "").strip()
        raw_url = landing or (f"https://doi.org/{doi}" if doi else str(item.get("id") or "").strip())
        if not title or not raw_url:
            continue

        oa = item.get("open_access") if isinstance(item.get("open_access"), dict) else {}
        oa_url = str(oa.get("oa_url") or primary_loc.get("pdf_url") or "").strip() or None

        src_obj = primary_loc.get("source") if isinstance(primary_loc.get("source"), dict) else {}
        venue = str(src_obj.get("display_name") or "").strip()
        wtype = str(item.get("type") or "").lower()
        source_type: AcademicSourceType = "unknown"
        peer_status: PeerReviewStatus = "unknown"
        if wtype == "preprint" or "arxiv" in raw_url.lower():
            source_type = "preprint"
            peer_status = "preprint"
        elif wtype in ("article", "journal-article"):
            source_type = "journal_article"
        elif wtype in ("proceedings-article", "conference-paper"):
            source_type = "conference_paper"
        elif wtype in ("book-chapter", "book"):
            source_type = "book_chapter"

        authors: list[str] = []
        for auth in (item.get("authorships") or [])[:8]:
            if isinstance(auth, dict):
                author_obj = auth.get("author") if isinstance(auth.get("author"), dict) else {}
                name = str(author_obj.get("display_name") or "").strip()
                if name:
                    authors.append(name)

        pub_date = str(item.get("publication_date") or "").strip() or None
        year = _safe_year(item.get("publication_year")) or (_safe_year(pub_date[:4]) if pub_date else None)
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))

        results.append(
            UnifiedResearchSource(
                provider="openalex",
                providers=["openalex"],
                title=title[:240],
                url=canonicalize_url(raw_url),
                authors=authors,
                abstract=abstract,
                year=year,
                published_at=pub_date[:10] if pub_date else None,
                venue=venue[:160],
                doi=doi,
                open_access_url=canonicalize_url(oa_url) if oa_url else None,
                is_open_access=bool(oa.get("is_oa") or oa_url),
                source_type=source_type,
                peer_review_status=peer_status,
                citation_count=_safe_int(item.get("cited_by_count")),
            )
        )
    return results


# ---------------------------------------------------------------------------
# C. Crossref
# ---------------------------------------------------------------------------


def _extract_crossref_date(item: dict[str, Any]) -> tuple[int | None, str | None]:
    for key in ("published-print", "published-online", "issued", "created"):
        part = item.get(key)
        if not isinstance(part, dict):
            continue
        date_parts = part.get("date-parts")
        if isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list):
            nums = date_parts[0]
            year = _safe_year(nums[0]) if len(nums) >= 1 else None
            if year and len(nums) >= 3:
                return year, f"{year:04d}-{int(nums[1]):02d}-{int(nums[2]):02d}"
            if year and len(nums) == 2:
                return year, f"{year:04d}-{int(nums[1]):02d}-01"
            if year:
                return year, None
    return None, None


def search_crossref(
    query: str,
    *,
    limit: int = 5,
    client: httpx.Client | None = None,
) -> list[UnifiedResearchSource]:
    """Search Crossref Works API for DOI metadata, publishers, and dates."""
    clean_q = query.strip()
    if not clean_q:
        return []
    params: dict[str, Any] = {
        "query": clean_q,
        "rows": max(1, min(limit, 10)),
    }
    mailto = os.getenv("CROSSREF_MAILTO", "").strip()
    if mailto:
        params["mailto"] = mailto

    data = _get_json_with_retry("https://api.crossref.org/works", params=params, client=client)
    msg = data.get("message") if isinstance(data.get("message"), dict) else {}

    results: list[UnifiedResearchSource] = []
    for item in msg.get("items") or []:
        if not isinstance(item, dict):
            continue
        titles = item.get("title")
        title = str(titles[0]).strip() if isinstance(titles, list) and titles else ""
        doi = normalize_doi(item.get("DOI"))
        raw_url = str(item.get("URL") or "").strip() or (f"https://doi.org/{doi}" if doi else "")
        if not title or not raw_url:
            continue

        ctype = str(item.get("type") or "").lower()
        source_type: AcademicSourceType = "unknown"
        peer_status: PeerReviewStatus = "unknown"
        if ctype == "posted-content":
            source_type = "preprint"
            peer_status = "preprint"
        elif ctype == "journal-article":
            source_type = "journal_article"
        elif ctype == "proceedings-article":
            source_type = "conference_paper"
        elif ctype in ("book-chapter", "book"):
            source_type = "book_chapter"

        venues = item.get("container-title")
        venue = str(venues[0]).strip() if isinstance(venues, list) and venues else str(item.get("publisher") or "").strip()

        authors: list[str] = []
        for a in (item.get("author") or [])[:8]:
            if isinstance(a, dict):
                full = f"{a.get('given', '')} {a.get('family', '')}".strip()
                if full:
                    authors.append(full)

        raw_abs = str(item.get("abstract") or "")
        clean_abs = re.sub(r"<[^>]+>", " ", raw_abs)
        clean_abs = re.sub(r"\s+", " ", clean_abs).strip()[:2500]
        year, pub_date = _extract_crossref_date(item)

        results.append(
            UnifiedResearchSource(
                provider="crossref",
                providers=["crossref"],
                title=title[:240],
                url=canonicalize_url(raw_url),
                authors=authors,
                abstract=clean_abs,
                year=year,
                published_at=pub_date,
                venue=venue[:160],
                doi=doi,
                open_access_url=None,
                is_open_access=False,
                source_type=source_type,
                peer_review_status=peer_status,
                citation_count=_safe_int(item.get("is-referenced-by-count")),
            )
        )
    return results


# ---------------------------------------------------------------------------
# D. arXiv (Atom XML)
# ---------------------------------------------------------------------------

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def search_arxiv(
    query: str,
    *,
    limit: int = 5,
    client: httpx.Client | None = None,
) -> list[UnifiedResearchSource]:
    """Search arXiv Atom API; always classifies entries as preprints unless verified."""
    clean_q = query.strip()
    if not clean_q:
        return []

    xml_text = _get_text_with_retry(
        "https://export.arxiv.org/api/query",
        params={
            "search_query": f"all:{clean_q}",
            "start": 0,
            "max_results": max(1, min(limit, 10)),
        },
        client=client,
    )
    root = ET.fromstring(xml_text)

    results: list[UnifiedResearchSource] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", _ATOM_NS)).strip()
        raw_url = entry.findtext("atom:id", "", _ATOM_NS).strip()
        if not title or not raw_url:
            continue

        abstract = re.sub(r"\s+", " ", entry.findtext("atom:summary", "", _ATOM_NS)).strip()[:2500]
        published = entry.findtext("atom:published", "", _ATOM_NS).strip()
        pub_date = published[:10] if len(published) >= 10 else None
        year = _safe_year(pub_date[:4]) if pub_date else None

        authors = [
            re.sub(r"\s+", " ", a.findtext("atom:name", "", _ATOM_NS)).strip()
            for a in entry.findall("atom:author", _ATOM_NS)[:8]
        ]
        authors = [a for a in authors if a]

        doi = normalize_doi(entry.findtext("arxiv:doi", "", _ATOM_NS))
        pdf_url = None
        for link in entry.findall("atom:link", _ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break

        results.append(
            UnifiedResearchSource(
                provider="arxiv",
                providers=["arxiv"],
                title=title[:240],
                url=canonicalize_url(raw_url),
                authors=authors,
                abstract=abstract,
                year=year,
                published_at=pub_date,
                venue="arXiv",
                doi=doi,
                open_access_url=canonicalize_url(pdf_url) if pdf_url else canonicalize_url(raw_url),
                is_open_access=True,
                source_type="preprint",
                peer_review_status="preprint",
                citation_count=None,
            )
        )
    return results
