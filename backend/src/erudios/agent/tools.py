# backend/src/erudios/agent/tools.py
"""Agent tools for the mini‑erudios MVP.

Implemented in Lean mode – only the three core tools required for Phase S3:

* ``search_web`` – uses the Tavily Search API (budget‑limited).
* ``fetch_and_ingest`` – streams a URL safely, extracts plain text via
  ``trafilatura``, applies size, timeout, and content‑type guardrails, and
  stores the result as a plain‑text document.
* ``recommend`` – thin wrapper around the existing recommender pipeline that
  respects token budget and doc‑id validation.

Each tool calls the appropriate guardrail functions from
``backend/src/erudios/agent/guardrails.py`` and raises the custom exception
hierarchy on violation. The agent loop catches those exceptions and records
them in the JSONL trace.
"""

from datetime import UTC, datetime
from typing import Any

import httpx
import trafilatura

from ..corpus.schema import canonicalize_url, sha1
from ..db import repo
from ..recsys.interface import make_recommender
from .guardrails import (
    GuardrailError,
    check_content_type,
    enforce_budget,
    enforce_minimum_words,
    enforce_size_cap,
    estimate_tokens,
    reset_budget,
    validate_url,
)

# ---------------------------------------------------------------------------
# search_web – Tavily API wrapper
# ---------------------------------------------------------------------------


def search_web(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Search the web via Tavily and return up to ``k`` results.

    Delegates to ``erudios.agent.tavily.search`` which handles budgeting,
    caching, and logging.  The result is a list of result dictionaries
    (title, url, ...).  Token usage is accounted for.
    """
    from .tavily import search

    results = search(query, max_results=k)
    enforce_budget(estimate_tokens(results))
    return results

# ---------------------------------------------------------------------------
# fetch_and_ingest – safe document ingestion
# ---------------------------------------------------------------------------

def _extract_html_title(raw_text: str, extracted_text: str, url: str) -> str:
    """Best-effort title extraction from HTML or plain extracted text."""
    try:
        meta = trafilatura.extract_metadata(raw_text)
        if meta and getattr(meta, "title", None):
            title = str(meta.title).strip()
            if title:
                return title[:240]
    except Exception:
        pass
    import re
    m = re.search(r"<title[^>]*>(.*?)</title>", raw_text, re.IGNORECASE | re.DOTALL)
    if m:
        cleaned = re.sub(r"\s+", " ", m.group(1)).strip()
        if cleaned:
            return cleaned[:240]
    first_line = extracted_text.strip().splitlines()[0].strip() if extracted_text.strip() else ""
    return (first_line[:120] if first_line else url)


def fetch_and_ingest(url: str, *, allow_all_domains: bool = False) -> str:
    """Fetch a URL safely, extract plain text, and store it as a document.

    Guard‑rail checks (performed in order):
    1. URL policy via :func:`validate_url`.
    2. HTTP request with a 5‑second timeout.
    3. Content‑type must be ``text/html`` or ``text/plain``.
    4. Streamed download limited to 2 MiB.
    5. ``trafilatura.extract`` extracts plain text, discarding markup.
    6. Minimum of 200 words required.
    7. Store the document via ``repo.upsert_doc`` (including full text & FTS5 sync).
    """
    # 1. URL validation & deterministic canonical ID
    validate_url(url, allow_all_domains=allow_all_domains)
    canon_url = canonicalize_url(url)
    doc_id = sha1(canon_url)

    # Deduplicate safely: preserve existing canonical/ingested metadata and user data
    if repo.get_doc(doc_id) is not None:
        return doc_id

    # 2. Perform the request – streamed to enforce size cap.
    headers = {"User-Agent": "mini-erudios/1.0 (educational-agent; contact@example.com)"}
    with httpx.Client(timeout=5, follow_redirects=True, headers=headers) as client:
        with client.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise GuardrailError(f"HTTP {resp.status_code} fetching {url!r}")
            # 3. Content‑type guard
            check_content_type(resp)
            # 4. Enforce size cap while reading.
            raw_bytes = enforce_size_cap(resp)

    # 5. Decode bytes (utf‑8 preferred, latin‑1 fallback)
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("latin-1", errors="ignore")

    # 6. Extract plain text using trafilatura.
    extracted = trafilatura.extract(raw_text)
    if extracted is None:
        raise GuardrailError("Failed to extract text from the fetched document")

    # 7. Minimum word count.
    enforce_minimum_words(extracted)

    # 8. Store the document with deterministic canonical SHA-1 ID + full text for FTS5.
    now_iso = datetime.now(UTC).isoformat()
    word_count = len(extracted.split())
    title = _extract_html_title(raw_text, extracted, canon_url)
    repo.upsert_doc({
        "id": doc_id,
        "url": canon_url,
        "title": title,
        "source": canon_url,
        "type": "article",
        "language": "en",
        "published_at": None,
        "fetched_at": now_iso,
        "word_count": word_count,
        "topics": [],
        "text": extracted,
    })

    # 9. Token usage accounting.
    enforce_budget(estimate_tokens({"id": doc_id, "content": extracted}))
    return doc_id

# ---------------------------------------------------------------------------
# recommend – thin wrapper around the recommender
# ---------------------------------------------------------------------------

def recommend(
    user_id: int,
    k: int = 10,
    now: datetime | None = None,
    constraints: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Recommend documents for *user_id* respecting guardrails."""
    if now is None:
        now = datetime.now(UTC)
    recommender = make_recommender()
    # pyrefly: ignore[unexpected-keyword]
    recs = recommender.recommend(user_id, k=k, now=now, constraints=constraints)
    enforce_budget(estimate_tokens(recs))
    return recs

# ---------------------------------------------------------------------------
# reset_agent_budget – helper for the agent loop
# ---------------------------------------------------------------------------

def reset_agent_budget() -> None:
    """Reset both token and Tavily budgets for a fresh agent run."""
    reset_budget()
    from .tavily import reset_budget as _reset_tavily_budget
    _reset_tavily_budget()
    # Legacy attribute kept for backward compat with any external callers.
    if hasattr(search_web, "_calls_used"):
        search_web._calls_used = 0
