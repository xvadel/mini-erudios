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

import datetime as dt
import os
from typing import Any

import httpx
import trafilatura

from ..db import repo
from ..recsys.interface import make_recommender
from .guardrails import (
    BudgetExceededError,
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
_TAVILY_ENDPOINT = "https://api.tavily.com/search"
_TAVILY_BUDGET_PER_RUN = 3  # allowed calls per agent run


def _tavily_budget_remaining() -> int:
    """Return the remaining number of Tavily API calls for this run.

    The counter is stored on the ``search_web`` function object so that it is
    reset together with the generic token budget.
    """
    if not hasattr(search_web, "_calls_used"):
        search_web._calls_used = 0
    return max(0, _TAVILY_BUDGET_PER_RUN - search_web._calls_used)


def _increment_tavily_counter() -> None:
    """Increment the internal Tavily call counter."""
    search_web._calls_used = getattr(search_web, "_calls_used", 0) + 1


def search_web(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Search the web via Tavily and return up to ``k`` results.

    The function respects the per‑run budget of ``_TAVILY_BUDGET_PER_RUN`` calls
    and records an estimated token cost for the request/response pair.
    """
    if _tavily_budget_remaining() <= 0:
        raise BudgetExceededError("Tavily search budget exhausted for this run")

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise GuardrailError("TAVILY_API_KEY not set in environment")

    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": k,
    }

    with httpx.Client(timeout=10) as client:
        response = client.post(_TAVILY_ENDPOINT, json=payload)
    response.raise_for_status()
    data = response.json()
    results = data.get("results", [])[:k]
    enforce_budget(estimate_tokens(results))
    _increment_tavily_counter()
    return results

# ---------------------------------------------------------------------------
# fetch_and_ingest – safe document ingestion
# ---------------------------------------------------------------------------

def fetch_and_ingest(url: str) -> str:
    """Fetch a URL safely, extract plain text, and store it as a document.

    Guard‑rail checks (performed in order):
    1. URL policy via :func:`validate_url`.
    2. HTTP request with a 5‑second timeout.
    3. Content‑type must be ``text/html`` or ``text/plain``.
    4. Streamed download limited to 2 MiB.
    5. ``trafilatura.extract`` extracts plain text, discarding markup.
    6. Minimum of 200 words required.
    7. Store the document via ``repo.upsert_doc``.
    """
    # 1. URL validation
    validate_url(url)

    # 2. Perform the request – streamed to enforce size cap.
    with httpx.Client(timeout=5, follow_redirects=True) as client:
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

    # 8. Store the document (deterministic ID based on URL and timestamp).
    now_iso = dt.datetime.utcnow().isoformat()
    doc_id = f"ingest:{hash(url)}:{now_iso}"
    word_count = len(extracted.split())
    repo.upsert_doc({
        "id": doc_id,
        "url": url,
        "title": "",
        "source": url,
        "type": "article",
        "language": "en",
        "published_at": None,
        "fetched_at": now_iso,
        "word_count": word_count,
        "topics": [],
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
    now: dt.datetime | None = None,
    constraints: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Recommend documents for *user_id* respecting guardrails."""
    if now is None:
        now = dt.datetime.utcnow()
    recommender = make_recommender()
    # pyrefly: ignore[unexpected-keyword]
    recs = recommender.recommend(user_id, k=k, now=now, constraints=constraints)
    enforce_budget(estimate_tokens(recs))
    return recs

# ---------------------------------------------------------------------------
# reset_agent_budget – helper for the agent loop
# ---------------------------------------------------------------------------

def reset_agent_budget() -> None:
    """Reset both token and Tavily counters for a fresh agent run."""
    reset_budget()
    if hasattr(search_web, "_calls_used"):
        search_web._calls_used = 0
