# backend/src/erudios/agent/tavily.py
"""Thin wrapper around the Tavily Search API.

Docs read: https://docs.tavily.com/documentation/api-reference/endpoint/post-search
  Endpoint  : POST https://api.tavily.com/search          (tavily.py:65)
  Auth header: Authorization: Bearer <TAVILY_API_KEY>     (tavily.py:71)
  Body params: query (str, required), max_results (int, optional, default 10)
                                                           (tavily.py:68-69)

Features (lean mode):
* Plain ``httpx`` client, no async.
* API key read from ``TAVILY_API_KEY`` env var – raises RuntimeError with a
  clear human message if missing.  The key value is *never* logged.
* On-disk JSON cache under ``data/cache/tavily/`` keyed by sha1(query).
  A cache hit makes zero HTTP calls and does not consume budget.
* Per-run call budget of **3** held in a ``Budget`` object.  The agent loop
  calls ``tools.reset_agent_budget()`` which calls ``reset_budget()`` here.
* Each outgoing query is appended to ``logs/agent_traces/tavily_queries.jsonl``
  as a single JSON line: {"ts": ..., "query": ..., "cache_hit": bool}.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
from datetime import UTC, datetime
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_CACHE_DIR = pathlib.Path("data/cache/tavily")
_QUERIES_LOG = pathlib.Path("logs/agent_traces/tavily_queries.jsonl")

_ENDPOINT = "https://api.tavily.com/search"  # tavily.py:35

_log_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Human-friendly error messages for Tavily HTTP status codes
# ---------------------------------------------------------------------------
_STATUS_MESSAGES: dict[int, str] = {
    401: "Tavily API key is invalid or expired. Check TAVILY_API_KEY in your .env file.",
    403: "Tavily API request was forbidden (HTTP 403). The API key may lack permissions.",
    429: "Tavily rate limit exceeded (HTTP 429). Wait a moment and try again.",
    432: "Tavily usage limit reached (HTTP 432). Your plan's quota has been exhausted for this period.",
    433: "Tavily query is too long or malformed (HTTP 433). Shorten the query and retry.",
}


def _friendly_error(status_code: int, body_text: str) -> str:
    """Return a clear, user-facing error message for a non-200 Tavily response.

    The API key value is never included.
    """
    if status_code in _STATUS_MESSAGES:
        return _STATUS_MESSAGES[status_code]
    return f"Tavily request failed (HTTP {status_code}): {body_text}"


def _ensure_dirs() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _QUERIES_LOG.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Budget object – one instance per agent run
# ---------------------------------------------------------------------------
class Budget:
    """Tracks the number of Tavily API calls allowed in one agent run."""

    MAX_CALLS: int = 3

    def __init__(self) -> None:
        self._remaining = self.MAX_CALLS
        self._lock = threading.Lock()

    def consume(self) -> None:
        """Consume one call slot or raise RuntimeError if exhausted."""
        with self._lock:
            if self._remaining <= 0:
                raise RuntimeError(
                    f"Tavily call budget exceeded (max {self.MAX_CALLS} calls per run)."
                )
            self._remaining -= 1

    @property
    def remaining(self) -> int:
        return self._remaining


# Process-wide budget; replaced by reset_budget() at the start of each run.
_current_budget: Budget = Budget()


def reset_budget() -> None:
    """Create a fresh Budget for the next agent run."""
    global _current_budget
    _current_budget = Budget()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _cache_path(query: str) -> pathlib.Path:
    return _CACHE_DIR / f"{_sha1(query)}.json"


def _append_query_log(query: str, *, cache_hit: bool) -> None:
    entry = json.dumps(
        {"ts": datetime.now(UTC).isoformat(), "query": query, "cache_hit": cache_hit},
        ensure_ascii=False,
    )
    try:
        with _log_lock, _QUERIES_LOG.open("a", encoding="utf-8") as f:
            f.write(entry + "\n")
    except Exception:
        pass  # non-critical


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def search(
    query: str,
    *,
    max_results: int = 10,
    _client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Search via Tavily and return up to *max_results* result dicts.

    Parameters
    ----------
    query:
        The search string sent to Tavily.
    max_results:
        Maximum number of results to return (Tavily default: 10, range 1-20).
    _client:
        Optional ``httpx.Client`` injected for testing (avoids network I/O).

    Returns
    -------
    list[dict]
        Each dict contains at minimum ``title`` and ``url``.

    Raises
    ------
    RuntimeError
        If ``TAVILY_API_KEY`` is not set, or the per-run budget is exhausted,
        or the HTTP request fails.
    """
    _ensure_dirs()

    cache_file = _cache_path(query)

    # --- Cache hit: no budget consumed, no HTTP call ---
    if cache_file.is_file():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            _append_query_log(query, cache_hit=True)
            return data.get("results", [])[:max_results]
        except Exception:
            pass  # corrupt cache – fall through to live request

    # --- Enforce budget before any I/O ---
    _current_budget.consume()

    # --- Resolve API key – clear error, never logged ---
    api_key = os.environ.get("TAVILY_API_KEY", "").strip().strip("\"'")
    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is not set in the environment. "
            "Export it before starting the agent."
        )

    # --- HTTP request ---------------------------------------------------------
    # Endpoint : POST https://api.tavily.com/search            (tavily.py:35)
    # Auth     : Authorization: Bearer <key>                   (tavily.py:71)
    # Params   : query, max_results (1–20)                     (tavily.py:68-69)
    # -------------------------------------------------------------------------
    clamped_max = max(1, min(20, max_results))
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "query": query,
        "max_results": clamped_max,
    }

    _append_query_log(query, cache_hit=False)

    try:
        if _client is not None:
            resp = _client.post(_ENDPOINT, json=payload, headers=headers, timeout=30.0)
        else:
            resp = httpx.post(_ENDPOINT, json=payload, headers=headers, timeout=30.0)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        body_text = exc.response.text[:300] if exc.response and exc.response.text else "(empty)"
        msg = _friendly_error(exc.response.status_code, body_text)
        raise RuntimeError(msg) from exc
    except Exception as exc:
        raise RuntimeError(f"Tavily request failed: {exc}") from exc

    data = resp.json()

    # Write cache (non-critical)
    try:
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    return data.get("results", [])[:max_results]
