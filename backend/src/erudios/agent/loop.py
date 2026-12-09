# backend/src/erudios/agent/loop.py
"""Deterministic hand‑written agent loop for MVP Phase S3.

The loop runs up to ``MAX_STEPS`` (6) and orchestrates the three core tools:
``search_web`` → ``fetch_and_ingest`` → ``recommend``.  Each step is logged to a
JSONL trace file under ``logs/agent_traces/``.  Guardrail exceptions are caught,
recorded, and cause the loop to terminate early.

The loop is deliberately simple – the policy for which tool to call next is
hard‑coded to satisfy the MVP without additional configuration.  A more
flexible decision engine can replace ``_next_action`` later.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..corpus.schema import canonicalize_url, sha1
from ..recsys.cb import sync_tfidf_index
from .guardrails import (
    BudgetExceededError,
    ContentTooLargeError,
    ContentTooSmallError,
    ContentTypeError,
    URLPolicyError,
)
from .tools import (
    GuardrailError,
    fetch_and_ingest,
    recommend,
    reset_agent_budget,
    search_web,
)

# ---------------------------------------------------------------------------
# Configuration constants (can be tuned via env vars later)
# ---------------------------------------------------------------------------
MAX_STEPS = 6
TRACE_DIR = Path("logs/agent_traces")
TRACE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Minimal state for the loop – enough for the MVP.
# ---------------------------------------------------------------------------
class LoopState:
    def __init__(self, user_id: int, now: datetime | None = None, query: str | None = None):
        self.user_id = user_id
        self.now = now or datetime.now(UTC)
        self.query = query
        self.step = 0
        self.trace_path = TRACE_DIR / f"trace_{self.now.isoformat().replace(':', '-')}.jsonl"
        self.results: list[dict[str, Any]] = []
        self.ingested_docs: list[dict[str, Any]] = []
        self.error: str | None = None

    def log_step(self, step_type: str, content: Any, thinking: str = "", tool_calls: list[dict[str, Any]] | None = None, status: str = "DONE") -> None:
        entry = {
            "step_index": self.step,
            "source": "agent_loop",
            "type": step_type,
            "status": status,
            "content": content,
            "thinking": thinking,
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# Simple deterministic policy – the sequence of actions.
# ---------------------------------------------------------------------------
def _next_action(state: LoopState) -> str:
    """Return the name of the next tool to invoke based on the current step.

    The deterministic order satisfies the MVP requirement:
    1. Search a query.
    2. Ingest the first result URL.
    3. Recommend / rank for the user.
    Steps 4‑6 are no‑ops (placeholder for future extensions).
    """
    if state.step == 0:
        return "search"
    if state.step == 1:
        return "ingest"
    if state.step == 2:
        return "recommend"
    return "noop"

# ---------------------------------------------------------------------------
# Main loop function
# ---------------------------------------------------------------------------
def run_agent_loop(
    user_id: int,
    now: datetime | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """Execute the deterministic agent loop.

    Returns a dictionary with ``recommendations``, ``ingested_docs``, and ``trace_file``.
    If a guardrail error occurs, ``error`` is populated and ``recommendations`` may
    be empty.
    """
    # Reset global budget counters.
    reset_agent_budget()

    effective_query = (query or "").strip()
    search_term = effective_query if effective_query else "mini erudios recommendation"

    state = LoopState(user_id, now, query=effective_query)
    while state.step < MAX_STEPS:
        action = _next_action(state)
        state.step += 1
        try:
            if action == "search":
                results = search_web(search_term, k=5)
                # Record the tool call for the trace.
                tool_call = [{"tool": "search_web", "args": {"query": search_term, "k": 5}}]
                state.log_step(
                    step_type="tool_call",
                    content=results,
                    thinking=f"Search the web via Tavily for '{search_term}'",
                    tool_calls=tool_call,
                )
                # Store first URL for later ingestion.
                state.results = results
                # Continue to next step.
                continue

            if action == "ingest":
                if not state.results:
                    continue

                from urllib.parse import urlparse

                from erudios.agent.guardrails import ALLOWED_DOMAINS
                from erudios.db import repo  # local import

                fetch_attempts = 0
                for res in state.results:
                    url = res.get("url")
                    if not url:
                        continue

                    hostname = urlparse(url).hostname or ""

                    # Domain allow-list check: blocked domains must NOT abort the run
                    if not any(hostname.endswith(d) for d in ALLOWED_DOMAINS):
                        state.log_step(
                            step_type="guardrail",
                            content={"url": url, "domain": hostname, "reason": f"domain not allowed ({hostname})"},
                            thinking=f"skipped: domain not allowed ({hostname})",
                            status="SKIPPED",
                        )
                        continue

                    # At most 3 fetch attempts per run
                    if fetch_attempts >= 3:
                        break

                    fetch_attempts += 1
                    try:
                        canon_id = sha1(canonicalize_url(url))
                        existed_before = repo.get_doc(canon_id) is not None
                        doc_id = fetch_and_ingest(url)
                        if not existed_before or doc_id != canon_id:
                            try:
                                sync_tfidf_index()
                            except Exception as sync_exc:
                                state.error = f"TF-IDF synchronization failed after ingestion: {sync_exc}"
                                state.log_step(
                                    step_type="error",
                                    content={"doc_id": doc_id, "url": url, "error": str(sync_exc)},
                                    thinking=f"TF-IDF synchronization failed after ingesting {url}: {sync_exc}",
                                    status="ERROR",
                                )
                                break
                        doc_row = repo.get_doc(doc_id)
                        ing_title = (doc_row["title"] if doc_row and doc_row["title"] else "") or res.get("title") or url
                        ing_item = {
                            "id": doc_id,
                            "url": url,
                            "title": ing_title,
                        }
                        state.ingested_docs.append(ing_item)
                        tool_call = [{"tool": "fetch_and_ingest", "args": {"url": url}}]
                        state.log_step(
                            step_type="tool_call",
                            content={"doc_id": doc_id, "url": url, "title": ing_item["title"]},
                            thinking=f"Fetch result and ingest as plain-text doc: {url}",
                            tool_calls=tool_call,
                        )
                        break  # Ingested one allowed document successfully
                    except Exception as exc:
                        state.log_step(
                            step_type="guardrail",
                            content={"url": url, "domain": hostname, "error": str(exc)},
                            thinking=f"Fetch attempt failed for {url}: {exc}",
                            status="FAILED",
                        )
                        if fetch_attempts >= 3:
                            break
                        continue

                continue

            if action == "recommend":
                if effective_query:
                    import numpy as np

                    from erudios.db import repo
                    from erudios.recsys.cb import get_global_index

                    index = get_global_index()
                    recs: list[dict[str, Any]] = []
                    if index is not None and len(index.doc_ids) > 0:
                        q_vec = index.transform([effective_query])[0]
                        if np.linalg.norm(q_vec) > 1e-12:
                            scores = index.doc_matrix.dot(q_vec)
                            top_indices = np.argsort(-scores)
                            for idx in top_indices:
                                if scores[idx] > 1e-6:
                                    did = index.doc_ids[idx]
                                    d_row = repo.get_doc(did)
                                    if d_row:
                                        d_dict = dict(d_row)
                                        d_dict["score"] = float(scores[idx])
                                        recs.append(d_dict)
                                if len(recs) >= 10:
                                    break
                    if not recs:
                        recs = recommend(user_id, k=10, now=state.now)
                else:
                    recs = recommend(user_id, k=10, now=state.now)

                tool_call = [
                    {
                        "tool": "recommend",
                        "args": {"query": effective_query, "user_id": user_id, "k": 10},
                    }
                ]
                state.log_step(
                    step_type="tool_call",
                    content=recs,
                    thinking=f"Rank corpus documents against query '{search_term}'",
                    tool_calls=tool_call,
                )
                # Successful end – break out of the loop.
                return {
                    "recommendations": recs,
                    "ingested_docs": state.ingested_docs,
                    "web_results": state.results,
                    "trace_file": str(state.trace_path),
                    "error": state.error,
                }

            # No‑op steps – just log and continue.
            state.log_step(
                step_type="noop",
                content="No operation for this step",
                thinking="Placeholder step",
            )

        except (GuardrailError, BudgetExceededError, URLPolicyError, ContentTooLargeError, ContentTooSmallError, ContentTypeError, RuntimeError) as exc:
            # Record the failure and terminate.
            state.error = str(exc)
            state.log_step(
                step_type="error",
                content=str(exc),
                thinking="Guardrail or missing API key triggered – abort loop",
                status="ERROR",
            )
            break
        except Exception as exc:  # pragma: no cover – unexpected errors
            state.error = f"Unexpected error: {exc}"
            state.log_step(
                step_type="error",
                content=str(exc),
                thinking="Unexpected exception – abort loop",
                status="ERROR",
            )
            break

    # If we exit the loop without a successful recommendation, return what we have.
    return {
        "recommendations": [],
        "ingested_docs": state.ingested_docs,
        "web_results": state.results,
        "trace_file": str(state.trace_path),
        "error": state.error,
    }

