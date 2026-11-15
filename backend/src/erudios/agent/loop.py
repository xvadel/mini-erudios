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

import datetime as dt
import json
from pathlib import Path
from typing import Any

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
    def __init__(self, user_id: int, now: dt.datetime | None = None):
        self.user_id = user_id
        self.now = now or dt.datetime.utcnow()
        self.step = 0
        self.trace_path = TRACE_DIR / f"trace_{self.now.isoformat().replace(':', '-')}.jsonl"
        self.results: list[dict[str, Any]] = []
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
            "timestamp": dt.datetime.utcnow().isoformat(),
        }
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# Simple deterministic policy – the sequence of actions.
# ---------------------------------------------------------------------------
def _next_action(state: LoopState) -> str:
    """Return the name of the next tool to invoke based on the current step.

    The deterministic order satisfies the MVP requirement:
    1. Search a fixed query ("mini erudios recommendation").
    2. Ingest the first result URL.
    3. Recommend for the user.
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
def run_agent_loop(user_id: int, now: dt.datetime | None = None) -> dict[str, Any]:
    """Execute the deterministic agent loop.

    Returns a dictionary with ``recommendations`` (list) and ``trace_file`` (path).
    If a guardrail error occurs, ``error`` is populated and ``recommendations`` may
    be empty.
    """
    # Reset global budget counters.
    reset_agent_budget()

    state = LoopState(user_id, now)
    while state.step < MAX_STEPS:
        action = _next_action(state)
        state.step += 1
        try:
            if action == "search":
                query = "mini erudios recommendation"
                results = search_web(query, k=5)
                # Record the tool call for the trace.
                tool_call = [{"tool": "search_web", "args": {"query": query, "k": 5}}]
                state.log_step(
                    step_type="tool_call",
                    content=results,
                    thinking="Search the web for relevant info",
                    tool_calls=tool_call,
                )
                # Store first URL for later ingestion.
                state.results = results
                # Continue to next step.
                continue

            if action == "ingest":
                if not state.results:
                    raise GuardrailError("No search results to ingest")
                first_url = state.results[0].get("url")
                if not first_url:
                    raise GuardrailError("First search result missing URL")
                doc_id = fetch_and_ingest(first_url)
                tool_call = [{"tool": "fetch_and_ingest", "args": {"url": first_url}}]
                state.log_step(
                    step_type="tool_call",
                    content={"doc_id": doc_id},
                    thinking="Fetch the top result and ingest as a plain‑text doc",
                    tool_calls=tool_call,
                )
                continue

            if action == "recommend":
                recs = recommend(user_id, k=10, now=state.now)
                tool_call = [{"tool": "recommend", "args": {"user_id": user_id, "k": 10}}]
                state.log_step(
                    step_type="tool_call",
                    content=recs,
                    thinking="Generate final recommendations for the user",
                    tool_calls=tool_call,
                )
                # Successful end – break out of the loop.
                return {"recommendations": recs, "trace_file": str(state.trace_path)}

            # No‑op steps – just log and continue.
            state.log_step(
                step_type="noop",
                content="No operation for this step",
                thinking="Placeholder step",
            )

        except (GuardrailError, BudgetExceededError, URLPolicyError, ContentTooLargeError, ContentTooSmallError, ContentTypeError) as exc:
            # Record the failure and terminate.
            state.error = str(exc)
            state.log_step(
                step_type="error",
                content=str(exc),
                thinking="Guardrail triggered – abort loop",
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
    return {"recommendations": [], "trace_file": str(state.trace_path), "error": state.error}

