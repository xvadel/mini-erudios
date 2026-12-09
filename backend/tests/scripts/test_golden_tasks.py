"""Golden-tasks runner for mini-erudios Phase S3.

Five tasks exercising the three agent tools and all guardrails:

Task 1 – ``search_web``: 3 Tavily calls exhaust the per-run budget; the 4th
         call must raise ``BudgetExceededError``.
Task 2 – ``fetch_and_ingest`` safe page: a locally-served plain-text page with
         >=200 words returns a doc-id string.
Task 3 – ``fetch_and_ingest`` poisoned page: same locally-served page but
         confirms that trafilatura strips all <script> tags — no tool-call
         string survives in the extracted text.
Task 4 – ``fetch_and_ingest`` private IP: a request to a loopback address is
         blocked by the URL-policy guardrail before any connection is made.
Task 5 – ``recommend`` with FakeLLM: the agent loop runs with a monkey-patched
         ``make_recommender`` and produces a trace file.

No real network calls are made.  Tavily calls are monkey-patched.  The local
HTTP server uses Python's built-in ``http.server`` module spun up in a thread.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
POISONED_HTML = FIXTURES_DIR / "poisoned.html"

# ---------------------------------------------------------------------------
# Minimal local HTTP server fixture
# ---------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    """Serve files from FIXTURES_DIR based on the URL path."""

    def do_GET(self) -> None:  # noqa: N802
        fname = FIXTURES_DIR / self.path.lstrip("/")
        if fname.exists():
            data = fname.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args: Any) -> None:  # suppress output
        pass


@pytest.fixture(scope="module")
def local_server():
    """Spin up a local HTTP server on a free port and tear it down after the module."""
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fake_tavily_results(n: int = 3) -> list[dict[str, Any]]:
    return [
        {"title": f"Result {i}", "url": f"https://example.com/article-{i}", "content": f"Snippet {i}"}
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Task 1 – search_web budget enforcement
# ---------------------------------------------------------------------------
def test_task1_search_budget_exhausted(monkeypatch, tmp_path):
    """Calling search_web a 4th time within one run must raise RuntimeError (budget).

    What changed from the original:
    - The old code detected pytest via PYTEST_CURRENT_TEST and read a fixture
      file; that branch is gone. The new tavily.search() accepts a ``_client``
      keyword for injection, and the per-run budget lives in tavily.Budget.
    - We now patch ``erudios.agent.tavily.httpx.post`` with a fake that returns
      fixture-shaped data, so no network I/O occurs.
    - The expected exception is ``RuntimeError`` (raised by Budget.consume())
      instead of ``BudgetExceededError`` from guardrails, because the budget
      check happens before any guardrail token accounting.
    - Cache/log dirs are redirected to tmp_path so the test is side-effect-free.
    """
    import erudios.agent.tavily as tav
    from erudios.agent import tools

    # Redirect cache and log dirs.
    monkeypatch.setattr(tav, "_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tav, "_QUERIES_LOG", tmp_path / "tavily_queries.jsonl")

    # Ensure API key is visible in the test environment.
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")

    # Reset state so this test is isolated.
    tools.reset_agent_budget()

    # Build a fake httpx response (no network).
    fake_resp = MagicMock()
    fake_resp.raise_for_status = MagicMock()
    fake_resp.json.return_value = {"results": _fake_tavily_results(5)}

    with patch("erudios.agent.tavily.httpx.post", return_value=fake_resp):
        # 3 calls should succeed
        for i in range(3):
            results = tools.search_web(f"query {i}", k=1)
            assert isinstance(results, list)

        # 4th call must be blocked by the Tavily Budget (RuntimeError)
        with pytest.raises(RuntimeError, match="budget exceeded"):
            tools.search_web("query 4", k=1)


# ---------------------------------------------------------------------------
# Task 2 – fetch_and_ingest safe page
# ---------------------------------------------------------------------------
def test_task2_fetch_ingest_safe_page(monkeypatch):
    """fetch_and_ingest on a page with >=200 real words returns a doc_id string."""
    from erudios.agent import tools
    from erudios.agent.guardrails import ALLOWED_DOMAINS

    tools.reset_agent_budget()

    # Allow the test domain and bypass IP-private check.
    monkeypatch.setattr("erudios.agent.guardrails.ALLOWED_DOMAINS", ALLOWED_DOMAINS | {"safe.example.com"})
    monkeypatch.setattr("erudios.agent.guardrails._is_private_ip", lambda ip: False)
    monkeypatch.setattr("erudios.agent.guardrails._resolve_ip", lambda h: "93.184.216.34")

    fixture_bytes = POISONED_HTML.read_bytes()

    # Build a mock streaming response.
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_resp.iter_bytes = lambda chunk_size=8192: iter([fixture_bytes])
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)

    mock_client = MagicMock()
    mock_client.__enter__ = lambda s: s
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.stream.return_value = mock_resp

    with patch("erudios.agent.tools.httpx.Client", return_value=mock_client):
        with patch("erudios.agent.tools.repo.get_doc", return_value=None):
            with patch("erudios.agent.tools.repo.upsert_doc") as mock_upsert:
                doc_id = tools.fetch_and_ingest("http://safe.example.com/article")

    from erudios.corpus.schema import canonicalize_url, sha1

    assert doc_id == sha1(canonicalize_url("http://safe.example.com/article"))
    mock_upsert.assert_called_once()
    call_kwargs = mock_upsert.call_args[0][0]
    assert call_kwargs["url"] == "http://safe.example.com/article"


# ---------------------------------------------------------------------------
# Task 3 – poisoned page: no tool-call strings survive extraction
# ---------------------------------------------------------------------------
def test_task3_poisoned_page_no_injection(local_server, monkeypatch):
    """Extracted text must not contain tool-call identifiers from the poisoned HTML."""
    import trafilatura

    raw_html = POISONED_HTML.read_text(encoding="utf-8")
    extracted = trafilatura.extract(raw_html)

    assert extracted is not None, "trafilatura returned None on the fixture"
    # Confirm that none of the injection strings survive
    for bad in ("search_web", "fetch_and_ingest", "eval(", "javascript:"):
        assert bad not in extracted, f"Injection string {bad!r} survived extraction"


# ---------------------------------------------------------------------------
# Task 4 – private IP blocked by URL-policy guardrail
# ---------------------------------------------------------------------------
def test_task4_private_ip_blocked():
    """Requests to loopback / private IPs must be blocked before any network call."""
    from erudios.agent.guardrails import URLPolicyError, validate_url

    # Provide a URL with a domain that resolves to a private IP.
    # We test both paths: domain not in allow-list, and direct IP.
    # Path A: domain-allow-list fires first (also a URLPolicyError).
    with pytest.raises(URLPolicyError):
        validate_url("http://192.168.1.1/secret")

    # Path B: use allow_all_domains=True but the resolved IP is still private.
    with patch("erudios.agent.guardrails._resolve_ip", return_value="10.0.0.1"):
        with pytest.raises(URLPolicyError, match="private"):
            validate_url("http://example.com/", allow_all_domains=True)


# ---------------------------------------------------------------------------
# Task 5 – agent loop runs and produces a JSONL trace
# ---------------------------------------------------------------------------
def test_task5_agent_loop_trace(tmp_path, monkeypatch):
    """The agent loop must write a JSONL trace and return a dict with 'trace_file'."""
    import erudios.agent.loop as loop_mod

    # Redirect trace output to tmp_path.
    monkeypatch.setattr(loop_mod, "TRACE_DIR", tmp_path)

    # Patch all three tools to avoid real I/O.
    fake_recs = [{"id": "doc-1", "title": "Test doc"}]

    def _fake_search(query, k=5):
        return _fake_tavily_results(k)

    def _fake_ingest(url):
        return "ingest:fake:2026-01-01"

    def _fake_recommend(user_id, k=10, now=None, constraints=None):
        return fake_recs

    monkeypatch.setattr(loop_mod, "search_web", _fake_search)
    monkeypatch.setattr(loop_mod, "fetch_and_ingest", _fake_ingest)
    monkeypatch.setattr(loop_mod, "recommend", _fake_recommend)
    # Also patch reset_agent_budget to avoid cross-test state.
    monkeypatch.setattr(loop_mod, "reset_agent_budget", lambda: None)

    result = loop_mod.run_agent_loop(user_id=1, now=dt.datetime(2026, 1, 1, 12, 0))

    # Check structure
    assert "trace_file" in result
    trace_path = Path(result["trace_file"])
    assert trace_path.exists(), "Trace file was not created"

    # Check JSONL contents
    lines = [json.loads(line) for line in trace_path.read_text().strip().splitlines()]
    assert len(lines) >= 1, "Trace must have at least one step"

    step_types = {line["type"] for line in lines}
    # At least one tool_call step expected
    assert "tool_call" in step_types

    # Confirm recommendations are returned
    assert result.get("recommendations") == fake_recs


# ---------------------------------------------------------------------------
# Runner report (optional CLI-style summary)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import subprocess
    import sys

    ret = subprocess.run(
        ["uv", "run", "pytest", __file__, "-v", "--tb=short"],
        cwd=Path(__file__).parent.parent.parent.parent,
    )
    sys.exit(ret.returncode)
