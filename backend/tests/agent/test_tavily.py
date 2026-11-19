# backend/tests/agent/test_tavily.py
"""Unit tests for erudios.agent.tavily.

Design rules:
* No network – every test uses httpx.MockTransport or no HTTP at all.
* No PYTEST_CURRENT_TEST branch in production code – tests use _client injection.
* Fixture: backend/tests/fixtures/tavily_response.json
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

# ---------------------------------------------------------------------------
# Fixture path
# ---------------------------------------------------------------------------
FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
TAVILY_FIXTURE = FIXTURES_DIR / "tavily_response.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fixture_data() -> dict:
    return json.loads(TAVILY_FIXTURE.read_text(encoding="utf-8"))


def _make_mock_transport(fixture: dict) -> httpx.MockTransport:
    """Return an httpx.MockTransport that always replies with the fixture JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json=fixture,
            headers={"Content-Type": "application/json"},
        )

    return httpx.MockTransport(handler)


def _make_client(fixture: dict | None = None) -> httpx.Client:
    """Build a sync httpx.Client backed by MockTransport."""
    data = fixture if fixture is not None else _fixture_data()
    return httpx.Client(transport=_make_mock_transport(data))


# ---------------------------------------------------------------------------
# Shared setup: fresh budget + env key for every test
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def fresh_budget_and_key(tmp_path, monkeypatch):
    """Reset the Tavily budget and redirect cache/log dirs to tmp_path."""
    import erudios.agent.tavily as tav

    # Redirect cache and log dirs so tests don't pollute the working tree.
    monkeypatch.setattr(tav, "_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tav, "_QUERIES_LOG", tmp_path / "tavily_queries.jsonl")

    # Provide a fake API key.
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key-fixture")

    # Fresh budget for each test.
    tav.reset_budget()
    yield
    tav.reset_budget()


# ---------------------------------------------------------------------------
# Test 1 – successful parse: results list is returned correctly
# ---------------------------------------------------------------------------
def test_search_successful_parse(tmp_path):
    """search() with a mock transport parses results correctly."""
    import erudios.agent.tavily as tav

    client = _make_client()
    results = tav.search("best python tutorials 2024", max_results=10, _client=client)

    fixture = _fixture_data()
    assert isinstance(results, list)
    assert len(results) == len(fixture["results"])
    assert results[0]["url"] == fixture["results"][0]["url"]
    assert results[0]["title"] == fixture["results"][0]["title"]


# ---------------------------------------------------------------------------
# Test 2 – cache hit makes ZERO HTTP calls
# ---------------------------------------------------------------------------
def test_cache_hit_no_http_calls(tmp_path, monkeypatch):
    """A cache hit must return results without making any HTTP call."""
    import erudios.agent.tavily as tav

    query = "cache hit test"

    # Pre-populate the cache manually.
    cache_file = tav._cache_path(query)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"results": [{"title": "Cached", "url": "https://cached.example.com"}]}),
        encoding="utf-8",
    )

    # Build a client whose transport raises if called.
    def _must_not_be_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP transport was called despite a cache hit!")

    client = httpx.Client(transport=httpx.MockTransport(_must_not_be_called))

    results = tav.search(query, _client=client)

    assert len(results) == 1
    assert results[0]["title"] == "Cached"


# ---------------------------------------------------------------------------
# Test 3 – missing API key raises a clear error
# ---------------------------------------------------------------------------
def test_missing_api_key_raises_clear_error(monkeypatch):
    """If TAVILY_API_KEY is unset, search() raises RuntimeError with a human message."""
    import erudios.agent.tavily as tav

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    # Use a client that would succeed if reached – we must not reach it.
    client = _make_client()

    with pytest.raises(RuntimeError) as exc_info:
        tav.search("some query", _client=client)

    msg = str(exc_info.value)
    assert "TAVILY_API_KEY" in msg
    # Key value must not be in the message (there is no key, but check the pattern).
    assert "tvly-" not in msg


# ---------------------------------------------------------------------------
# Test 4 – 4th call in one run is refused (budget = 3)
# ---------------------------------------------------------------------------
def test_fourth_call_refused(tmp_path):
    """The 4th search() call within one Budget must raise RuntimeError."""
    import erudios.agent.tavily as tav

    client = _make_client()

    # Three calls should succeed.
    for i in range(3):
        results = tav.search(f"query {i}", _client=client)
        assert isinstance(results, list)

    # The 4th call must be blocked.
    with pytest.raises(RuntimeError, match="budget exceeded"):
        tav.search("query 4", _client=client)


# ---------------------------------------------------------------------------
# Test 5 – a second run gets a fresh budget of 3
# ---------------------------------------------------------------------------
def test_second_run_gets_fresh_budget(tmp_path):
    """After reset_budget(), a full budget of 3 calls is available again."""
    import erudios.agent.tavily as tav

    client = _make_client()

    # Exhaust the first budget.
    for i in range(3):
        tav.search(f"run1 query {i}", _client=client)

    with pytest.raises(RuntimeError, match="budget exceeded"):
        tav.search("run1 query 4", _client=client)

    # Reset – simulates start of a new agent run.
    tav.reset_budget()

    # Second run: 3 more calls should succeed.
    for i in range(3):
        results = tav.search(f"run2 query {i}", _client=client)
        assert isinstance(results, list)

    # Still can't go to 4.
    with pytest.raises(RuntimeError, match="budget exceeded"):
        tav.search("run2 query 4", _client=client)



# ---------------------------------------------------------------------------
# Test 6 – HTTP 403 returns a clear forbidden message
# ---------------------------------------------------------------------------
def test_http_403_returns_clear_message(tmp_path):
    """A 403 from Tavily must produce a clear RuntimeError, not a raw traceback."""
    import erudios.agent.tavily as tav

    def handler_403(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=403,
            json={"detail": "Forbidden"},
            headers={"Content-Type": "application/json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler_403))

    with pytest.raises(RuntimeError, match="forbidden") as exc_info:
        tav.search("test 403", _client=client)

    msg = str(exc_info.value)
    assert "403" in msg
    # Key must never appear in the error message.
    assert "tvly-" not in msg


# ---------------------------------------------------------------------------
# Test 7 – HTTP 432 returns a clear usage-limit message
# ---------------------------------------------------------------------------
def test_http_432_returns_usage_limit_message(tmp_path):
    """A 432 from Tavily must produce a clear quota-exhausted message."""
    import erudios.agent.tavily as tav

    def handler_432(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=432,
            json={"detail": "Usage limit exceeded"},
            headers={"Content-Type": "application/json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler_432))

    with pytest.raises(RuntimeError, match="usage limit") as exc_info:
        tav.search("test 432", _client=client)

    msg = str(exc_info.value)
    assert "432" in msg
    assert "tvly-" not in msg
