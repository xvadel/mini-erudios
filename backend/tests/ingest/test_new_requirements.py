"""
tests/ingest/test_new_requirements.py

Tests for:
  1. Zero network requests on second run (full cache hit, including GitHub).
  2. limit = STORED count: stored count never exceeds limit; GitHub overshoot fixed.
  3. --refresh flag bypasses cache (set_refresh_mode=True).
"""

from __future__ import annotations

import base64

import httpx
import pytest
from erudios.ingest import fetch as fetch_mod
from erudios.ingest import github as github_mod
from erudios.ingest import store as store_mod
from erudios.ingest.run import ingest_article_source, ingest_docs_source, ingest_repo_source
from erudios.ingest.sources import Source

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_env(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod, "_CACHE_ROOT", tmp_path / "raw")
    monkeypatch.setattr(store_mod, "_CORPUS_ROOT", tmp_path / "corpus")
    monkeypatch.setattr(github_mod, "_GH_DELAY", 0.0)
    monkeypatch.setattr(fetch_mod, "_robots_cache", {})
    monkeypatch.setattr(fetch_mod, "_last_fetch", {})
    fetch_mod.set_refresh_mode(False)
    fetch_mod.reset_request_count()
    yield
    fetch_mod.set_refresh_mode(False)


# ---------------------------------------------------------------------------
# Helper: build a fat enough article HTML (>=200 words)
# ---------------------------------------------------------------------------

def _article_html(n_words: int = 250, title: str = "Test Article") -> bytes:
    # Include title in body so different-titled pages have different content_hash
    unique_words = title.lower().replace(" ", "_")
    filler = " ".join(f"word_{i}" for i in range(n_words))
    body_text = f"{unique_words} {filler}"
    return f"<html><head><title>{title}</title></head><body><p>{body_text}</p></body></html>".encode()


def _readme_b64(n_words: int = 250, prefix: str = "word") -> str:
    text = " ".join(f"{prefix}_{i}" for i in range(n_words))
    return base64.b64encode(text.encode()).decode()


# ---------------------------------------------------------------------------
# 1. Zero network requests on second run (article source)
# ---------------------------------------------------------------------------


def test_zero_network_requests_on_article_rerun(tmp_path):
    feed_xml = b"""<?xml version="1.0"?>
    <rss version="2.0"><channel><title>Blog</title>
      <item><title>Post 1</title><link>https://blog.example.com/post-1</link></item>
    </channel></rss>"""

    request_log: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_log.append(str(request.url))
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        if path in ("/", ""):
            return httpx.Response(200, content=b'<html><link rel="alternate" type="application/rss+xml" href="/feed.xml"></html>')
        if path == "/feed.xml":
            return httpx.Response(200, content=feed_xml)
        if path == "/post-1":
            return httpx.Response(200, content=_article_html())
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = Source(name="Blog", type="article", site="https://blog.example.com", limit=5)

    # First run
    corpus1 = store_mod.Corpus()
    report1 = ingest_article_source(source, corpus1, client, 5)
    assert report1.docs_stored == 1
    first_run_count = fetch_mod.get_request_count()
    assert first_run_count > 0

    # Second run: reset counter but reuse same cache root
    fetch_mod.reset_request_count()
    fetch_mod._robots_cache.clear()

    corpus2 = store_mod.Corpus()
    ingest_article_source(source, corpus2, client, 5)

    second_run_count = fetch_mod.get_request_count()
    second_run_urls = fetch_mod.get_request_urls()

    # THE MAIN ASSERTION: zero network requests on rerun
    assert second_run_count == 0, (
        f"Expected 0 network requests on rerun, got {second_run_count}. "
        f"URLs: {second_run_urls}"
    )
    assert second_run_urls == []


# ---------------------------------------------------------------------------
# 2. Zero network requests on second run (GitHub source)
# ---------------------------------------------------------------------------


def test_zero_network_requests_on_github_rerun(tmp_path):
    readme = _readme_b64(250)
    search_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        search_calls.append(str(request.url))
        if "search/repositories" in request.url.path:
            return httpx.Response(200, json={
                "items": [{
                    "full_name": "owner/repo1",
                    "html_url": "https://github.com/owner/repo1",
                    "description": "A repo",
                    "stargazers_count": 100,
                    "topics": [],
                    "language": "Python",
                    "license": {"spdx_id": "MIT"},
                    "pushed_at": "2025-01-01T00:00:00Z",
                }]
            })
        if "repos/owner/repo1/readme" in request.url.path:
            return httpx.Response(200, json={"encoding": "base64", "content": readme})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = Source(name="GH Repos", type="repo", github_query="topic:rag", limit=5)

    corpus1 = store_mod.Corpus()
    report1 = ingest_repo_source(source, corpus1, client, 5)
    assert report1.docs_stored == 1
    first_count = fetch_mod.get_request_count()
    assert first_count > 0

    fetch_mod.reset_request_count()

    corpus2 = store_mod.Corpus()
    ingest_repo_source(source, corpus2, client, 5)

    second_count = fetch_mod.get_request_count()
    second_urls = fetch_mod.get_request_urls()

    assert second_count == 0, (
        f"Expected 0 network requests on GitHub rerun, got {second_count}. "
        f"URLs: {second_urls}"
    )


# ---------------------------------------------------------------------------
# 3. limit = STORED count: GitHub repo source never overshoots
# ---------------------------------------------------------------------------


def test_github_stored_count_never_exceeds_limit(tmp_path):
    """With limit=3 and 10 repos returned from API, stored must be exactly 3."""
    items = []
    for i in range(10):
        items.append({
            "full_name": f"owner/repo{i}",
            "html_url": f"https://github.com/owner/repo{i}",
            "description": f"Repo {i}",
            "stargazers_count": 100 - i,
            "topics": [],
            "language": "Python",
            "license": {"spdx_id": "MIT"},
            "pushed_at": "2025-01-01T00:00:00Z",
        })

    def handler(request: httpx.Request) -> httpx.Response:
        if "search/repositories" in request.url.path:
            return httpx.Response(200, json={"items": items})
        # All readmes: 250 words each, different content per repo
        for i in range(10):
            if f"repo{i}/readme" in request.url.path:
                return httpx.Response(200, json={
                    "encoding": "base64",
                    "content": _readme_b64(250, prefix=f"repo{i}"),
                })
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = Source(name="GH Repos", type="repo", github_query="topic:rag", limit=3)

    corpus = store_mod.Corpus()
    report = ingest_repo_source(source, corpus, limit_per_source=3, client=client)

    assert report.docs_stored == 3, f"Expected 3 stored, got {report.docs_stored}"
    assert report.docs_stored <= 3


# ---------------------------------------------------------------------------
# 4. limit = STORED count: article source
# ---------------------------------------------------------------------------


def test_article_stored_count_never_exceeds_limit(tmp_path):
    """With limit=2 and 5 feed items, stored must be exactly 2."""
    items_xml = "\n".join(
        f"<item><title>Post {i}</title><link>https://blog.example.com/post-{i}</link></item>"
        for i in range(5)
    )
    feed_xml = f"""<?xml version="1.0"?>
    <rss version="2.0"><channel><title>Blog</title>
    {items_xml}
    </channel></rss>""".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        if path in ("/", ""):
            return httpx.Response(200, content=b'<html><link rel="alternate" type="application/rss+xml" href="/feed.xml"></html>')
        if path == "/feed.xml":
            return httpx.Response(200, content=feed_xml)
        for i in range(5):
            if path == f"/post-{i}":
                return httpx.Response(200, content=_article_html(250, f"Post {i}"))
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = Source(name="Blog", type="article", site="https://blog.example.com", limit=2)

    corpus = store_mod.Corpus()
    report = ingest_article_source(source, corpus, client, limit_per_source=2)

    assert report.docs_stored == 2, f"Expected 2 stored, got {report.docs_stored}"
    assert report.docs_stored <= 2


# ---------------------------------------------------------------------------
# 5. limit = STORED count: docs source
# ---------------------------------------------------------------------------


def test_docs_stored_count_never_exceeds_limit(tmp_path):
    """With limit=2 and 5 sitemap URLs, stored must be exactly 2."""
    urls_xml = "\n".join(
        f"<url><loc>https://docs.example.com/docs/page{i}</loc></url>"
        for i in range(5)
    )
    sitemap_xml = f"""<?xml version="1.0"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    {urls_xml}
    </urlset>""".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\nSitemap: https://docs.example.com/sitemap.xml\n")
        if path == "/sitemap.xml":
            return httpx.Response(200, content=sitemap_xml)
        for i in range(5):
            if path == f"/docs/page{i}":
                return httpx.Response(200, content=_article_html(250, f"Page {i}"))
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = Source(
        name="Docs",
        type="docs",
        site="https://docs.example.com",
        include_prefixes=["/docs/"],
        limit=2,
    )

    corpus = store_mod.Corpus()
    report = ingest_docs_source(source, corpus, client, limit_per_source=2)

    assert report.docs_stored == 2, f"Expected 2 stored, got {report.docs_stored}"
    assert report.docs_stored <= 2

    # Second run: must make 0 network requests
    fetch_mod.reset_request_count()
    fetch_mod._robots_cache.clear()
    corpus2 = store_mod.Corpus()
    ingest_docs_source(source, corpus2, client, limit_per_source=2)
    assert fetch_mod.get_request_count() == 0, f"Expected 0 requests on rerun, got {fetch_mod.get_request_count()}"
    assert fetch_mod.get_request_urls() == []


# ---------------------------------------------------------------------------
# 6. --refresh flag: set_refresh_mode(True) bypasses cache
# ---------------------------------------------------------------------------


def test_refresh_mode_bypasses_cache(tmp_path):
    """After a first run, enabling refresh mode causes network requests again."""
    call_count: list[int] = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        if path == "/page":
            return httpx.Response(200, content=_article_html())
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    # First fetch — populates cache
    fetch_mod.set_refresh_mode(False)
    r1 = fetch_mod.fetch("https://example.com/page", client)
    assert r1.from_cache is False
    first_call_count = call_count[0]
    assert first_call_count > 0

    # Normal second fetch — should hit cache, no new network calls
    fetch_mod.reset_request_count()
    call_count[0] = 0
    r2 = fetch_mod.fetch("https://example.com/page", client)
    assert r2.from_cache is True
    assert call_count[0] == 0

    # Refresh mode -- cache bypassed, real fetch again
    fetch_mod.set_refresh_mode(True)
    fetch_mod.reset_request_count()
    call_count[0] = 0
    r3 = fetch_mod.fetch("https://example.com/page", client)
    assert r3.from_cache is False
    # In refresh mode robots.txt is re-fetched too, so count >= 1
    assert fetch_mod.get_request_count() >= 1
    assert call_count[0] >= 1
