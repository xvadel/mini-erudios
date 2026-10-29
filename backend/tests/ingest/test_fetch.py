import httpx
import pytest
from erudios.ingest import fetch as fetch_mod


@pytest.fixture(autouse=True)
def clean_cache(tmp_path, monkeypatch):
    """Point fetch cache root to temporary directory and clear in-memory caches."""
    monkeypatch.setattr(fetch_mod, "_CACHE_ROOT", tmp_path / "raw")
    monkeypatch.setattr(fetch_mod, "_robots_cache", {})
    monkeypatch.setattr(fetch_mod, "_last_fetch", {})
    fetch_mod.reset_request_count()


def test_robots_allowed_and_cached():
    robots_txt = b"User-agent: *\nDisallow: /private/\nCrawl-delay: 5\n"
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=robots_txt)
        if request.url.path == "/public":
            return httpx.Response(200, content=b"Public content")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    # /public allowed, /private disallowed
    assert fetch_mod.robots_allows("https://example.com/public", client) is True
    assert fetch_mod.robots_allows("https://example.com/private/secret", client) is False

    # Crawl-delay is honoured (5.0s)
    assert fetch_mod.crawl_delay_for("https://example.com/public", client) == 5.0

    # Fetch /public
    res1 = fetch_mod.fetch("https://example.com/public", client)
    assert res1.status == 200
    assert res1.from_cache is False

    # Second fetch should hit cache
    res2 = fetch_mod.fetch("https://example.com/public", client)
    assert res2.status == 200
    assert res2.from_cache is True

    # Disallowed URL returns disallowed and caches sentinel
    res_dis = fetch_mod.fetch("https://example.com/private/secret", client)
    assert res_dis.disallowed is True
    assert res_dis.from_cache is False

    res_dis2 = fetch_mod.fetch("https://example.com/private/secret", client)
    assert res_dis2.disallowed is True
    assert res_dis2.from_cache is True


def test_404_cached_sentinel():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    res1 = fetch_mod.fetch("https://example.com/nonexistent", client)
    assert res1.status == 404
    assert res1.from_cache is False

    # Second fetch returns 404 from cache without network request
    reqs_before = fetch_mod.get_request_count()
    res2 = fetch_mod.fetch("https://example.com/nonexistent", client)
    assert res2.status == 404
    assert res2.from_cache is True
    assert fetch_mod.get_request_count() == reqs_before


def test_feed_discovery_order_independent():
    html = b"""
    <html>
      <head>
        <link href="/blog/atom.xml" rel="alternate" type="application/atom+xml" title="Atom Feed">
      </head>
      <body><h1>Home</h1></body>
    </html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        if request.url.path in ("/", ""):
            return httpx.Response(200, content=html)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    feed_url = fetch_mod.discover_feed("https://example.com", client)
    assert feed_url == "https://example.com/blog/atom.xml"


def test_sitemap_discovery_and_filtering():
    sitemap_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://example.com/docs/intro</loc></url>
      <url><loc>https://example.com/docs/tutorial/part1</loc></url>
      <url><loc>https://example.com/blog/post1</loc></url>
    </urlset>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\nSitemap: https://example.com/sitemap.xml\n")
        if request.url.path == "/sitemap.xml":
            return httpx.Response(200, content=sitemap_xml)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    urls = fetch_mod.discover_sitemap_urls("https://example.com", ["/docs/tutorial/"], client)
    assert urls == ["https://example.com/docs/tutorial/part1"]
