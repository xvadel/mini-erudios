import httpx
import pytest
from erudios.ingest import fetch as fetch_mod
from erudios.ingest import github as github_mod
from erudios.ingest import store as store_mod
from erudios.ingest.run import ingest_source
from erudios.ingest.sources import Source


@pytest.fixture(autouse=True)
def clean_env(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod, "_CACHE_ROOT", tmp_path / "raw")
    monkeypatch.setattr(store_mod, "_CORPUS_ROOT", tmp_path / "corpus")
    monkeypatch.setattr(github_mod, "_GH_DELAY", 0.0)
    monkeypatch.setattr(fetch_mod, "_robots_cache", {})
    monkeypatch.setattr(fetch_mod, "_last_fetch", {})
    fetch_mod.reset_request_count()


def test_end_to_end_ingestion_and_zero_network_on_rerun(tmp_path):
    article_words = " ".join([f"article_word_{i}" for i in range(250)])
    article_html = f"<html><head><title>Test Article</title></head><body><p>{article_words}</p></body></html>"

    feed_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Blog</title>
        <item>
          <title>Post 1</title>
          <link>https://blog.example.com/post-1</link>
        </item>
      </channel>
    </rss>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, content=b"User-agent: *\nDisallow:\n")
        if url_str == "https://blog.example.com" or url_str == "https://blog.example.com/":
            return httpx.Response(200, content=b'<html><link rel="alternate" type="application/rss+xml" href="/feed.xml"></html>')
        if request.url.path == "/feed.xml":
            return httpx.Response(200, content=feed_xml.encode())
        if request.url.path == "/post-1":
            return httpx.Response(200, content=article_html.encode())
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    corpus = store_mod.Corpus()

    source = Source(
        name="Example Blog",
        type="article",
        site="https://blog.example.com",
        limit=5,
    )

    # First run
    report1 = ingest_source(source, corpus, client, limit_per_source=5)
    assert report1.docs_stored == 1
    assert report1.robots_allows is True
    assert report1.feed_url == "https://blog.example.com/feed.xml"

    first_run_reqs = fetch_mod.get_request_count()
    assert first_run_reqs > 0

    # Reset request counter for second run
    fetch_mod.reset_request_count()

    # Second run with same source and cache
    corpus2 = store_mod.Corpus()
    report2 = ingest_source(source, corpus2, client, limit_per_source=5)

    # Exactly 0 network requests on second run
    assert fetch_mod.get_request_count() == 0
    # Already stored, so deduplicated
    assert report2.docs_stored == 0
    assert any(rej.reason == "duplicate" for rej in report2.rejections)
