from datetime import date

from erudios.ingest.feed import FeedEntry, _is_listing_url, filter_entries, parse_feed
from erudios.ingest.sources import Source

SAMPLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Sample Feed</title>
    <link>https://example.com</link>
    <item>
      <title>Article 1</title>
      <link>https://example.com/art1</link>
      <pubDate>Mon, 15 Jan 2024 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Article 2</title>
      <link>https://example.com/art2</link>
      <pubDate>Mon, 15 Jan 2025 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Article 3</title>
      <link>https://example.com/art3</link>
      <pubDate>Wed, 20 Jan 2025 10:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


def test_parse_feed():
    entries = parse_feed(SAMPLE_RSS, "https://example.com/feed.xml")
    assert len(entries) == 3
    assert entries[0].title == "Article 1"
    assert entries[0].url == "https://example.com/art1"
    assert entries[0].published_at is not None


def test_filter_entries_since_and_limit():
    entries = parse_feed(SAMPLE_RSS, "https://example.com/feed.xml")

    # Filter with since = 2025-01-01 -> drops Article 1 (2024)
    source = Source(
        name="Test",
        type="article",
        site="https://example.com",
        since=date(2025, 1, 1),
        limit=1,
    )
    filtered = filter_entries(entries, source)
    assert len(filtered) == 1
    assert filtered[0].title == "Article 2"


def test_filter_entries_excludes_listing_pages():
    """Feed entries pointing at site root or the site URL itself must be excluded.

    Regression: hamel.dev's feed had entries with link=https://hamel.dev/ (bare root),
    which appeared 11 times as candidates and was fetched/rejected as [short].
    """
    site = "https://hamel.dev"
    entries = [
        FeedEntry(url="https://hamel.dev/", title="Home", published_at=None),
        FeedEntry(url="https://hamel.dev", title="Home2", published_at=None),
        FeedEntry(url="https://hamel.dev/blog/posts/evals/", title="Evals Post", published_at=None),
    ]
    source = Source(name="Hamel", type="article", site=site, limit=10)
    filtered = filter_entries(entries, source)
    # Only the real article should pass through
    assert len(filtered) == 1
    assert filtered[0].url == "https://hamel.dev/blog/posts/evals/"


def test_is_listing_url():
    site = "https://hamel.dev"
    assert _is_listing_url("https://hamel.dev/", site) is True
    assert _is_listing_url("https://hamel.dev", site) is True
    assert _is_listing_url("https://hamel.dev/blog/posts/foo/", site) is False
    assert _is_listing_url("https://other.com/", None) is True
    assert _is_listing_url("https://other.com/article", None) is False
