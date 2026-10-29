"""
erudios/ingest/feed.py

Feed parsing helpers for article sources.

Uses feedparser to parse RSS/Atom feeds and returns a list of candidate URLs
filtered by the source's `since` and `limit` settings — BEFORE any page
fetches occur.
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import feedparser

if TYPE_CHECKING:
    from erudios.ingest.sources import Source


@dataclass
class FeedEntry:
    url: str
    title: str
    published_at: datetime | None


def _is_listing_url(url: str, site_url: str | None) -> bool:
    """Return True if *url* is a site root or listing page, not an article.

    Rules:
    - Path is "/" or empty → bare domain root
    - URL equals the source site URL (after stripping trailing slash)
    """
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    if path in ("/", ""):
        return True
    if site_url:
        site_norm = site_url.rstrip("/")
        url_norm = url.rstrip("/")
        if url_norm == site_norm:
            return True
    return False


def parse_feed(body: bytes, url: str) -> list[FeedEntry]:
    """Parse raw RSS/Atom *body* and return all entries with URLs."""
    parsed = feedparser.parse(body, response_headers={"content-location": url})
    entries: list[FeedEntry] = []
    for entry in parsed.entries:
        link = getattr(entry, "link", None) or getattr(entry, "id", None)
        if not link:
            continue
        title = getattr(entry, "title", "")
        pub: datetime | None = None
        for attr in ("published_parsed", "updated_parsed"):
            t = getattr(entry, attr, None)
            if t:
                try:
                    import time as _time

                    pub = datetime.fromtimestamp(_time.mktime(t), tz=UTC)
                    break
                except Exception:
                    pass
        entries.append(FeedEntry(url=link, title=title, published_at=pub))
    return entries


def filter_entries(
    entries: list[FeedEntry],
    source: Source,
) -> list[FeedEntry]:
    """Apply `since`, `limit`, and listing-page filters — called before any page fetch."""
    since_dt: datetime | None = None
    if source.since:
        since_dt = datetime(
            source.since.year,
            source.since.month,
            source.since.day,
            tzinfo=UTC,
        )

    filtered: list[FeedEntry] = []
    for e in entries:
        # Skip site roots and listing/index pages
        if _is_listing_url(e.url, source.site):
            continue
        if since_dt and e.published_at and e.published_at < since_dt:
            continue
        filtered.append(e)
        if len(filtered) >= source.limit:
            break

    return filtered
