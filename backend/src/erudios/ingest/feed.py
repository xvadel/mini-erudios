"""
erudios/ingest/feed.py

Feed parsing helpers for article sources.

Uses feedparser to parse RSS/Atom feeds and returns a list of candidate URLs
filtered by the source's `since` and `limit` settings — BEFORE any page
fetches occur.
"""

from __future__ import annotations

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
    """Apply `since` and `limit` filters — called before any page fetch."""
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
        if since_dt and e.published_at and e.published_at < since_dt:
            continue
        filtered.append(e)
        if len(filtered) >= source.limit:
            break

    return filtered
