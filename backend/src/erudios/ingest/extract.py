"""
erudios/ingest/extract.py

Text extraction from raw HTML using trafilatura.

Applies:
  - trafilatura extraction with metadata
  - Rejection of docs < 200 words
  - Whitespace normalisation before returning

Returns None when the page cannot be extracted or is too short.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime

import trafilatura
import trafilatura.settings


@dataclass
class ExtractResult:
    title: str
    text: str
    word_count: int
    published_at: datetime | None


_WS_RE = re.compile(r"\s+")


def normalise_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def extract_html(
    html: bytes,
    url: str,
    *,
    min_words: int = 200,
) -> ExtractResult | None:
    """Extract text and metadata from raw *html*.

    Returns None if extraction fails or the text has fewer than *min_words* words.
    """
    raw = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        no_fallback=False,
        output_format="txt",
        favor_precision=False,
        favor_recall=True,
    )
    if not raw:
        return None

    text = normalise_whitespace(raw)
    words = text.split()
    if len(words) < min_words:
        return None

    # Extract metadata separately for title and date
    meta = trafilatura.extract_metadata(html, default_url=url)
    title = ""
    published_at: datetime | None = None
    if meta:
        title = meta.title or ""
        if meta.date:
            try:
                if isinstance(meta.date, str):
                    d = datetime.fromisoformat(meta.date.replace("Z", "+00:00"))
                    published_at = d.replace(tzinfo=d.tzinfo or UTC)
            except (ValueError, AttributeError):
                published_at = None

    return ExtractResult(
        title=title,
        text=text,
        word_count=len(words),
        published_at=published_at,
    )
