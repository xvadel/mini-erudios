"""
erudios/ingest/extract.py

Text extraction from raw HTML using trafilatura.

Applies:
  - trafilatura extraction with metadata
  - Post-extraction cleaning (pilcrow, read-time lines, date lines)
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

# Pilcrow (¶) section anchors — strip character and surrounding horizontal whitespace
_PILCROW_RE = re.compile(r"[ \t]*¶[ \t]*")

# Leading tag + read-time line: "[ eval learning cybersecurity ] · 19 min read"
# Must be at start of text (possibly after whitespace).
# Pattern: optional "[...] ·" then "<N> min read" — drop the whole line.
_READ_TIME_LINE_RE = re.compile(
    r"^\s*(\[[^\]]*\]\s*[·•]\s*)?\d+\s+min\s+read\s*\n?",
    re.MULTILINE | re.IGNORECASE,
)

# Leading date line: "28th October 2026", "Wednesday, 28th October 2026", "1st Jan 2024 -", "March 15 2025"
# Matches an optional day of week, then ordinal day OR month name first, then rest of date.
_DATE_LINE_RE = re.compile(
    r"^\s*(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)[a-z]*,?\s*)?(?:\d{1,2}(?:st|nd|rd|th)?\s+\w+\s+\d{4}|\w+\s+\d{1,2}(?:st|nd|rd|th)?\s*,?\s*\d{4})[^\n]*\n?",
    re.MULTILINE | re.IGNORECASE,
)


def clean_extracted_text(text: str) -> str:
    """Remove extraction artefacts from trafilatura output.

    Strips:
    1. Pilcrow (¶) section anchor characters
    2. Leading tag/category + read-time lines ("[ eval ] · 19 min read")
    3. Leading standalone date lines ("28th October 2026", "Wednesday, 28th October 2026")
    """
    # 1. Pilcrow anchors
    text = _PILCROW_RE.sub("", text)
    # 2 & 3. Read-time and date header lines near start of text
    for _ in range(3):
        prev = text
        text = _READ_TIME_LINE_RE.sub("", text, count=1)
        text = _DATE_LINE_RE.sub("", text, count=1)
        if text == prev:
            break
    return text.strip()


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

    # Clean before word-count so short-after-clean docs are rejected
    raw = clean_extracted_text(raw)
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
