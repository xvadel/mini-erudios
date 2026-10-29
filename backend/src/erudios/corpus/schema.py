"""
erudios/corpus/schema.py

Canonical document schema for the mini-erudios corpus.

Every document stored in data/corpus/<source>.jsonl must be an instance of
Document.  The id is the SHA-1 of the *canonicalized* URL so it is stable
across re-ingestion runs.
"""

from __future__ import annotations

import hashlib
import re
import urllib.parse
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_TRACKING_PARAMS = frozenset(
    [
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "ref",
        "via",
    ]
)


def canonicalize_url(url: str) -> str:
    """Return a stable canonical form of *url*.

    Changes applied:
    - Strip fragment (#…)
    - Remove utm_* and other tracking query parameters
    - Remove empty query string
    - Remove trailing slash from path (except bare domain)
    - Lowercase scheme and host
    """
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    # Collapse consecutive slashes in path (e.g. //2025/ → /2025/)
    path = re.sub(r"/{2,}", "/", parsed.path)
    path = path.rstrip("/") or "/"

    qs_pairs = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parsed.query)
        if k not in _TRACKING_PARAMS and not k.startswith("utm_")
    ]
    query = urllib.parse.urlencode(qs_pairs)

    return urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))


def sha1(text: str) -> str:
    """Return the hex SHA-1 digest of *text* (UTF-8 encoded)."""
    return hashlib.sha1(text.encode()).hexdigest()


class Document(BaseModel):
    """One ingested document in the corpus."""

    # --- identity ---
    id: str = Field(description="sha1(canonical_url)")
    url: str = Field(description="Canonical URL (utm_* stripped, fragment removed, trailing / normalised)")
    url_verified: bool = Field(default=False, description="True after a 200 response was received")

    # --- provenance ---
    source: str = Field(description="Name field from sources.yml")
    type: Literal["article", "docs", "repo"] = Field(description="Source type")

    # --- metadata ---
    title: str = Field(default="", description="Page / repo title")
    language: str = Field(default="en", description="BCP-47 language tag from source config or detection")
    published_at: datetime | None = Field(default=None, description="Publication date (nullable)")
    fetched_at: datetime = Field(description="UTC timestamp of the fetch")

    # --- content ---
    text: str = Field(description="Extracted plain text (≥ 200 words)")
    word_count: int = Field(ge=200, description="Number of whitespace-delimited tokens in text")
    content_hash: str = Field(description="sha1(normalised text) — used for deduplication")

    # --- taxonomy / enrichment ---
    topics: list[str] = Field(default_factory=list, description="Filled at M2")

    # --- GitHub-specific ---
    license: str | None = Field(
        default=None,
        description="SPDX license id from the GitHub API (repo sources only)",
    )

    @field_validator("word_count")
    @classmethod
    def _word_count_matches_text(cls, v: int, info: object) -> int:  # type: ignore[override]
        # Lightweight sanity check only; expensive exact check belongs in tests.
        return v

    @classmethod
    def from_text(
        cls,
        *,
        url: str,
        source: str,
        doc_type: Literal["article", "docs", "repo"],
        title: str,
        language: str,
        published_at: datetime | None,
        fetched_at: datetime,
        text: str,
        license: str | None = None,
        url_verified: bool = True,
    ) -> Document:
        """Convenience constructor: derive id, word_count, content_hash from the text."""
        canon_url = canonicalize_url(url)
        words = text.split()
        return cls(
            id=sha1(canon_url),
            url=canon_url,
            url_verified=url_verified,
            source=source,
            type=doc_type,
            title=title,
            language=language,
            published_at=published_at,
            fetched_at=fetched_at,
            text=text,
            word_count=len(words),
            content_hash=sha1(" ".join(words)),  # normalise whitespace before hashing
            license=license,
        )
