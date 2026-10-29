"""
erudios/ingest/sources.py

Load and validate data/sources.yml into typed Source objects.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

_SOURCES_PATH = Path(__file__).parent.parent.parent.parent.parent / "data" / "sources.yml"


class VerifiedFlags(BaseModel):
    feed: bool = False
    robots: bool = False
    license: bool = False


class Source(BaseModel):
    name: str
    type: Literal["article", "docs", "repo"]

    # article / docs
    site: str | None = None
    include_prefixes: list[str] = Field(default_factory=list)

    # repo
    github_query: str | None = None

    limit: int = Field(default=60, ge=1)
    since: date | None = None          # ISO date; articles published before this are skipped

    language: str = "en"               # BCP-47; may be overridden per-source
    coverage: list[str] = Field(default_factory=list)
    license_note: str = ""
    verified: VerifiedFlags = Field(default_factory=VerifiedFlags)


def load_sources(path: Path = _SOURCES_PATH) -> list[Source]:
    """Parse sources.yml and return a list of validated Source objects."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sources: list[Source] = []
    for entry in raw.get("sources", []):
        # yaml may give us datetime.date for `since` already; coerce to str then let Pydantic parse
        sources.append(Source.model_validate(entry))
    return sources
