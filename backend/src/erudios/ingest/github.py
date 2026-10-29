"""
erudios/ingest/github.py

GitHub REST API ingestion for 'repo' sources.

Fetches README + metadata (stars, topics, language, license) for repos
matching a github_query.  Uses the official search API with GITHUB_TOKEN
from the environment.

Rules:
  - GITHUB_TOKEN is read from the environment and passed in the Authorization
    header.  It is NEVER logged, cached, or written to disk.
  - 403/429 are handled gracefully (log warning, return what we have).
  - We request ~2× candidates because the < 200 word filter will drop some.
  - Limit and since are applied after the search results arrive.
"""

from __future__ import annotations

import json
import logging
import os
import re as _re
import time
from dataclasses import dataclass
from datetime import datetime

import httpx

from erudios.corpus.schema import canonicalize_url
from erudios.ingest.fetch import (
    _read_cache,
    _write_cache,
    increment_request_count,
    url_id,
)

logger = logging.getLogger(__name__)

_GH_SEARCH = "https://api.github.com/search/repositories"
_GH_REPOS = "https://api.github.com/repos"
_GH_RAW = "https://raw.githubusercontent.com"
_GH_DELAY = 1.5  # seconds between GitHub API calls


@dataclass
class RepoInfo:
    full_name: str        # "owner/name"
    html_url: str
    description: str
    stars: int
    topics: list[str]
    language: str | None
    license_spdx: str | None
    pushed_at: datetime | None


def _gh_headers() -> dict[str, str]:
    """Return headers for GitHub API requests.  Token is NOT stored anywhere."""
    token = os.environ.get("GITHUB_TOKEN", "")
    headers: dict[str, str] = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _gh_get(url: str, client: httpx.Client, *, cache_kind: str = "github") -> dict | list | None:
    """GET *url* from the GitHub API with caching, rate-limit handling, and no token logging.

    The Authorization header is injected per-request and is NEVER written to disk.
    """
    key = url_id(canonicalize_url(url))
    cached = _read_cache(key, cache_kind)
    if cached is not None:
        return json.loads(cached.decode())

    time.sleep(_GH_DELAY)
    increment_request_count(url)

    try:
        r = client.get(url, headers=_gh_headers(), timeout=20)
    except Exception as exc:
        logger.warning("GitHub request failed for %s: %s", url, exc)
        return None

    if r.status_code == 403:
        logger.warning("GitHub 403 (rate-limit or access denied) for %s", url)
        return None
    if r.status_code == 429:
        retry_after = int(r.headers.get("Retry-After", "60"))
        logger.warning("GitHub 429 — waiting %s s before retry for %s", retry_after, url)
        time.sleep(retry_after)
        increment_request_count(url)
        r = client.get(url, headers=_gh_headers(), timeout=20)
        if not r.is_success:
            return None

    if r.status_code != 200:
        return None

    data = r.json()
    _write_cache(key, cache_kind, json.dumps(data).encode())
    return data


def search_repos(query: str, limit: int, client: httpx.Client) -> list[RepoInfo]:
    """Search GitHub for repos matching *query*, returning up to *limit* candidates."""
    per_page = min(100, limit)
    query_encoded = query.replace(" ", "+")
    url = f"{_GH_SEARCH}?q={query_encoded}&sort=stars&order=desc&per_page={per_page}"

    data = _gh_get(url, client, cache_kind="github_search")
    if not isinstance(data, dict):
        return []

    results: list[RepoInfo] = []
    for item in data.get("items", []):
        lic = item.get("license") or {}
        lang = item.get("language")
        pushed_at: datetime | None = None
        pushed_str = item.get("pushed_at")
        if pushed_str:
            try:
                pushed_at = datetime.fromisoformat(pushed_str.replace("Z", "+00:00"))
            except ValueError:
                pass
        results.append(RepoInfo(
            full_name=item["full_name"],
            html_url=item["html_url"],
            description=item.get("description") or "",
            stars=item.get("stargazers_count", 0),
            topics=item.get("topics", []),
            language=lang,
            license_spdx=lic.get("spdx_id") if lic else None,
            pushed_at=pushed_at,
        ))

    return results


def fetch_readme(full_name: str, client: httpx.Client) -> str | None:
    """Return the decoded README text for *full_name*, or None."""
    import base64

    readme_url = f"{_GH_REPOS}/{full_name}/readme"
    data = _gh_get(readme_url, client, cache_kind="github_readme")
    if not isinstance(data, dict):
        return None

    encoding = data.get("encoding", "")
    content = data.get("content", "")
    if encoding == "base64":
        try:
            return base64.b64decode(content).decode(errors="replace")
        except Exception:
            return None
    return content or None


# Compiled patterns for README cleaning
_HTML_TAG = _re.compile(r"<[^>]+>")
# Image/badge: ![alt](url) — drop entirely (including shields.io badges)
_MD_IMAGE = _re.compile(r"!\[[^\]]*\]\([^)]*\)")
# Inline link: [text](url) → keep text only
_MD_LINK = _re.compile(r"\[([^\]]+)\]\([^)]+\)")
# Bare URL on its own (http/https at start of non-whitespace token)
_BARE_URL_LINE = _re.compile(r"^\s*(https?://\S+)\s*$")
# 3+ consecutive blank lines → 2 blank lines
_MULTI_BLANK = _re.compile(r"\n{3,}")


def clean_readme(text: str) -> str:
    """Clean raw README markdown for corpus storage.

    Steps (in order):
    1. Remove HTML tags (e.g. <div>, <img>, <a href="...">)
    2. Remove image/badge markdown: ![alt](url)
    3. Replace inline links [text](url) → text
    4. Drop lines that consist only of a bare URL
    5. Collapse 3+ blank lines to 2
    6. Strip leading/trailing whitespace
    """
    # 1. Strip HTML tags
    text = _HTML_TAG.sub("", text)
    # 2. Remove images/badges (including shields.io)
    text = _MD_IMAGE.sub("", text)
    # 3. Inline links → link text
    text = _MD_LINK.sub(r"\1", text)
    # 4. Drop bare-URL lines
    lines = [ln for ln in text.splitlines() if not _BARE_URL_LINE.match(ln)]
    text = "\n".join(lines)
    # 5. Collapse excessive blank lines
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()
