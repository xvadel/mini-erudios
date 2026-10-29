import base64
import logging

import httpx
import pytest
from erudios.ingest import fetch as fetch_mod
from erudios.ingest import github as github_mod
from erudios.ingest.github import clean_readme


@pytest.fixture(autouse=True)
def clean_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod, "_CACHE_ROOT", tmp_path / "raw")
    monkeypatch.setattr(github_mod, "_GH_DELAY", 0.0)
    fetch_mod.reset_request_count()


def test_search_repos_and_token_safety(tmp_path, monkeypatch, caplog):
    secret_token = "ghp_SECRET_TOKEN_XYZ_987654"
    monkeypatch.setenv("GITHUB_TOKEN", secret_token)

    received_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        received_headers["Authorization"] = request.headers.get("Authorization")
        if "search/repositories" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "full_name": "owner/repo1",
                            "html_url": "https://github.com/owner/repo1",
                            "description": "Great repo",
                            "stargazers_count": 1200,
                            "topics": ["rag", "ai"],
                            "language": "Python",
                            "license": {"spdx_id": "Apache-2.0"},
                            "pushed_at": "2025-01-15T12:00:00Z",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    with caplog.at_level(logging.DEBUG):
        repos = github_mod.search_repos("topic:rag", limit=5, client=client)

    assert len(repos) == 1
    assert repos[0].full_name == "owner/repo1"
    assert repos[0].stars == 1200
    assert repos[0].license_spdx == "Apache-2.0"
    assert repos[0].topics == ["rag", "ai"]

    # Verify authorization header was sent
    assert received_headers.get("Authorization") == f"Bearer {secret_token}"

    # Verify token is NEVER stored in disk cache
    cache_root = tmp_path / "raw"
    for cache_file in cache_root.glob("**/*"):
        if cache_file.is_file():
            content = cache_file.read_bytes()
            assert secret_token.encode() not in content
            assert b"Authorization" not in content

    # Verify token is NEVER in log records
    for record in caplog.records:
        assert secret_token not in record.getMessage()


def test_fetch_readme():
    readme_text = "# Test Readme\nThis is a test readme with more words."
    encoded = base64.b64encode(readme_text.encode()).decode()

    def handler(request: httpx.Request) -> httpx.Response:
        if "repos/owner/repo1/readme" in request.url.path:
            return httpx.Response(
                200,
                json={"encoding": "base64", "content": encoded},
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = github_mod.fetch_readme("owner/repo1", client)
    assert result == readme_text


def test_clean_readme():
    """Badges, HTML tags, bare URLs, and inline links are cleaned from README text."""
    raw = """\
# My Awesome Project

<div align="center">
<img src="logo.png" width="200">
</div>

[![Stars](https://img.shields.io/github/stars/owner/repo?style=social)](https://github.com/owner/repo)
![Build Status](https://img.shields.io/travis/owner/repo/main.svg)
![Coverage](https://img.shields.io/codecov/c/github/owner/repo)

https://github.com/owner/repo
https://img.shields.io/badge/license-MIT-green.svg

## Introduction

This library provides [fast retrieval](https://example.com/docs) of embeddings.
See the [documentation](https://docs.example.com) for more details.

## Installation

Run the following command to install:

```
pip install mylib
```

## Features

- High performance vector search
- Supports multiple backends
- Easy to use API
"""
    cleaned = clean_readme(raw)

    # HTML tags removed
    assert "<div" not in cleaned
    assert "<img" not in cleaned

    # Badge images removed (shields.io)
    assert "img.shields.io" not in cleaned
    assert "![" not in cleaned

    # Bare URLs dropped
    assert "https://github.com/owner/repo\n" not in cleaned

    # Inline link text preserved, URL dropped
    assert "fast retrieval" in cleaned
    assert "documentation" in cleaned
    assert "https://example.com/docs" not in cleaned

    # Headings preserved
    assert "# My Awesome Project" in cleaned
    assert "## Introduction" in cleaned

    # Content preserved
    assert "High performance vector search" in cleaned
