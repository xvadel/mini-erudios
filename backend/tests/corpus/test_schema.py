from datetime import UTC, datetime

import pytest
from erudios.corpus.schema import Document, canonicalize_url, sha1
from pydantic import ValidationError


def test_canonicalize_url():
    # Strips utm params, fbclid, ref
    url = "https://Example.COM/path/to/page/?utm_source=twitter&utm_medium=social&ref=home#heading"
    assert canonicalize_url(url) == "https://example.com/path/to/page"

    # Preserves non-tracking query params
    url_with_query = "https://example.com/search/?q=ai&utm_campaign=launch"
    assert canonicalize_url(url_with_query) == "https://example.com/search?q=ai"

    # Root url retains trailing slash
    assert canonicalize_url("https://example.com/") == "https://example.com/"
    assert canonicalize_url("https://example.com") == "https://example.com/"

    # Collapse consecutive slashes in path (huyenchip.com//2025/...)
    assert canonicalize_url("https://huyenchip.com//2025/01/16/ai-engineering-pitfalls.html") == \
        "https://huyenchip.com/2025/01/16/ai-engineering-pitfalls.html"

    # Collapse consecutive slashes (eugeneyan.com//writing/...)
    assert canonicalize_url("https://eugeneyan.com//writing/cybersecurity-evals/") == \
        "https://eugeneyan.com/writing/cybersecurity-evals"


def test_document_from_text():
    sample_text = "word " * 250
    now = datetime.now(tz=UTC)
    doc = Document.from_text(
        url="https://example.com/article/?utm_source=hackernews#comments",
        source="Test Source",
        doc_type="article",
        title="Sample Title",
        language="en",
        published_at=now,
        fetched_at=now,
        text=sample_text,
        license="MIT",
    )

    assert doc.id == sha1("https://example.com/article")
    assert doc.url == "https://example.com/article"
    assert doc.word_count == 250
    assert doc.content_hash == sha1(" ".join(sample_text.split()))
    assert doc.license == "MIT"
    assert doc.url_verified is True


def test_document_rejects_under_200_words():
    now = datetime.now(tz=UTC)
    with pytest.raises(ValidationError):
        Document.from_text(
            url="https://example.com/short",
            source="Test Source",
            doc_type="article",
            title="Short",
            language="en",
            published_at=now,
            fetched_at=now,
            text="Too short text with only seven words.",
        )
