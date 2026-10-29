"""
erudios/ingest/run.py

Per-source ingestion orchestrator.  Called by __main__.py.

For each Source:
  - article: discover feed -> filter by since/limit -> fetch pages -> extract
  - docs:    discover sitemap (or depth-1 links) -> filter by limit -> fetch pages -> extract
  - repo:    GitHub search -> fetch README per repo -> convert markdown text

Produces a SourceReport for every source.

Limit semantics: `limit` is the maximum number of STORED documents per source.
  For each source we keep consuming candidates until `limit` stored or candidates exhausted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from erudios.corpus.schema import Document, canonicalize_url
from erudios.ingest.extract import extract_html
from erudios.ingest.feed import filter_entries, parse_feed
from erudios.ingest.fetch import (
    discover_feed,
    discover_sitemap_urls,
    fetch,
    robots_allows,
)
from erudios.ingest.github import clean_readme, fetch_readme, search_repos
from erudios.ingest.sources import Source
from erudios.ingest.store import Corpus

logger = logging.getLogger(__name__)


@dataclass
class RejectionRecord:
    url: str
    reason: str  # "short", "robots", "duplicate", "error", "no_text", "404", "disallowed"


@dataclass
class SourceReport:
    source_name: str
    feed_url: str | None         # discovered feed/sitemap URL (None for repos)
    robots_allows: bool
    docs_fetched: int
    docs_stored: int
    rejections: list[RejectionRecord] = field(default_factory=list)

    @property
    def docs_rejected(self) -> int:
        return len(self.rejections)


def _make_doc(
    *,
    url: str,
    source: Source,
    title: str,
    text: str,
    word_count: int,
    published_at: datetime | None,
    fetched_at: datetime,
    license: str | None = None,
) -> Document:
    return Document.from_text(
        url=canonicalize_url(url),
        source=source.name,
        doc_type=source.type,
        title=title,
        language=source.language,
        published_at=published_at,
        fetched_at=fetched_at,
        text=text,
        license=license,
        url_verified=True,
    )


def ingest_article_source(
    source: Source,
    corpus: Corpus,
    client: httpx.Client,
    limit_per_source: int,
) -> SourceReport:
    assert source.site is not None
    report = SourceReport(source_name=source.name, feed_url=None, robots_allows=True, docs_fetched=0, docs_stored=0)
    effective_limit = min(source.limit, limit_per_source)

    if not robots_allows(source.site, client):
        report.robots_allows = False
        report.rejections.append(RejectionRecord(source.site, "robots"))
        return report

    feed_url = discover_feed(source.site, client)
    report.feed_url = feed_url

    if not feed_url:
        report.rejections.append(RejectionRecord(source.site, "no_feed_found"))
        return report

    fr = fetch(feed_url, client, kind="feeds")
    if fr.disallowed:
        report.robots_allows = False
        report.rejections.append(RejectionRecord(feed_url, "robots"))
        return report
    if fr.status != 200:
        report.rejections.append(RejectionRecord(feed_url, f"http_{fr.status}"))
        return report

    entries = parse_feed(fr.body, feed_url)
    entries = filter_entries(entries, Source(
        name=source.name, type=source.type, site=source.site,
        # Pass a large limit here — we filter by stored count below
        limit=effective_limit * 4 if effective_limit < 1000 else effective_limit,
        since=source.since,
    ))

    already_stored = corpus.count_for_source(source.name)
    now = datetime.now(tz=UTC)
    for entry in entries:
        if report.docs_stored + already_stored >= effective_limit:
            break

        page_fr = fetch(entry.url, client, kind="pages")
        if page_fr.disallowed:
            report.rejections.append(RejectionRecord(entry.url, "robots"))
            continue
        if page_fr.status == 404:
            report.rejections.append(RejectionRecord(entry.url, "404"))
            continue
        if page_fr.status != 200:
            report.rejections.append(RejectionRecord(entry.url, f"error_http_{page_fr.status}"))
            continue

        report.docs_fetched += 1
        ex = extract_html(page_fr.body, page_fr.url)
        if ex is None:
            report.rejections.append(RejectionRecord(entry.url, "short"))
            continue

        doc = _make_doc(
            url=entry.url,
            source=source,
            title=ex.title or entry.title,
            text=ex.text,
            word_count=ex.word_count,
            published_at=ex.published_at or entry.published_at,
            fetched_at=now,
        )
        if corpus.is_duplicate(doc):
            report.rejections.append(RejectionRecord(entry.url, "duplicate"))
        else:
            corpus.store(doc)
            report.docs_stored += 1

    return report


def ingest_docs_source(
    source: Source,
    corpus: Corpus,
    client: httpx.Client,
    limit_per_source: int,
) -> SourceReport:
    assert source.site is not None
    report = SourceReport(source_name=source.name, feed_url=None, robots_allows=True, docs_fetched=0, docs_stored=0)
    effective_limit = min(source.limit, limit_per_source)

    if not robots_allows(source.site, client):
        report.robots_allows = False
        report.rejections.append(RejectionRecord(source.site, "robots"))
        return report

    urls = discover_sitemap_urls(source.site, source.include_prefixes, client)
    report.feed_url = source.site.rstrip("/") + "/sitemap.xml"

    if not urls:
        report.rejections.append(RejectionRecord(source.site, "no_sitemap_or_links_found"))

    already_stored = corpus.count_for_source(source.name)
    now = datetime.now(tz=UTC)

    # Consume candidates until limit STORED, not limit candidates
    for url in urls:
        if report.docs_stored + already_stored >= effective_limit:
            break

        page_fr = fetch(url, client, kind="pages")
        if page_fr.disallowed:
            report.rejections.append(RejectionRecord(url, "robots"))
            continue
        if page_fr.status == 404:
            report.rejections.append(RejectionRecord(url, "404"))
            continue
        if page_fr.status != 200:
            report.rejections.append(RejectionRecord(url, f"error_http_{page_fr.status}"))
            continue

        report.docs_fetched += 1
        ex = extract_html(page_fr.body, page_fr.url)
        if ex is None:
            report.rejections.append(RejectionRecord(url, "short"))
            continue

        doc = _make_doc(
            url=url,
            source=source,
            title=ex.title,
            text=ex.text,
            word_count=ex.word_count,
            published_at=ex.published_at,
            fetched_at=now,
        )
        if corpus.is_duplicate(doc):
            report.rejections.append(RejectionRecord(url, "duplicate"))
        else:
            corpus.store(doc)
            report.docs_stored += 1

    return report


def ingest_repo_source(
    source: Source,
    corpus: Corpus,
    client: httpx.Client,
    limit_per_source: int,
) -> SourceReport:
    assert source.github_query is not None
    report = SourceReport(source_name=source.name, feed_url="https://api.github.com/search/repositories", robots_allows=True, docs_fetched=0, docs_stored=0)
    effective_limit = min(source.limit, limit_per_source)

    # Request 2× candidates to account for short/no-readme rejections,
    # but enforce stored count so we never overshoot the limit.
    search_limit = min(100, effective_limit * 2)
    repos = search_repos(source.github_query, search_limit, client)
    now = datetime.now(tz=UTC)

    since_dt: datetime | None = None
    if source.since:
        since_dt = datetime(source.since.year, source.since.month, source.since.day, tzinfo=UTC)

    already_stored = corpus.count_for_source(source.name)

    for repo in repos:
        if report.docs_stored + already_stored >= effective_limit:
            break

        if since_dt and repo.pushed_at and repo.pushed_at < since_dt:
            continue

        readme_text = fetch_readme(repo.full_name, client)
        if not readme_text:
            report.rejections.append(RejectionRecord(repo.html_url, "no_readme"))
            continue

        # Clean README before word-counting: strip HTML, badges, bare URLs
        readme_text = clean_readme(readme_text)
        report.docs_fetched += 1
        words = readme_text.split()
        if len(words) < 200:
            report.rejections.append(RejectionRecord(repo.html_url, "short"))
            continue

        doc = _make_doc(
            url=repo.html_url,
            source=source,
            title=repo.full_name,
            text=readme_text,
            word_count=len(words),
            published_at=repo.pushed_at,
            fetched_at=now,
            license=repo.license_spdx,
        )
        if corpus.is_duplicate(doc):
            report.rejections.append(RejectionRecord(repo.html_url, "duplicate"))
        else:
            corpus.store(doc)
            report.docs_stored += 1

    return report


def ingest_source(
    source: Source,
    corpus: Corpus,
    client: httpx.Client,
    limit_per_source: int,
) -> SourceReport:
    if source.type == "article":
        return ingest_article_source(source, corpus, client, limit_per_source)
    elif source.type == "docs":
        return ingest_docs_source(source, corpus, client, limit_per_source)
    else:
        return ingest_repo_source(source, corpus, client, limit_per_source)
