"""
erudios/ingest/__main__.py

CLI entry point for corpus ingestion.

Usage:
    uv run python -m erudios.ingest [--limit-per-source N] [--sample] [--sources PATH]

Options:
    --limit-per-source N   Max documents to store per source (default: 60)
    --sample               Print first 300 chars of 2 docs per source for quality check
    --sources PATH         Path to sources.yml (default: data/sources.yml)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

from erudios.ingest.fetch import get_request_count, make_client, reset_request_count
from erudios.ingest.run import RejectionRecord, SourceReport, ingest_source
from erudios.ingest.sources import load_sources
from erudios.ingest.store import _CORPUS_ROOT, Corpus

_REPORTS_DIR = Path(__file__).parent.parent.parent.parent.parent / "reports"


def _col(text: str, width: int) -> str:
    text = str(text)
    return text[:width].ljust(width)


def print_report(reports: list[SourceReport], request_count: int, sample: bool) -> None:
    header = (
        f"{'Source':<35} {'Feed':<8} {'Robots':<8} "
        f"{'Fetched':>8} {'Stored':>7} {'Rejected':>9}"
    )
    sep = "-" * len(header)
    print()
    print("=== Ingestion Report ===")
    print(sep)
    print(header)
    print(sep)
    for r in reports:
        feed_ok = "found" if r.feed_url else "missing"
        robots_ok = "ok" if r.robots_allows else "blocked"
        print(
            f"{r.source_name:<35} {feed_ok:<8} {robots_ok:<8} "
            f"{r.docs_fetched:>8} {r.docs_stored:>7} {r.docs_rejected:>9}"
        )
        for rej in r.rejections:
            print(f"    -> [{rej.reason}] {rej.url[:80]}")
    print(sep)
    total_stored = sum(r.docs_stored for r in reports)
    total_rejected = sum(r.docs_rejected for r in reports)
    print(f"  Total stored: {total_stored}  |  Total rejected: {total_rejected}  |  network requests: {request_count}")
    print()


def build_markdown_report(reports: list[SourceReport], request_count: int) -> str:
    lines = [
        "# Ingestion Report",
        f"\nGenerated: {datetime.now(tz=UTC).isoformat()}",
        f"\nNetwork requests: {request_count}",
        "",
        "| Source | Feed | Robots | Fetched | Stored | Rejected |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in reports:
        feed_ok = "✓" if r.feed_url else "✗"
        robots_ok = "✓" if r.robots_allows else "blocked"
        lines.append(
            f"| {r.source_name} | {feed_ok} `{r.feed_url or '—'}` | {robots_ok} "
            f"| {r.docs_fetched} | {r.docs_stored} | {r.docs_rejected} |"
        )

    lines.append("")
    lines.append("## Rejection details")
    for r in reports:
        if not r.rejections:
            continue
        lines.append(f"\n### {r.source_name}")
        lines.append("| URL | Reason |")
        lines.append("|---|---|")
        for rej in r.rejections:
            lines.append(f"| `{rej.url[:100]}` | {rej.reason} |")

    return "\n".join(lines) + "\n"


def print_sample(source_name: str) -> None:
    """Print first 300 chars of up to 2 docs from the source's JSONL file."""
    slug = re.sub(r"[^a-z0-9]+", "_", source_name.lower()).strip("_")
    path = _CORPUS_ROOT / f"{slug}.jsonl"
    if not path.exists():
        return
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        print(f"  [{source_name}] {doc.get('url', '')}")
        print(f"  {doc.get('text', '')[:300]!r}")
        print()
        count += 1
        if count >= 2:
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest corpus from sources.yml")
    parser.add_argument("--limit-per-source", type=int, default=60, metavar="N")
    parser.add_argument("--sample", action="store_true", help="Print first 300 chars of 2 docs per source")
    parser.add_argument("--sources", type=Path, default=None)
    args = parser.parse_args()

    sources = load_sources(args.sources) if args.sources else load_sources()
    corpus = Corpus()
    client = make_client()
    reset_request_count()

    reports: list[SourceReport] = []
    for src in sources:
        print(f"  ingesting: {src.name} ...", flush=True)
        try:
            report = ingest_source(src, corpus, client, args.limit_per_source)
        except Exception as exc:
            print(f"  ERROR in {src.name}: {exc}", file=sys.stderr)
            traceback.print_exc()
            report = SourceReport(
                source_name=src.name,
                feed_url=None,
                robots_allows=True,
                docs_fetched=0,
                docs_stored=0,
                rejections=[RejectionRecord(str(src.site or src.github_query), f"exception: {exc}")],
            )
        reports.append(report)

        if args.sample:
            print_sample(src.name)

    req_count = get_request_count()
    print_report(reports, req_count, args.sample)

    # Save markdown report
    _REPORTS_DIR.mkdir(exist_ok=True)
    md = build_markdown_report(reports, req_count)
    report_path = _REPORTS_DIR / "ingest_report.md"
    report_path.write_text(md, encoding="utf-8")
    print(f"Report saved -> {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
