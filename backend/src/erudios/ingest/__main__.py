"""
erudios/ingest/__main__.py

CLI entry point for corpus ingestion.

Usage:
    uv run python -m erudios.ingest [--limit-per-source N] [--sample] [--sources PATH] [--refresh]

Options:
    --limit-per-source N   Max documents to STORE per source (default: 60)
    --sample               Print first 300 chars of 2 docs per source for quality check
    --refresh              Bypass all caches and re-fetch everything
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

from erudios.ingest.fetch import (
    get_request_count,
    get_request_urls,
    make_client,
    reset_request_count,
    set_refresh_mode,
)
from erudios.ingest.run import RejectionRecord, SourceReport, ingest_source
from erudios.ingest.sources import load_sources
from erudios.ingest.store import _CORPUS_ROOT, Corpus

_REPORTS_DIR = Path(__file__).parent.parent.parent.parent.parent / "reports"


def _col(text: str, width: int) -> str:
    text = str(text)
    return text[:width].ljust(width)


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------


def _compute_stats(reports: list[SourceReport]) -> dict:
    """Compute aggregate corpus stats from all stored JSONL files."""
    word_counts: list[int] = []
    docs_by_source: dict[str, int] = {}
    docs_by_type: dict[str, int] = {}
    docs_under_200: int = 0

    slug_re = re.compile(r"[^a-z0-9]+")

    for r in reports:
        slug = slug_re.sub("_", r.source_name.lower()).strip("_")
        path = _CORPUS_ROOT / f"{slug}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                wc = doc.get("word_count", 0)
                word_counts.append(wc)
                if wc < 200:
                    docs_under_200 += 1
                src = doc.get("source", "unknown")
                docs_by_source[src] = docs_by_source.get(src, 0) + 1
                dt = doc.get("type") or doc.get("doc_type") or "unknown"
                docs_by_type[dt] = docs_by_type.get(dt, 0) + 1
            except (json.JSONDecodeError, KeyError):
                pass

    total = len(word_counts)
    if word_counts:
        sorted_wc = sorted(word_counts)
        n = len(sorted_wc)
        median = sorted_wc[n // 2] if n % 2 == 1 else (sorted_wc[n // 2 - 1] + sorted_wc[n // 2]) // 2
        min_wc = sorted_wc[0]
        max_wc = sorted_wc[-1]
    else:
        median = min_wc = max_wc = 0

    return {
        "total": total,
        "by_source": docs_by_source,
        "by_type": docs_by_type,
        "min_wc": min_wc,
        "median_wc": median,
        "max_wc": max_wc,
        "under_200": docs_under_200,
    }


# ---------------------------------------------------------------------------
# Print/build report
# ---------------------------------------------------------------------------


def print_report(
    reports: list[SourceReport],
    request_count: int,
    request_urls: list[str],
    sample: bool,
    refresh: bool,
) -> None:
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
    if refresh:
        print("  (--refresh: all caches bypassed)")

    # Corpus stats
    stats = _compute_stats(reports)
    print()
    print("=== Corpus Stats ===")
    print(f"  Total docs in corpus:  {stats['total']}")
    print("  Docs per type:")
    for t, n in sorted(stats["by_type"].items()):
        print(f"    {t}: {n}")
    print("  Docs per source:")
    for s, n in sorted(stats["by_source"].items()):
        print(f"    {s}: {n}")
    print(f"  word_count  min={stats['min_wc']}  median={stats['median_wc']}  max={stats['max_wc']}")
    print(f"  docs under 200 words: {stats['under_200']}")
    print()
    print("=== License Status ===")
    print("  All source licenses: needs human check")
    print()

    # URL log (only shown on rerun or when request_count is very small)
    if request_urls:
        print(f"  URLs requested ({len(request_urls)}):")
        for u in request_urls:
            print(f"    {u}")
    else:
        print("  No network requests made (full cache hit).")
    print()


def build_markdown_report(
    reports: list[SourceReport],
    request_count: int,
    stats: dict,
) -> str:
    lines = [
        "# Ingestion Report",
        f"\nGenerated: {datetime.now(tz=UTC).isoformat()}",
        f"\nNetwork requests: {request_count}",
        "",
        "| Source | Feed | Robots | Fetched | Stored | Rejected | License Status |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in reports:
        feed_ok = "ok" if r.feed_url else "missing"
        robots_ok = "ok" if r.robots_allows else "blocked"
        lines.append(
            f"| {r.source_name} | {feed_ok} | {robots_ok} "
            f"| {r.docs_fetched} | {r.docs_stored} | {r.docs_rejected} | needs human check |"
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

    lines.append("")
    lines.append("## Corpus Stats")
    lines.append(f"\n- Total docs in corpus: **{stats['total']}**")
    lines.append(f"- docs under 200 words: **{stats['under_200']}**")
    lines.append(f"- word_count: min={stats['min_wc']} median={stats['median_wc']} max={stats['max_wc']}")
    lines.append("")
    lines.append("### Docs by type")
    lines.append("| type | count |")
    lines.append("|---|---:|")
    for t, n in sorted(stats["by_type"].items()):
        lines.append(f"| {t} | {n} |")
    lines.append("")
    lines.append("### Docs by source")
    lines.append("| source | count |")
    lines.append("|---|---:|")
    for s, n in sorted(stats["by_source"].items()):
        lines.append(f"| {s} | {n} |")

    lines.append("")
    lines.append("## License status")
    lines.append("\nAll sources: **needs human check** — no license has been verified programmatically.")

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
        url_line = f"  [{source_name}] {doc.get('url', '')}\n"
        sample_line = f"  {doc.get('text', '')[:300]!r}\n"
        sys.stdout.buffer.write(url_line.encode("utf-8", errors="backslashreplace"))
        sys.stdout.buffer.write(sample_line.encode("utf-8", errors="backslashreplace"))
        sys.stdout.buffer.write(b"\n")
        sys.stdout.buffer.flush()
        count += 1
        if count >= 2:
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest corpus from sources.yml")
    parser.add_argument("--limit-per-source", type=int, default=60, metavar="N")
    parser.add_argument("--sample", action="store_true", help="Print first 300 chars of 2 docs per source")
    parser.add_argument("--refresh", action="store_true", help="Bypass all caches and re-fetch everything")
    parser.add_argument("--sources", type=Path, default=None)
    args = parser.parse_args()

    if args.refresh:
        set_refresh_mode(True)
        print("  --refresh: all caches bypassed; every request will hit the network")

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
    req_urls = get_request_urls()
    print_report(reports, req_count, req_urls, args.sample, args.refresh)

    stats = _compute_stats(reports)

    # Save markdown report
    _REPORTS_DIR.mkdir(exist_ok=True)
    md = build_markdown_report(reports, req_count, stats)
    report_path = _REPORTS_DIR / "ingest_report.md"
    report_path.write_text(md, encoding="utf-8")
    print(f"Report saved -> {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
