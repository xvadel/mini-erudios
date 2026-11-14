"""
scripts/make_gold_sample.py

Stratified sample of 40 docs from the deduplicated corpus for hand-labelling.

Algorithm
---------
1. Load all corpus JSONL files; deduplicate by id (keep latest fetched_at).
2. Discard docs with word_count < 300.
3. Group remaining docs by source (i.e. the JSONL filename, not the doc's
   ``source`` field, so the sample is spread across ingest sources).
4. Round-robin across sources with SEED=42 until 40 docs are collected.
5. Write data/labels/gold_sample_ids.json  — a list of doc ids in sample order.

Output: data/labels/gold_sample_ids.json
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
OUTPUT_PATH = PROJECT_ROOT / "data" / "labels" / "gold_sample_ids.json"

SEED = 42
SAMPLE_SIZE = 40
MIN_WORD_COUNT = 300


def load_deduplicated_corpus() -> dict[str, dict]:
    """Load all corpus docs, deduplicate by id (latest fetched_at wins)."""
    docs: dict[str, dict] = {}
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        if path.name.startswith("."):
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                    doc_id = doc.get("id")
                    if not doc_id:
                        continue
                    if doc_id not in docs or doc.get("fetched_at", "") > docs[doc_id].get("fetched_at", ""):
                        docs[doc_id] = doc
                except Exception:
                    pass
    return docs


def group_by_source_file(docs: dict[str, dict]) -> dict[str, list[dict]]:
    """Group docs by their originating JSONL filename (ingest source)."""
    by_source: dict[str, list[dict]] = {}
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        if path.name.startswith("."):
            continue
        source_key = path.stem  # e.g. "chip_huyen"
        seen_in_file: set[str] = set()
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                    doc_id = doc.get("id")
                    if not doc_id:
                        continue
                    # Only include the canonical (deduplicated) version
                    if doc_id in docs and doc_id not in seen_in_file:
                        by_source.setdefault(source_key, []).append(docs[doc_id])
                        seen_in_file.add(doc_id)
                except Exception:
                    pass
    return by_source


def main() -> None:
    all_docs = load_deduplicated_corpus()
    print(f"Loaded {len(all_docs)} unique docs from corpus.")

    # Filter by minimum word count
    eligible = {k: v for k, v in all_docs.items() if (v.get("word_count") or 0) >= MIN_WORD_COUNT}
    print(f"Eligible docs (word_count >= {MIN_WORD_COUNT}): {len(eligible)}")

    # Group by source file and shuffle within each source
    rng = random.Random(SEED)
    by_source = group_by_source_file(eligible)
    for source_key in by_source:
        rng.shuffle(by_source[source_key])

    print(f"Sources with eligible docs: {len(by_source)}")
    for src, docs_list in sorted(by_source.items()):
        print(f"  {src}: {len(docs_list)} docs")

    # Round-robin across sources
    source_keys = sorted(by_source.keys())
    iterators = {k: iter(v) for k, v in by_source.items()}
    sampled: list[str] = []
    sampled_set: set[str] = set()

    while len(sampled) < SAMPLE_SIZE:
        made_progress = False
        for key in source_keys:
            if len(sampled) >= SAMPLE_SIZE:
                break
            it = iterators.get(key)
            if it is None:
                continue
            try:
                doc = next(it)
                doc_id = doc["id"]
                if doc_id not in sampled_set:
                    sampled.append(doc_id)
                    sampled_set.add(doc_id)
                    made_progress = True
            except StopIteration:
                iterators.pop(key, None)
        if not made_progress:
            break  # ran out of eligible docs across all sources

    if len(sampled) < SAMPLE_SIZE:
        print(f"Warning: could only collect {len(sampled)} docs (fewer than {SAMPLE_SIZE} eligible).")
    else:
        print(f"Sampled {len(sampled)} docs across {len(source_keys)} sources.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(sampled, indent=2), encoding="utf-8")
    print(f"Written: {OUTPUT_PATH}")

    # Print summary table
    print("\nSample breakdown by source:")
    source_counts: dict[str, int] = {}
    for doc_id in sampled:
        doc = all_docs[doc_id]
        # Determine which file this doc belongs to (first file it appears in)
        for path in sorted(CORPUS_DIR.glob("*.jsonl")):
            if path.name.startswith("."):
                continue
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        d = json.loads(line.strip())
                        if d.get("id") == doc_id:
                            source_counts[path.stem] = source_counts.get(path.stem, 0) + 1
                            raise StopIteration
                    except StopIteration:
                        break
                    except Exception:
                        pass

    for src, cnt in sorted(source_counts.items()):
        print(f"  {src}: {cnt}")


if __name__ == "__main__":
    main()

