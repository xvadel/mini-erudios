"""
scripts/audit_topics.py

Prints docs per topic and lists topics with fewer than 5 docs based on data/labels/topics.jsonl.
Does NOT change taxonomy.yml.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "topics.jsonl"
TAXONOMY_PATH = PROJECT_ROOT / "data" / "taxonomy.yml"


def main() -> None:
    with TAXONOMY_PATH.open(encoding="utf-8") as f:
        tax_data = yaml.safe_load(f)
    all_topics = [t["slug"] for t in tax_data["topics"]]

    topic_counts = Counter()
    total_docs = 0

    if LABELS_PATH.exists():
        for line in LABELS_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                topics = data.get("topics", [])
                total_docs += 1
                for t in set(topics):
                    topic_counts[t] += 1
            except Exception:
                pass

    print(f"\n=== Topic Distribution (Total Labeled Docs: {total_docs}) ===")
    print(f"{'Topic Slug':<30} {'Doc Count':>10}")
    print("-" * 42)
    for topic in all_topics:
        count = topic_counts[topic]
        print(f"{topic:<30} {count:>10}")

    print("-" * 42)
    # Sorted descending
    print("\n=== Topics Sorted by Count (Descending) ===")
    for topic, count in topic_counts.most_common():
        print(f"{topic:<30} {count:>10}")

    # Low count topics (< 5)
    low_topics = [topic for topic in all_topics if topic_counts[topic] < 5]
    print(f"\n=== Topics with Fewer than 5 Docs ({len(low_topics)} total) ===")
    if low_topics:
        for t in low_topics:
            print(f"  - {t} ({topic_counts[t]} docs)")
    else:
        print("  None! All topics have 5 or more docs.")


if __name__ == "__main__":
    main()

