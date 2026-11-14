"""
scripts/tag_untagged.py

Tags all untagged documents in the corpus using the M2 topic classifier.
Writes SYSTEM tags to data/labels/topics.jsonl (provenance: mixed, not gold).
Resumable: reads existing labels from data/labels/topics.jsonl and skips already-tagged docs.
Never modifies or re-tags existing labels.
Handles provider rate limits with exponential backoff and Retry-After honouring.
Flushes after every tagged document so progress is never lost.
Updates data/corpus/*.jsonl in-place with the tagged topics.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Add project root and backend/src to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from erudios.corpus.schema import Document  # noqa: E402
from erudios.corpus.tagging import tag  # noqa: E402
from erudios.llm.client import load_dotenv, make_client  # noqa: E402

load_dotenv()

LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "topics.jsonl"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"


def load_existing_labels() -> dict[str, list[str]]:
    """Load existing labels mapping: doc_id -> list of topics."""
    labels: dict[str, list[str]] = {}
    if not LABELS_PATH.exists():
        return labels
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if "id" in data and "topics" in data:
                    labels[data["id"]] = data["topics"]
            except Exception:
                pass
    return labels


def load_corpus_documents() -> dict[str, Document]:
    """Load all unique documents from data/corpus/*.jsonl."""
    docs: dict[str, Document] = {}
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = Document.model_validate_json(line)
                    # Keep latest fetched document if duplicate ID
                    if doc.id not in docs or doc.fetched_at > docs[doc.id].fetched_at:
                        docs[doc.id] = doc
                except Exception as exc:
                    print(f"Warning: failed to parse doc in {path.name}: {exc}")
    return docs


def update_corpus_files_with_topics(all_labels: dict[str, list[str]]) -> None:
    """Update data/corpus/*.jsonl in-place with topics from all_labels."""
    print("\nUpdating data/corpus/*.jsonl with tagged topics...")
    total_updated = 0
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        file_updated = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                doc_id = data.get("id")
                if doc_id in all_labels:
                    data["topics"] = all_labels[doc_id]
                    file_updated += 1
                new_lines.append(json.dumps(data, ensure_ascii=False))
            except Exception:
                new_lines.append(line)
        path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        total_updated += file_updated
        print(f"  {path.name}: updated topics for {file_updated} records")
    print(f"Finished updating corpus files ({total_updated} total records updated).")


def main() -> None:
    existing_labels = load_existing_labels()
    print(f"Found {len(existing_labels)} already-tagged documents in {LABELS_PATH}.")

    corpus_docs = load_corpus_documents()
    print(f"Found {len(corpus_docs)} unique documents across corpus.")

    untagged = [doc for doc_id, doc in corpus_docs.items() if doc_id not in existing_labels]
    print(f"Documents needing tags: {len(untagged)}")

    if not untagged:
        print("All documents are already tagged! Nothing to do.")
        update_corpus_files_with_topics(existing_labels)
        return

    client = make_client()
    request_delay = float(os.getenv("TAGGING_REQUEST_DELAY", "4.0"))

    # Open labels file in append mode with autoflush
    with LABELS_PATH.open("a", encoding="utf-8") as out_f:
        for idx, doc in enumerate(untagged, start=1):
            if idx > 1 and request_delay > 0:
                time.sleep(request_delay)

            # Retry loop with exponential backoff on provider rate limits or errors
            backoff = 5.0
            topics = []
            for attempt in range(5):
                try:
                    topics = tag(doc, client, prompt_version="v1")
                    break
                except Exception as exc:
                    # Honour Retry-After if attached to HTTP response or exception
                    retry_after = getattr(exc, "retry_after", None)
                    if retry_after is None and hasattr(exc, "response"):
                        resp = getattr(exc, "response")
                        val = resp.headers.get("Retry-After") if resp and hasattr(resp, "headers") else None
                        if val:
                            try:
                                retry_after = float(val)
                            except ValueError:
                                pass

                    if retry_after is not None:
                        wait_time = min(max(float(retry_after), 1.0), 60.0)
                        print(f"  [Attempt {attempt + 1}/5 rate-limited: Retry-After specified {wait_time:.1f}s]")
                    else:
                        wait_time = min(backoff * (2**attempt), 60.0)
                        print(f"  [Attempt {attempt + 1}/5 failed for doc {doc.id[:8]}: {exc}. Backing off {wait_time:.1f}s...]")
                    time.sleep(wait_time)

            # Record label
            record = {
                "id": doc.id,
                "title": doc.title,
                "source": doc.source,
                "topics": topics,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            existing_labels[doc.id] = topics

            title_preview = (doc.title[:45] + "...") if len(doc.title) > 45 else doc.title
            print(f"[{idx}/{len(untagged)}] ({doc.source}) '{title_preview}' -> {topics}")

    print("\nAll untagged documents have been successfully tagged!")
    update_corpus_files_with_topics(existing_labels)


if __name__ == "__main__":
    main()

