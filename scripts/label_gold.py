"""
scripts/label_gold.py

Interactive terminal labelling tool for creating gold-standard topic labels.

Usage
-----
    uv run python scripts/label_gold.py

Reads
-----
- data/labels/gold_sample_ids.json  — ordered list of doc ids to label
- data/corpus/*.jsonl               — full corpus (deduplicated by id)
- data/taxonomy.yml                 — closed topic taxonomy
- data/labels/gold_topics.jsonl     — existing gold labels (for resumability)

Writes
------
- data/labels/gold_topics.jsonl ONLY (append, flush after every doc)

Behaviour
---------
- Shows: title, source, first 300 words of text. Never shows existing LLM tags
  or any existing label.
- Lists the 25 taxonomy topics numbered 1-25.
- Accepts: space- or comma-separated numbers (1-4 topics), or:
    n / none   — none of the taxonomy topics (saves empty list)
    s / skip   — skip this doc (not saved, offered again at end of session)
    b / back   — go back one doc (re-labels the previous doc)
    q / quit   — save progress and exit
- Saves after every accepted label.
- Resumable: already-labelled doc ids are skipped on startup.
- Guard: raises RuntimeError if gold_topics.jsonl is opened for writing from
  any module other than this one (enforced via GOLD_WRITER_MODULE env var).
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

GOLD_SAMPLE_PATH = PROJECT_ROOT / "data" / "labels" / "gold_sample_ids.json"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
TAXONOMY_PATH = PROJECT_ROOT / "data" / "taxonomy.yml"
GOLD_LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "gold_topics.jsonl"

# Sentinel env var so the guard test can detect foreign writes
_THIS_MODULE = "label_gold"
_WRITER_ENV_VAR = "GOLD_WRITER_MODULE"

MIN_TOPICS = 1
MAX_TOPICS = 4
PREVIEW_WORDS = 300


# ---------------------------------------------------------------------------
# Guard: only this module may open gold_topics.jsonl for writing
# ---------------------------------------------------------------------------

def _assert_writer_identity() -> None:
    """
    Raise RuntimeError if the current process claims to be a writer but is
    not authorised.  Called once at startup when we are about to write.
    The test sets GOLD_WRITER_MODULE to something else to trigger the guard.
    """
    declared = os.environ.get(_WRITER_ENV_VAR, _THIS_MODULE)
    if declared != _THIS_MODULE:
        raise RuntimeError(
            f"gold_topics.jsonl may only be written by '{_THIS_MODULE}' "
            f"but GOLD_WRITER_MODULE is set to '{declared}'."
        )


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_taxonomy() -> list[dict]:
    with TAXONOMY_PATH.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["topics"]  # list of {slug, label}


def _load_corpus() -> dict[str, dict]:
    """Load deduplicated corpus: id -> doc dict."""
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


def _load_already_labelled() -> set[str]:
    """Return set of doc ids already in gold_topics.jsonl."""
    labelled: set[str] = set()
    if GOLD_LABELS_PATH.exists():
        for line in GOLD_LABELS_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                labelled.add(json.loads(line)["id"])
            except Exception:
                pass
    return labelled


def _load_sample_ids() -> list[str]:
    if not GOLD_SAMPLE_PATH.exists():
        print(f"ERROR: {GOLD_SAMPLE_PATH} not found.")
        print("Run:  uv run python scripts/make_gold_sample.py")
        sys.exit(1)
    return json.loads(GOLD_SAMPLE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _first_n_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n])


def _print_taxonomy(topics: list[dict]) -> None:
    print("\nTopics (enter 1-4 numbers, space- or comma-separated):")
    for i, t in enumerate(topics, start=1):
        print(f"  {i:>2}. {t['label']}  ({t['slug']})")
    print()


def _print_doc(doc: dict, index: int, total: int) -> None:
    sep = "─" * 70
    print(f"\n{sep}")
    print(f"Doc {index}/{total}")
    print(f"  Title : {doc.get('title', '(no title)')}")
    print(f"  Source: {doc.get('source', '(unknown)')}")
    print(f"  Words : {doc.get('word_count', '?')}")
    print(sep)
    preview = _first_n_words(doc.get("text", ""), PREVIEW_WORDS)
    print(preview)
    print(sep)


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def _parse_input(raw: str, num_topics: int) -> tuple[str, list[int]] | tuple[str, None]:
    """
    Returns (action, indices) where action is one of:
      'label'  -> indices is a list of 1-based ints
      'none'   -> indices is []
      'skip'   -> indices is None
      'back'   -> indices is None
      'quit'   -> indices is None
      'error'  -> indices is None  (bad input, re-prompt)
    """
    raw = raw.strip().lower()
    if raw in ("n", "none"):
        return "none", []
    if raw in ("s", "skip"):
        return "skip", None
    if raw in ("b", "back"):
        return "back", None
    if raw in ("q", "quit"):
        return "quit", None

    # Parse numbers
    raw_nums = raw.replace(",", " ").split()
    nums: list[int] = []
    for tok in raw_nums:
        try:
            n = int(tok)
        except ValueError:
            print(f"  '{tok}' is not a number. Enter numbers, 'n', 's', 'b', or 'q'.")
            return "error", None
        if not (1 <= n <= num_topics):
            print(f"  {n} is out of range (1-{num_topics}).")
            return "error", None
        if n not in nums:
            nums.append(n)

    if not nums:
        print("  Please enter at least one topic number.")
        return "error", None
    if len(nums) > MAX_TOPICS:
        print(f"  Maximum {MAX_TOPICS} topics. You entered {len(nums)}.")
        return "error", None

    return "label", nums


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def _write_label(doc_id: str, topics: list[str]) -> None:
    _assert_writer_identity()
    record = {
        "id": doc_id,
        "topics": topics,
        "label_source": "human",
        "labelled_at": datetime.now(UTC).isoformat(),
    }
    with GOLD_LABELS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    sample_ids = _load_sample_ids()
    corpus = _load_corpus()
    taxonomy = _load_taxonomy()
    already_labelled = _load_already_labelled()

    # Build ordered list of docs to label (skipping already done)
    todo: list[tuple[str, dict]] = []
    missing: list[str] = []
    for doc_id in sample_ids:
        if doc_id in already_labelled:
            continue
        doc = corpus.get(doc_id)
        if doc is None:
            missing.append(doc_id)
            continue
        todo.append((doc_id, doc))

    if missing:
        print(f"Warning: {len(missing)} sampled ids not found in corpus: {missing[:3]}...")

    total = len(sample_ids)
    done_count = len(already_labelled)
    remaining = todo

    print("\n=== Gold Labelling Tool ===")
    print(f"Sample size : {total}")
    print(f"Already done: {done_count}")
    print(f"To label    : {len(remaining)}")
    print("\nCommands: numbers (1-4 topics)  |  n=none  |  s=skip  |  b=back  |  q=quit")

    if not remaining:
        print("\nAll docs in the sample have been labelled! Nothing to do.")
        return

    _print_taxonomy(taxonomy)

    cursor = 0
    skipped_session: list[tuple[str, dict]] = []
    # We may need to go back, so keep a history of completed labels for the session
    # history: list of (doc_id, topics) so we can re-do the previous one
    session_history: list[tuple[str, list[str]]] = []

    while True:
        if cursor >= len(remaining):
            current_labelled = _load_already_labelled()
            unlabelled_skipped = [item for item in skipped_session if item[0] not in current_labelled]
            if unlabelled_skipped:
                print(f"\nRe-offering {len(unlabelled_skipped)} skipped document(s)...")
                remaining = unlabelled_skipped
                skipped_session = []
                cursor = 0
                continue
            break

        doc_id, doc = remaining[cursor]
        current_labelled = _load_already_labelled()
        _print_doc(doc, len(current_labelled) + 1, total)

        while True:
            try:
                raw = input("Topics> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nInterrupted. Progress saved.")
                return

            action, indices = _parse_input(raw, len(taxonomy))

            if action == "error":
                continue

            if action == "quit":
                print("Progress saved. Run again to continue.")
                return

            if action == "skip":
                print("  Skipped (will be offered again at end of session).")
                if (doc_id, doc) not in skipped_session:
                    skipped_session.append((doc_id, doc))
                cursor += 1
                break

            if action == "back":
                if cursor == 0 and not session_history:
                    print("  Nothing to go back to.")
                    continue
                # Move cursor back
                cursor = max(0, cursor - 1)
                print("  Going back to previous doc.")
                break

            if action == "none":
                chosen_topics: list[str] = []
                print("  Saved: [] (none)")
                _write_label(doc_id, chosen_topics)
                session_history.append((doc_id, chosen_topics))
                cursor += 1
                break

            # action == "label"
            assert indices is not None
            chosen_topics = [taxonomy[i - 1]["slug"] for i in indices]
            print(f"  Saved: {chosen_topics}")
            _write_label(doc_id, chosen_topics)
            session_history.append((doc_id, chosen_topics))
            cursor += 1
            break

    total_now = len(_load_already_labelled())
    print(f"\nAll remaining docs labelled! Total in gold_topics.jsonl: {total_now}")


if __name__ == "__main__":
    main()

