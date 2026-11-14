from datetime import UTC, datetime

import pytest
from erudios.corpus.schema import Document
from erudios.ingest import store as store_mod


def test_corpus_store_and_deduplication(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod, "_CORPUS_ROOT", tmp_path / "corpus")

    corpus = store_mod.Corpus()
    now = datetime.now(tz=UTC)
    words = "word " * 220

    doc1 = Document.from_text(
        url="https://example.com/doc1",
        source="My Source",
        doc_type="article",
        title="Doc 1",
        language="en",
        published_at=now,
        fetched_at=now,
        text=words,
    )

    # First store succeeds
    assert corpus.store(doc1) is True
    assert corpus.count() == 1

    # Second store of same doc fails (duplicate content hash)
    assert corpus.is_duplicate(doc1) is True
    assert corpus.store(doc1) is False
    assert corpus.count() == 1

    # New Corpus instance (simulating subsequent run) detects existing doc
    corpus2 = store_mod.Corpus()
    assert corpus2.is_duplicate(doc1) is True
    assert corpus2.count() == 1

    # Different content succeeds
    doc2 = Document.from_text(
        url="https://example.com/doc2",
        source="My Source",
        doc_type="article",
        title="Doc 2",
        language="en",
        published_at=now,
        fetched_at=now,
        text="different " * 220,
    )
    assert corpus2.store(doc2) is True
    assert corpus2.count() == 2


def test_corpus_no_id_duplicates_in_file(tmp_path, monkeypatch) -> None:
    """
    Corpus.store() must skip a document whose *id* is already in the target
    per-source JSONL file, even if it somehow has a different content_hash.
    This prevents the same URL from being appended twice across repeated ingest
    runs (the bug that created 239 rows for 209 unique docs).
    """
    monkeypatch.setattr(store_mod, "_CORPUS_ROOT", tmp_path / "corpus")

    corpus = store_mod.Corpus()
    now = datetime.now(tz=UTC)

    doc = Document.from_text(
        url="https://example.com/page",
        source="Test Source",
        doc_type="article",
        title="A Page",
        language="en",
        published_at=now,
        fetched_at=now,
        text="word " * 220,
    )

    # First store succeeds
    assert corpus.store(doc) is True

    # Simulate a new Corpus instance (new run) loading the existing file
    corpus2 = store_mod.Corpus()

    # Try to store a doc with the SAME id but different content (content_hash differs)
    # Corpus2 hasn't seen this content_hash yet, but the id is in the file
    doc_same_id_diff_content = Document.from_text(
        url="https://example.com/page",
        source="Test Source",
        doc_type="article",
        title="A Page — updated",
        language="en",
        published_at=now,
        fetched_at=now,
        text="different_word " * 220,
    )
    # Manually set the id to match the original doc to test id-level guard
    object.__setattr__(doc_same_id_diff_content, "id", doc.id)

    # Must be rejected because id is already in the file
    assert corpus2.store(doc_same_id_diff_content) is False

    # File must still have exactly 1 row
    jsonl = tmp_path / "corpus" / "test_source.jsonl"
    rows = [line for line in jsonl.read_text().splitlines() if line.strip()]
    assert len(rows) == 1, f"Expected 1 row, got {len(rows)}"


def test_corpus_rows_equal_unique_ids() -> None:
    """
    Regression test: data/corpus/*.jsonl must have no duplicate doc ids.
    Total rows across all files must equal the number of unique ids.
    """
    import json
    from collections import Counter
    from pathlib import Path

    corpus_dir = Path(__file__).resolve().parents[4] / "data" / "corpus"
    if not corpus_dir.exists():
        pytest.skip("data/corpus/ not present in this environment")

    all_ids: list[str] = []
    for f in sorted(corpus_dir.glob("*.jsonl")):
        if f.name.startswith("."):
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            all_ids.append(json.loads(line)["id"])

    id_counts = Counter(all_ids)
    dup_ids = [i for i, n in id_counts.items() if n > 1]
    assert not dup_ids, (
        f"Found {len(dup_ids)} duplicated doc ids in data/corpus/*.jsonl:\n"
        + "\n".join(f"  {i} (×{id_counts[i]})" for i in dup_ids[:10])
    )
