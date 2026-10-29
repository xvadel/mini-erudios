from datetime import UTC, datetime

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
