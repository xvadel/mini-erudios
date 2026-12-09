"""Tests for M1.1 isolated evaluation catalog preparation and verification."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_eval_catalog import (  # noqa: E402
    PROD_DB_PATH,
    PROD_META_PATH,
    prepare_eval_catalog,
)
from scripts.prepare_eval_catalog import (  # noqa: E402
    main as prepare_main,
)
from scripts.verify_eval_catalog import verify_eval_catalog  # noqa: E402


def _seed_synthetic_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a 3-doc canonical corpus, labels file, and matching split JSON."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    docs = [
        {
            "id": f"doc-{i}",
            "url": f"https://example.com/doc-{i}",
            "title": f"Technical Guide {i}",
            "source": "Test Docs",
            "type": "docs",
            "language": "en",
            "published_at": "2026-10-01T00:00:00Z",
            "fetched_at": "2026-10-02T00:00:00Z",
            "word_count": 250,
            "topics": ["python", "rag"] if i % 2 == 0 else ["llm"],
            "text": " ".join([f"Body content for guide {i}."] * 45),
        }
        for i in range(1, 4)
    ]
    (corpus_dir / "sample.jsonl").write_text(
        "\n".join(json.dumps(d) for d in docs) + "\n",
        encoding="utf-8",
    )

    labels_file = tmp_path / "topics.jsonl"
    labels_file.write_text(
        "\n".join(json.dumps({"id": d["id"], "topics": d["topics"]}) for d in docs) + "\n",
        encoding="utf-8",
    )

    split_file = tmp_path / "time_split.json"
    split_payload = {
        "metadata": {"test_ratio": 0.2, "num_users": 1},
        "users": {
            "1": {
                "user_id": 1,
                "username": "sim_eval_01",
                "is_simulated": True,
                "train_events": [
                    {
                        "id": 101,
                        "user_id": 1,
                        "doc_id": "doc-1",
                        "type": "read",
                        "ts": "2026-10-03T00:00:00Z",
                        "dwell_seconds": 90.0,
                        "value": None,
                        "score": 2.0,
                    },
                    {
                        "id": 102,
                        "user_id": 1,
                        "doc_id": "doc-2",
                        "type": "save",
                        "ts": "2026-10-04T00:00:00Z",
                        "dwell_seconds": None,
                        "value": None,
                        "score": 3.0,
                    },
                ],
                "test_events": [
                    {
                        "id": 103,
                        "user_id": 1,
                        "doc_id": "doc-3",
                        "type": "rate",
                        "ts": "2026-10-05T00:00:00Z",
                        "dwell_seconds": None,
                        "value": 5,
                        "score": 4.0,
                    }
                ],
                "train_doc_ids": ["doc-1", "doc-2"],
                "test_doc_ids": ["doc-3"],
                "test_relevant_doc_ids": ["doc-3"],
            }
        },
    }
    split_file.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    return corpus_dir, labels_file, split_file


def test_prepare_and_verify_repeated_deterministic(tmp_path: Path) -> None:
    """Repeated --force preparation yields identical counts, vocab_size, and fingerprint."""
    corpus_dir, labels_file, split_file = _seed_synthetic_workspace(tmp_path)
    eval_db = tmp_path / "eval_erudios.db"
    eval_meta = tmp_path / "eval_tfidf_index.meta.json"

    meta1 = prepare_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
    )
    res1 = verify_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
        expected_count=3,
    )
    assert res1["ok"] is True
    assert res1["docs"] == 3
    assert res1["users"] == 1
    assert res1["events"] == 3

    meta2 = prepare_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
        force=True,
    )
    assert meta2["fingerprint_sha256"] == meta1["fingerprint_sha256"]
    assert meta2["vocab_size"] == meta1["vocab_size"]
    assert meta2["n_docs"] == meta1["n_docs"] == 3


def test_existing_db_without_force_rejected(tmp_path: Path) -> None:
    """Running without --force refuses to overwrite an existing evaluation DB."""
    corpus_dir, labels_file, split_file = _seed_synthetic_workspace(tmp_path)
    eval_db = tmp_path / "eval_erudios.db"
    eval_meta = tmp_path / "eval_tfidf_index.meta.json"

    prepare_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
    )
    before_bytes = eval_db.read_bytes()

    with pytest.raises(FileExistsError):
        prepare_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=eval_db,
            eval_meta_path=eval_meta,
            force=False,
        )

    rc = prepare_main(
        [
            "--corpus-dir",
            str(corpus_dir),
            "--labels-file",
            str(labels_file),
            "--split-file",
            str(split_file),
            "--eval-db",
            str(eval_db),
            "--eval-meta",
            str(eval_meta),
        ]
    )
    assert rc == 1
    assert eval_db.read_bytes() == before_bytes


def test_verify_detects_missing_canonical_doc(tmp_path: Path) -> None:
    """Missing canonical document in eval DB triggers verification failure."""
    corpus_dir, labels_file, split_file = _seed_synthetic_workspace(tmp_path)
    eval_db = tmp_path / "eval_erudios.db"
    eval_meta = tmp_path / "eval_tfidf_index.meta.json"

    prepare_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
    )

    with sqlite3.connect(eval_db) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DELETE FROM docs WHERE id = 'doc-1'")
        conn.commit()

    with pytest.raises(ValueError, match="missing 1 canonical"):
        verify_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=eval_db,
            eval_meta_path=eval_meta,
            expected_count=3,
        )


def test_verify_detects_unexpected_eval_doc(tmp_path: Path) -> None:
    """Unexpected extra document in eval DB triggers verification failure."""
    corpus_dir, labels_file, split_file = _seed_synthetic_workspace(tmp_path)
    eval_db = tmp_path / "eval_erudios.db"
    eval_meta = tmp_path / "eval_tfidf_index.meta.json"

    prepare_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
    )

    with sqlite3.connect(eval_db) as conn:
        conn.execute(
            """
            INSERT INTO docs (id, url, title, source, type, language, published_at, fetched_at, word_count, topics)
            VALUES ('extra-doc', 'https://example.com/extra', 'Extra', 'Test', 'article', 'en', '2026-10-01T00:00:00Z', '2026-10-02T00:00:00Z', 220, '["llm"]')
            """
        )
        conn.commit()

    with pytest.raises(ValueError, match="1 unexpected doc"):
        verify_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=eval_db,
            eval_meta_path=eval_meta,
            expected_count=3,
        )


def test_verify_detects_tfidf_fingerprint_mismatch(tmp_path: Path) -> None:
    """Tampered TF-IDF fingerprint in metadata triggers verification failure."""
    corpus_dir, labels_file, split_file = _seed_synthetic_workspace(tmp_path)
    eval_db = tmp_path / "eval_erudios.db"
    eval_meta = tmp_path / "eval_tfidf_index.meta.json"

    prepare_eval_catalog(
        corpus_dir=corpus_dir,
        labels_file=labels_file,
        split_file=split_file,
        eval_db_path=eval_db,
        eval_meta_path=eval_meta,
    )

    meta = json.loads(eval_meta.read_text(encoding="utf-8"))
    meta["fingerprint_sha256"] = "0" * 64
    eval_meta.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=eval_db,
            eval_meta_path=eval_meta,
            expected_count=3,
        )


def test_production_database_and_metadata_immutability(tmp_path: Path) -> None:
    """Production DB and metadata cannot be targeted and remain byte-identical."""
    corpus_dir, labels_file, split_file = _seed_synthetic_workspace(tmp_path)

    with pytest.raises(ValueError, match="production database"):
        prepare_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=PROD_DB_PATH,
            eval_meta_path=tmp_path / "meta.json",
            force=True,
        )

    with pytest.raises(ValueError, match="production metadata"):
        prepare_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=tmp_path / "eval.db",
            eval_meta_path=PROD_META_PATH,
            force=True,
        )

    if PROD_DB_PATH.exists() and PROD_META_PATH.exists():
        prod_db_before = hashlib.sha256(PROD_DB_PATH.read_bytes()).hexdigest()
        prod_meta_before = hashlib.sha256(PROD_META_PATH.read_bytes()).hexdigest()

        prepare_eval_catalog(
            corpus_dir=corpus_dir,
            labels_file=labels_file,
            split_file=split_file,
            eval_db_path=tmp_path / "isolated_eval.db",
            eval_meta_path=tmp_path / "isolated_meta.json",
        )

        assert hashlib.sha256(PROD_DB_PATH.read_bytes()).hexdigest() == prod_db_before
        assert hashlib.sha256(PROD_META_PATH.read_bytes()).hexdigest() == prod_meta_before
