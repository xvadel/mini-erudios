"""
scripts/verify_eval_catalog.py

M1.1: Read-only verification of the isolated evaluation catalog (data/eval_erudios.db)
and TF-IDF metadata (data/eval_tfidf_index.meta.json).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_SRC = REPO_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_eval_catalog import (  # noqa: E402
    DEFAULT_CORPUS_DIR,
    DEFAULT_EVAL_DB,
    DEFAULT_EVAL_META,
    DEFAULT_LABELS_FILE,
    DEFAULT_SPLIT_FILE,
    compute_tfidf_fingerprint,
    load_canonical_corpus,
)


def verify_eval_catalog(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    labels_file: Path = DEFAULT_LABELS_FILE,
    split_file: Path = DEFAULT_SPLIT_FILE,
    eval_db_path: Path = DEFAULT_EVAL_DB,
    eval_meta_path: Path = DEFAULT_EVAL_META,
    expected_count: int = 209,
) -> dict[str, Any]:
    """Verify isolated evaluation DB, split integrity, and TF-IDF fingerprint (read-only)."""
    from erudios.recsys.cb import build_tfidf, reset_global_index

    if not eval_db_path.exists():
        raise FileNotFoundError(f"Evaluation DB not found: {eval_db_path}")
    if not eval_meta_path.exists():
        raise FileNotFoundError(f"Evaluation TF-IDF metadata not found: {eval_meta_path}")
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    canonical_docs = load_canonical_corpus(corpus_dir, labels_file)
    canonical_ids = set(canonical_docs.keys())
    if len(canonical_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} canonical corpus documents, found {len(canonical_ids)}"
        )

    conn = sqlite3.connect(f"file:{eval_db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        db_rows = [dict(r) for r in conn.execute("SELECT * FROM docs ORDER BY id").fetchall()]
        db_ids = {str(r["id"]) for r in db_rows}

        missing = sorted(canonical_ids - db_ids)
        extra = sorted(db_ids - canonical_ids)
        if missing:
            raise ValueError(f"Evaluation DB missing {len(missing)} canonical doc(s): {missing[:5]}")
        if extra:
            raise ValueError(f"Evaluation DB has {len(extra)} unexpected doc(s): {extra[:5]}")
        if len(db_rows) != expected_count:
            raise ValueError(f"Expected {expected_count} DB docs, found {len(db_rows)}")

        # Verify split users, events, and doc references
        split_data = json.loads(split_file.read_text(encoding="utf-8"))
        split_users = split_data.get("users", {})
        expected_user_ids = {int(u["user_id"]) for u in split_users.values()}
        expected_event_count = sum(
            len(u.get("train_events", [])) + len(u.get("test_events", []))
            for u in split_users.values()
        )
        split_doc_ids = {
            str(did)
            for u in split_users.values()
            for did in (
                u.get("train_doc_ids", [])
                + u.get("test_doc_ids", [])
                + u.get("test_relevant_doc_ids", [])
            )
        }
        missing_split_docs = sorted(split_doc_ids - db_ids)
        if missing_split_docs:
            raise ValueError(
                f"Split references {len(missing_split_docs)} missing doc(s): {missing_split_docs[:5]}"
            )

        db_user_ids = {int(r["id"]) for r in conn.execute("SELECT id FROM users").fetchall()}
        if db_user_ids != expected_user_ids:
            raise ValueError(
                f"Evaluation DB users mismatch: expected {len(expected_user_ids)}, found {len(db_user_ids)}"
            )

        db_event_count = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        if db_event_count != expected_event_count:
            raise ValueError(
                f"Evaluation DB events mismatch: expected {expected_event_count}, found {db_event_count}"
            )
    finally:
        conn.close()

    # Verify TF-IDF representation (title + topics, matching repo.list_docs()) and fingerprint
    meta = json.loads(eval_meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_representation") != "title+topics":
        raise ValueError(
            f"Unexpected feature_representation: {meta.get('feature_representation')!r}"
        )

    reset_global_index()
    idx = build_tfidf(db_rows)
    actual_fp = compute_tfidf_fingerprint(idx)

    if len(idx.doc_ids) != expected_count or int(meta.get("n_docs", -1)) != expected_count:
        raise ValueError(
            f"TF-IDF doc count mismatch: index={len(idx.doc_ids)}, meta={meta.get('n_docs')}"
        )
    if len(idx.vocabulary) != int(meta.get("vocab_size", -1)):
        raise ValueError(
            f"TF-IDF vocab_size mismatch: index={len(idx.vocabulary)}, meta={meta.get('vocab_size')}"
        )
    if actual_fp != meta.get("fingerprint_sha256"):
        raise ValueError(
            f"TF-IDF fingerprint mismatch: actual={actual_fp}, meta={meta.get('fingerprint_sha256')}"
        )

    return {
        "ok": True,
        "docs": len(db_rows),
        "users": len(db_user_ids),
        "events": db_event_count,
        "vocab_size": len(idx.vocabulary),
        "fingerprint_sha256": actual_fp,
        "feature_representation": meta["feature_representation"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify isolated canonical evaluation DB and TF-IDF metadata (M1.1)."
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--labels-file", type=Path, default=DEFAULT_LABELS_FILE)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--eval-db", type=Path, default=DEFAULT_EVAL_DB)
    parser.add_argument("--eval-meta", type=Path, default=DEFAULT_EVAL_META)
    parser.add_argument("--expected-count", type=int, default=209)
    args = parser.parse_args(argv)

    try:
        res = verify_eval_catalog(
            corpus_dir=args.corpus_dir,
            labels_file=args.labels_file,
            split_file=args.split_file,
            eval_db_path=args.eval_db,
            eval_meta_path=args.eval_meta,
            expected_count=args.expected_count,
        )
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        print(f"VERIFY FAILED: {exc}", file=sys.stderr)
        return 1

    print("[PASS] Isolated Evaluation Catalog Verified:")
    print(f"  Docs        : {res['docs']}")
    print(f"  Users/Events: {res['users']} users / {res['events']} events")
    print(f"  TF-IDF      : vocab={res['vocab_size']} ({res['feature_representation']})")
    print(f"  Fingerprint : {res['fingerprint_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
