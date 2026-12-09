"""
scripts/prepare_eval_catalog.py

M1.1: Build an isolated, canonical evaluation SQLite database (data/eval_erudios.db)
and matching TF-IDF metadata (data/eval_tfidf_index.meta.json) containing exactly
the 209 canonical corpus documents and the simulated split users/events from
data/splits/time_split.json.

Safety rules:
- Never modifies or deletes data/erudios.db.
- Never overwrites data/tfidf_index.meta.json.
- Never regenerates data/splits/time_split.json.
- Requires --force to replace an existing evaluation database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_SRC = REPO_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

DEFAULT_CORPUS_DIR = REPO_ROOT / "data" / "corpus"
DEFAULT_LABELS_FILE = REPO_ROOT / "data" / "labels" / "topics.jsonl"
DEFAULT_SPLIT_FILE = REPO_ROOT / "data" / "splits" / "time_split.json"
DEFAULT_EVAL_DB = REPO_ROOT / "data" / "eval_erudios.db"
DEFAULT_EVAL_META = REPO_ROOT / "data" / "eval_tfidf_index.meta.json"
PROD_DB_PATH = REPO_ROOT / "data" / "erudios.db"
PROD_META_PATH = REPO_ROOT / "data" / "tfidf_index.meta.json"


def _load_labels_map(labels_file: Path) -> dict[str, list[str]]:
    labels_map: dict[str, list[str]] = {}
    if not labels_file.exists():
        return labels_map
    for line in labels_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "id" in obj and "topics" in obj:
            labels_map[str(obj["id"])] = list(obj["topics"])
    return labels_map


def load_canonical_corpus(
    corpus_dir: Path,
    labels_file: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load deduplicated canonical documents from corpus/*.jsonl."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    labels_map = _load_labels_map(labels_file) if labels_file is not None else {}
    docs: dict[str, dict[str, Any]] = {}
    for path in sorted(corpus_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_id = str(doc["id"])
            if doc_id in labels_map and not doc.get("topics"):
                doc["topics"] = labels_map[doc_id]
            docs[doc_id] = doc
    return docs


def compute_tfidf_fingerprint(idx: Any) -> str:
    """Compute deterministic SHA-256 fingerprint of sorted vocabulary IDF values."""
    vocab_str = json.dumps(
        {k: round(float(idx.idf[v]), 6) for k, v in sorted(idx.vocabulary.items())},
        sort_keys=True,
    )
    return hashlib.sha256(vocab_str.encode("utf-8")).hexdigest()


def prepare_eval_catalog(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    labels_file: Path = DEFAULT_LABELS_FILE,
    split_file: Path = DEFAULT_SPLIT_FILE,
    eval_db_path: Path = DEFAULT_EVAL_DB,
    eval_meta_path: Path = DEFAULT_EVAL_META,
    force: bool = False,
) -> dict[str, Any]:
    """Create isolated evaluation DB and TF-IDF metadata without touching production files."""
    from erudios.db import repo
    from erudios.recsys.cb import build_tfidf, reset_global_index

    resolved_eval_db = eval_db_path.resolve()
    resolved_eval_meta = eval_meta_path.resolve()
    if resolved_eval_db == PROD_DB_PATH.resolve():
        raise ValueError("Refusing to write to production database data/erudios.db")
    if resolved_eval_meta == PROD_META_PATH.resolve():
        raise ValueError("Refusing to overwrite production metadata data/tfidf_index.meta.json")

    if resolved_eval_db.exists() and not force:
        raise FileExistsError(
            f"Evaluation DB already exists at {resolved_eval_db}. Pass --force to replace it."
        )

    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    canonical_docs = load_canonical_corpus(corpus_dir, labels_file)
    if not canonical_docs:
        raise ValueError(f"No canonical documents found in {corpus_dir}")

    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    split_users = split_data.get("users", {})

    # Validate every doc referenced in split exists in canonical corpus
    for uid_str, uinfo in split_users.items():
        for ev in uinfo.get("train_events", []) + uinfo.get("test_events", []):
            did = str(ev["doc_id"])
            if did not in canonical_docs:
                raise ValueError(
                    f"Split user {uid_str} references non-canonical doc_id {did!r}"
                )

    # Remove existing eval DB + WAL sidecars only when --force is set
    if resolved_eval_db.exists():
        repo.reset_conn()
        for suffix in ("", "-wal", "-shm"):
            sidecar = Path(str(resolved_eval_db) + suffix)
            if sidecar.exists():
                sidecar.unlink()

    resolved_eval_db.parent.mkdir(parents=True, exist_ok=True)
    prev_db_env = os.environ.get("DB_PATH")
    try:
        os.environ["DB_PATH"] = str(resolved_eval_db)
        repo.reset_conn()
        conn = repo.get_conn()

        # 1. Insert canonical corpus documents
        for doc_id in sorted(canonical_docs):
            repo.upsert_doc(canonical_docs[doc_id])

        # 2. Insert split users and their split interaction events deterministically
        total_events = 0
        for uid_str in sorted(split_users, key=lambda s: int(s)):
            uinfo = split_users[uid_str]
            uid = int(uinfo["user_id"])
            username = str(uinfo["username"])
            is_sim = 1 if uinfo.get("is_simulated", True) else 0
            conn.execute(
                """
                INSERT INTO users (id, username, password_hash, is_simulated)
                VALUES (?, ?, ?, ?)
                """,
                (uid, username, "!eval-only-no-login", is_sim),
            )
            all_evs = list(uinfo.get("train_events", [])) + list(uinfo.get("test_events", []))
            for ev in all_evs:
                conn.execute(
                    """
                    INSERT INTO events (id, user_id, doc_id, type, ts, dwell_seconds, value)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(ev["id"]),
                        uid,
                        str(ev["doc_id"]),
                        str(ev["type"]),
                        str(ev["ts"]),
                        ev.get("dwell_seconds"),
                        ev.get("value"),
                    ),
                )
                total_events += 1
        conn.commit()

        # 3. Build TF-IDF using production-equivalent DB rows (title + topics, no raw text)
        db_docs = [dict(r) for r in repo.list_docs(limit=100000)]
        reset_global_index()
        idx = build_tfidf(db_docs)
        fp = compute_tfidf_fingerprint(idx)

        corpus_ids_sha = hashlib.sha256(
            "\n".join(sorted(canonical_docs)).encode("utf-8")
        ).hexdigest()

        meta = {
            "prepared_at": datetime.now(UTC).isoformat(),
            "corpus_dir": str(corpus_dir),
            "canonical_doc_count": len(canonical_docs),
            "corpus_ids_sha256": corpus_ids_sha,
            "feature_representation": "title+topics",
            "n_docs": len(idx.doc_ids),
            "vocab_size": len(idx.vocabulary),
            "matrix_shape": list(idx.doc_matrix.shape),
            "fingerprint_sha256": fp,
            "eval_db_path": str(resolved_eval_db),
            "split_file": str(split_file),
            "split_users": len(split_users),
            "split_events": total_events,
        }
        resolved_eval_meta.parent.mkdir(parents=True, exist_ok=True)
        resolved_eval_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Checkpoint WAL cleanly before closing
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()
    finally:
        repo.reset_conn()
        if prev_db_env is not None:
            os.environ["DB_PATH"] = prev_db_env
        else:
            os.environ.pop("DB_PATH", None)

    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build isolated canonical evaluation DB and TF-IDF metadata (M1.1)."
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--labels-file", type=Path, default=DEFAULT_LABELS_FILE)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--eval-db", type=Path, default=DEFAULT_EVAL_DB)
    parser.add_argument("--eval-meta", type=Path, default=DEFAULT_EVAL_META)
    parser.add_argument("--force", action="store_true", help="Replace existing eval DB")
    args = parser.parse_args(argv)

    try:
        meta = prepare_eval_catalog(
            corpus_dir=args.corpus_dir,
            labels_file=args.labels_file,
            split_file=args.split_file,
            eval_db_path=args.eval_db,
            eval_meta_path=args.eval_meta,
            force=args.force,
        )
    except (FileExistsError, FileNotFoundError, ValueError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=== Isolated Evaluation Catalog Prepared ===")
    print(f"  Eval DB     : {meta['eval_db_path']}")
    print(f"  Eval Meta   : {args.eval_meta}")
    print(f"  Docs        : {meta['n_docs']} (canonical={meta['canonical_doc_count']})")
    print(f"  Users/Events: {meta['split_users']} users / {meta['split_events']} events")
    print(f"  TF-IDF      : vocab={meta['vocab_size']} shape={meta['matrix_shape']} ({meta['feature_representation']})")
    print(f"  Fingerprint : {meta['fingerprint_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
