"""
scripts/freeze_tfidf.py

S0: Refit the TF-IDF index from the current corpus, record a fingerprint,
and write data/tfidf_index.meta.json.  Run once at data-freeze time.

Usage:
    uv run python scripts/freeze_tfidf.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    from erudios.db import repo
    from erudios.recsys.cb import build_tfidf, reset_global_index

    # Reset so version starts from 0 → first build yields version=0,
    # then we bump explicitly to 1 (this is the first frozen version).
    reset_global_index()
    docs = [dict(d) for d in repo.list_docs(limit=5000, order_by="published_at DESC")]
    if not docs:
        print("ERROR: no docs in DB — run ingestion first.", file=sys.stderr)
        sys.exit(1)

    out = REPO_ROOT / "data" / "tfidf_index.meta.json"
    prev_version = -1
    if out.exists():
        try:
            prev_version = int(json.loads(out.read_text(encoding="utf-8")).get("version", -1))
        except (ValueError, TypeError, json.JSONDecodeError):
            prev_version = -1

    idx = build_tfidf(docs)
    version = max(idx.version, prev_version + 1)

    # Fingerprint: sha256 of sorted vocab keys + IDF values (rounded to 6 dp)
    vocab_str = json.dumps(
        {k: round(float(idx.idf[v]), 6) for k, v in sorted(idx.vocabulary.items())},
        sort_keys=True,
    )
    fingerprint = hashlib.sha256(vocab_str.encode()).hexdigest()

    meta = {
        "frozen_at": datetime.now(UTC).isoformat(),
        "version": version,
        "n_docs": len(idx.doc_ids),
        "vocab_size": len(idx.vocabulary),
        "matrix_shape": list(idx.doc_matrix.shape),
        "fingerprint_sha256": fingerprint,
    }

    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=== TF-IDF Index Frozen ===")
    print(f"  Version    : {meta['version']}")
    print(f"  Docs       : {meta['n_docs']}")
    print(f"  Vocab size : {meta['vocab_size']}")
    print(f"  Shape      : {meta['matrix_shape']}")
    print(f"  Fingerprint: {fingerprint}")
    print(f"  Written to : {out}")


if __name__ == "__main__":
    main()

