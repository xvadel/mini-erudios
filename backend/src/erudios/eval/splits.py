"""
erudios/eval/splits.py

Time-based per-user dataset splitting for offline recommendation evaluation (S5 / M10).

Principles:
- Preserves temporal causality: prevents future interaction leakage into historical profiles.
- Per-user chronological partition: for each user with >= min_interactions, their events
  are sorted by timestamp (ts). The earliest (1 - test_ratio) fraction forms the training set,
  and the remaining test_ratio fraction forms the test set.
- Ground truth relevance:
    relevant = implicit_score >= 2.0 (read >= 60s, save, or rate >= 4).
    Unseen items are NOT assumed to be negative (offline/online mismatch).
- Split is computed and persisted to disk (data/splits/time_split.json) once for reproducibility.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from erudios.db import repo

REPO_ROOT = Path(__file__).resolve().parents[4]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
DEFAULT_SPLIT_FILE = SPLITS_DIR / "time_split.json"

# Relevance threshold on implicit score
RELEVANT_THRESHOLD = 2.0


def _event_score(ev: dict[str, Any] | sqlite3.Row) -> float:
    t = ev["type"]
    if t == "save":
        return 3.0
    if t == "read":
        dwell = ev["dwell_seconds"] or 0
        return 2.0 if dwell >= 60 else 1.0
    if t == "rate":
        v = ev["value"]
        if v is not None:
            if v >= 4:
                return 4.0
            if v == 3:
                return 0.0
            return -1.0
        return 0.0
    if t == "open":
        return 1.0
    if t == "dismiss":
        return -1.0
    return 0.0


def create_time_based_split(
    conn: sqlite3.Connection | None = None,
    test_ratio: float = 0.20,
    min_interactions: int = 5,
    output_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """
    Partition user events chronologically into train and test sets.

    Parameters:
    - conn: SQLite connection (defaults to repo.get_conn()).
    - test_ratio: Fraction of latest interactions reserved for evaluation (default 0.20).
    - min_interactions: Minimum interactions required for a user to be included in eval.
    - output_path: Where to save the split JSON (defaults to data/splits/time_split.json).
    - force: If True, recomputes even if file exists.
    """
    out_file = output_path or DEFAULT_SPLIT_FILE
    if out_file.exists() and not force:
        try:
            return json.loads(out_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    c = conn or repo.get_conn()

    # Load all interaction events
    rows = c.execute(
        """
        SELECT e.id, e.user_id, e.doc_id, e.type, e.ts, e.dwell_seconds, e.value, u.username, u.is_simulated
        FROM events e
        JOIN users u ON u.id = e.user_id
        WHERE e.type IN ('open', 'read', 'save', 'dismiss', 'rate')
        ORDER BY e.user_id ASC, e.ts ASC
        """
    ).fetchall()

    user_events: dict[int, list[dict[str, Any]]] = {}
    user_info: dict[int, dict[str, Any]] = {}

    for r in rows:
        uid = r["user_id"]
        if uid not in user_events:
            user_events[uid] = []
            user_info[uid] = {
                "user_id": uid,
                "username": r["username"],
                "is_simulated": bool(r["is_simulated"]),
            }
        user_events[uid].append({
            "id": r["id"],
            "user_id": uid,
            "doc_id": str(r["doc_id"]),
            "type": r["type"],
            "ts": r["ts"],
            "dwell_seconds": r["dwell_seconds"],
            "value": r["value"],
            "score": _event_score(r),
        })

    split_users: dict[str, Any] = {}
    total_train = 0
    total_test = 0

    for uid, events in user_events.items():
        if len(events) < min_interactions:
            continue

        n_total = len(events)
        n_test = max(1, int(round(n_total * test_ratio)))
        n_train = n_total - n_test

        train_part = events[:n_train]
        test_part = events[n_train:]

        train_docs = {e["doc_id"] for e in train_part}

        # Identify relevant documents in test set (score >= RELEVANT_THRESHOLD)
        test_doc_scores: dict[str, float] = {}
        for e in test_part:
            did = e["doc_id"]
            # Maximum score wins if multiple events on same doc in test set
            test_doc_scores[did] = max(test_doc_scores.get(did, -99.0), e["score"])

        test_relevant = [did for did, sc in test_doc_scores.items() if sc >= RELEVANT_THRESHOLD]

        split_users[str(uid)] = {
            "user_id": uid,
            "username": user_info[uid]["username"],
            "is_simulated": user_info[uid]["is_simulated"],
            "train_events": train_part,
            "test_events": test_part,
            "train_doc_ids": sorted(train_docs),
            "test_doc_ids": sorted({e["doc_id"] for e in test_part}),
            "test_relevant_doc_ids": sorted(test_relevant),
        }

        total_train += len(train_part)
        total_test += len(test_part)

    data = {
        "metadata": {
            "created_at": datetime.now(UTC).isoformat(),
            "test_ratio": test_ratio,
            "min_interactions": min_interactions,
            "num_users": len(split_users),
            "total_train_events": total_train,
            "total_test_events": total_test,
            "relevant_threshold": RELEVANT_THRESHOLD,
        },
        "users": split_users,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def load_split(split_path: Path | None = None) -> dict[str, Any]:
    """Load existing split from disk or create it if missing."""
    p = split_path or DEFAULT_SPLIT_FILE
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return create_time_based_split(output_path=p)

