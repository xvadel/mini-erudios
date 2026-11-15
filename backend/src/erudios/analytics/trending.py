"""
erudios/analytics/trending.py

Trending score calculation and aggregation for mini-erudios (S4 / M9).

Algorithm:
- Time-decayed engagement popularity over a sliding window (7-day or 30-day).
- Events within [now - window_days, now] contribute to the score weighted by action type
  and decayed exponentially:
      decay = 2 ** (-delta_days / half_life_days)
- Action weights align with implicit feedback hierarchy:
    save: 3.0
    read: 2.0 (if dwell >= 60s, else 1.0)
    rate: 4.0 (for 4-5 stars), 1.0 (for 3 stars), 0.0 (for 1-2 stars)
    open: 1.0
    impression: 0.05
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from erudios.db import repo


def _parse_ts(ts_val: Any) -> datetime | None:
    if not ts_val:
        return None
    if isinstance(ts_val, datetime):
        return ts_val if ts_val.tzinfo else ts_val.replace(tzinfo=UTC)
    try:
        s = str(ts_val).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except Exception:
        return None


def _event_weight(ev: dict[str, Any] | sqlite3.Row) -> float:
    ev_type = ev["type"] if isinstance(ev, dict) or hasattr(ev, "__getitem__") else getattr(ev, "type", "")
    if ev_type == "save":
        return 3.0
    if ev_type == "read":
        dwell = ev["dwell_seconds"] if "dwell_seconds" in ev else getattr(ev, "dwell_seconds", 0)
        return 2.0 if (dwell or 0) >= 60 else 1.0
    if ev_type == "rate":
        val = ev["value"] if "value" in ev else getattr(ev, "value", None)
        if val is not None:
            if val >= 4:
                return 4.0
            if val == 3:
                return 1.0
            return 0.0
        return 1.0
    if ev_type == "open":
        return 1.0
    if ev_type == "impression":
        return 0.05
    return 0.5


def trending_score(
    doc: dict[str, Any] | sqlite3.Row | str,
    events: list[dict[str, Any]] | list[sqlite3.Row],
    now: datetime | None = None,
    window_days: float = 7.0,
    half_life_days: float = 3.0,
) -> float:
    """
    Calculate the time-decayed trending score for a single document.

    Parameters:
    - doc: Document dict, sqlite3.Row, or document ID string.
    - events: List of event dicts or rows (can be all events or pre-filtered for doc).
    - now: Reference datetime (UTC). If None, defaults to current UTC time.
    - window_days: Lookback window in days (e.g. 7.0 or 30.0).
    - half_life_days: Exponential decay half-life in days (default 3.0).
    """
    doc_id = doc["id"] if isinstance(doc, dict) or hasattr(doc, "__getitem__") and not isinstance(doc, str) else str(doc)

    ref_now = now or datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)

    cutoff = ref_now - timedelta(days=window_days)
    total_score = 0.0

    for ev in events:
        ev_did = ev["doc_id"] if isinstance(ev, dict) or hasattr(ev, "__getitem__") else getattr(ev, "doc_id", "")
        if str(ev_did) != str(doc_id):
            continue

        ev_ts = _parse_ts(ev["ts"] if isinstance(ev, dict) or hasattr(ev, "__getitem__") else getattr(ev, "ts", None))
        if ev_ts is None:
            continue

        if cutoff <= ev_ts <= ref_now:
            delta_seconds = (ref_now - ev_ts).total_seconds()
            delta_days = max(0.0, delta_seconds / 86400.0)
            decay = 2.0 ** (-delta_days / half_life_days)
            w = _event_weight(ev)
            total_score += w * decay

    return max(0.0, total_score)


def compute_trending_docs(
    docs: list[dict[str, Any]] | list[sqlite3.Row],
    events: list[dict[str, Any]] | list[sqlite3.Row],
    now: datetime | None = None,
    window_days: float = 7.0,
    half_life_days: float = 3.0,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    Compute trending scores for all documents and return top *limit* documents.
    """
    ref_now = now or datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)

    cutoff = ref_now - timedelta(days=window_days)

    # Pre-index events by doc_id to optimize scoring
    doc_events: dict[str, list[Any]] = {}
    for ev in events:
        ev_ts = _parse_ts(ev["ts"] if isinstance(ev, dict) or hasattr(ev, "__getitem__") else getattr(ev, "ts", None))
        if ev_ts is not None and cutoff <= ev_ts <= ref_now:
            did = str(ev["doc_id"] if isinstance(ev, dict) or hasattr(ev, "__getitem__") else getattr(ev, "doc_id", ""))
            if did not in doc_events:
                doc_events[did] = []
            doc_events[did].append(ev)

    results: list[dict[str, Any]] = []
    for d in docs:
        doc_dict = dict(d) if not isinstance(d, dict) else dict(d)
        did = str(doc_dict["id"])

        # Decode topics if JSON string
        if isinstance(doc_dict.get("topics"), str):
            try:
                doc_dict["topics"] = json.loads(doc_dict["topics"])
            except Exception:
                doc_dict["topics"] = []

        relevant_events = doc_events.get(did, [])
        score = trending_score(
            doc=did,
            events=relevant_events,
            now=ref_now,
            window_days=window_days,
            half_life_days=half_life_days,
        )
        doc_dict["trending_score"] = round(score, 2)
        results.append(doc_dict)

    results.sort(key=lambda x: x["trending_score"], reverse=True)
    return results[:limit]


def compute_trending_topics(
    docs: list[dict[str, Any]] | list[sqlite3.Row],
    events: list[dict[str, Any]] | list[sqlite3.Row],
    now: datetime | None = None,
    window_days: float = 7.0,
    half_life_days: float = 3.0,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """
    Compute aggregate trending scores per topic and return top *limit* topics.
    """
    trending_docs = compute_trending_docs(
        docs=docs,
        events=events,
        now=now,
        window_days=window_days,
        half_life_days=half_life_days,
        limit=len(docs),
    )

    topic_scores: dict[str, float] = {}
    topic_doc_counts: dict[str, set[str]] = {}

    for d in trending_docs:
        score = d.get("trending_score", 0.0)
        if score <= 0.0:
            continue
        topics = d.get("topics") or []
        for t in topics:
            topic_scores[t] = topic_scores.get(t, 0.0) + score
            if t not in topic_doc_counts:
                topic_doc_counts[t] = set()
            topic_doc_counts[t].add(str(d["id"]))

    ranked_topics = [
        {
            "topic": topic,
            "score": round(score, 2),
            "doc_count": len(topic_doc_counts.get(topic, set())),
        }
        for topic, score in topic_scores.items()
    ]
    ranked_topics.sort(key=lambda x: x["score"], reverse=True)
    return ranked_topics[:limit]


def resolve_trending_reference_now(
    conn: sqlite3.Connection | None = None,
    explicit_now: datetime | None = None,
    window_days: float = 7.0,
) -> datetime:
    """
    Resolve reference 'now' for trending calculations.
    If explicit_now is given, returns it.
    Otherwise checks if interactions exist within the last 7 days of wall-clock time.
    If not, anchors to the latest interaction timestamp in the database so that
    both 7-day and 30-day historical simulation queries use the same consistent reference time.
    """
    if explicit_now is not None:
        return explicit_now if explicit_now.tzinfo else explicit_now.replace(tzinfo=UTC)

    c = conn or repo.get_conn()
    now_utc = datetime.now(UTC)

    # Check if any non-impression events happened recently in real wall-clock time
    recent_cutoff_iso = (now_utc - timedelta(days=7)).isoformat()
    recent_cnt = c.execute(
        "SELECT COUNT(*) FROM events WHERE type != 'impression' AND ts >= ?",
        (recent_cutoff_iso,),
    ).fetchone()[0]

    if recent_cnt >= 20:
        return now_utc

    # Fallback to the latest interaction timestamp in the database
    latest_row = c.execute(
        "SELECT MAX(ts) FROM events WHERE type != 'impression'"
    ).fetchone()
    if latest_row and latest_row[0]:
        latest_dt = _parse_ts(latest_row[0])
        if latest_dt:
            return latest_dt

    return now_utc


def get_trending(
    window_days: int = 7,
    now: datetime | None = None,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Convenience wrapper to retrieve trending docs and trending topics directly from the DB.
    """
    conn = repo.get_conn()
    ref_now = resolve_trending_reference_now(conn, explicit_now=now, window_days=float(window_days))

    docs = repo.list_docs(limit=5000)
    cutoff_iso = (ref_now - timedelta(days=float(window_days))).isoformat()
    ref_now_iso = ref_now.isoformat()

    events = conn.execute(
        "SELECT doc_id, type, ts, value, dwell_seconds FROM events WHERE ts >= ? AND ts <= ?",
        (cutoff_iso, ref_now_iso),
    ).fetchall()

    top_docs = compute_trending_docs(
        docs=docs,
        events=events,
        now=ref_now,
        window_days=float(window_days),
        limit=limit,
    )
    top_topics = compute_trending_topics(
        docs=docs,
        events=events,
        now=ref_now,
        window_days=float(window_days),
        limit=10,
    )
    return top_docs, top_topics
