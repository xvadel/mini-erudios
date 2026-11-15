"""
erudios/recsys/interface.py

Recommender interface (Protocol) and recency baseline (M3 stub).

The Recommender protocol is the single seam between the web layer and the
recommender implementations (M5 CB, M8 CF, M9 hybrid).  All implementations
must satisfy this protocol so the web layer never needs to change.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Protocol


class Recommender(Protocol):
    """Interface every recommender must satisfy."""

    def recommend(self, user_id: int, k: int = 20) -> list[dict[str, Any]]:
        """
        Return *k* document dicts for *user_id*, each with an added
        'shelf' key (the logical shelf name, e.g. 'recency', 'cb', 'cf').
        """
        ...


class RecencyBaseline:
    """
    Recency baseline recommender.

    Returns the most recently published docs with shelf='recent'.
    Used for cold-start (< 3 interactions) or fallback when profile is empty.
    """

    def recommend(
        self,
        user_id: int,
        k: int = 20,
        shelf: str = "recent",
        exclude_seen: bool = True,
        constraints: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        from erudios.db import repo  # local to avoid circular import at module level
        from erudios.recsys.cb import INTERACTION_EVENT_TYPES

        seen: set[str] = set()
        if exclude_seen:
            raw_events = repo.get_user_events(user_id, limit=5000)
            seen = {
                str(ev["doc_id"])
                for ev in raw_events
                if ev["type"] in INTERACTION_EVENT_TYPES
            }

        muted_topics = repo.get_muted_topics(user_id) if hasattr(repo, "get_muted_topics") else set()

        rows = repo.list_docs(limit=5000, order_by="published_at DESC")
        result = []
        for row in rows:
            doc_id = str(row["id"])
            if exclude_seen and doc_id in seen:
                continue
            d = dict(row)
            d["shelf"] = shelf
            # topics is stored as JSON string in DB
            if isinstance(d.get("topics"), str):
                try:
                    d["topics"] = json.loads(d["topics"])
                except (json.JSONDecodeError, TypeError):
                    d["topics"] = []
            if muted_topics and d.get("topics"):
                if set(d["topics"]).issubset(muted_topics):
                    continue
            if constraints and not all(c(d) for c in constraints):
                continue
            result.append(d)
            if len(result) >= k:
                break
        return result


class ContentBasedRecommender:
    """
    Content-Based Recommender with Recency Fallback (M5).

    Policy:
    - Users with >= 3 interactions (open, read, save, dismiss, rate; impressions
      do NOT count) receive recommendations from recommend_cb() with shelf='for_you'.
    - Users with < 3 interactions receive recency baseline with shelf='recent'.
    - If recommend_cb() produces an empty or zero-profile recommendation list
      (e.g. no candidates or zero vector), falls back to recency baseline with
      shelf='recent'.
    """

    def __init__(self, interaction_threshold: int = 3) -> None:
        self.interaction_threshold = interaction_threshold
        self._recency = RecencyBaseline()

    def recommend(
        self,
        user_id: int,
        k: int = 20,
        now: Any | None = None,
        constraints: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        from erudios.db import repo
        from erudios.recsys.cb import INTERACTION_EVENT_TYPES, recommend_cb

        # Count interaction events (impressions do NOT count)
        raw_events = repo.get_user_events(user_id, limit=5000)
        interaction_count = sum(
            1 for ev in raw_events if ev["type"] in INTERACTION_EVENT_TYPES
        )

        if interaction_count >= self.interaction_threshold:
            cb_recs = recommend_cb(
                user_id=user_id,
                k=k,
                exclude_seen=True,
                shelf="for_you",
                now=now,
                constraints=constraints,
            )
            if cb_recs:
                return cb_recs

        # Fallback to recency baseline with shelf='recent'
        return self._recency.recommend(
            user_id=user_id,
            k=k,
            shelf="recent",
            exclude_seen=True,
            constraints=constraints,
        )


def make_recommender() -> Recommender:
    """Factory: return the best available recommender (upgraded per milestone)."""
    return ContentBasedRecommender()


def new_request_id() -> str:
    """Generate a unique ID for a feed render (groups impression events)."""
    return uuid.uuid4().hex

