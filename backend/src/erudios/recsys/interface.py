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

    def recommend(
        self,
        user_id: int,
        k: int = 20,
        now: Any | None = None,
        constraints: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return *k* document dicts for *user_id*, each with an added
        'shelf' key (the logical shelf name, e.g. 'recency', 'cb', 'cf').
        """
        ...


def _diversify_by_type(
    candidates: list[dict[str, Any]],
    k: int = 20,
    type_order: tuple[str, ...] = ("repo", "article", "docs"),
) -> list[dict[str, Any]]:
    """
    Diversify candidate documents by round-robin across document types
    (repo, article, docs) so that no single document type exceeds about 40%
    of the first 10 recommendations (maximum 4 items per type in top 10).
    Preserves ranked order within each type pool.
    """
    pools: dict[str, list[dict[str, Any]]] = {t: [] for t in type_order}
    other_pool: list[dict[str, Any]] = []

    for doc in candidates:
        t = doc.get("type", "article")
        if t in pools:
            pools[t].append(doc)
        else:
            other_pool.append(doc)

    result: list[dict[str, Any]] = []
    types_cycle = list(type_order)
    if other_pool:
        types_cycle.append("other")
        pools["other"] = other_pool

    # Round-robin selection
    while len(result) < k and any(pools.get(t) for t in types_cycle):
        progress = False
        for t in types_cycle:
            if not pools.get(t):
                continue
            # In the first 10 items, enforce that no type exceeds 4 items (40%)
            if len(result) < 10:
                count_in_top10 = sum(1 for x in result if x.get("type", "article") == t)
                other_pools_have_items = any(
                    pools.get(ot) for ot in types_cycle if ot != t
                )
                if count_in_top10 >= 4 and other_pools_have_items:
                    continue

            result.append(pools[t].pop(0))
            progress = True
            if len(result) >= k:
                break
        if not progress:
            for t in types_cycle:
                if pools.get(t):
                    result.append(pools[t].pop(0))
                    if len(result) >= k:
                        break
            if not any(pools.get(t) for t in types_cycle):
                break

    return result


class RecencyBaseline:
    """
    Recency baseline recommender with round-robin type diversification.

    Returns the most recently published docs with shelf='recent', diversified
    across doc types (repo, article, docs) so no single type exceeds 40% of the
    first 10 recommendations. Used for cold-start (< 3 interactions) or fallback
    when profile is empty.
    """

    def recommend(
        self,
        user_id: int,
        k: int = 20,
        now: Any | None = None,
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

        rows = repo.list_docs(limit=5000, order_by="published_at DESC", user_id=user_id)
        candidates = []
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
            candidates.append(d)

        return _diversify_by_type(candidates, k=k)


class ContentBasedRecommender:
    """
    Content-Based Recommender with Recency & Onboarding Topic Fallbacks (M5/P3/P4).

    Policy:
    - Users with >= 3 interactions (open, read, save, dismiss, rate; impressions
      do NOT count) receive recommendations from recommend_cb() with shelf='for_you'.
    - Users with < 3 interactions use onboarding topics when present: unread docs
      are ranked by the number of tags overlapping onboarding topics, tie-broken by
      recency then doc id, and diversified by round-robin across doc types (repo/article/docs)
      so no type exceeds 40% of the first 10. Shelf is 'for_you_topics' with a reason.
    - If user has no onboarding topics or zero overlap, falls back to plain recency
      baseline with shelf='recent'.
    - If recommend_cb() produces an empty recommendation list, falls back to the
      onboarding/recency baseline.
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

        # Cold-start (< 3 interactions) or empty profile:
        # Check if user has onboarding topics
        onboarding_interests = repo.get_interests(user_id) if hasattr(repo, "get_interests") else []
        muted_topics = repo.get_muted_topics(user_id) if hasattr(repo, "get_muted_topics") else set()
        user_topics = {row["topic"] for row in onboarding_interests} - muted_topics

        if user_topics:
            seen: set[str] = {
                str(ev["doc_id"])
                for ev in raw_events
                if ev["type"] in INTERACTION_EVENT_TYPES
            }

            rows = repo.list_docs(limit=5000, user_id=user_id)
            candidates = []
            for row in rows:
                doc_id = str(row["id"])
                if doc_id in seen:
                    continue
                d = dict(row)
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
                candidates.append(d)

            # Stable multi-tier sort:
            # 1. doc_id ASC
            candidates.sort(key=lambda d: str(d.get("id", "")))
            # 2. recency DESC (published_at or fetched_at)
            candidates.sort(
                key=lambda d: str(d.get("published_at") or d.get("fetched_at") or ""),
                reverse=True,
            )
            # 3. topic overlap DESC
            candidates.sort(
                key=lambda d: len(set(d.get("topics", [])) & user_topics),
                reverse=True,
            )

            # Round-robin type diversification across (repo, article, docs)
            diversified = _diversify_by_type(candidates, k=k)

            # Check if any doc has overlap > 0
            has_matching = any(
                len(set(d.get("topics", [])) & user_topics) > 0 for d in diversified
            )

            if has_matching:
                for d in diversified:
                    matching = sorted(set(d.get("topics", [])) & user_topics)
                    if matching:
                        d["shelf"] = "for_you_topics"
                        d["reason"] = f"matches your topics: {', '.join(matching)}"
                    else:
                        d["shelf"] = "recent"
                        d["reason"] = "recent publication"
                return diversified

        # Fallback to plain recency baseline with shelf='recent'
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

