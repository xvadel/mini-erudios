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
    Recency baseline recommender (M3 stub).

    Returns the most recently published docs regardless of user, with
    shelf='recency'.  Used until M5 (CB) is wired in.
    """

    def recommend(self, user_id: int, k: int = 20) -> list[dict[str, Any]]:
        from erudios.db import repo  # local to avoid circular import at module level

        rows = repo.list_docs(limit=k, order_by="published_at DESC")
        result = []
        for row in rows:
            d = dict(row)
            d["shelf"] = "recency"
            # topics is stored as JSON string in DB
            if isinstance(d.get("topics"), str):
                try:
                    d["topics"] = json.loads(d["topics"])
                except (json.JSONDecodeError, TypeError):
                    d["topics"] = []
            result.append(d)
        return result


def make_recommender() -> Recommender:
    """Factory: return the best available recommender (upgraded per milestone)."""
    return RecencyBaseline()


def new_request_id() -> str:
    """Generate a unique ID for a feed render (groups impression events)."""
    return uuid.uuid4().hex

