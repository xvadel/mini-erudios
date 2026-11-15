"""
erudios/recsys/kb.py

Knowledge-based recommender constraints and filtering (S2).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from erudios.recsys.cb import _parse_iso_ts


@dataclass(frozen=True)
class Constraint:
    """A named filtering predicate applied to a document dictionary."""

    name: str
    predicate: Callable[[dict[str, Any]], bool]

    def __call__(self, doc: dict[str, Any]) -> bool:
        return self.predicate(doc)

    def __repr__(self) -> str:
        return f"Constraint({self.name!r})"


def filter_docs(
    docs: list[dict[str, Any]],
    constraints: list[Constraint],
) -> list[dict[str, Any]]:
    """Return documents satisfying all constraints."""
    if not constraints:
        return list(docs)
    return [d for d in docs if all(c(d) for c in constraints)]


def type_constraint(doc_type: str) -> Constraint:
    """Document type equals doc_type."""
    return Constraint(
        name=f"type == {doc_type}",
        predicate=lambda d: d.get("type") == doc_type,
    )


def source_constraint(source: str) -> Constraint:
    """Document source equals source."""
    return Constraint(
        name=f"source == {source}",
        predicate=lambda d: d.get("source") == source,
    )


def topic_include_constraint(topic: str) -> Constraint:
    """Document contains topic in its topics list."""
    def _predicate(d: dict[str, Any]) -> bool:
        raw_topics = d.get("topics")
        if isinstance(raw_topics, str):
            try:
                raw_topics = json.loads(raw_topics)
            except Exception:
                raw_topics = []
        return topic in (raw_topics or [])

    return Constraint(
        name=f"includes topic {topic}",
        predicate=_predicate,
    )


def topic_exclude_constraint(topic: str) -> Constraint:
    """Document does NOT contain topic in its topics list."""
    def _predicate(d: dict[str, Any]) -> bool:
        raw_topics = d.get("topics")
        if isinstance(raw_topics, str):
            try:
                raw_topics = json.loads(raw_topics)
            except Exception:
                raw_topics = []
        return topic not in (raw_topics or [])

    return Constraint(
        name=f"excludes topic {topic}",
        predicate=_predicate,
    )


def max_reading_minutes_constraint(max_minutes: float) -> Constraint:
    """Estimated reading minutes (word_count / 200) <= max_minutes."""
    return Constraint(
        name=f"reading time <= {max_minutes:g} min",
        predicate=lambda d: (float(d.get("word_count") or 0) / 200.0) <= max_minutes,
    )


def recency_window_constraint(max_days: float, now: datetime) -> Constraint:
    """Document published within max_days of now."""
    def _predicate(d: dict[str, Any]) -> bool:
        pub = d.get("published_at")
        if not pub:
            return False
        dt = _parse_iso_ts(str(pub))
        age_days = (now - dt).total_seconds() / 86400.0
        return 0 <= age_days <= max_days

    return Constraint(
        name=f"published within {max_days:g} days",
        predicate=_predicate,
    )
