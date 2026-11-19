"""
erudios/recsys/explain.py

Structured explanations and template renderer for recommendations (S1).

Key Requirements:
1. explain(user_id, doc_id) -> dict with:
   - 'similar_read_docs': top 2 interacted docs by cosine similarity to doc_id.
     ONLY docs the user interacted with (open, read, save, dismiss, rate) are eligible.
     Positive interactions (read, save, rate 4-5) take precedence.
   - 'shared_terms': top 5 TF-IDF terms shared between the candidate doc and
     the user's profile vector (weighted by profile_t * doc_t).
   - 'source': candidate document's source (e.g. blog, official docs).
   - 'shelf': recommendation shelf ('for_you' vs 'recent').
   - 'text': deterministic English rendering of the explanation.
2. Explanations reference only documents the user actually interacted with.
3. Determinism: ties broken by doc_id ascending, term string ascending.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import numpy as np

from erudios.db import repo
from erudios.recsys.cb import (
    INTERACTION_EVENT_TYPES,
    _parse_iso_ts,
    cosine_sim,
    get_global_index,
    user_profile,
)

# Interaction types considered positive engagement
_POSITIVE_TYPES: set[str] = {"read", "save"}


def render_explanation(explanation: dict[str, Any]) -> str:
    """
    Deterministically render a structured explanation dictionary into human-readable English.
    """
    source = explanation.get("source", "the corpus")
    shelf = explanation.get("shelf", "recent")
    similar_docs = explanation.get("similar_read_docs", [])
    shared_terms = explanation.get("shared_terms", [])
    reason = explanation.get("reason")

    if shelf == "for_you_topics":
        if reason:
            return f"Recommended on the For You (Topics) shelf because it {reason}."
        return f"Recommended on the For You (Topics) shelf based on your onboarding topics from {source}."

    if shelf == "recent" or (not similar_docs and not shared_terms):
        return (
            f"Recommended on the Recent shelf because you are exploring new "
            f"publications from {source}."
        )

    # For You shelf
    if similar_docs and shared_terms:
        if len(similar_docs) == 2:
            titles = f"'{similar_docs[0]['title']}' and '{similar_docs[1]['title']}'"
        else:
            titles = f"'{similar_docs[0]['title']}'"
        terms_str = ", ".join(shared_terms)
        return (
            f"Recommended on the For You shelf because you interacted with {titles} "
            f"and your reading profile shares key terms: {terms_str}."
        )

    if similar_docs:
        if len(similar_docs) == 2:
            titles = f"'{similar_docs[0]['title']}' and '{similar_docs[1]['title']}'"
        else:
            titles = f"'{similar_docs[0]['title']}'"
        return (
            f"Recommended on the For You shelf because of content similarity to {titles} "
            f"that you previously read."
        )

    if shared_terms:
        terms_str = ", ".join(shared_terms)
        return (
            f"Recommended on the For You shelf because your profile shares "
            f"key terms: {terms_str}."
        )

    return f"Recommended from {source} based on your reading interests."


def explain(
    user_id: int,
    doc_id: str,
    *,
    now: datetime | None = None,
    shelf: str | None = None,
) -> dict[str, Any]:
    """
    Generate a structured explanation for recommending *doc_id* to *user_id*.

    Returns a dict with:
      - doc_id: target doc id
      - source: target doc source
      - shelf: 'for_you' or 'recent'
      - similar_read_docs: list of at most 2 dicts {'id', 'title', 'similarity'}
      - shared_terms: list of at most 5 shared vocabulary term strings
      - text: deterministic English template rendering
    """
    doc_row = repo.get_doc(doc_id)
    source = doc_row["source"] if doc_row and doc_row["source"] else "Unknown Source"

    index = get_global_index()
    raw_events = repo.get_user_events(user_id, limit=5000)
    all_events: list[dict[str, Any]] = [dict(r) for r in raw_events]

    # Filter interaction events
    interacted_events = [
        ev for ev in all_events if ev.get("type") in INTERACTION_EVENT_TYPES
    ]

    # Determine shelf if not explicitly passed
    if shelf is None:
        interaction_count = len(interacted_events)
        shelf = "for_you" if interaction_count >= 3 else "recent"

    # Muted topics
    muted_topics = repo.get_muted_topics(user_id) if hasattr(repo, "get_muted_topics") else set()

    # Build profile events (skip docs whose tags are all muted)
    profile_events = []
    for ev in all_events:
        did = ev.get("doc_id", "")
        d_row = repo.get_doc(did)
        if d_row and d_row["topics"] and muted_topics:
            try:
                dt = json.loads(d_row["topics"]) if isinstance(d_row["topics"], str) else d_row["topics"]
                if dt and set(dt).issubset(muted_topics):
                    continue
            except Exception:
                pass
        profile_events.append(ev)

    # 1. Compute similar read docs (only docs the user interacted with!)
    similar_read_docs: list[dict[str, Any]] = []
    shared_terms: list[str] = []

    if index is not None and len(index.doc_ids) > 0 and doc_id in index.doc_ids:
        target_idx = index.doc_ids.index(doc_id)
        target_vec = index.doc_matrix[target_idx]

        # Interacted doc IDs (excluding the candidate doc_id itself)
        interacted_doc_ids = {
            str(ev["doc_id"])
            for ev in interacted_events
            if str(ev.get("doc_id", "")) != doc_id
        }

        # Check positive interactions first (read, save, rate >= 4)
        positive_doc_ids = {
            str(ev["doc_id"])
            for ev in interacted_events
            if str(ev.get("doc_id", "")) != doc_id
            and (
                ev.get("type") in _POSITIVE_TYPES
                or (ev.get("type") == "rate" and (ev.get("value") or 0) >= 4)
            )
        }

        # If user has positive interacted docs in index, prefer them; else any interacted docs in index
        candidate_pool = positive_doc_ids if positive_doc_ids else interacted_doc_ids
        eligible_doc_ids = [did for did in candidate_pool if did in index.doc_ids]
        if not eligible_doc_ids and candidate_pool is not interacted_doc_ids:
            eligible_doc_ids = [did for did in interacted_doc_ids if did in index.doc_ids]

        if eligible_doc_ids:
            sim_list = []
            for did in eligible_doc_ids:
                d_idx = index.doc_ids.index(did)
                d_vec = index.doc_matrix[d_idx]
                sim = float(cosine_sim(target_vec, d_vec))
                sim_list.append((sim, did))

            # Deterministic sorting: descending similarity, ascending doc_id for ties
            sim_list.sort(key=lambda item: (-item[0], item[1]))

            for sim_val, did in sim_list[:2]:
                r = repo.get_doc(did)
                title = r["title"] if r and r["title"] else did[:12]
                similar_read_docs.append(
                    {
                        "id": did,
                        "title": title,
                        "similarity": round(sim_val, 4),
                    }
                )

        # 2. Compute shared terms with user profile
        doc_vectors = {
            did: index.doc_matrix[i]
            for i, did in enumerate(index.doc_ids)
        }

        # Onboarding prior q0
        onboarding_rows = repo.get_interests(user_id)
        user_topics = ({row["topic"] for row in onboarding_rows}) - muted_topics
        old_profile = None
        if user_topics:
            matching_indices = []
            for i, did in enumerate(index.doc_ids):
                row = repo.get_doc(did)
                if row and row["topics"]:
                    try:
                        dt = json.loads(row["topics"]) if isinstance(row["topics"], str) else row["topics"]
                        if not dt:
                            continue
                        if muted_topics and set(dt).issubset(muted_topics):
                            continue
                        if set(dt) & user_topics:
                            matching_indices.append(i)
                    except Exception:
                        pass
            if matching_indices:
                mean_vec = np.mean(index.doc_matrix[matching_indices], axis=0)
                norm = np.linalg.norm(mean_vec)
                if norm > 1e-12:
                    old_profile = mean_vec / norm

        if now is None:
            if profile_events:
                latest_str = max((str(ev.get("ts", "")) for ev in profile_events if ev.get("ts")), default="")
                now = _parse_iso_ts(latest_str) if latest_str else datetime.now(UTC)
            else:
                now = datetime.now(UTC)

        u_profile = user_profile(profile_events, doc_vectors, now=now, old_profile=old_profile)
        if np.linalg.norm(u_profile) > 1e-12:
            # Vocabulary mapping: term -> index
            inv_vocab = {col: term for term, col in index.vocabulary.items()}
            # Coordinate-wise product between profile and candidate vector
            term_scores: list[tuple[float, str]] = []
            for col, term in inv_vocab.items():
                p_val = float(u_profile[col])
                d_val = float(target_vec[col])
                if p_val > 1e-9 and d_val > 1e-9:
                    score = p_val * d_val
                    term_scores.append((score, term))

            # Deterministic sorting: descending score, ascending term string for ties
            term_scores.sort(key=lambda item: (-item[0], item[1]))
            shared_terms = [term for _, term in term_scores[:5]]

    result: dict[str, Any] = {
        "doc_id": doc_id,
        "source": source,
        "shelf": shelf,
        "similar_read_docs": similar_read_docs,
        "shared_terms": shared_terms,
    }
    result["text"] = render_explanation(result)
    return result

