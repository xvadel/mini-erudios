"""
erudios/recsys/cb.py

Content-based recommendation core (M5).

Key Definitions & Semantics:
----------------------------
1. Interaction:
   An event of type in {'open', 'read', 'save', 'dismiss', 'rate'}.
   Passive exposures ('impression') are NOT interactions and carry no label.
2. Seen Document:
   A document is 'seen' if the user has recorded at least one interaction
   with it. Used by recommend_cb(..., exclude_seen=True).
3. Implicit Feedback Scoring Map (single configuration):
   - 'open': +1.0
   - 'read' (summed dwell_seconds >= 60): +2.0, else +1.0 (open-equivalent)
   - 'save': +3.0
   - 'rate' (value 4 or 5): +4.0
   - 'rate' (value 3): 0.0 (neutral; excluded from centroids)
   - 'rate' (value 1 or 2): -1.0
   - 'dismiss': -1.0
   - Precedence: If a rating event exists for (user, doc), the LATEST rating
     overrides the implicit score. Otherwise score = MAX over events.
   - Timestamp used for time-decay = latest event ts on that doc.
4. Dynamic Corpus & TF-IDF Lifecycle:
   When the agent ingests new documents later, N and df(t) change, altering IDF
   across the vocabulary. Ingesting new docs requires refitting build_tfidf over
   the updated corpus and incrementing the index version.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import numpy as np

# ---------------------------------------------------------------------------
# Single configuration: Interaction definitions and feedback scoring map
# ---------------------------------------------------------------------------

INTERACTION_EVENT_TYPES: set[str] = {"open", "read", "save", "dismiss", "rate"}

READ_MIN_DWELL_SECONDS: int = 60

IMPLICIT_SCORING_MAP: dict[str, float] = {
    "open": 1.0,
    "read": 2.0,       # dwell_seconds >= READ_MIN_DWELL_SECONDS
    "save": 3.0,
    "rate_4_5": 4.0,   # explicit rating 4 or 5
    "rate_3": 0.0,     # neutral / no label
    "rate_1_2": -1.0,  # explicit rating 1 or 2
    "dismiss": -1.0,
}

# Default Rocchio hyperparameters
DEFAULT_ROCCHIO_ALPHA: float = 0.0    # inertia on existing profile
DEFAULT_ROCCHIO_BETA: float = 1.0     # weight for positive centroid
DEFAULT_ROCCHIO_GAMMA: float = 0.5    # weight for negative centroid
DEFAULT_HALF_LIFE_DAYS: float = 7.0   # exponential decay half-life

# Token pattern matching scikit-learn default: words of >= 2 characters
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _parse_iso_ts(ts_str: str) -> datetime:
    """Parse an ISO-8601 string into a timezone-aware UTC datetime safely."""
    if not ts_str:
        return datetime.min.replace(tzinfo=UTC)
    try:
        dt = datetime.fromisoformat(ts_str)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


# Global TF-IDF index — built at app start, refitted on ingest
_GLOBAL_INDEX: TfidfIndex | None = None


# ---------------------------------------------------------------------------
# Embedding Protocol & Deterministic Fake
# ---------------------------------------------------------------------------

class EmbeddingBackend(Protocol):
    """Protocol for dense embedding models (e.g. SentenceTransformers)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts into a 2D float32 numpy array of shape (len(texts), dim).
        Vectors must be L2-normalised (unit length).
        """
        ...


class FakeEmbedding:
    """
    Deterministic, hash-based embedding backend for testing and development.

    Produces reproducible, pseudo-random float32 vectors in R^dim based on the
    SHA-256 hash of the input text. Vectors are strictly L2-normalised.
    No network, no model weights, zero variance across runs.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode *texts* into a (len(texts), dim) float32 L2-normalised array."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = np.frombuffer((digest * ((self.dim // 32) + 2))[: self.dim * 4], dtype=np.uint32)
            v = (raw.astype(np.float32) / (2**31 - 1)) - 1.0
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                v = v / norm
            else:
                v = np.zeros(self.dim, dtype=np.float32)
                v[0] = 1.0
            vectors.append(v)

        return np.vstack(vectors).astype(np.float32)


# ---------------------------------------------------------------------------
# TF-IDF Index Container
# ---------------------------------------------------------------------------

@dataclass
class TfidfIndex:
    """Fitted TF-IDF index over a corpus."""

    vocabulary: dict[str, int] = field(default_factory=dict)
    idf: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    doc_ids: list[str] = field(default_factory=list)
    doc_matrix: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    version: int = 0

    def transform(self, texts: list[str]) -> np.ndarray:
        """
        Transform new texts into the fitted TF-IDF vector space.

        Out-of-vocabulary terms are silently ignored. Documents that have no
        in-vocabulary terms produce a zero vector.
        """
        n_samples = len(texts)
        n_features = len(self.vocabulary)
        result = np.zeros((n_samples, n_features), dtype=np.float64)
        for i, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            tf: dict[int, int] = {}
            for tok in tokens:
                col = self.vocabulary.get(tok)
                if col is not None:
                    tf[col] = tf.get(col, 0) + 1
            for col, count in tf.items():
                result[i, col] = float(count) * self.idf[col]
            norm = np.linalg.norm(result[i])
            if norm > 1e-12:
                result[i] /= norm
        return result


# ---------------------------------------------------------------------------
# Core Algorithm 1: cosine_sim
# ---------------------------------------------------------------------------

def cosine_sim(a: np.ndarray, b: np.ndarray) -> Any:
    """
    Compute pairwise cosine similarity between vector(s) `a` and vector(s) `b`.

    Mathematical Specification:
    ---------------------------
    sim(a, b) = (a · b) / (||a||_2 × ||b||_2)

    Zero-vector handling:
    - If ||a||_2 == 0 or ||b||_2 == 0, the cosine similarity is defined as 0.0.
      A zero vector has undefined direction; returning 0.0 avoids division by zero
      and cleanly treats empty or uninformative vectors as maximally dissimilar.
    - Matches sklearn.metrics.pairwise.cosine_similarity behavior.

    Dimension Support:
    - a: 1D (D,) or 2D (N, D).
    - b: 1D (D,) or 2D (M, D).
    - Returns scalar float if both 1D; 1D array if one is 1D; 2D array (N, M) if both 2D.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    a_1d = a_arr.ndim == 1
    b_1d = b_arr.ndim == 1

    if a_1d:
        a_arr = a_arr.reshape(1, -1)
    if b_1d:
        b_arr = b_arr.reshape(1, -1)

    a_norms = np.linalg.norm(a_arr, axis=1, keepdims=True)
    b_norms = np.linalg.norm(b_arr, axis=1, keepdims=True)

    a_safe = np.where(a_norms < 1e-12, 1.0, a_norms)
    b_safe = np.where(b_norms < 1e-12, 1.0, b_norms)

    a_unit = a_arr / a_safe
    b_unit = b_arr / b_safe

    # Zero out rows with zero norm
    a_unit = np.where(a_norms < 1e-12, 0.0, a_unit)
    b_unit = np.where(b_norms < 1e-12, 0.0, b_unit)

    result = a_unit @ b_unit.T

    if a_1d and b_1d:
        return float(result[0, 0])
    if a_1d:
        return result[0]
    if b_1d:
        return result[:, 0]
    return result


def build_tfidf(docs: list[dict[str, Any]] | list[str]) -> TfidfIndex:
    """
    Fit a TF-IDF index over the given corpus of documents.

    Mathematical and Algorithmic Specifications:
    --------------------------------------------
    1. Preprocessing & Tokenisation:
       - Lowercase all text.
       - Token pattern: regex r'(?u)\\b\\w\\w+\\b' (words of 2+ alphanumeric characters).
    2. Term Frequency (TF):
       - Raw count tf(t, d) = count of term t in document d (sublinear_tf=False).
    3. Inverse Document Frequency (IDF):
       - Smooth IDF matching sklearn TfidfVectorizer(smooth_idf=True):
         idf(t) = ln((1 + N) / (1 + df(t))) + 1.0
    4. Weighting & Normalisation:
       - tfidf(t, d) = tf(t, d) * idf(t)
       - L2 row normalisation: v / ||v||_2.
    5. Parity & Oracle:
       - Matches sklearn.TfidfVectorizer(smooth_idf=True, norm='l2', sublinear_tf=False)
         within 1e-6 tolerance.
    6. Index Lifecycle:
       - Ingesting new docs changes N and df(t), requiring refit and incrementing version.
    """
    global _GLOBAL_INDEX

    if not docs:
        idx = TfidfIndex(version=(_GLOBAL_INDEX.version + 1) if _GLOBAL_INDEX else 0)
        _GLOBAL_INDEX = idx
        return idx

    # Deterministic document ordering by doc.id (sha1) when documents are dicts
    if docs and isinstance(docs[0], dict) and "id" in docs[0]:
        docs = sorted(docs, key=lambda d: str(d.get("id", "")))

    ids: list[str] = []
    texts: list[str] = []
    for doc in docs:
        if isinstance(doc, str):
            ids.append(str(hash(doc)))
            texts.append(doc)
        else:
            ids.append(str(doc.get("id", "")))
            parts = []
            if doc.get("title"):
                parts.append(doc["title"])
            if doc.get("text"):
                parts.append(doc["text"])
            topics = doc.get("topics", [])
            if isinstance(topics, str):
                try:
                    topics = json.loads(topics)
                except (json.JSONDecodeError, ValueError):
                    topics = []
            if topics:
                parts.append(" ".join(str(t) for t in topics))
            texts.append(" ".join(parts))

    n_samples = len(texts)

    tokenised: list[list[str]] = []
    vocab_set: set[str] = set()
    for text in texts:
        tokens = _TOKEN_RE.findall(text.lower())
        tokenised.append(tokens)
        vocab_set.update(tokens)

    vocabulary: dict[str, int] = {term: i for i, term in enumerate(sorted(vocab_set))}
    n_features = len(vocabulary)

    df = np.zeros(n_features, dtype=np.int64)
    for tokens in tokenised:
        seen_in_doc: set[int] = set()
        for tok in tokens:
            col = vocabulary.get(tok)
            if col is not None and col not in seen_in_doc:
                df[col] += 1
                seen_in_doc.add(col)

    idf = np.log((1.0 + n_samples) / (1.0 + df.astype(np.float64))) + 1.0

    doc_matrix = np.zeros((n_samples, n_features), dtype=np.float64)
    for row_idx, tokens in enumerate(tokenised):
        tf: dict[int, int] = {}
        for tok in tokens:
            col = vocabulary.get(tok)
            if col is not None:
                tf[col] = tf.get(col, 0) + 1
        for col, count in tf.items():
            doc_matrix[row_idx, col] = float(count) * idf[col]

    norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    doc_matrix /= norms

    new_version = (_GLOBAL_INDEX.version + 1) if _GLOBAL_INDEX else 0
    idx = TfidfIndex(
        vocabulary=vocabulary,
        idf=idf,
        doc_ids=ids,
        doc_matrix=doc_matrix,
        version=new_version,
    )
    _GLOBAL_INDEX = idx
    return idx


def implicit_score(events: list[dict[str, Any]]) -> dict[str, float]:
    """
    Map user interaction events to a per-document implicit score dict.

    Returns: dict[doc_id -> float] containing only docs with interactions.
    Impressions are silently ignored (not interactions).

    Scoring precedence (per doc_id):
    1. If any 'rate' event exists for the doc → use the LATEST rating (by ts,
       ISO-8601 sort is correct since all timestamps are zone-aware UTC).
       Mapping: value 4–5 → +4.0, value 3 → 0.0, value 1–2 → -1.0.
    2. Otherwise → score = MAX over event scores (not sum), where:
         'open'  → 1.0
         'read'  → 2.0 if summed dwell_seconds >= READ_MIN_DWELL_SECONDS else 1.0
         'save'  → 3.0
         'dismiss' → -1.0

    Timestamp for time-decay (returned separately via implicit_score only as a
    score value; decay is applied in user_profile) = latest ts across all
    interaction events for the doc.

    Design decisions documented here:
    - read dwell is summed across all read events (a user may read in multiple
      sessions); if the total crosses 60 s the quality label flips to 2.0.
    - rating precedence uses the LATEST timestamp so a user can revise opinions;
      using MAX would prevent downgrading a previous 5-star to 1-star.
    - MAX (not sum) over non-rating events prevents artificially inflating scores
      by repeated openings.
    - Neutral rating (3) → 0.0 is included in the returned dict so callers know
      the user rated the doc; a 0.0 score is excluded from both centroids in
      user_profile.
    """
    # Accumulate per doc
    doc_dwell: dict[str, float] = {}
    doc_ratings: dict[str, list[tuple[str, int]]] = {}  # doc_id -> [(ts, value)]
    doc_max_implicit: dict[str, float] = {}
    doc_has_interaction: set[str] = set()

    for ev in events:
        etype = ev.get("type", "")
        if etype not in INTERACTION_EVENT_TYPES:
            continue  # skip impressions and unknown event types

        doc_id: str = str(ev["doc_id"])
        ts: str = str(ev.get("ts", ""))
        doc_has_interaction.add(doc_id)

        if etype == "rate":
            value = int(ev.get("value") or 0)
            doc_ratings.setdefault(doc_id, []).append((ts, value))

        elif etype == "read":
            dwell = float(ev.get("dwell_seconds") or 0)
            doc_dwell[doc_id] = doc_dwell.get(doc_id, 0.0) + dwell

        elif etype in ("open", "save", "dismiss"):
            score_map = {"open": 1.0, "save": 3.0, "dismiss": -1.0}
            s = score_map[etype]
            if doc_id not in doc_max_implicit or s > doc_max_implicit[doc_id]:
                doc_max_implicit[doc_id] = s

    # Resolve read events: treat as open (1.0) or long-read (2.0)
    for doc_id, total_dwell in sorted(doc_dwell.items()):
        read_score = 2.0 if total_dwell >= READ_MIN_DWELL_SECONDS else 1.0
        if doc_id not in doc_max_implicit or read_score > doc_max_implicit[doc_id]:
            doc_max_implicit[doc_id] = read_score

    # Build final scores in deterministic doc_id order
    scores: dict[str, float] = {}
    for doc_id in sorted(doc_has_interaction):
        if doc_id in doc_ratings:
            # Latest rating wins: sort by parsed datetime to avoid ISO string variations
            _, latest_val = max(doc_ratings[doc_id], key=lambda x: _parse_iso_ts(x[0]))
            if latest_val >= 4:
                scores[doc_id] = 4.0
            elif latest_val == 3:
                scores[doc_id] = 0.0
            else:
                scores[doc_id] = -1.0
        else:
            scores[doc_id] = doc_max_implicit.get(doc_id, 0.0)

    return scores


def user_profile(
    events: list[dict[str, Any]],
    doc_vectors: dict[str, np.ndarray],
    now: datetime,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    alpha: float = DEFAULT_ROCCHIO_ALPHA,
    beta: float = DEFAULT_ROCCHIO_BETA,
    gamma: float = DEFAULT_ROCCHIO_GAMMA,
    old_profile: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build or update a user interest profile vector using Rocchio + exponential time decay.

    Formula:
        P_raw = alpha * q0 + beta * C_pos - gamma * C_neg

    where:
        q0      = old_profile if provided, else zero vector of the doc vector dimension.
                  (The caller (feed route at M5-E) computes q0 from the mean TF-IDF vector
                  of docs whose M2 topic tags intersect the user's onboarding interests before
                  calling this function; we receive it as old_profile.)
        C_pos   = weighted mean of TF-IDF vectors of positively-scored docs,
                  weight w_d = |score_d| * 2^(-age_days / half_life_days)
        C_neg   = weighted mean of TF-IDF vectors of negatively-scored docs,
                  weight w_d = |score_d| * 2^(-age_days / half_life_days)

    Scores from implicit_score():
        +4.0  → positive (rate 4-5)
        +3.0  → positive (save)
        +2.0  → positive (long read)
        +1.0  → positive (open / short read)
         0.0  → neutral — excluded from both centroids
        -1.0  → negative (dismiss / rate 1-2)

    Timestamp for age = latest event ts for that doc (ISO-8601 sort).
    If P_raw == zero vector (||P_raw|| <= 1e-12), return zero vector unchanged.
    Otherwise return L2-normalised P_raw.

    Design decisions:
    - Using weight = |score| * decay couples signal strength with recency;
      a highly-rated recent doc contributes more than a mildly-opened old one.
    - alpha=0.0 (default) ignores the old profile anchor; a caller can pass
      a non-zero alpha to blend in prior knowledge (e.g. onboarding vector).
    - Neutral score (0.0) is excluded so ambivalent interactions neither attract
      nor repel the profile direction.
    - Zero-profile guard prevents division-by-zero and avoids returning a
      normalised vector from numerical noise.
    """
    # Determine dimensionality from doc_vectors or old_profile
    dim: int | None = None
    if old_profile is not None:
        dim = len(old_profile)
    else:
        for v in doc_vectors.values():
            dim = len(v)
            break

    if dim is None:
        # No docs at all; return empty array
        return np.zeros(0, dtype=np.float64)

    q0 = old_profile if old_profile is not None else np.zeros(dim, dtype=np.float64)

    if not events:
        p_raw = alpha * q0
        norm = np.linalg.norm(p_raw)
        return p_raw / norm if norm > 1e-12 else p_raw.copy()

    # Compute implicit scores
    scores = implicit_score(events)

    # Latest ts per doc (across all interaction events)
    latest_ts_per_doc: dict[str, datetime] = {}
    for ev in events:
        etype = ev.get("type", "")
        if etype not in INTERACTION_EVENT_TYPES:
            continue
        doc_id = str(ev["doc_id"])
        dt = _parse_iso_ts(str(ev.get("ts", "")))
        if doc_id not in latest_ts_per_doc or dt > latest_ts_per_doc[doc_id]:
            latest_ts_per_doc[doc_id] = dt

    # Build weighted positive and negative centroids
    pos_num = np.zeros(dim, dtype=np.float64)
    pos_den: float = 0.0
    neg_num = np.zeros(dim, dtype=np.float64)
    neg_den: float = 0.0

    # Ensure reference now is timezone-aware for comparison
    now_cmp = now if now.tzinfo is not None else now.replace(tzinfo=UTC)

    for doc_id, score in sorted(scores.items()):
        if score == 0.0:
            continue  # neutral — excluded from both centroids

        vec = doc_vectors.get(doc_id)
        if vec is None:
            continue  # doc not in index; skip

        ts_dt = latest_ts_per_doc.get(doc_id, now_cmp)
        age_days = max(0.0, (now_cmp - ts_dt).total_seconds() / 86400.0)
        decay = 2.0 ** (-age_days / half_life_days)
        w = abs(score) * decay

        if score > 0.0:
            pos_num += w * np.asarray(vec, dtype=np.float64)
            pos_den += w
        else:
            neg_num += w * np.asarray(vec, dtype=np.float64)
            neg_den += w

    c_pos = pos_num / pos_den if pos_den > 1e-15 else np.zeros(dim, dtype=np.float64)
    c_neg = neg_num / neg_den if neg_den > 1e-15 else np.zeros(dim, dtype=np.float64)

    p_raw = (
        alpha * np.asarray(q0, dtype=np.float64)
        + beta * c_pos
        - gamma * c_neg
    )

    norm = np.linalg.norm(p_raw)
    return p_raw / norm if norm > 1e-12 else p_raw.copy()


def get_global_index() -> TfidfIndex | None:
    """Return the current global TF-IDF index (None if not yet built)."""
    return _GLOBAL_INDEX


def reset_global_index() -> None:
    """
    Reset the global TF-IDF index to None.

    Use in test teardown to prevent state leakage between test sessions.
    """
    global _GLOBAL_INDEX
    _GLOBAL_INDEX = None


def sync_tfidf_index() -> TfidfIndex:
    """Build or refit global TF-IDF index over all documents in repository."""
    from erudios.db import repo

    all_rows = repo.list_docs(limit=100000)
    docs = sorted([dict(r) for r in all_rows], key=lambda d: str(d.get("id", "")))
    return build_tfidf(docs)


def recommend_cb(
    user_id: int,
    k: int = 20,
    exclude_seen: bool = True,
    shelf: str = "for_you",
    now: datetime | None = None,
    constraints: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Generate content-based recommendations for user_id using the global TF-IDF index.

    Parameters:
    - user_id: ID of the user.
    - k: Maximum number of recommendations to return.
    - exclude_seen: Whether to exclude documents the user has interacted with.
    - shelf: Shelf tag attached to returned documents.
    - now: Reference timestamp for exponential time decay in user profile calculation.
      In production, the feed route / ContentBasedRecommender passes this explicitly:
      the simulated clock (via X-Sim-Time header) when SIMULATION=1, otherwise datetime.now(UTC).
      If omitted (None), a deterministic fallback is used for tests: defaults to the
      user's latest interaction timestamp (or datetime.now(UTC) if no events exist),
      preventing test-process wall-clock non-determinism.

    Algorithm:
    1. Load the global TF-IDF index (built at app startup via build_tfidf).
       If no index is built or the index is empty, return [].
    2. Fetch up to 5000 of the user's events from the DB (excludes impressions
       in seen logic — only interaction events define 'seen').
    3. If user has onboarding topics, calculate initial prior anchor q0.
    4. Build a user interest profile via user_profile().
       If the profile is a zero vector (no interactions or unknown docs), return [].
    5. Filter candidates: docs in the index that the user has NOT interacted with
       (exclude_seen=True, default). Impressions do NOT count as interactions.
    6. Rank candidates by cosine_sim(profile, candidate_vectors) descending.
       Ties broken by doc_id ascending (deterministic).
    7. Return up to k results as dicts with shelf=shelf, topics decoded from JSON.

    Returns: list of doc dicts (up to min(k, len(candidates))).
    """
    from datetime import UTC

    from erudios.db import repo

    index = _GLOBAL_INDEX
    if index is None or len(index.doc_ids) == 0:
        return []

    # Fetch user events (interactions only; impressions appear here but are filtered
    # downstream by implicit_score and by the seen-exclusion logic below)
    raw_events = repo.get_user_events(user_id, limit=5000)
    events: list[dict[str, Any]] = [dict(row) for row in raw_events]

    # Muted topics: events on docs whose tags are all muted are skipped by the profile
    muted_topics = repo.get_muted_topics(user_id) if hasattr(repo, "get_muted_topics") else set()
    profile_events = events
    if muted_topics:
        filtered_events = []
        for ev in events:
            doc_row = repo.get_doc(ev.get("doc_id", ""))
            if doc_row and doc_row["topics"]:
                try:
                    dt = json.loads(doc_row["topics"]) if isinstance(doc_row["topics"], str) else doc_row["topics"]
                    if dt and set(dt).issubset(muted_topics):
                        continue
                except Exception:
                    pass
            filtered_events.append(ev)
        profile_events = filtered_events

    # Build doc_vectors mapping from the global index
    doc_vectors: dict[str, np.ndarray] = {
        doc_id: index.doc_matrix[i]
        for i, doc_id in enumerate(index.doc_ids)
    }

    # Derive onboarding anchor q0 from user onboarding topics if present
    onboarding_rows = repo.get_interests(user_id)
    user_topics = ({row["topic"] for row in onboarding_rows}) - muted_topics
    old_profile: np.ndarray | None = None
    if user_topics and len(index.doc_ids) > 0:
        matching_indices = []
        for i, doc_id in enumerate(index.doc_ids):
            row = repo.get_doc(doc_id)
            if row and row["topics"]:
                try:
                    dt = json.loads(row["topics"]) if isinstance(row["topics"], str) else row["topics"]
                    if not dt:
                        continue
                    # Onboarding prior q0 must ignore docs whose tags are all muted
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

    # Compute user profile
    if now is None:
        if profile_events:
            # Deterministic time reference: use latest interaction timestamp if available
            latest_str = max((str(ev.get("ts", "")) for ev in profile_events if ev.get("ts")), default="")
            now = _parse_iso_ts(latest_str) if latest_str else datetime.now(UTC)
        else:
            now = datetime.now(UTC)
    profile = user_profile(profile_events, doc_vectors, now=now, old_profile=old_profile)

    if np.linalg.norm(profile) < 1e-12:
        return []

    # Determine seen docs (any interaction event — NOT impressions)
    seen: set[str] = set()
    if exclude_seen:
        seen = {
            str(ev["doc_id"])
            for ev in events
            if ev.get("type") in INTERACTION_EVENT_TYPES
        }

    # Candidate doc_ids and their row indices in the matrix
    hidden_ids = repo.get_hidden_doc_ids(user_id)
    doc_id_to_idx = {did: idx for idx, did in enumerate(index.doc_ids)}
    candidate_ids = [
        doc_id for doc_id in index.doc_ids if doc_id not in seen and doc_id not in hidden_ids
    ]

    # Exclude candidates whose topic tags are all muted
    if muted_topics:
        unmuted_candidate_ids = []
        for did in candidate_ids:
            row = repo.get_doc(did)
            if row and row["topics"]:
                try:
                    dt = json.loads(row["topics"]) if isinstance(row["topics"], str) else row["topics"]
                    if dt and set(dt).issubset(muted_topics):
                        continue
                except Exception:
                    pass
            unmuted_candidate_ids.append(did)
        candidate_ids = unmuted_candidate_ids

    # Knowledge-based constraint filtering (KB -> CB cascade)
    if constraints:
        valid_candidates = []
        for did in candidate_ids:
            row = repo.get_doc(did)
            if row:
                d = dict(row)
                if isinstance(d.get("topics"), str):
                    try:
                        d["topics"] = json.loads(d["topics"])
                    except Exception:
                        d["topics"] = []
                if all(c(d) for c in constraints):
                    valid_candidates.append(did)
        candidate_ids = valid_candidates

    if not candidate_ids:
        return []

    candidate_indices = [doc_id_to_idx[doc_id] for doc_id in candidate_ids]
    candidate_matrix = index.doc_matrix[candidate_indices]

    # Score: cosine(profile, each candidate)
    sims = cosine_sim(profile, candidate_matrix)  # shape (n_candidates,)

    # Sort descending by sim, then ascending by doc_id for ties
    ranked = sorted(
        zip(sims, candidate_ids),
        key=lambda x: (-x[0], x[1]),
    )

    # Fetch top-k docs
    results: list[dict[str, Any]] = []
    for _sim, doc_id in ranked[:k]:
        row = repo.get_doc(doc_id)
        if row is None:
            continue
        doc = dict(row)
        doc["shelf"] = shelf
        # Decode topics from JSON if stored as string
        if isinstance(doc.get("topics"), str):
            try:
                doc["topics"] = json.loads(doc["topics"])
            except (json.JSONDecodeError, ValueError):
                doc["topics"] = []
        results.append(doc)

    return results
