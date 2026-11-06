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
from datetime import datetime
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
    """Map user interaction events to a per-document score dict."""
    raise NotImplementedError("To be implemented by human (M5)")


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
    """Build or update a user's interest profile vector using Rocchio + time decay."""
    raise NotImplementedError("To be implemented by human (M5)")


def recommend_cb(
    user_id: int,
    k: int = 20,
    exclude_seen: bool = True,
) -> list[dict[str, Any]]:
    """Generate content-based recommendations for user_id."""
    raise NotImplementedError("To be implemented by human (M5)")
