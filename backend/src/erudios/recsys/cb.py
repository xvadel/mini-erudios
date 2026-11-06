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
        """Transform new texts into the fitted TF-IDF vector space."""
        raise NotImplementedError("To be implemented by human (M5)")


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
    """Fit a TF-IDF index over the given corpus of documents."""
    raise NotImplementedError("To be implemented by human (M5)")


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
