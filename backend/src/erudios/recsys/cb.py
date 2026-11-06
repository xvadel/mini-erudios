"""
erudios/recsys/cb.py

Content-based recommendation core (M5).

Per CLAUDE.md §3 (Division of Labour), core algorithms are human-written.
This file provides type definitions, protocol specifications, the single
implicit-feedback scoring configuration, docstrings specifying algorithmic
choices and index lifecycle, and stubs that raise NotImplementedError.

Key Definitions & Semantics:
----------------------------
1. Interaction:
   An event of type in {'open', 'read', 'save', 'dismiss', 'rate'}.
   Passive exposures ('impression') are NOT interactions and carry no label.
2. Seen Document:
   A document is 'seen' if the user has recorded at least one interaction
   with it. Used by recommend_cb(..., exclude_seen=True) to avoid recommending
   documents the user has already engaged with or dismissed.
3. Implicit Feedback Scoring Map (single configuration):
   - 'open': +1.0
   - 'read' (dwell_seconds >= 60): +2.0
   - 'save': +3.0
   - 'rate' (value 4 or 5): +4.0
   - 'rate' (value 3): 0.0 (neutral; no label / excluded from centroids)
   - 'rate' (value 1 or 2): -1.0
   - 'dismiss': -1.0
   - Priority rule: The latest explicit rating for a (user, doc) pair overrides
     the implicit score for that document.
4. Dynamic Corpus & TF-IDF Lifecycle:
   When the agent ingests new documents later, the total document count N and
   document frequencies df(t) change. This alters inverse document frequencies
   (IDF) across the vocabulary. Therefore, ingesting new documents requires
   refitting the TF-IDF model over the updated corpus and incrementing the
   index version so that document vectors and user profiles share the exact
   same coordinate space.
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
            # Generate deterministic pseudo-random numbers from sha256 bytes
            # Repeat/slice digest to get dim integers
            raw = np.frombuffer((digest * ((self.dim // 32) + 2))[: self.dim * 4], dtype=np.uint32)
            # Center around zero in [-1.0, 1.0]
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
    """
    Fitted TF-IDF index over a corpus.

    Attributes:
        vocabulary: Mapping from term string to column index in the vector space.
        idf: 1D array of shape (len(vocabulary),) containing inverse document frequencies.
        doc_ids: List of document IDs corresponding to rows in `doc_matrix`.
        doc_matrix: 2D array of shape (len(doc_ids), len(vocabulary)), L2-normalised.
    """

    vocabulary: dict[str, int] = field(default_factory=dict)
    idf: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    doc_ids: list[str] = field(default_factory=list)
    doc_matrix: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))

    def transform(self, texts: list[str]) -> np.ndarray:
        """
        Transform new texts into the fitted TF-IDF vector space.

        Raises:
            NotImplementedError: To be implemented by human (M5).
        """
        raise NotImplementedError("To be implemented by human (M5)")


# ---------------------------------------------------------------------------
# Core Algorithm Stubs (Human-written per CLAUDE.md §3)
# ---------------------------------------------------------------------------

def build_tfidf(docs: list[dict[str, Any]] | list[str]) -> TfidfIndex:
    """
    Fit a TF-IDF index over the given corpus of documents.

    Mathematical and Algorithmic Specifications:
    --------------------------------------------
    1. Preprocessing & Tokenisation:
       - Lowercase all text.
       - Token pattern: regex r'(?u)\\b\\w\\w+\\b' (matching scikit-learn default).
    2. Term Frequency (TF):
       - Raw count tf(t, d) = count of term t in document d (sublinear_tf=False).
    3. Inverse Document Frequency (IDF):
       - Smooth IDF formula matching scikit-learn smooth_idf=True:
         idf(t) = ln((1 + N) / (1 + df(t))) + 1.0
         where N is the total number of documents and df(t) is the count of documents
         containing term t.
    4. Normalisation:
       - L2 (Euclidean) vector normalisation: v / ||v||_2.
       - Zero-vector if document contains only out-of-vocabulary or stop terms.
    5. Parity & Oracle:
       - Must match sklearn.feature_extraction.text.TfidfVectorizer(smooth_idf=True, norm='l2')
         within tolerance 1e-6.
    6. Index Lifecycle & Dynamic Corpus:
       - Ingesting new documents modifies N and df(t), which changes IDF across all terms.
         When the agent ingests new documents later, build_tfidf must be refit over the
         updated corpus and the index version incremented.

    Raises:
        NotImplementedError: To be implemented by human (M5).
    """
    raise NotImplementedError("To be implemented by human (M5)")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity between vector(s) `a` and vector(s) `b`.

    Mathematical Specification:
    ---------------------------
    sim(a, b) = (a . b) / (||a||_2 * ||b||_2)
    If inputs are already L2-normalised, this simplifies to the dot product a . b.

    Args:
        a: 1D array of shape (D,) or 2D array of shape (N, D).
        b: 1D array of shape (D,) or 2D array of shape (M, D).

    Returns:
        If a is 1D and b is 1D: scalar float.
        If a is 1D and b is 2D (or vice versa): 1D array of shape (M,).
        If a is 2D and b is 2D: 2D array of shape (N, M).

    Raises:
        NotImplementedError: To be implemented by human (M5).
    """
    raise NotImplementedError("To be implemented by human (M5)")


def implicit_score(events: list[dict[str, Any]]) -> dict[str, float]:
    """
    Map a sequence of user interaction events to a per-document score dict.

    Scoring Rules (reading IMPLICIT_SCORING_MAP):
    --------------------------------------------
    - 'impression': Ignored (not an interaction; passive exposure).
    - 'open': +1.0
    - 'read': +2.0 if dwell_seconds >= READ_MIN_DWELL_SECONDS (60 s), else +1.0.
    - 'save': +3.0
    - 'rate':
      - value in {4, 5}: +4.0
      - value == 3: 0.0 (neutral; no label)
      - value in {1, 2}: -1.0
    - 'dismiss': -1.0
    - Precedence: The latest rating per (user, doc) overrides any implicit score.
      If a document has multiple interactions, positive actions compound or the highest
      action wins according to the single config, but an explicit rating strictly overrides.

    Args:
        events: List of event dicts from the repository (keys: doc_id, type, value,
                dwell_seconds, ts).

    Returns:
        dict mapping doc_id -> score (float). Documents with 0.0 score are omitted
        or mapped to 0.0.

    Raises:
        NotImplementedError: To be implemented by human (M5).
    """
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
    """
    Build or update a user's interest profile vector using the Rocchio algorithm
    with exponential time decay.

    Mathematical Formulation:
    -------------------------
    1. Time Decay:
       For each interaction event at timestamp t_e:
       w(t_e) = 2^(- (t_now - t_e) / half_life_days)
       When (t_now - t_e) == half_life_days, w(t_e) = 0.5.
    2. Feedback Partitioning:
       Calculate implicit score s_d for each doc using implicit_score(events).
       - Positive set D+ = {d : s_d > 0}
       - Negative set D- = {d : s_d < 0}
    3. Centroids:
       Positive centroid C+ = (sum_{d in D+} w(t_d) * s_d * v_d) / (sum_{d in D+} w(t_d) * s_d)
       Negative centroid C- = (sum_{d in D-} w(t_d) * |s_d| * v_d) / (sum_{d in D-} w(t_d) * |s_d|)
       (If D+ is empty, C+ = 0; if D- is empty, C- = 0).
    4. Rocchio Profile Update:
       P_raw = alpha * P_old + beta * C+ - gamma * C-
    5. Normalisation:
       P_final = P_raw / ||P_raw||_2 (if ||P_raw||_2 > 0, else zero vector).
       L2 normalisation is essential so that cosine similarity queries remain
       balanced regardless of the volume of user history.

    Args:
        events: User's historical interaction events.
        doc_vectors: Dict mapping doc_id -> 1D numpy vector (L2-normalised).
        now: Current reference timestamp for decay calculation.
        half_life_days: Decay half life in days (default 7.0).
        alpha: Weight on previous profile vector (inertia).
        beta: Weight on positive centroid.
        gamma: Weight on negative centroid.
        old_profile: Previous profile vector (or None if cold start).

    Returns:
        1D numpy array representing the user's L2-normalised interest profile.

    Raises:
        NotImplementedError: To be implemented by human (M5).
    """
    raise NotImplementedError("To be implemented by human (M5)")


def recommend_cb(
    user_id: int,
    k: int = 20,
    exclude_seen: bool = True,
) -> list[dict[str, Any]]:
    """
    Generate content-based recommendations for *user_id*.

    Workflow:
    ---------
    1. Query user interaction events from repo.
    2. Compute user profile using user_profile().
    3. Compute cosine similarity between user profile and all candidate doc vectors.
    4. If exclude_seen=True, filter out all documents with any interaction by this user
       (interaction in INTERACTION_EVENT_TYPES).
    5. Return top *k* document dicts sorted by similarity descending, with shelf='cb'.

    Args:
        user_id: ID of the user.
        k: Maximum number of recommendations to return.
        exclude_seen: If True, exclude any document the user has interacted with.

    Returns:
        List of document dicts with 'shelf': 'cb'.

    Raises:
        NotImplementedError: To be implemented by human (M5).
    """
    raise NotImplementedError("To be implemented by human (M5)")
