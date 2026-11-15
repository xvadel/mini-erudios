"""
erudios/eval/metrics.py

Offline evaluation metrics for recommender systems (S5 / M10).

Pedagogical & Methodological Foundations (Lecture Module 7):
------------------------------------------------------------
1. Ground-Truth Dilemma & Relevance Definition:
   In implicit-feedback logs, relevance is defined as:
       relevant = implicit score >= 2.0
   which corresponds to high-engagement actions:
   - 'read' with dwell_seconds >= 60 (+2.0)
   - 'save' (+3.0)
   - 'rate' with 4 or 5 stars (+4.0)
   Casual clicks ('open', score=1.0) and dismissals are not treated as relevant.

2. Offline / Online Mismatch:
   "Unseen != Negative"
   In offline logs, unobserved items were simply not presented to the user under the
   historical presentation policy (exposure / selection bias). An un-interacted document
   is not necessarily undesirable; it may simply be unexposed. Consequently, offline
   precision and recall underestimate true online user utility.

3. Beyond-Accuracy Objectives:
   Accuracy alone (Precision, nDCG) can promote narrow filter bubbles and popular bias.
   Catalog coverage and intra-list diversity measure catalog exploration and list breadth.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def precision_at_k(
    recommended: list[str],
    relevant: set[str] | list[str],
    k: int = 10,
) -> float:
    """
    Compute Precision@k.

    Fraction of top-k recommended items that are relevant to the user.

    Parameters:
    - recommended: Ordered list of recommended item IDs.
    - relevant: Set or list of relevant item IDs (ground-truth positives).
    - k: Cutoff rank (must be > 0).

    Returns:
    Float in [0.0, 1.0]. Returns 0.0 if k <= 0 or recommended is empty.
    """
    if k <= 0 or not recommended:
        return 0.0

    rec_k = recommended[:k]
    rel_set = set(relevant)
    hits = sum(1 for item in rec_k if item in rel_set)
    return float(hits) / float(k)


def ndcg_at_k(
    recommended: list[str],
    relevant: set[str] | list[str] | dict[str, float],
    k: int = 10,
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain (nDCG@k).

    Accounts for the position of relevant items with a logarithmic discount:
        DCG@k = sum_{i=1}^k (2^{rel_i} - 1) / log2(i + 1)   [or binary: rel_i / log2(i + 1)]
        nDCG@k = DCG@k / IDCG@k

    Parameters:
    - recommended: Ordered list of recommended item IDs.
    - relevant: Set/list of relevant IDs (binary 1/0), or dict mapping doc_id -> gain.
    - k: Cutoff rank (must be > 0).

    Returns:
    Float in [0.0, 1.0]. Returns 0.0 if IDCG is 0.
    """
    if k <= 0 or not recommended:
        return 0.0

    rec_k = recommended[:k]

    # Binary vs graded gains
    if isinstance(relevant, dict):
        gains = [float(relevant.get(item, 0.0)) for item in rec_k]
        ideal_gains = sorted(relevant.values(), reverse=True)[:k]
    else:
        rel_set = set(relevant)
        gains = [1.0 if item in rel_set else 0.0 for item in rec_k]
        ideal_gains = [1.0] * min(k, len(rel_set))

    if not any(g > 0.0 for g in ideal_gains):
        return 0.0

    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))

    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def catalog_coverage(
    all_recommended: list[list[str]],
    catalog: set[str] | list[str] | Iterable[str],
    k: int | None = None,
) -> float:
    """
    Compute Catalog Coverage at cutoff k.

    The fraction of unique catalog items that appear at least once across all
    users' top-k recommendation lists:
        Coverage = |union_{u} rec_u[:k]| / |catalog|

    Parameters:
    - all_recommended: List of recommendation lists (one per user).
    - catalog: Set or iterable of all available items in the system.
    - k: Optional cutoff rank per list.

    Returns:
    Float in [0.0, 1.0]. Returns 0.0 if catalog is empty.
    """
    catalog_set = set(catalog)
    if not catalog_set or not all_recommended:
        return 0.0

    seen_recs: set[str] = set()
    for rec_list in all_recommended:
        sub = rec_list[:k] if k is not None else rec_list
        seen_recs.update(sub)

    covered_items = seen_recs.intersection(catalog_set)
    return float(len(covered_items)) / float(len(catalog_set))


def intra_list_diversity(
    recommended: list[str],
    item_vectors: dict[str, np.ndarray] | None = None,
    doc_topics: dict[str, list[str]] | None = None,
    k: int | None = None,
) -> float:
    """
    Compute Intra-List Diversity (ILD) at cutoff k.

    Average pairwise distance among items in a recommendation list:
        ILD = (2 / (k * (k - 1))) * sum_{i < j} dist(d_i, d_j)
    where dist(d_i, d_j) = 1 - cosine_similarity(v_i, v_j) (if item_vectors given)
    or Jaccard distance on topic sets (if doc_topics given).

    Parameters:
    - recommended: Ordered list of recommended item IDs.
    - item_vectors: Dict mapping item ID -> dense numpy representation vector.
    - doc_topics: Dict mapping item ID -> list of topic strings.
    - k: Optional cutoff rank.

    Returns:
    Float in [0.0, 1.0]. If k <= 1, returns 0.0.
    """
    items = recommended[:k] if k is not None else recommended
    n = len(items)
    if n <= 1:
        return 0.0

    total_dist = 0.0
    pairs_count = 0

    if item_vectors is not None:
        for i in range(n):
            v1 = item_vectors.get(items[i])
            if v1 is None:
                continue
            norm1 = float(np.linalg.norm(v1))
            for j in range(i + 1, n):
                v2 = item_vectors.get(items[j])
                if v2 is None:
                    continue
                norm2 = float(np.linalg.norm(v2))
                if norm1 > 1e-9 and norm2 > 1e-9:
                    sim = float(np.dot(v1, v2) / (norm1 * norm2))
                    # Clamp cosine to [-1, 1]
                    sim = max(-1.0, min(1.0, sim))
                    dist = 1.0 - sim
                else:
                    dist = 1.0
                total_dist += dist
                pairs_count += 1

    elif doc_topics is not None:
        for i in range(n):
            t1 = set(doc_topics.get(items[i], []))
            for j in range(i + 1, n):
                t2 = set(doc_topics.get(items[j], []))
                if not t1 and not t2:
                    dist = 0.0
                else:
                    jaccard = float(len(t1 & t2)) / float(len(t1 | t2))
                    dist = 1.0 - jaccard
                total_dist += dist
                pairs_count += 1
    else:
        # Default: distinct item identity distance
        for i in range(n):
            for j in range(i + 1, n):
                dist = 1.0 if items[i] != items[j] else 0.0
                total_dist += dist
                pairs_count += 1

    if pairs_count == 0:
        return 0.0
    return float(total_dist / pairs_count)
