"""
backend/tests/eval/test_metrics.py

Hand-computed unit tests for offline recommendation evaluation metrics (S5 / M10).
"""

from __future__ import annotations

import math

import numpy as np
from erudios.eval.metrics import (
    catalog_coverage,
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
)


def test_precision_at_k_hand_computed():
    rec = ["doc1", "doc2", "doc3", "doc4", "doc5"]
    rel = {"doc1", "doc3", "doc99"}

    # k=1: rec[:1]=["doc1"], hits=1 -> 1/1 = 1.0
    assert precision_at_k(rec, rel, k=1) == 1.0

    # k=2: rec[:2]=["doc1", "doc2"], hits=1 -> 1/2 = 0.5
    assert precision_at_k(rec, rel, k=2) == 0.5

    # k=3: rec[:3]=["doc1", "doc2", "doc3"], hits=2 -> 2/3
    assert abs(precision_at_k(rec, rel, k=3) - (2.0 / 3.0)) < 1e-6

    # k=5: hits=2 -> 2/5 = 0.4
    assert precision_at_k(rec, rel, k=5) == 0.4

    # Edge cases
    assert precision_at_k(rec, rel, k=0) == 0.0
    assert precision_at_k([], rel, k=5) == 0.0
    assert precision_at_k(rec, set(), k=5) == 0.0


def test_ndcg_at_k_hand_computed():
    rec = ["doc1", "doc2", "doc3", "doc4"]
    rel = {"doc1", "doc3"}

    # At k=1: doc1 is relevant at rank 1 -> DCG=1/log2(2)=1, IDCG=1 -> nDCG=1.0
    assert ndcg_at_k(rec, rel, k=1) == 1.0

    # At k=2: doc1 at rank 1, doc2 at rank 2 (not relevant)
    # DCG = 1.0, IDCG = 1.0 + 1/log2(3) = 1.63092975
    expected_ndcg_2 = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert abs(ndcg_at_k(rec, rel, k=2) - expected_ndcg_2) < 1e-6

    # At k=3: doc1 at rank 1 (1.0), doc2 at rank 2 (0.0), doc3 at rank 3 (1/log2(4) = 0.5)
    # DCG@3 = 1.0 + 0.5 = 1.5
    # IDCG@3 = 1.0 + 1/log2(3) (since only 2 items are relevant)
    expected_ndcg_3 = 1.5 / (1.0 + 1.0 / math.log2(3))
    assert abs(ndcg_at_k(rec, rel, k=3) - expected_ndcg_3) < 1e-6

    # Perfect ranking: both relevant items at the top
    perfect_rec = ["doc1", "doc3", "doc2", "doc4"]
    assert ndcg_at_k(perfect_rec, rel, k=2) == 1.0
    assert ndcg_at_k(perfect_rec, rel, k=4) == 1.0

    # Zero relevant items
    assert ndcg_at_k(rec, {"doc99"}, k=4) == 0.0
    assert ndcg_at_k([], rel, k=5) == 0.0


def test_catalog_coverage_hand_computed():
    catalog = {"d1", "d2", "d3", "d4", "d5"}

    # 3 users, top-2 recommendations
    all_recs = [
        ["d1", "d2"],
        ["d2", "d3"],
        ["d1", "d3"],
    ]

    # Union of all recommendations = {"d1", "d2", "d3"} (3 out of 5)
    assert catalog_coverage(all_recs, catalog, k=2) == 0.60

    # Cutoff at k=1: recommendations are ["d1"], ["d2"], ["d1"] -> union = {"d1", "d2"} (2 out of 5)
    assert catalog_coverage(all_recs, catalog, k=1) == 0.40

    # Empty edge cases
    assert catalog_coverage([], catalog) == 0.0
    assert catalog_coverage(all_recs, set()) == 0.0


def test_intra_list_diversity_hand_computed():
    # Test with orthogonal vectors (similarity = 0 -> distance = 1.0)
    vectors = {
        "d1": np.array([1.0, 0.0, 0.0]),
        "d2": np.array([0.0, 1.0, 0.0]),
        "d3": np.array([0.0, 0.0, 1.0]),
    }
    # 3 pairs: (d1, d2), (d1, d3), (d2, d3), all dist = 1.0 -> ILD = 1.0
    ild_ortho = intra_list_diversity(["d1", "d2", "d3"], item_vectors=vectors)
    assert abs(ild_ortho - 1.0) < 1e-6

    # Test with collinear vectors (similarity = 1.0 -> distance = 0.0)
    identical_vecs = {
        "d1": np.array([2.0, 4.0]),
        "d2": np.array([1.0, 2.0]),
    }
    ild_collinear = intra_list_diversity(["d1", "d2"], item_vectors=identical_vecs)
    assert abs(ild_collinear - 0.0) < 1e-6

    # Test with topic Jaccard distance
    topics = {
        "d1": ["python", "apis"],
        "d2": ["apis", "backend"],
    }
    # Intersection = {"apis"} (1), Union = {"python", "apis", "backend"} (3)
    # Jaccard sim = 1/3 -> Jaccard dist = 1 - 1/3 = 2/3
    ild_topics = intra_list_diversity(["d1", "d2"], doc_topics=topics)
    assert abs(ild_topics - (2.0 / 3.0)) < 1e-6

    # List of length 1 -> 0.0
    assert intra_list_diversity(["d1"], item_vectors=vectors) == 0.0
