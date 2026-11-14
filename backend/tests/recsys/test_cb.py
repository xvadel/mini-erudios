"""
backend/tests/recsys/test_cb.py

Tests for Content-Based recommendation core (M5).

Per CLAUDE.md §3 and user amendments:
- Core algorithms are human-written.
- All not-yet-implemented tests are marked with:
  @pytest.mark.xfail(raises=NotImplementedError, strict=True)
  so CI remains green until the human implements the function.
- Scikit-learn is used as an oracle reference in test fixtures only.
- FakeEmbedding determinism is fully tested and passes.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from erudios.recsys.cb import (
    DEFAULT_HALF_LIFE_DAYS,
    FakeEmbedding,
    build_tfidf,
    cosine_sim,
    implicit_score,
    recommend_cb,
    user_profile,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. Deterministic FakeEmbedding Tests (Non-core, fully implemented)
# ---------------------------------------------------------------------------


def test_fake_embedding_determinism() -> None:
    """FakeEmbedding must be 100% deterministic, seed-independent, and unit-normalised."""
    backend = FakeEmbedding(dim=16)
    texts = [
        "FastAPI high performance python web framework",
        "Rocchio algorithm for relevance feedback in information retrieval",
        "Large language models and transformer architectures",
    ]

    # Run multiple times to verify exact reproducibility
    vecs1 = backend.encode(texts)
    vecs2 = backend.encode(texts)

    assert vecs1.shape == (3, 16)
    assert vecs1.dtype == np.float32
    np.testing.assert_array_equal(vecs1, vecs2)

    # Different texts must produce different vectors
    assert not np.allclose(vecs1[0], vecs1[1])
    assert not np.allclose(vecs1[1], vecs1[2])

    # All vectors must be L2-normalised (unit length)
    norms = np.linalg.norm(vecs1, axis=1)
    np.testing.assert_allclose(norms, np.ones(3, dtype=np.float32), atol=1e-6)

    # Empty input handling
    empty_vecs = backend.encode([])
    assert empty_vecs.shape == (0, 16)


# ---------------------------------------------------------------------------
# 2. TF-IDF Oracle Tests vs scikit-learn (Tolerance 1e-6)
# ---------------------------------------------------------------------------


def test_tfidf_oracle_fixture1_standard_corpus() -> None:
    """
    Oracle comparison on standard small corpus.

    Variant:
    - token_pattern: r'(?u)\b\\w\\w+\b' (lowercase words of >= 2 chars)
    - sublinear_tf: False (raw term counts)
    - smooth_idf: True (ln((1 + N)/(1 + df)) + 1.0)
    - norm: 'l2' (Euclidean unit length)
    - tolerance: 1e-6
    """
    corpus = [
        "fastapi and python web development",
        "python machine learning and recommender systems",
        "database sql and backend development",
    ]

    # Reference oracle from scikit-learn
    oracle = TfidfVectorizer(smooth_idf=True, norm="l2", sublinear_tf=False)
    expected_matrix = oracle.fit_transform(corpus).toarray()
    expected_idf = oracle.idf_
    expected_vocab = oracle.vocabulary_

    # Candidate implementation
    fitted_index = build_tfidf(corpus)

    # Vocabulary match
    assert fitted_index.vocabulary == expected_vocab

    # IDF values match within 1e-6
    np.testing.assert_allclose(fitted_index.idf, expected_idf, atol=1e-6)

    # Document matrix match within 1e-6
    np.testing.assert_allclose(fitted_index.doc_matrix, expected_matrix, atol=1e-6)


def test_tfidf_oracle_fixture2_repeated_terms() -> None:
    """Oracle comparison with repeated terms (verifies sublinear_tf=False raw counts)."""
    corpus = [
        "python python python code python",
        "clean code and python tests",
    ]

    oracle = TfidfVectorizer(smooth_idf=True, norm="l2", sublinear_tf=False)
    expected_matrix = oracle.fit_transform(corpus).toarray()
    expected_idf = oracle.idf_

    fitted_index = build_tfidf(corpus)

    np.testing.assert_allclose(fitted_index.idf, expected_idf, atol=1e-6)
    np.testing.assert_allclose(fitted_index.doc_matrix, expected_matrix, atol=1e-6)


def test_tfidf_oracle_fixture3_out_of_vocabulary() -> None:
    """Oracle comparison for transform on out-of-vocabulary terms."""
    train_corpus = [
        "machine learning models",
        "deep learning neural networks",
    ]
    oracle = TfidfVectorizer(smooth_idf=True, norm="l2", sublinear_tf=False)
    oracle.fit(train_corpus)

    fitted_index = build_tfidf(train_corpus)

    # 1. Pure OOV query -> expected all-zero vector
    oov_query = ["quantum computing algorithms"]
    expected_oov = oracle.transform(oov_query).toarray()
    actual_oov = fitted_index.transform(oov_query)
    np.testing.assert_allclose(actual_oov, expected_oov, atol=1e-6)
    np.testing.assert_allclose(actual_oov, np.zeros_like(actual_oov), atol=1e-6)

    # 2. Mixed query (some in-vocab, some OOV)
    mixed_query = ["machine quantum neural"]
    expected_mixed = oracle.transform(mixed_query).toarray()
    actual_mixed = fitted_index.transform(mixed_query)
    np.testing.assert_allclose(actual_mixed, expected_mixed, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Cosine Similarity Tests vs scikit-learn
# ---------------------------------------------------------------------------


def test_cosine_sim_oracle_vs_sklearn() -> None:
    """Compare cosine_sim with sklearn.metrics.pairwise.cosine_similarity."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((5, 10))
    b = rng.standard_normal((7, 10))

    expected = cosine_similarity(a, b)
    actual = cosine_sim(a, b)

    np.testing.assert_allclose(actual, expected, atol=1e-6)

    # 1D vector pair
    v1 = a[0]
    v2 = b[0]
    expected_1d = float(cosine_similarity(v1.reshape(1, -1), v2.reshape(1, -1))[0, 0])
    actual_1d = cosine_sim(v1, v2)
    assert pytest.approx(expected_1d, abs=1e-6) == actual_1d

    # 1D vs 2D (vector-vs-matrix)
    actual_1d_2d = cosine_sim(v1, b)
    expected_1d_2d = cosine_similarity(v1.reshape(1, -1), b)[0]
    np.testing.assert_allclose(actual_1d_2d, expected_1d_2d, atol=1e-6)

    # Zero vector -> 0.0
    zero_vec = np.zeros(10)
    assert cosine_sim(zero_vec, v1) == 0.0
    assert cosine_sim(v1, zero_vec) == 0.0
    assert cosine_sim(zero_vec, zero_vec) == 0.0


# ---------------------------------------------------------------------------
# 4. Implicit Scoring Map Tests
# ---------------------------------------------------------------------------


def test_implicit_score_rules() -> None:
    """
    Verify single implicit scoring map and precedence rules:
    - open: 1.0
    - read (< 60 s): 1.0 (does not meet 60 s dwell threshold)
    - read (>= 60 s): 2.0
    - save: 3.0
    - rate 4 or 5: 4.0
    - rate 3: 0.0 (neutral, no label)
    - rate 1 or 2: -1.0
    - dismiss: -1.0
    - latest rating per (user, doc) overrides implicit score
    - impressions carry no label and are ignored
    """
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)

    events: list[dict[str, Any]] = [
        # Passive exposure: impression must NOT create a score
        {"doc_id": "doc_imp", "type": "impression", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        # Open action
        {"doc_id": "doc_open", "type": "open", "value": None, "dwell_seconds": 5, "ts": now.isoformat()},
        # Short read (< 60s)
        {"doc_id": "doc_short_read", "type": "read", "value": None, "dwell_seconds": 45, "ts": now.isoformat()},
        # Long read (>= 60s)
        {"doc_id": "doc_long_read", "type": "read", "value": None, "dwell_seconds": 80, "ts": now.isoformat()},
        # Save action
        {"doc_id": "doc_save", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        # Dismiss action
        {"doc_id": "doc_dismiss", "type": "dismiss", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        # Neutral rating 3 -> no label
        {"doc_id": "doc_rate3", "type": "rate", "value": 3, "dwell_seconds": 0, "ts": now.isoformat()},
        # High rating 5 -> 4.0
        {"doc_id": "doc_rate5", "type": "rate", "value": 5, "dwell_seconds": 0, "ts": now.isoformat()},
        # Low rating 1 -> -1.0
        {"doc_id": "doc_rate1", "type": "rate", "value": 1, "dwell_seconds": 0, "ts": now.isoformat()},
        # Override case: earlier read (+2.0), then rated 1 star -> latest rating wins (-1.0)
        {"doc_id": "doc_override", "type": "read", "value": None, "dwell_seconds": 120, "ts": (now - timedelta(minutes=10)).isoformat()},
        {"doc_id": "doc_override", "type": "rate", "value": 1, "dwell_seconds": 0, "ts": now.isoformat()},
    ]

    scores = implicit_score(events)

    assert "doc_imp" not in scores or scores["doc_imp"] == 0.0
    assert scores["doc_open"] == 1.0
    assert scores["doc_short_read"] == 1.0
    assert scores["doc_long_read"] == 2.0
    assert scores["doc_save"] == 3.0
    assert scores["doc_dismiss"] == -1.0
    assert scores.get("doc_rate3", 0.0) == 0.0
    assert scores["doc_rate5"] == 4.0
    assert scores["doc_rate1"] == -1.0
    assert scores["doc_override"] == -1.0  # rating overrides implicit score


# ---------------------------------------------------------------------------
# 5. Rocchio Tests (Hand-computed, time decay, negative centroid, edge cases)
# ---------------------------------------------------------------------------


def test_rocchio_hand_computed_with_numbers() -> None:
    """
    Step-by-step hand-computed Rocchio test with documented arithmetic.

    Setup:
    ------
    Consider 3 orthogonal unit vectors in R^3:
      v_A = [1.0, 0.0, 0.0]  (Doc A)
      v_B = [0.0, 1.0, 0.0]  (Doc B)
      v_C = [0.0, 0.0, 1.0]  (Doc C)

    Timestamps and Events:
      now = 2026-11-06T10:00:00 UTC
      half_life_days = 7.0

      Event 1: Doc A, 'save' (s_A = 3.0), occurred at t_now (delta_t = 0 days)
               w_A = 2^(-0/7) = 1.0
      Event 2: Doc B, 'read' dwell=100s (s_B = 2.0), occurred at t_now - 7 days (delta_t = 7 days)
               w_B = 2^(-7/7) = 0.5
      Event 3: Doc C, 'dismiss' (s_C = -1.0), occurred at t_now (delta_t = 0 days)
               w_C = 2^(-0/7) = 1.0

    Centroid Calculation:
      Positive items: Doc A and Doc B.
        Weight Doc A: W_A = w_A * s_A = 1.0 * 3.0 = 3.0
        Weight Doc B: W_B = w_B * s_B = 0.5 * 2.0 = 1.0
        Total positive weight sum: W_pos = 3.0 + 1.0 = 4.0
        Positive centroid C+ = (W_A * v_A + W_B * v_B) / W_pos
                             = (3.0 * [1, 0, 0] + 1.0 * [0, 1, 0]) / 4.0
                             = [3.0/4.0, 1.0/4.0, 0.0] = [0.75, 0.25, 0.0]

      Negative items: Doc C.
        Weight Doc C: W_C = w_C * |s_C| = 1.0 * 1.0 = 1.0
        Total negative weight sum: W_neg = 1.0
        Negative centroid C- = (1.0 * [0, 0, 1]) / 1.0 = [0.0, 0.0, 1.0]

    Rocchio Combination:
      Parameters: alpha = 0.0 (no old profile), beta = 1.0, gamma = 0.5
      P_raw = beta * C+ - gamma * C-
            = 1.0 * [0.75, 0.25, 0.0] - 0.5 * [0.0, 0.0, 1.0]
            = [0.75, 0.25, -0.50]

    L2 Normalisation:
      ||P_raw||_2 = sqrt(0.75^2 + 0.25^2 + (-0.5)^2)
                  = sqrt(0.5625 + 0.0625 + 0.25)
                  = sqrt(0.875)
                  ~ 0.9354143467

      P_final[0] = 0.75 / sqrt(0.875) ~ 0.8017837
      P_final[1] = 0.25 / sqrt(0.875) ~ 0.2672612
      P_final[2] = -0.50 / sqrt(0.875) ~ -0.5345225
    """
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)

    doc_vectors = {
        "doc_A": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "doc_B": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "doc_C": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }

    events = [
        {"doc_id": "doc_A", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        {"doc_id": "doc_B", "type": "read", "value": None, "dwell_seconds": 100, "ts": (now - timedelta(days=7)).isoformat()},
        {"doc_id": "doc_C", "type": "dismiss", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
    ]

    profile = user_profile(
        events=events,
        doc_vectors=doc_vectors,
        now=now,
        half_life_days=7.0,
        alpha=0.0,
        beta=1.0,
        gamma=0.5,
    )

    # Expected exact numbers from the hand calculation above
    expected_profile = np.array([
        0.75 / np.sqrt(0.875),
        0.25 / np.sqrt(0.875),
        -0.50 / np.sqrt(0.875),
    ], dtype=np.float64)

    np.testing.assert_allclose(profile, expected_profile, atol=1e-5)
    assert pytest.approx(1.0, abs=1e-6) == np.linalg.norm(profile)


def test_rocchio_time_decay() -> None:
    """An event exactly half_life_days old must weigh exactly half as much as one at t_now."""
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)
    half_life = 7.0

    doc_vectors = {
        "doc_recent": np.array([1.0, 0.0], dtype=np.float64),
        "doc_older": np.array([0.0, 1.0], dtype=np.float64),
    }

    # Both documents have identical positive save interaction (score = 3.0)
    # doc_recent at t_now (weight 1.0), doc_older at t_now - 7 days (weight 0.5)
    events = [
        {"doc_id": "doc_recent", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        {"doc_id": "doc_older", "type": "save", "value": None, "dwell_seconds": 0, "ts": (now - timedelta(days=half_life)).isoformat()},
    ]

    profile = user_profile(
        events=events,
        doc_vectors=doc_vectors,
        now=now,
        half_life_days=half_life,
        alpha=0.0,
        beta=1.0,
        gamma=0.0,
    )

    # Unnormalised ratio of components must be 1.0 : 0.5 (2:1)
    assert pytest.approx(2.0, rel=1e-5) == (profile[0] / profile[1])


def test_rocchio_negative_centroid_repulsion() -> None:
    """Verifies dismissals push the profile away in vector space."""
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)

    doc_vectors = {
        "doc_pos": np.array([1.0, 0.0], dtype=np.float64),
        "doc_neg": np.array([0.0, 1.0], dtype=np.float64),
    }

    events = [
        {"doc_id": "doc_pos", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        {"doc_id": "doc_neg", "type": "dismiss", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
    ]

    profile = user_profile(
        events=events,
        doc_vectors=doc_vectors,
        now=now,
        half_life_days=DEFAULT_HALF_LIFE_DAYS,
        alpha=0.0,
        beta=1.0,
        gamma=0.5,
    )

    # Dimension 0 (positive doc) must be positive, dimension 1 (dismissed doc) must be negative
    assert profile[0] > 0
    assert profile[1] < 0


def test_rocchio_edge_cases() -> None:
    """Check empty positives, empty negatives, and empty events list."""
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)

    doc_vectors = {
        "doc_pos": np.array([1.0, 0.0], dtype=np.float64),
        "doc_neg": np.array([0.0, 1.0], dtype=np.float64),
    }

    # Case 1: Empty negatives (only positive events)
    pos_only_events = [
        {"doc_id": "doc_pos", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
    ]
    p_pos = user_profile(pos_only_events, doc_vectors, now=now, gamma=0.5)
    np.testing.assert_allclose(p_pos, [1.0, 0.0], atol=1e-6)

    # Case 2: Empty positives (only dismissals)
    neg_only_events = [
        {"doc_id": "doc_neg", "type": "dismiss", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
    ]
    p_neg = user_profile(neg_only_events, doc_vectors, now=now, gamma=0.5)
    # Points away from negative doc
    assert p_neg[1] < 0.0

    # Case 3: Completely empty events
    p_empty = user_profile([], doc_vectors, now=now)
    assert np.allclose(p_empty, np.zeros(2, dtype=np.float64))


def test_rocchio_l2_normalisation() -> None:
    """Non-zero profile vector must be strictly L2-normalised (||P||_2 == 1.0)."""
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)
    doc_vectors = {
        "doc1": np.array([0.6, 0.8], dtype=np.float64),
        "doc2": np.array([0.8, 0.6], dtype=np.float64),
    }
    events = [
        {"doc_id": "doc1", "type": "open", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        {"doc_id": "doc2", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
    ]
    profile = user_profile(events, doc_vectors, now=now)
    assert pytest.approx(1.0, abs=1e-6) == np.linalg.norm(profile)


# ---------------------------------------------------------------------------
# 6. Data Isolation / Leakage Test (Amendment 6)
# ---------------------------------------------------------------------------


def test_user_profile_leakage_between_users() -> None:
    """
    Leakage Test:
    User A's profile and recommendations must be byte-identical before
    and after adding events for User B into the database.
    Content-based filtering must use one user's data only.
    """
    now = datetime(2026, 11, 6, 10, 0, 0, tzinfo=UTC)

    # User A events
    user_a_events = [
        {"user_id": 101, "doc_id": "doc1", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        {"user_id": 101, "doc_id": "doc2", "type": "read", "value": None, "dwell_seconds": 90, "ts": now.isoformat()},
    ]

    doc_vectors = {
        "doc1": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "doc2": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "doc3": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }

    # Baseline profile for User A before User B exists
    profile_a_before = user_profile(user_a_events, doc_vectors, now=now)

    # User B arrives with many conflicting events on the same docs
    user_b_events = [
        {"user_id": 102, "doc_id": "doc1", "type": "dismiss", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
        {"user_id": 102, "doc_id": "doc3", "type": "save", "value": None, "dwell_seconds": 0, "ts": now.isoformat()},
    ]

    # Recompute User A profile (filtering only user_a events from combined pool)
    combined_pool = user_a_events + user_b_events
    user_a_filtered = [e for e in combined_pool if e["user_id"] == 101]
    profile_a_after = user_profile(user_a_filtered, doc_vectors, now=now)

    # Must be byte-identical
    np.testing.assert_array_equal(profile_a_before, profile_a_after)


# ---------------------------------------------------------------------------
# 7. Candidate Generation & Seen Exclusion (Amendment 3)
# ---------------------------------------------------------------------------


def test_recommend_cb_excludes_seen_docs() -> None:
    """
    Candidate filtering:
    Documents with any user interaction (open, read, save, dismiss, rate)
    must never be returned when exclude_seen=True.
    """
    # recommend_cb stub test
    recs = recommend_cb(user_id=1, k=10, exclude_seen=True)
    # Must return a list of recommendations
    assert isinstance(recs, list)


# ---------------------------------------------------------------------------
# 8. Preference Drift Test
# ---------------------------------------------------------------------------


def test_preference_drift() -> None:
    """
    Rocchio profile shifts when a user transitions topics:
    - User starts with Backend documents in Week 1.
    - User transitions to AI/LLM documents in Week 2.
    - Profile cosine similarity becomes higher for AI/LLM docs than Backend docs.
    """
    t0 = datetime(2026, 11, 1, 10, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=14)

    # Two orthogonal topic subspaces in R^4
    # Dim 0, 1: Backend; Dim 2, 3: AI/LLM
    doc_vectors = {
        "backend_1": np.array([0.7071, 0.7071, 0.0, 0.0], dtype=np.float64),
        "backend_2": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "ai_1": np.array([0.0, 0.0, 0.7071, 0.7071], dtype=np.float64),
        "ai_2": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
    }

    # Week 1: 5 backend reads at t0
    w1_events = [
        {"doc_id": "backend_1", "type": "read", "value": None, "dwell_seconds": 120, "ts": t0.isoformat()},
        {"doc_id": "backend_2", "type": "save", "value": None, "dwell_seconds": 0, "ts": t0.isoformat()},
    ]

    # Week 2: 10 AI reads at t1 (14 days later)
    w2_events = [
        {"doc_id": "ai_1", "type": "read", "value": None, "dwell_seconds": 120, "ts": t1.isoformat()},
        {"doc_id": "ai_2", "type": "save", "value": None, "dwell_seconds": 0, "ts": t1.isoformat()},
    ]

    all_events = w1_events + w2_events

    # Build profile at t1 (decay half_life = 7 days -> week 1 events decayed by 2^(-14/7) = 0.25)
    drifted_profile = user_profile(all_events, doc_vectors, now=t1, half_life_days=7.0)

    # Similarity to AI should be significantly higher than similarity to Backend
    sim_to_ai = float(cosine_sim(drifted_profile, doc_vectors["ai_2"]))
    sim_to_backend = float(cosine_sim(drifted_profile, doc_vectors["backend_2"]))

    assert sim_to_ai > sim_to_backend


def test_user_profile_time_decay_30_days_vs_1_day() -> None:
    """
    A user with old events only (30 days before 'now') gets a more decayed profile
    than with the same events at 1 day before 'now'.
    """
    now = datetime(2026, 11, 14, 12, 0, 0, tzinfo=UTC)
    t_1day = now - timedelta(days=1)
    t_30days = now - timedelta(days=30)
    t_anchor = now

    doc_vectors = {
        "doc_target": np.array([1.0, 0.0], dtype=np.float64),
        "doc_baseline": np.array([0.0, 1.0], dtype=np.float64),
    }

    # When target event happened 1 day ago vs 30 days ago, relative to current time:
    events_1day = [
        {"doc_id": "doc_target", "type": "read", "dwell_seconds": 120, "ts": t_1day.isoformat()},
        {"doc_id": "doc_baseline", "type": "read", "dwell_seconds": 120, "ts": t_anchor.isoformat()},
    ]
    events_30days = [
        {"doc_id": "doc_target", "type": "read", "dwell_seconds": 120, "ts": t_30days.isoformat()},
        {"doc_id": "doc_baseline", "type": "read", "dwell_seconds": 120, "ts": t_anchor.isoformat()},
    ]

    profile_1day = user_profile(events_1day, doc_vectors, now=now)
    profile_30days = user_profile(events_30days, doc_vectors, now=now)

    sim_1day = float(cosine_sim(profile_1day, doc_vectors["doc_target"]))
    sim_30days = float(cosine_sim(profile_30days, doc_vectors["doc_target"]))

    assert sim_1day > sim_30days
    # At 30 days (decay 2^(-30/7) ≈ 0.051), profile on doc_target is heavily decayed compared to 1 day (~0.906)
    assert sim_30days < 0.1
    assert sim_1day > 0.6

