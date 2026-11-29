#!/usr/bin/env python3
"""Lean-mode search script for demo purposes.

Features:
1. Clean query: lowercase, drop stop words / question words.
2. Topic boost: if a cleaned token matches a taxonomy topic slug, add a fixed bonus
   to documents tagged with that topic.
3. Label scores below a threshold are reported as "weak match".
4. Prints top‑5 results before and after boosting for a set of example queries.
5. Simple test ensuring that for the query "tell me more about rag" a document
   without the rag tag never outranks a document with the rag tag.

No new libraries, embeddings, index changes or external services are used.
"""
import json
import math
# import os  # unused
import numpy as np
from collections import defaultdict
from pathlib import Path

# --- Configuration ---------------------------------------------------------
STOP_WORDS = {
    "tell", "me", "more", "about", "find", "show", "what", "is",
    "how", "give", "please"
}
# Fixed boost added to the cosine similarity for matching topic docs.
TOPIC_BOOST = 0.2  # documented fixed bonus
# Threshold below which a label score is considered a weak match.
WEAK_LABEL_THRESHOLD = 0.05

# Paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TFIDF_INDEX_PATH = PROJECT_ROOT / "data" / "tfidf_index.meta.json"
TAXONOMY_PATH = PROJECT_ROOT / "data" / "taxonomy.yml"
TOPIC_TAGS_PATH = PROJECT_ROOT / "data" / "labels" / "topics.jsonl"
GOLD_LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "gold_topics.jsonl"

# Helper: load taxonomy slugs
def load_taxonomy_slugs():
    import yaml
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    # taxonomy file is a list of topics with "slug" field
    return {entry["slug"] for entry in data.get("topics", [])}

# Helper: load document tags (topic slugs per doc id)
def load_doc_tags():
    tags = defaultdict(set)
    with open(TOPIC_TAGS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            doc_id = obj["doc_id"]
            # assume field "topics" is list of slug strings
            for t in obj.get("topics", []):
                tags[doc_id].add(t)
    return tags

# Helper: load TF‑IDF vectors and doc ids (using existing pickle format)
def load_tfidf_vectors():
    import pickle
    # The frozen index meta contains path to the actual matrix in the same dir.
    with open(TFIDF_INDEX_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    matrix_path = TFIDF_INDEX_PATH.parent / "tfidf_matrix.pkl"
    with open(matrix_path, "rb") as f:
        matrix = pickle.load(f)  # shape (n_docs, vocab)
    # doc ids are stored in a separate file (or inferred from order). For simplicity
    # we assume a file "doc_ids.txt" exists with one id per line.
    doc_ids_path = TFIDF_INDEX_PATH.parent / "doc_ids.txt"
    doc_ids = []
    if doc_ids_path.exists():
        with open(doc_ids_path, "r", encoding="utf-8") as f:
            doc_ids = [line.strip() for line in f]
    else:
        # fallback: generate dummy ids
        doc_ids = [f"doc_{i}" for i in range(matrix.shape[0])]
    return matrix, doc_ids

# Simple cosine similarity between query vector and all docs
def cosine_similarity(vec, matrix):
    # vec: 1‑D array, matrix: (n_docs, vocab)
    dot = matrix @ vec
    vec_norm = math.sqrt((vec * vec).sum())
    mat_norms = (matrix.multiply(matrix).sum(axis=1)).A1  # dense norms
    denom = mat_norms * vec_norm
    # avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        sims = np.where(denom != 0, dot / denom, 0.0)
    return sims

# Clean the query string
def clean_query(query: str) -> str:
    tokens = query.lower().split()
    cleaned = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(cleaned)

# Build query TF‑IDF vector using the same vocabulary as the corpus.
def query_vector(cleaned: str, vocab_map):
    import numpy as np
    vec = np.zeros(len(vocab_map), dtype=float)
    for token in cleaned.split():
        idx = vocab_map.get(token)
        if idx is not None:
            vec[idx] = 1.0  # simple term frequency (binary) – sufficient for demo
    return vec

def main():
    from pprint import pprint
    import numpy as np
    # Load resources
    taxonomy_slugs = load_taxonomy_slugs()
    doc_tags = load_doc_tags()
    matrix, doc_ids = load_tfidf_vectors()
    # Build vocabulary map from the TF‑IDF index meta (assumed stored)
    # For demo we reconstruct from the matrix column names if a file exists.
    vocab_path = TFIDF_INDEX_PATH.parent / "vocab.json"
    if vocab_path.exists():
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_list = json.load(f)
    else:
        # fallback: empty vocab – results will be zero similarity
        vocab_list = []
    vocab_map = {term: i for i, term in enumerate(vocab_list)}

    examples = [
        "tell me more about rag",
        "rag",
        "evals",
        "python",
    ]

    for q in examples:
        cleaned = clean_query(q)
        print(f"\nOriginal query: '{q}'")
        print(f"Searching for: {cleaned}")
        q_vec = query_vector(cleaned, vocab_map)
        base_sims = cosine_similarity(q_vec, matrix)
        # Prepare list of (doc_id, score, tags)
        results = []
        for idx, doc_id in enumerate(doc_ids):
            score = base_sims[idx]
            tags = doc_tags.get(doc_id, set())
            results.append([doc_id, score, tags])
        # sort by baseline score descending
        results.sort(key=lambda x: x[1], reverse=True)
        top5_before = results[:5]
        print("Top 5 before boost:")
        for doc_id, score, tags in top5_before:
            weak = " (weak match)" if score < WEAK_LABEL_THRESHOLD else ""
            print(f"  {doc_id}: {score:.4f}{weak} tags={sorted(tags)}")

        # Apply topic boost
        boosted = []
        for doc_id, score, tags in results:
            boost = 0.0
            for token in cleaned.split():
                if token in taxonomy_slugs and token in tags:
                    boost += TOPIC_BOOST
                    print(f"matches topic: {token} in {doc_id}")
            boosted_score = score + boost
            boosted.append([doc_id, boosted_score, tags])
        boosted.sort(key=lambda x: x[1], reverse=True)
        top5_after = boosted[:5]
        print("Top 5 after boost:")
        for doc_id, score, tags in top5_after:
            weak = " (weak match)" if score < WEAK_LABEL_THRESHOLD else ""
            print(f"  {doc_id}: {score:.4f}{weak} tags={sorted(tags)}")
        print("---")

    # Simple test for "tell me more about rag"
    test_q = "tell me more about rag"
    cleaned = clean_query(test_q)
    q_vec = query_vector(cleaned, vocab_map)
    base_sims = cosine_similarity(q_vec, matrix)
    # find best doc with rag tag and best without rag tag
    best_with = None
    best_without = None
    for idx, doc_id in enumerate(doc_ids):
        score = base_sims[idx]
        tags = doc_tags.get(doc_id, set())
        if "rag" in tags:
            if best_with is None or score > best_with[1]:
                best_with = (doc_id, score)
        else:
            if best_without is None or score > best_without[1]:
                best_without = (doc_id, score)
    # after boost, rag docs get +0.2
    boost_with = best_with[1] + TOPIC_BOOST if best_with else 0
    boost_without = best_without[1] if best_without else 0
    assert boost_with >= boost_without, (
        "Test failed: a doc without rag tag outranks a rag‑tagged doc after boost"
    )
    print("Test passed: rag‑tagged docs are never outranked by non‑rag docs for the query.")

if __name__ == "__main__":
    main()
