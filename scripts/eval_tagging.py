"""
scripts/eval_tagging.py

Evaluation script for LLM topic tagging (M2).

Usage:
    uv run python scripts/eval_tagging.py

Reads:  data/labels/gold_topics.jsonl  (40 human labels: {"id": "...", "topics": [...]})
        data/corpus/*.jsonl            (corpus docs)

Outputs:
    - Comparison table printed to stdout: prompt_version | micro_F1 | schema_valid_rate
      | avg_latency_ms | total_cost_usd | n_docs | empty_gold | tagged_anyway
    - reports/tagging_eval.md

Rules & Metric Definition:
    - The 40-label requirement counts every labelled document in gold_topics.jsonl,
      including documents with an empty topics list (topics: []).
    - Metric treatment of empty gold sets:
      * An empty prediction (pred: []) on an empty gold doc (gold: []) is a correct
        rejection / correct "none" (0 TP, 0 FP, 0 FN).
      * Any predicted topic on an empty gold doc is a false positive (FP += len(pred)).
      * An empty prediction on a non-empty gold doc is a false negative (FN += len(gold)).
    - The evaluation reports separately:
      * empty_gold: number of gold docs with no topic (gold: []).
      * tagged_anyway: number of such empty-gold docs that the tagger tagged anyway (pred non-empty).

Rule: no "improved" claim without numbers — the script enforces this by showing both rows.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from erudios.llm.client import load_dotenv  # noqa: E402

load_dotenv()

LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "gold_topics.jsonl"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
REPORTS_DIR = PROJECT_ROOT / "reports"
CACHE_PATH = PROJECT_ROOT / "data" / "labels" / ".eval_cache.json"

GOLD_REQUIRED_COUNT = 40  # expected number of gold labels


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _micro_f1(
    predictions: dict[str, list[str]],
    labels: dict[str, list[str]],
) -> float:
    """
    Compute micro-averaged F1 over multi-label topic predictions.

    Empty gold set treatment:
      - An empty prediction on an empty gold doc is a correct "none" (0 TP, 0 FP, 0 FN).
      - Any predicted topic on an empty gold doc is counted as a false positive (FP).
      - An empty prediction on a non-empty gold doc is counted as false negatives (FN).

    Args:
        predictions: {doc_id: predicted_topics}
        labels:      {doc_id: ground_truth_topics}

    Returns:
        Micro-F1 in [0, 1].
    """
    tp = fp = fn = 0
    for doc_id, true_topics in labels.items():
        pred_topics = set(predictions.get(doc_id, []))
        true_set = set(true_topics)
        tp += len(pred_topics & true_set)
        fp += len(pred_topics - true_set)
        fn += len(true_set - pred_topics)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _per_topic_metrics(
    predictions: dict[str, list[str]],
    labels: dict[str, list[str]],
    taxonomy: list[str],
) -> dict[str, dict[str, float]]:
    """Return per-topic precision and recall."""
    result: dict[str, dict[str, float]] = {}
    for topic in taxonomy:
        tp = fp = fn = 0
        for doc_id, true_topics in labels.items():
            predicted = set(predictions.get(doc_id, []))
            true_set = set(true_topics)
            if topic in predicted and topic in true_set:
                tp += 1
            elif topic in predicted and topic not in true_set:
                fp += 1
            elif topic not in predicted and topic in true_set:
                fn += 1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        result[topic] = {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}
    return result


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def _load_corpus() -> dict[str, Any]:
    """Return a dict mapping doc_id -> Document dict from corpus/*.jsonl."""
    docs: dict[str, Any] = {}
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                doc = json.loads(line)
                docs[doc["id"]] = doc
    return docs


def _load_labels() -> dict[str, list[str]]:
    """Load gold ground-truth labels from gold_topics.jsonl.

    Only reads data/labels/gold_topics.jsonl — never topics.jsonl.
    The 40-label requirement counts every labelled document, including those
    with an empty topics list (topics: []).
    Raises SystemExit with a clear message if the file is missing or does not
    contain exactly GOLD_REQUIRED_COUNT entries.
    """
    if not LABELS_PATH.exists():
        print(
            f"[eval_tagging] Gold labels file not found: {LABELS_PATH}\n"
            "Run the interactive labeller first:\n"
            "  uv run python scripts/make_gold_sample.py\n"
            "  uv run python scripts/label_gold.py\n"
            "gold_topics.jsonl must contain exactly 40 human-labelled entries."
        )
        sys.exit(0)

    labels: dict[str, list[str]] = {}
    for line in LABELS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            labels[entry["id"]] = entry.get("topics", [])

    if len(labels) != GOLD_REQUIRED_COUNT:
        print(
            f"[eval_tagging] Expected exactly {GOLD_REQUIRED_COUNT} gold labels in "
            f"{LABELS_PATH}, found {len(labels)} (including empty topic lists).\n"
            "Complete the labelling session before running evaluation."
        )
        sys.exit(1)

    return labels


def _load_taxonomy() -> list[str]:
    """Load taxonomy slugs."""
    import yaml  # noqa: PLC0415

    taxonomy_path = PROJECT_ROOT / "data" / "taxonomy.yml"
    with taxonomy_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return [t["slug"] for t in data["topics"]]


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def _run_eval(
    prompt_version: str,
    corpus: dict[str, Any],
    labels: dict[str, list[str]],
    client: Any,
    *,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run tagging for all labelled docs with *prompt_version*.

    When *cache* is provided (a dict keyed by version → {doc_id: topics}),
    already-computed results are reused and new results are saved after every
    doc so the run is fully resumable.

    Returns a dict with evaluation metrics.
    """
    from erudios.corpus.schema import Document  # noqa: PLC0415
    from erudios.corpus.tagging import tag  # noqa: PLC0415

    version_cache: dict[str, list[str]] = {}
    if cache is not None:
        version_cache = cache.setdefault(prompt_version, {})

    predictions: dict[str, list[str]] = {}
    schema_valid = 0
    total = 0
    latencies_ms: list[float] = []

    request_delay = float(os.getenv("EVAL_REQUEST_DELAY", "4.0"))

    for idx, (doc_id, true_topics) in enumerate(labels.items()):  # noqa: B007
        raw = corpus.get(doc_id)
        if raw is None:
            continue
        doc = Document.model_validate(raw)

        # --- cache hit: skip LLM call ---
        if doc_id in version_cache:
            topics = version_cache[doc_id]
            predictions[doc_id] = topics
            total += 1
            if topics is not None:
                schema_valid += 1
            print(f"  [{total}/{len(labels)}] {doc.title[:60]!r} → {topics}  [cached]")
            continue

        if idx > 0 and request_delay > 0:
            time.sleep(request_delay)

        t0 = time.perf_counter()
        topics = tag(doc, client, prompt_version=prompt_version)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        predictions[doc_id] = topics
        latencies_ms.append(elapsed_ms)
        total += 1
        if topics is not None:
            schema_valid += 1
        print(f"  [{total}/{len(labels)}] {doc.title[:60]!r} → {topics}")

        # persist to cache so reruns skip this doc
        if cache is not None:
            version_cache[doc_id] = topics
            try:
                CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    micro_f1 = _micro_f1(predictions, labels)
    schema_valid_rate = schema_valid / total if total else 0.0
    avg_latency_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    # Separate metrics for empty gold docs
    empty_gold_doc_ids = [doc_id for doc_id, true_topics in labels.items() if not true_topics]
    empty_gold_count = len(empty_gold_doc_ids)
    empty_gold_tagged_anyway = sum(
        1 for doc_id in empty_gold_doc_ids if len(predictions.get(doc_id, [])) > 0
    )

    # Cost (only available from OpenAIClient)
    total_cost_usd = 0.0
    if hasattr(client, "usage"):
        total_cost_usd = client.usage.estimated_cost_usd

    return {
        "prompt_version": prompt_version,
        "micro_f1": micro_f1,
        "schema_valid_rate": schema_valid_rate,
        "avg_latency_ms": avg_latency_ms,
        "total_cost_usd": total_cost_usd,
        "n_docs": total,
        "empty_gold_count": empty_gold_count,
        "empty_gold_tagged_anyway": empty_gold_tagged_anyway,
        "predictions": predictions,
    }


def _fmt_table(rows: list[dict[str, Any]]) -> str:
    """Format evaluation results as a markdown table."""
    header = (
        "| prompt_version | micro_F1 | schema_valid_rate | avg_latency_ms "
        "| total_cost_usd | n_docs | empty_gold | tagged_anyway |"
    )
    sep = "|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['prompt_version']} "
            f"| {r['micro_f1']:.4f} "
            f"| {r['schema_valid_rate']:.4f} "
            f"| {r['avg_latency_ms']:.1f} "
            f"| {r['total_cost_usd']:.6f} "
            f"| {r['n_docs']} "
            f"| {r.get('empty_gold_count', 0)} "
            f"| {r.get('empty_gold_tagged_anyway', 0)} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Entry point for the evaluation script."""
    if not LABELS_PATH.exists():
        print(
            f"[eval_tagging] Labels file not found: {LABELS_PATH}\n"
            "Human-provided labels are required to run this evaluation.\n"
            "Create data/labels/topics.jsonl with lines:\n"
            '  {"id": "<sha1-of-canonical-url>", "topics": ["slug1", "slug2"]}\n'
            "Then re-run this script."
        )
        sys.exit(0)

    # Require LLM_API_KEY for real evaluation
    if not os.getenv("LLM_API_KEY"):
        print(
            "[eval_tagging] LLM_API_KEY is not set.\n"
            "Set it in your .env file or environment and re-run.\n"
            "Without a key, the evaluation cannot call the LLM."
        )
        sys.exit(1)

    from erudios.llm.client import FallbackClient, make_client  # noqa: PLC0415

    corpus = _load_corpus()
    labels = _load_labels()
    taxonomy = _load_taxonomy()

    print(f"[eval_tagging] Loaded {len(corpus)} corpus docs, {len(labels)} labelled docs.")

    # Load disk cache (resumable across interrupted runs)
    cache: dict[str, Any] = {}
    if CACHE_PATH.exists():
        try:
            cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            cached_total = sum(len(v) for v in cache.values())
            if cached_total:
                print(f"[eval_tagging] Resuming from cache ({cached_total} results already saved).")
        except Exception:
            cache = {}

    results: list[dict[str, Any]] = []
    for version in ("v1", "v2"):
        print(f"\n[eval_tagging] Running prompt {version}…")
        client = make_client()
        row = _run_eval(version, corpus, labels, client, cache=cache)
        if isinstance(client, FallbackClient):
            row["fallback_count"] = client.fallback_count
        results.append(row)
        print(
            f"  micro_F1={row['micro_f1']:.4f}  schema_valid={row['schema_valid_rate']:.4f}"
            f"  avg_latency={row['avg_latency_ms']:.0f}ms  cost=${row['total_cost_usd']:.4f}"
            f"  empty_gold={row['empty_gold_count']}  tagged_anyway={row['empty_gold_tagged_anyway']}"
        )

    # Print comparison table
    table = _fmt_table(results)
    print("\n## Prompt comparison\n")
    print(table)

    # Per-topic breakdown
    print("\n## Per-topic metrics (v1 vs v2)\n")
    per_topic_rows = []
    for version_result in results:
        preds = version_result["predictions"]
        per_topic = _per_topic_metrics(preds, labels, taxonomy)
        for topic, metrics in per_topic.items():
            per_topic_rows.append({
                "version": version_result["prompt_version"],
                "topic": topic,
                **metrics,
            })

    # Build a combined per-topic table
    print("| topic | v1_precision | v1_recall | v2_precision | v2_recall |")
    print("|---|---|---|---|---|")
    v1_metrics = {r["topic"]: r for r in per_topic_rows if r["version"] == "v1"}
    v2_metrics = {r["topic"]: r for r in per_topic_rows if r["version"] == "v2"}
    for topic in taxonomy:
        v1 = v1_metrics.get(topic, {})
        v2 = v2_metrics.get(topic, {})
        print(
            f"| {topic} "
            f"| {v1.get('precision', 0):.3f} "
            f"| {v1.get('recall', 0):.3f} "
            f"| {v2.get('precision', 0):.3f} "
            f"| {v2.get('recall', 0):.3f} |"
        )

    # Save report
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / "tagging_eval.md"
    empty_gold_total = results[0].get("empty_gold_count", 0) if results else 0
    empty_gold_tagged = results[0].get("empty_gold_tagged_anyway", 0) if results else 0
    report_lines = [
        "# Tagging Evaluation Report\n",
        f"Labelled docs: {len(labels)} | Corpus docs: {len(corpus)}\n",
        f"Empty gold docs: {empty_gold_total} | Tagged anyway: {empty_gold_tagged}\n",
        "## Prompt Comparison\n",
        table,
        "\n## Per-topic Metrics\n",
        "| topic | v1_precision | v1_recall | v2_precision | v2_recall |",
        "|---|---|---|---|---|",
    ]
    for topic in taxonomy:
        v1 = v1_metrics.get(topic, {})
        v2 = v2_metrics.get(topic, {})
        report_lines.append(
            f"| {topic} "
            f"| {v1.get('precision', 0):.3f} "
            f"| {v1.get('recall', 0):.3f} "
            f"| {v2.get('precision', 0):.3f} "
            f"| {v2.get('recall', 0):.3f} |"
        )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\n[eval_tagging] Report saved to {report_path}")


if __name__ == "__main__":
    main()
