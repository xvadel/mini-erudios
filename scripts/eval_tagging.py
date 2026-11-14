"""
scripts/eval_tagging.py

Evaluation script for LLM topic tagging (M2).

Usage:
    uv run python scripts/eval_tagging.py

Reads:  data/labels/topics.jsonl  (each line: {"id": "...", "topics": [...]})
        data/corpus/*.jsonl        (tagged corpus)

Outputs:
    - Comparison table printed to stdout: prompt_version | micro_F1 | schema_valid_rate
      | avg_latency_ms | total_cost_usd
    - reports/tagging_eval.md

If data/labels/topics.jsonl does not exist, prints a helpful message and exits with code 0
(labels are human-provided and not yet available at M2 hand-off time).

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
            labels[entry["id"]] = entry["topics"]

    if len(labels) != GOLD_REQUIRED_COUNT:
        print(
            f"[eval_tagging] Expected exactly {GOLD_REQUIRED_COUNT} gold labels in "
            f"{LABELS_PATH}, found {len(labels)}.\n"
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
) -> dict[str, Any]:
    """
    Run tagging for all labelled docs with *prompt_version*.

    Returns a dict with evaluation metrics.
    """
    from erudios.corpus.schema import Document  # noqa: PLC0415
    from erudios.corpus.tagging import tag  # noqa: PLC0415

    predictions: dict[str, list[str]] = {}
    schema_valid = 0
    total = 0
    latencies_ms: list[float] = []

    # Gemini free tier: ~15 RPM → 4 s between requests to stay safely within limit.
    # Set EVAL_REQUEST_DELAY env var to override (e.g. "0" when using a paid key).
    request_delay = float(os.getenv("EVAL_REQUEST_DELAY", "4.0"))

    for idx, (doc_id, true_topics) in enumerate(labels.items()):  # noqa: B007
        raw = corpus.get(doc_id)
        if raw is None:
            continue
        doc = Document.model_validate(raw)

        if idx > 0 and request_delay > 0:
            time.sleep(request_delay)

        t0 = time.perf_counter()
        topics = tag(doc, client, prompt_version=prompt_version)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        predictions[doc_id] = topics
        latencies_ms.append(elapsed_ms)
        total += 1
        if topics is not None:  # tag() never returns None, but guard anyway
            schema_valid += 1
        print(f"  [{total}/{len(labels)}] {doc.title[:60]!r} → {topics}")

    micro_f1 = _micro_f1(predictions, labels)
    schema_valid_rate = schema_valid / total if total else 0.0
    avg_latency_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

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
        "predictions": predictions,
    }


def _fmt_table(rows: list[dict[str, Any]]) -> str:
    """Format evaluation results as a markdown table."""
    header = "| prompt_version | micro_F1 | schema_valid_rate | avg_latency_ms | total_cost_usd | n_docs |"
    sep = "|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['prompt_version']} "
            f"| {r['micro_f1']:.4f} "
            f"| {r['schema_valid_rate']:.4f} "
            f"| {r['avg_latency_ms']:.1f} "
            f"| {r['total_cost_usd']:.6f} "
            f"| {r['n_docs']} |"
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

    results: list[dict[str, Any]] = []
    for version in ("v1", "v2"):
        print(f"\n[eval_tagging] Running prompt {version}…")
        client = make_client()
        row = _run_eval(version, corpus, labels, client)
        if isinstance(client, FallbackClient):
            row["fallback_count"] = client.fallback_count
        results.append(row)
        print(f"  micro_F1={row['micro_f1']:.4f}  schema_valid={row['schema_valid_rate']:.4f}"
              f"  avg_latency={row['avg_latency_ms']:.0f}ms  cost=${row['total_cost_usd']:.4f}")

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
    report_lines = [
        "# Tagging Evaluation Report\n",
        f"Labelled docs: {len(labels)} | Corpus docs: {len(corpus)}\n",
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
