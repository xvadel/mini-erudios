"""
scripts/sweep_temperature.py

Temperature sweep experiment (Lecture 4 — decoding strategies).

Usage:
    uv run python scripts/sweep_temperature.py

For each temperature in {0, 0.3, 0.7, 1.0}:
  - Runs topic tagging 3 times on the same set of documents.
  - Measures tag stability = mean pairwise Jaccard similarity across the 3 runs.
  - Also records schema_valid_rate per temperature.

If LLM_API_KEY is not set, prints a helpful message and exits.
If data/labels/topics.jsonl exists, uses those docs; otherwise samples up to
SAMPLE_SIZE docs from data/corpus/*.jsonl.

Saves results to reports/temperature_sweep.md.
"""

from __future__ import annotations

import json
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from erudios.llm.client import load_dotenv  # noqa: E402

load_dotenv()

LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "topics.jsonl"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
REPORTS_DIR = PROJECT_ROOT / "reports"

TEMPERATURES = [0.0, 0.3, 0.7, 1.0]
N_RUNS = 3
SAMPLE_SIZE = 10  # docs to use if no labels are available


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _jaccard(a: list[str], b: list[str]) -> float:
    """Jaccard similarity between two topic lists."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0  # both empty → identical
    intersection = len(sa & sb)
    union = len(sa | sb)
    return intersection / union if union > 0 else 0.0


def _avg_pairwise_jaccard(runs: list[list[str]]) -> float:
    """Average Jaccard similarity across all pairs of runs."""
    pairs = list(combinations(range(len(runs)), 2))
    if not pairs:
        return 1.0
    return sum(_jaccard(runs[i], runs[j]) for i, j in pairs) / len(pairs)


def _load_sample_docs(n: int) -> list[Any]:
    """Load up to *n* documents from the corpus."""
    from erudios.corpus.schema import Document  # noqa: PLC0415

    docs: list[Any] = []
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                docs.append(Document.model_validate(json.loads(line)))
                if len(docs) >= n:
                    return docs
    return docs


def _load_labelled_docs() -> list[Any]:
    """Load only the labelled documents from corpus."""
    from erudios.corpus.schema import Document  # noqa: PLC0415

    # Load all corpus docs into a dict
    corpus: dict[str, Any] = {}
    for path in sorted(CORPUS_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw = json.loads(line)
                corpus[raw["id"]] = Document.model_validate(raw)

    # Return docs that have labels
    docs: list[Any] = []
    for line in LABELS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            doc_id = entry["id"]
            if doc_id in corpus:
                docs.append(corpus[doc_id])
    return docs


def _fmt_table(rows: list[dict[str, Any]]) -> str:
    """Format sweep results as a markdown table."""
    header = "| temperature | avg_jaccard | std_jaccard | schema_valid_rate | n_docs |"
    sep = "|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['temperature']:.1f} "
            f"| {r['avg_jaccard']:.4f} "
            f"| {r['std_jaccard']:.4f} "
            f"| {r['schema_valid_rate']:.4f} "
            f"| {r['n_docs']} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point."""
    if not os.getenv("LLM_API_KEY"):
        print(
            "[sweep_temperature] Set LLM_API_KEY to run this experiment.\n"
            "Example: set LLM_API_KEY=sk-... (Windows) or export LLM_API_KEY=sk-... (Unix)\n"
            "\nThis script measures tag stability across 3 runs at temperatures {0, 0.3, 0.7, 1.0}\n"
            "to demonstrate how temperature affects LLM decoding (Lecture 4 material)."
        )
        sys.exit(0)

    from erudios.corpus.tagging import tag  # noqa: PLC0415
    from erudios.llm.client import OpenAIClient  # noqa: PLC0415

    # Determine document set
    if LABELS_PATH.exists():
        docs = _load_labelled_docs()
        print(f"[sweep_temperature] Using {len(docs)} labelled documents.")
    else:
        docs = _load_sample_docs(SAMPLE_SIZE)
        print(f"[sweep_temperature] No labels found — using {len(docs)} sampled corpus documents.")

    if not docs:
        print("[sweep_temperature] No documents available. Exiting.")
        sys.exit(0)

    results: list[dict[str, Any]] = []

    for temp in TEMPERATURES:
        print(f"\n[sweep_temperature] Temperature {temp} — running {N_RUNS} runs…")
        # Each run uses a fresh client so usage stats stay per-run
        run_results: list[list[list[str]]] = []  # run_results[run_idx][doc_idx] = topics
        schema_valid_count = 0
        total_count = 0

        for run_idx in range(N_RUNS):
            client = OpenAIClient()
            run_topics: list[list[str]] = []
            for doc in docs:
                topics = tag(doc, client, temperature=temp)
                run_topics.append(topics)
                total_count += 1
                if topics is not None:
                    schema_valid_count += 1
            run_results.append(run_topics)
            print(f"  Run {run_idx + 1}/{N_RUNS} done.")

        # Compute per-doc pairwise Jaccard, then average over docs
        per_doc_jaccards: list[float] = []
        for doc_idx in range(len(docs)):
            doc_runs = [run_results[r][doc_idx] for r in range(N_RUNS)]
            per_doc_jaccards.append(_avg_pairwise_jaccard(doc_runs))

        avg_j = sum(per_doc_jaccards) / len(per_doc_jaccards) if per_doc_jaccards else 0.0
        # Variance / std
        if len(per_doc_jaccards) > 1:
            variance = sum((x - avg_j) ** 2 for x in per_doc_jaccards) / (len(per_doc_jaccards) - 1)
            std_j = variance ** 0.5
        else:
            std_j = 0.0

        schema_rate = schema_valid_count / total_count if total_count else 0.0

        row = {
            "temperature": temp,
            "avg_jaccard": avg_j,
            "std_jaccard": std_j,
            "schema_valid_rate": schema_rate,
            "n_docs": len(docs),
        }
        results.append(row)
        print(f"  avg_jaccard={avg_j:.4f}  std={std_j:.4f}  schema_valid={schema_rate:.4f}")

    # Print table
    print("\n## Temperature sweep results\n")
    table = _fmt_table(results)
    print(table)

    # Save report
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / "temperature_sweep.md"
    report_content = "\n".join([
        "# Temperature Sweep — Tag Stability Experiment",
        "",
        "Lecture 4: Decoding strategies — effect of temperature on output stability.",
        "",
        "Methodology:",
        f"- Each temperature run repeated {N_RUNS} times on the same document set.",
        "- Stability = mean pairwise Jaccard similarity across runs (per document, then averaged).",
        "- Jaccard = |intersection| / |union| of topic sets; 1.0 = identical, 0.0 = no overlap.",
        "",
        "## Results",
        "",
        table,
        "",
        "## Interpretation",
        "",
        "- Temperature 0.0 (greedy decoding) should yield highest stability (Jaccard ≈ 1.0).",
        "- Higher temperatures introduce sampling randomness, lowering Jaccard similarity.",
        "- Schema valid rate measures how often the model returns parseable JSON with valid taxonomy slugs.",
        "",
    ])
    report_path.write_text(report_content, encoding="utf-8")
    print(f"\n[sweep_temperature] Report saved to {report_path}")


if __name__ == "__main__":
    main()
