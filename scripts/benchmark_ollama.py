"""Standalone sequential benchmark runner & rule-based scorer for local Ollama models (M9)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend" / "src"))

from erudios.corpus.tagging import TagResponse  # noqa: E402
from erudios.llm.client import (  # noqa: E402
    DEFAULT_OLLAMA_BASE_URL,
    OllamaClient,
    structured_response_format,
)
from erudios.rag.dynamic_topics import DynamicTopicPlan  # noqa: E402
from erudios.rag.research_analysis import (  # noqa: E402
    ResearchDocumentAnalysis,
    analysis_llm_json_schema,
    verify_evidence_passages,
)
from erudios.rag.research_discovery import ResearchQueryPlan  # noqa: E402
from erudios.rag.service import _LLMRAGPayload  # noqa: E402

DEFAULT_MODELS = ("llama3.2:3b", "phi4-mini", "qwen2.5")
DEFAULT_DATASET = REPO_ROOT / "data" / "llm_benchmark" / "eval_tasks.v1.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "llm_benchmark"


def load_benchmark_tasks(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """Load JSONL evaluation tasks without modifying them."""
    tasks: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(json.loads(line))
    return tasks


def _primary_items(task_type: str, parsed: dict[str, Any]) -> list[Any]:
    if task_type in {"topic_classification", "research_document_analysis"}:
        val = parsed.get("topics")
    elif task_type in {"dynamic_topic_discovery", "academic_query_generation"}:
        val = parsed.get("queries")
    elif task_type == "rag_answer_generation":
        val = parsed.get("cited_document_ids")
    else:
        val = []
    return val if isinstance(val, list) else []


def _response_format_for_task(task_type: str) -> dict[str, Any]:
    """Return Pydantic JSON Schema response_format for Ollama grammar-constrained output."""
    if task_type == "topic_classification":
        return structured_response_format(TagResponse, "topic_classification")
    if task_type == "dynamic_topic_discovery":
        return structured_response_format(DynamicTopicPlan, "dynamic_topic_discovery")
    if task_type == "academic_query_generation":
        return structured_response_format(ResearchQueryPlan, "academic_query_generation")
    if task_type == "research_document_analysis":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "research_document_analysis",
                "schema": analysis_llm_json_schema(),
            },
        }
    if task_type == "rag_answer_generation":
        return structured_response_format(_LLMRAGPayload, "rag_answer_generation")
    return {"type": "json_object"}


def _validate_task_schema(task_type: str, parsed: dict[str, Any]) -> Any:
    if task_type == "topic_classification":
        return TagResponse.model_validate(parsed)
    if task_type == "dynamic_topic_discovery":
        return DynamicTopicPlan.model_validate(parsed)
    if task_type == "academic_query_generation":
        return ResearchQueryPlan.model_validate(parsed)
    if task_type == "research_document_analysis":
        return ResearchDocumentAnalysis.model_validate(parsed)
    if task_type == "rag_answer_generation":
        return _LLMRAGPayload.model_validate(parsed)
    raise ValueError(f"Unsupported task_type: {task_type}")


def _score_task_quality(
    task: dict[str, Any],
    parsed: dict[str, Any],
    validated: Any,
) -> float:
    """Transparent rule-based quality score in [0.0, 1.0] (no LLM judge)."""
    task_type = str(task.get("task_type", ""))
    expected = task.get("expected") or {}

    if task_type == "topic_classification":
        pred = set(validated.topics)
        gold = set(expected.get("expected_topics") or [])
        if not pred and not gold:
            return 1.0
        if not pred or not gold:
            return 0.0
        tp = len(pred & gold)
        prec = tp / len(pred)
        rec = tp / len(gold)
        return round((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0, 4)

    if task_type == "dynamic_topic_discovery":
        terms = [str(t).lower() for t in (expected.get("must_include_terms") or [])]
        blob = " ".join(
            [validated.main_topic] + [t.name for t in validated.topics] + [q.query for q in validated.queries]
        ).lower()
        term_cov = sum(1 for t in terms if t in blob) / max(1, len(terms))
        has_outside = any(t.matched_taxonomy_slug is None for t in validated.topics)
        outside_score = 1.0 if (not expected.get("outside_interest_expected") or has_outside) else 0.0
        return round(0.7 * term_cov + 0.3 * outside_score, 4)

    if task_type == "academic_query_generation":
        terms = [str(t).lower() for t in (expected.get("must_include_terms") or [])]
        raw_qs = parsed.get("queries") if isinstance(parsed.get("queries"), list) else []
        q_texts = [str(q.get("query", "")).strip().lower() for q in raw_qs if isinstance(q, dict)]
        unique_ratio = len(set(q_texts)) / max(1, len(q_texts)) if q_texts else 0.0
        blob = " ".join(q_texts)
        term_cov = sum(1 for t in terms if t in blob) / max(1, len(terms))
        return round(0.5 * unique_ratio + 0.5 * term_cov, 4)

    if task_type == "research_document_analysis":
        source_text = str(expected.get("source_text") or "")
        verified = verify_evidence_passages(validated, source_text)
        total_ev = sum(len(t.verified_evidence) for t in verified.topics)
        if total_ev == 0:
            return 0.0
        return round(verified.verified_evidence_count / total_ev, 4)

    if task_type == "rag_answer_generation":
        allowed = set(expected.get("allowed_cited_ids") or [])
        cited = set(validated.cited_document_ids)
        # Anti-fabrication check: all cited IDs must be from allowed_cited_ids
        if cited:
            cite_score = len(cited & allowed) / len(cited)
        else:
            cite_score = 1.0 if not expected.get("expected_cited_ids") else 0.0
        terms = [str(t).lower() for t in (expected.get("must_include_terms") or [])]
        ans_low = validated.answer.lower()
        term_cov = sum(1 for t in terms if t in ans_low) / max(1, len(terms))
        exp_usage = set(expected.get("expected_usage") or [])
        usage_score = 1.0 if (not exp_usage or validated.knowledge_usage in exp_usage) else 0.0
        return round(0.5 * cite_score + 0.3 * term_cov + 0.2 * usage_score, 4)

    return 0.0


def score_raw_output(
    task: dict[str, Any],
    raw_output: str | None,
    *,
    latency_ms: float,
    error: str | None = None,
) -> dict[str, Any]:
    """
    Score a single raw model output WITHOUT silently repairing malformed JSON.
    """
    task_id = str(task.get("id", ""))
    task_type = str(task.get("task_type", ""))
    constraints = task.get("constraints") or {}
    required_fields = list(constraints.get("required_fields") or [])

    base = {
        "task_id": task_id,
        "task_type": task_type,
        "raw_output": raw_output or "",
        "latency_ms": round(latency_ms, 2),
        "error": error,
        "valid_json": False,
        "schema_pass": False,
        "count_compliant": False,
        "quality_score": 0.0,
    }
    if error or not raw_output:
        return base

    # Strict JSON parse — no silent repair
    try:
        parsed = json.loads(raw_output)
        if not isinstance(parsed, dict):
            base["error"] = "JSON output is not an object."
            return base
        base["valid_json"] = True
    except json.JSONDecodeError as exc:
        base["error"] = f"Invalid JSON: {exc}"
        return base

    # Required fields + Pydantic schema check
    missing = [f for f in required_fields if f not in parsed]
    if missing:
        base["error"] = f"Missing required fields: {missing}"
        return base

    try:
        validated = _validate_task_schema(task_type, parsed)
        base["schema_pass"] = True
    except (ValidationError, ValueError) as exc:
        base["error"] = f"Schema validation failed: {exc}"
        return base

    # Exact-count / min / max compliance on raw parsed items
    items = _primary_items(task_type, parsed)
    exact = constraints.get("exact_count")
    min_i = constraints.get("min_items")
    max_i = constraints.get("max_items")
    count_ok = True
    if exact is not None and len(items) != int(exact):
        count_ok = False
    if min_i is not None and len(items) < int(min_i):
        count_ok = False
    if max_i is not None and len(items) > int(max_i):
        count_ok = False
    base["count_compliant"] = count_ok

    base["quality_score"] = _score_task_quality(task, parsed, validated)
    return base


def summarize_model_results(model: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "model": model,
            "total": 0,
            "first_attempt_schema_pass_rate": 0.0,
            "valid_json_rate": 0.0,
            "schema_pass_rate": 0.0,
            "exact_count_rate": 0.0,
            "retry_attempted": 0,
            "retry_recovered": 0,
            "retry_recovery_rate": 0.0,
            "avg_quality_score": 0.0,
            "avg_latency_ms": 0.0,
            "failure_rate": 1.0,
            "failure_reasons": {},
            "per_task": {},
        }

    retry_attempted = sum(1 for r in records if r.get("retry_attempted"))
    retry_recovered = sum(1 for r in records if r.get("retry_recovered"))
    failure_reasons: dict[str, int] = {}
    for r in records:
        if not r["schema_pass"] and r.get("error"):
            reason_key = str(r["error"]).split(":")[0].strip()[:80]
            failure_reasons[reason_key] = failure_reasons.get(reason_key, 0) + 1

    per_task: dict[str, dict[str, Any]] = {}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_type.setdefault(str(r["task_type"]), []).append(r)
    for ttype, t_recs in by_type.items():
        tn = len(t_recs)
        t_retried = sum(1 for r in t_recs if r.get("retry_attempted"))
        t_recov = sum(1 for r in t_recs if r.get("retry_recovered"))
        per_task[ttype] = {
            "total": tn,
            "first_attempt_schema_pass_rate": round(
                sum(1 for r in t_recs if r.get("first_attempt_schema_pass")) / tn, 4
            ),
            "valid_json_rate": round(sum(1 for r in t_recs if r["valid_json"]) / tn, 4),
            "schema_pass_rate": round(sum(1 for r in t_recs if r["schema_pass"]) / tn, 4),
            "exact_count_rate": round(sum(1 for r in t_recs if r["count_compliant"]) / tn, 4),
            "retry_recovery_rate": round(t_recov / t_retried, 4) if t_retried else 0.0,
            "avg_quality_score": round(sum(float(r["quality_score"]) for r in t_recs) / tn, 4),
            "avg_latency_ms": round(sum(float(r["latency_ms"]) for r in t_recs) / tn, 2),
        }

    return {
        "model": model,
        "total": n,
        "first_attempt_schema_pass_rate": round(
            sum(1 for r in records if r.get("first_attempt_schema_pass")) / n, 4
        ),
        "valid_json_rate": round(sum(1 for r in records if r["valid_json"]) / n, 4),
        "schema_pass_rate": round(sum(1 for r in records if r["schema_pass"]) / n, 4),
        "exact_count_rate": round(sum(1 for r in records if r["count_compliant"]) / n, 4),
        "retry_attempted": retry_attempted,
        "retry_recovered": retry_recovered,
        "retry_recovery_rate": round(retry_recovered / retry_attempted, 4) if retry_attempted else 0.0,
        "avg_quality_score": round(sum(float(r["quality_score"]) for r in records) / n, 4),
        "avg_latency_ms": round(sum(float(r["latency_ms"]) for r in records) / n, 2),
        "failure_rate": round(sum(1 for r in records if not r["schema_pass"]) / n, 4),
        "failure_reasons": failure_reasons,
        "per_task": per_task,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Mini-erudios Local Ollama Benchmark Report (M9.1)",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Dataset:** `{report['dataset']}` ({report['task_count']} tasks)",
        f"- **Structured output:** `{report.get('structured_mode', 'json_schema')}` | **Validation retry:** `{report.get('enable_retry', True)}`",
        f"- **Models tested:** {', '.join(report['models'])}",
        "",
        "> Note: Small diagnostic benchmark (5 tasks per category); results are descriptive, not statistically significant.",
        "",
        "## Model Summary",
        "",
        "| Model | Tasks | 1st-Attempt Pass | Final Schema Pass | Valid JSON | Count Compliance | Retry Recovery | Quality Score | Avg Latency (ms) | Failure Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["summaries"]:
        lines.append(
            f"| {s['model']} | {s['total']} | {s['first_attempt_schema_pass_rate']:.1%} | "
            f"{s['schema_pass_rate']:.1%} | {s['valid_json_rate']:.1%} | "
            f"{s['exact_count_rate']:.1%} | {s['retry_recovery_rate']:.1%} | "
            f"{s['avg_quality_score']:.3f} | {s['avg_latency_ms']:.1f} | {s['failure_rate']:.1%} |"
        )
    lines.append("")
    for s in report["summaries"]:
        if s.get("per_task"):
            lines.extend([
                f"### Per-Task Breakdown — {s['model']}",
                "",
                "| Task Type | Total | 1st-Attempt | Final Schema Pass | Valid JSON | Count | Quality | Avg Latency (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for ttype, ts in s["per_task"].items():
                lines.append(
                    f"| {ttype} | {ts['total']} | {ts['first_attempt_schema_pass_rate']:.1%} | "
                    f"{ts['schema_pass_rate']:.1%} | {ts['valid_json_rate']:.1%} | "
                    f"{ts['exact_count_rate']:.1%} | {ts['avg_quality_score']:.3f} | {ts['avg_latency_ms']:.1f} |"
                )
            lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    models: list[str],
    dataset_path: Path = DEFAULT_DATASET,
    out_dir: Path = DEFAULT_OUT_DIR,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    max_tokens: int = 1200,
    timeout: float = 120.0,
    enable_retry: bool = True,
    use_json_schema: bool = True,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Run the sequential benchmark across models and write timestamped JSON + Markdown reports."""
    tasks = load_benchmark_tasks(dataset_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    results_by_model: dict[str, list[dict[str, Any]]] = {}

    for model in models:
        client = (
            client_factory(model)
            if client_factory is not None
            else OllamaClient(base_url=base_url, model=model, timeout=timeout)
        )
        model_records: list[dict[str, Any]] = []
        for task in tasks:
            rf = (
                _response_format_for_task(str(task["task_type"]))
                if use_json_schema
                else {"type": "json_object"}
            )
            t0 = time.perf_counter()
            raw_out: str | None = None
            err: str | None = None
            try:
                raw_out = client.complete(
                    task["messages"],
                    temperature=0.0,
                    max_tokens=max_tokens,
                    response_format=rf,
                )
            except Exception as exc:
                err = str(exc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            first_scored = score_raw_output(task, raw_out, latency_ms=elapsed_ms, error=err)
            final_scored = dict(first_scored)
            final_scored["first_attempt_schema_pass"] = first_scored["schema_pass"]
            final_scored["retry_attempted"] = False
            final_scored["retry_recovered"] = False

            # Bounded single validation-error retry (only on JSON/schema error, never on provider error)
            if enable_retry and not first_scored["schema_pass"] and err is None:
                final_scored["retry_attempted"] = True
                retry_msgs = list(task["messages"]) + [
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed validation: {str(first_scored.get('error') or '')[:300]}. "
                            "Fix only the invalid or missing fields, preserve any source quotes verbatim, and return valid JSON."
                        ),
                    }
                ]
                t1 = time.perf_counter()
                retry_raw: str | None = None
                retry_err: str | None = None
                try:
                    retry_raw = client.complete(
                        retry_msgs,
                        temperature=0.0,
                        max_tokens=max_tokens,
                        response_format=rf,
                    )
                except Exception as exc:
                    retry_err = str(exc)
                retry_ms = (time.perf_counter() - t1) * 1000.0
                retry_scored = score_raw_output(
                    task,
                    retry_raw,
                    latency_ms=elapsed_ms + retry_ms,
                    error=retry_err,
                )
                retry_scored["first_attempt_schema_pass"] = False
                retry_scored["retry_attempted"] = True
                retry_scored["retry_recovered"] = bool(retry_scored["schema_pass"])
                retry_scored["first_attempt_error"] = first_scored.get("error")
                final_scored = retry_scored

            model_records.append(final_scored)

        results_by_model[model] = model_records
        summaries.append(summarize_model_results(model, model_records))

    ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "task_count": len(tasks),
        "models": list(models),
        "structured_mode": "json_schema" if use_json_schema else "json_object",
        "enable_retry": enable_retry,
        "summaries": summaries,
        "results": results_by_model,
    }
    json_path = out_dir / f"benchmark_{ts_slug}.json"
    md_path = out_dir / f"benchmark_{ts_slug}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report, json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama models on Mini-erudios tasks.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="Ollama model names")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Evaluation JSONL path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Report output directory")
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA_BASE_URL, help="Ollama server URL")
    parser.add_argument("--max-tokens", type=int, default=1200, help="Max output tokens per task")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    parser.add_argument("--no-retry", action="store_true", help="Disable single validation-error retry")
    parser.add_argument("--json-object-only", action="store_true", help="Use plain json_object instead of json_schema")
    args = parser.parse_args()

    report, json_path, md_path = run_benchmark(
        models=args.models,
        dataset_path=args.dataset,
        out_dir=args.out_dir,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        enable_retry=not args.no_retry,
        use_json_schema=not args.json_object_only,
    )
    print(f"Benchmark complete ({report['task_count']} tasks x {len(args.models)} models).")
    print(f"JSON report: {json_path}")
    print(f"MD report  : {md_path}")


if __name__ == "__main__":
    main()
