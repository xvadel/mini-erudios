"""Reproducible dataset curation, review, candidate isolation, and export pipeline (M10.2)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import prepare_llm_training_data as prep  # noqa: E402

DEFAULT_CURATED = REPO_ROOT / "data" / "llm_training" / "curated.v1.jsonl"
DEFAULT_CANDIDATES = REPO_ROOT / "data" / "llm_training" / "candidates.v1.jsonl"
DEFAULT_DECISIONS = REPO_ROOT / "data" / "llm_training" / "review_decisions.v1.jsonl"
DEFAULT_TRAIN_OUT = REPO_ROOT / "data" / "llm_training" / "train_approved.v1.jsonl"
DEFAULT_VAL_OUT = REPO_ROOT / "data" / "llm_training" / "val_approved.v1.jsonl"
DEFAULT_REPORT_OUT = REPO_ROOT / "data" / "llm_training" / "quality_report.v1.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _load_eval_fingerprints(eval_path: Path) -> tuple[set[str], set[str], list[set[str]]]:
    eval_ids: set[str] = set()
    eval_prompts: set[str] = set()
    eval_tokens: list[set[str]] = []
    for obj in _load_jsonl(eval_path):
        if obj.get("id"):
            eval_ids.add(str(obj["id"]))
        for m in obj.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "user":
                u_str = str(m.get("content") or "")
                eval_prompts.add(prep._norm_prompt(u_str))
                eval_tokens.append(prep._token_set(u_str))
    return eval_ids, eval_prompts, eval_tokens


def _assert_not_eval_leak(
    rec: prep.TrainingExample,
    eval_ids: set[str],
    eval_prompts: set[str],
    eval_tokens: list[set[str]],
) -> None:
    u_str = rec.messages[1].content
    u_norm = prep._norm_prompt(u_str)
    u_toks = prep._token_set(u_str)
    if (
        rec.id in eval_ids
        or u_norm in eval_prompts
        or any(prep._jaccard(u_toks, ev) >= prep.NEAR_DUP_THRESHOLD for ev in eval_tokens)
    ):
        raise ValueError(f"Evaluation dataset leakage blocked ({rec.id})")


def import_examples(
    source_path: Path,
    curated_path: Path = DEFAULT_CURATED,
    eval_path: Path = prep.DEFAULT_EVAL,
) -> dict[str, Any]:
    """Validate and merge authored/seed examples into curated.v1.jsonl (never auto-approving synthetic)."""
    eval_ids, eval_prompts, eval_tokens = _load_eval_fingerprints(eval_path)
    existing = _load_jsonl(curated_path)
    by_id: dict[str, dict[str, Any]] = {str(r["id"]): r for r in existing}

    imported = 0
    updated = 0
    rejected: list[dict[str, str]] = []
    for idx, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            rec = prep.TrainingExample.model_validate(raw)
            if [m.role for m in rec.messages] != ["system", "user", "assistant"]:
                raise ValueError("Expected [system, user, assistant] roles.")
            prep._validate_assistant_payload(rec.task_type, rec.messages[2].content, rec.messages[1].content)
            _assert_not_eval_leak(rec, eval_ids, eval_prompts, eval_tokens)
        except Exception as exc:
            rejected.append({"line": str(idx), "reason": str(exc)})
            continue

        # Never allow synthetic examples to enter pre-approved via import
        if rec.provenance == "synthetic_reviewed":
            rec.review_status = "pending_review"
            rec.needs_manual_review = True

        dumped = rec.model_dump()
        if rec.id in by_id:
            updated += 1
        else:
            imported += 1
        by_id[rec.id] = dumped

    ordered = list(by_id.values())
    _write_jsonl(curated_path, ordered)
    return {
        "imported": imported,
        "updated": updated,
        "rejected": len(rejected),
        "rejected_details": rejected,
        "total_curated": len(ordered),
    }


def stage_synthetic_candidates(
    source_path: Path,
    candidates_path: Path = DEFAULT_CANDIDATES,
    eval_path: Path = prep.DEFAULT_EVAL,
) -> dict[str, Any]:
    """Stage synthetic candidate examples separately; always pending_review and needs_manual_review=True."""
    eval_ids, eval_prompts, eval_tokens = _load_eval_fingerprints(eval_path)
    existing = _load_jsonl(candidates_path)
    by_id: dict[str, dict[str, Any]] = {str(r["id"]): r for r in existing}

    staged = 0
    rejected: list[dict[str, str]] = []
    for idx, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            raw["provenance"] = "synthetic_reviewed"
            raw["review_status"] = "pending_review"
            raw["needs_manual_review"] = True
            rec = prep.TrainingExample.model_validate(raw)
            prep._validate_assistant_payload(rec.task_type, rec.messages[2].content, rec.messages[1].content)
            _assert_not_eval_leak(rec, eval_ids, eval_prompts, eval_tokens)
        except Exception as exc:
            rejected.append({"line": str(idx), "reason": str(exc)})
            continue
        by_id[rec.id] = rec.model_dump()
        staged += 1

    ordered = list(by_id.values())
    _write_jsonl(candidates_path, ordered)
    return {"staged": staged, "rejected": len(rejected), "total_candidates": len(ordered)}


def list_pending(
    *,
    curated_path: Path = DEFAULT_CURATED,
    candidates_path: Path = DEFAULT_CANDIDATES,
    task_type: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """List pending records from candidates.v1.jsonl and curated.v1.jsonl for human review."""
    items: list[dict[str, Any]] = []
    for source_name, path in [("candidates", candidates_path), ("curated", curated_path)]:
        for row in _load_jsonl(path):
            if row.get("review_status", "pending_review") != "pending_review":
                continue
            if task_type and row.get("task_type") != task_type:
                continue
            msgs = row.get("messages") or []
            user_preview = str(msgs[1].get("content", ""))[:140] if len(msgs) > 1 else ""
            items.append(
                {
                    "id": row.get("id"),
                    "store": source_name,
                    "task_type": row.get("task_type"),
                    "provenance": row.get("provenance"),
                    "source_ref": row.get("source_ref"),
                    "generation_model": row.get("generation_model"),
                    "prompt_version": row.get("prompt_version"),
                    "user_preview": user_preview,
                }
            )
    return {"total_pending": len(items), "items": items[:limit]}


def show_example(
    example_id: str,
    *,
    curated_path: Path = DEFAULT_CURATED,
    candidates_path: Path = DEFAULT_CANDIDATES,
) -> dict[str, Any]:
    """Return the full record for a single example from curated or candidates."""
    for source_name, path in [("curated", curated_path), ("candidates", candidates_path)]:
        for row in _load_jsonl(path):
            if str(row.get("id")) == example_id:
                return {"store": source_name, "record": row}
    raise KeyError(f"Example ID not found: {example_id}")


def record_review_decision(
    example_id: str,
    decision: Literal["approved", "rejected"],
    reviewer: str,
    notes: str = "",
    *,
    assistant_json: str | None = None,
    curated_path: Path = DEFAULT_CURATED,
    candidates_path: Path = DEFAULT_CANDIDATES,
    decisions_path: Path = DEFAULT_DECISIONS,
    eval_path: Path = prep.DEFAULT_EVAL,
) -> dict[str, Any]:
    """Record an explicit human review decision and promote/update the record safely."""
    if not reviewer.strip():
        raise ValueError("Reviewer name is required.")

    curated = _load_jsonl(curated_path)
    candidates = _load_jsonl(candidates_path)
    curated_by_id = {str(r["id"]): r for r in curated}
    cand_by_id = {str(r["id"]): r for r in candidates}

    target = curated_by_id.get(example_id) or cand_by_id.get(example_id)
    if target is None:
        raise KeyError(f"Example ID not found in curated or candidates: {example_id}")

    now_iso = datetime.now(UTC).replace(microsecond=0).isoformat()
    target = dict(target)
    target["messages"] = [dict(m) for m in target["messages"]]
    if assistant_json is not None:
        raw_override = assistant_json.strip()
        if raw_override.startswith("@"):
            raw_override = Path(raw_override[1:]).read_text(encoding="utf-8")
        # Normalize/validate JSON before storing
        json.loads(raw_override)
        target["messages"][2]["content"] = raw_override

    target["review_status"] = decision
    target["needs_manual_review"] = False
    target["reviewed_by"] = reviewer.strip()
    target["reviewed_at"] = now_iso
    target["review_notes"] = notes.strip() or None

    rec = prep.TrainingExample.model_validate(target)
    if decision == "approved":
        prep._validate_assistant_payload(rec.task_type, rec.messages[2].content, rec.messages[1].content)
        eval_ids, eval_prompts, eval_tokens = _load_eval_fingerprints(eval_path)
        _assert_not_eval_leak(rec, eval_ids, eval_prompts, eval_tokens)

    curated_by_id[example_id] = rec.model_dump()
    _write_jsonl(curated_path, list(curated_by_id.values()))

    if example_id in cand_by_id:
        del cand_by_id[example_id]
        _write_jsonl(candidates_path, list(cand_by_id.values()))

    decisions = _load_jsonl(decisions_path)
    decision_entry = {
        "id": example_id,
        "task_type": rec.task_type,
        "provenance": rec.provenance,
        "decision": decision,
        "reviewer": reviewer.strip(),
        "reviewed_at": now_iso,
        "edited_output": assistant_json is not None,
        "notes": notes.strip(),
    }
    decisions.append(decision_entry)
    _write_jsonl(decisions_path, decisions)
    return decision_entry


def export_approved_splits(
    curated_path: Path = DEFAULT_CURATED,
    eval_path: Path = prep.DEFAULT_EVAL,
    prepared_out: Path = prep.DEFAULT_OUTPUT,
    train_out: Path = DEFAULT_TRAIN_OUT,
    val_out: Path = DEFAULT_VAL_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    *,
    candidates_path: Path = DEFAULT_CANDIDATES,
    split_seed: int = 42,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Export approved-only group-aware train/val splits and write quality report JSON."""
    curated_rows = _load_jsonl(curated_path)
    cand_rows = _load_jsonl(candidates_path)
    curated_status_counts: dict[str, int] = {"approved": 0, "pending_review": 0, "rejected": 0}
    for row in curated_rows:
        st = str(row.get("review_status", "pending_review"))
        curated_status_counts[st] = curated_status_counts.get(st, 0) + 1

    stats = prep.prepare_training_dataset(
        curated_path,
        eval_path,
        prepared_out,
        approved_only=True,
        apply_group_split=True,
        split_seed=split_seed,
        val_ratio=val_ratio,
        train_output_path=train_out,
        val_output_path=val_out,
    )
    report = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "curated_source": str(curated_path),
        "eval_isolated": str(eval_path),
        "train_output": str(train_out),
        "val_output": str(val_out),
        "curated_status_counts": curated_status_counts,
        "pending_candidates_count": len(cand_rows),
        **stats,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate, review, and export Mini-erudios LLM training data.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_imp = sub.add_parser("import", help="Import authored/seed JSONL into curated.v1.jsonl")
    p_imp.add_argument("--source", type=Path, required=True)
    p_imp.add_argument("--curated", type=Path, default=DEFAULT_CURATED)

    p_cand = sub.add_parser("stage-candidates", help="Stage synthetic candidates into candidates.v1.jsonl")
    p_cand.add_argument("--source", type=Path, required=True)
    p_cand.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)

    p_list = sub.add_parser("list-pending", help="List pending examples awaiting human review")
    p_list.add_argument("--task-type", default=None)
    p_list.add_argument("--limit", type=int, default=20)
    p_list.add_argument("--curated", type=Path, default=DEFAULT_CURATED)
    p_list.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)

    p_show = sub.add_parser("show", help="Inspect one example in full")
    p_show.add_argument("--id", required=True)
    p_show.add_argument("--curated", type=Path, default=DEFAULT_CURATED)
    p_show.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)

    p_rev = sub.add_parser("review", help="Record an explicit human review decision")
    p_rev.add_argument("--id", required=True)
    p_rev.add_argument("--decision", choices=["approved", "rejected"], required=True)
    p_rev.add_argument("--reviewer", required=True)
    p_rev.add_argument("--notes", default="")
    p_rev.add_argument("--assistant-json", default=None, help="Optional JSON string or @file.json to edit output")
    p_rev.add_argument("--curated", type=Path, default=DEFAULT_CURATED)
    p_rev.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    p_rev.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)

    p_exp = sub.add_parser("export", help="Export approved group-aware train/val splits and quality report")
    p_exp.add_argument("--curated", type=Path, default=DEFAULT_CURATED)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--val-ratio", type=float, default=0.15)

    args = parser.parse_args()
    if args.cmd == "import":
        print(json.dumps(import_examples(args.source, args.curated), indent=2))
    elif args.cmd == "stage-candidates":
        print(json.dumps(stage_synthetic_candidates(args.source, args.candidates), indent=2))
    elif args.cmd == "list-pending":
        print(
            json.dumps(
                list_pending(
                    curated_path=args.curated,
                    candidates_path=args.candidates,
                    task_type=args.task_type,
                    limit=args.limit,
                ),
                indent=2,
            )
        )
    elif args.cmd == "show":
        print(
            json.dumps(
                show_example(args.id, curated_path=args.curated, candidates_path=args.candidates),
                indent=2,
            )
        )
    elif args.cmd == "review":
        print(
            json.dumps(
                record_review_decision(
                    args.id,
                    args.decision,
                    args.reviewer,
                    args.notes,
                    assistant_json=args.assistant_json,
                    curated_path=args.curated,
                    candidates_path=args.candidates,
                    decisions_path=args.decisions,
                ),
                indent=2,
            )
        )
    elif args.cmd == "export":
        print(
            json.dumps(
                export_approved_splits(args.curated, split_seed=args.seed, val_ratio=args.val_ratio),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
