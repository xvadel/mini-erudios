"""Validate, deduplicate, leak-check, and prepare QLoRA-ready training JSONL (M9/M10.1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend" / "src"))

from erudios.corpus.tagging import TagResponse, load_taxonomy  # noqa: E402
from erudios.rag.dynamic_topics import DynamicTopicPlan  # noqa: E402
from erudios.rag.research_analysis import (  # noqa: E402
    ResearchDocumentAnalysis,
    verify_evidence_passages,
)
from erudios.rag.research_discovery import ResearchQueryPlan  # noqa: E402
from erudios.rag.service import _LLMRAGPayload  # noqa: E402

DEFAULT_INPUT = REPO_ROOT / "data" / "llm_training" / "train_seed.v1.jsonl"
DEFAULT_EVAL = REPO_ROOT / "data" / "llm_benchmark" / "eval_tasks.v1.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "llm_training" / "train_prepared.v1.jsonl"
NEAR_DUP_THRESHOLD = 0.85

TaskType = Literal[
    "topic_classification",
    "dynamic_topic_discovery",
    "academic_query_generation",
    "research_document_analysis",
    "rag_answer_generation",
]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class TrainingExample(BaseModel):
    id: str = Field(min_length=2, max_length=120)
    task_type: TaskType
    provenance: Literal[
        "manual_seed",
        "manual_authored",
        "synthetic_reviewed",
        "production_derived",
    ]
    source_ref: str | None = None
    group_id: str | None = None
    generation_model: str | None = None
    prompt_version: str | None = None
    review_status: Literal["pending_review", "approved", "rejected"] = "pending_review"
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    review_notes: str | None = None
    split: Literal["train", "val"] = "train"
    needs_manual_review: bool = True
    messages: list[ChatMessage] = Field(min_length=3, max_length=3)


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_document_block(user_prompt: str) -> str:
    m = re.search(r"<document>\s*(.*?)\s*</document>", user_prompt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else user_prompt


def _extract_context_doc_ids(user_prompt: str) -> set[str]:
    return set(re.findall(r'document_id="([^"]+)"', user_prompt))


def _validate_assistant_payload(
    task_type: TaskType,
    raw_assistant: str,
    user_prompt: str,
) -> None:
    parsed = json.loads(raw_assistant)
    if not isinstance(parsed, dict):
        raise ValueError("Assistant output must be a JSON object.")

    if task_type == "topic_classification":
        raw_topics = parsed.get("topics")
        if not isinstance(raw_topics, list) or not (1 <= len(raw_topics) <= 3):
            raise ValueError("topic_classification must output 1 to 3 topics.")
        allowed = set(load_taxonomy())
        invalid = [t for t in raw_topics if t not in allowed]
        if invalid:
            raise ValueError(f"Invalid taxonomy slug(s): {invalid}")
        TagResponse.model_validate(parsed)

    elif task_type == "dynamic_topic_discovery":
        plan = DynamicTopicPlan.model_validate(parsed)
        if not (2 <= len(plan.queries) <= 4):
            raise ValueError("dynamic_topic_discovery must include 2 to 4 queries.")

    elif task_type == "academic_query_generation":
        plan = ResearchQueryPlan.model_validate(parsed)
        if not (2 <= len(plan.queries) <= 4):
            raise ValueError("academic_query_generation must include 2 to 4 queries.")

    elif task_type == "research_document_analysis":
        analysis = ResearchDocumentAnalysis.model_validate(parsed)
        if not (1 <= len(analysis.topics) <= 6):
            raise ValueError("research_document_analysis must include 1 to 6 topics.")
        doc_text = _extract_document_block(user_prompt)
        verified = verify_evidence_passages(analysis, doc_text)
        if verified.verified_evidence_count == 0 or verified.unverified_evidence_count > 0:
            raise ValueError(
                f"Unsupported evidence quotation(s): {verified.unverified_evidence_count} unverified."
            )

    elif task_type == "rag_answer_generation":
        rag = _LLMRAGPayload.model_validate(parsed)
        allowed_ids = _extract_context_doc_ids(user_prompt)
        bad_ids = [cid for cid in rag.cited_document_ids if cid not in allowed_ids]
        if bad_ids:
            raise ValueError(f"Cited document ID(s) not present in <library_context>: {bad_ids}")


def _find_root(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _union(parent: list[int], i: int, j: int) -> None:
    ri, rj = _find_root(parent, i), _find_root(parent, j)
    if ri != rj:
        parent[rj] = ri


def assign_group_aware_splits(
    records: list[dict[str, Any]],
    *,
    seed: int = 42,
    val_ratio: float = 0.15,
    similarity_threshold: float = 0.70,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Deterministically assign `train`/`val` splits without splitting related groups.

    Records sharing `group_id`, `source_ref`, or high prompt token overlap
    (Jaccard >= similarity_threshold) are placed into the same split.
    """
    n = len(records)
    if n == 0:
        return records, {"seed": seed, "val_ratio": val_ratio, "train": 0, "val": 0, "groups": 0}

    parent = list(range(n))
    by_group: dict[str, int] = {}
    by_source: dict[str, int] = {}
    toks = [_token_set(r["messages"][1]["content"]) for r in records]

    for i, r in enumerate(records):
        gid = (r.get("group_id") or "").strip()
        if gid:
            if gid in by_group:
                _union(parent, by_group[gid], i)
            else:
                by_group[gid] = i
        sref = (r.get("source_ref") or "").strip()
        if sref:
            if sref in by_source:
                _union(parent, by_source[sref], i)
            else:
                by_source[sref] = i

    for i in range(n):
        for j in range(i + 1, n):
            if records[i]["task_type"] == records[j]["task_type"]:
                if _jaccard(toks[i], toks[j]) >= similarity_threshold:
                    _union(parent, i, j)

    components: dict[int, list[int]] = {}
    for i in range(n):
        root = _find_root(parent, i)
        components.setdefault(root, []).append(i)

    # Group components by their dominant task_type for stratified group-aware splitting
    by_task: dict[str, list[list[int]]] = {}
    for idxs in components.values():
        task = str(records[idxs[0]]["task_type"])
        by_task.setdefault(task, []).append(idxs)

    rng = random.Random(seed)
    val_indices: set[int] = set()
    for task in sorted(by_task):
        groups = by_task[task]
        groups.sort(
            key=lambda idxs: hashlib.sha256(
                f"{seed}:{records[idxs[0]]['id']}".encode()
            ).hexdigest()
        )
        rng.shuffle(groups)
        total_items = sum(len(g) for g in groups)
        if len(groups) < 2 or val_ratio <= 0.0:
            continue
        target_val = max(1, round(total_items * val_ratio)) if len(groups) >= 4 else 1
        acc = 0
        for g in groups:
            if acc >= target_val:
                break
            # Never leave train empty for this task
            if acc + len(g) >= total_items:
                continue
            val_indices.update(g)
            acc += len(g)

    train_count = 0
    val_count = 0
    for i, r in enumerate(records):
        if i in val_indices:
            r["split"] = "val"
            val_count += 1
        else:
            r["split"] = "train"
            train_count += 1

    return records, {
        "seed": seed,
        "val_ratio": val_ratio,
        "similarity_threshold": similarity_threshold,
        "groups": len(components),
        "train": train_count,
        "val": val_count,
    }


def prepare_training_dataset(
    input_path: Path = DEFAULT_INPUT,
    eval_path: Path = DEFAULT_EVAL,
    output_path: Path = DEFAULT_OUTPUT,
    *,
    approved_only: bool = False,
    apply_group_split: bool = False,
    split_seed: int = 42,
    val_ratio: float = 0.15,
    train_output_path: Path | None = None,
    val_output_path: Path | None = None,
) -> dict[str, Any]:
    """
    Validate, deduplicate, near-dup check, and leak-check training records against eval.

    Returns summary statistics without modifying eval_tasks.
    """
    eval_ids: set[str] = set()
    eval_prompts: set[str] = set()
    eval_token_sets: list[set[str]] = []
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("id"):
                eval_ids.add(str(obj["id"]))
            for m in obj.get("messages") or []:
                if isinstance(m, dict) and m.get("role") == "user":
                    u_str = str(m.get("content") or "")
                    eval_prompts.add(_norm_prompt(u_str))
                    eval_token_sets.append(_token_set(u_str))

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    accepted_tokens: list[tuple[str, set[str]]] = []
    duplicates_dropped = 0
    near_duplicates_dropped = 0
    eval_leaks_blocked = 0

    for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw_obj = json.loads(line)
            rec = TrainingExample.model_validate(raw_obj)
            if rec.provenance == "production_derived" and not (rec.source_ref or "").strip():
                raise ValueError("production_derived record must include a non-empty source_ref")
            if rec.review_status == "rejected":
                rejected.append({"line": str(idx), "reason": "Record marked review_status=rejected"})
                continue
            if approved_only and rec.review_status != "approved":
                rejected.append({"line": str(idx), "reason": "Record not approved"})
                continue
            roles = [m.role for m in rec.messages]
            if roles != ["system", "user", "assistant"]:
                raise ValueError(f"Expected [system, user, assistant] roles, got {roles}")
            _validate_assistant_payload(rec.task_type, rec.messages[2].content, rec.messages[1].content)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            rejected.append({"line": str(idx), "reason": str(exc)})
            continue

        user_norm = _norm_prompt(rec.messages[1].content)
        u_tokens = _token_set(rec.messages[1].content)

        # Eval leakage check (exact ID/prompt OR high near-duplicate overlap)
        is_eval_near_dup = any(_jaccard(u_tokens, ev_toks) >= NEAR_DUP_THRESHOLD for ev_toks in eval_token_sets)
        if rec.id in eval_ids or user_norm in eval_prompts or is_eval_near_dup:
            eval_leaks_blocked += 1
            rejected.append({"line": str(idx), "reason": f"Evaluation dataset leakage blocked ({rec.id})"})
            continue

        dedup_key = (rec.task_type, user_norm)
        if rec.id in seen_ids or dedup_key in seen_keys:
            duplicates_dropped += 1
            continue

        if any(
            t_type == rec.task_type and _jaccard(u_tokens, prev_toks) >= NEAR_DUP_THRESHOLD
            for t_type, prev_toks in accepted_tokens
        ):
            near_duplicates_dropped += 1
            continue

        seen_ids.add(rec.id)
        seen_keys.add(dedup_key)
        accepted_tokens.append((rec.task_type, u_tokens))
        accepted.append(rec.model_dump())

    split_summary: dict[str, Any] | None = None
    if apply_group_split:
        accepted, split_summary = assign_group_aware_splits(
            accepted,
            seed=split_seed,
            val_ratio=val_ratio,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in accepted) + ("\n" if accepted else ""),
        encoding="utf-8",
    )

    if train_output_path is not None:
        train_items = [item for item in accepted if item.get("split", "train") == "train"]
        train_output_path.parent.mkdir(parents=True, exist_ok=True)
        train_output_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in train_items) + ("\n" if train_items else ""),
            encoding="utf-8",
        )

    if val_output_path is not None:
        val_items = [item for item in accepted if item.get("split") == "val"]
        val_output_path.parent.mkdir(parents=True, exist_ok=True)
        val_output_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in val_items) + ("\n" if val_items else ""),
            encoding="utf-8",
        )

    counts_by_task: dict[str, int] = {}
    counts_by_provenance: dict[str, int] = {}
    counts_by_review: dict[str, int] = {}
    for item in accepted:
        t = item["task_type"]
        p = item["provenance"]
        r = item["review_status"]
        counts_by_task[t] = counts_by_task.get(t, 0) + 1
        counts_by_provenance[p] = counts_by_provenance.get(p, 0) + 1
        counts_by_review[r] = counts_by_review.get(r, 0) + 1

    return {
        "accepted": len(accepted),
        "rejected": len(rejected),
        "duplicates_dropped": duplicates_dropped,
        "near_duplicates_dropped": near_duplicates_dropped,
        "eval_leaks_blocked": eval_leaks_blocked,
        "counts_by_task": counts_by_task,
        "counts_by_provenance": counts_by_provenance,
        "counts_by_review": counts_by_review,
        "split_summary": split_summary,
        "rejected_details": rejected,
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare validated training JSONL for future QLoRA.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--approved-only", action="store_true", help="Include only review_status=approved")
    parser.add_argument("--group-split", action="store_true", help="Apply deterministic group-aware train/val split")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--train-out", type=Path, default=None)
    parser.add_argument("--val-out", type=Path, default=None)
    args = parser.parse_args()

    stats = prepare_training_dataset(
        args.input,
        args.eval,
        args.output,
        approved_only=args.approved_only,
        apply_group_split=args.group_split,
        split_seed=args.split_seed,
        val_ratio=args.val_ratio,
        train_output_path=args.train_out,
        val_output_path=args.val_out,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
