"""M9 tests for Ollama benchmark dataset, rule-based scoring, reports, and training prep."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from erudios.llm.client import OllamaError

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_ollama as bm  # noqa: E402
import prepare_llm_training_data as prep  # noqa: E402


def test_eval_dataset_has_five_examples_per_task_and_unique_ids() -> None:
    tasks = bm.load_benchmark_tasks(bm.DEFAULT_DATASET)
    assert len(tasks) == 25
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    counts = Counter(t["task_type"] for t in tasks)
    assert counts == {
        "topic_classification": 5,
        "dynamic_topic_discovery": 5,
        "academic_query_generation": 5,
        "research_document_analysis": 5,
        "rag_answer_generation": 5,
    }


def test_training_dataset_prep_validates_deduplicates_and_blocks_eval_leaks(tmp_path: Path) -> None:
    # 1. Seed training dataset validates cleanly (10 accepted, 0 rejected)
    out_ok = tmp_path / "prepared_ok.jsonl"
    stats = prep.prepare_training_dataset(prep.DEFAULT_INPUT, prep.DEFAULT_EVAL, out_ok)
    assert stats["accepted"] == 10
    assert stats["rejected"] == 0
    assert stats["duplicates_dropped"] == 0
    assert stats["eval_leaks_blocked"] == 0

    # 2. Custom input with malformed record, duplicate record, and eval-leaked prompt
    seed_lines = prep.DEFAULT_INPUT.read_text(encoding="utf-8").splitlines()
    eval_first = json.loads(bm.DEFAULT_DATASET.read_text(encoding="utf-8").splitlines()[0])
    leaked_record = {
        "id": "leak-1",
        "task_type": "topic_classification",
        "provenance": "manual_seed",
        "needs_manual_review": True,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": eval_first["messages"][1]["content"]},
            {"role": "assistant", "content": '{"topics": ["rag"]}'},
        ],
    }
    dup_record = json.loads(seed_lines[0])
    dup_record["id"] = "tr-tc-01-dup"
    malformed_line = '{"id": "bad", "task_type": "topic_classification", "messages": "broken"}'

    custom_in = tmp_path / "custom_in.jsonl"
    custom_in.write_text(
        "\n".join([seed_lines[0], json.dumps(dup_record), json.dumps(leaked_record), malformed_line]) + "\n",
        encoding="utf-8",
    )
    out_custom = tmp_path / "prepared_custom.jsonl"
    stats2 = prep.prepare_training_dataset(custom_in, prep.DEFAULT_EVAL, out_custom)
    assert stats2["accepted"] == 1
    assert stats2["duplicates_dropped"] == 1
    assert stats2["eval_leaks_blocked"] == 1
    assert stats2["rejected"] == 2


def test_scorer_does_not_silently_repair_and_scores_constraints() -> None:
    tasks = {t["id"]: t for t in bm.load_benchmark_tasks(bm.DEFAULT_DATASET)}

    # Markdown-wrapped JSON is NOT silently repaired -> valid_json=False
    fenced = '```json\n{"topics": ["rag"]}\n```'
    r_bad = bm.score_raw_output(tasks["tc-01"], fenced, latency_ms=12.0)
    assert r_bad["valid_json"] is False
    assert r_bad["schema_pass"] is False

    # Wrong exact count (2 instead of 3) -> schema_pass=True but count_compliant=False
    aq_two = json.dumps(
        {
            "selected_topic": "Speculative Decoding",
            "research_objective": "Compare speculative decoding baselines.",
            "queries": [
                {"query": "speculative decoding survey", "intent": "survey", "preferred_source_type": "research_paper"},
                {"query": "speculative decoding latency", "intent": "benchmarks", "preferred_source_type": "research_paper"},
            ],
        }
    )
    r_aq = bm.score_raw_output(tasks["aq-01"], aq_two, latency_ms=25.0)
    assert r_aq["valid_json"] is True
    assert r_aq["schema_pass"] is True
    assert r_aq["count_compliant"] is False

    # Fabricated citation ID penalized in RAG quality score
    rag_fab = json.dumps(
        {
            "answer": "BM25 uses parameters k1 and b.",
            "cited_document_ids": ["fabricated-id-999"],
            "knowledge_usage": "library",
        }
    )
    r_rag = bm.score_raw_output(tasks["rg-01"], rag_fab, latency_ms=15.0)
    assert r_rag["schema_pass"] is True
    assert r_rag["quality_score"] < 0.6


def test_benchmark_runner_handles_model_failure_and_writes_reports(tmp_path: Path) -> None:
    tasks = bm.load_benchmark_tasks(bm.DEFAULT_DATASET)
    mini_ds = tmp_path / "mini_eval.jsonl"
    mini_ds.write_text("\n".join(json.dumps(t) for t in tasks[:2]) + "\n", encoding="utf-8")

    class _MockClient:
        def __init__(self, model: str) -> None:
            self.model = model

        def complete(self, messages, *, temperature=0.0, max_tokens=512, response_format=None):  # noqa: ARG002
            if self.model == "phi4-mini":
                raise OllamaError("Ollama model 'phi4-mini' not found.")
            return json.dumps({"topics": ["rag", "evals"]})

    report, json_path, md_path = bm.run_benchmark(
        models=["llama3.2:3b", "phi4-mini"],
        dataset_path=mini_ds,
        out_dir=tmp_path / "reports",
        client_factory=lambda m: _MockClient(m),
    )

    assert json_path.is_file()
    assert md_path.is_file()
    by_model = {s["model"]: s for s in report["summaries"]}
    assert by_model["llama3.2:3b"]["valid_json_rate"] == 1.0
    assert by_model["llama3.2:3b"]["schema_pass_rate"] == 1.0
    assert by_model["phi4-mini"]["failure_rate"] == 1.0
    md_text = md_path.read_text(encoding="utf-8")
    assert "llama3.2:3b" in md_text and "phi4-mini" in md_text


def test_m91_json_schema_mode_failure_patterns_and_retry_recovery() -> None:
    import httpx
    from erudios.llm.client import OllamaClient, structured_response_format
    from erudios.rag.dynamic_topics import DynamicTopicPlan
    from erudios.rag.research_analysis import ResearchDocumentAnalysis, analysis_llm_json_schema
    from erudios.rag.research_discovery import ResearchQueryPlan
    from erudios.rag.service import _LLMRAGPayload
    from pydantic import ValidationError

    # 1. JSON Schema excludes post-hoc verified_evidence
    ra_schema = analysis_llm_json_schema()
    assert "verified_evidence" not in ra_schema["$defs"]["AnalyzedTopic"]["properties"]

    # 2. OllamaClient sends full JSON schema as 'format' and falls back to 'json' on 400
    seen_formats: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_formats.append(body.get("format"))
        if len(seen_formats) == 1:
            return httpx.Response(400, json={"error": "invalid format schema"})
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": '{"answer":"ok","cited_document_ids":[],"knowledge_usage":"general"}'}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        oc = OllamaClient(http_client=http)
        out = oc.complete(
            [{"role": "user", "content": "hi"}],
            response_format=structured_response_format(_LLMRAGPayload, "rag_answer"),
        )
    assert json.loads(out)["knowledge_usage"] == "general"
    assert isinstance(seen_formats[0], dict)
    assert seen_formats[1] == "json"

    # 3. Observed M9 failure patterns are strictly rejected by Pydantic schemas
    for bad_rag in [{"answer": "ok", "cited_document_ids": [], "knowledge_usage": "library|general|combined"}]:
        try:
            _LLMRAGPayload.model_validate(bad_rag)
            raise AssertionError("Expected ValidationError for concatenated RAG enum")
        except ValidationError:
            pass

    for bad_ra in [
        {
            "title": "T",
            "summary": "Summary over ten chars.",
            "main_subject": "AI",
            "topics": [
                {
                    "topic_name": "BM25",
                    "explanation": "Sparse ranking.",
                    "relevance_in_document": "Core baseline.",
                    "difficulty": "intermediate",
                    "confidence": "High",
                }
            ],
        }
    ]:
        try:
            ResearchDocumentAnalysis.model_validate(bad_ra)
            raise AssertionError("Expected ValidationError for string confidence")
        except ValidationError:
            pass

    try:
        ResearchQueryPlan.model_validate(
            {
                "selected_topic": "BM25",
                "research_objective": "Explore BM25 retrieval.",
                "queries": [{"query": "bm25", "intent": "x" * 130}],
            }
        )
        raise AssertionError("Expected ValidationError for >120 char intent")
    except ValidationError:
        pass

    try:
        DynamicTopicPlan.model_validate(
            {
                "research_question": "Q",
                "topics": [{"name": "GNN", "role": "invalid_role", "explanation": "Graph nets."}],
                "queries": [{"query": "gnn", "intent": "survey"}],
            }
        )
        raise AssertionError("Expected ValidationError for missing main_topic / bad role")
    except ValidationError:
        pass


def test_m91_benchmark_tracks_retry_recovery_and_per_task_metrics(tmp_path: Path) -> None:
    tasks = bm.load_benchmark_tasks(bm.DEFAULT_DATASET)
    mini_ds = tmp_path / "mini_retry.jsonl"
    # Pick 1 RAG task (rg-01)
    rg_task = next(t for t in tasks if t["id"] == "rg-01")
    mini_ds.write_text(json.dumps(rg_task) + "\n", encoding="utf-8")

    class _RecoveringClient:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, messages, *, temperature=0.0, max_tokens=512, response_format=None):  # noqa: ARG002
            self.n += 1
            if self.n == 1:
                return json.dumps(
                    {
                        "answer": "BM25 uses k1 and b.",
                        "cited_document_ids": ["doc-bm25-1"],
                        "knowledge_usage": "library|general|combined",
                    }
                )
            return json.dumps(
                {
                    "answer": "BM25 uses k1 and b.",
                    "cited_document_ids": ["doc-bm25-1"],
                    "knowledge_usage": "library",
                }
            )

    report, _, _ = bm.run_benchmark(
        models=["llama3.2:3b"],
        dataset_path=mini_ds,
        out_dir=tmp_path / "reports",
        enable_retry=True,
        client_factory=lambda _m: _RecoveringClient(),
    )
    summary = report["summaries"][0]
    assert summary["first_attempt_schema_pass_rate"] == 0.0
    assert summary["schema_pass_rate"] == 1.0
    assert summary["retry_recovery_rate"] == 1.0
    assert summary["per_task"]["rag_answer_generation"]["schema_pass_rate"] == 1.0


def test_m101_training_quality_checks_and_leakage_guards(tmp_path: Path) -> None:
    seed_lines = prep.DEFAULT_INPUT.read_text(encoding="utf-8").splitlines()
    base_tc = json.loads(seed_lines[0])

    # 1. Invalid taxonomy slug is REJECTED (never silently dropped)
    bad_slug = dict(base_tc)
    bad_slug["id"] = "bad-slug-1"
    bad_slug["messages"] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "<document>\nUnique unseen doc about Rust lifetimes.\n</document>"},
        {"role": "assistant", "content": '{"topics": ["invented-nonexistent-slug"]}'},
    ]

    # 2. Unsupported evidence quotation in research_document_analysis is REJECTED
    bad_ev = {
        "id": "bad-ev-1",
        "task_type": "research_document_analysis",
        "provenance": "synthetic_reviewed",
        "review_status": "approved",
        "split": "train",
        "needs_manual_review": False,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<document>\nActual text discusses sparse BM25 scoring.\n</document>"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "title": "BM25",
                        "summary": "Summary of BM25 scoring.",
                        "main_subject": "IR",
                        "topics": [
                            {
                                "topic_name": "BM25",
                                "taxonomy_slug": "rag",
                                "explanation": "Lexical ranking.",
                                "relevance_in_document": "Core method.",
                                "difficulty": "intermediate",
                                "prerequisites": [],
                                "evidence_passages": ["This fabricated quote does not exist in the document."],
                                "confidence": 0.9,
                            }
                        ],
                    }
                ),
            },
        ],
    }

    # 3. Fabricated RAG citation ID not present in <library_context> is REJECTED
    bad_rag = {
        "id": "bad-rag-1",
        "task_type": "rag_answer_generation",
        "provenance": "manual_authored",
        "review_status": "approved",
        "split": "train",
        "needs_manual_review": False,
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": '<library_context><source document_id="real-1">Fact.</source></library_context>\nQ?',
            },
            {
                "role": "assistant",
                "content": '{"answer":"Fact.","cited_document_ids":["fake-999"],"knowledge_usage":"library"}',
            },
        ],
    }

    # 4. Near-duplicate of an eval prompt is blocked as eval leakage
    eval_first = json.loads(bm.DEFAULT_DATASET.read_text(encoding="utf-8").splitlines()[0])
    near_eval = {
        "id": "near-eval-1",
        "task_type": "topic_classification",
        "provenance": "manual_authored",
        "review_status": "approved",
        "split": "train",
        "needs_manual_review": False,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": eval_first["messages"][1]["content"] + " extra"},
            {"role": "assistant", "content": '{"topics": ["rag"]}'},
        ],
    }

    # 5. Valid approved record passes (distinct content from base_tc so it is not deduplicated)
    good_rec = dict(base_tc)
    good_rec["id"] = "good-approved-1"
    good_rec["review_status"] = "approved"
    good_rec["needs_manual_review"] = False
    good_rec["messages"] = [
        {"role": "system", "content": base_tc["messages"][0]["content"]},
        {"role": "user", "content": "<document>\nFastAPI dependency injection with Pydantic v2 models.\n</document>"},
        {"role": "assistant", "content": '{"topics": ["python", "backend"]}'},
    ]

    in_file = tmp_path / "m101_in.jsonl"
    in_file.write_text(
        "\n".join(json.dumps(x) for x in [bad_slug, bad_ev, bad_rag, near_eval, good_rec, base_tc]) + "\n",
        encoding="utf-8",
    )

    out_all = tmp_path / "m101_all.jsonl"
    stats_all = prep.prepare_training_dataset(in_file, prep.DEFAULT_EVAL, out_all)
    assert stats_all["accepted"] == 2
    assert stats_all["eval_leaks_blocked"] == 1
    assert stats_all["rejected"] == 4  # bad_slug, bad_ev, bad_rag, near_eval

    # approved_only=True filters out pending_review base_tc
    out_app = tmp_path / "m101_approved.jsonl"
    stats_app = prep.prepare_training_dataset(in_file, prep.DEFAULT_EVAL, out_app, approved_only=True)
    assert stats_app["accepted"] == 1


def test_m102_curation_group_split_and_pilot_config(tmp_path: Path) -> None:
    import curate_llm_training_data as cur

    curated_p = tmp_path / "curated.jsonl"
    cand_p = tmp_path / "candidates.jsonl"
    dec_p = tmp_path / "decisions.jsonl"

    # 1. Synthetic candidate claiming approved is forced to pending_review in candidates.jsonl
    cand_in = tmp_path / "cand_in.jsonl"
    cand_rec = {
        "id": "cand-tc-01",
        "task_type": "topic_classification",
        "provenance": "synthetic_reviewed",
        "group_id": "grp-cand-1",
        "review_status": "approved",
        "needs_manual_review": False,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<document>\nAsync FastAPI endpoints with Pydantic schemas.\n</document>"},
            {"role": "assistant", "content": '{"topics": ["python", "apis"]}'},
        ],
    }
    cand_in.write_text(json.dumps(cand_rec) + "\n", encoding="utf-8")
    st_res = cur.stage_synthetic_candidates(cand_in, candidates_path=cand_p)
    assert st_res["staged"] == 1
    staged_row = json.loads(cand_p.read_text(encoding="utf-8").splitlines()[0])
    assert staged_row["review_status"] == "pending_review"
    assert staged_row["needs_manual_review"] is True

    # 2. Explicit human review promotes candidate to curated and logs decision
    dec = cur.record_review_decision(
        "cand-tc-01",
        "approved",
        "reviewer-1",
        "Checked manually",
        curated_path=curated_p,
        candidates_path=cand_p,
        decisions_path=dec_p,
    )
    assert dec["decision"] == "approved"
    assert cand_p.read_text(encoding="utf-8").strip() == ""
    assert len(curated_p.read_text(encoding="utf-8").splitlines()) == 1
    assert len(dec_p.read_text(encoding="utf-8").splitlines()) == 1

    # 3. Group-aware splitting never separates records sharing group_id across train & val
    records = []
    for idx in range(6):
        gid = "shared-grp" if idx < 2 else f"solo-{idx}"
        records.append(
            {
                "id": f"rec-{idx}",
                "task_type": "topic_classification",
                "group_id": gid,
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": f"unique prompt number {idx} about topic {idx * 17}"},
                    {"role": "assistant", "content": '{"topics": ["python"]}'},
                ],
            }
        )
    split_recs, summary = prep.assign_group_aware_splits(records, seed=42, val_ratio=0.34)
    assert summary["train"] + summary["val"] == 6
    shared_splits = {r["split"] for r in split_recs if r["group_id"] == "shared-grp"}
    assert len(shared_splits) == 1

    # 4. Pilot config exists and stays within RTX 3050 6GB constraints + external output_dir
    pilot_cfg = json.loads((Path(__file__).resolve().parents[3] / "configs" / "qlora_llama3_2_3b_pilot.json").read_text(encoding="utf-8"))
    assert pilot_cfg["status"] == "prepared_not_executed"
    assert pilot_cfg["quantization"]["load_in_4bit"] is True
    assert pilot_cfg["quantization"]["bnb_4bit_quant_type"] == "nf4"
    assert pilot_cfg["lora"]["r"] == 16
    assert pilot_cfg["training"]["per_device_train_batch_size"] == 1
    assert pilot_cfg["training"]["gradient_checkpointing"] is True
    assert pilot_cfg["training"]["max_seq_length"] <= 1024
    assert not str(pilot_cfg["training"]["output_dir"]).startswith("data/")


def test_m103_review_cli_provenance_splits_and_env_check(tmp_path: Path) -> None:
    import check_qlora_env as env_chk
    import curate_llm_training_data as cur

    curated_p = tmp_path / "curated.jsonl"
    cand_p = tmp_path / "candidates.jsonl"
    dec_p = tmp_path / "decisions.jsonl"

    # 1. Stage synthetic candidate with generation_model & prompt_version
    cand_in = tmp_path / "cand.jsonl"
    cand_in.write_text(
        json.dumps(
            {
                "id": "cand-m103-1",
                "task_type": "topic_classification",
                "provenance": "synthetic_reviewed",
                "source_ref": "corpus:doc-x",
                "generation_model": "qwen2.5",
                "prompt_version": "v2",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "<document>\nVector databases with HNSW.\n</document>"},
                    {"role": "assistant", "content": '{"topics": ["llm"]}'},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cur.stage_synthetic_candidates(cand_in, candidates_path=cand_p)
    pend = cur.list_pending(curated_path=curated_p, candidates_path=cand_p)
    assert pend["total_pending"] == 1
    assert pend["items"][0]["generation_model"] == "qwen2.5"
    assert pend["items"][0]["prompt_version"] == "v2"

    # 2. Show + edit output + approve
    shown = cur.show_example("cand-m103-1", curated_path=curated_p, candidates_path=cand_p)
    assert shown["store"] == "candidates"
    dec = cur.record_review_decision(
        "cand-m103-1",
        "approved",
        "human-rev",
        "Narrowed to vector-db",
        assistant_json='{"topics": ["vector-db"]}',
        curated_path=curated_p,
        candidates_path=cand_p,
        decisions_path=dec_p,
    )
    assert dec["edited_output"] is True
    promoted = json.loads(curated_p.read_text(encoding="utf-8").splitlines()[0])
    assert json.loads(promoted["messages"][2]["content"]) == {"topics": ["vector-db"]}

    # 3. Rejected example is preserved with review_status=rejected and excluded from approved export
    bad_cand = tmp_path / "cand2.jsonl"
    bad_cand.write_text(
        json.dumps(
            {
                "id": "cand-m103-rej",
                "task_type": "topic_classification",
                "provenance": "synthetic_reviewed",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "<document>\nAmbiguous short note.\n</document>"},
                    {"role": "assistant", "content": '{"topics": ["python"]}'},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cur.stage_synthetic_candidates(bad_cand, candidates_path=cand_p)
    cur.record_review_decision(
        "cand-m103-rej",
        "rejected",
        "human-rev",
        "Too ambiguous",
        curated_path=curated_p,
        candidates_path=cand_p,
        decisions_path=dec_p,
    )
    curated_rows = [json.loads(x) for x in curated_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert any(r["id"] == "cand-m103-rej" and r["review_status"] == "rejected" for r in curated_rows)

    # 4. production_derived without source_ref is rejected
    pd_bad = tmp_path / "pd_bad.jsonl"
    pd_bad.write_text(
        json.dumps(
            {
                "id": "pd-no-ref",
                "task_type": "topic_classification",
                "provenance": "production_derived",
                "review_status": "approved",
                "needs_manual_review": False,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "<document>\nPython asyncio tutorial.\n</document>"},
                    {"role": "assistant", "content": '{"topics": ["python"]}'},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pd_stats = prep.prepare_training_dataset(pd_bad, prep.DEFAULT_EVAL, tmp_path / "pd_out.jsonl")
    assert pd_stats["rejected"] == 1
    assert pd_stats["accepted"] == 0

    # 5. Exported train/val splits in repo have zero overlap and zero eval overlap
    repo_root = Path(__file__).resolve().parents[3]
    train_rows = [
        json.loads(x)
        for x in (repo_root / "data" / "llm_training" / "train_approved.v1.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    val_rows = [
        json.loads(x)
        for x in (repo_root / "data" / "llm_training" / "val_approved.v1.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    eval_ids = {json.loads(x)["id"] for x in prep.DEFAULT_EVAL.read_text(encoding="utf-8").splitlines() if x.strip()}
    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(eval_ids)
    assert val_ids.isdisjoint(eval_ids)

    # 6. Environment check & smoke config validation
    env_info = env_chk.check_environment()
    assert "python_version" in env_info and "packages" in env_info and "ready_for_qlora_smoke_test" in env_info
    pilot_cfg = json.loads((repo_root / "configs" / "qlora_llama3_2_3b_pilot.json").read_text(encoding="utf-8"))
    assert pilot_cfg["training"]["max_seq_length"] == 512
    assert pilot_cfg["training"]["max_seq_length_upper_bound"] == 1024




