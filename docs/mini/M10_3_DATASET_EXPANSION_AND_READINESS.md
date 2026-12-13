# M10.3 — Dataset Expansion, Human Review & Training Readiness

**Status:** Priority Expansion, Review CLI Upgrades, Environment Verification Script & Smoke Config Complete (No training executed; evaluation catalog unchanged)

---

## 1. Exact Dataset Counts (`data/llm_training/quality_report.v1.json`)

| Metric | Observed Value |
|---|---:|
| **Approved (`curated.v1.jsonl`)** | **83** |
| **Pending human review (`candidates.v1.jsonl`)** | **20** (`synthetic_reviewed` from `data/labels/topics.jsonl`) |
| **Rejected** | **0** |
| **Exact / Near-duplicates dropped** | **0 / 0** |
| **Evaluation leakage blocked** | **0** (`eval_tasks.v1.jsonl` 100% isolated) |

### Approved Counts by Task vs Full Target
| Task | Approved | Full Target | Status |
|---|---:|---:|---|
| `topic_classification` | **47** | 150 | Expanded (+29 `production_derived` from `gold_topics.jsonl` + 16 `manual_authored` + 2 `manual_seed`) |
| `research_document_analysis` | **30** | 150 | Expanded (+28 `manual_authored` covering multi-evidence, noisy, conflicting, insufficient, missing metadata + 2 `manual_seed`) |
| `dynamic_topic_discovery` | **2** | 60 | Seed maintained (expansion deferred) |
| `academic_query_generation` | **2** | 60 | Seed maintained (expansion deferred) |
| `rag_answer_generation` | **2** | 100 | Seed maintained (expansion deferred; requires real auditable library contexts) |

### Approved Counts by Provenance & Split
- **Provenance (`83` approved):** `manual_authored: 44`, `production_derived: 29`, `manual_seed: 10`.
- **Pending candidates (`20` staged):** `synthetic_reviewed: 20` (tagged with `generation_model` and `prompt_version`; never auto-approved).
- **Group-aware split (`seed=42`, `val_ratio=0.15`, `similarity_threshold=0.70`):** **69 train / 14 val** across **82** connected groups, with **0** train/val group overlap and **0** eval overlap.

---

## 2. Human Review CLI (`scripts/curate_llm_training_data.py`)

```powershell
# 1. Inspect pending candidates
uv run python scripts/curate_llm_training_data.py list-pending --limit 20

# 2. Inspect one example in full
uv run python scripts/curate_llm_training_data.py show --id cand-tc-8b57107d8c

# 3. Approve, reject (preserved with reason), or edit assistant JSON before approval
uv run python scripts/curate_llm_training_data.py review --id cand-tc-8b57107d8c --decision approved --reviewer "<name>" --notes "Verified against corpus doc"
uv run python scripts/curate_llm_training_data.py review --id <id> --decision approved --reviewer "<name>" --assistant-json '{"topics":["rag"]}' --notes "Corrected label"
uv run python scripts/curate_llm_training_data.py review --id <id> --decision rejected --reviewer "<name>" --notes "Ambiguous text"

# 4. Re-export group-aware approved splits + quality report
uv run python scripts/curate_llm_training_data.py export
```

---

## 3. Environment Readiness (`scripts/check_qlora_env.py`)

- **Windows `.venv`:** Python `3.12.13`, `ready_for_qlora_smoke_test: false` (intentionally clean; no training packages installed).
- **WSL2 Ubuntu (`Version 2`):** Python `3.12.3`, GPU visible via `nvidia-smi` (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `6144 MiB` total, `5602 MiB` free), training packages (`torch`, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`) **not yet installed** (`ready_for_qlora_smoke_test: false`).

---

## 4. QLoRA Smoke-Test Readiness (`configs/qlora_llama3_2_3b_pilot.json`)

Updated for conservative smoke-testing on 6GB VRAM:
- `base_model`: `meta-llama/Llama-3.2-3B-Instruct`
- `quantization`: 4-bit `nf4`, double quant, `bfloat16` compute
- `lora`: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
- `training`: `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `gradient_checkpointing=true`, **`max_seq_length=512`** (`max_seq_length_upper_bound=1024`), `optim="paged_adamw_8bit"`
- `output_dir`: `~/erudios-qlora-runs/llama3_2_3b_pilot` (outside repo)

---

## 5. Remaining Blockers Before Meaningful Fine-Tuning

1. **Dataset volume:** `83` approved examples (`30` RA, `47` TC) validate the pipeline, but **~437 more approved examples** are needed to reach the 520-example target (and `dynamic_topic_discovery`, `academic_query_generation`, `rag_answer_generation` only have 2 examples each — too small for meaningful validation diagnostics on those 3 tasks).
2. **WSL2 training virtualenv:** `~/.venvs/erudios-qlora` has not yet been provisioned with PyTorch CUDA + `transformers`/`peft`/`trl`/`accelerate`/`bitsandbytes`/`datasets` (kept uninstalled pending user approval).
