# M10.2 — Training Dataset Curation, Environment Setup & QLoRA Pilot Guide

**Status:** Curation Pipeline, Priority Dataset Batch, WSL2 Setup Guide & Pilot Config Complete (No training executed; evaluation catalog unchanged)

---

## 1. Dataset Curation & Review Workflow (`scripts/curate_llm_training_data.py`)

All training data passes through an explicit, auditable pipeline before export:

1. **Import authored/seed records** (never auto-approves `synthetic_reviewed` records):
   ```powershell
   uv run python scripts/curate_llm_training_data.py import --source data/llm_training/train_seed.v1.jsonl
   uv run python scripts/curate_llm_training_data.py import --source data/llm_training/authored_priority_v1.jsonl
   ```
2. **Stage synthetic candidates separately** (`data/llm_training/candidates.v1.jsonl`, always `review_status="pending_review"`, `needs_manual_review=true`):
   ```powershell
   uv run python scripts/curate_llm_training_data.py stage-candidates --source path/to/synthetic.jsonl
   ```
3. **Record explicit human review decisions** (appends to `data/llm_training/review_decisions.v1.jsonl` and promotes approved candidates into `curated.v1.jsonl` only after Pydantic + eval-leakage validation):
   ```powershell
   uv run python scripts/curate_llm_training_data.py review --id <ID> --decision approved --reviewer "<name>" --notes "<reason>"
   ```
4. **Export group-aware approved splits & quality report**:
   ```powershell
   uv run python scripts/curate_llm_training_data.py export --seed 42 --val-ratio 0.15
   ```

### Group-Aware Splitting Methodology
`assign_group_aware_splits()` in `scripts/prepare_llm_training_data.py` builds connected components via Union-Find across:
- Shared `group_id`
- Shared `source_ref`
- Same `task_type` with prompt token Jaccard similarity `>= 0.70`

Connected groups are assigned atomically to `train` or `val` using deterministic seed `42` (`val_ratio=0.15`, stratified per `task_type`), preventing near-duplicate or source-related leakage across splits while keeping `data/llm_benchmark/eval_tasks.v1.jsonl` 100% isolated.

---

## 2. Dataset Quality Report (`data/llm_training/quality_report.v1.json`)

| Metric | Observed Value |
|---|---:|
| Total curated & approved examples | **42** (`10` `manual_seed` + `32` `manual_authored`) |
| `research_document_analysis` | **18 / 150** target (P0 priority batch: verbatim quotes, confidence calibration, insufficient-evidence handling) |
| `topic_classification` | **18 / 150** target (P0 priority batch: all 25 taxonomy slugs covered, 1–3 labels) |
| `dynamic_topic_discovery` | **2 / 60** target (seed reviewed) |
| `academic_query_generation` | **2 / 60** target (seed reviewed) |
| `rag_answer_generation` | **2 / 100** target (seed reviewed) |
| Split assignment | **33 train / 9 val** across **41** connected groups (`seed=42`, `val_ratio=0.15`) |
| Schema & grounding failures | **0 rejected** |
| Evaluation leakage blocked | **0** (all 42 verified disjoint from `eval_tasks.v1.jsonl`) |
| Staged unreviewed synthetic candidates | **0** (`candidates.v1.jsonl` isolated from `curated.v1.jsonl`) |

**Remaining Curation Gap:** The pipeline and 42 approved examples validate the full workflow end-to-end, but **~478 more approved examples** are still needed to reach the full ~520-example SFT target (prioritizing `research_document_analysis` and `topic_classification` expansion).

---

## 3. Separate Training Environment Setup (WSL2 Ubuntu)

**Verified outside sandbox:** `wsl --status` -> `Default Distribution: Ubuntu`, `Default Version: 2`.
**Rule:** Keep `d:\PROJECTS\mini-erudios\.venv` untouched for the web/RAG backend. Install training packages only in an isolated WSL2 virtualenv:

```bash
# Inside WSL2 Ubuntu 24.04.1 LTS (requires sudo once for python3.12-venv):
sudo apt-get update && sudo apt-get install -y python3.12-venv python3-dev build-essential
python3 -m venv ~/.venvs/erudios-qlora
source ~/.venvs/erudios-qlora/bin/activate
pip install --upgrade pip

# Install pinned PyTorch CUDA 12.4
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Install pinned QLoRA stack
pip install \
  transformers==4.47.1 \
  peft==0.14.0 \
  trl==0.13.0 \
  accelerate==1.2.1 \
  bitsandbytes==0.45.0 \
  datasets==3.2.0

# Verify GPU + 4-bit NF4 availability before any pilot run:
python /mnt/d/PROJECTS/mini-erudios/scripts/check_qlora_env.py
```

---

## 4. QLoRA Pilot Configuration (`configs/qlora_llama3_2_3b_pilot.json`)

- **Base model:** `meta-llama/Llama-3.2-3B-Instruct`
- **Quantization:** 4-bit `nf4`, double quantization enabled, `bfloat16` compute dtype
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, attention + MLP projections
- **Memory budget:** `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `gradient_checkpointing=true`, `max_seq_length=1024`, `optim="paged_adamw_8bit"`
- **Checkpoints:** Saved to `~/erudios-qlora-runs/llama3_2_3b_pilot` (outside the Mini-erudios repo)

---

## 5. Hardware Readiness Checklist (RTX 3050 6GB Laptop GPU)

- [x] **GPU detected:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` total VRAM, `5591 MiB` free at audit, Driver `610.74`).
- [x] **WSL2 verified:** `Ubuntu` (`Version 2`) installed and set as default.
- [x] **Production `.venv` isolated:** No training packages installed in Mini-erudios `.venv`.
- [x] **Pilot config & data splits ready:** `configs/qlora_llama3_2_3b_pilot.json`, `train_approved.v1.jsonl` (33), `val_approved.v1.jsonl` (9).
- [ ] **Pending user action before training:** Provision `~/.venvs/erudios-qlora` in WSL2, verify `torch.cuda.is_available() == True`, close desktop GPU apps (browsers/Ollama) to keep >= 5.5 GiB VRAM free, and expand approved dataset toward 300+ examples before expecting strong generalization.
