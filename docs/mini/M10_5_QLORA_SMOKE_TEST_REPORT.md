# M10.5 — QLoRA Technical Smoke Test Report (`Qwen/Qwen2.5-1.5B-Instruct` Fallback)

> [!IMPORTANT]
> This report documents a **fallback technical smoke test** using ungated **`Qwen/Qwen2.5-1.5B-Instruct`** because official `meta-llama/Llama-3.2-3B-Instruct` remained blocked by Meta's gated review (`403 GatedRepoError: awaiting a review from the repo authors`). This is **NOT** a completed Llama 3.2 3B fine-tuning run and does **NOT** represent model-quality evaluation.

---

## 1. Pre-Run Inspection Summary
- **`ollama list`:** 9 local GGUF inference models (`llama3.2:3b` 2.0 GB, `phi4-mini:latest` 2.5 GB, `qwen2.5:latest` 4.7 GB, etc.). Ollama GGUF files are inference-only and are not Transformers/PEFT training checkpoints.
- **Hugging Face cache before run:** Empty (`[]`).
- **Existing Llama pilot config (`configs/qlora_llama3_2_3b_pilot.json`):** Kept **unchanged**.
- **Separate fallback smoke config:** `configs/qlora_qwen2_5_1_5b_smoke.json`.

---

## 2. Smoke Test Configuration & Execution (`scripts/run_qlora_smoke_test.py`)

Executed inside isolated WSL2 venv (`~/.venvs/erudios-qlora`):
- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (4-bit `nf4`, double quant, `bfloat16` compute)
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` (`18,464,768` trainable / `1,562,179,072` total = `1.18%`)
- **Training step:** `max_steps=1`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `gradient_checkpointing=true`, `max_seq_length=512`, `optim="paged_adamw_8bit"`
- **Dataset:** `16` approved examples from `data/llm_training/train_approved.v1.jsonl`

---

## 3. Exact Observed Metrics

| Metric | Observed Value |
|---|---|
| GPU | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` |
| Model load time (incl. initial ~3.1 GB download) | `809.01 s` |
| VRAM after 4-bit model load | `1,098.9 MiB` |
| 1-step training duration (16 grad-accum microbatches) | `11.34 s` |
| Training loss (`grad_norm=3.6646`) | `3.074304` (finite) |
| Peak VRAM allocated | **`2,677.6 MiB`** |
| Peak VRAM reserved | **`3,360.0 MiB`** (within 6,144 MiB budget) |
| Process RSS RAM (before -> after step) | `599.6 MB` -> `2,007.4 MB` |
| External adapter output path | `/home/adel/erudios-qlora-runs/qwen2_5_1_5b_smoke/adapter` |
| Saved artifacts | `adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, `vocab.json`, `merges.txt`, `README.md`, etc. |
| Adapter reload + forward pass (`PeftModel.from_pretrained`) | **`true`** (finite CUDA logits) |

---

## 4. Production Isolation Confirmation
- Production `.venv`: Untouched (zero ML training packages installed).
- Canonical corpus (`data/corpus/*.jsonl`) and isolated evaluation catalog (`data/eval_erudios.db`): Unchanged.
- Production runtime/provider configuration (`OLLAMA_MODEL`, `.env`): Unchanged.
