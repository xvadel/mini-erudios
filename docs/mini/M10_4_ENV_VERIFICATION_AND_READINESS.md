# M10.4 — WSL2 QLoRA Environment Verification & Readiness Report

**Status:** Environment Installed & Verified (`ready_for_qlora_smoke_test: true` for hardware/packages; **blocked on Hugging Face authentication** before downloading `meta-llama/Llama-3.2-3B-Instruct`)

---

## 1. Isolated WSL2 Environment (`~/.venvs/erudios-qlora`)

- **OS / Platform:** `Ubuntu 24.04.1 LTS` (`Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.39`)
- **Python:** `3.12.3` (`/home/adel/.venvs/erudios-qlora/bin/python`)
- **Production `.venv`:** Untouched (`d:\PROJECTS\mini-erudios\.venv` remains clean with zero ML/training packages)
- **`pip check`:** `No broken requirements found.`

### Exact Installed Package Versions
| Package | Installed Version |
|---|---|
| `torch` | `2.5.1+cu124` |
| `transformers` | `4.47.1` |
| `peft` | `0.14.0` |
| `trl` | `0.13.0` |
| `accelerate` | `1.2.1` |
| `bitsandbytes` | `0.45.0` |
| `datasets` | `3.2.0` |

---

## 2. GPU, CUDA, BitsAndBytes NF4 & PEFT Verification Results

Verified inside `~/.venvs/erudios-qlora`:
- **`torch.cuda.is_available()`:** `True`
- **CUDA runtime:** `12.4` (`bf16_supported: true`)
- **GPU detected:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
- **VRAM observed:** `6,143 MiB` total / `5,153 MiB` free during verification
- **BitsAndBytes 4-bit NF4 (`bnb.nn.Linear4bit(..., quant_type="nf4")` on CUDA):** Passed (`bnb_nf4_forward_ok: true`)
- **PEFT LoRA (`peft.LoraConfig` + `get_peft_model`):** Passed (`peft_lora_ok: true`)
- **TRL (`SFTTrainer`, `SFTConfig`):** Imported cleanly (`trl_sft_import_ok: true`)

---

## 3. Hugging Face Authentication Status (`meta-llama/Llama-3.2-3B-Instruct`)

- **`HfApi().whoami()`:** `hf_logged_in: false` (`LocalTokenNotFoundError`)
- **`HfApi().model_info("meta-llama/Llama-3.2-3B-Instruct")`:** `gated=manual` (official gated repository)
- **Action required before Phase 4 (Model Loading Test):**
  1. Ensure your Hugging Face account has accepted the Llama 3.2 license on `https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct`.
  2. Log in inside WSL2 Ubuntu (without exposing your token):
     ```bash
     source ~/.venvs/erudios-qlora/bin/activate
     huggingface-cli login
     ```
     (Or export `HF_TOKEN` in your WSL2 shell before running the smoke test.)

---

## 4. Readiness Verdict

- **CUDA / GPU / QLoRA Package Stack:** **READY** (all pinned packages verified, zero conflicts, 4-bit NF4 + BF16 + LoRA operational on RTX 3050 6GB).
- **Model Download & Smoke Test:** **BLOCKED ONLY ON `HF_TOKEN` AUTHENTICATION** for `meta-llama/Llama-3.2-3B-Instruct`. No model weights were downloaded and no training was started.
