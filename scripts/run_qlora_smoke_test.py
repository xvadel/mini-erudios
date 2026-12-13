"""Execute a 1-step QLoRA technical smoke test in the isolated WSL2 venv (M10.5)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import psutil  # type: ignore[import-not-found]
import torch  # type: ignore[import-not-found]
from datasets import Dataset  # type: ignore[import-not-found]
from peft import (  # type: ignore[import-not-found]
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (  # type: ignore[import-not-found]
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_approved_texts(train_path: Path, tokenizer: Any, limit: int) -> list[str]:
    texts: list[str] = []
    for line in train_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("review_status") != "approved":
            continue
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(rendered)
        if len(texts) >= limit:
            break
    if not texts:
        raise ValueError(f"No approved training examples found in {train_path}")
    return texts


def run_smoke_test(config_path: Path) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing silent CPU fallback.")

    torch.cuda.reset_peak_memory_stats()
    proc = psutil.Process()
    ram_before_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

    model_id = str(cfg["base_model"])
    q_cfg = cfg["quantization"]
    compute_dtype = torch.bfloat16 if q_cfg["bnb_4bit_compute_dtype"] == "bfloat16" else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(q_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=str(q_cfg["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(q_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    load_seconds = round(time.perf_counter() - t0, 2)
    vram_after_load_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=bool(cfg["training"]["gradient_checkpointing"]),
    )
    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=str(lora_cfg["bias"]),
        task_type=str(lora_cfg["task_type"]),
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)
    trainable_params, all_params = model.get_nb_trainable_parameters()

    train_path = REPO_ROOT / cfg["dataset"]["train_file"]
    texts = _load_approved_texts(train_path, tokenizer, int(cfg["dataset"]["sample_count"]))
    ds = Dataset.from_dict({"text": texts})

    out_dir = Path(str(cfg["training"]["output_dir"])).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    t_cfg = cfg["training"]
    sft_args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=int(t_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
        gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
        max_seq_length=int(t_cfg["max_seq_length"]),
        max_steps=int(t_cfg["max_steps"]),
        learning_rate=float(t_cfg["learning_rate"]),
        optim=str(t_cfg["optim"]),
        bf16=bool(t_cfg["bf16"]),
        logging_steps=int(t_cfg["logging_steps"]),
        save_strategy=str(t_cfg["save_strategy"]),
        seed=int(t_cfg["seed"]),
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=sft_args,
    )

    t1 = time.perf_counter()
    train_result = trainer.train()
    step_seconds = round(time.perf_counter() - t1, 2)
    train_loss = float(train_result.training_loss)
    if not math.isfinite(train_loss):
        raise RuntimeError(f"Non-finite training loss: {train_loss}")

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_vram_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    ram_after_train_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    saved_files = sorted(p.name for p in adapter_dir.iterdir())

    # Reload verification
    del trainer, model
    torch.cuda.empty_cache()

    base_reload = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    reloaded = PeftModel.from_pretrained(base_reload, str(adapter_dir))
    reloaded.eval()
    sample_inputs = tokenizer("Hello", return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = reloaded(**sample_inputs).logits
    reload_ok = bool(torch.isfinite(logits).all())

    return {
        "base_model": model_id,
        "is_fallback_smoke_test": bool(cfg.get("is_fallback_smoke_test", False)),
        "gpu_name": torch.cuda.get_device_name(0),
        "samples_used": len(texts),
        "max_seq_length": int(t_cfg["max_seq_length"]),
        "gradient_accumulation_steps": int(t_cfg["gradient_accumulation_steps"]),
        "lora_r": int(lora_cfg["r"]),
        "trainable_params": trainable_params,
        "all_params": all_params,
        "model_load_seconds": load_seconds,
        "vram_after_load_mib": vram_after_load_mib,
        "train_step_seconds": step_seconds,
        "training_loss": round(train_loss, 6),
        "peak_vram_allocated_mib": peak_vram_mib,
        "peak_vram_reserved_mib": peak_vram_reserved_mib,
        "ram_before_mb": ram_before_mb,
        "ram_after_train_mb": ram_after_train_mb,
        "adapter_dir": str(adapter_dir),
        "saved_files": saved_files,
        "adapter_reload_forward_ok": reload_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1-step QLoRA smoke test.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "qlora_qwen2_5_1_5b_smoke.json",
    )
    args = parser.parse_args()
    print(json.dumps(run_smoke_test(args.config), indent=2))


if __name__ == "__main__":
    main()
