"""Ephemeral Modal `1xB200` / `1xH100` LoRA SFT + DPO Trainer (`baffle_modal/forge_trainer.py`).

Implements `baffle.md` §9.3 (`baffle forge train`) for `thinkingmachines/Inkling-2-Mini` (26.4B
Looped MoE) and `Qwen/Qwen3.8-27B`:
  - Zero standing deployment (`modal run`, self-terminates when training finishes).
  - Applies Thinking Machines' "LoRA Without Regret" targeting: attaches LoRA adapters across
    BOTH attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) AND MoE/MLP projections (`gate_proj`,
    `up_proj`, `down_proj`) across all 24 layers (including looped middle blocks 7..18!).
  - Saves finished adapter directly into `/cache/loras/<adapter_name>` on `baffle-hf-cache` so
    `ephemeral_vllm.py --lora <adapter_name>` hot-loads it in `< 2s` with `--enable-lora`!
"""

from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "baffle-forge-ephemeral"
CACHE_VOL_NAME = "baffle-hf-cache"

hf_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.49.0",
        "peft>=0.14.0",
        "trl>=0.15.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "huggingface_hub>=0.29.0",
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
            "WANDB_DISABLED": "true",
        }
    )
)

app = modal.App(APP_NAME)

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@app.function(
    image=train_image,
    cpu=8.0,
    memory=16384,
    volumes={"/cache": hf_vol},
    timeout=1800,
)
def ensure_base_model_cached(base_model: str, hf_token: str = "") -> dict:
    """Pre-download base model weights on a $0-GPU CPU container before allocating a B200/H100!"""
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    hf_vol.reload()
    local_dir = snapshot_download(
        repo_id=base_model,
        cache_dir="/cache/hf/hub",
        token=hf_token or None,
        max_workers=16,
    )
    hf_vol.commit()
    return {"baseModel": base_model, "cachePath": local_dir, "elapsedSec": round(time.monotonic() - t0, 1)}


def _unpack_jsonl_arg(val: str | bytes) -> list[dict]:
    if not val:
        return []
    raw_str = gzip.decompress(val).decode("utf-8") if isinstance(val, (bytes, bytearray)) else val
    return [json.loads(line) for line in raw_str.splitlines() if line.strip()]


@app.function(
    image=train_image,
    gpu="B200",
    memory=65536,
    volumes={"/cache": hf_vol},
    timeout=7200,
)
def run_lora_training(
    base_model: str,
    sft_jsonl: str | bytes,
    dpo_jsonl: str | bytes = b"",
    adapter_name: str = "inkling2_26b_bf_ops_v1",
    lora_rank: int = 32,
    max_seq_length: int = 16384,
    num_epochs: int = 2,
    learning_rate: float = 1e-4,
) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    t0 = time.monotonic()
    hf_vol.reload()

    out_dir = Path(f"/cache/loras/{adapter_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_rows = _unpack_jsonl_arg(sft_jsonl)
    if not sft_rows:
        raise ValueError("No SFT rows provided to run_lora_training")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, cache_dir="/cache/hf/hub")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        cache_dir="/cache/hf/hub",
    )

    # "LoRA Without Regret" (Schulman / Thinking Machines): include MLP/MoE + Attention at higher LR (1e-4)
    peft_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    sft_ds = Dataset.from_list([{"messages": r["messages"]} for r in sft_rows])
    sft_args = SFTConfig(
        output_dir=str(out_dir / "sft_ckpt"),
        max_seq_length=max_seq_length,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
        peft_config=peft_cfg,
        args=sft_args,
    )
    sft_res = trainer.train()

    dpo_rows = _unpack_jsonl_arg(dpo_jsonl)
    dpo_loss = None
    if dpo_rows:
        dpo_ds = Dataset.from_list(
            [
                {
                    "prompt": tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True),
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                }
                for r in dpo_rows
            ]
        )
        dpo_args = DPOConfig(
            output_dir=str(out_dir / "dpo_ckpt"),
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate * 0.25,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
        )
        dpo_trainer = DPOTrainer(
            model=trainer.model,
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_out = dpo_trainer.train()
        dpo_loss = float(getattr(dpo_out, "training_loss", 0.0))
        dpo_trainer.model.save_pretrained(str(out_dir))
    else:
        trainer.model.save_pretrained(str(out_dir))

    tokenizer.save_pretrained(str(out_dir))
    meta = {
        "adapterName": adapter_name,
        "baseModel": base_model,
        "loraRank": lora_rank,
        "targetModules": LORA_TARGET_MODULES,
        "sftCount": len(sft_rows),
        "dpoCount": len(dpo_rows),
        "sftLoss": float(getattr(sft_res, "training_loss", 0.0)),
        "dpoLoss": dpo_loss,
        "elapsedSec": round(time.monotonic() - t0, 1),
    }
    (out_dir / "baffle_forge_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    hf_vol.commit()
    return meta


@app.local_entrypoint()
def main(
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    sft_file: str = "",
    dpo_file: str = "",
    adapter_name: str = "inkling2_26b_bf_ops_v1",
    gpu: str = "B200",
    lora_rank: int = 32,
) -> None:
    if not sft_file or not Path(sft_file).is_file():
        raise SystemExit("Pass --sft-file <path/to/sft_trajectories.jsonl> generated by `baffle forge dataset`")

    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
    cache_res = ensure_base_model_cached.remote(base_model=base_model, hf_token=hf_token)
    print("BAFFLE_FORGE_CACHE_READY", json.dumps(cache_res), flush=True)

    # Gzip-compress JSONL payloads (~244 MB -> ~15 MB) so Modal gRPC call arguments stay tiny & fast!
    sft_gz = gzip.compress(Path(sft_file).read_bytes(), compresslevel=6)
    dpo_gz = gzip.compress(Path(dpo_file).read_bytes(), compresslevel=6) if dpo_file and Path(dpo_file).is_file() else b""
    print(
        f"BAFFLE_FORGE_UPLOAD sft_gz={len(sft_gz) / 1048576:.2f}MB dpo_gz={len(dpo_gz) / 1048576:.2f}MB gpu={gpu}",
        flush=True,
    )

    fn = run_lora_training.with_options(gpu=gpu)
    res = fn.remote(
        base_model=base_model,
        sft_jsonl=sft_gz,
        dpo_jsonl=dpo_gz,
        adapter_name=adapter_name,
        lora_rank=lora_rank,
    )
    print("BAFFLE_FORGE_DONE", json.dumps(res), flush=True)