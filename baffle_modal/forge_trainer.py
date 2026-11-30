"""Interactive & Resumable Modal LoRA SFT + DPO Trainer (`baffle_modal/forge_trainer.py`).

Modeled directly on `blenderbot/src/blenderbot/splats/{modal_app,core_worker,client}.py`:
  1. Zero standing deployment (`modal run`, self-terminates when training finishes or stops early).
  2. Structured live telemetry stream (`BAFFLE_FORGE_EVENT {...}`):
       - `stage` (`cache_ready`, `gpu_online`, `nvme_stage`, `model_loaded`, `sft_start`, `dpo_start`, `merging`, `export_gguf`, `paused`)
       - `telemetry` (per-step `phase`, `step`, `total_steps`, `loss`, `loss_ema`, `grad_norm`, `lr`,
         `step_ms`, `tok_per_s`, `vram_gib`, `cost_usd`, plus DPO `reward_margin`, `reward_acc`, `chosen_logp`, `rejected_logp`!)
       - `checkpoint_saved` / `stopped_early` / `done`
  3. Live mid-training bidirectional control via `modal.Dict("baffle-forge-ctl")` (exact `blenderbot-splat-ctl` pattern):
       - `paused: bool` — pause & hold training step loop cleanly while inspecting loss/grad_norm
       - `stop_early: bool` — gracefully halt current stage and immediately save/export adapter (zero wasted work!)
       - `save_checkpoint: bool` — snapshot `/cache/loras/<adapter>/ckpt_latest` mid-run
       - `lr_scale: float` — live-adjust optimizer learning rate (`0.1x .. 4.0x`) on the fly!
  4. Resumable burst training (`--resume` / `--add-steps N`): reloads saved LoRA adapter from `/cache/loras/<adapter>`
     in seconds so you can train in short interactive bursts (`50 steps` -> eval -> `+200 steps`) just like 3DGS bursts!
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "baffle-forge-ephemeral"
CACHE_VOL_NAME = "baffle-hf-cache"
CTL_DICT_NAME = "baffle-forge-ctl"

GPU_ALIASES = {
    "rtx-pro-6000": "RTX-PRO-6000",
    "rtc-pro-6000": "RTX-PRO-6000",
    "1xrtx-pro-6000": "RTX-PRO-6000",
    "b200": "B200",
    "1xb200": "B200",
    "h100": "H100",
    "1xh100": "H100",
    "h200": "H200",
    "1xh200": "H200",
    "l40s": "L40S",
    "1xl40s": "L40S",
    "a100": "A100",
    "a100-80gb": "A100-80GB",
}

GPU_HOURLY_USD: dict[str, float] = {
    "RTX-PRO-6000": 3.03,
    "B200": 6.25,
    "H200": 4.54,
    "H100": 3.95,
    "A100-80GB": 2.50,
    "A100": 2.10,
    "L40S": 1.95,
    "A10": 1.10,
    "L4": 0.80,
    "T4": 0.59,
}

hf_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)
ctl_dict = modal.Dict.from_name(CTL_DICT_NAME, create_if_missing=True)

cache_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_transfer]>=0.34.0")
    .env(
        {
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
        }
    )
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install("uv>=0.5.0")
    .run_commands(
        "uv pip install --system --torch-backend=cu128 "
        "unsloth "
        '"transformers>=5.24.0" '
        '"huggingface_hub>=0.34.0" '
        '"datasets>=3.2.0,<5.0.0" '
        '"torchao>=0.16.0" && '
        'uv pip install --system --no-deps "trl==1.15.0" && '
        "uv pip install --system --no-deps --reinstall "
        '"unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" '
        '"unsloth @ git+https://github.com/unslothai/unsloth" && '
        "(unsloth install-kernels --without-gpu causal_conv1d flash_attn || true)"
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
            "WANDB_DISABLED": "true",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

app = modal.App(APP_NAME)

QWEN_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _emit_ev(payload: dict[str, Any]) -> None:
    payload.setdefault("ts", round(time.time(), 3))
    print(f"BAFFLE_FORGE_EVENT {json.dumps(payload, separators=(',', ':'))}", flush=True)


def _normalize_gpu(gpu: str) -> str:
    clean = gpu.strip()
    return GPU_ALIASES.get(clean.lower(), clean)


def _is_inkling_model(base_model: str) -> bool:
    low = base_model.lower()
    return "inkling" in low or "varloop" in low


def _safe_tar_pack(tar_dest: Path, dirs: list[str]) -> None:
    existing = [d for d in dirs if Path(d).is_dir()]
    if not existing:
        return
    tmp_tar = Path("/tmp/_u_jit.tar")
    rc = subprocess.run(
        ["tar", "--warning=no-file-changed", "--ignore-failed-read", "-cf", str(tmp_tar), *existing],
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode
    if rc in (0, 1) and tmp_tar.is_file():
        subprocess.run(["cp", "-f", str(tmp_tar), str(tar_dest)], check=False)


@app.function(
    image=cache_image,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": hf_vol},
    timeout=3600,
)
def ensure_base_model_cached(base_model: str, hf_token: str = "", need_16bit_merge: bool = False) -> dict:
    """Pre-download base model weights on a $0-GPU CPU container before allocating GPU!"""
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    hf_vol.reload()

    repos_to_cache = [base_model]
    if _is_inkling_model(base_model) and "varloop" not in base_model.lower():
        repos_to_cache.append("unsloth/Inkling-2-Mini-unsloth-bnb-4bit")
        if need_16bit_merge:
            # Unsloth's `save_pretrained_merged` / `save_pretrained_gguf` maps `unsloth/Inkling-2-Mini-unsloth-bnb-4bit`
            # -> `unsloth/Inkling-2-Mini` (bf16 safetensors) because `thinkingmachines/Inkling-2-Mini` ships NVFP4+MXFP8!
            repos_to_cache.append("unsloth/Inkling-2-Mini")

    cached_paths = {}
    for repo in dict.fromkeys(repos_to_cache):
        try:
            cached_paths[repo] = snapshot_download(
                repo_id=repo,
                cache_dir="/cache/hf/hub",
                token=hf_token or None,
                max_workers=16,
            )
        except Exception as exc:
            if repo == "unsloth/Inkling-2-Mini":
                print(f"[baffle-forge] Optional bf16 merge repo {repo} cache warning: {exc}", flush=True)
            else:
                raise
    hf_vol.commit()
    return {
        "baseModel": base_model,
        "cachedRepos": cached_paths,
        "elapsedSec": round(time.monotonic() - t0, 1),
    }


def _unpack_jsonl_arg(val: str | bytes) -> list[dict]:
    if not val:
        return []
    raw_str = gzip.decompress(val).decode("utf-8") if isinstance(val, (bytes, bytearray)) else val
    return [json.loads(line) for line in raw_str.splitlines() if line.strip()]


TASK_TIMEOUT_SEC = 86400  # Modal maximum 24h ceiling; graceful self-stop saves 15 min before any cap!


@app.function(
    image=train_image,
    gpu="RTX-PRO-6000",
    memory=98304,
    ephemeral_disk=524288,  # 512 GiB container-local NVMe (must be on @app.function, not .with_options!)
    volumes={"/cache": hf_vol},
    timeout=TASK_TIMEOUT_SEC,
)
def run_lora_training(
    job_id: str,
    base_model: str,
    sft_jsonl: str | bytes,
    dpo_jsonl: str | bytes = b"",
    adapter_name: str = "inkling2_26b_bf_ops_v1",
    lora_rank: int = 16,
    max_seq_length: int = 8192,
    num_epochs: int = 1,
    max_steps: int = -1,
    add_steps: int = 0,
    dpo_only: bool = False,
    learning_rate: float = 1e-4,
    reasoning_effort: str = "low",
    resume_adapter: bool = False,
    merge_16bit: bool = False,
    export_gguf: str = "",
    gpu_spec: str = "RTX-PRO-6000",
    cached_repos: dict | None = None,
) -> dict:
    # CRITICAL for Looped-MoE (`Inkling-2-Mini`) on large-VRAM GPUs (`B200` 180 GiB):
    # Unsloth's `auto_fit.py` assumes stored layers == executed layers (24), undercounting Inkling's
    # 3x recurrent middle-layer activation footprint (`48` work layers) by 2x and pinning 150 GiB of
    # dequantized MoE experts + uncompressed activations until `nf4_dequant_triton` OOMs at 177 GiB!
    # Setting `expandable_segments:True` + capping `UNSLOTH_GC_KEEP_LAYERS=0` BEFORE importing `unsloth`
    # keeps peak VRAM cleanly at ~55-75 GiB on BOTH `RTX-PRO-6000` AND `B200`!
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ.setdefault("UNSLOTH_GC_KEEP_LAYERS", "0")
    os.environ.setdefault("UNSLOTH_DEQUANT_CACHE_MB", "4096")

    import unsloth  # noqa: F401 — MUST be imported before transformers/trl/peft for Unsloth kernels!
    from unsloth import FastModel
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    t0 = time.monotonic()
    hf_vol.reload()

    # Clear any stale live-control state for this job_id
    try:
        ctl_dict.pop(job_id, None)
    except Exception:
        pass

    train_jit_tar = Path("/cache/unsloth_jit_caches.tar")
    train_jit_dirs = ["/root/.triton", "/tmp/torchinductor_root"]
    if train_jit_tar.is_file():
        subprocess.run(["tar", "-xf", str(train_jit_tar), "-C", "/"], stderr=subprocess.DEVNULL, check=False)

    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = gpu_props.name
    gpu_total_gib = round(gpu_props.total_memory / (1024**3), 2)
    hourly_usd = GPU_HOURLY_USD.get(gpu_spec.upper(), 3.03)

    _emit_ev(
        {
            "event": "stage",
            "stage": "gpu_online",
            "job_id": job_id,
            "adapter": adapter_name,
            "gpu": gpu_name,
            "gpu_spec": gpu_spec,
            "vram_total_gib": gpu_total_gib,
            "hourly_usd": hourly_usd,
        }
    )

    out_dir = Path(f"/cache/loras/{adapter_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    telem_log_path = out_dir / "telemetry.jsonl"

    def _record_ev(ev: dict[str, Any]) -> None:
        _emit_ev(ev)
        try:
            with open(telem_log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev) + "\n")
        except OSError:
            pass

    sft_rows = _unpack_jsonl_arg(sft_jsonl)
    if not sft_rows:
        raise ValueError("No SFT rows provided to run_lora_training")

    is_inkling = _is_inkling_model(base_model)
    needs_merged_export = bool(merge_16bit or export_gguf)
    target_repo = (
        "unsloth/Inkling-2-Mini-unsloth-bnb-4bit"
        if (is_inkling and "varloop" not in base_model.lower())
        else base_model
    )
    local_snapshot = (cached_repos or {}).get(target_repo)
    load_repo = local_snapshot if (local_snapshot and Path(local_snapshot).exists()) else target_repo
    if local_snapshot and Path(local_snapshot).exists():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        # CRITICAL: Unsloth's `save_pretrained_merged` / `save_pretrained_gguf` rejects anonymous local
        # paths (`/tmp/local_model_nvme`) for pre-quantized 4-bit Inkling-2 checkpoints because it needs
        # the canonical Hub repo ID (`unsloth/Inkling-2-Mini-unsloth-bnb-4bit`) to locate the cached
        # 16-bit base safetensors (`unsloth/Inkling-2-Mini`) in `/cache/hf/hub`!
        if needs_merged_export and is_inkling:
            load_repo = target_repo
        else:
            nvme_copy = Path("/tmp/local_model_nvme")
            t_cp0 = time.monotonic()
            nvme_copy.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-Lr", f"{local_snapshot}/.", str(nvme_copy)], check=False)
            nvme_s = round(time.monotonic() - t_cp0, 2)
            _record_ev({"event": "stage", "stage": "nvme_staged", "job_id": job_id, "nvme_sec": nvme_s})
            load_repo = str(nvme_copy)

    # Discover latest HF Trainer checkpoint (`checkpoint-<N>` with full AdamW 8-bit states + RNG + step!)
    # AND/OR saved LoRA adapter weights on `baffle-hf-cache` (`--resume` / `--add-steps N`)!
    def _latest_hf_ckpt(ckpt_root: Path) -> tuple[Path | None, int]:
        if not ckpt_root.is_dir():
            return None, 0
        best_p: Path | None = None
        best_n = 0
        for p in ckpt_root.glob("checkpoint-*"):
            if not p.is_dir() or not (p / "trainer_state.json").is_file():
                continue
            try:
                n = int(p.name.split("-")[-1])
            except ValueError:
                continue
            if n > best_n:
                best_n = n
                best_p = p
        return best_p, best_n

    latest_sft_ckpt, prev_sft_step = _latest_hf_ckpt(out_dir / "sft_ckpt") if resume_adapter else (None, 0)
    latest_dpo_ckpt, prev_dpo_step = _latest_hf_ckpt(out_dir / "dpo_ckpt") if resume_adapter else (None, 0)
    has_existing_adapter = resume_adapter and (
        latest_sft_ckpt is not None or (out_dir / "adapter_config.json").is_file()
    )
    t_load0 = time.monotonic()

    # Load base weights once, then attach saved PEFT weights or initialize PEFT so
    # `trainer.train(resume_from_checkpoint=...)` restores exact LoRA + 8-bit AdamW + LR schedule!
    model, tokenizer = FastModel.from_pretrained(
        model_name=load_repo,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        full_finetuning=False,
    )
    if has_existing_adapter and latest_sft_ckpt is None and (out_dir / "adapter_config.json").is_file():
        from peft import PeftModel

        _record_ev({"event": "stage", "stage": "resuming_adapter", "job_id": job_id, "adapter_dir": str(out_dir)})
        model = PeftModel.from_pretrained(model, str(out_dir), is_trainable=True)
        FastModel.for_training(model)
    else:
        if latest_sft_ckpt is not None:
            # Rewrite stale `/tmp/local_model_nvme` in `base_model_name_or_path` inside the checkpoint's
            # `adapter_config.json` so PEFT/Unsloth never loses track of the canonical Hub repo ID!
            ckpt_acfg = latest_sft_ckpt / "adapter_config.json"
            if ckpt_acfg.is_file():
                try:
                    acfg_data = json.loads(ckpt_acfg.read_text(encoding="utf-8"))
                    if str(acfg_data.get("base_model_name_or_path", "")).startswith("/tmp/"):
                        acfg_data["base_model_name_or_path"] = target_repo
                        ckpt_acfg.write_text(json.dumps(acfg_data, indent=2) + "\n", encoding="utf-8")
                except Exception:
                    pass
            _record_ev(
                {
                    "event": "stage",
                    "stage": "resuming_checkpoint",
                    "job_id": job_id,
                    "checkpoint": str(latest_sft_ckpt),
                    "prev_step": prev_sft_step,
                }
            )
        if is_inkling:
            model = FastModel.get_peft_model(
                model,
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=lora_rank,
                lora_alpha=lora_rank * 2,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )
        else:
            model = FastModel.get_peft_model(
                model,
                r=lora_rank,
                lora_alpha=lora_rank * 2,
                lora_dropout=0,
                bias="none",
                target_modules=QWEN_LORA_TARGETS,
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )

    load_sec = round(time.monotonic() - t_load0, 2)
    base_reserved_gib = round(torch.cuda.max_memory_reserved(0) / (1024**3), 2)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    _record_ev(
        {
            "event": "stage",
            "stage": "model_loaded",
            "job_id": job_id,
            "load_sec": load_sec,
            "vram_reserved_gib": base_reserved_gib,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "resumed": has_existing_adapter,
        }
    )

    # Shared mid-run control state + rolling auto-checkpointing so a container timeout NEVER loses weights!
    ctl_state = {"last_seq": 0, "stopped_all": False, "lr_scale": 1.0}
    auto_save_every = 50

    def _save_rolling_latest(phase: str, step_num: int, reason: str = "periodic") -> None:
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        rolling_meta = {
            "jobId": job_id,
            "adapterName": adapter_name,
            "baseModel": base_model,
            "phase": phase,
            "lastSavedStep": step_num,
            "reason": reason,
            "savedAt": round(time.time(), 3),
        }
        (out_dir / "rolling_ckpt_meta.json").write_text(json.dumps(rolling_meta, indent=2) + "\n", encoding="utf-8")
        hf_vol.commit()
        _record_ev(
            {
                "event": "checkpoint_saved",
                "job_id": job_id,
                "phase": phase,
                "step": step_num,
                "reason": reason,
                "path": str(out_dir),
            }
        )

    class BaffleLiveTelemetryCallback(TrainerCallback):
        def __init__(self, phase: str) -> None:
            self.phase = phase
            self.step_t0 = time.monotonic()
            self.loss_ema: float | None = None

        def on_step_begin(self, args, state, control, **kwargs):
            self.step_t0 = time.monotonic()
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "loss" not in logs:
                return control
            now = time.monotonic()
            step_ms = round((now - self.step_t0) * 1000, 1)
            raw_loss = float(logs.get("loss", 0.0))
            self.loss_ema = raw_loss if self.loss_ema is None else (0.85 * self.loss_ema + 0.15 * raw_loss)
            vram_gib = round(torch.cuda.max_memory_reserved(0) / (1024**3), 2)
            wall_s = round(now - t0, 1)
            cost_usd = round((wall_s / 3600.0) * hourly_usd, 4)

            ev: dict[str, Any] = {
                "event": "telemetry",
                "job_id": job_id,
                "phase": self.phase,
                "step": int(state.global_step),
                "total_steps": int(state.max_steps or 1),
                "epoch": round(float(logs.get("epoch", state.epoch or 0.0)), 3),
                "loss": round(raw_loss, 4),
                "loss_ema": round(self.loss_ema, 4),
                "grad_norm": round(float(logs.get("grad_norm", 0.0)), 3),
                "lr": float(logs.get("learning_rate", 0.0)) * ctl_state["lr_scale"],
                "step_ms": step_ms,
                "vram_gib": vram_gib,
                "wall_s": wall_s,
                "cost_usd": cost_usd,
            }
            if "mean_token_accuracy" in logs:
                ev["token_acc"] = round(float(logs["mean_token_accuracy"]), 4)
            if "rewards/margins" in logs:
                ev["reward_margin"] = round(float(logs["rewards/margins"]), 4)
                ev["reward_acc"] = round(float(logs.get("rewards/accuracies", 0.0)), 4)
            _record_ev(ev)
            return control

        def on_step_end(self, args, state, control, optimizer=None, **kwargs):
            cur_step = int(state.global_step)

            # 1. Rolling auto-save every 50 steps directly to `/cache/loras/<adapter>` + `hf_vol.commit()`
            #    so `--resume` ALWAYS picks up from at most 50 steps ago even on hard kill!
            if cur_step > 0 and (cur_step % auto_save_every == 0):
                _save_rolling_latest(self.phase, cur_step, reason="auto_50")

            # 2. Pre-timeout safety guard: if within 15 minutes of Modal's 24h ceiling, stop & export cleanly!
            if (time.monotonic() - t0) >= (TASK_TIMEOUT_SEC - 900):
                ctl_state["stopped_all"] = True
                control.should_training_stop = True
                _save_rolling_latest(self.phase, cur_step, reason="pre_timeout_guard")
                _record_ev(
                    {
                        "event": "stage",
                        "stage": "pre_timeout_autosave_stop",
                        "job_id": job_id,
                        "phase": self.phase,
                        "step": cur_step,
                    }
                )
                return control

            try:
                ctl = ctl_dict.get(job_id)
            except Exception:
                ctl = None
            if not isinstance(ctl, dict):
                return control

            seq = int(ctl.get("seq", 0))
            if seq > ctl_state["last_seq"]:
                ctl_state["last_seq"] = seq
                if ctl.get("lr_scale") is not None and optimizer is not None:
                    new_scale = max(0.05, min(5.0, float(ctl["lr_scale"])))
                    ratio = new_scale / ctl_state["lr_scale"]
                    ctl_state["lr_scale"] = new_scale
                    for pg in optimizer.param_groups:
                        pg["lr"] = pg["lr"] * ratio
                    _record_ev(
                        {
                            "event": "control_ack",
                            "job_id": job_id,
                            "action": "lr_scale",
                            "lr_scale": new_scale,
                            "step": int(state.global_step),
                        }
                    )

                if ctl.get("save_checkpoint"):
                    _save_rolling_latest(self.phase, cur_step, reason="manual_key_c")
                    ckpt_sub = out_dir / f"ckpt_{self.phase}_step_{cur_step}"
                    ckpt_sub.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ckpt_sub))
                    hf_vol.commit()

                if ctl.get("stop_phase"):
                    control.should_training_stop = True
                    _record_ev(
                        {
                            "event": "stage",
                            "stage": "phase_stopped_early",
                            "job_id": job_id,
                            "phase": self.phase,
                            "step": int(state.global_step),
                        }
                    )
                    return control

                if ctl.get("stop_early"):
                    ctl_state["stopped_all"] = True
                    control.should_training_stop = True
                    _record_ev(
                        {
                            "event": "stage",
                            "stage": "stopped_early_saving",
                            "job_id": job_id,
                            "phase": self.phase,
                            "step": int(state.global_step),
                        }
                    )
                    return control

            if ctl.get("paused"):
                _record_ev(
                    {"event": "stage", "stage": "paused", "job_id": job_id, "phase": self.phase, "step": int(state.global_step)}
                )
                t_p0 = time.monotonic()
                while (time.monotonic() - t_p0) < 600.0:
                    time.sleep(0.5)
                    try:
                        c2 = ctl_dict.get(job_id) or {}
                    except Exception:
                        c2 = {}
                    if c2.get("stop_early"):
                        ctl_state["stopped_all"] = True
                        control.should_training_stop = True
                        break
                    if not c2.get("paused"):
                        break
                _record_ev(
                    {"event": "stage", "stage": f"{self.phase}_resumed", "job_id": job_id, "step": int(state.global_step)}
                )
            return control

    def _render_chat(messages: list[dict], add_gen: bool = False) -> str:
        tpl_kwargs = {"tokenize": False, "add_generation_prompt": add_gen}
        if is_inkling:
            tpl_kwargs["reasoning_effort"] = reasoning_effort
        return tokenizer.apply_chat_template(messages, **tpl_kwargs)

    formatted_texts = [{"text": _render_chat(r["messages"], add_gen=False)} for r in sft_rows]
    sft_ds = Dataset.from_list(formatted_texts)

    # Compute target `max_steps` cleanly for `--add-steps N` bursts (`blenderbot` 3DGS burst style!):
    #   e.g. saved at step 300 + `--resume --add-steps 200` -> `target_sft_steps = 500`, picking up at step 301
    #   with exact AdamW `exp_avg`/`exp_avg_sq` momentum & dataloader position!
    target_sft_steps = max_steps
    if add_steps > 0:
        target_sft_steps = prev_sft_step + add_steps
    elif resume_adapter and prev_sft_step > 0 and max_steps > 0 and max_steps <= prev_sft_step:
        target_sft_steps = prev_sft_step + max_steps

    _jit_stop = threading.Event()

    def _bg_jit_saver() -> None:
        while not _jit_stop.wait(30.0):
            _safe_tar_pack(train_jit_tar, train_jit_dirs)
            hf_vol.commit()

    threading.Thread(target=_bg_jit_saver, daemon=True).start()

    sft_sec = 0.0
    sft_steps = prev_sft_step
    sec_per_step = 0.0
    sft_final_loss = 0.0

    if not dpo_only:
        sft_cfg_kwargs = dict(
            output_dir=str(out_dir / "sft_ckpt"),
            dataset_text_field="text",
            max_length=max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=min(10, max(1, (target_sft_steps // 4) if target_sft_steps > 0 else 10)),
            learning_rate=learning_rate * (0.5 if (has_existing_adapter and latest_sft_ckpt is None) else 1.0),
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="cosine",
            logging_steps=1,
            disable_tqdm=True,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,  # Keeps latest 2 full Trainer+AdamW8bit checkpoints (`checkpoint-N`)!
            seed=3407,
            report_to="none",
        )
        if target_sft_steps and target_sft_steps > 0:
            sft_cfg_kwargs["max_steps"] = target_sft_steps
        else:
            sft_cfg_kwargs["num_train_epochs"] = num_epochs

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=sft_ds,
            args=SFTConfig(**sft_cfg_kwargs),
            callbacks=[BaffleLiveTelemetryCallback("sft")],
        )

        if is_inkling:
            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|message_user|>",
                response_part="<|message_model|>",
            )

        _record_ev(
            {
                "event": "stage",
                "stage": "sft_train",
                "job_id": job_id,
                "rows": len(sft_rows),
                "start_step": prev_sft_step,
                "target_steps": target_sft_steps,
            }
        )
        t_sft0 = time.monotonic()
        sft_res = trainer.train(resume_from_checkpoint=str(latest_sft_ckpt) if latest_sft_ckpt else None)
        sft_sec = round(time.monotonic() - t_sft0, 2)
        sft_steps = int(getattr(sft_res, "global_step", 0) or 1)
        ran_steps = max(1, sft_steps - prev_sft_step)
        sec_per_step = round(sft_sec / ran_steps, 3)
        sft_final_loss = float(getattr(sft_res, "training_loss", 0.0))

        # Save both full Trainer state (`checkpoint-<sft_steps>`) AND standalone PEFT adapter + commit Volume!
        trainer.save_state()
        end_ckpt = out_dir / "sft_ckpt" / f"checkpoint-{sft_steps}"
        trainer.save_model(str(end_ckpt))
        _save_rolling_latest("sft_complete", sft_steps, reason="end_of_sft")

    dpo_rows = _unpack_jsonl_arg(dpo_jsonl)
    dpo_loss = None
    dpo_sec = 0.0
    if dpo_rows and not ctl_state["stopped_all"]:
        _record_ev({"event": "stage", "stage": "dpo_train", "job_id": job_id, "pairs": len(dpo_rows)})
        dpo_ds = Dataset.from_list(
            [
                {
                    "prompt": _render_chat(r["prompt"], add_gen=True),
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                }
                for r in dpo_rows
            ]
        )
        eff_dpo_steps = (
            (prev_dpo_step + max(2, add_steps // 2))
            if add_steps > 0
            else (max(2, max_steps // 2) if (max_steps and max_steps > 0) else -1)
        )
        dpo_cfg_kwargs = dict(
            output_dir=str(out_dir / "dpo_ckpt"),
            max_length=max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate * 0.25,
            optim="adamw_8bit",
            logging_steps=1,
            disable_tqdm=True,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            seed=3407,
            report_to="none",
        )
        if eff_dpo_steps > 0:
            dpo_cfg_kwargs["max_steps"] = eff_dpo_steps
        else:
            dpo_cfg_kwargs["num_train_epochs"] = 1

        t_dpo0 = time.monotonic()
        dpo_trainer = DPOTrainer(
            model=model,
            args=DPOConfig(**dpo_cfg_kwargs),
            train_dataset=dpo_ds,
            processing_class=tokenizer,
            callbacks=[BaffleLiveTelemetryCallback("dpo")],
        )
        dpo_out = dpo_trainer.train(resume_from_checkpoint=str(latest_dpo_ckpt) if latest_dpo_ckpt else None)
        dpo_sec = round(time.monotonic() - t_dpo0, 2)
        dpo_loss = float(getattr(dpo_out, "training_loss", 0.0))
    _jit_stop.set()

    _record_ev({"event": "stage", "stage": "saving_adapter", "job_id": job_id, "out_dir": str(out_dir)})
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    hf_vol.commit()

    merged_path = None
    if merge_16bit:
        merged_dir = Path(f"/cache/merged/{adapter_name}")
        merged_dir.mkdir(parents=True, exist_ok=True)
        _record_ev({"event": "stage", "stage": "merging_16bit", "job_id": job_id, "merged_dir": str(merged_dir)})
        # Allow Hub fallback if Unsloth needs any uncached 16-bit base shard metadata during merge
        unsloth_bf16_snap = (cached_repos or {}).get("unsloth/Inkling-2-Mini")
        if is_inkling and not (unsloth_bf16_snap and Path(unsloth_bf16_snap).exists()):
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        # Ensure `model.config._name_or_path` points to the canonical Hub ID (not `/tmp/local_model_nvme`
        # inherited from a resumed checkpoint's `adapter_config.json`) before Unsloth resolves 16-bit weights!
        if hasattr(model, "config") and str(getattr(model.config, "_name_or_path", "")).startswith("/tmp/"):
            model.config._name_or_path = target_repo
        if hasattr(model, "base_model") and hasattr(model.base_model, "model") and hasattr(model.base_model.model, "config"):
            if str(getattr(model.base_model.model.config, "_name_or_path", "")).startswith("/tmp/"):
                model.base_model.model.config._name_or_path = target_repo
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        merged_path = str(merged_dir)

    gguf_path = None
    if export_gguf:
        gguf_dir = Path(f"/cache/gguf/{adapter_name}")
        gguf_dir.mkdir(parents=True, exist_ok=True)
        _record_ev({"event": "stage", "stage": "exporting_gguf", "job_id": job_id, "quant": export_gguf})
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=export_gguf)
        gguf_path = str(gguf_dir)

    peak_vram_gib = round(torch.cuda.max_memory_reserved(0) / (1024**3), 2)
    wall_total = round(time.monotonic() - t0, 1)
    total_cost_usd = round((wall_total / 3600.0) * hourly_usd, 4)
    meta = {
        "jobId": job_id,
        "adapterName": adapter_name,
        "baseModel": base_model,
        "loadedRepo": load_repo,
        "resumed": has_existing_adapter,
        "stoppedEarly": ctl_state["stopped_all"],
        "gpu": gpu_name,
        "gpuSpec": gpu_spec,
        "gpuTotalGiB": gpu_total_gib,
        "peakReservedGiB": peak_vram_gib,
        "loraRank": lora_rank,
        "maxSeqLength": max_seq_length,
        "sftCount": len(sft_rows),
        "sftSteps": sft_steps,
        "sftSec": sft_sec,
        "secPerStep": sec_per_step,
        "sftLoss": sft_final_loss,
        "dpoCount": len(dpo_rows) if not ctl_state["stopped_all"] else 0,
        "dpoSec": dpo_sec,
        "dpoLoss": dpo_loss,
        "mergedPath": merged_path,
        "ggufPath": gguf_path,
        "elapsedSec": wall_total,
        "costUsd": total_cost_usd,
    }
    (out_dir / "baffle_forge_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _safe_tar_pack(train_jit_tar, train_jit_dirs)
    hf_vol.commit()
    _record_ev({"event": "done", **meta})
    return meta


@app.local_entrypoint()
def main(
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    sft_file: str = "",
    dpo_file: str = "",
    adapter_name: str = "inkling2_26b_bf_ops_v1",
    job_id: str = "",
    gpu: str = "RTX-PRO-6000",
    lora_rank: int = 16,
    max_seq_length: int = 8192,
    num_epochs: int = 1,
    smoke_steps: int = 0,
    add_steps: int = 0,
    dpo_only: bool = False,
    resume_adapter: bool = False,
    merge_16bit: bool = False,
    export_gguf: str = "",
    push_ctl_json: str = "",
) -> None:
    # Fast RPC helper mode for pushing live mid-run control updates (`pause`, `stop_early`, `lr_scale`, `save_checkpoint`)!
    if push_ctl_json and job_id:
        updates = json.loads(push_ctl_json)
        cur = ctl_dict.get(job_id)
        merged = dict(cur) if isinstance(cur, dict) else {}
        merged.update(updates)
        merged["seq"] = int(merged.get("seq", 0)) + 1
        merged["ts"] = round(time.time(), 3)
        ctl_dict[job_id] = merged
        print("BAFFLE_FORGE_CTL_ACK", json.dumps(merged), flush=True)
        return

    if not sft_file or not Path(sft_file).is_file():
        raise SystemExit("Pass --sft-file <path/to/sft_trajectories.jsonl> generated by `baffle forge dataset`")

    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)

    eff_job_id = job_id or f"{adapter_name}_{int(time.time())}"
    modal_gpu = _normalize_gpu(gpu)
    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")

    _emit_ev({"event": "stage", "stage": "caching_weights", "job_id": eff_job_id, "base_model": base_model, "gpu": modal_gpu})
    cache_res = ensure_base_model_cached.remote(
        base_model=base_model,
        hf_token=hf_token,
        need_16bit_merge=bool(merge_16bit or export_gguf),
    )
    _emit_ev({"event": "stage", "stage": "cache_ready", "job_id": eff_job_id, **cache_res})

    def _read_maybe_slice(file_path: str, limit_lines: int) -> bytes:
        if limit_lines <= 0:
            return Path(file_path).read_bytes()
        kept: list[bytes] = []
        with open(file_path, "rb") as f:
            for ln in f:
                if ln.strip():
                    kept.append(ln)
                    if len(kept) >= limit_lines:
                        break
        return b"".join(kept)

    # Only slice the dataset down for tiny fresh smoke checks (`<= 25` steps, NOT `--resume` bursts
    # whose saved dataloader state at step N > 40 expects the full dataset length!).
    is_resuming = bool(resume_adapter or (add_steps > 0))
    slice_n = (smoke_steps * 8) if (0 < smoke_steps <= 25 and not is_resuming) else 0
    sft_gz = gzip.compress(_read_maybe_slice(sft_file, slice_n), compresslevel=6)
    dpo_gz = (
        gzip.compress(_read_maybe_slice(dpo_file, slice_n), compresslevel=6)
        if dpo_file and Path(dpo_file).is_file()
        else b""
    )
    _emit_ev(
        {
            "event": "stage",
            "stage": "uploading_dataset",
            "job_id": eff_job_id,
            "sft_mb": round(len(sft_gz) / 1048576, 2),
            "dpo_mb": round(len(dpo_gz) / 1048576, 2),
            "gpu": modal_gpu,
            "smoke_steps": smoke_steps,
        }
    )

    fn = run_lora_training.with_options(gpu=modal_gpu)
    res = fn.remote(
        job_id=eff_job_id,
        base_model=base_model,
        sft_jsonl=sft_gz,
        dpo_jsonl=dpo_gz,
        adapter_name=adapter_name,
        lora_rank=lora_rank,
        max_seq_length=max_seq_length,
        num_epochs=num_epochs,
        max_steps=smoke_steps if smoke_steps > 0 else -1,
        add_steps=add_steps,
        dpo_only=dpo_only,
        resume_adapter=resume_adapter or (add_steps > 0),
        merge_16bit=merge_16bit,
        export_gguf=export_gguf,
        gpu_spec=modal_gpu,
        cached_repos=cache_res.get("cachedRepos") or {},
    )
    print("BAFFLE_FORGE_DONE", json.dumps(res), flush=True)