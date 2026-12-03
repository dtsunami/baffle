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
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import modal

from baffle_modal.forge_probe import run_probe
from baffle_modal.model_specs import (
    SOVEREIGN_CHATML_TEMPLATE,
    detect_response_delimiters,
    get_model_family_spec,
    resolve_model_repo,
)

APP_NAME = "baffle-forge-ephemeral"
CACHE_VOL_NAME = "baffle-hf-cache"
CTL_DICT_NAME = "baffle-forge-ctl"

GPU_ALIASES = {
    "rtx-pro-6000": "RTX-PRO-6000",
    "rtc-pro-6000": "RTX-PRO-6000",
    "1xrtx-pro-6000": "RTX-PRO-6000",
    "b200": "B200",
    "1xb200": "B200",
    "2xb200": "B200:2",
    "4xb200": "B200:4",
    "h100": "H100",
    "1xh100": "H100",
    "2xh100": "H100:2",
    "h200": "H200",
    "1xh200": "H200",
    "2xh200": "H200:2",
    "l40s": "L40S",
    "1xl40s": "L40S",
    "a100": "A100",
    "a100-80gb": "A100-80GB",
}

GPU_HOURLY_USD: dict[str, float] = {
    "RTX-PRO-6000": 3.03,
    "B200": 6.25,
    "B200:2": 12.50,
    "B200:4": 25.00,
    "H200": 4.54,
    "H200:2": 9.08,
    "H100": 3.95,
    "H100:2": 7.90,
    "A100-80GB": 2.50,
    "A100": 2.10,
    "L40S": 1.95,
    "A10": 1.10,
    "L4": 0.80,
    "T4": 0.59,
}

hf_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)
ctl_dict = modal.Dict.from_name(CTL_DICT_NAME, create_if_missing=True)

# CRITICAL (`modal >= 1.0`): `modal run baffle_modal/forge_trainer.py` only mounts `forge_trainer.py`
# unless `.add_local_python_source("baffle_modal")` is attached (with `copy=False` default, Modal mounts
# `baffle_modal/` at container startup with ZERO Docker image layer rebuild!).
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
    .add_local_python_source("baffle_modal")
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
    # Append fast Gated DeltaNet (`Qwen3.8-27B` / `BAAI/AREX-2`) `flash-linear-attention` (`fla`)
    # Triton layer ON TOP of the cached Unsloth image so prior image layers stay 100% cache-hit!
    .run_commands('uv pip install --system --no-deps "flash-linear-attention>=0.4.0"')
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
    .add_local_python_source("baffle_modal")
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
    timeout=7200,
)
def ensure_base_model_cached(base_model: str, hf_token: str = "", need_16bit_merge: bool = False) -> dict:
    """Pre-download base model weights on a $0-GPU CPU container before allocating GPU!"""
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    hf_vol.reload()

    # Keep workers <= CPU count (4) so multi-stream Rust Xet / Volume FUSE writes on 130 GB
    # checkpoints (e.g. Ripple-65B) never starve the Modal container heartbeat thread!
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    auth_mode = "authenticated (HF_TOKEN)" if hf_token else "unauthenticated (no HF_TOKEN found)"

    base_model = resolve_model_repo(base_model)
    spec = get_model_family_spec(base_model)
    repos_to_cache = [base_model]
    if spec.unsloth_4bit_hub_override:
        repos_to_cache.append(spec.unsloth_4bit_hub_override)
    if need_16bit_merge and spec.unsloth_16bit_merge_repo:
        # Unsloth's `save_pretrained_merged` / `save_pretrained_gguf` maps `unsloth/Inkling-2-Mini-unsloth-bnb-4bit`
        # -> `unsloth/Inkling-2-Mini` (bf16 safetensors) because `thinkingmachines/Inkling-2-Mini` ships NVFP4+MXFP8!
        repos_to_cache.append(spec.unsloth_16bit_merge_repo)

    cached_paths = {}
    for repo in dict.fromkeys(repos_to_cache):
        print(f"[baffle-forge] Caching '{repo}' on CPU node ({auth_mode})...", flush=True)
        try:
            cached_paths[repo] = snapshot_download(
                repo_id=repo,
                cache_dir="/cache/hf/hub",
                token=hf_token or None,
                max_workers=4,
            )
        except Exception as exc:
            if repo == "unsloth/Inkling-2-Mini":
                print(f"[baffle-forge] Optional bf16 merge repo {repo} cache warning: {exc}", flush=True)
            else:
                raise
    os.environ.pop("HF_TOKEN", None)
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
    # Split strictly on `\n` (NOT `.splitlines()`), since valid JSON strings may contain U+2028 / U+2029 / U+0085!
    return [json.loads(line) for line in raw_str.split("\n") if line.strip()]


def _parse_tag_csv(raw: str) -> list[str]:
    return [t.strip().lower() for t in (raw or "").split(",") if t.strip()]


def _row_matches_tag_filter(row: dict[str, Any], include_tags: list[str], exclude_tags: list[str]) -> bool:
    if not include_tags and not exclude_tags:
        return True
    row_tags = {str(t).strip().lower() for t in (row.get("tags") or []) if t}
    repo = str(row.get("repo") or row.get("source") or "").lower()
    if repo and "/" in repo:
        row_tags.add(f"src:{repo.rsplit('/', 1)[-1]}")
    if row.get("harness"):
        row_tags.add(f"harness:{str(row['harness']).lower()}")
    if row.get("dialect"):
        row_tags.add(f"dialect:{str(row['dialect']).lower()}")

    def _hit(tok: str) -> bool:
        if tok in row_tags:
            return True
        # Allow prefix/substring shorthand like `toucan` matching `src:toucan-1.5m` or `domain:crm`
        return any(rt == tok or rt.endswith(f":{tok}") or tok in rt for rt in row_tags)

    if exclude_tags and any(_hit(ex) for ex in exclude_tags):
        return False
    if include_tags and not any(_hit(inc) for inc in include_tags):
        return False
    return True


def _filter_rows_by_tags(rows: list[dict[str, Any]], include_csv: str, exclude_csv: str) -> tuple[list[dict[str, Any]], int]:
    inc = _parse_tag_csv(include_csv)
    exc = _parse_tag_csv(exclude_csv)
    if not inc and not exc:
        return rows, 0
    kept = [r for r in rows if _row_matches_tag_filter(r, inc, exc)]
    return kept, len(rows) - len(kept)


_INLINE_COT_SPAN_RE = re.compile(r"(?:<think>([\s\S]*?)</think>|<ctrl1>([\s\S]*?)<ctrl2>)\s*", re.IGNORECASE)


def _split_inline_cot(text: str) -> tuple[str, str]:
    extracted: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        body = (m.group(1) or m.group(2) or "").strip()
        if body:
            extracted.append(body)
        return ""

    cleaned = _INLINE_COT_SPAN_RE.sub(_sub, str(text or "")).strip()
    return cleaned, "\n".join(extracted).strip()


def _apply_cot_mode_to_messages(messages: list[dict[str, Any]], cot_mode: str = "strip") -> list[dict[str, str]]:
    """Project stored `reasoning_content` / inline `<think>` according to train-time `cot_mode` (`strip` | `keep`).

    - `strip` (default): strips any `<think>...</think>` / `<ctrl1>...<ctrl2>` from assistant `content` and
      drops `reasoning_content` so training supervises 100% direct answers/ops with zero CoT token overhead.
    - `keep`: strips historical CoT on earlier turns (`clear_thinking` KV hygiene) and wraps the final
      assistant turn's `reasoning_content` (or inline `<think>`) as `<think>\\n...\\n</think>\\n<body>`.
    """
    mode = str(cot_mode or "strip").strip().lower()
    last_asst_idx = -1
    for i, m in enumerate(messages or []):
        if isinstance(m, dict) and m.get("role") == "assistant":
            last_asst_idx = i

    out: list[dict[str, str]] = []
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        raw_content = str(m.get("content") or "")
        if role != "assistant":
            out.append({"role": role, "content": raw_content})
            continue

        clean_body, inline_cot = _split_inline_cot(raw_content)
        stored_cot = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
        cot_text = stored_cot or inline_cot

        if mode == "keep" and i == last_asst_idx and cot_text:
            final_content = f"<think>\n{cot_text}\n</think>\n{clean_body}" if clean_body else f"<think>\n{cot_text}\n</think>"
        else:
            final_content = clean_body or raw_content.strip()
        out.append({"role": "assistant", "content": final_content})
    return out


def _apply_cot_mode_to_dpo_row(row: dict[str, Any], cot_mode: str = "strip") -> tuple[list[dict[str, str]], str, str]:
    mode = str(cot_mode or "strip").strip().lower()
    prompt_msgs = _apply_cot_mode_to_messages(row.get("prompt") or [], "strip")
    raw_chosen = str(row.get("chosen") or "")
    clean_chosen, inline_cot = _split_inline_cot(raw_chosen)
    chosen_cot = str(row.get("chosenReasoning") or "").strip() or inline_cot
    if mode == "keep" and chosen_cot:
        chosen_out = f"<think>\n{chosen_cot}\n</think>\n{clean_chosen}"
    else:
        chosen_out = clean_chosen or raw_chosen
    return prompt_msgs, chosen_out, str(row.get("rejected") or "")


def _enable_activation_checkpointing_any_arch(
    model: Any,
    use_reentrant: bool = False,
) -> dict[str, Any]:
    """Enable activation checkpointing even when custom `trust_remote_code` models (e.g. `RicursiveForCausalLM`,
    written for `transformers <= 4.46`) lack `GradientCheckpointingLayer` / `gradient_checkpointing` booleans
    required by `transformers >= 5.x` (`modeling_utils._set_gradient_checkpointing`), AND backfill `GenerationMixin`!
    """
    import functools
    import torch
    import torch.utils.checkpoint as _torch_ckpt
    from transformers.generation import GenerationMixin

    report: dict[str, Any] = {"patchedGenerationMixin": False, "mode": "native", "wrappedLayers": 0}

    # 1. Backfill `GenerationMixin` on `model.__class__` when `transformers >= 5.x` dropped it from `PreTrainedModel`
    for cls_owner in (model, getattr(model, "base_model", None)):
        if cls_owner is None:
            continue
        mcls = cls_owner.__class__
        if hasattr(cls_owner, "prepare_inputs_for_generation") and not issubclass(mcls, GenerationMixin):
            try:
                mcls.__bases__ = (*mcls.__bases__, GenerationMixin)
                report["patchedGenerationMixin"] = True
            except TypeError:
                pass

    # 2. Ensure `use_cache = False` during training so KV states aren't retained across checkpointed blocks
    for cfg_holder in (model, getattr(model, "model", None), getattr(model, "base_model", None)):
        cfg = getattr(cfg_holder, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False

    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:
            in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
            if in_emb is not None:
                in_emb.register_forward_hook(lambda _m, _i, out: out.requires_grad_(True))

    # 3. Try native HF `gradient_checkpointing_enable` first
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        return report
    except ValueError:
        pass

    # 4. Architecture-agnostic PyTorch module-hook wrapper across each decoder block (`model.layers` / `layers`)!
    #    Checkpoints `layer(*args, **kwargs)` cleanly regardless of custom value-residual or SWA/NoPE kwargs!
    layer_list = None
    for cand in (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(model, "layers", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "layers", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "model", None)
        and getattr(model.base_model.model.model, "layers", None),
    ):
        if isinstance(cand, torch.nn.ModuleList) and len(cand) > 0:
            layer_list = cand
            break
    if layer_list is None:
        best_ml: torch.nn.ModuleList | None = None
        for _, sub in model.named_modules():
            if isinstance(sub, torch.nn.ModuleList) and len(sub) >= 8:
                if best_ml is None or len(sub) > len(best_ml):
                    best_ml = sub
        layer_list = best_ml

    wrapped = 0
    if layer_list is not None:
        for blk in layer_list:
            blk.gradient_checkpointing = True
            if getattr(blk, "_baffle_ckpt_wrapped", False):
                wrapped += 1
                continue
            orig_fwd = blk.forward

            def _make_ckpt_fwd(_fn):
                @functools.wraps(_fn)
                def _ckpt_fwd(*args, **kwargs):
                    if torch.is_grad_enabled() and getattr(blk, "training", True):
                        return _torch_ckpt.checkpoint(
                            lambda *a: _fn(*a, **kwargs),
                            *args,
                            use_reentrant=use_reentrant,
                        )
                    return _fn(*args, **kwargs)

                return _ckpt_fwd

            blk.forward = _make_ckpt_fwd(orig_fwd)
            blk._baffle_ckpt_wrapped = True
            wrapped += 1

    for owner in (model, getattr(model, "model", None)):
        if owner is not None:
            owner.gradient_checkpointing = True
            owner.supports_gradient_checkpointing = True
            owner._gradient_checkpointing_func = functools.partial(_torch_ckpt.checkpoint, use_reentrant=use_reentrant)

    # Neutralize `model.gradient_checkpointing_enable` / `activation_checkpointing_enable` so downstream `SFTTrainer`
    # or `DPOTrainer` calls don't re-trigger `modeling_utils._set_gradient_checkpointing` ValueError!
    def _noop_gc_enable(*_a, **_kw):
        return None

    for owner in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if owner is not None:
            owner.gradient_checkpointing_enable = _noop_gc_enable
            if hasattr(owner, "activation_checkpointing_enable"):
                owner.activation_checkpointing_enable = _noop_gc_enable

    report["mode"] = "layer_checkpoint_wrapper"
    report["wrappedLayers"] = wrapped
    return report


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
    merge_only: bool = False,
    sft_only_backup: bool = False,
    from_adapter: str = "",
    merged_name: str = "",
    learning_rate: float = 1e-4,
    dpo_beta: float = 0.25,
    dpo_lr: float = 5e-6,
    dpo_max_margin: float = 4.0,
    no_hesitant_dpo: bool = False,
    reasoning_effort: str = "low",
    load_in_4bit_mode: str = "auto",  # 'auto' | 'true' | 'false'
    inspect_only: bool = False,
    resume_adapter: bool = False,
    merge_16bit: bool = False,
    export_gguf: str = "",
    push_to_hub: str = "",
    hf_token: str = "",
    gpu_spec: str = "RTX-PRO-6000",
    cached_repos: dict | None = None,
    probe_every: int = 0,
    probe_prompts: int = 4,
    probe_max_tokens: int = 256,
    include_tags: str = "",
    exclude_tags: str = "",
    cot_mode: str = "strip",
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

    # Support branching a new adapter (`--adapter inkling2_26b_bf_ops_v2 --from-adapter inkling2_26b_bf_ops_v1`!)
    # Directly seeds `out_dir` from `src_adapter_dir/sft_final_backup` (clean 712-step pre-DPO SFT!) so you can
    # re-run calibrated DPO (`v2`) in 2 minutes without re-running SFT AND without touching `v1`!
    if from_adapter and from_adapter.strip() and from_adapter.strip() != adapter_name:
        import shutil as _sh_seed

        src_root = Path(f"/cache/loras/{from_adapter.strip()}")
        src_sft_bak = src_root / "sft_final_backup"
        seed_dir = (
            src_sft_bak
            if (src_sft_bak / "adapter_config.json").is_file() and (src_sft_bak / "adapter_model.safetensors").is_file()
            else src_root
        )
        if not (seed_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"--from-adapter source not found on Volume: {seed_dir}")
        _sh_seed.rmtree(out_dir / "dpo_ckpt", ignore_errors=True)
        for fn in ("adapter_config.json", "adapter_model.safetensors", "baffle_forge_meta.json"):
            if (seed_dir / fn).is_file():
                _sh_seed.copy2(seed_dir / fn, out_dir / fn)
        for tok_fn in ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.jinja"):
            if (src_root / tok_fn).is_file():
                _sh_seed.copy2(src_root / tok_fn, out_dir / tok_fn)
        v2_bak = out_dir / "sft_final_backup"
        v2_bak.mkdir(parents=True, exist_ok=True)
        for fn in ("adapter_config.json", "adapter_model.safetensors", "baffle_forge_meta.json"):
            if (seed_dir / fn).is_file():
                _sh_seed.copy2(seed_dir / fn, v2_bak / fn)
        resume_adapter = True
        _record_ev(
            {
                "event": "stage",
                "stage": "seeded_from_sft_backup",
                "job_id": job_id,
                "from_adapter": from_adapter.strip(),
                "seed_source": str(seed_dir),
                "target_adapter": adapter_name,
            }
        )

    base_model = resolve_model_repo(base_model)
    family_spec = get_model_family_spec(base_model)
    is_inkling = _is_inkling_model(base_model)

    if merge_only:
        resume_adapter = True
        merge_16bit = True
    sft_rows = _unpack_jsonl_arg(sft_jsonl) if not (merge_only or dpo_only or inspect_only) else []
    if sft_rows and (include_tags or exclude_tags):
        sft_rows, dropped_sft_tags = _filter_rows_by_tags(sft_rows, include_tags, exclude_tags)
        _record_ev(
            {
                "event": "stage",
                "stage": "filtered_sft_tags",
                "job_id": job_id,
                "kept": len(sft_rows),
                "dropped": dropped_sft_tags,
                "include_tags": include_tags,
                "exclude_tags": exclude_tags,
            }
        )
    if not sft_rows and not (merge_only or dpo_only or inspect_only):
        raise ValueError("No SFT rows survived tag filtering (or empty SFT input) in run_lora_training")

    # Resolve 4-bit QLoRA vs native 16-bit BF16 LoRA (`load_in_4bit`):
    #   - `Inkling-2-Mini` uses `unsloth/Inkling-2-Mini-unsloth-bnb-4bit` (`load_in_4bit=True`).
    #   - `BAAI/AREX-2` / `Qwen/Qwen3.8-27B` (~54.4 GiB BF16) defaults to `load_in_4bit=False` on >= 88 GiB GPUs
    #     (`RTX-PRO-6000` 96 GiB, `H200` 141 GiB, `B200` 180 GiB) for lossless Gated DeltaNet gate precision +
    #     direct `--enable-lora` / 16-bit merge, while auto-falling back to 4-bit QLoRA on <= 80 GiB GPUs!
    mode_clean = str(load_in_4bit_mode or "auto").strip().lower()
    if mode_clean in ("true", "1", "4bit", "qlora", "yes"):
        use_4bit = True
    elif mode_clean in ("false", "0", "16bit", "bf16", "no"):
        use_4bit = False
    else:
        use_4bit = bool(
            family_spec.default_load_in_4bit or (gpu_total_gib < family_spec.min_vram_gib_for_16bit_lora)
        )

    needs_merged_export = bool(merge_16bit or export_gguf)
    target_repo = (
        family_spec.unsloth_4bit_hub_override
        if (use_4bit and family_spec.unsloth_4bit_hub_override)
        else base_model
    )
    local_snapshot = (cached_repos or {}).get(target_repo)
    load_repo = local_snapshot if (local_snapshot and Path(local_snapshot).exists()) else target_repo
    if local_snapshot and Path(local_snapshot).exists():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        # CRITICAL: Unsloth's `save_pretrained_merged` / `save_pretrained_gguf` rejects anonymous local
        # paths (`/tmp/local_model_nvme`) when merging a pre-quantized 4-bit checkpoint because it needs
        # the canonical Hub repo ID to locate the cached 16-bit base safetensors in `/cache/hf/hub`!
        # Also skip the 450s 130 GB FUSE->NVMe copy on 0-step `inspect_only` preflights — reading directly
        # from `local_snapshot` loads in ~25s instead of burning 7.5 minutes of GPU wall-clock!
        if needs_merged_export and use_4bit:
            load_repo = target_repo
        elif inspect_only:
            load_repo = local_snapshot
        else:
            nvme_copy = Path("/tmp/local_model_nvme")
            t_cp0 = time.monotonic()
            nvme_copy.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "python3",
                    "-c",
                    (
                        "import concurrent.futures, os, shutil, sys; "
                        "src, dst = sys.argv[1], sys.argv[2]; "
                        "os.makedirs(dst, exist_ok=True); "
                        "entries = [e for e in os.scandir(src)]; "
                        "dirs = [e for e in entries if e.is_dir(follow_symlinks=True)]; "
                        "files = [e for e in entries if not e.is_dir(follow_symlinks=True)]; "
                        "[shutil.copytree(d.path, os.path.join(dst, d.name), symlinks=False, dirs_exist_ok=True) for d in dirs]; "
                        "ex = concurrent.futures.ThreadPoolExecutor(max_workers=8); "
                        "list(ex.map(lambda f: shutil.copyfile(os.path.realpath(f.path), os.path.join(dst, f.name)), files)); "
                        "ex.shutdown()"
                    ),
                    local_snapshot,
                    str(nvme_copy),
                ],
                check=False,
            )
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

    # CRITICAL for Unsloth `save_pretrained_merged`: NEVER attach an adapter via `peft.PeftModel.from_pretrained(...)`!
    # Unsloth requires loading saved adapters directly via `FastModel.from_pretrained(model_name=str(out_dir), ...)`
    # so its internal LoRA hooks are registered on `model` for `save_pretrained_merged` / `save_pretrained_gguf`!
    load_saved_peft_directly = (
        has_existing_adapter
        and (out_dir / "adapter_config.json").is_file()
        and (merge_only or (latest_dpo_ckpt is None if dpo_only else latest_sft_ckpt is None))
    )
    # Resolve which PEFT directory to load when `sft_only_backup=True` ("unwrap DPO"!):
    #   1. `/cache/loras/<adapter>/sft_final_backup` (snapshotted automatically before `--dpo-only`!)
    #   2. Fallback: latest `/cache/loras/<adapter>/sft_ckpt/checkpoint-<N>`
    peft_source_dir = out_dir
    if sft_only_backup:
        sft_bak_dir = out_dir / "sft_final_backup"
        if (sft_bak_dir / "adapter_config.json").is_file() and (sft_bak_dir / "adapter_model.safetensors").is_file():
            peft_source_dir = sft_bak_dir
        elif latest_sft_ckpt is not None and (latest_sft_ckpt / "adapter_model.safetensors").is_file():
            peft_source_dir = latest_sft_ckpt
        else:
            raise FileNotFoundError(
                f"No pre-DPO SFT backup found in {sft_bak_dir} or {out_dir / 'sft_ckpt'} — cannot unwrap DPO."
            )
        _record_ev(
            {
                "event": "stage",
                "stage": "unwrapping_dpo_to_sft_backup",
                "job_id": job_id,
                "sft_source": str(peft_source_dir),
            }
        )

    if load_saved_peft_directly:
        import shutil

        # If `merge_only` (without `sft_only_backup`) runs and `dpo_ckpt/checkpoint-<N>` exists while `rolling_ckpt_meta.json`
        # was overwritten by a 0-step `sft_complete` save, restore the trained DPO adapter from `latest_dpo_ckpt`!
        if (
            merge_only
            and not sft_only_backup
            and latest_dpo_ckpt is not None
            and (latest_dpo_ckpt / "adapter_model.safetensors").is_file()
        ):
            rmeta_p = out_dir / "rolling_ckpt_meta.json"
            rmeta = json.loads(rmeta_p.read_text(encoding="utf-8")) if rmeta_p.is_file() else {}
            if rmeta.get("phase") == "sft_complete":
                _record_ev({"event": "stage", "stage": "restoring_dpo_ckpt", "job_id": job_id, "dpo_ckpt": str(latest_dpo_ckpt)})
                for fn in ("adapter_config.json", "adapter_model.safetensors"):
                    if (latest_dpo_ckpt / fn).is_file():
                        shutil.copy2(latest_dpo_ckpt / fn, out_dir / fn)
                rmeta.update({"phase": "dpo_complete", "lastSavedStep": prev_dpo_step, "restoredFrom": str(latest_dpo_ckpt)})
                rmeta_p.write_text(json.dumps(rmeta, indent=2) + "\n", encoding="utf-8")
                hf_vol.commit()

        # If `peft_source_dir != out_dir` (e.g. `sft_final_backup`), stage tokenizer files alongside it if missing so
        # `FastModel.from_pretrained(model_name=str(peft_source_dir))` loads cleanly without touching `out_dir`!
        if peft_source_dir != out_dir:
            for tok_fn in ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.jinja"):
                if (out_dir / tok_fn).is_file() and not (peft_source_dir / tok_fn).is_file():
                    shutil.copy2(out_dir / tok_fn, peft_source_dir / tok_fn)

        out_acfg = peft_source_dir / "adapter_config.json"
        try:
            acfg_obj = json.loads(out_acfg.read_text(encoding="utf-8"))
            if acfg_obj.get("base_model_name_or_path") != target_repo:
                acfg_obj["base_model_name_or_path"] = target_repo
                out_acfg.write_text(json.dumps(acfg_obj, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
        if dpo_only and not merge_only and not (out_dir / "sft_final_backup" / "adapter_config.json").is_file():
            sft_bak = out_dir / "sft_final_backup"
            sft_bak.mkdir(parents=True, exist_ok=True)
            for fn in ("adapter_config.json", "adapter_model.safetensors", "baffle_forge_meta.json"):
                if (out_dir / fn).is_file():
                    shutil.copy2(out_dir / fn, sft_bak / fn)
        _record_ev(
            {
                "event": "stage",
                "stage": "resuming_adapter",
                "job_id": job_id,
                "adapter_dir": str(peft_source_dir),
                "load_in_4bit": use_4bit,
            }
        )
        used_hf_peft_fallback = False
        gc_report: dict[str, Any] = {}
        try:
            if family_spec.family == "ripple_dense":
                raise RuntimeError("RicursiveForCausalLM uses custom remote modeling; routing directly to HF+PEFT loader")
            model, tokenizer = FastModel.from_pretrained(
                model_name=str(peft_source_dir),
                max_seq_length=max_seq_length,
                load_in_4bit=use_4bit,
                full_finetuning=False,
                trust_remote_code=family_spec.trust_remote_code,
            )
            if not merge_only:
                FastModel.for_training(model)
        except Exception as fast_peft_err:
            if not family_spec.trust_remote_code:
                raise
            import gc
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            used_hf_peft_fallback = True
            gc.collect()
            torch.cuda.empty_cache()
            _record_ev(
                {
                    "event": "stage",
                    "stage": "hf_peft_fallback_load",
                    "job_id": job_id,
                    "reason": str(fast_peft_err)[:180],
                }
            )
            tokenizer = AutoTokenizer.from_pretrained(str(peft_source_dir), trust_remote_code=True)
            bnb_cfg = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                if use_4bit
                else None
            )
            base_m = AutoModelForCausalLM.from_pretrained(
                load_repo,
                dtype=torch.bfloat16,
                quantization_config=bnb_cfg,
                device_map="auto",
                trust_remote_code=True,
            )
            if len(tokenizer) != base_m.get_input_embeddings().weight.shape[0]:
                base_m.resize_token_embeddings(len(tokenizer))
            if not merge_only:
                gc_report = _enable_activation_checkpointing_any_arch(base_m, use_reentrant=False)
            model = PeftModel.from_pretrained(base_m, str(peft_source_dir), is_trainable=not merge_only)
            if not merge_only:
                _enable_activation_checkpointing_any_arch(model, use_reentrant=False)

        # Ensure resumed / `--dpo-only` / `--from-adapter` / `merge_only` runs on base checkpoints (e.g. Ripple-65B)
        # preserve `SOVEREIGN_CHATML_TEMPLATE` and bind `<|im_end|>` onto `model.generation_config.eos_token_id`!
        if family_spec.inject_sovereign_chatml:
            if not getattr(tokenizer, "chat_template", None):
                tokenizer.chat_template = SOVEREIGN_CHATML_TEMPLATE
            unk_id = getattr(tokenizer, "unk_token_id", None)
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im_end_id is not None and im_end_id != unk_id:
                orig_eos = getattr(tokenizer, "eos_token_id", None)
                tokenizer.eos_token = "<|im_end|>"
                if getattr(tokenizer, "pad_token", None) is None:
                    tokenizer.pad_token = tokenizer.eos_token
                for g_owner in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
                    gcfg = getattr(g_owner, "generation_config", None) if g_owner is not None else None
                    if gcfg is not None:
                        cur_eos = getattr(gcfg, "eos_token_id", None)
                        if isinstance(cur_eos, list):
                            if im_end_id not in cur_eos:
                                gcfg.eos_token_id = [im_end_id, *cur_eos]
                        else:
                            eos_list = [im_end_id] + ([orig_eos] if isinstance(orig_eos, int) and orig_eos != im_end_id else [])
                            gcfg.eos_token_id = eos_list if len(eos_list) > 1 else im_end_id
    else:
        used_hf_peft_fallback = False
        gc_report = {}
        try:
            if family_spec.family == "ripple_dense":
                raise RuntimeError("RicursiveForCausalLM uses custom remote modeling; routing directly to HF+PEFT loader")
            model, tokenizer = FastModel.from_pretrained(
                model_name=load_repo,
                max_seq_length=max_seq_length,
                load_in_4bit=use_4bit,
                full_finetuning=False,
                trust_remote_code=family_spec.trust_remote_code,
            )
        except Exception as fast_load_err:
            if not family_spec.trust_remote_code:
                raise
            import gc
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            used_hf_peft_fallback = True
            gc.collect()
            torch.cuda.empty_cache()
            _record_ev(
                {
                    "event": "stage",
                    "stage": "hf_peft_fallback_load",
                    "job_id": job_id,
                    "reason": str(fast_load_err)[:180],
                }
            )
            tokenizer = AutoTokenizer.from_pretrained(load_repo, trust_remote_code=True)
            bnb_cfg = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                if use_4bit
                else None
            )
            model = AutoModelForCausalLM.from_pretrained(
                load_repo,
                dtype=torch.bfloat16,
                quantization_config=bnb_cfg,
                device_map="auto",
                trust_remote_code=True,
            )
            if use_4bit:
                from peft import prepare_model_for_kbit_training

                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=False,
                )
            gc_report = _enable_activation_checkpointing_any_arch(model, use_reentrant=False)

        # Base-checkpoint Sovereign ChatML & atomic special-token preparation (`Ripple-65B-Base-Preview`!):
        #   1. Injects `SOVEREIGN_CHATML_TEMPLATE` (zero `<tool_call>` JSON-escaping attractor + `enable_thinking` toggle).
        #   2. Verifies `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` are single atomic token IDs; if any are
        #      missing or split into subwords, adds them and mean-initializes new embedding/lm_head rows!
        #   3. Binds `eos_token = "<|im_end|>"` so generation halts cleanly at turn boundaries.
        special_token_report: dict[str, Any] = {}
        if family_spec.inject_sovereign_chatml:
            if not getattr(tokenizer, "chat_template", None):
                tokenizer.chat_template = SOVEREIGN_CHATML_TEMPLATE
                special_token_report["injectedTemplate"] = True
            else:
                special_token_report["injectedTemplate"] = False
            needed_specials: list[str] = []
            unk_id = getattr(tokenizer, "unk_token_id", None)
            for tok_str in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                enc_ids = tokenizer.encode(tok_str, add_special_tokens=False)
                is_atomic = (tid is not None) and (tid != unk_id) and (len(enc_ids) == 1) and (enc_ids[0] == tid)
                special_token_report[tok_str] = {"id": tid, "encoded": enc_ids, "atomicBefore": is_atomic}
                if not is_atomic:
                    needed_specials.append(tok_str)
            if needed_specials:
                old_vocab_len = len(tokenizer)
                added_n = tokenizer.add_special_tokens({"additional_special_tokens": needed_specials})
                if added_n > 0:
                    model.resize_token_embeddings(len(tokenizer))
                    with torch.no_grad():
                        in_emb = model.get_input_embeddings().weight
                        in_emb[old_vocab_len:] = in_emb[:old_vocab_len].mean(dim=0, keepdim=True)
                        out_emb_mod = model.get_output_embeddings()
                        if out_emb_mod is not None and hasattr(out_emb_mod, "weight") and out_emb_mod.weight.shape[0] == len(tokenizer):
                            out_emb_mod.weight[old_vocab_len:] = out_emb_mod.weight[:old_vocab_len].mean(dim=0, keepdim=True)
                    special_token_report["addedAndMeanInitialized"] = needed_specials
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im_end_id is not None and im_end_id != unk_id:
                orig_eos = getattr(tokenizer, "eos_token_id", None)
                tokenizer.eos_token = "<|im_end|>"
                if getattr(tokenizer, "pad_token", None) is None:
                    tokenizer.pad_token = tokenizer.eos_token
                if hasattr(model, "generation_config") and model.generation_config is not None:
                    eos_list = [im_end_id] + ([orig_eos] if isinstance(orig_eos, int) and orig_eos != im_end_id else [])
                    model.generation_config.eos_token_id = eos_list if len(eos_list) > 1 else im_end_id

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

        # Discover all linear leaf projection names inside transformer blocks (`torch.nn.Linear` + bitsandbytes
        # `Linear4bit` / `Linear8bitLt`, excluding `lm_head` and tiny scalar/gate `nn.Sequential` `"0"`/`"1"` or `"weight"`
        # sub-linears where `min(in_features, out_features) < lora_rank * 2`!) so custom architectures like `ricursive`
        # (`g_proj` gated attention + `q/k/v/o/gate/up/down_proj`) are targeted cleanly in BOTH BF16 and `--4bit`!
        def _is_lora_eligible_linear(mod: Any, leaf: str) -> bool:
            if leaf == "lm_head" or leaf == "weight" or leaf.isdigit():
                return False
            is_lin = isinstance(mod, torch.nn.Linear) or mod.__class__.__name__ in ("Linear4bit", "Linear8bitLt")
            if not is_lin:
                return False
            in_f = getattr(mod, "in_features", None)
            out_f = getattr(mod, "out_features", None)
            if isinstance(in_f, int) and isinstance(out_f, int) and min(in_f, out_f) < max(64, lora_rank * 2):
                return False
            return True

        all_linear_leaves = sorted(
            {
                name.rsplit(".", 1)[-1]
                for name, mod in model.named_modules()
                if "." in name and _is_lora_eligible_linear(mod, name.rsplit(".", 1)[-1])
            }
        )
        present_leaves = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name}
        extra_save_mods = (
            [m for m in ("embed_tokens", "lm_head") if m in present_leaves]
            if (family_spec.save_embed_and_lm_head and not use_4bit)
            else []
        )
        matched_targets = (
            all_linear_leaves
            if (family_spec.trust_remote_code and all_linear_leaves)
            else [m for m in (family_spec.lora_target_modules or tuple(QWEN_LORA_TARGETS)) if m in present_leaves]
        )

        # Attach LoRA across ALL language attention + hybrid linear-attention + MLP/MoE projections via `family_spec`!
        if not used_hf_peft_fallback and family_spec.use_unsloth_auto_lora_modules and not extra_save_mods:
            try:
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
            except Exception:
                model = FastModel.get_peft_model(
                    model,
                    r=lora_rank,
                    lora_alpha=lora_rank * 2,
                    lora_dropout=0,
                    bias="none",
                    target_modules=matched_targets or QWEN_LORA_TARGETS,
                    use_gradient_checkpointing="unsloth",
                    random_state=3407,
                )
        elif not used_hf_peft_fallback and not extra_save_mods:
            model = FastModel.get_peft_model(
                model,
                r=lora_rank,
                lora_alpha=lora_rank * 2,
                lora_dropout=0,
                bias="none",
                target_modules=matched_targets or QWEN_LORA_TARGETS,
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )
        else:
            from peft import LoraConfig, get_peft_model

            peft_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_rank * 2,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=matched_targets or QWEN_LORA_TARGETS,
                modules_to_save=extra_save_mods or None,
            )
            model = get_peft_model(model, peft_cfg)

    load_sec = round(time.monotonic() - t_load0, 2)
    base_reserved_gib = round(torch.cuda.max_memory_reserved(0) / (1024**3), 2)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    _record_ev(
        {
            "event": "stage",
            "stage": "model_loaded",
            "job_id": job_id,
            "family": family_spec.family,
            "load_in_4bit": use_4bit,
            "hf_peft_fallback": used_hf_peft_fallback,
            "load_sec": load_sec,
            "vram_reserved_gib": base_reserved_gib,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "resumed": has_existing_adapter,
        }
    )

    # Zero-thrash preflight inspection (`baffle forge inspect -m ripple-65b`):
    # Verifies cached snapshot, custom architecture modules, special token IDs (`<|im_start|>`, `<|im_end|>`, `<think>`),
    # VRAM footprint, and rendered Sovereign ChatML response-masking delimiters in <25s without running steps!
    if inspect_only:
        probe_msgs = [
            {"role": "system", "content": "System anchor."},
            {"role": "user", "content": "Inspect workspace."},
            {"role": "assistant", "content": '```bf_ops\n{"ops":[{"op":"list","path":"."}]}\n```'},
        ]
        tpl_kw = {"tokenize": False, "add_generation_prompt": False}
        if family_spec.supports_reasoning_effort_kwarg:
            tpl_kw["reasoning_effort"] = reasoning_effort
        rendered_probe = tokenizer.apply_chat_template(probe_msgs, **tpl_kw)
        detected_delim = detect_response_delimiters(rendered_probe, family_spec)
        lora_leaf_hits = sorted(
            {
                n.split(".lora_A")[0].rsplit(".", 1)[-1]
                for n, p in model.named_parameters()
                if p.requires_grad and "lora_" in n
            }
        )
        saved_full_mods = sorted(
            {
                n.split(".modules_to_save")[0].rsplit(".", 1)[-1]
                for n, p in model.named_parameters()
                if p.requires_grad and "modules_to_save" in n
            }
        )
        tok_probe = {}
        for tok_s in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            tok_probe[tok_s] = {
                "id": tokenizer.convert_tokens_to_ids(tok_s),
                "encodeNoSpecial": tokenizer.encode(tok_s, add_special_tokens=False),
            }
        cfg_obj = getattr(model, "config", None)
        inspect_meta = {
            "mode": "inspect_only",
            "jobId": job_id,
            "baseModel": base_model,
            "family": family_spec.family,
            "modelType": getattr(cfg_obj, "model_type", None),
            "architectures": getattr(cfg_obj, "architectures", None),
            "numHiddenLayers": getattr(cfg_obj, "num_hidden_layers", None),
            "hiddenSize": getattr(cfg_obj, "hidden_size", None),
            "vocabSize": len(tokenizer),
            "eosToken": getattr(tokenizer, "eos_token", None),
            "eosTokenId": getattr(tokenizer, "eos_token_id", None),
            "specialTokens": tok_probe,
            "layerTypesSummary": (
                {lt: list(getattr(cfg_obj, "layer_types", [])).count(lt) for lt in set(getattr(cfg_obj, "layer_types", []))}
                if getattr(cfg_obj, "layer_types", None)
                else None
            ),
            "loadIn4bit": use_4bit,
            "usedHfPeftFallback": used_hf_peft_fallback,
            "activationCheckpointing": gc_report,
            "gpu": gpu_name,
            "gpuTotalGiB": gpu_total_gib,
            "reservedGiB": base_reserved_gib,
            "trainableParams": trainable_params,
            "totalParams": total_params,
            "loraLeafModules": lora_leaf_hits,
            "modulesToSave": saved_full_mods,
            "responseDelimiters": list(detected_delim) if detected_delim else None,
            "renderedPreview": rendered_probe[:420],
            "elapsedSec": round(time.monotonic() - t0, 2),
        }
        hf_vol.commit()
        _record_ev({"event": "done", **inspect_meta})
        return inspect_meta

    # Shared mid-run control state + rolling auto-checkpointing so a container timeout NEVER loses weights!
    ctl_state = {"last_seq": 0, "stopped_all": False, "lr_scale": 1.0}
    auto_save_every = 50

    def _persist_chat_template_jinja(dest_dir: Path) -> None:
        tpl_str = getattr(tokenizer, "chat_template", None) or (
            SOVEREIGN_CHATML_TEMPLATE if family_spec.inject_sovereign_chatml else None
        )
        if tpl_str and isinstance(tpl_str, str):
            (dest_dir / "chat_template.jinja").write_text(tpl_str, encoding="utf-8")

    def _save_rolling_latest(phase: str, step_num: int, reason: str = "periodic") -> None:
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        _persist_chat_template_jinja(out_dir)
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
                margin_val = round(float(logs["rewards/margins"]), 4)
                ev["reward_margin"] = margin_val
                ev["reward_acc"] = round(float(logs.get("rewards/accuracies", 0.0)), 4)
                # Early-stop guard against DPO margin saturation / KL collapse!
                # In `v1`, 150 steps at beta=0.1 drove loss -> 0.0017 and margin >> 6, causing the policy to
                # over-suppress prose conclusions. Capping EMA reward margin at `dpo_max_margin` (default 4.0)
                # keeps syntax crisp without lobotomizing natural stopping!
                if self.phase == "dpo" and dpo_max_margin > 0 and int(state.global_step) >= 15:
                    prev_m_ema = getattr(self, "margin_ema", None)
                    self.margin_ema = margin_val if prev_m_ema is None else (0.8 * prev_m_ema + 0.2 * margin_val)
                    if self.margin_ema >= dpo_max_margin:
                        control.should_training_stop = True
                        _record_ev(
                            {
                                "event": "stage",
                                "stage": "dpo_margin_guard_stop",
                                "job_id": job_id,
                                "step": int(state.global_step),
                                "margin_ema": round(self.margin_ema, 3),
                                "cap": dpo_max_margin,
                            }
                        )
            _record_ev(ev)
            return control

        def on_step_end(self, args, state, control, optimizer=None, **kwargs):
            cur_step = int(state.global_step)

            # 1. Rolling auto-save every 50 steps directly to `/cache/loras/<adapter>` + `hf_vol.commit()`
            #    so `--resume` ALWAYS picks up from at most 50 steps ago even on hard kill!
            if cur_step > 0 and (cur_step % auto_save_every == 0):
                _save_rolling_latest(self.phase, cur_step, reason="auto_50")

            # 1b. Zero-gradient in-loop protocol probe (`--probe-every N`, 0 = off).
            #     Purely observational: generates on held-out prompts and emits a `probe` event.
            #     It NEVER touches loss/optimizer/control — see `baffle_modal/forge_probe.py` docstring.
            #     Scores are a STRUCTURAL SUBSET of `src/forge/verifier.js`, so they read optimistically
            #     high vs. `baffle forge eval`; use them for TREND, not absolute protocol accuracy.
            if probe_every > 0 and cur_step > 0 and (cur_step % probe_every == 0):
                _was_training = model.training
                try:
                    model.eval()
                    probe_ev = run_probe(
                        model=model,
                        tokenizer=tokenizer,
                        render_chat=_render_chat,
                        phase=self.phase,
                        step=cur_step,
                        job_id=job_id,
                        max_new_tokens=probe_max_tokens,
                        n_prompts=probe_prompts,
                    )
                    _record_ev(probe_ev)
                except Exception as probe_err:
                    _record_ev(
                        {
                            "event": "probe",
                            "job_id": job_id,
                            "phase": self.phase,
                            "step": cur_step,
                            "error": str(probe_err)[:200],
                        }
                    )
                finally:
                    if _was_training:
                        model.train()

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
        if family_spec.supports_reasoning_effort_kwarg:
            tpl_kwargs["reasoning_effort"] = reasoning_effort
        return tokenizer.apply_chat_template(messages, **tpl_kwargs)

    formatted_texts = (
        [{"text": _render_chat(_apply_cot_mode_to_messages(r["messages"], cot_mode), add_gen=False)} for r in sft_rows]
        if sft_rows
        else []
    )
    sft_ds = Dataset.from_list(formatted_texts) if formatted_texts else None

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

    if not dpo_only and not merge_only:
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
            processing_class=tokenizer,
            train_dataset=sft_ds,
            args=SFTConfig(**sft_cfg_kwargs),
            callbacks=[BaffleLiveTelemetryCallback("sft")],
        )

        sample_rendered = formatted_texts[0]["text"] if formatted_texts else ""
        resp_delims = detect_response_delimiters(sample_rendered, family_spec) if sample_rendered else None
        if resp_delims:
            try:
                trainer = train_on_responses_only(
                    trainer,
                    instruction_part=resp_delims[0],
                    response_part=resp_delims[1],
                )
            except Exception as mask_err:
                _record_ev(
                    {
                        "event": "stage",
                        "stage": "response_loss_mask_fallback",
                        "job_id": job_id,
                        "reason": str(mask_err)[:160],
                    }
                )
            _record_ev(
                {
                    "event": "stage",
                    "stage": "response_loss_mask_enabled",
                    "job_id": job_id,
                    "instruction_part": resp_delims[0],
                    "response_part": resp_delims[1],
                }
            )
        else:
            _record_ev(
                {
                    "event": "stage",
                    "stage": "response_loss_mask_skipped",
                    "job_id": job_id,
                    "reason": "chat template delimiters not matched in rendered sample",
                }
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
        # Guard `save_embedding_layers`: only save embeddings if vocab was ACTUALLY resized (`addedAndMeanInitialized`),
        # otherwise `modules_to_save=["embed_tokens", "lm_head"]` already saves them once without PEFT double-saving 2.0 GB!
        did_resize_vocab = bool(special_token_report.get("addedAndMeanInitialized")) if "special_token_report" in locals() else False
        trainer.save_state()
        end_ckpt = out_dir / "sft_ckpt" / f"checkpoint-{sft_steps}"
        model.save_pretrained(str(end_ckpt), save_embedding_layers=did_resize_vocab)
        tokenizer.save_pretrained(str(end_ckpt))
        _save_rolling_latest("sft_complete", sft_steps, reason="end_of_sft")

    dpo_rows = _unpack_jsonl_arg(dpo_jsonl) if not merge_only else []
    if dpo_rows and (include_tags or exclude_tags):
        dpo_rows, dropped_dpo_tags = _filter_rows_by_tags(dpo_rows, include_tags, exclude_tags)
        _record_ev(
            {
                "event": "stage",
                "stage": "filtered_dpo_tags",
                "job_id": job_id,
                "kept": len(dpo_rows),
                "dropped": dropped_dpo_tags,
                "include_tags": include_tags,
                "exclude_tags": exclude_tags,
            }
        )
    dpo_loss = None
    dpo_sec = 0.0
    if dpo_rows and not merge_only and not ctl_state["stopped_all"]:
        if no_hesitant_dpo:
            before_n = len(dpo_rows)
            dpo_rows = [r for r in dpo_rows if r.get("failureMode") != "hesitant-prose-no-op"]
            _record_ev(
                {
                    "event": "stage",
                    "stage": "filtered_dpo_modes",
                    "job_id": job_id,
                    "kept": len(dpo_rows),
                    "dropped_hesitant_prose": before_n - len(dpo_rows),
                }
            )
        _record_ev(
            {
                "event": "stage",
                "stage": "dpo_train",
                "job_id": job_id,
                "pairs": len(dpo_rows),
                "beta": dpo_beta,
                "dpo_lr": dpo_lr,
                "max_margin": dpo_max_margin,
            }
        )
        dpo_ds = Dataset.from_list(
            [
                {
                    "prompt": _render_chat(p_msgs, add_gen=True),
                    "chosen": c_txt,
                    "rejected": r_txt,
                }
                for p_msgs, c_txt, r_txt in (_apply_cot_mode_to_dpo_row(r, cot_mode) for r in dpo_rows)
            ]
        )
        if dpo_only:
            eff_dpo_steps = (
                (prev_dpo_step + add_steps)
                if add_steps > 0
                else (max_steps if (max_steps and max_steps > 0) else 50)
            )
        else:
            eff_dpo_steps = (
                (prev_dpo_step + max(2, add_steps // 2))
                if add_steps > 0
                else (max(2, max_steps // 2) if (max_steps and max_steps > 0) else 50)
            )
        eff_dpo_lr = dpo_lr if dpo_lr > 0 else (learning_rate * 0.05)
        dpo_cfg_kwargs = dict(
            output_dir=str(out_dir / "dpo_ckpt"),
            beta=dpo_beta,
            label_smoothing=0.1,  # Conservative DPO (cDPO): prevents log-prob margin from collapsing to infinity!
            max_length=max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=min(5, max(1, eff_dpo_steps // 8)),
            learning_rate=eff_dpo_lr,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            logging_steps=1,
            disable_tqdm=True,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=2,
            seed=3407,
            report_to="none",
        )
        if eff_dpo_steps > 0:
            dpo_cfg_kwargs["max_steps"] = eff_dpo_steps
        else:
            dpo_cfg_kwargs["num_train_epochs"] = 1

        try:
            from unsloth import PatchDPOTrainer

            PatchDPOTrainer()
        except Exception:
            pass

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

    if not merge_only:
        _record_ev({"event": "stage", "stage": "saving_adapter", "job_id": job_id, "out_dir": str(out_dir)})
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        _persist_chat_template_jinja(out_dir)
        hf_vol.commit()

    merged_path = None
    quant_meta = None
    if merge_16bit:
        eff_merged_name = (
            merged_name.strip()
            if merged_name and merged_name.strip()
            else (f"{adapter_name}_sft_only" if sft_only_backup else adapter_name)
        )
        merged_dir = Path(f"/cache/merged/{eff_merged_name}")
        merged_dir.mkdir(parents=True, exist_ok=True)
        _record_ev({"event": "stage", "stage": "merging_16bit", "job_id": job_id, "merged_dir": str(merged_dir), "peft_source": str(peft_source_dir)})
        # Allow Hub fallback if Unsloth needs any uncached 16-bit base shard metadata during merge
        unsloth_bf16_snap = (cached_repos or {}).get("unsloth/Inkling-2-Mini")
        if is_inkling and not (unsloth_bf16_snap and Path(unsloth_bf16_snap).exists()):
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        # Ensure `model.config._name_or_path` points to the canonical Hub ID (not `/tmp/...` or `/cache/...`)
        # before Unsloth resolves 16-bit base weights!
        if hasattr(model, "config") and str(getattr(model.config, "_name_or_path", "")).startswith(("/tmp/", "/cache/")):
            model.config._name_or_path = target_repo
        if hasattr(model, "base_model") and hasattr(model.base_model, "model") and hasattr(model.base_model.model, "config"):
            if str(getattr(model.base_model.model.config, "_name_or_path", "")).startswith(("/tmp/", "/cache/")):
                model.base_model.model.config._name_or_path = target_repo
        try:
            if hasattr(model, "save_pretrained_merged") and not used_hf_peft_fallback:
                model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
            else:
                raise AttributeError("using standard PEFT merge_and_unload path")
        except (RuntimeError, AttributeError) as merge_err:
            import gc
            import shutil as _sh_m
            from peft import PeftModel

            _record_ev({"event": "stage", "stage": "merging_bf16_fallback", "job_id": job_id, "reason": str(merge_err)[:160]})
            if not use_4bit and hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
                model.save_pretrained(str(merged_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(merged_dir))
            elif is_inkling and gpu_total_gib >= 90 and (unsloth_bf16_snap and Path(unsloth_bf16_snap).exists()):
                from transformers import AutoModelForImageTextToText

                del model
                gc.collect()
                torch.cuda.empty_cache()
                bf16_base = AutoModelForImageTextToText.from_pretrained(
                    unsloth_bf16_snap,
                    torch_dtype=torch.bfloat16,
                    device_map="cuda:0",
                    trust_remote_code=True,
                )
                model = PeftModel.from_pretrained(bf16_base, str(peft_source_dir)).merge_and_unload()
                model.save_pretrained(str(merged_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(merged_dir))
            elif local_snapshot and Path(local_snapshot).exists():
                from transformers import AutoModelForCausalLM

                del model
                gc.collect()
                torch.cuda.empty_cache()
                bf16_base = AutoModelForCausalLM.from_pretrained(
                    local_snapshot,
                    torch_dtype=torch.bfloat16,
                    device_map="auto" if gpu_total_gib >= 140 else "cpu",
                    trust_remote_code=family_spec.trust_remote_code,
                )
                if len(tokenizer) != bf16_base.get_input_embeddings().weight.shape[0]:
                    bf16_base.resize_token_embeddings(len(tokenizer))
                model = PeftModel.from_pretrained(bf16_base, str(peft_source_dir)).merge_and_unload()
                model.save_pretrained(str(merged_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(merged_dir))
            else:
                raise
            # Copy custom `modeling_*.py` / `configuration_*.py` files into `merged_dir` when `trust_remote_code=True`
            # so vLLM and private HF Hub repos are 100% self-contained!
            if family_spec.trust_remote_code and local_snapshot and Path(local_snapshot).is_dir():
                for py_f in Path(local_snapshot).glob("*.py"):
                    if not (merged_dir / py_f.name).exists():
                        _sh_m.copy2(py_f, merged_dir / py_f.name)
        merged_path = str(merged_dir)

        # Post-merge native `NVFP4 + MXFP8` expert quantization for `Inkling-2` (`vllm/models/inkling2` rejects BF16 experts!)
        if family_spec.post_merge_quant == "inkling2_nvfp4_mxfp8":
            base_snap = (cached_repos or {}).get(base_model)
            if not base_snap or not Path(base_snap).is_dir():
                snaps = sorted(Path("/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots").glob("*"))
                base_snap = str(snaps[-1]) if snaps else None
            if base_snap and Path(base_snap).is_dir():
                import gc
                import re
                import shutil
                from safetensors import safe_open
                from safetensors.torch import save_file

                _record_ev({"event": "stage", "stage": "quantizing_nvfp4", "job_id": job_id, "merged_dir": str(merged_dir)})
                if not export_gguf:
                    del model
                    gc.collect()
                torch.cuda.empty_cache()

                base_p = Path(base_snap)
                qcfg = json.loads((base_p / "hf_quant_config.json").read_text(encoding="utf-8"))
                mxfp8_keys: set[str] = set()
                for g in qcfg.get("model", {}).get("parameter_groups", []):
                    if g.get("compute_dtype") == "mxfp8":
                        mxfp8_keys.update(g.get("tensors", []))

                sf_dt = {
                    "F32": torch.float32,
                    "BF16": torch.bfloat16,
                    "F16": torch.float16,
                    "F8_E4M3": torch.float8_e4m3fn,
                    "U8": torch.uint8,
                }
                base_hdrs: dict[str, dict] = {}
                for bsf in sorted(p for p in base_p.glob("*.safetensors") if p.name != "mtp.safetensors"):
                    with open(bsf, "rb") as fbh:
                        hlen = int.from_bytes(fbh.read(8), "little")
                        hdr = json.loads(fbh.read(hlen).decode("utf-8"))
                    hdr.pop("__metadata__", None)
                    for hk, hv in hdr.items():
                        base_hdrs[hk] = {"shard": bsf, "dtype": hv["dtype"], "shape": list(hv["shape"])}

                stage_q = Path("/tmp/baffle_post_merge_quant")
                shutil.rmtree(stage_q, ignore_errors=True)
                stage_q.mkdir(parents=True, exist_ok=True)
                midx = merged_dir / "model.safetensors.index.json"
                src_sfs = (
                    sorted({merged_dir / sh for sh in json.loads(midx.read_text(encoding="utf-8"))["weight_map"].values()})
                    if midx.is_file()
                    else sorted(p for p in merged_dir.glob("*.safetensors") if p.name != "mtp.safetensors")
                )

                exp_pat = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight$")
                cur_d: dict[str, torch.Tensor] = {}
                cur_b = 0
                tot_b = 0
                parts: list[tuple[Path, list[str]]] = []
                seen_keys: set[str] = set()

                def _flush_q() -> None:
                    nonlocal cur_d, cur_b
                    if not cur_d:
                        return
                    tp = stage_q / f"_p_{len(parts) + 1:05d}.safetensors"
                    save_file(cur_d, str(tp), metadata={"format": "pt"})
                    parts.append((tp, list(cur_d.keys())))
                    cur_d = {}
                    cur_b = 0

                def _put_q(kname: str, tval: torch.Tensor) -> None:
                    nonlocal cur_b, tot_b
                    nb = tval.numel() * tval.element_size()
                    if cur_d and (cur_b + nb > 4_800_000_000):
                        _flush_q()
                    cur_d[kname] = tval.contiguous()
                    cur_b += nb
                    tot_b += nb
                    seen_keys.add(kname)

                for sf_in in src_sfs:
                    with safe_open(str(sf_in), framework="pt", device="cpu") as fin:
                        for tk in fin.keys():
                            if exp_pat.match(tk):
                                wg = fin.get_tensor(tk).cuda()
                                e_n, r_n, c_n = wg.shape
                                if tk in mxfp8_keys:
                                    gr = wg.float().view(e_n, r_n, c_n // 32, 32)
                                    rs = gr.abs().amax(dim=-1) * (1.0 / 448.0)
                                    ex = ((rs.view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
                                    ex = torch.where(rs <= 2.0**-127, torch.zeros_like(ex), torch.clamp(ex, max=254))
                                    sf = torch.where(ex == 0, torch.full_like(rs, 2.0**-127), (ex << 23).view(torch.float32))
                                    qw = (gr / sf[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(e_n, r_n, c_n).cpu()
                                    qs = ex.to(torch.uint8).cpu()
                                    del wg
                                    _put_q(tk, qw)
                                    _put_q(f"{tk}_scale", qs)
                                else:
                                    wf = wg.float()
                                    wa = wf.abs().amax(dim=(1, 2))
                                    sa = torch.clamp(wa, min=1e-12)
                                    bl = wf.view(e_n, r_n, c_n // 16, 16)
                                    bm = bl.abs().amax(dim=-1)
                                    rws = torch.where(
                                        wa[:, None, None] > 0,
                                        (bm * (448.0 / sa[:, None, None])).clamp(max=448.0),
                                        torch.zeros_like(bm),
                                    )
                                    ws8 = rws.to(torch.float8_e4m3fn)
                                    efs = ws8.float() * (wa / 2688.0)[:, None, None]
                                    nm = torch.where(efs[..., None] > 0, bl / efs[..., None], torch.zeros_like(bl))
                                    ab = nm.abs()
                                    cd = torch.zeros(ab.shape, dtype=torch.uint8, device=ab.device)
                                    for thr, val in ((0.25, 1), (0.75, 2), (1.25, 3), (1.75, 4), (2.5, 5), (3.5, 6), (5.0, 7)):
                                        cond = (ab >= thr) if val in (2, 4, 6) else (ab > thr)
                                        cd = torch.where(cond, torch.full_like(cd, val), cd)
                                    sg = torch.signbit(nm).to(torch.uint8) << 3
                                    e2 = (cd | sg).view(e_n, r_n, c_n // 2, 2)
                                    pk = (e2[..., 0] | (e2[..., 1] << 4)).cpu()
                                    del wg
                                    _put_q(tk, pk)
                                    _put_q(f"{tk}_scale", ws8.cpu())
                                    _put_q(f"{tk}_amax", wa.cpu())
                                    _put_q(f"{tk}_outer_scale_denominator", torch.tensor([2688.0], dtype=torch.float32))
                            elif tk in base_hdrs:
                                tc = fin.get_tensor(tk)
                                edt = sf_dt[base_hdrs[tk]["dtype"]]
                                if tc.dtype != edt:
                                    tc = tc.to(edt)
                                _put_q(tk, tc)

                for mk in sorted(set(base_hdrs.keys()) - seen_keys):
                    with safe_open(str(base_hdrs[mk]["shard"]), framework="pt", device="cpu") as fb:
                        _put_q(mk, fb.get_tensor(mk))
                _flush_q()

                wmap_out: dict[str, str] = {}
                for i_p, (tp, ks) in enumerate(parts, 1):
                    fname = f"model-{i_p:05d}-of-{len(parts):05d}.safetensors"
                    tp.rename(stage_q / fname)
                    for k in ks:
                        wmap_out[k] = fname
                (stage_q / "model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {"total_size": tot_b}, "weight_map": wmap_out}, indent=2) + "\n",
                    encoding="utf-8",
                )
                shutil.copy2(base_p / "hf_quant_config.json", stage_q / "hf_quant_config.json")
                for aux in ("mtp.safetensors", "tiktoken"):
                    s_aux = base_p / aux
                    if s_aux.exists() and not (merged_dir / aux).exists():
                        if s_aux.is_dir():
                            shutil.copytree(s_aux, stage_q / aux, dirs_exist_ok=True)
                        else:
                            shutil.copy2(s_aux, stage_q / aux)
                m_cfg_p = merged_dir / "config.json"
                b_cfg = json.loads((base_p / "config.json").read_text(encoding="utf-8"))
                m_cfg = json.loads(m_cfg_p.read_text(encoding="utf-8")) if m_cfg_p.is_file() else dict(b_cfg)
                m_cfg.pop("unsloth_version", None)
                if "quantization_config" in b_cfg:
                    m_cfg["quantization_config"] = b_cfg["quantization_config"]
                (stage_q / "config.json").write_text(json.dumps(m_cfg, indent=2) + "\n", encoding="utf-8")
                quant_meta = {"quantMethod": "inkling2_nvfp4_mxfp8", "totalGiB": round(tot_b / (1024**3), 2), "numShards": len(parts)}
                (stage_q / "baffle_quant_meta.json").write_text(json.dumps(quant_meta, indent=2) + "\n", encoding="utf-8")

                for old_sf in merged_dir.glob("model-*.safetensors"):
                    old_sf.unlink()
                for st_item in stage_q.iterdir():
                    dst_i = merged_dir / st_item.name
                    if dst_i.exists():
                        shutil.rmtree(dst_i) if dst_i.is_dir() else dst_i.unlink()
                    shutil.move(str(st_item), str(dst_i))
                shutil.rmtree(stage_q, ignore_errors=True)

    gguf_path = None
    if export_gguf:
        gguf_dir = Path(f"/cache/gguf/{adapter_name}")
        gguf_dir.mkdir(parents=True, exist_ok=True)
        _record_ev({"event": "stage", "stage": "exporting_gguf", "job_id": job_id, "quant": export_gguf})
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=export_gguf)
        gguf_path = str(gguf_dir)

    hub_pushed_repo = None
    if push_to_hub and push_to_hub.strip():
        from huggingface_hub import HfApi

        eff_tok = hf_token or os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
        if not eff_tok:
            raise ValueError("push_to_hub requires HF_TOKEN / BAFFLE_HF_TOKEN or @vault:hf/token")
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        repo_target = push_to_hub.strip()
        upload_folder_src = Path(merged_path) if (merged_path and Path(merged_path).is_dir()) else out_dir
        _record_ev(
            {
                "event": "stage",
                "stage": "pushing_to_hub",
                "job_id": job_id,
                "repo_id": repo_target,
                "source_dir": str(upload_folder_src),
                "private": True,
            }
        )
        api = HfApi(token=eff_tok)
        api.create_repo(repo_id=repo_target, repo_type="model", private=True, exist_ok=True)
        if hasattr(api, "upload_large_folder") and upload_folder_src == Path(merged_path or ""):
            api.upload_large_folder(
                repo_id=repo_target,
                repo_type="model",
                folder_path=str(upload_folder_src),
                private=True,
            )
        else:
            api.upload_folder(
                repo_id=repo_target,
                repo_type="model",
                folder_path=str(upload_folder_src),
                commit_message=f"baffle forge {adapter_name} ({'merged' if merged_path else 'lora'})",
            )
        hub_pushed_repo = repo_target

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
        "quantMeta": quant_meta,
        "ggufPath": gguf_path,
        "hubRepo": hub_pushed_repo,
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
    learning_rate: float = 1e-4,
    load_in_4bit_mode: str = "auto",
    inspect_only: bool = False,
    cache_only: bool = False,
    smoke_steps: int = 0,
    add_steps: int = 0,
    dpo_only: bool = False,
    merge_only: bool = False,
    sft_only_backup: bool = False,
    from_adapter: str = "",
    merged_name: str = "",
    dpo_beta: float = 0.25,
    dpo_lr: float = 5e-6,
    dpo_max_margin: float = 4.0,
    no_hesitant_dpo: bool = False,
    resume_adapter: bool = False,
    merge_16bit: bool = False,
    export_gguf: str = "",
    push_to_hub: str = "",
    push_ctl_json: str = "",
    probe_every: int = 0,
    probe_prompts: int = 4,
    probe_max_tokens: int = 256,
    include_tags: str = "",
    exclude_tags: str = "",
    cot_mode: str = "strip",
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

    base_model = resolve_model_repo(base_model)

    if merge_only:
        resume_adapter = True
        merge_16bit = True
    elif not (inspect_only or cache_only):
        if dpo_only:
            if not dpo_file or not Path(dpo_file).is_file():
                raise SystemExit("Pass --dpo-file <path/to/dpo_pairs.jsonl> generated by `baffle forge dataset`")
        elif not sft_file or not Path(sft_file).is_file():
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

    # Zero-GPU pre-staging (`baffle forge cache -m BAAI/AREX-2`): warms `baffle-hf-cache` at $0 GPU burn!
    if cache_only:
        done_cache = {"mode": "cache_only", "jobId": eff_job_id, **cache_res}
        _emit_ev({"event": "done", **done_cache})
        print("BAFFLE_FORGE_DONE", json.dumps(done_cache), flush=True)
        return

    inc_tags = _parse_tag_csv(include_tags)
    exc_tags = _parse_tag_csv(exclude_tags)
    strip_host_cot = str(cot_mode or "strip").strip().lower() != "keep"

    def _read_maybe_slice(file_path: str, limit_lines: int) -> bytes:
        # When `cot_mode == "strip"`, drop banked `reasoning_content` / `chosenReasoning` on the host before
        # gzipping so large Ergo-distilled corpora (~4.8 KB CoT/row) stay 3-4x smaller over Modal gRPC!
        if limit_lines <= 0 and not inc_tags and not exc_tags and not strip_host_cot:
            return Path(file_path).read_bytes()
        kept: list[bytes] = []
        with open(file_path, "rb") as f:
            for ln in f:
                if not ln.strip():
                    continue
                if inc_tags or exc_tags or strip_host_cot:
                    try:
                        obj = json.loads(ln)
                        if (inc_tags or exc_tags) and not _row_matches_tag_filter(obj, inc_tags, exc_tags):
                            continue
                        if strip_host_cot and isinstance(obj, dict):
                            mutated = False
                            if "chosenReasoning" in obj:
                                obj.pop("chosenReasoning", None)
                                mutated = True
                            msgs = obj.get("messages")
                            if isinstance(msgs, list):
                                for m in msgs:
                                    if isinstance(m, dict) and ("reasoning_content" in m or "reasoning" in m):
                                        m.pop("reasoning_content", None)
                                        m.pop("reasoning", None)
                                        mutated = True
                            if mutated:
                                ln = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    except ValueError:
                        continue
                kept.append(ln if ln.endswith(b"\n") else ln + b"\n")
                if 0 < limit_lines <= len(kept):
                    break
        return b"".join(kept)

    # Slice dataset cleanly when running fresh bounded bursts (`--steps 50` on a new `--from-adapter` v2 run:
    # 50 steps * grad_accum 4 = 200 pairs; uploading 400 pairs is ~4 MB instead of uploading 26 MB over home uplink!).
    is_continuing_same_ckpt = bool((resume_adapter or (add_steps > 0)) and not from_adapter)
    slice_n = (smoke_steps * 8) if (0 < smoke_steps <= 100 and not is_continuing_same_ckpt) else 0
    if merge_only or inspect_only:
        sft_gz = b""
        dpo_gz = b""
    else:
        sft_gz = gzip.compress(_read_maybe_slice(sft_file, slice_n), compresslevel=6) if not dpo_only else b""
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
                "include_tags": include_tags,
                "exclude_tags": exclude_tags,
            }
        )

    _emit_ev(
        {
            "event": "stage",
            "stage": "allocating_gpu_and_uploading",
            "job_id": eff_job_id,
            "gpu": modal_gpu,
            "upload_mb": round((len(sft_gz) + len(dpo_gz)) / 1048576, 2),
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
        learning_rate=learning_rate,
        load_in_4bit_mode=load_in_4bit_mode,
        inspect_only=inspect_only,
        max_steps=smoke_steps if smoke_steps > 0 else -1,
        add_steps=add_steps,
        dpo_only=dpo_only,
        merge_only=merge_only,
        sft_only_backup=sft_only_backup,
        from_adapter=from_adapter,
        merged_name=merged_name,
        dpo_beta=dpo_beta,
        dpo_lr=dpo_lr,
        dpo_max_margin=dpo_max_margin,
        no_hesitant_dpo=no_hesitant_dpo,
        resume_adapter=resume_adapter or (add_steps > 0) or sft_only_backup or bool(from_adapter),
        merge_16bit=merge_16bit,
        export_gguf=export_gguf,
        push_to_hub=push_to_hub,
        hf_token=hf_token,
        gpu_spec=modal_gpu,
        cached_repos=cache_res.get("cachedRepos") or {},
        probe_every=probe_every,
        probe_prompts=probe_prompts,
        probe_max_tokens=probe_max_tokens,
        include_tags=include_tags,
        exclude_tags=exclude_tags,
        cot_mode=cot_mode,
    )
    print("BAFFLE_FORGE_DONE", json.dumps(res), flush=True)