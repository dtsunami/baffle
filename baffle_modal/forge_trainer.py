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
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import modal

from baffle_modal.forge_probe import run_probe, score_protocol_structural
from baffle_modal.logprobs_sidecar import compute_unrenormalized_sidecar_kl_loss
from baffle_modal.model_specs import (
    BAFFLE_DEEPSEEK_V41_TEMPLATE,
    SOVEREIGN_CHATML_TEMPLATE,
    apply_harness_mode_to_messages,
    detect_response_delimiters,
    get_model_family_spec,
    normalize_harness_template_kwargs,
    resolve_baffle_chat_template_for_family,
    resolve_model_repo,
)
from baffle_modal.vllm_runtime import (
    compute_host_memory_mib,
    measure_directory_bytes,
    repair_merged_vocab_tail_from_base,
    stage_dir_to_nvme_parallel,
)

APP_NAME = "baffle-forge-ephemeral"
CACHE_VOL_NAME = "baffle-hf-cache"
CTL_DICT_NAME = "baffle-forge-ctl"

GPU_ALIASES = {
    "rtx-pro-6000": "RTX-PRO-6000",
    "rtc-pro-6000": "RTX-PRO-6000",
    "1xrtx-pro-6000": "RTX-PRO-6000",
    "b300": "B300",
    "1xb300": "B300",
    "2xb300": "B300:2",
    "4xb300": "B300:4",
    "8xb300": "B300:8",
    "b200": "B200",
    "1xb200": "B200",
    "2xb200": "B200:2",
    "4xb200": "B200:4",
    "8xb200": "B200:8",
    "h100": "H100",
    "1xh100": "H100",
    "2xh100": "H100:2",
    "4xh100": "H100:4",
    "8xh100": "H100:8",
    "h200": "H200",
    "1xh200": "H200",
    "2xh200": "H200:2",
    "4xh200": "H200:4",
    "8xh200": "H200:8",
    "l40s": "L40S",
    "1xl40s": "L40S",
    "a100": "A100",
    "a100-80gb": "A100-80GB",
}

GPU_HOURLY_USD: dict[str, float] = {
    "B300": 8.99,
    "B300:2": 17.98,
    "B300:4": 35.96,
    "B300:8": 71.92,
    "B200": 7.49,
    "B200:2": 14.98,
    "B200:4": 29.96,
    "B200:8": 59.92,
    "H200": 4.99,
    "H200:2": 9.98,
    "H200:4": 19.96,
    "H200:8": 39.92,
    "H100": 4.29,
    "H100:2": 8.58,
    "H100:4": 17.16,
    "H100:8": 34.32,
    "RTX-PRO-6000": 3.39,
    "A100-80GB": 2.69,
    "A100": 2.19,
    "L40S": 1.99,
    "A10": 0.99,
    "L4": 0.74,
    "T4": 0.54,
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

# Regex-scoped Rank-32 LoRA target pattern for 763B `DeepSeek-V4.1-Flash-1214` (`ds1214_agent.md` §6.2):
# Matches 100% of active-every-token dense pathways — MLA projections (`q_a_proj`, `q_b_proj`, `q_proj`,
# `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`), early dense layer MLPs (`mlp.{gate,up,down}_proj`), and
# MoE `shared_experts` (`mlp.shared_experts.{gate,up,down}_proj`) — while strictly EXCLUDING all 384
# routed MXFP4 experts (`mlp.experts.<idx>.*`, 46,080 quantized tensors) and `189 GiB` `Engram` tables!
DEEPSEEK_V41_LORA_TARGET_REGEX = (
    r"^(?!.*\.engram\.).*\.(?:"
    r"self_attn\.(?:q_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj)"
    r"|mlp\.shared_experts?\.(?:gate_proj|up_proj|down_proj)"
    r")$"
)


def resolve_deepseek_v41_lora_targets(model: Any) -> str | list[str]:
    """Resolve PEFT `LoraConfig.target_modules` for `deepseek_frontier` (`DeepSeek-V4.1`).

    Uses `DEEPSEEK_V41_LORA_TARGET_REGEX` directly when every regex-matched module is a PEFT-compatible
    linear (`nn.Linear` / `Linear4bit` / `Linear8bitLt`), or narrows to the exact list of compatible
    module names if any custom quantized wrapper is encountered — guaranteeing zero routed MXFP4 expert
    or `Engram` collisions on 763B checkpoints.
    """
    import torch

    regex_hits: list[str] = []
    linear_hits: list[str] = []
    for name, mod in model.named_modules():
        if not name or not re.fullmatch(DEEPSEEK_V41_LORA_TARGET_REGEX, name):
            continue
        regex_hits.append(name)
        if isinstance(mod, torch.nn.Linear) or mod.__class__.__name__ in ("Linear4bit", "Linear8bitLt"):
            linear_hits.append(name)
    if not regex_hits:
        return DEEPSEEK_V41_LORA_TARGET_REGEX
    # Return concrete `list[str]` module paths whenever matched on a live model so `adapter_config.json`
    # writes `"target_modules": [...]` (required by vLLM's Pydantic `PEFTHelper` for `--enable-lora` hot-loading!).
    if linear_hits:
        return sorted(linear_hits)
    return regex_hits or DEEPSEEK_V41_LORA_TARGET_REGEX


def _pin_hf_device_map_for_trainer(model: Any, base_model_obj: Any = None) -> None:
    """Propagate multi-GPU `hf_device_map` onto PEFT-wrapped models so HuggingFace `SFTTrainer` /
    `DPOTrainer` sets `is_model_parallel=True` and NEVER wraps a sharded `4xB200` model in `DataParallel`!
    """
    dev_map = getattr(model, "hf_device_map", None) or (
        getattr(base_model_obj, "hf_device_map", None) if base_model_obj is not None else None
    )
    if isinstance(dev_map, dict) and dev_map:
        for owner in (model, base_model_obj):
            if owner is not None:
                try:
                    owner.hf_device_map = dev_map
                    owner.is_parallelizable = True
                    owner.model_parallel = True
                except Exception:
                    pass


def _emit_ev(payload: dict[str, Any]) -> None:
    payload.setdefault("ts", round(time.time(), 3))
    print(f"BAFFLE_FORGE_EVENT {json.dumps(payload, separators=(',', ':'))}", flush=True)


def _normalize_gpu(gpu: str) -> str:
    clean = gpu.strip()
    return GPU_ALIASES.get(clean.lower(), clean)


def _is_inkling_model(base_model: str) -> bool:
    low = base_model.lower()
    return "inkling" in low or "varloop" in low


def _unwrap_text_tokenizer(tok_or_proc: Any) -> tuple[Any, Any | None]:
    """Unwrap VLM `ProcessorMixin` wrappers (e.g. `MuseGlimmerProcessor`, `Gemma3Processor`) returned by
    Unsloth's `FastModel.from_pretrained` into `(text_tokenizer, raw_processor)`.

    Why this is critical:
      - `MuseGlimmerProcessor` delegates `apply_chat_template`, but lacks `convert_tokens_to_ids`,
        `encode(..., add_special_tokens=False)`, `len(tokenizer)`, `eos_token_id`, and `pad_token`, and
        passing a VLM `ProcessorMixin` into TRL `SFTTrainer` activates `DataCollatorForVisionLanguageModeling`
        (which fails on text-only `dataset_text_field="text"` SFT corpora!).
      - Returning `(inner_tokenizer, raw_processor)` lets `SFTTrainer`, `DPOTrainer`, `train_on_responses_only`,
        and `--inspect-only` operate on the pure `PreTrainedTokenizerBase` while preserving `raw_processor`
        for `processor_config.json` / `preprocessor_config.json` export on 16-bit merges!
    """
    inner = getattr(tok_or_proc, "tokenizer", None)
    if inner is not None and not hasattr(tok_or_proc, "convert_tokens_to_ids") and hasattr(inner, "convert_tokens_to_ids"):
        return inner, tok_or_proc
    return tok_or_proc, None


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
def ensure_base_model_cached(
    base_model: str,
    hf_token: str = "",
    need_16bit_merge: bool = False,
    from_adapter: str = "",
) -> dict:
    """Pre-download base model weights & preflight `--from-adapter` on a $0-GPU CPU container before allocating GPU!"""
    os.environ.setdefault("HF_XET_CACHE", "/tmp/hf_xet_cache")
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    try:
        hf_vol.reload()
    except Exception as exc:
        if "open files preventing the operation" not in str(exc):
            raise

    if from_adapter and from_adapter.strip():
        src_slug = from_adapter.strip()
        loras_root = Path("/cache/loras")
        src_root = loras_root / src_slug
        has_valid_src = (
            (src_root / "sft_final_backup" / "adapter_config.json").is_file()
            or (src_root / "adapter_config.json").is_file()
            or any((p / "adapter_config.json").is_file() for p in (src_root / "sft_ckpt").glob("checkpoint-*"))
        )
        if not has_valid_src:
            avail = sorted(
                d.name
                for d in (loras_root.iterdir() if loras_root.is_dir() else [])
                if d.is_dir() and (
                    (d / "adapter_config.json").is_file()
                    or (d / "sft_final_backup" / "adapter_config.json").is_file()
                )
            )
            avail_note = f" Available adapters on baffle-hf-cache: {', '.join(avail)}" if avail else " (no adapters found under /cache/loras)"
            raise FileNotFoundError(
                f"--from-adapter '{src_slug}' not found under /cache/loras/{src_slug}.{avail_note}"
            )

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
            dl_dir = snapshot_download(
                repo_id=repo,
                cache_dir="/cache/hf/hub",
                token=hf_token or None,
                max_workers=4,
            )
            cached_paths[repo] = dl_dir
            # Write the exact `.baffle_cached_<sha16>` Volume marker read by `ephemeral_vllm.py` and
            # `forge_distill.py` so `baffle forge cache -m <model>` makes subsequent `baffle forge bench`,
            # `baffle serve`, and `baffle forge distill` runs instant `HF_HUB_OFFLINE=1` hits (0s re-scan)!
            slug_hash = hashlib.sha256(repo.encode("utf-8")).hexdigest()[:16]
            marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(str(dl_dir), encoding="utf-8")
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


HUB_UPLOAD_IGNORE_DIRS = {"sft_ckpt", "dpo_ckpt", "sft_final_backup", "__pycache__"}
HUB_UPLOAD_IGNORE_PATTERNS = [
    "sft_ckpt/**",
    "sft_ckpt/*",
    "dpo_ckpt/**",
    "dpo_ckpt/*",
    "sft_final_backup/**",
    "sft_final_backup/*",
    "__pycache__/**",
    "*.tmp*",
]


def _build_clean_hf_model_card(
    *,
    repo_label: str,
    slug: str,
    chosen_kind: str,
    resolved_base: str,
    include_base_in_yaml: bool = True,
) -> str:
    lib_name = "peft" if chosen_kind == "lora" else "transformers"
    valid_hub_base = (
        bool(resolved_base)
        and not resolved_base.startswith("/")
        and resolved_base.count("/") == 1
    )
    base_yaml = f"base_model: {resolved_base}\n" if (include_base_in_yaml and valid_hub_base) else ""
    extra_tag = "  - lora\n" if chosen_kind == "lora" else ""
    if chosen_kind == "lora":
        serve_snippet = (
            f"# Important: pass --tokenizer {repo_label} (or --chat-template chat_template.jinja from this repo)\n"
            f"# so vLLM uses the 4-way Sovereign ChatML template instead of the base model's default <tool_call> template!\n"
            f"vllm serve {resolved_base} \\\n"
            f"  --tokenizer {repo_label} \\\n"
            f"  --enable-lora --max-lora-rank 64 \\\n"
            f"  --lora-modules {slug}={repo_label} \\\n"
            f"  --trust-remote-code --max-model-len 131072"
        )
        py_snippet = (
            "from peft import PeftModel\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
            f'adapter_id = "{repo_label}"\n'
            f'base_id = "{resolved_base}"\n\n'
            "# Load tokenizer directly from the adapter repo so `chat_template` is wired automatically:\n"
            "tokenizer = AutoTokenizer.from_pretrained(adapter_id, trust_remote_code=True)\n"
            'base = AutoModelForCausalLM.from_pretrained(base_id, dtype="auto", device_map="auto", trust_remote_code=True)\n'
            "model = PeftModel.from_pretrained(base, adapter_id)\n\n"
            "prompt = tokenizer.apply_chat_template(\n"
            '    [{"role": "user", "content": "Inspect src/ and summarize the module layout."}],\n'
            "    tokenize=False,\n"
            "    add_generation_prompt=True,\n"
            "    enable_ops=True,\n"
            "    enable_tx=True,\n"
            "    enable_engineer=False,\n"
            "    enable_thinking=True,\n"
            ")"
        )
    else:
        serve_snippet = f"vllm serve {repo_label} --trust-remote-code --max-model-len 131072"
        py_snippet = (
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
            f'model_id = "{repo_label}"\n'
            "tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)\n"
            'model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto", trust_remote_code=True)\n\n'
            "prompt = tokenizer.apply_chat_template(\n"
            '    [{"role": "user", "content": "Inspect src/ and summarize the module layout."}],\n'
            "    tokenize=False,\n"
            "    add_generation_prompt=True,\n"
            "    enable_ops=True,\n"
            "    enable_tx=True,\n"
            "    enable_engineer=False,\n"
            "    enable_thinking=True,\n"
            ")"
        )
    return (
        "---\n"
        f"library_name: {lib_name}\n"
        f"{base_yaml}"
        "pipeline_tag: text-generation\n"
        "tags:\n"
        "  - baffle\n"
        "  - davai\n"
        "  - code-mode\n"
        f"{extra_tag}"
        + ("  - deepseek-v41-agentic\n" if get_model_family_spec(resolved_base).family == "deepseek_frontier" else "  - sovereign-chatml\n")
        + "---\n\n"
        f"# {repo_label} (`{slug}` — {chosen_kind})\n\n"
        f"Post-trained from `{resolved_base}` with **Baffle Forge** (`da_ops` / `bf_ops`, `@NAME` payloads, "
        "transactional JS Code Mode `tx`, `@sym:*` / `@vault:*` sentinel preservation, and Baffle "
        "`chat_template.jinja` switches).\n\n"
        "This repository ships both **`chat_template.jinja`** and **`tokenizer_config.json`** (with `chat_template` "
        "embedded directly inside `tokenizer_config.json` so Hugging Face Hub UI's **Chat Template** viewer, "
        "`AutoTokenizer.from_pretrained(...)`, and `vllm serve` pick it up out of the box).\n\n"
        "## Chat Template Switches (`chat_template_kwargs`)\n\n"
        "| Switch | Type | Description |\n"
        "|---|---|---|\n"
        "| `enable_ops` | `bool` | Enables fenced `da_ops` / `bf_ops` JSON envelopes + `--davai:NAME--` / `--baffle:NAME--` payloads (auto-enabled if system prompt documents the protocol; `false` for pure Q&A/prose). |\n"
        "| `enable_tx` | `bool` | Enables synchronous Copy-on-Write JavaScript Code Mode (`tx` op). |\n"
        "| `enable_engineer` | `bool` | Appends concise copy-pasteable `Next Steps` CLI runargs when concluding engineering workflows. |\n"
        "| `enable_thinking` | `bool` | `true` opens `<think>` reasoning; `false` skips CoT (`</think>`) for low-latency `:nocot` scout turns. |\n"
        "| `reasoning_effort` | `int` (`0..100`) / `str` | Continuous reasoning budget (`0`, `15`, `25`, `50`, `75`, `100` or `none`/`minimal`/`low`/`medium`/`high`/`max`). |\n"
        "| `tail_turn_mode` | `bool` | Moves effort/role/lens out of `<｜System｜>` into trailing `<｜latest_reminder｜><turn_mode ... />` so 16-128 parallel boost streams share 99.9% of KV cache blocks. |\n"
        "| `agentic_mode` | `\"solo\"\\|\"boost\"\\|\"shard\"` | Sets `<harness_mode ... agentic=\"...\" />` and activates tail `<turn_mode>` framing for `boost`/`shard` waves. |\n\n"
        "## Serving with vLLM\n\n"
        "```bash\n"
        f"{serve_snippet}\n"
        "```\n\n"
        "## Usage with `transformers`" + (" + `peft`" if chosen_kind == "lora" else "") + "\n\n"
        "```python\n"
        f"{py_snippet}\n"
        "```\n"
    )


def _sanitize_checkpoint_hub_metadata(
    src_dir: Path,
    *,
    canonical_base_repo: str,
    chosen_kind: str,
    adapter_slug: str,
    repo_target: str = "",
    lora_meta_dir: Path | None = None,
    include_base_in_yaml: bool = True,
) -> dict[str, Any]:
    """Scrub container-local `/tmp/local_model_nvme` or `/cache/...` paths out of TRL/PEFT-generated
    `README.md`, `adapter_config.json`, `config.json`, and `tokenizer_config.json` before Hugging Face
    Hub `/api/validate-yaml` validation!
    """
    resolved_base = ""
    # Prefer the authoritative `baseModel` recorded in `baffle_forge_meta.json` / `rolling_ckpt_meta.json`
    # when available so omitting `-m` on `baffle forge push` still stamps the true base repo!
    meta_roots = [p for p in (src_dir, lora_meta_dir) if p is not None and p.is_dir()]
    for m_root in meta_roots:
        for m_name in ("baffle_forge_meta.json", "rolling_ckpt_meta.json"):
            mp = m_root / m_name
            if mp.is_file():
                try:
                    m_obj = json.loads(mp.read_text(encoding="utf-8"))
                    cand_b = str(m_obj.get("baseModel") or "").strip()
                    if cand_b and not cand_b.startswith("/") and "/" in cand_b:
                        resolved_base = resolve_model_repo(cand_b)
                        break
                except (OSError, ValueError):
                    pass
        if resolved_base:
            break

    if not resolved_base:
        raw_b = (canonical_base_repo or "").strip()
        resolved_base = (
            resolve_model_repo(raw_b)
            if (raw_b and not raw_b.startswith("/"))
            else "ricursiveAI/Ripple-65B-Preview"
        )

    patched_files: list[str] = []

    def _is_local_fs_path(val: Any) -> bool:
        s = str(val or "").strip()
        return s.startswith(("/", "./", "../")) or "/tmp/" in s or "/cache/" in s or "__modal" in s or "local_model_nvme" in s

    for cfg_dir in [src_dir, src_dir / "sft_final_backup"]:
        if not cfg_dir.is_dir():
            continue
        acfg_p = cfg_dir / "adapter_config.json"
        if acfg_p.is_file():
            try:
                acfg = json.loads(acfg_p.read_text(encoding="utf-8"))
                cur_bm = acfg.get("base_model_name_or_path")
                if not cur_bm or _is_local_fs_path(cur_bm):
                    acfg["base_model_name_or_path"] = resolved_base
                    acfg_p.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")
                    patched_files.append(str(acfg_p.relative_to(src_dir)))
            except (OSError, ValueError):
                pass

    for j_name, keys in (("config.json", ("_name_or_path",)), ("tokenizer_config.json", ("_name_or_path", "name_or_path"))):
        jp = src_dir / j_name
        if jp.is_file():
            try:
                j_obj = json.loads(jp.read_text(encoding="utf-8"))
                changed = False
                for k in keys:
                    if k in j_obj and _is_local_fs_path(j_obj.get(k)):
                        j_obj[k] = resolved_base
                        changed = True
                if changed:
                    jp.write_text(json.dumps(j_obj, indent=2) + "\n", encoding="utf-8")
                    patched_files.append(j_name)
            except (OSError, ValueError):
                pass

    # Guarantee shareable standalone usability on Hugging Face Hub (`AutoTokenizer`, HF Web UI "Chat Template" badge,
    # and `vllm serve`):
    #   1. Ensure `chat_template.jinja` is written (in `transformers >= 4.46`, `tokenizer.save_pretrained()` moves
    #      `tokenizer.chat_template` out of `tokenizer_config.json` into `chat_template.jinja`, OR if a checkpoint
    #      dir lacked tokenizer files, copy them from `/cache/loras/<slug>` or the cached base snapshot).
    #   2. ALSO embed `"chat_template"` inline inside `tokenizer_config.json` so Hugging Face's Hub UI inspector
    #      and older `transformers` / `vllm` / `llama.cpp` loaders immediately recognize and display the chat template!
    f_spec = get_model_family_spec(resolved_base)
    family_canonical_tpl = resolve_baffle_chat_template_for_family(f_spec)
    jinja_p = src_dir / "chat_template.jinja"
    tcfg_p = src_dir / "tokenizer_config.json"

    # Backfill missing tokenizer artifacts from `lora_meta_dir` or `/cache/hf` base snapshot if needed
    import hashlib as _hl_tok

    donor_dirs: list[Path] = []
    if lora_meta_dir is not None and lora_meta_dir.is_dir() and lora_meta_dir != src_dir:
        donor_dirs.append(lora_meta_dir)
    base_slug_hash = _hl_tok.sha256(resolved_base.encode("utf-8")).hexdigest()[:16]
    base_marker = Path(f"/cache/hf/.baffle_cached_{base_slug_hash}")
    if base_marker.is_file():
        try:
            b_snap = Path(base_marker.read_text(encoding="utf-8").strip())
            if b_snap.is_dir():
                donor_dirs.append(b_snap)
        except OSError:
            pass
    for tok_art in (
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        dst_art = src_dir / tok_art
        if not dst_art.is_file():
            for d_dir in donor_dirs:
                if (d_dir / tok_art).is_file():
                    import shutil as _sh_tok

                    _sh_tok.copy2(d_dir / tok_art, dst_art)
                    patched_files.append(tok_art)
                    break

    desired_tpl = ""
    if family_canonical_tpl:
        desired_tpl = family_canonical_tpl
    elif jinja_p.is_file():
        try:
            desired_tpl = jinja_p.read_text(encoding="utf-8")
        except OSError:
            desired_tpl = ""

    if desired_tpl:
        cur_jinja = jinja_p.read_text(encoding="utf-8") if jinja_p.is_file() else ""
        if cur_jinja != desired_tpl:
            jinja_p.write_text(desired_tpl, encoding="utf-8")
            if "chat_template.jinja" not in patched_files:
                patched_files.append("chat_template.jinja")

        if tcfg_p.is_file():
            try:
                tcfg_obj = json.loads(tcfg_p.read_text(encoding="utf-8"))
                tcfg_changed = False
                if tcfg_obj.get("chat_template") != desired_tpl:
                    tcfg_obj["chat_template"] = desired_tpl
                    tcfg_changed = True
                for k in ("_name_or_path", "name_or_path"):
                    if k in tcfg_obj and _is_local_fs_path(tcfg_obj.get(k)):
                        tcfg_obj[k] = resolved_base
                        tcfg_changed = True
                if tcfg_changed:
                    tcfg_p.write_text(json.dumps(tcfg_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    if "tokenizer_config.json" not in patched_files:
                        patched_files.append("tokenizer_config.json")
            except (OSError, ValueError):
                pass

    readme_p = src_dir / "README.md"
    need_clean_readme = not readme_p.is_file() or not include_base_in_yaml
    if readme_p.is_file() and not need_clean_readme:
        try:
            existing_md = readme_p.read_text(encoding="utf-8", errors="replace")
            # TRL / PEFT `create_model_card()` embeds `/tmp/local_model_nvme` & `/cache/loras/...` in
            # `base_model:`, `model_name:`, and `- base_model:adapter:/tmp/local_model_nvme` YAML tags,
            # which Hugging Face's `/api/validate-yaml` rejects with HTTP 400!
            # Also upgrade our earlier minimal card if it lacks the `chat_template_kwargs` + `--tokenizer` guide.
            if any(
                bad in existing_md
                for bad in ("/tmp/", "/cache/", "/__modal/", "local_model_nvme", "base_model: []")
            ) or (
                "Post-trained from `" in existing_md and "## Chat Template Switches" not in existing_md
            ):
                need_clean_readme = True
        except OSError:
            need_clean_readme = True

    if need_clean_readme:
        readme_p.write_text(
            _build_clean_hf_model_card(
                repo_label=repo_target or adapter_slug,
                slug=adapter_slug,
                chosen_kind=chosen_kind,
                resolved_base=resolved_base,
                include_base_in_yaml=include_base_in_yaml,
            ),
            encoding="utf-8",
        )
        patched_files.append("README.md")

    return {"resolvedBase": resolved_base, "patchedFiles": patched_files}


def _upload_sanitized_dir_to_hub(
    *,
    api: Any,
    src_dir: Path,
    repo_target: str,
    chosen_kind: str,
    slug: str,
    resolved_base: str,
    private: bool,
    total_gib: float,
    lora_meta_dir: Path | None = None,
) -> None:
    import inspect as _insp_hub

    def _do_upload() -> None:
        if chosen_kind == "merged" and hasattr(api, "upload_large_folder") and total_gib >= 15.0:
            ulf_params = set(_insp_hub.signature(api.upload_large_folder).parameters.keys())
            ulf_kw: dict[str, Any] = {
                "repo_id": repo_target,
                "repo_type": "model",
                "folder_path": str(src_dir),
            }
            if "private" in ulf_params:
                ulf_kw["private"] = bool(private)
            if "ignore_patterns" in ulf_params:
                ulf_kw["ignore_patterns"] = HUB_UPLOAD_IGNORE_PATTERNS
            api.upload_large_folder(**ulf_kw)
        else:
            api.upload_folder(
                repo_id=repo_target,
                repo_type="model",
                folder_path=str(src_dir),
                commit_message=f"baffle forge upload {slug} ({chosen_kind})",
                ignore_patterns=HUB_UPLOAD_IGNORE_PATTERNS,
            )

    try:
        _do_upload()
    except ValueError as val_err:
        # Defensive fallback: if `base_model` itself was a private/unlisted Hub ID rejected by `/api/validate-yaml`,
        # rewrite `README.md` keeping `base_model` in Markdown body only (omitting YAML key) and retry immediately!
        if "Invalid metadata in README.md" in str(val_err) and "base_model" in str(val_err):
            _sanitize_checkpoint_hub_metadata(
                src_dir,
                canonical_base_repo=resolved_base,
                chosen_kind=chosen_kind,
                adapter_slug=slug,
                repo_target=repo_target,
                lora_meta_dir=lora_meta_dir,
                include_base_in_yaml=False,
            )
            _do_upload()
        else:
            raise


@app.function(
    image=cache_image,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": hf_vol},
    timeout=14400,
)
def push_existing_checkpoint_to_hub(
    adapter_name: str,
    repo_id: str,
    base_model: str = "",
    hf_token: str = "",
    artifact: str = "auto",
    private: bool = True,
) -> dict:
    """Zero-GPU datacenter-to-HuggingFace Hub uploader (`HF_XET_HIGH_PERFORMANCE=1`, 5-10 Gbps).

    Uploads an already-merged `/cache/merged/<adapter_name>` checkpoint (or `/cache/loras/<adapter_name>`
    when `artifact == "lora"`) directly from the Modal `baffle-hf-cache` Volume on an 8-core CPU node
    without allocating or paying for a B200/B300 GPU!
    """
    from huggingface_hub import HfApi

    t0 = time.monotonic()
    hf_vol.reload()

    eff_tok = (hf_token or os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")).strip()
    if not eff_tok:
        raise ValueError("Hugging Face upload requires HF_TOKEN / BAFFLE_HF_TOKEN (in ~/.baffle/.env or environment)")

    slug = adapter_name.strip()
    repo_target = repo_id.strip()
    if not repo_target or "/" not in repo_target:
        raise ValueError(f"Expected Hugging Face repo_id in '<namespace>/<repo>' format, got '{repo_target}'")

    merged_dir = Path(f"/cache/merged/{slug}")
    lora_dir = Path(f"/cache/loras/{slug}")
    art = (artifact or "auto").strip().lower()

    if art == "lora":
        src_dir = lora_dir
        chosen_kind = "lora"
    elif art == "merged":
        src_dir = merged_dir
        chosen_kind = "merged"
    else:
        if merged_dir.is_dir() and any(merged_dir.glob("*.safetensors")):
            src_dir = merged_dir
            chosen_kind = "merged"
        else:
            src_dir = lora_dir
            chosen_kind = "lora"

    if not src_dir.is_dir():
        avail_merged = sorted(p.name for p in Path("/cache/merged").iterdir() if p.is_dir()) if Path("/cache/merged").is_dir() else []
        avail_loras = sorted(p.name for p in Path("/cache/loras").iterdir() if p.is_dir()) if Path("/cache/loras").is_dir() else []
        raise FileNotFoundError(
            f"Checkpoint '{slug}' ({chosen_kind}) not found at {src_dir}. "
            f"Available merged={avail_merged}, loras={avail_loras}"
        )

    san = _sanitize_checkpoint_hub_metadata(
        src_dir,
        canonical_base_repo=base_model,
        chosen_kind=chosen_kind,
        adapter_slug=slug,
        repo_target=repo_target,
        lora_meta_dir=lora_dir,
    )
    if san["patchedFiles"]:
        print(
            f"[baffle-forge] Sanitized local NVMe paths -> '{san['resolvedBase']}' in {san['patchedFiles']}",
            flush=True,
        )
        hf_vol.commit()

    total_bytes = sum(
        f.stat().st_size
        for f in src_dir.rglob("*")
        if f.is_file()
        and not any(part in HUB_UPLOAD_IGNORE_DIRS for part in f.relative_to(src_dir).parts)
        and ".tmp" not in f.name
    )
    total_gib = round(total_bytes / (1024**3), 2)

    api = HfApi(token=eff_tok)
    api.create_repo(repo_id=repo_target, repo_type="model", private=bool(private), exist_ok=True)
    print(
        f"[baffle-forge] Uploading {chosen_kind} '{src_dir}' ({total_gib} GiB, private={bool(private)}) -> https://huggingface.co/{repo_target} ...",
        flush=True,
    )

    _upload_sanitized_dir_to_hub(
        api=api,
        src_dir=src_dir,
        repo_target=repo_target,
        chosen_kind=chosen_kind,
        slug=slug,
        resolved_base=san["resolvedBase"],
        private=bool(private),
        total_gib=total_gib,
        lora_meta_dir=lora_dir,
    )

    elapsed = round(time.monotonic() - t0, 1)
    return {
        "mode": "push_only",
        "adapterName": slug,
        "artifact": chosen_kind,
        "sourceDir": str(src_dir),
        "totalGiB": total_gib,
        "hubRepo": repo_target,
        "private": bool(private),
        "url": f"https://huggingface.co/{repo_target}",
        "elapsedSec": elapsed,
        "costUsd": 0.0,
    }


def _unpack_jsonl_arg(val: str | bytes) -> list[dict]:
    if not val:
        return []
    if isinstance(val, str) and val.startswith("VOL_GZ:"):
        vol_path = Path(val[len("VOL_GZ:") :])
        try:
            hf_vol.reload()
        except Exception:
            pass
        gz_bytes = vol_path.read_bytes()
        try:
            vol_path.unlink(missing_ok=True)
        except Exception:
            pass
        raw_str = gzip.decompress(gz_bytes).decode("utf-8")
    else:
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
_COT_CODE_SPAN_MASK_RE = re.compile(r"`{3,}[\s\S]*?`{3,}|`[^`\n]+`")
_ABORTED_DRAFT_IN_COT_RE = re.compile(
    r"<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜|```(?:da_ops|bf_ops|dr_ops|bl_ops)\b|--(?:davai|baffle|davag|blenderbot):|\"ops\"\s*:\s*\[",
    re.IGNORECASE,
)
_UNQUOTED_COT_CLOSE_RE = re.compile(r"</think>|<ctrl2>", re.IGNORECASE)
_UNQUOTED_COT_ANY_TAG_RE = re.compile(r"</?think>|<ctrl[12]>", re.IGNORECASE)
_UNQUOTED_COT_BLEED_RE = re.compile(
    r"<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜",
    re.IGNORECASE,
)


def _sanitize_cot_text(raw_cot: str) -> str:
    """Scrub unquoted nested `</think>` + aborted `<da_ops`/`<bf_ops` drafts inside `reasoning_content`."""
    s = str(raw_cot or "").strip()
    if not s:
        return ""
    spans: list[str] = []

    def _mask(m: re.Match[str]) -> str:
        tok = f"\x00CSPAN_{len(spans)}\x00"
        spans.append(m.group(0))
        return tok

    def _unmask(val: str) -> str:
        cur = val
        while "\x00CSPAN_" in cur:
            cur = re.sub(r"\x00CSPAN_(\d+)\x00", lambda mm: spans[int(mm.group(1))], cur)
        return cur

    masked = _COT_CODE_SPAN_MASK_RE.sub(_mask, s)
    masked = re.sub(r"^(?:<think>|<ctrl1>)\s*", "", masked, flags=re.IGNORECASE)
    m_close = _UNQUOTED_COT_CLOSE_RE.search(masked)
    if m_close:
        pre = masked[: m_close.start()].strip()
        post = masked[m_close.end() :].strip()
        if _ABORTED_DRAFT_IN_COT_RE.search(_unmask(post)):
            masked = pre
        else:
            clean_post = _UNQUOTED_COT_ANY_TAG_RE.sub("", post).strip()
            masked = f"{pre}\n{clean_post}".strip() if (pre and clean_post) else (pre or clean_post)
    masked = _UNQUOTED_COT_ANY_TAG_RE.sub("", masked)
    m_bleed = _UNQUOTED_COT_BLEED_RE.search(masked)
    if m_bleed:
        masked = masked[: m_bleed.start()].strip()
    return _unmask(masked).strip()


def _split_inline_cot(text: str) -> tuple[str, str]:
    extracted: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        body = (m.group(1) or m.group(2) or "").strip()
        if body:
            extracted.append(body)
        return ""

    cleaned = _INLINE_COT_SPAN_RE.sub(_sub, str(text or "")).strip()
    return cleaned, "\n".join(extracted).strip()


def _is_tool_observation_user_turn(content: str) -> bool:
    """Return True when a `role == 'user'` turn is a harness `bf_results` / `da_results` observation
    rather than a new human prompt (so intra-episode `reasoning_content` is retained across tool steps!).
    """
    s = str(content or "").lstrip()
    return (
        ("```bf_results" in s)
        or ("```da_results" in s)
        or s.startswith("Results of your da_ops batch")
        or s.startswith("Results of your bf_ops batch")
    )


def _apply_cot_mode_to_messages(
    messages: list[dict[str, Any]],
    cot_mode: str = "strip",
    *,
    pad_missing_cot: bool = False,
    force_empty_think: bool = False,
    native_reasoning_field: bool = False,
    family_name: str = "",
) -> list[dict[str, Any]]:
    """Project stored `reasoning_content` / inline `<think>` according to train-time `cot_mode` (`strip` | `keep`).

    - `strip` (default): strips any `<think>...</think>` / `<ctrl1>...<ctrl2>` from assistant `content` and
      drops `reasoning_content` so training supervises 100% direct answers/ops with zero CoT token overhead.
    - `keep`: strips historical CoT on earlier turns (`clear_thinking` KV hygiene) and wraps the final
      assistant turn's `reasoning_content` (or inline `<think>`) as `<think>\\n...\\n</think>\\n<body>`.
      When `pad_missing_cot=True` (used on `<think>`-aligned RL models like `Ripple-65B-Preview` for harvested
      `davai` sessions lacking raw provider CoT) or `force_empty_think=True` (explicit `enable_thinking: false`
      zero-CoT conditioning rows, matching runtime `add_generation_prompt` `<think>\\n\\n</think>\\n` prefill),
      wraps the final turn with `<think>\\n\\n</think>\\n` so the trainer masks those prefix tokens (`-100`)
      and supervises ONLY the post-`</think>` body!
    - `native_reasoning_field=True` (`deepseek_frontier` / `DeepSeek-V4.1-Flash-1214`, `ds1214_agent.md` §4.2):
      `1214`'s Jinja template natively wraps `m.reasoning_content` in `<think>...</think>` before emitting
      `m.content`. Stuffing `<think>...</think>` into `content` would render `<｜Assistant｜><think></think><think>...`!
      Instead, keeps `content = clean_body` and populates `reasoning_content` on active-episode turns
      (`i > last_human_user_idx`, ignoring `bf_results` / `da_results` tool observations) while pruning prior
      human episodes automatically!
    """
    mode = str(cot_mode or "strip").strip().lower()
    last_asst_idx = -1
    last_human_user_idx = -1
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        r_i = m.get("role")
        if r_i == "assistant":
            last_asst_idx = i
        elif r_i == "user" and not _is_tool_observation_user_turn(str(m.get("content") or "")):
            last_human_user_idx = i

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
        cot_text = _sanitize_cot_text(stored_cot or inline_cot)
        body_out = clean_body or raw_content.strip()

        if native_reasoning_field:
            msg_out: dict[str, Any] = {"role": "assistant", "content": body_out}
            if i == last_asst_idx and force_empty_think:
                msg_out["reasoning_content"] = ""
                if family_name == "muse_glimmer":
                    msg_out["empty_self_channel"] = True
            elif mode == "keep" and i > last_human_user_idx:
                if cot_text:
                    msg_out["reasoning_content"] = cot_text
                elif i == last_asst_idx and pad_missing_cot:
                    msg_out["reasoning_content"] = ""
                    if family_name == "muse_glimmer":
                        msg_out["empty_self_channel"] = True
            out.append(msg_out)
            continue

        if i == last_asst_idx and force_empty_think and body_out:
            final_content = f"<think>\n\n</think>\n{body_out}"
        elif mode == "keep" and i == last_asst_idx:
            if cot_text:
                final_content = f"<think>\n{cot_text}\n</think>\n{clean_body}" if clean_body else f"<think>\n{cot_text}\n</think>"
            elif pad_missing_cot and body_out:
                final_content = f"<think>\n\n</think>\n{body_out}"
            else:
                final_content = body_out
        else:
            final_content = body_out
        out.append({"role": "assistant", "content": final_content})
    return out


def _row_requires_final_turn_only_loss_mask(
    row: dict[str, Any],
    cot_mode: str = "strip",
    *,
    native_reasoning_field: bool = False,
) -> tuple[bool, int]:
    """Return `(needs_final_only, num_assistant_turns)` for SFT response-only masking.

    Masks historical assistant turns (`0 .. k-1`) to `-100` whenever:
      1. `cot_mode == "keep"` on a multi-turn trajectory whose earlier assistant turns had `<think>` /
         `reasoning_content` stripped (either `native_reasoning_field=False`, prior completed human episodes
         exist before `last_human_user_idx`, or any intermediate assistant turn lacks banked CoT),
      2. any historical turn contains an `[…omitted for context…]` compaction stub, OR
      3. the row is a Turn-2 CoW sandbox recovery trajectory (`tx-sandbox-recovery` tag or `:live_turn2` source),
         whose Turn-1 assistant message is an intentionally broken sandbox error even under `cot_mode == "strip"`!

    When `native_reasoning_field=True` (`muse_glimmer` `to=self`, `deepseek_frontier` `<think>`) and every
    assistant turn in the active tool-observation episode (`i > last_human_user_idx`) carries non-empty
    `reasoning_content`, `_apply_cot_mode_to_messages` retains CoT on ALL turns — keeping `needs_final_only=False`
    supervises the complete multi-step `shell` + `bf_ops` + `tx` verification loop without CoT-dropout bias!
    """
    raw_msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
    asst_msgs = [m for m in raw_msgs if m.get("role") == "assistant"]
    if len(asst_msgs) <= 1:
        return False, len(asst_msgs)
    has_stub = any("omitted for context" in str(m.get("content") or "") for m in asst_msgs[:-1])
    tags = row.get("tags") or []
    src = str(row.get("source") or "")
    is_sandbox_recovery = (
        (isinstance(tags, list) and "tx-sandbox-recovery" in tags)
        or src.endswith(":live_turn2")
        or "ro-turn2-recovery-" in src
    )
    if has_stub or is_sandbox_recovery:
        return True, len(asst_msgs)
    is_keep = str(cot_mode or "strip").lower() == "keep"
    if not is_keep:
        return False, len(asst_msgs)
    if native_reasoning_field:
        last_human_user_idx = -1
        for i, m in enumerate(raw_msgs):
            if m.get("role") == "user" and not _is_tool_observation_user_turn(str(m.get("content") or "")):
                last_human_user_idx = i
        all_active_have_cot = True
        for i, m in enumerate(raw_msgs):
            if m.get("role") != "assistant":
                continue
            if i <= last_human_user_idx:
                all_active_have_cot = False
                break
            _, inline_cot = _split_inline_cot(str(m.get("content") or ""))
            stored_cot = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            if not _sanitize_cot_text(stored_cot or inline_cot):
                all_active_have_cot = False
                break
        if all_active_have_cot:
            return False, len(asst_msgs)
    return True, len(asst_msgs)


_ZERO_MUTATION_REJECT_MARKERS: tuple[str, ...] = (
    "BATCH REJECTED",
    "[PROTOCOL_ERROR]",
    "[STALL_NUDGE]",
    "[EMPTY_THINKING_TURN]",
)
_OBS_OP_HEADER_RE = re.compile(r"^\[\d+\]\s+([A-Za-z0-9_.-]+)\b(.*)$")
_ZERO_MUTATION_FAILED_OPS = frozenset({"read", "list", "grep", "glob", "replace", "tx"})


def _is_all_failed_zero_mutation_obs(obs: str) -> bool:
    """Return True when a `bf_results` / `da_results` observation contains >=1 op result header and EVERY
    op in the batch was a zero-mutation failure (`read`/`list`/`grep`/`glob`/`replace`/`tx` `FAILED`),
    so SFT masks the failed path-guess assistant turn to `-100` while retaining causal recovery context.
    """
    if "```bf_results" not in obs and "```da_results" not in obs:
        return False
    op_headers = 0
    for raw_ln in obs.split("\n"):
        m = _OBS_OP_HEADER_RE.match(raw_ln.strip())
        if not m:
            continue
        op_headers += 1
        op_name = m.group(1).lower()
        rest = m.group(2).strip()
        if op_name not in _ZERO_MUTATION_FAILED_OPS or not rest.startswith("FAILED"):
            return False
    return op_headers > 0


def _find_rejected_assistant_turn_indices(row: dict[str, Any]) -> set[int]:
    """Identify 0-based assistant turn indices (`0 .. K-2`, never the final winning turn `K-1`) whose
    immediately following user observation indicates a rejected/aborted protocol or zero-mutation failed batch
    (`BATCH REJECTED`, `[PROTOCOL_ERROR]`, `[STALL_NUDGE]`, `[EMPTY_THINKING_TURN]`, or 100%-failed
    zero-mutation `read`/`list`/`grep`/`glob`/`replace`/`tx` path guesses).

    Masking these spans to `labels = -100` under full-episode multi-turn SFT (`native_reasoning_field=True`)
    keeps the recovery observation in KV context while ensuring zero positive gradient reinforces
    hallucinated paths or failed `replace`/`tx` attempts.
    """
    raw_msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
    total_asst = sum(1 for m in raw_msgs if m.get("role") == "assistant")
    if total_asst <= 1:
        return set()
    bad_indices: set[int] = set()
    asst_ord = 0
    for i, m in enumerate(raw_msgs):
        if m.get("role") != "assistant":
            continue
        if asst_ord < total_asst - 1 and i + 1 < len(raw_msgs):
            nxt = raw_msgs[i + 1]
            if isinstance(nxt, dict) and nxt.get("role") == "user":
                obs = str(nxt.get("content") or "")
                if any(marker in obs for marker in _ZERO_MUTATION_REJECT_MARKERS) or _is_all_failed_zero_mutation_obs(obs):
                    bad_indices.add(asst_ord)
        asst_ord += 1
    return bad_indices


def _compact_sft_messages_to_fit_context(
    messages: list[dict[str, Any]],
    max_seq_length: int = 32768,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Compact middle `bf_results` / `da_results` observations when a multi-turn trajectory would exceed
    `max_seq_length` and suffer right-truncation (cutting off the final winning patch & prose stop turn!).

    Returns `(compacted_messages, did_compact, fits_budget)`.
    Preserves `system`, the initial user goal, all assistant actions, and the final 2 exchanges verbatim.
    """
    max_chars = max(16000, int(max_seq_length * 2.85))
    hard_cap_chars = max(20000, int(max_seq_length * 3.35))

    def _msg_chars(m: dict[str, Any]) -> int:
        return len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or m.get("reasoning") or ""))

    def _tot_chars(arr: list[dict[str, Any]]) -> int:
        return sum(_msg_chars(x) for x in arr if isinstance(x, dict))

    cur = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    if _tot_chars(cur) <= max_chars or len(cur) <= 6:
        return cur, False, (_tot_chars(cur) <= hard_cap_chars)

    target_chars = int(max_chars * 0.80)
    protected_from = max(2, len(cur) - 4)  # protect system + user goal + final 2 exchanges
    did_compact = False

    for i in range(2, protected_from):
        if _tot_chars(cur) <= target_chars:
            break
        m = cur[i]
        txt = str(m.get("content") or "")
        if m.get("role") == "user" and ("```bf_results" in txt[:256] or "```da_results" in txt[:256]) and len(txt) > 900:
            hdrs = [
                "  " + ln[:140]
                for ln in txt.split("\n")
                if re.match(r"^\[\d+\]\s+\w+", ln.strip())
            ][:8]
            kb = max(1, round(len(txt) / 1024))
            m["content"] = (
                f"[earlier bf_results compacted to free context (~{kb} KB); re-read specific line ranges if needed]\n"
                + ("\n".join(hdrs) if hdrs else "  (op results omitted)")
            )
            did_compact = True

    for i in range(2, len(cur) - 1):
        if _tot_chars(cur) <= max_chars:
            break
        m = cur[i]
        txt = str(m.get("content") or "")
        if m.get("role") == "user" and len(txt) > 12000:
            m["content"] = f"{txt[:6000]}\n…[earlier observation output compacted]…\n{txt[-3000:]}"
            did_compact = True

    return cur, did_compact, (_tot_chars(cur) <= hard_cap_chars)


def _compute_sft_row_marginal_weight(
    row: dict[str, Any],
    *,
    needs_final_only: bool = False,
    rejected_turn_count: int = 0,
) -> float:
    """Compute per-row SFT importance & turn-mass normalization weight in `[0.15, 2.0]`.

    1. Honors explicit `row["sft_weight"]` when supplied by mix builders (`marginal-win=1.25`, `breadth-reserve=0.60`).
    2. Normalizes multi-turn supervised token mass by `1 / sqrt(K_supervised)` when all intermediate turns
       are supervised (`needs_final_only=False`), preventing 15-turn exploratory trajectories from exerting
       15x-20x the gradient pull of concise 1-turn RFT protocol/convergence examples.
    3. Boosts high-signal marginal / targeted-weakness rows (`marginal-win`, `anti-repetition`,
       `tx-sandbox-recovery`, `grounded-spec`, `weakness:*`) while down-weighting `breadth-reserve` / easy replay.
    """
    raw_msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
    total_asst = max(1, sum(1 for m in raw_msgs if m.get("role") == "assistant"))
    sup_turns = 1 if needs_final_only else max(1, total_asst - max(0, int(rejected_turn_count)))

    explicit_w = row.get("sft_weight")
    if isinstance(explicit_w, (int, float)) and not isinstance(explicit_w, bool) and explicit_w > 0:
        base_w = float(explicit_w)
    else:
        base_w = 1.0
        tags = {str(t) for t in (row.get("tags") or []) if t}
        if "marginal-win" in tags or any(t.startswith("weakness:") for t in tags):
            base_w *= 1.25
        elif tags.intersection({"anti-repetition", "tx-sandbox-recovery", "grounded-spec", "multihunk-edits-payload"}):
            base_w *= 1.15
        elif "breadth-reserve" in tags or "easy-replay" in tags:
            base_w *= 0.55

    turn_norm = 1.0 / (float(sup_turns) ** 0.5) if sup_turns > 1 else 1.0
    return round(min(2.0, max(0.15, base_w * turn_norm)), 4)


def _compute_weighted_marginal_sft_loss(
    raw_loss: Any,
    *,
    row_weight: Any = None,
    min_ce_margin: float = 0.18,
    num_items_in_batch: Any = None,
    n_valid_micro_tokens: int | None = None,
) -> Any:
    """Apply smooth marginality saturation + per-row turn-mass weight to SFT cross-entropy loss.

    CRITICAL (`num_items_in_batch` scaling invariance):
      Under `gradient_accumulation_steps > 1`, HF `Trainer` / TRL passes `num_items_in_batch` (total
      supervised tokens across ALL `G` micro-batches, e.g. `~20,000`) into `orig_compute_loss`, so
      `raw_loss` equals `(microbatch_token_nll_sum / num_items_in_batch)` rather than the micro-batch's
      per-token mean NLL. Comparing `raw_loss` directly against `min_ce_margin = 0.18` would attenuate
      concise 1-turn RFT rows (`~350` tokens -> `raw_loss ~= 0.01`) by 7.5x while giving 20-turn rows
      (`~7,000` tokens -> `raw_loss ~= 0.25`) full weight! Reconstructing true per-token mean NLL
      `det_l = raw_loss * (num_items_in_batch / n_valid_micro_tokens)` makes the marginality gate
      strictly length- and `grad_accum`-invariant.
    """
    import torch

    loss = raw_loss
    if row_weight is not None:
        if isinstance(row_weight, torch.Tensor):
            w_val = row_weight.to(device=loss.device, dtype=torch.float32).mean()
        else:
            w_val = torch.tensor(float(row_weight), device=loss.device, dtype=torch.float32)
        loss = loss * w_val.to(dtype=loss.dtype)

    if min_ce_margin and min_ce_margin > 0:
        det_l = raw_loss.detach().float()
        if num_items_in_batch is not None and n_valid_micro_tokens is not None and n_valid_micro_tokens > 0:
            n_tot = float(
                num_items_in_batch.detach().float().item()
                if isinstance(num_items_in_batch, torch.Tensor)
                else num_items_in_batch
            )
            if n_tot > 0:
                det_l = det_l * (n_tot / float(n_valid_micro_tokens))
        tau = max(0.06, float(min_ce_margin) * 0.5)
        gate = torch.sigmoid((det_l - float(min_ce_margin)) / tau).to(device=loss.device, dtype=loss.dtype)
        loss = loss * gate

    return loss


_SFT_COLLATOR_TENSOR_KEYS = frozenset(
    {"input_ids", "attention_mask", "labels", "token_type_ids", "position_ids"}
)


def _count_valid_shifted_labels(labels: Any) -> int | None:
    """Count non-`-100` target tokens in `labels` (using causal shift `labels[..., 1:]` for 2D batches)."""
    import torch

    if not isinstance(labels, torch.Tensor) or labels.numel() == 0:
        return None
    shifted = labels[..., 1:] if labels.ndim >= 2 and labels.shape[-1] > 1 else labels
    cnt = int((shifted != -100).sum().item())
    if cnt <= 0:
        cnt = int((labels != -100).sum().item())
    return cnt if cnt > 0 else None


def _install_weighted_marginal_sft_loss(
    sft_trainer: Any,
    row_weights: list[float],
    *,
    min_ce_margin: float = 0.18,
) -> dict[str, Any]:
    """Attach per-row `sft_weight` routing + smooth SFT marginality gating onto `SFTTrainer` without
    exposing extra keys to `model(**inputs)` or letting `Trainer._remove_unused_columns` strip `sft_weight`.
    """
    import torch

    ds = getattr(sft_trainer, "train_dataset", None)
    if ds is not None and len(row_weights) == len(ds) and hasattr(ds, "add_column"):
        # Prune raw text/metadata columns before disabling `remove_unused_columns` so `sft_weight`
        # survives `get_train_dataloader()` without leaking string columns into `DataCollatorForSeq2Seq`.
        if hasattr(ds, "remove_columns"):
            stale_cols = [
                c for c in ds.column_names if c not in _SFT_COLLATOR_TENSOR_KEYS and c != "sft_weight"
            ]
            if stale_cols:
                ds = ds.remove_columns(stale_cols)
        if "sft_weight" not in ds.column_names:
            ds = ds.add_column("sft_weight", [float(w) for w in row_weights])
        sft_trainer.train_dataset = ds

    tr_args = getattr(sft_trainer, "args", None)
    if tr_args is not None and hasattr(tr_args, "remove_unused_columns"):
        tr_args.remove_unused_columns = False

    orig_collator = getattr(sft_trainer, "data_collator", None)
    if callable(orig_collator):
        def _sft_weighted_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
            ws: list[float] = []
            clean_feats: list[dict[str, Any]] = []
            for feat in features:
                if isinstance(feat, dict):
                    ws.append(float(feat.get("sft_weight", 1.0)))
                    clean_feats.append(
                        {
                            k: v
                            for k, v in feat.items()
                            if k != "sft_weight" and not isinstance(v, str)
                        }
                    )
                else:
                    ws.append(1.0)
                    clean_feats.append(feat)
            batch = orig_collator(clean_feats)
            if isinstance(batch, dict):
                batch["_baffle_sft_weight"] = torch.tensor(ws, dtype=torch.float32)
            return batch

        sft_trainer.data_collator = _sft_weighted_collator

    orig_compute_loss = sft_trainer.compute_loss

    def _wrapped_sft_compute_loss(model_arg: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        w_t = inputs.pop("_baffle_sft_weight", None) if isinstance(inputs, dict) else None
        n_micro = _count_valid_shifted_labels(inputs.get("labels")) if isinstance(inputs, dict) else None
        num_items = kwargs.get("num_items_in_batch")
        if num_items is None and len(args) >= 2:
            num_items = args[1]
        ret_out = bool(kwargs.get("return_outputs", False))
        res = orig_compute_loss(model_arg, inputs, *args, **kwargs)
        if ret_out and isinstance(res, tuple):
            raw_l, outs = res[0], res[1]
            adj_l = _compute_weighted_marginal_sft_loss(
                raw_l,
                row_weight=w_t,
                min_ce_margin=min_ce_margin,
                num_items_in_batch=num_items,
                n_valid_micro_tokens=n_micro,
            )
            return (adj_l, outs, *res[2:])
        return _compute_weighted_marginal_sft_loss(
            res,
            row_weight=w_t,
            min_ce_margin=min_ce_margin,
            num_items_in_batch=num_items,
            n_valid_micro_tokens=n_micro,
        )

    sft_trainer.compute_loss = _wrapped_sft_compute_loss
    return {"installed": True, "rows": len(row_weights), "minCeMargin": min_ce_margin}


def _apply_cot_mode_to_dpo_row(
    row: dict[str, Any],
    cot_mode: str = "strip",
    *,
    family_name: str = "",
) -> tuple[list[dict[str, Any]], str, str]:
    mode = str(cot_mode or "strip").strip().lower()
    is_muse = family_name == "muse_glimmer"
    prompt_msgs = _apply_cot_mode_to_messages(
        row.get("prompt") or [],
        "keep" if (is_muse and mode == "keep") else "strip",
        native_reasoning_field=is_muse,
        family_name=family_name,
    )
    raw_chosen = str(row.get("chosen") or "")
    raw_rejected = str(row.get("rejected") or "")
    failure_mode = str(row.get("failureMode") or "")
    clean_chosen, inline_cot = _split_inline_cot(raw_chosen)
    chosen_cot = _sanitize_cot_text(str(row.get("chosenReasoning") or "").strip() or inline_cot)
    if is_muse:
        clean_rej, rej_cot = _split_inline_cot(raw_rejected)
        rej_body = (clean_rej or raw_rejected).lstrip()
        chosen_body = clean_chosen or raw_chosen
        if mode == "keep" and chosen_cot:
            # Prompt with `add_generation_prompt=True, enable_thinking=True` ends at `<|start|>assistant`;
            # emit identical ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` prefix
            # on both `chosen` and `rejected` so DPO log-ratios cancel across reasoning tokens!
            muse_cot_esc = chosen_cot.replace("<|", "< |")
            cot_prefix = f" to=self<|message|>{muse_cot_esc}<|eom|><|start|>assistant to=user<|message|>"
            chosen_out = f"{cot_prefix}{chosen_body}"
            if failure_mode != "leaked-cot-think-tag" and not rej_cot:
                rejected_out = f"{cot_prefix}{rej_body}"
            else:
                eff_rc = _sanitize_cot_text(rej_cot).replace("<|", "< |")
                rejected_out = (
                    f" to=self<|message|>{eff_rc}<|eom|><|start|>assistant to=user<|message|>{rej_body}"
                    if eff_rc and failure_mode != "leaked-cot-think-tag"
                    else f"{cot_prefix}{raw_rejected.lstrip()}"
                )
        else:
            # Prompt with `add_generation_prompt=True, enable_thinking=False` pre-opens
            # `<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>`.
            chosen_out = chosen_body
            rejected_out = raw_rejected if failure_mode == "leaked-cot-think-tag" else (clean_rej or raw_rejected)
        return prompt_msgs, chosen_out, rejected_out
    if mode == "keep" and chosen_cot:
        cot_prefix = f"<think>\n{chosen_cot}\n</think>\n"
        chosen_out = f"{cot_prefix}{clean_chosen}" if clean_chosen else f"<think>\n{chosen_cot}\n</think>"
        # Share the identical `<think>...</think>` prefix onto CoT-less `rejected` variants (except
        # `leaked-cot-think-tag`, which explicitly tests malformed `</think>` leakage) so the DPO
        # log-ratio `log pi(y_w|x) - log pi(y_l|x)` cancels to exact 0 across reasoning tokens and
        # never trains the policy to game `<think>` presence or CoT length asymmetry!
        _, rej_cot = _split_inline_cot(raw_rejected)
        if (
            failure_mode != "leaked-cot-think-tag"
            and not rej_cot
            and "<think>" not in raw_rejected
            and "</think>" not in raw_rejected
        ):
            rejected_out = f"{cot_prefix}{raw_rejected.lstrip()}"
        else:
            rejected_out = raw_rejected
    else:
        chosen_out = clean_chosen or raw_chosen
        if mode != "keep" and failure_mode != "leaked-cot-think-tag":
            clean_rej, _ = _split_inline_cot(raw_rejected)
            rejected_out = clean_rej or raw_rejected
        else:
            rejected_out = raw_rejected
    return prompt_msgs, chosen_out, rejected_out


DPO_FAILURE_MODE_WEIGHTS: dict[str, float] = {
    "shared-cot-minimal-repair": 1.0,
    "real-session-inline-json": 1.0,
    "distill-inline-json": 1.0,
    "native-tool-bleed": 1.0,
    "distill-native-tool-bleed": 1.0,
    "unclosed-payload": 0.95,
    "distill-invalid_bf_ops_schema": 0.85,
    "hallucinated-field": 0.75,
    "inline-json-escaping": 0.75,
    "inline-json-mega-write": 0.70,
    "leaked-cot-think-tag": 0.70,
    "code-mode-missed-tx-opportunity": 0.95,
    "distill-code-mode-missed-tx-opportunity": 0.95,
    "distill-missed-tx-opportunity": 0.95,
    "code-mode-async-or-ambient-api": 0.95,
    "tx-when-code-mode-disabled": 0.95,
    "code-mode-inline-json-code": 0.92,
    "code-mode-read-string-not-array": 0.92,
    "grep-missing-regex-flag": 0.90,
    "code-mode-context-bloat-dump": 0.80,
    "missing-next-steps-runargs": 0.35,
    "distill-missing-next-steps-runargs": 0.35,
    "base-runon-user-turn": 0.65,
    "unnecessary-ops-on-chat": 0.30,
    "distill-ok": 0.30,
    "hesitant-prose-no-op": 0.25,
    "distill-hesitant-prose-no-op": 0.25,
}


def _compute_dpo_pair_weight(row: dict[str, Any], family_spec: Any = None) -> float:
    """Compute per-pair importance weight `w_i` in `[0.05, 2.0]` for Robust DPO.

    Down-weights noisy behavioral/style heuristics (`hesitant-prose-no-op=0.25`, `unnecessary-ops-on-chat=0.30`,
    `distill-ok=0.20..0.55`) and adjusts `base-runon-user-turn` by whether the target checkpoint is a pure
    base model (`0.85`) vs already EOS-aligned instruct checkpoint (`0.35`).
    """
    mode = str(row.get("failureMode") or "").strip()
    is_base_ckpt = bool(getattr(family_spec, "inject_sovereign_chatml", False)) if family_spec is not None else False

    if mode == "base-runon-user-turn" and family_spec is not None:
        return 0.85 if is_base_ckpt else 0.35

    explicit_w = row.get("weight")
    if isinstance(explicit_w, (int, float)) and not isinstance(explicit_w, bool) and explicit_w > 0:
        return round(min(2.0, max(0.05, float(explicit_w))), 4)

    w = DPO_FAILURE_MODE_WEIGHTS.get(mode)
    if w is None and mode.startswith("onpolicy:"):
        reason_tail = mode[len("onpolicy:") :].lower()
        if any(
            k in reason_tail
            for k in (
                "tx execution failed",
                "tx syntax/async error",
                "tx references unavailable",
                "used inline escaped",
                "unterminated",
                "emitted 2 ",
                "needed parser recovery",
            )
        ):
            w = 0.95
        elif "missed code mode opportunity" in reason_tail or "emitted forbidden op" in reason_tail:
            w = 0.85
        elif "hallucinated/forbidden token" in reason_tail:
            w = 0.75
        elif "hesitated / emitted prose only" in reason_tail:
            w = 0.25
        elif "missing required grounded token" in reason_tail:
            w = 0.20
    if w is None:
        w = 0.75 if mode.startswith("distill-") else 0.65
    if mode == "distill-ok":
        gap = row.get("scoreGap")
        if isinstance(gap, (int, float)) and gap > 0:
            w = min(0.55, max(0.20, float(gap) * 1.1))
    return round(min(2.0, max(0.05, float(w))), 4)


def _order_and_weight_dpo_rows(
    rows: list[dict[str, Any]],
    family_spec: Any = None,
) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Stratify & interleave DPO pairs across `(failureMode, source)` buckets and attach calibrated weights `w_i`.

    Why two-level stratification (`failureMode` outer round-robin, `source` inner round-robin) is critical:
      In a 4,000-pair corpus where 900 `inline-json` pairs all carry `w=1.0`, sorting purely by `w` puts all
      900 `inline-json` pairs ahead of `w=0.95` `code-mode-*` and `w=0.70` `missing-next-steps-runargs` pairs,
      so a 15-30 step (`60-120` pair) DPO burst visits ZERO `code-mode` or `engineer` pairs!
      Stratifying across `failureMode` queues ordered by top weight guarantees EVERY mini-batch visits every
      structural, Code-Mode (`tx`), regex-grep, and Engineer Next-Steps failure mode in balanced proportion!
    """
    if not rows:
        return [], [], {"meanWeight": 0.0, "minWeight": 0.0, "maxWeight": 0.0, "tiers": {}}

    all_sources: set[str] = set()
    by_mode_source: dict[str, dict[str, list[tuple[float, int, dict[str, Any]]]]] = {}
    for idx, r in enumerate(rows):
        w = _compute_dpo_pair_weight(r, family_spec)
        mode_key = str(r.get("failureMode") or "unspecified").strip() or "unspecified"
        src = str(r.get("source") or f"row:{idx}")
        all_sources.add(src)
        by_mode_source.setdefault(mode_key, {}).setdefault(src, []).append((w, idx, r))

    # Build a source-interleaved queue inside each `failureMode`
    mode_queues: dict[str, list[tuple[float, int, dict[str, Any]]]] = {}
    for mode_key, src_map in by_mode_source.items():
        for items in src_map.values():
            items.sort(key=lambda t: (-t[0], t[1]))
        ordered_srcs = sorted(src_map.keys(), key=lambda s: (-src_map[s][0][0], src_map[s][0][1]))
        mq: list[tuple[float, int, dict[str, Any]]] = []
        r_i = 0
        while True:
            progressed = False
            for s in ordered_srcs:
                sq = src_map[s]
                if r_i < len(sq):
                    mq.append(sq[r_i])
                    progressed = True
            if not progressed:
                break
            r_i += 1
        if mq:
            mode_queues[mode_key] = mq

    # Order failure-mode queues by highest weight (tie-breaking on earliest discovery index)
    ordered_modes = sorted(
        mode_queues.keys(),
        key=lambda m: (-mode_queues[m][0][0], mode_queues[m][0][1]),
    )

    interleaved_rows: list[dict[str, Any]] = []
    interleaved_weights: list[float] = []
    tiers = {"high_structural": 0, "mid_schema": 0, "low_behavioral": 0}

    round_idx = 0
    while True:
        added_any = False
        for m in ordered_modes:
            q = mode_queues[m]
            if round_idx < len(q):
                w, _, r = q[round_idx]
                interleaved_rows.append(r)
                interleaved_weights.append(w)
                if w >= 0.9:
                    tiers["high_structural"] += 1
                elif w >= 0.5:
                    tiers["mid_schema"] += 1
                else:
                    tiers["low_behavioral"] += 1
                added_any = True
        if not added_any:
            break
        round_idx += 1

    summary = {
        "meanWeight": round(sum(interleaved_weights) / len(interleaved_weights), 4),
        "minWeight": round(min(interleaved_weights), 4),
        "maxWeight": round(max(interleaved_weights), 4),
        "uniqueSources": len(all_sources),
        "uniqueModes": len(ordered_modes),
        "tiers": tiers,
    }
    return interleaved_rows, interleaved_weights, summary


def _compute_weighted_marginal_dpo_losses(
    raw_losses: Any,
    chosen_rewards: Any,
    rejected_rewards: Any,
    *,
    live_chosen_rewards: Any = None,
    pair_weights: Any = None,
    max_margin: float = 1.5,
    chosen_floor_weight: float = 0.25,
) -> Any:
    """Apply 3-way anti-collapse weighting to per-example Robust DPO losses:

    1. `pair_weights` (`w_i`): scales each pair by failure-mode reliability (`1.0` real/bleed vs `0.25` hesitation).
    2. Smooth marginality gate (`sigmoid((max_margin - margin_i) / tau)`): smoothly attenuates gradient push
       on individual pairs whose detached margin `chosen_r - rejected_r` has already cleared `max_margin`,
       preventing easy synthetic pairs from dominating updates and over-rotating LoRA weights.
    3. Live chosen-reward floor (`chosen_floor_weight * relu(-live_chosen_r - 0.05)^2`): penalizes log-prob
       squeezing whenever `pi_theta(chosen)` drops below `pi_ref(chosen)`.
    """
    import torch
    import torch.nn.functional as F

    losses = raw_losses
    if pair_weights is not None:
        w = pair_weights.to(device=losses.device, dtype=losses.dtype).view(-1)
        if w.numel() == losses.numel():
            losses = losses * w

    if max_margin and max_margin > 0:
        margins = (chosen_rewards.detach() - rejected_rewards.detach()).to(device=losses.device, dtype=torch.float32)
        tau = max(0.25, float(max_margin) * 0.25)
        margin_gate = torch.sigmoid((float(max_margin) - margins) / tau).to(dtype=losses.dtype)
        losses = losses * margin_gate

    active_chosen = live_chosen_rewards if live_chosen_rewards is not None else chosen_rewards
    if chosen_floor_weight and chosen_floor_weight > 0 and active_chosen is not None:
        squeeze_pen = float(chosen_floor_weight) * F.relu(-active_chosen - 0.05).pow(2).to(
            device=losses.device, dtype=losses.dtype
        )
        if squeeze_pen.numel() == losses.numel():
            losses = losses + squeeze_pen

    return losses


def _install_weighted_marginal_dpo_loss(
    dpo_trainer: Any,
    *,
    beta: float = 0.35,
    max_margin: float = 1.5,
    chosen_floor_weight: float = 0.25,
) -> dict[str, Any]:
    """Attach per-pair `dpo_weight` routing + smooth marginality saturation onto a `DPOTrainer` instance
    without altering `batch` keys seen by TRL or Unsloth's `PatchDPOTrainer`.
    """
    import torch

    weight_by_fp: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    ds = getattr(dpo_trainer, "train_dataset", None)
    if ds is not None and hasattr(ds, "column_names") and "dpo_weight" in ds.column_names:
        cols = set(ds.column_names)
        c_col = "chosen_input_ids" if "chosen_input_ids" in cols else ("input_ids_chosen" if "input_ids_chosen" in cols else "")
        r_col = "rejected_input_ids" if "rejected_input_ids" in cols else ("input_ids_rejected" if "input_ids_rejected" in cols else "")
        if c_col and r_col:
            for item in ds:
                ck = tuple(int(x) for x in (item.get(c_col) or ())[-20:])
                rk = tuple(int(x) for x in (item.get(r_col) or ())[-20:])
                weight_by_fp[(ck, rk)] = float(item.get("dpo_weight", 1.0))

    orig_collator = getattr(dpo_trainer, "data_collator", None)
    if callable(orig_collator):
        def _weighted_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
            ws: list[float] = []
            clean_features: list[dict[str, Any]] = []
            for feat in features:
                if isinstance(feat, dict):
                    if "dpo_weight" in feat:
                        ws.append(float(feat["dpo_weight"]))
                        clean_features.append({k: v for k, v in feat.items() if k != "dpo_weight"})
                    else:
                        ck_raw = feat.get("chosen_input_ids") or feat.get("input_ids_chosen") or ()
                        rk_raw = feat.get("rejected_input_ids") or feat.get("input_ids_rejected") or ()
                        fp = (tuple(int(x) for x in ck_raw[-20:]), tuple(int(x) for x in rk_raw[-20:]))
                        ws.append(weight_by_fp.get(fp, 1.0))
                        clean_features.append(feat)
                else:
                    ws.append(1.0)
                    clean_features.append(feat)
            batch = orig_collator(clean_features)
            if isinstance(batch, dict):
                batch["_baffle_dpo_weight"] = torch.tensor(ws, dtype=torch.float32)
            return batch

        dpo_trainer.data_collator = _weighted_collator

    dpo_trainer._baffle_active_weights = None
    dpo_trainer._baffle_dpo_loss_called = False

    if hasattr(dpo_trainer, "dpo_loss") and callable(dpo_trainer.dpo_loss):
        orig_dpo_loss = dpo_trainer.dpo_loss

        def _wrapped_dpo_loss(
            policy_chosen_logps: Any,
            policy_rejected_logps: Any,
            reference_chosen_logps: Any,
            reference_rejected_logps: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            dpo_trainer._baffle_dpo_loss_called = True
            raw_losses, chosen_rewards, rejected_rewards = orig_dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps,
                *args,
                **kwargs,
            )
            live_chosen = float(beta) * (
                policy_chosen_logps - reference_chosen_logps.to(policy_chosen_logps.device).detach()
            )
            adj_losses = _compute_weighted_marginal_dpo_losses(
                raw_losses,
                chosen_rewards,
                rejected_rewards,
                live_chosen_rewards=live_chosen,
                pair_weights=getattr(dpo_trainer, "_baffle_active_weights", None),
                max_margin=max_margin,
                chosen_floor_weight=chosen_floor_weight,
            )
            return adj_losses, chosen_rewards, rejected_rewards

        dpo_trainer.dpo_loss = _wrapped_dpo_loss

    if hasattr(dpo_trainer, "get_batch_loss_metrics") and callable(dpo_trainer.get_batch_loss_metrics):
        orig_gblm = dpo_trainer.get_batch_loss_metrics

        def _wrapped_gblm(model_arg: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            w_t = batch.pop("_baffle_dpo_weight", None) if isinstance(batch, dict) else None
            dpo_trainer._baffle_active_weights = w_t
            dpo_trainer._baffle_dpo_loss_called = False
            try:
                loss, metrics = orig_gblm(model_arg, batch, *args, **kwargs)
                # Fallback if a custom/patched trainer (e.g. Unsloth `PatchDPOTrainer`) bypassed `self.dpo_loss`:
                # still enforce BOTH `pair_weights` AND `max_margin` marginality saturation + chosen floor!
                if not dpo_trainer._baffle_dpo_loss_called:
                    m_dict = metrics if isinstance(metrics, dict) else {}
                    c_val = float(m_dict.get("rewards/chosen", 0.0) or 0.0)
                    r_val = float(
                        m_dict.get("rewards/rejected", c_val - float(m_dict.get("rewards/margins", 0.0) or 0.0)) or 0.0
                    )
                    c_t = torch.tensor([c_val], device=loss.device, dtype=torch.float32)
                    r_t = torch.tensor([r_val], device=loss.device, dtype=torch.float32)
                    pw_t = w_t.mean().view(1) if w_t is not None else None
                    loss = _compute_weighted_marginal_dpo_losses(
                        loss.view(1),
                        c_t,
                        r_t,
                        live_chosen_rewards=None,
                        pair_weights=pw_t,
                        max_margin=max_margin,
                        chosen_floor_weight=chosen_floor_weight,
                    ).mean()
                return loss, metrics
            finally:
                dpo_trainer._baffle_active_weights = None

        dpo_trainer.get_batch_loss_metrics = _wrapped_gblm

    return {
        "installed": True,
        "fingerprintedRows": len(weight_by_fp),
        "wrappedDpoLoss": hasattr(dpo_trainer, "dpo_loss"),
        "wrappedBatchMetrics": hasattr(dpo_trainer, "get_batch_loss_metrics"),
    }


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

    # 3. Try native HF `gradient_checkpointing_enable` first, preserving `use_reentrant` if downstream
    #    `SFTTrainer` / `DPOTrainer` later re-invokes `model.gradient_checkpointing_enable()` with `None` kwargs!
    try:
        for owner in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
            if owner is not None:
                owner._baffle_gc_reentrant = bool(use_reentrant)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        for owner in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
            if owner is not None and hasattr(owner, "gradient_checkpointing_enable") and not getattr(owner, "_baffle_gc_pinned", False):
                _orig_gce = owner.gradient_checkpointing_enable

                def _make_pinned_gce(_fn, _holder):
                    def _pinned_gce(gradient_checkpointing_kwargs=None, **kw):
                        eff_kw = dict(gradient_checkpointing_kwargs or {})
                        eff_kw["use_reentrant"] = bool(getattr(_holder, "_baffle_gc_reentrant", use_reentrant))
                        return _fn(gradient_checkpointing_kwargs=eff_kw, **kw)

                    return _pinned_gce

                owner.gradient_checkpointing_enable = _make_pinned_gce(_orig_gce, owner)
                owner._baffle_gc_pinned = True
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


def _compute_response_only_labels(
    input_ids: list[int],
    inst_ids: list[int],
    resp_ids: list[int],
) -> list[int]:
    """Pure-Python response-only label builder (`-100` on system/user prompts and role delimiters,
    `input_ids[i]` on assistant turn completions). Used on `deepseek_frontier` where importing `unsloth`
    is intentionally skipped so `unsloth_zoo` never monkey-patches multi-GPU FP8/MXFP4 MoE blocks.
    """
    n = len(input_ids)
    r_len = len(resp_ids)
    u_len = len(inst_ids)
    if n == 0 or r_len == 0 or u_len == 0:
        return list(input_ids)
    labels = [-100] * n
    supervising = False
    supervised_count = 0
    i = 0
    while i < n:
        if i + r_len <= n and input_ids[i : i + r_len] == resp_ids:
            supervising = True
            i += r_len
            continue
        if i + u_len <= n and input_ids[i : i + u_len] == inst_ids:
            supervising = False
            i += u_len
            continue
        if supervising:
            labels[i] = input_ids[i]
            supervised_count += 1
        i += 1
    if supervised_count == 0 and n > 0:
        labels[-1] = input_ids[-1]
    return labels


def _apply_native_response_only_loss_mask(
    tr: Any,
    tokenizer: Any,
    instruction_part: str,
    response_part: str,
) -> Any:
    """Attach response-only `labels` + `DataCollatorForSeq2Seq(label_pad_token_id=-100)` to `SFTTrainer`
    without importing `unsloth`.
    """
    from transformers import DataCollatorForSeq2Seq

    inst_ids = tokenizer.encode(instruction_part, add_special_tokens=False)
    resp_ids = tokenizer.encode(response_part, add_special_tokens=False)

    def _map_labels(example: dict[str, Any]) -> dict[str, Any]:
        ids = list(example["input_ids"])
        example["labels"] = _compute_response_only_labels(ids, inst_ids, resp_ids)
        return example

    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    drop_cols = [c for c in tr.train_dataset.column_names if c not in ("input_ids", "attention_mask", "labels")]
    tr.train_dataset = tr.train_dataset.map(_map_labels, remove_columns=drop_cols)
    tr.data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
    )
    return tr


def _patch_ricursive_for_fast_training(
    model: Any,
    *,
    gpu_total_gib: float = 180.0,
    max_seq_length: int = 16384,
) -> dict[str, Any]:
    """Accelerate `RicursiveForCausalLM` (`Ripple-65B-Base-Preview` & `Ripple-65B-Preview`) HF+PEFT training:

    1. **Sliding-Window Attention (`W=1024`) + Native 10:1 GQA Fast-Path (`flash_attn` -> `chunked_sdpa_swa`):**
       `modeling_ricursive.py` expands KV 10x (`repeat_kv(k, 10)`) and builds a dense 4D `[B, 1, L, L]` bool mask
       in `_apply_sliding_window_mask`, which disables FlashAttention and computes `O(L^2)` attention across all 80
       heads (`~43 GiB` single-layer spike at `16k`). Replacing unmasked training SWA with `flash_attn_func(...,
       window_size=(W-1, 0))` or `W`-chunked `F.scaled_dot_product_attention(..., enable_gqa=True)` over a cached
       `2 MB` `[1, 1, W, 2W-1]` band view cuts `16k` SWA FLOPs by `8x-16x` and frees `~28 GiB` of VRAM.
       Live-verified against `_orig_attn_forward` (`max_diff < 2.5e-2`) on actual layers before activation!
    2. **Fused `torch.compile(dynamic=True)` Leaf Kernels + Shared Precomputed `(cos, sin)` Table:**
       Compiles the 4 FP32-upcast bandwidth bottlenecks (`RicursiveRMSNorm`, `apply_rotary_pos_emb`, clamped
       SwiGLU, and gated-attention sigmoid), raises `RIPPLE_MLP_CHUNK` (`8192` on B200, `16384` on B300), and
       replaces 128x/step on-the-fly RoPE `cos`/`sin` recomputation with an `O(1)` slice view.
    3. **Masked-Token-Only `lm_head` + Chunked FP32 Cross-Entropy (`_baffle_sft_masked_ce`):**
       Slices `hidden_states` to `shift_labels != -100` before `lm_head` (in `2048`-token chunks), skipping 85-95%
       of masked prompt tokens and saving `~14 GiB` of `[1, 16384, 100352]` FP32 logit/grad allocations.
    """
    import sys
    import torch
    import torch.nn.functional as F
    from transformers.modeling_outputs import CausalLMOutputWithPast

    causal_lm = None
    for cand in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
    ):
        if cand is not None and cand.__class__.__name__ == "RicursiveForCausalLM":
            causal_lm = cand
            break
    if causal_lm is None:
        return {"patched": False, "reason": "not_ricursive"}

    ric_model = getattr(causal_lm, "model", None)
    layers = getattr(ric_model, "layers", None)
    if ric_model is None or layers is None or len(layers) == 0:
        return {"patched": False, "reason": "missing_layers"}

    import torch.utils.checkpoint as _torch_ckpt
    try:
        from torch.nn.attention import SDPBackend as _SDPBackend, sdpa_kernel as _sdpa_kernel
    except ImportError:
        _SDPBackend = None
        _sdpa_kernel = None

    # Keep `RIPPLE_MLP_CHUNK` at `4096` for `>=24k` long-context training (`[4096, 40960]` = 2,230 FLOPs/byte,
    # 8x above B300's 281 ridge point!). During backward recomputation (`torch.is_grad_enabled()`),
    # `modeling_ricursive.py`'s `[self._forward_rows(...) for start in range(...)]` otherwise retains ALL
    # chunks' `[L, 40960]` BF16+FP32 intermediates simultaneously (`~60 GiB` at 64k -> OOM at 267.7 GiB!).
    eff_seq_cap = int(max_seq_length or 16384)
    if eff_seq_cap >= 24576 or gpu_total_gib < 160.0:
        mlp_chunk = "4096"
    else:
        mlp_chunk = "8192"
    os.environ["RIPPLE_MLP_CHUNK"] = mlp_chunk

    report: dict[str, Any] = {
        "patched": True,
        "mlpChunk": int(mlp_chunk),
        "mlpGradSubCkpt": True,
        "fusedAtenRmsNorm": False,
        "disabledCudnnSdp": False,
        "attnBackend": "orig",
        "attnPatched": False,
        "maskedLmHead": False,
    }

    def _rms_eager(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        return w * (xf * torch.rsqrt(var + eps)).to(dt)

    def _rope_eager(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_u = cos.unsqueeze(1).float()
        sin_u = sin.unsqueeze(1).float()
        dt = q.dtype
        qf, kf = q.float(), k.float()
        half = qf.shape[-1] // 2
        qr = torch.cat((-qf[..., half:], qf[..., :half]), dim=-1)
        kr = torch.cat((-kf[..., half:], kf[..., :half]), dim=-1)
        return (qf * cos_u + qr * sin_u).to(dt), (kf * cos_u + kr * sin_u).to(dt)

    def _swiglu_eager(gate: torch.Tensor, up: torch.Tensor, thresh: float) -> torch.Tensor:
        return F.silu(gate.clamp(max=thresh)) * up.clamp(min=-thresh, max=thresh)

    def _gate_eager(attn_out: torch.Tensor, gate: torch.Tensor, full_prec: bool) -> torch.Tensor:
        gf = gate.float() if full_prec else gate
        return attn_out * torch.sigmoid(gf).to(attn_out.dtype)

    # IMPORTANT: NEVER invoke `torch.compile` subgraphs (`AOTAutograd`) inside outer
    # `torch.utils.checkpoint.checkpoint(use_reentrant=False)` (`saved_tensors_hooks`) — on `cu128`
    # + Blackwell (`B300` `sm_103`), dynamic-shape AOTAutograd inside `saved_tensors_hooks` triggers
    # a C++ `SIGSEGV` (exit 139) on Step 1! Instead, use PyTorch's native precompiled ATen C++/CUDA
    # `F.rms_norm` kernel (zero Triton/Inductor JIT, 100% `saved_tensors_hooks`-safe, single-pass HBM!).
    first_param = next(causal_lm.parameters(), None)
    dev = first_param.device if first_param is not None else torch.device("cpu")
    probe_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    use_aten_rms = False
    if hasattr(F, "rms_norm"):
        try:
            _xt = torch.randn(1, 32, 128, device=dev, dtype=probe_dtype, requires_grad=True)
            _wt = torch.ones(128, device=dev, dtype=probe_dtype, requires_grad=True)
            _yo = F.rms_norm(_xt, (128,), _wt, 1e-6)
            _yr = _rms_eager(_xt.detach(), _wt.detach(), 1e-6)
            _yo.sum().backward()
            if float((_yo.detach().float() - _yr.float()).abs().max().item()) < 5e-3:
                use_aten_rms = True
                report["fusedAtenRmsNorm"] = True
        except Exception:
            use_aten_rms = False

    _rope_fn = _rope_eager
    _gate_fn = _gate_eager

    rms_cls = ric_model.norm.__class__
    if not getattr(rms_cls, "_baffle_fast_patched", False):
        def _fast_rms_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if use_aten_rms and self.weight.dtype == hidden_states.dtype:
                return F.rms_norm(hidden_states, (self.weight.shape[0],), self.weight, self.eps)
            return _rms_eager(hidden_states, self.weight, self.eps)

        rms_cls.forward = _fast_rms_forward
        rms_cls._baffle_fast_patched = True

    # Sub-checkpointed `_fast_mlp_rows`: caps simultaneous `[chunk, 40960]` SwiGLU + PEFT FP32 LoRA
    # intermediates at `<= 4096` rows (`~2.2 GiB` peak instead of `~60 GiB` at 64k!) during layer backward!
    mlp_cls = layers[0].mlp.__class__
    if not getattr(mlp_cls, "_baffle_fast_patched", False):
        def _fast_mlp_rows_inner(self, x: torch.Tensor) -> torch.Tensor:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if self.clamp_threshold:
                act = _swiglu_eager(gate, up, float(self.clamp_threshold))
            else:
                act = F.silu(gate) * up
            return self.down_proj(act)

        def _fast_mlp_rows(self, x: torch.Tensor) -> torch.Tensor:
            if torch.is_grad_enabled() and x.requires_grad and x.shape[0] >= 1024:
                sub_c = 4096
                if x.shape[0] <= sub_c:
                    return _torch_ckpt.checkpoint(
                        lambda inp: _fast_mlp_rows_inner(self, inp),
                        x,
                        use_reentrant=True,
                        preserve_rng_state=False,
                    )
                return torch.cat(
                    [
                        _torch_ckpt.checkpoint(
                            lambda inp: _fast_mlp_rows_inner(self, inp),
                            x[s : s + sub_c],
                            use_reentrant=True,
                            preserve_rng_state=False,
                        )
                        for s in range(0, x.shape[0], sub_c)
                    ],
                    dim=0,
                )
            return _fast_mlp_rows_inner(self, x)

        mlp_cls._forward_rows = _fast_mlp_rows
        mlp_cls._baffle_fast_patched = True

    # Probe fastest exact attention backend (`flash_attn_swa` -> 16-aligned Cutlass `eff_sdpa_swa` -> `ckpt_math_swa`)
    attn0 = layers[0].self_attn
    attn_cls = attn0.__class__
    ric_mod = sys.modules.get(attn_cls.__module__)
    _repeat_kv_orig = getattr(ric_mod, "repeat_kv", None)

    def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        if n_rep == 1:
            return hidden_states
        if _repeat_kv_orig is not None:
            return _repeat_kv_orig(hidden_states, n_rep)
        b, n_kv, s, d = hidden_states.shape
        return hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)

    num_heads = int(getattr(causal_lm.config, "num_attention_heads", 80))
    num_kv_heads = int(getattr(causal_lm.config, "num_key_value_heads", 8))
    head_dim = int(getattr(causal_lm.config, "head_dim", 128))
    rope_theta = float(getattr(causal_lm.config, "rope_theta", 10000.0))
    n_rep_cfg = max(1, num_heads // max(1, num_kv_heads))

    # On newer GPUs than `cu128`'s bundled cuDNN catalog (e.g. `NVIDIA B300` `sm_103`), cuDNN SDPA
    # raises `[cudnn_frontend] Error: No valid execution plans built.` instead of falling through to
    # Cutlass `mem_efficient_sdp`. Detect once and disable `cudnn_sdp` so SDPA runs cleanly!
    if dev.type == "cuda":
        try:
            _qc = torch.randn(1, num_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            _oc = F.scaled_dot_product_attention(_qc, _qc, _qc, attn_mask=None, dropout_p=0.0, is_causal=True)
            _oc.sum().backward()
        except Exception:
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
                report["disabledCudnnSdp"] = True

    _fa_func = None
    full_gqa_ok = False
    # `swa_mode`: 'eff_bias_gqa' | 'eff_bias_repkv' | 'eff_bool_gqa' | 'eff_bool_repkv' | 'math_ckpt_gqa' | 'math_ckpt_repkv'
    swa_mode = "math_ckpt_repkv"

    if dev.type == "cuda":
        try:
            from flash_attn import flash_attn_func as _cand_fa

            qt = torch.randn(1, 128, num_heads, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            kt = torch.randn(1, 128, num_kv_heads, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            vt = torch.randn(1, 128, num_kv_heads, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            ot = _cand_fa(qt, kt, vt, dropout_p=0.0, causal=True, window_size=(63, 0))
            ot.sum().backward()
            if torch.isfinite(ot).all() and torch.isfinite(qt.grad).all():
                _fa_func = _cand_fa
        except Exception:
            _fa_func = None

    if _fa_func is None:
        try:
            qt = torch.randn(1, num_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            kt = torch.randn(1, num_kv_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            vt = torch.randn(1, num_kv_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
            if _sdpa_kernel is not None and _SDPBackend is not None and dev.type == "cuda":
                with _sdpa_kernel([_SDPBackend.FLASH_ATTENTION, _SDPBackend.EFFICIENT_ATTENTION]):
                    ot = F.scaled_dot_product_attention(
                        qt, kt, vt, attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=True
                    )
                    ot.sum().backward()
            else:
                ot = F.scaled_dot_product_attention(
                    qt, kt, vt, attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=True
                )
                ot.sum().backward()
            full_gqa_ok = bool(torch.isfinite(ot).all() and torch.isfinite(qt.grad).all())
        except Exception:
            full_gqa_ok = False

        # Explicitly probe `SDPBackend.EFFICIENT_ATTENTION` with 16-element aligned (`kv_len = 64`) masks!
        # Previously `kv_c = 2047` (odd, misaligned `stride(-2) = 2047`) silently forced PyTorch out of
        # Cutlass FMHA into `SDPBackend.MATH`, materializing 64 chunks x `[1, 80, 1024, 2047]` (`~34 GiB`!) at 64k.
        r_p = torch.arange(32, device=dev)[:, None]
        c_p = torch.arange(64, device=dev)[None, :]
        bool_p = ((c_p >= r_p + 1) & (c_p <= r_p + 32))[None, None, :, :].contiguous()
        bias_p = torch.where(
            bool_p,
            torch.zeros((), device=dev, dtype=probe_dtype),
            torch.full((), float("-inf"), device=dev, dtype=probe_dtype),
        ).contiguous()

        if _sdpa_kernel is not None and _SDPBackend is not None and dev.type == "cuda":
            for cand_name, use_bias, use_gqa in (
                ("eff_bias_gqa", True, True),
                ("eff_bias_repkv", True, False),
                ("eff_bool_gqa", False, True),
                ("eff_bool_repkv", False, False),
            ):
                try:
                    qt = torch.randn(1, num_heads, 32, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
                    kt = torch.randn(1, num_kv_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
                    vt = torch.randn(1, num_kv_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
                    m_arg = bias_p if use_bias else bool_p
                    with _sdpa_kernel([_SDPBackend.EFFICIENT_ATTENTION]):
                        if use_gqa or n_rep_cfg == 1:
                            ot = F.scaled_dot_product_attention(
                                qt, kt, vt, attn_mask=m_arg, dropout_p=0.0, is_causal=False, enable_gqa=True
                            )
                        else:
                            ot = F.scaled_dot_product_attention(
                                qt, _repeat_kv(kt, n_rep_cfg), _repeat_kv(vt, n_rep_cfg),
                                attn_mask=m_arg, dropout_p=0.0, is_causal=False,
                            )
                        ot.sum().backward()
                    if torch.isfinite(ot).all() and torch.isfinite(qt.grad).all():
                        swa_mode = cand_name
                        break
                except Exception:
                    continue

        if swa_mode == "math_ckpt_repkv":
            try:
                qt = torch.randn(1, num_heads, 32, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
                kt = torch.randn(1, num_kv_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
                vt = torch.randn(1, num_kv_heads, 64, head_dim, device=dev, dtype=probe_dtype, requires_grad=True)
                ot = F.scaled_dot_product_attention(
                    qt, kt, vt, attn_mask=bool_p, dropout_p=0.0, is_causal=False, enable_gqa=True
                )
                ot.sum().backward()
                if torch.isfinite(ot).all() and torch.isfinite(qt.grad).all():
                    swa_mode = "math_ckpt_gqa"
            except Exception:
                swa_mode = "math_ckpt_repkv"

    _band_mask_cache: dict[tuple[int, int, torch.dtype, bool, torch.device], torch.Tensor] = {}
    _rope_table_cache: dict[tuple[int, float, torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
    rope_cap = max(16384, min(int(max_seq_length or 16384), 65536))

    def _get_contiguous_rope(q_len: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (head_dim, rope_theta, dtype, device)
        cached = _rope_table_cache.get(key)
        if cached is None or cached[0].shape[0] < q_len:
            cap = max(rope_cap, q_len)
            with torch.no_grad():
                inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
                pos = torch.arange(cap, device=device, dtype=torch.float32)
                freqs = torch.outer(pos, inv_freq)
                emb = torch.cat((freqs, freqs), dim=-1)
                cached = (emb.cos().to(dtype), emb.sin().to(dtype))
                _rope_table_cache[key] = cached
        return cached[0][:q_len].unsqueeze(0), cached[1][:q_len].unsqueeze(0)

    def _sdpa_causal(qc: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
        if full_gqa_ok or qc.shape[1] == kc.shape[1]:
            return F.scaled_dot_product_attention(qc, kc, vc, attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=True)
        n_rep = qc.shape[1] // kc.shape[1]
        return F.scaled_dot_product_attention(_repeat_kv(qc, 1), _repeat_kv(kc, n_rep), _repeat_kv(vc, n_rep), attn_mask=None, dropout_p=0.0, is_causal=True)

    swa_use_bias = swa_mode.startswith("eff_bias")
    swa_use_gqa = swa_mode.endswith("_gqa")
    swa_use_ckpt = swa_mode.startswith("math_ckpt")

    def _run_swa_chunk(
        q_sub: torch.Tensor,
        k_sub: torch.Tensor,
        v_sub: torch.Tensor,
        mask_c: torch.Tensor,
        n_rep: int,
    ) -> torch.Tensor:
        if swa_use_gqa or n_rep == 1:
            return F.scaled_dot_product_attention(
                q_sub, k_sub, v_sub, attn_mask=mask_c, dropout_p=0.0, is_causal=False, enable_gqa=True
            )
        return F.scaled_dot_product_attention(
            q_sub, _repeat_kv(k_sub, n_rep), _repeat_kv(v_sub, n_rep), attn_mask=mask_c, dropout_p=0.0, is_causal=False
        )

    def _chunked_sdpa_swa(qc_all: torch.Tensor, kc_all: torch.Tensor, vc_all: torch.Tensor, window: int) -> torch.Tensor:
        seq_l = qc_all.shape[2]
        if window <= 0 or seq_l <= window:
            return _sdpa_causal(qc_all, kc_all, vc_all)

        # Use `swa_q_chunk = max(2048, window)` (rounded to 16) + `kv_start = start - window` so interior
        # chunks have `q_c = 2048` and `kv_c = 3072` (both multiples of 16 -> 32-byte aligned in BF16!),
        # keeping Cutlass `EFFICIENT_ATTENTION` fused with `O(1)` memory instead of `math_sdp` (`~34 GiB`).
        swa_q_chunk = ((max(2048, window) + 15) // 16) * 16
        w_aligned = ((window + 15) // 16) * 16
        mkey = (window, swa_q_chunk, qc_all.dtype, swa_use_bias, qc_all.device)
        full_band = _band_mask_cache.get(mkey)
        if full_band is None:
            r_idx = torch.arange(swa_q_chunk, device=qc_all.device)[:, None]
            c_idx = torch.arange(swa_q_chunk + w_aligned, device=qc_all.device)[None, :]
            # `kv_start = start - w_aligned`, so `q_pos - k_pos = r_idx + w_aligned - c_idx`
            valid_b = ((c_idx >= r_idx + (w_aligned - window + 1)) & (c_idx <= r_idx + w_aligned))[None, None, :, :]
            if swa_use_bias:
                full_band = torch.where(
                    valid_b,
                    torch.zeros((), device=qc_all.device, dtype=qc_all.dtype),
                    torch.full((), float("-inf"), device=qc_all.device, dtype=qc_all.dtype),
                ).contiguous()
            else:
                full_band = valid_b.contiguous()
            _band_mask_cache[mkey] = full_band

        pieces = [_sdpa_causal(qc_all[:, :, :window, :], kc_all[:, :, :window, :], vc_all[:, :, :window, :])]
        n_rep = qc_all.shape[1] // kc_all.shape[1]
        grad_on = torch.is_grad_enabled() and (qc_all.requires_grad or kc_all.requires_grad or vc_all.requires_grad)

        for start in range(window, seq_l, swa_q_chunk):
            end = min(start + swa_q_chunk, seq_l)
            q_c = end - start
            if q_c == swa_q_chunk and start >= w_aligned:
                kv_start = start - w_aligned
                q_sub = qc_all[:, :, start:end, :]
                k_sub = kc_all[:, :, kv_start:end, :]
                v_sub = vc_all[:, :, kv_start:end, :]
                mask_c = full_band
                q_pad = 0
            else:
                q_pad = (-q_c) % 16
                q_sub = qc_all[:, :, start:end, :]
                if q_pad > 0:
                    q_sub = F.pad(q_sub, (0, 0, 0, q_pad))
                raw_kv_len = q_c + window
                aligned_kv_c = ((raw_kv_len + 15) // 16) * 16
                if aligned_kv_c <= end:
                    kv_start = end - aligned_kv_c
                    k_sub = kc_all[:, :, kv_start:end, :]
                    v_sub = vc_all[:, :, kv_start:end, :]
                    kv_pad = 0
                else:
                    kv_start = 0
                    kv_pad = aligned_kv_c - end
                    k_sub = F.pad(kc_all[:, :, 0:end, :], (0, 0, 0, kv_pad))
                    v_sub = F.pad(vc_all[:, :, 0:end, :], (0, 0, 0, kv_pad))
                # Clamp padded dummy query positions to `end - 1` so no row is all `-inf` (`0 * NaN` safe in bwd!)
                q_pos = torch.arange(start, start + q_c + q_pad, device=qc_all.device).clamp(max=end - 1)[:, None]
                k_pos = torch.arange(kv_start, kv_start + aligned_kv_c, device=qc_all.device)[None, :]
                valid_tail = ((k_pos < end) & (k_pos <= q_pos) & ((q_pos - k_pos) < window))[None, None, :, :]
                if swa_use_bias:
                    mask_c = torch.where(
                        valid_tail,
                        torch.zeros((), device=qc_all.device, dtype=qc_all.dtype),
                        torch.full((), float("-inf"), device=qc_all.device, dtype=qc_all.dtype),
                    ).contiguous()
                else:
                    mask_c = valid_tail.contiguous()

            if swa_use_ckpt and grad_on and seq_l > 4096:
                out_c = _torch_ckpt.checkpoint(
                    lambda _q, _k, _v, _m=mask_c: _run_swa_chunk(_q, _k, _v, _m, n_rep),
                    q_sub,
                    k_sub,
                    v_sub,
                    use_reentrant=True,
                    preserve_rng_state=False,
                )
            else:
                out_c = _run_swa_chunk(q_sub, k_sub, v_sub, mask_c, n_rep)
            if q_pad > 0:
                out_c = out_c[:, :, :q_c, :]
            pieces.append(out_c)
        return torch.cat(pieces, dim=2)

    if not getattr(attn_cls, "_baffle_fast_patched", False):
        _orig_attn_fwd = attn_cls.forward

        def _gated_o_proj_rows(self, h_rows: torch.Tensor, attn_rows: torch.Tensor) -> torch.Tensor:
            if self.config.use_gated_attention:
                gate = self.g_proj(h_rows)
                full_p = bool(getattr(self.config, "gate_full_precision", True))
                if attn_rows.is_cuda and attn_rows.numel() >= 65536:
                    attn_rows = _gate_fn(attn_rows, gate, full_p)
                else:
                    attn_rows = _gate_eager(attn_rows, gate, full_p)
            return self.o_proj(attn_rows)

        def _fast_attn_fwd(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_value: Any = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Any = None,
            value_residual: Any = None,
            **kwargs,
        ):
            bsz, q_len, _ = hidden_states.shape
            if attention_mask is not None or past_key_value is not None or output_attentions or use_cache or q_len <= 1:
                return _orig_attn_fwd(
                    self,
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    value_residual=value_residual,
                    **kwargs,
                )

            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            value_states = hidden_states
            if value_residual is not None:
                if not self.config.use_valres:
                    raise RuntimeError("value_residual was supplied but config.use_valres is false")
                blend = torch.sigmoid(self.value_res_lambda[0]).to(dtype=hidden_states.dtype)
                value_states = torch.lerp(value_residual.to(dtype=hidden_states.dtype), hidden_states, blend)
            v = self.v_proj(value_states)

            q = self.q_norm(q.view(bsz, q_len, -1, self.head_dim))
            k = self.k_norm(k.view(bsz, q_len, -1, self.head_dim))
            v = v.view(bsz, q_len, -1, self.head_dim)

            is_swa = self.layer_type == "sliding_attention"
            win = int(self.config.sliding_window or 0) if is_swa else 0

            if is_swa:
                q_bhtd = q.transpose(1, 2)
                k_bhtd = k.transpose(1, 2)
                v_bhtd = v.transpose(1, 2)
                if q_len <= rope_cap and position_ids is not None and position_ids.shape[0] == 1:
                    cos, sin = _get_contiguous_rope(q_len, v_bhtd.dtype, v_bhtd.device)
                else:
                    cos, sin = self.rotary_emb(v_bhtd, position_ids)
                if q_bhtd.is_cuda and q_bhtd.numel() >= 65536:
                    q_bhtd, k_bhtd = _rope_fn(q_bhtd, k_bhtd, cos, sin)
                else:
                    q_bhtd, k_bhtd = _rope_eager(q_bhtd, k_bhtd, cos, sin)

                if _fa_func is not None:
                    ws = (win - 1, 0) if win > 0 else (-1, -1)
                    attn_output = _fa_func(
                        q_bhtd.transpose(1, 2),
                        k_bhtd.transpose(1, 2),
                        v_bhtd.transpose(1, 2),
                        dropout_p=0.0,
                        causal=True,
                        window_size=ws,
                    )
                else:
                    attn_output = _chunked_sdpa_swa(q_bhtd, k_bhtd, v_bhtd, win).transpose(1, 2).contiguous()
            else:
                if _fa_func is not None:
                    attn_output = _fa_func(q, k, v, dropout_p=0.0, causal=True)
                else:
                    attn_output = (
                        _sdpa_causal(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                        .transpose(1, 2)
                        .contiguous()
                    )

            n_tok = bsz * q_len
            gate_o_chunk = 4096
            if n_tok > gate_o_chunk and torch.is_grad_enabled() and (
                hidden_states.requires_grad or attn_output.requires_grad
            ):
                h_2d = hidden_states.reshape(n_tok, -1)
                a_2d = attn_output.reshape(n_tok, -1)
                o_out = torch.cat(
                    [
                        _torch_ckpt.checkpoint(
                            lambda _h, _a: _gated_o_proj_rows(self, _h, _a),
                            h_2d[gs : gs + gate_o_chunk],
                            a_2d[gs : gs + gate_o_chunk],
                            use_reentrant=True,
                            preserve_rng_state=False,
                        )
                        for gs in range(0, n_tok, gate_o_chunk)
                    ],
                    dim=0,
                ).reshape(bsz, q_len, -1)
                return o_out, None, None

            attn_flat = attn_output.reshape(bsz, q_len, -1)
            return _gated_o_proj_rows(self, hidden_states, attn_flat), None, None

        # Verify numerical parity across initial causal + full interior 2048-chunk + odd-length tail chunk!
        try:
            win_cfg = int(getattr(causal_lm.config, "sliding_window", 1024) or 1024)
            test_l = max(1536, win_cfg + 2181) if win_cfg <= 2048 else (win_cfg + 133)
            h_dim = int(getattr(causal_lm.config, "hidden_size", 5120))
            t_dt = first_param.dtype if first_param is not None else probe_dtype
            with torch.no_grad():
                x_t = torch.randn(1, test_l, h_dim, device=dev, dtype=t_dt) * 0.02
                vr_t = x_t if getattr(causal_lm.config, "use_valres", False) else None
                pos_t = torch.arange(test_l, device=dev, dtype=torch.long).unsqueeze(0)
                cpos_t = pos_t.squeeze(0)
                swa_layer = next((ly.self_attn for ly in layers if getattr(ly.self_attn, "layer_type", "") == "sliding_attention"), None)
                full_layer = next((ly.self_attn for ly in layers if getattr(ly.self_attn, "layer_type", "") == "full_attention"), None)
                max_err = 0.0
                for sub_attn in (swa_layer, full_layer):
                    if sub_attn is None:
                        continue
                    ref_o, _, _ = _orig_attn_fwd(
                        sub_attn, x_t, attention_mask=None, position_ids=pos_t, cache_position=cpos_t, value_residual=vr_t
                    )
                    fast_o, _, _ = _fast_attn_fwd(
                        sub_attn, x_t, attention_mask=None, position_ids=pos_t, cache_position=cpos_t, value_residual=vr_t
                    )
                    err = float((ref_o.float() - fast_o.float()).abs().max().item())
                    if err > max_err:
                        max_err = err
            # Verify backward finiteness on patched SWA + MLP sub-checkpointing before committing
            if swa_layer is not None:
                xg = (torch.randn(1, test_l, h_dim, device=dev, dtype=t_dt) * 0.02).requires_grad_(True)
                vrg = xg if getattr(causal_lm.config, "use_valres", False) else None
                pos_g = torch.arange(test_l, device=dev, dtype=torch.long).unsqueeze(0)
                go, _, _ = _fast_attn_fwd(
                    swa_layer, xg, attention_mask=None, position_ids=pos_g, cache_position=pos_g.squeeze(0), value_residual=vrg
                )
                ym = layers[0].mlp(go)
                ym.float().mean().backward()
                if xg.grad is None or not torch.isfinite(xg.grad).all():
                    raise RuntimeError("non-finite gradient in patched SWA/MLP backward probe")
                causal_lm.zero_grad(set_to_none=True)
            tol = 2.5e-2 if t_dt == torch.bfloat16 else 1e-4
            if max_err <= tol:
                attn_cls.forward = _fast_attn_fwd
                attn_cls._baffle_fast_patched = True
                report["attnPatched"] = True
                report["attnBackend"] = "flash_attn_swa" if _fa_func is not None else (
                    f"chunked_sdpa_swa(full_gqa={full_gqa_ok},mode={swa_mode})"
                )
                report["attnMaxDiff"] = round(max_err, 6)
            else:
                report["attnSkippedReason"] = f"parity_diff={max_err:.5f}>{tol}"
        except Exception as parity_err:
            causal_lm.zero_grad(set_to_none=True)
            report["attnSkippedReason"] = str(parity_err)[:160]
    else:
        report["attnPatched"] = True
        report["attnBackend"] = "already_patched"

    # Right-padded SFT batch>=2 causal mask bypass (`kv_idx <= q_idx` already blocks trailing right-pad keys!)
    ric_model_cls = ric_model.__class__
    if not getattr(ric_model_cls, "_baffle_fast_mask_patched", False):
        _orig_update_mask = ric_model_cls._update_causal_mask

        def _fast_update_mask(self, attention_mask, input_tensor, cache_position, past_key_values):
            if (
                self.training
                and getattr(self, "_baffle_sft_right_pad_fast", False)
                and past_key_values is None
                and (attention_mask is None or attention_mask.dim() == 2)
            ):
                return None
            return _orig_update_mask(self, attention_mask, input_tensor, cache_position, past_key_values)

        ric_model_cls._update_causal_mask = _fast_update_mask
        ric_model_cls._baffle_fast_mask_patched = True

    # Masked-token-only `lm_head` + 2048-chunked checkpointed FP32 cross-entropy for SFT
    causal_cls = causal_lm.__class__
    if not getattr(causal_cls, "_baffle_masked_ce_patched", False):
        _orig_causal_fwd = causal_cls.forward

        def _fast_causal_fwd(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            cache_position=None,
            logits_to_keep=None,
            num_items_in_batch=None,
            **kwargs,
        ):
            keep = int(logits_to_keep) if logits_to_keep is not None and logits_to_keep > 0 else 0
            if labels is None or not getattr(self, "_baffle_sft_masked_ce", False) or keep > 0:
                return _orig_causal_fwd(
                    self,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    cache_position=cache_position,
                    logits_to_keep=logits_to_keep,
                    num_items_in_batch=num_items_in_batch,
                    **kwargs,
                )

            eff_return_dict = return_dict if return_dict is not None else self.config.use_return_dict
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=eff_return_dict,
                cache_position=cache_position,
                **kwargs,
            )
            hidden_states = outputs[0]
            shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
            shift_labels = labels[..., 1:].to(shift_hidden.device).reshape(-1)
            valid_mask = shift_labels.ne(-100)
            if valid_mask.any():
                valid_hidden = shift_hidden[valid_mask]
                valid_labels = shift_labels[valid_mask]
                n_valid = valid_hidden.size(0)
                ce_chunk = 2048
                if n_valid <= ce_chunk:
                    c_logits = self.lm_head(valid_hidden).float()
                    loss = F.cross_entropy(
                        c_logits,
                        valid_labels,
                        reduction="sum" if num_items_in_batch is not None else "mean",
                    )
                else:
                    # Sub-checkpoint each 2048-token CE chunk so long `--cot keep` completions (20k-48k tokens)
                    # hold at most ONE `[2048, 100352]` FP32 `log_softmax` buffer (`0.77 GiB`) instead of `12-18 GiB`!
                    use_ce_ckpt = torch.is_grad_enabled() and valid_hidden.requires_grad
                    loss_sum = torch.zeros((), dtype=torch.float32, device=valid_hidden.device)
                    for cs in range(0, n_valid, ce_chunk):
                        vh_c = valid_hidden[cs : cs + ce_chunk]
                        vl_c = valid_labels[cs : cs + ce_chunk]
                        if use_ce_ckpt:
                            c_loss = _torch_ckpt.checkpoint(
                                lambda _vh, _vl=vl_c: F.cross_entropy(self.lm_head(_vh).float(), _vl, reduction="sum"),
                                vh_c,
                                use_reentrant=True,
                                preserve_rng_state=False,
                            )
                        else:
                            c_loss = F.cross_entropy(self.lm_head(vh_c).float(), vl_c, reduction="sum")
                        loss_sum = loss_sum + c_loss
                    loss = loss_sum if num_items_in_batch is not None else (loss_sum / n_valid)
                if num_items_in_batch is not None:
                    loss = loss / torch.as_tensor(num_items_in_batch, device=loss.device, dtype=loss.dtype)
            else:
                loss = (self.lm_head(shift_hidden[:1]).float().sum()) * 0.0

            if not eff_return_dict:
                return (loss, None) + outputs[1:]
            return CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

        causal_cls.forward = _fast_causal_fwd
        causal_cls._baffle_masked_ce_patched = True

    report["maskedLmHead"] = True
    model.zero_grad(set_to_none=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return report


TASK_TIMEOUT_SEC = 86400  # Modal maximum 24h ceiling; graceful self-stop saves 15 min before any cap!


SOVEREIGN_OPD_TEACHER_CONSTITUTION = (
    "\n\n[SOVEREIGN PROTOCOL CONSTITUTION — TEACHER GRADING REFERENCE]\n"
    "1. Emit at most ONE closed ```bf_ops or ```da_ops fenced block per turn; never emit vendor <tool_call> tags.\n"
    "2. Top of the fenced block MUST be valid JSON {\"ops\": [...]}; every multi-line value (>=2 newlines) MUST use\n"
    "   an \"@NAME\" reference resolved by --baffle:NAME-- ... --baffle:end-- (or --davai:NAME--) INSIDE the fence.\n"
    "3. Preserve every @vault:* and @sym:* sentinel token byte-for-byte; never invent placeholder secrets.\n"
    "4. Inside `tx` JS code, avoid unescaped ${...} template interpolation when matching literal source lines, and\n"
    "   never mutate files on read-only audit/exploration prompts."
)


def build_hindsight_teacher_hint(
    student_text: str,
    expected_sentinels: list[str] | None = None,
    require_ops: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Inspect a student on-policy rollout with `score_protocol_structural` and synthesize a targeted
    verifier hindsight directive (`OPD_DESIGN.md` §4-5) so the frozen `sft_teacher` adapter assigns sharp
    per-token Reverse-KL credit right at the student's divergence boundary.
    """
    clean = str(student_text or "")
    if "</think>" in clean:
        clean_vis = clean.split("</think>", 1)[1]
    else:
        clean_vis = clean

    score = score_protocol_structural(clean_vis, expected_sentinels=expected_sentinels or [])
    fence_count = len(re.findall(r"```(?:bf_ops|da_ops)\b", clean_vis))
    if fence_count > 1:
        score["reason"] = "multiple_ops_fences"
        return (
            "[VERIFIER HINDSIGHT: Emit at most ONE ```bf_ops / ```da_ops fenced block per turn; batch independent ops inside a single {\"ops\": [...]} array.]",
            score,
        )

    reason = score.get("reason") or ""
    if not require_ops and reason == "no_bf_ops_fence":
        missing_s = [s for s in (expected_sentinels or []) if s not in clean_vis]
        if missing_s:
            score["reason"] = "missing_sentinel"
            return (
                f"[VERIFIER HINDSIGHT: Conclude in concise prose without emitting ops, and preserve required sentinels verbatim ({', '.join(missing_s)}).]",
                score,
            )
        score["reason"] = "ok"
        return ("", score)

    if reason == "ok":
        return ("", score)
    if reason.startswith("unresolved_payload_ref:"):
        ref_name = reason.split(":", 1)[1]
        return (
            f"[VERIFIER HINDSIGHT: Reference @{ref_name} was unresolved — place --baffle:{ref_name}-- ... --baffle:end-- (or --davai:{ref_name}--) INSIDE the ops code fence before closing triple-backticks.]",
            score,
        )
    if reason == "unbalanced_payload_block":
        return (
            "[VERIFIER HINDSIGHT: Close every --baffle:NAME-- / --davai:NAME-- payload block with an exact --baffle:end-- / --davai:end-- line inside the code fence.]",
            score,
        )
    if reason == "inline_escaped_multiline":
        return (
            "[VERIFIER HINDSIGHT: Do NOT inline multi-line \\n strings inside JSON; move multi-line code/edits into a @1 payload block inside the ops fence.]",
            score,
        )
    if reason == "missing_sentinel":
        return (
            f"[VERIFIER HINDSIGHT: Preserve all required sentinels verbatim ({', '.join(expected_sentinels or [])}) without dropping or rewriting them.]",
            score,
        )
    if reason == "vendor_or_role_bleed":
        return (
            "[VERIFIER HINDSIGHT: Never emit vendor <tool_call> or <|im_start|> delimiters; use only standard ChatML + a single fenced ops block.]",
            score,
        )
    if reason in ("envelope_parse_error", "no_ops_array"):
        return (
            "[VERIFIER HINDSIGHT: Start the fenced ops block with strict JSON {\"ops\": [...]} before opening any --baffle:NAME-- payload blocks.]",
            score,
        )
    return (
        "[VERIFIER HINDSIGHT: Emit a single closed ```bf_ops or ```da_ops fenced block containing {\"ops\": [...]} to execute the requested operation.]",
        score,
    )


def compute_self_opd_reverse_kl_loss(
    student_logits: Any,
    teacher_logits: Any,
    topk: int = 64,
    valid_mask: Any = None,
) -> Any:
    """Memory-lean (`~3 KB/seq`) Top-K Reverse-KL Self-OPD loss (`OPD_DESIGN.md` §5).

    Computes `sum_{k in TopK(pi_T)} pi_S_norm(k) * (log pi_S_norm(k) - log pi_T_norm(k))` in FP32
    over the teacher's top-K token support per response position, guaranteeing non-negative KL (`>= 0`)
    with exact zero minimum when `student_logits == teacher_logits` on the top-K support.
    """
    import torch
    import torch.nn.functional as F

    vocab = teacher_logits.shape[-1]
    k_eff = max(1, min(int(topk), vocab))
    with torch.no_grad():
        logp_t_full = F.log_softmax(teacher_logits.float(), dim=-1)
        t_topk_logp_raw, t_topk_idx = torch.topk(logp_t_full, k=k_eff, dim=-1)
        t_topk_logp = F.log_softmax(t_topk_logp_raw, dim=-1)

    logp_s_full = F.log_softmax(student_logits.float(), dim=-1)
    s_topk_logp_raw = torch.gather(logp_s_full, dim=-1, index=t_topk_idx)
    s_topk_logp = F.log_softmax(s_topk_logp_raw, dim=-1)
    s_probs = s_topk_logp.exp()

    per_tok_kl = (s_probs * (s_topk_logp - t_topk_logp)).sum(dim=-1)
    if valid_mask is not None:
        m = valid_mask.to(device=per_tok_kl.device, dtype=per_tok_kl.dtype)
        denom = m.sum().clamp_min(1.0)
        return (per_tok_kl * m).sum() / denom
    return per_tok_kl.mean()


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
    dpo_beta: float = 0.35,
    dpo_lr: float = 2e-6,
    dpo_max_margin: float = 1.5,
    dpo_loss_type: str = "robust",
    dpo_label_smoothing: float = 0.1,
    dpo_rpo_alpha: float = 0.1,
    dpo_steps: int = 0,
    no_hesitant_dpo: bool = False,
    reasoning_effort: str = "",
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
    replay_ratio: float = 0.0,
    cot_mode: str = "strip",
    grad_accum: int = 0,
    opd_self: bool = False,
    opd_only: bool = False,
    opd_steps: int = 0,
    opd_topk: int = 64,
    opd_max_new_tokens: int = 512,
    opd_lr: float = 0.0,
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
    # CRITICAL (`PC-5` live findings on `4xB200` `DeepSeek-V4.1-Flash-1214`):
    #   1. `import unsloth` MUST run so `unsloth_zoo` registers `CONFIG_MAPPING["deepseek_v41"]`
    #      (`DeepseekV41ForCausalLM` + `DeepseekV41Compressor`) and multi-GPU FP8/MXFP4 Triton `grouped_mm` kernels!
    #   2. Unsloth's lazy `UNSLOTH_MOE_GROUPED_MM_PROBE` MUST be disabled (`=0`, locking `UNSLOTH_MOE_BACKEND=grouped_mm`)
    #      BEFORE `import unsloth`! Otherwise on Step 1's checkpointed forward, the probe runs an inner `.backward()`
    #      inside `torch.utils.checkpoint`, catches `_StopRecomputationError`, saves 3 extra probe tensors (`286` vs `283`),
    #      and crashes micro-step 0 backward with `torch.utils.checkpoint.CheckpointError`!
    os.environ.setdefault("UNSLOTH_MOE_GROUPED_MM_PROBE", "0")
    os.environ.setdefault("UNSLOTH_MOE_BACKEND", "grouped_mm")
    skip_unsloth = False

    import unsloth  # noqa: F401 — MUST be imported before transformers/trl/peft for Unsloth kernels & deepseek_v41 registration!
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

    num_cuda_devices = max(1, torch.cuda.device_count())
    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = gpu_props.name if num_cuda_devices == 1 else f"{num_cuda_devices}x {gpu_props.name}"
    gpu_total_gib = round(gpu_props.total_memory / (1024**3), 2)
    cluster_vram_gib = round(
        sum(torch.cuda.get_device_properties(i).total_memory for i in range(num_cuda_devices)) / (1024**3),
        2,
    )
    hourly_usd = GPU_HOURLY_USD.get(gpu_spec.upper(), 3.39)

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
        ckpts = (
            sorted(
                (
                    p
                    for p in (src_root / "sft_ckpt").glob("checkpoint-*")
                    if (p / "adapter_config.json").is_file() and (p / "adapter_model.safetensors").is_file()
                ),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
            )
            if (src_root / "sft_ckpt").is_dir()
            else []
        )
        # Always prefer pure pre-DPO SFT weights (`sft_final_backup`, then latest `sft_ckpt/checkpoint-*`)
        # BEFORE falling back to `src_root` so forking from an older combined SFT+DPO run (e.g. `bf_ops_v1`)
        # never stacks new training on top of DPO-shifted weights!
        if (src_sft_bak / "adapter_config.json").is_file() and (src_sft_bak / "adapter_model.safetensors").is_file():
            seed_dir = src_sft_bak
        elif ckpts:
            seed_dir = ckpts[-1]
        elif (src_root / "adapter_config.json").is_file() and (src_root / "adapter_model.safetensors").is_file():
            seed_dir = src_root
        else:
            seed_dir = src_root
        if not (seed_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"--from-adapter source not found on Volume: {seed_dir}")
        _sh_seed.rmtree(out_dir / "sft_ckpt", ignore_errors=True)
        _sh_seed.rmtree(out_dir / "dpo_ckpt", ignore_errors=True)
        (out_dir / "rolling_ckpt_meta.json").unlink(missing_ok=True)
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
    # Resolve family-calibrated `reasoning_effort` (`"xhigh"` -> `Reasoning strength: 512.` on `muse_glimmer`,
    # `"high"` on `qwen4_moe`, `"low"` default) so SFT/DPO/OPD prompt headers match rollout & eval serving!
    eff_reasoning_effort = (
        str(reasoning_effort).strip()
        if (reasoning_effort is not None and str(reasoning_effort).strip())
        else str(getattr(family_spec, "default_reasoning_effort", None) or "low")
    )

    if merge_only:
        resume_adapter = True
        merge_16bit = True
    sft_rows = _unpack_jsonl_arg(sft_jsonl) if not (merge_only or dpo_only or inspect_only) else []
    if sft_rows and (include_tags or exclude_tags):
        eff_rep = min(0.85, max(0.0, float(replay_ratio or 0.0)))
        if include_tags and eff_rep > 0.0:
            inc_set = _parse_tag_csv(include_tags)
            exc_set = _parse_tag_csv(exclude_tags)
            matched_sft = [r for r in sft_rows if _row_matches_tag_filter(r, inc_set, exc_set)]
            pool_replay = [
                r
                for r in sft_rows
                if not _row_matches_tag_filter(r, inc_set, set()) and _row_matches_tag_filter(r, set(), exc_set)
            ]
            want_rep = min(len(pool_replay), max(1, int(round(len(matched_sft) * eff_rep / max(0.05, 1.0 - eff_rep))))) if matched_sft and pool_replay else 0
            if want_rep > 0:
                stride = len(pool_replay) / float(want_rep)
                chosen_rep = [pool_replay[min(len(pool_replay) - 1, int(i * stride))] for i in range(want_rep)]
                blended: list[dict[str, Any]] = []
                ri = 0
                ratio_step = len(matched_sft) / float(max(1, len(chosen_rep)))
                for mi, m_row in enumerate(matched_sft):
                    blended.append(m_row)
                    while ri < len(chosen_rep) and (mi + 1) >= int((ri + 1) * ratio_step):
                        blended.append(chosen_rep[ri])
                        ri += 1
                while ri < len(chosen_rep):
                    blended.append(chosen_rep[ri])
                    ri += 1
                dropped_sft_tags = len(sft_rows) - len(blended)
                sft_rows = blended
            else:
                sft_rows, dropped_sft_tags = matched_sft, len(sft_rows) - len(matched_sft)
            _record_ev(
                {
                    "event": "stage",
                    "stage": "filtered_sft_tags",
                    "job_id": job_id,
                    "kept": len(sft_rows),
                    "matched_focus": len(matched_sft),
                    "replay_blended": len(sft_rows) - len(matched_sft),
                    "replay_ratio": eff_rep,
                    "dropped": dropped_sft_tags,
                    "include_tags": include_tags,
                    "exclude_tags": exclude_tags,
                }
            )
        else:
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
        use_4bit = False if family_spec.family == "deepseek_frontier" else True
    elif mode_clean in ("false", "0", "16bit", "bf16", "no"):
        use_4bit = False
    elif family_spec.family == "deepseek_frontier":
        # `DeepSeek-V4.1` checkpoints already ship native quantized MXFP4 routed experts + FP8/BF16 dense layers;
        # passing `BitsAndBytesConfig(load_in_4bit=True)` on top raises `ValueError: model is already quantized`!
        use_4bit = False
    else:
        use_4bit = bool(
            family_spec.default_load_in_4bit or (cluster_vram_gib < family_spec.min_vram_gib_for_16bit_lora)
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
        # Also skip NVMe copy on `inspect_only` / `merge_only` OR when a 510 GB frontier MoE checkpoint
        # (`DeepSeek-V4.1`) exceeds container-local 512 GiB `/tmp` disk with a 48 GiB safety reserve!
        if needs_merged_export and use_4bit:
            load_repo = target_repo
        elif inspect_only or merge_only:
            load_repo = local_snapshot
        else:
            import shutil as _sh_disk

            snap_bytes = measure_directory_bytes(Path(local_snapshot))
            try:
                free_tmp_bytes = _sh_disk.disk_usage("/tmp").free
            except OSError:
                free_tmp_bytes = 0
            if 0 < snap_bytes <= (free_tmp_bytes - 48 * (1024**3)):
                nvme_copy = Path("/tmp/local_model_nvme")
                t_cp0 = time.monotonic()
                stage_dir_to_nvme_parallel(
                    Path(local_snapshot),
                    nvme_copy,
                    workers=8,
                    log_prefix="[baffle-forge]",
                )
                nvme_s = round(time.monotonic() - t_cp0, 2)
                _record_ev({"event": "stage", "stage": "nvme_staged", "job_id": job_id, "nvme_sec": nvme_s})
                load_repo = str(nvme_copy)
            else:
                _record_ev(
                    {
                        "event": "stage",
                        "stage": "streaming_from_volume",
                        "job_id": job_id,
                        "ckpt_gib": round(snap_bytes / (1024**3), 1),
                        "free_nvme_gib": round(free_tmp_bytes / (1024**3), 1),
                    }
                )
                load_repo = local_snapshot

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

    raw_vlm_processor: Any | None = None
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
        requires_sharded_hf_peft = (
            family_spec.family in ("ripple_dense", "ripple_instruct", "deepseek_frontier") or num_cuda_devices > 1
        )
        try:
            if requires_sharded_hf_peft:
                raise RuntimeError(
                    f"{family_spec.family} ({num_cuda_devices} GPU) routes directly to multi-GPU device_map='auto' HF+PEFT loader"
                )
            model, tokenizer = FastModel.from_pretrained(
                model_name=str(peft_source_dir),
                max_seq_length=max_seq_length,
                load_in_4bit=use_4bit,
                full_finetuning=False,
                trust_remote_code=family_spec.trust_remote_code,
            )
            tokenizer, raw_vlm_processor = _unwrap_text_tokenizer(tokenizer)
            if not merge_only:
                FastModel.for_training(model)
        except Exception as fast_peft_err:
            if not (
                family_spec.trust_remote_code
                or requires_sharded_hf_peft
                or family_spec.family in ("muse_glimmer", "gemma", "inkling2", "inkling2_varloop")
            ):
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
                    "num_gpus": num_cuda_devices,
                    "reason": str(fast_peft_err)[:180],
                }
            )
            tok_src = str(peft_source_dir) if (peft_source_dir / "tokenizer_config.json").is_file() else load_repo
            tokenizer = AutoTokenizer.from_pretrained(
                tok_src,
                trust_remote_code=bool(family_spec.trust_remote_code or family_spec.family == "deepseek_frontier"),
            )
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
            load_kw: dict[str, Any] = {
                "dtype": torch.bfloat16,
                "device_map": "auto",
                "low_cpu_mem_usage": True,
                "trust_remote_code": bool(family_spec.trust_remote_code or family_spec.family == "deepseek_frontier"),
            }
            if bnb_cfg is not None:
                load_kw["quantization_config"] = bnb_cfg
            try:
                base_m = AutoModelForCausalLM.from_pretrained(load_repo, **load_kw)
            except ValueError:
                from transformers import AutoModelForImageTextToText

                base_m = AutoModelForImageTextToText.from_pretrained(load_repo, **load_kw)
            if hasattr(base_m, "config"):
                base_m.config._name_or_path = target_repo
            # NEVER shrink padded pretrained vocab tables (e.g. `Ripple-65B-Preview` has `len(tokenizer)=100278`
            # but `vocab_size=100352`, where slot `100278` holds `DFlash2`'s trained `mask_token_id` embedding!).
            if len(tokenizer) > base_m.get_input_embeddings().weight.shape[0]:
                base_m.resize_token_embeddings(len(tokenizer))
            if not merge_only and family_spec.family != "deepseek_frontier":
                gc_report = _enable_activation_checkpointing_any_arch(base_m, use_reentrant=False)
            model = PeftModel.from_pretrained(base_m, str(peft_source_dir), is_trainable=not merge_only)
            _pin_hf_device_map_for_trainer(model, base_m)
            if not merge_only:
                if family_spec.family == "deepseek_frontier" and not inspect_only:
                    try:
                        _rw_dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
                        _rw_ids = torch.ones((1, 8), dtype=torch.long, device=_rw_dev)
                        model.train()
                        with torch.enable_grad():
                            _rw_out = model(input_ids=_rw_ids, labels=_rw_ids, use_cache=False)
                            _rw_out.loss.backward()
                        model.zero_grad(set_to_none=True)
                        del _rw_out, _rw_ids
                        torch.cuda.empty_cache()
                    except Exception:
                        model.zero_grad(set_to_none=True)
                gc_report = _enable_activation_checkpointing_any_arch(model, use_reentrant=False)
                if family_spec.family == "deepseek_frontier" and not inspect_only:
                    try:
                        _rw_dev2 = next(p.device for p in model.parameters() if p.device.type == "cuda")
                        _rw_ids2 = torch.ones((1, 8), dtype=torch.long, device=_rw_dev2)
                        with torch.enable_grad():
                            _rw_out2 = model(input_ids=_rw_ids2, labels=_rw_ids2, use_cache=False)
                            _rw_out2.loss.backward()
                        model.zero_grad(set_to_none=True)
                        del _rw_out2, _rw_ids2
                        torch.cuda.empty_cache()
                    except torch.utils.checkpoint.CheckpointError:
                        model.zero_grad(set_to_none=True)
                        os.environ["UNSLOTH_ENABLE_SMART_GC"] = "0"
                        gc_report = _enable_activation_checkpointing_any_arch(model, use_reentrant=True)
                    except Exception:
                        model.zero_grad(set_to_none=True)

        if getattr(family_spec, "use_sovereign_template_on_lora", False):
            tokenizer.chat_template = SOVEREIGN_CHATML_TEMPLATE
        elif family_spec.family == "deepseek_frontier":
            tokenizer.chat_template = BAFFLE_DEEPSEEK_V41_TEMPLATE
        elif getattr(family_spec, "uses_native_reasoning_field", False):
            resolved_tpl = resolve_baffle_chat_template_for_family(family_spec)
            if resolved_tpl:
                tokenizer.chat_template = resolved_tpl
            if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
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
                    for cfg_attr in ("generation_config", "config"):
                        gcfg = getattr(g_owner, cfg_attr, None) if g_owner is not None else None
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
        requires_sharded_hf_peft = (
            family_spec.family in ("ripple_dense", "ripple_instruct", "deepseek_frontier") or num_cuda_devices > 1
        )
        base_m_ref = None
        try:
            if requires_sharded_hf_peft:
                raise RuntimeError(
                    f"{family_spec.family} ({num_cuda_devices} GPU) routes directly to multi-GPU device_map='auto' HF+PEFT loader"
                )
            model, tokenizer = FastModel.from_pretrained(
                model_name=load_repo,
                max_seq_length=max_seq_length,
                load_in_4bit=use_4bit,
                full_finetuning=False,
                trust_remote_code=family_spec.trust_remote_code,
            )
            tokenizer, raw_vlm_processor = _unwrap_text_tokenizer(tokenizer)
        except Exception as fast_load_err:
            if not (
                family_spec.trust_remote_code
                or requires_sharded_hf_peft
                or family_spec.family in ("muse_glimmer", "gemma", "inkling2", "inkling2_varloop")
            ):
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
                    "num_gpus": num_cuda_devices,
                    "reason": str(fast_load_err)[:180],
                }
            )
            tokenizer = AutoTokenizer.from_pretrained(
                load_repo,
                trust_remote_code=bool(family_spec.trust_remote_code or family_spec.family == "deepseek_frontier"),
            )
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
            load_kw = {
                "dtype": torch.bfloat16,
                "device_map": "auto",
                "low_cpu_mem_usage": True,
                "trust_remote_code": bool(family_spec.trust_remote_code or family_spec.family == "deepseek_frontier"),
            }
            if bnb_cfg is not None:
                load_kw["quantization_config"] = bnb_cfg
            try:
                model = AutoModelForCausalLM.from_pretrained(load_repo, **load_kw)
            except ValueError:
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(load_repo, **load_kw)
            base_m_ref = model
            if hasattr(model, "config"):
                model.config._name_or_path = target_repo
            if use_4bit:
                from peft import prepare_model_for_kbit_training

                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=False,
                )
            if family_spec.family != "deepseek_frontier":
                gc_report = _enable_activation_checkpointing_any_arch(model, use_reentrant=False)

        # Base-checkpoint Sovereign ChatML & atomic special-token preparation (`Ripple-65B-Base-Preview`!):
        #   1. Injects `SOVEREIGN_CHATML_TEMPLATE` (zero `<tool_call>` JSON-escaping attractor + `enable_thinking` toggle).
        #   2. Verifies `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` are single atomic token IDs; if any are
        #      missing or split into subwords, adds them and mean-initializes new embedding/lm_head rows!
        #   3. Binds `eos_token = "<|im_end|>"` so generation halts cleanly at turn boundaries.
        special_token_report: dict[str, Any] = {}
        if getattr(family_spec, "use_sovereign_template_on_lora", False):
            tokenizer.chat_template = SOVEREIGN_CHATML_TEMPLATE
        elif family_spec.family == "deepseek_frontier":
            tokenizer.chat_template = BAFFLE_DEEPSEEK_V41_TEMPLATE
            if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
        elif getattr(family_spec, "uses_native_reasoning_field", False):
            resolved_tpl = resolve_baffle_chat_template_for_family(family_spec)
            if resolved_tpl:
                tokenizer.chat_template = resolved_tpl
            if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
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
                eos_list = [im_end_id] + ([orig_eos] if isinstance(orig_eos, int) and orig_eos != im_end_id else [])
                eff_eos = eos_list if len(eos_list) > 1 else im_end_id
                for cfg_attr in ("generation_config", "config"):
                    gcfg = getattr(model, cfg_attr, None)
                    if gcfg is not None:
                        gcfg.eos_token_id = eff_eos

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

        # Honor `family_spec.lora_alpha_ratio` (`1.0` on RL-calibrated `deepseek_frontier` and `muse_glimmer`
        # so LoRA updates preserve deliberative CoT length calibration; `2.0` default on standard checkpoints).
        eff_lora_alpha = max(1, int(round(lora_rank * float(getattr(family_spec, "lora_alpha_ratio", 2.0) or 2.0))))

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
                    lora_alpha=eff_lora_alpha,
                    lora_dropout=0,
                    bias="none",
                    use_gradient_checkpointing="unsloth",
                    random_state=3407,
                )
            except Exception:
                model = FastModel.get_peft_model(
                    model,
                    r=lora_rank,
                    lora_alpha=eff_lora_alpha,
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
                lora_alpha=eff_lora_alpha,
                lora_dropout=0,
                bias="none",
                target_modules=matched_targets or QWEN_LORA_TARGETS,
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )
        else:
            from peft import LoraConfig, get_peft_model

            if family_spec.family == "deepseek_frontier":
                peft_targets: str | list[str] = resolve_deepseek_v41_lora_targets(model)
            elif getattr(family_spec, "disable_multimodal_images", False) or getattr(
                family_spec, "freeze_vision_tower_in_lora", False
            ):
                # Scope PEFT strictly to language-backbone projections (excluding frozen ViT-G/14 perception/projector modules)
                # on VLM-wrapped checkpoints like `MuseGlimmerForConditionalGeneration` so vLLM `--enable-lora` loads cleanly!
                allowed_leaves = set(matched_targets or QWEN_LORA_TARGETS)
                vision_exclude = ("vision_tower", "vision_model", "visual", "multi_modal_projector", "mm_projector", "perception")
                lang_full_names = [
                    name
                    for name, mod in model.named_modules()
                    if "." in name
                    and name.rsplit(".", 1)[-1] in allowed_leaves
                    and not any(vx in name.lower() for vx in vision_exclude)
                    and _is_lora_eligible_linear(mod, name.rsplit(".", 1)[-1])
                ]
                peft_targets = lang_full_names if lang_full_names else list(allowed_leaves)
            else:
                peft_targets = matched_targets or QWEN_LORA_TARGETS
            peft_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=eff_lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=peft_targets,
                modules_to_save=extra_save_mods or None,
            )
            model = get_peft_model(model, peft_cfg)
            _pin_hf_device_map_for_trainer(model, base_m_ref)
            if family_spec.family == "deepseek_frontier" and not merge_only:
                if not inspect_only:
                    # 1. Warm up ALL lazy multi-GPU FP8/MXFP4 Triton `grouped_mm`, `DeepseekV41Compressor`, RoPE,
                    #    and host-pinned `Engram` autograd buffers with 1 tiny UN-CHECKPOINTED forward+backward pass
                    #    BEFORE enabling `torch.utils.checkpoint`, so forward #1 vs recomputation tensor counts match 100%!
                    try:
                        _w_dev = next(p.device for p in model.parameters() if p.device.type == "cuda")
                        _w_ids = torch.ones((1, 8), dtype=torch.long, device=_w_dev)
                        model.train()
                        with torch.enable_grad():
                            _w_out = model(input_ids=_w_ids, labels=_w_ids, use_cache=False)
                            _w_out.loss.backward()
                        model.zero_grad(set_to_none=True)
                        del _w_out, _w_ids
                        torch.cuda.empty_cache()
                    except Exception as _warm_err:
                        model.zero_grad(set_to_none=True)
                        _record_ev(
                            {
                                "event": "stage",
                                "stage": "deepseek_pre_gc_warmup_note",
                                "job_id": job_id,
                                "note": str(_warm_err)[:180],
                            }
                        )
                gc_report = _enable_activation_checkpointing_any_arch(model, use_reentrant=False)
                if not inspect_only:
                    # 2. Verify checkpointed backward in <0.5s before tokenizing dataset; if any custom layer still
                    #    trips non-reentrant `CheckpointError`, immediately switch to `use_reentrant=True`!
                    try:
                        _w_dev2 = next(p.device for p in model.parameters() if p.device.type == "cuda")
                        _w_ids2 = torch.ones((1, 8), dtype=torch.long, device=_w_dev2)
                        with torch.enable_grad():
                            _w_out2 = model(input_ids=_w_ids2, labels=_w_ids2, use_cache=False)
                            _w_out2.loss.backward()
                        model.zero_grad(set_to_none=True)
                        del _w_out2, _w_ids2
                        torch.cuda.empty_cache()
                    except torch.utils.checkpoint.CheckpointError:
                        model.zero_grad(set_to_none=True)
                        os.environ["UNSLOTH_ENABLE_SMART_GC"] = "0"
                        gc_report = _enable_activation_checkpointing_any_arch(model, use_reentrant=True)
                    except Exception:
                        model.zero_grad(set_to_none=True)

    ricursive_fast_report: dict[str, Any] = {}
    if family_spec.family in ("ripple_dense", "ripple_instruct") and not merge_only:
        ricursive_fast_report = _patch_ricursive_for_fast_training(
            model,
            gpu_total_gib=gpu_total_gib,
            max_seq_length=max_seq_length,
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
            "family": family_spec.family,
            "load_in_4bit": use_4bit,
            "hf_peft_fallback": used_hf_peft_fallback,
            "ricursive_fast_patch": ricursive_fast_report or None,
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
            tpl_kw["reasoning_effort"] = eff_reasoning_effort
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
        probe_specials = (
            ("<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>")
            if family_spec.family == "muse_glimmer"
            else ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
        )
        for tok_s in probe_specials:
            tok_probe[tok_s] = {
                "id": tokenizer.convert_tokens_to_ids(tok_s),
                "encodeNoSpecial": tokenizer.encode(tok_s, add_special_tokens=False),
            }
        cfg_obj = getattr(model, "config", None)
        text_cfg_obj = (
            getattr(cfg_obj, "language_config", None)
            or getattr(cfg_obj, "text_config", None)
            or cfg_obj
        )
        eff_layer_types = getattr(cfg_obj, "layer_types", None) or getattr(text_cfg_obj, "layer_types", None)
        inspect_meta = {
            "mode": "inspect_only",
            "jobId": job_id,
            "baseModel": base_model,
            "family": family_spec.family,
            "modelType": getattr(cfg_obj, "model_type", None),
            "architectures": getattr(cfg_obj, "architectures", None),
            "processorClass": raw_vlm_processor.__class__.__name__ if raw_vlm_processor is not None else None,
            "tokenizerClass": tokenizer.__class__.__name__,
            "numHiddenLayers": getattr(cfg_obj, "num_hidden_layers", None) or getattr(text_cfg_obj, "num_hidden_layers", None),
            "hiddenSize": getattr(cfg_obj, "hidden_size", None) or getattr(text_cfg_obj, "hidden_size", None),
            "vocabSize": len(tokenizer),
            "eosToken": getattr(tokenizer, "eos_token", None),
            "eosTokenId": getattr(tokenizer, "eos_token_id", None),
            "specialTokens": tok_probe,
            "layerTypesSummary": (
                {lt: list(eff_layer_types).count(lt) for lt in set(eff_layer_types)}
                if eff_layer_types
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
            "reasoningEffort": eff_reasoning_effort,
            "responseDelimiters": list(detected_delim) if detected_delim else None,
            "renderedPreview": rendered_probe[:420],
            "elapsedSec": round(time.monotonic() - t0, 2),
        }
        hf_vol.commit()
        _record_ev({"event": "done", **inspect_meta})
        return inspect_meta

    # Shared mid-run control state + rolling auto-checkpointing so a container timeout NEVER loses weights!
    ctl_state = {
        "last_seq": 0,
        "stopped_all": False,
        "lr_scale": 1.0,
        "last_completed_step": prev_sft_step,
        "last_saved_step": prev_sft_step,
    }
    auto_save_every = 50

    def _persist_chat_template_jinja(dest_dir: Path) -> None:
        canonical_tpl = resolve_baffle_chat_template_for_family(family_spec)
        tpl_str = canonical_tpl if canonical_tpl else getattr(tokenizer, "chat_template", None)
        if tpl_str and isinstance(tpl_str, str):
            (dest_dir / "chat_template.jinja").write_text(tpl_str, encoding="utf-8")
            # `transformers >= 4.46` strips `"chat_template"` out of `tokenizer_config.json` into `chat_template.jinja`
            # on `tokenizer.save_pretrained()`, which causes Hugging Face Hub's UI badge and older loaders to think
            # no chat template exists! Stamp it into BOTH files so every consumer works out of the box.
            tcfg_p = dest_dir / "tokenizer_config.json"
            if tcfg_p.is_file():
                try:
                    tcfg_obj = json.loads(tcfg_p.read_text(encoding="utf-8"))
                    if tcfg_obj.get("chat_template") != tpl_str:
                        tcfg_obj["chat_template"] = tpl_str
                        tcfg_p.write_text(json.dumps(tcfg_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                except (OSError, ValueError):
                    pass

    def _save_rolling_latest(phase: str, step_num: int, reason: str = "periodic") -> None:
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        _persist_chat_template_jinja(out_dir)
        ctl_state["last_saved_step"] = step_num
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
                chosen_r = round(float(logs.get("rewards/chosen", 0.0)), 4)
                rejected_r = round(float(logs.get("rewards/rejected", 0.0)), 4)
                ev["reward_margin"] = margin_val
                ev["reward_acc"] = round(float(logs.get("rewards/accuracies", 0.0)), 4)
                ev["chosen_reward"] = chosen_r
                ev["rejected_reward"] = rejected_r
                # Early-stop guards against DPO margin saturation & chosen log-prob drift!
                # Track EMA smoothly from step 2 onward (after step-1 lr=0 warmup) instead of jumping cold at step 15,
                # and stop cleanly once `margin_ema >= dpo_max_margin` (default 1.5, ~4.3 nats at beta=0.35) OR if
                # `chosen_reward_ema` drifts negative while preference separation is already established!
                cur_gstep = int(state.global_step)
                if self.phase == "dpo" and cur_gstep >= 2:
                    prev_m_ema = getattr(self, "margin_ema", None)
                    self.margin_ema = margin_val if prev_m_ema is None else (0.60 * prev_m_ema + 0.40 * margin_val)
                    prev_c_ema = getattr(self, "chosen_reward_ema", None)
                    self.chosen_reward_ema = chosen_r if prev_c_ema is None else (0.60 * prev_c_ema + 0.40 * chosen_r)
                    over_cnt = int(getattr(self, "over_cap_streak", 0))
                    self.over_cap_streak = (over_cnt + 1) if (dpo_max_margin > 0 and margin_val >= dpo_max_margin) else 0
                    min_guard_step = max(4, min(7, int(getattr(args, "warmup_steps", 2) or 2) + 2))
                    if dpo_max_margin > 0 and cur_gstep >= min_guard_step:
                        spike_tripped = (margin_val >= dpo_max_margin * 1.35 and raw_loss < 0.26) or (self.over_cap_streak >= 2)
                        if self.margin_ema >= dpo_max_margin or spike_tripped:
                            control.should_training_stop = True
                            _record_ev(
                                {
                                    "event": "stage",
                                    "stage": "dpo_margin_guard_stop",
                                    "job_id": job_id,
                                    "step": cur_gstep,
                                    "margin_ema": round(self.margin_ema, 3),
                                    "margin_step": margin_val,
                                    "chosen_reward_ema": round(self.chosen_reward_ema, 3),
                                    "cap": dpo_max_margin,
                                }
                            )
                        elif cur_gstep >= 5 and self.chosen_reward_ema < -0.20 and self.margin_ema >= (dpo_max_margin * 0.45):
                            control.should_training_stop = True
                            _record_ev(
                                {
                                    "event": "stage",
                                    "stage": "dpo_chosen_drift_guard_stop",
                                    "job_id": job_id,
                                    "step": cur_gstep,
                                    "margin_ema": round(self.margin_ema, 3),
                                    "chosen_reward_ema": round(self.chosen_reward_ema, 3),
                                }
                            )
            _record_ev(ev)
            return control

        def on_step_end(self, args, state, control, optimizer=None, **kwargs):
            cur_step = int(state.global_step)
            if self.phase == "sft":
                ctl_state["last_completed_step"] = cur_step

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
                import gc as _gc_probe

                _was_training = model.training
                _seen_cfgs: set[int] = set()
                _cache_holders: list[tuple[Any, bool]] = []
                for _mod in model.modules():
                    _cfg = getattr(_mod, "config", None)
                    for _sub_cfg in (
                        _cfg,
                        getattr(_cfg, "text_config", None) if _cfg is not None else None,
                        getattr(_cfg, "language_config", None) if _cfg is not None else None,
                    ):
                        if _sub_cfg is not None and id(_sub_cfg) not in _seen_cfgs and hasattr(_sub_cfg, "use_cache"):
                            _seen_cfgs.add(id(_sub_cfg))
                            _cache_holders.append((_sub_cfg, bool(_sub_cfg.use_cache)))
                            _sub_cfg.use_cache = True
                try:
                    torch.cuda.empty_cache()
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
                        cot_mode=cot_mode,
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
                    # CRITICAL: Unsloth's patched `model.generate(...)` internally invokes `FastModel.for_inference(model)`,
                    # which disables `gradient_checkpointing` across all decoder layers and flips `use_cache=True` on nested
                    # VLM `language_model` modules (`70.88 GiB` -> `176.73 GiB` OOM on the very next training step!).
                    # Explicitly restore `FastModel.for_training(...)` + layer gradient checkpointing + `use_cache=False`!
                    if _was_training:
                        if not skip_unsloth and not used_hf_peft_fallback:
                            try:
                                FastModel.for_training(model, use_gradient_checkpointing="unsloth")
                            except TypeError:
                                FastModel.for_training(model)
                        elif used_hf_peft_fallback:
                            _enable_activation_checkpointing_any_arch(
                                model,
                                use_reentrant=bool(getattr(model, "_baffle_gc_reentrant", False)),
                            )
                        model.train()
                        for _mod in model.modules():
                            if hasattr(_mod, "gradient_checkpointing") and isinstance(
                                getattr(_mod, "gradient_checkpointing"), bool
                            ):
                                _mod.gradient_checkpointing = True
                    for _cfg, _prev_uc in _cache_holders:
                        _cfg.use_cache = False if _was_training else _prev_uc
                    _gc_probe.collect()
                    torch.cuda.empty_cache()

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

    uses_sovereign_jinja = bool(
        family_spec.inject_sovereign_chatml or getattr(family_spec, "use_sovereign_template_on_lora", False)
    )

    use_native_reasoning_field = (
        bool(getattr(family_spec, "uses_native_reasoning_field", False) or family_spec.family == "deepseek_frontier")
        and not uses_sovereign_jinja
    )

    def _render_chat(
        messages: list[dict],
        add_gen: bool = False,
        extra_tpl_kwargs: dict[str, Any] | None = None,
    ) -> str:
        norm_extra = normalize_harness_template_kwargs(extra_tpl_kwargs)
        uses_baffle_native_jinja = uses_sovereign_jinja or use_native_reasoning_field
        eff_msgs = messages if uses_baffle_native_jinja else apply_harness_mode_to_messages(messages, norm_extra)
        tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen}
        if family_spec.supports_reasoning_effort_kwarg:
            row_re = (
                extra_tpl_kwargs.get("reasoning_effort")
                if isinstance(extra_tpl_kwargs, dict) and extra_tpl_kwargs.get("reasoning_effort") is not None
                else eff_reasoning_effort
            )
            tpl_kwargs["reasoning_effort"] = row_re
        if uses_sovereign_jinja and norm_extra:
            tpl_kwargs.update(norm_extra)
        elif use_native_reasoning_field:
            if norm_extra:
                tpl_kwargs.update(norm_extra)
        else:
            if family_spec.supports_enable_thinking_kwarg and "enable_thinking" in norm_extra:
                tpl_kwargs["enable_thinking"] = norm_extra["enable_thinking"]
        return tokenizer.apply_chat_template(eff_msgs, **tpl_kwargs)

    supports_think_kw = bool(
        family_spec.supports_enable_thinking_kwarg
        or family_spec.inject_sovereign_chatml
        or getattr(family_spec, "use_sovereign_template_on_lora", False)
    )
    pad_cotless_sft = bool(str(cot_mode or "strip").lower() == "keep" and supports_think_kw)
    # Detect if `tokenizer(text, add_special_tokens=True)` prepends a duplicate BOS onto template-rendered strings
    # that already start with `tokenizer.bos_token` (which Unsloth normally strips; handle natively when `skip_unsloth=True`!).
    _strip_leading_bos = ""
    if skip_unsloth:
        _cand_bos = getattr(tokenizer, "bos_token", None)
        if isinstance(_cand_bos, str) and _cand_bos:
            try:
                _probe_ids = tokenizer.encode(_cand_bos + "x", add_special_tokens=True)
                if len(_probe_ids) >= 2 and _probe_ids[0] == _probe_ids[1]:
                    _strip_leading_bos = _cand_bos
            except Exception:
                _strip_leading_bos = ""

    formatted_texts: list[dict[str, str]] = []
    padded_empty_think_flags: list[bool] = []
    compacted_sft_rows_count = 0
    dropped_overlong_sft_rows = 0
    if sft_rows:
        kept_sft_rows: list[dict[str, Any]] = []
        for r in sft_rows:
            comp_msgs, did_comp, fits_ctx = _compact_sft_messages_to_fit_context(
                r.get("messages") or [],
                max_seq_length=max_seq_length,
            )
            if not fits_ctx and len(sft_rows) > 8:
                # Never right-truncate a multi-turn trajectory mid-exploration (slicing off the final winning patch
                # & prose conclusion turn trains infinite exploration loops!).
                dropped_overlong_sft_rows += 1
                continue
            if did_comp:
                compacted_sft_rows_count += 1
                r = {**r, "messages": comp_msgs}
            kept_sft_rows.append(r)

            r_kw = r.get("chat_template_kwargs") or {}
            force_zero_cot_prefill = bool(supports_think_kw and (r_kw.get("enable_thinking") is False))
            row_allow_pad = pad_cotless_sft and not force_zero_cot_prefill
            proj_msgs = _apply_cot_mode_to_messages(
                r["messages"],
                cot_mode,
                pad_missing_cot=row_allow_pad,
                force_empty_think=force_zero_cot_prefill,
                native_reasoning_field=use_native_reasoning_field,
                family_name=family_spec.family,
            )
            last_proj_asst = next((m for m in reversed(proj_msgs) if m.get("role") == "assistant"), None)
            did_pad_empty_think = bool(
                (row_allow_pad or force_zero_cot_prefill)
                and last_proj_asst is not None
                and (
                    str(last_proj_asst.get("content") or "").startswith("<think>\n\n</think>\n")
                    or bool(last_proj_asst.get("empty_self_channel"))
                )
            )
            padded_empty_think_flags.append(did_pad_empty_think)
            rendered_row_txt = _render_chat(
                proj_msgs,
                add_gen=False,
                extra_tpl_kwargs=r.get("chat_template_kwargs"),
            )
            if _strip_leading_bos and rendered_row_txt.startswith(_strip_leading_bos):
                rendered_row_txt = rendered_row_txt[len(_strip_leading_bos) :]
            formatted_texts.append({"text": rendered_row_txt})
        sft_rows = kept_sft_rows
        if compacted_sft_rows_count > 0 or dropped_overlong_sft_rows > 0:
            _record_ev(
                {
                    "event": "stage",
                    "stage": "sft_context_tail_guard",
                    "job_id": job_id,
                    "kept": len(sft_rows),
                    "compacted_middle_obs": compacted_sft_rows_count,
                    "dropped_overlong": dropped_overlong_sft_rows,
                    "max_seq_length": max_seq_length,
                }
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

    if not dpo_only and not opd_only and not merge_only:
        # Keep `per_device_train_batch_size` matched to `trainer_state.json` when resuming an existing
        # checkpoint (avoiding HF Trainer's batch-size mismatch & dataloader-skip drift!), and cap `16k+`
        # 80-head batches below `[4, 80, 16384, 128]` (>2 GiB FP32 `int32` index boundary!). At `8k-16k`
        # seq len, `batch=1` on 65B already achieves ~3,300 FLOPs/byte (11x above B200's 281 ridge point)
        # with 0% sequence-padding waste.
        free_vram_gib = max(0.0, gpu_total_gib - base_reserved_gib)
        # Restore the *per-device* micro-batch the checkpoint was actually trained with.
        # `trainer_state.json["train_batch_size"]` is the EFFECTIVE batch (micro_batch * grad_accum), so feeding
        # it back in as the per-device micro-batch keeps the effective batch identical (accum collapses to 1)
        # while multiplying activation memory by `grad_accum` (1 -> 4 at 16k ctx on a 65B model ~= 4x
        # activations). That silently OOM-kills the container with no traceback, and the run replays the same
        # `checkpoint-N` forever (`per_device_train_batch_size: 4 (from args) != 1 (from trainer_state.json)`).
        ckpt_batch_size: int | None = None
        if latest_sft_ckpt is not None and (latest_sft_ckpt / "trainer_state.json").is_file():
            try:
                _ts_obj = json.loads((latest_sft_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
                _per_dev = _ts_obj.get("per_device_train_batch_size")
                _eff_bs = _ts_obj.get("train_batch_size")
                _accum = _ts_obj.get("gradient_accumulation_steps")
                if isinstance(_per_dev, int) and _per_dev >= 1:
                    ckpt_batch_size = int(_per_dev)
                elif isinstance(_eff_bs, int) and _eff_bs >= 1:
                    ckpt_batch_size = max(1, int(_eff_bs) // int(_accum)) if isinstance(_accum, int) and _accum >= 1 else 1
            except Exception:
                ckpt_batch_size = None

        if ckpt_batch_size is not None:
            sft_batch_size = ckpt_batch_size
        elif not is_inkling and max_seq_length <= 8192 and free_vram_gib >= 50.0 and int(grad_accum or 0) <= 0:
            sft_batch_size = 2
        else:
            sft_batch_size = 1
        default_eff_batch = 16 if family_spec.family == "deepseek_frontier" else 4
        eff_target_batch = (int(grad_accum) * sft_batch_size) if int(grad_accum or 0) >= 1 else default_eff_batch
        sft_grad_accum = int(grad_accum) if int(grad_accum or 0) >= 1 else max(1, default_eff_batch // sft_batch_size)
        # Only apply 0.5x safety decay on accidental un-checkpointed in-place `--resume`; never silently halve
        # an explicit `--from-adapter` branch LR!
        eff_sft_lr = learning_rate * (
            0.5 if (has_existing_adapter and latest_sft_ckpt is None and not (from_adapter and from_adapter.strip())) else 1.0
        )

        _prev_pad_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "right"

        import inspect as _inspect_sft
        _sft_cfg_params = set(_inspect_sft.signature(SFTConfig.__init__).parameters.keys())

        def _build_sft_trainer(mb_size: int, g_accum: int) -> SFTTrainer:
            sft_cfg_kwargs = dict(
                output_dir=str(out_dir / "sft_ckpt"),
                dataset_text_field="text",
                max_length=max_seq_length,
                per_device_train_batch_size=mb_size,
                gradient_accumulation_steps=g_accum,
                warmup_steps=min(15, max(1, (target_sft_steps // 12) if target_sft_steps >= 60 else (target_sft_steps // 4) if target_sft_steps > 0 else 10)),
                learning_rate=eff_sft_lr,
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
            if skip_unsloth and "gradient_checkpointing" in _sft_cfg_params:
                sft_cfg_kwargs["gradient_checkpointing"] = True
                if "gradient_checkpointing_kwargs" in _sft_cfg_params:
                    sft_cfg_kwargs["gradient_checkpointing_kwargs"] = {
                        "use_reentrant": bool(getattr(model, "_baffle_gc_reentrant", False))
                    }
            if mb_size > 1:
                if "train_sampling_strategy" in _sft_cfg_params:
                    sft_cfg_kwargs["train_sampling_strategy"] = "group_by_length"
                elif "group_by_length" in _sft_cfg_params:
                    sft_cfg_kwargs["group_by_length"] = True
            if target_sft_steps and target_sft_steps > 0:
                sft_cfg_kwargs["max_steps"] = target_sft_steps
            else:
                sft_cfg_kwargs["num_train_epochs"] = num_epochs

            tr = SFTTrainer(
                model=model,
                processing_class=tokenizer,
                train_dataset=sft_ds,
                args=SFTConfig(**sft_cfg_kwargs),
                callbacks=[BaffleLiveTelemetryCallback("sft")],
            )

            sample_rendered = formatted_texts[0]["text"] if formatted_texts else ""
            resp_delims = detect_response_delimiters(sample_rendered, family_spec) if sample_rendered else None
            if resp_delims:
                # Use `sft_turn_start_response_part` (`<|eot|><|start|>assistant` on `muse_glimmer`) when present so
                # internal `<|eom|><|start|>assistant to=user` channel switches stay inside one supervised turn span!
                turn_start_resp = getattr(family_spec, "sft_turn_start_response_part", None)
                eff_resp_part = (
                    turn_start_resp
                    if (isinstance(turn_start_resp, str) and turn_start_resp and turn_start_resp in sample_rendered)
                    else resp_delims[1]
                )
                try:
                    if skip_unsloth or train_on_responses_only is None:
                        tr = _apply_native_response_only_loss_mask(
                            tr,
                            tokenizer,
                            instruction_part=resp_delims[0],
                            response_part=eff_resp_part,
                        )
                    else:
                        tr = train_on_responses_only(
                            tr,
                            instruction_part=resp_delims[0],
                            response_part=eff_resp_part,
                        )
                    # Guard multi-turn `--cot keep`, Turn-2 CoW sandbox recovery turns, & truncated historical stubs:
                    #   1. Under `cot_mode == "keep"`, `_apply_cot_mode_to_messages` strips `<think>` from historical
                    #      assistant turns (`0 .. k-1`) to match `BaffleAgent` runtime `clear_thinking=True` KV history,
                    #      keeping `<think>...</think>` ONLY on the final assistant turn (`k`). Leaving earlier stripped
                    #      turns unmasked trains `P(<think>) -> 0` on 80%+ of multi-turn tokens!
                    #   2. In ALL modes (`strip` & `keep`), mask Turn-1 broken sandbox errors (`tx-sandbox-recovery` /
                    #      `:live_turn2`) and historical `[…large ops payload omitted...]` stubs to `-100`.
                    row_mask_meta = [
                        _row_requires_final_turn_only_loss_mask(
                            r,
                            cot_mode,
                            native_reasoning_field=use_native_reasoning_field,
                        )
                        for r in sft_rows
                    ]
                    row_rejected_turns = [_find_rejected_assistant_turn_indices(r) for r in sft_rows]

                    # Collect atomic turn-closing boundary token IDs (`<|im_end|>`, `<|eot|>`, etc.) so accidental
                    # `AddedToken` collisions inside prose/code are masked (`labels = -100`) everywhere EXCEPT
                    # the genuine turn-closing boundary at the end of a span!
                    _unk_tid = getattr(tokenizer, "unk_token_id", None)
                    _boundary_tids: set[int] = set()
                    for _btok in (
                        "<|im_end|>",
                        "<|im_start|>",
                        "<|endoftext|>",
                        "<｜end▁of▁sentence｜>",
                        "<｜User｜>",
                        "<｜Assistant｜>",
                        "<｜System｜>",
                        *(getattr(family_spec, "atomic_boundary_tokens", ()) or ()),
                    ):
                        try:
                            _bid = tokenizer.convert_tokens_to_ids(_btok)
                            if isinstance(_bid, int) and _bid >= 0 and _bid != _unk_tid:
                                _boundary_tids.add(_bid)
                        except Exception:
                            pass

                    # On `deepseek_frontier` (`baffle_deepseek_v41.jinja`), `add_generation_prompt=True` already
                    # prefills `<｜Assistant｜><think>` (`:think`) or `<｜Assistant｜></think>` (`:nocot`), whereas
                    # `train_on_responses_only(..., response_part="<｜Assistant｜>")` starts supervising at `<think>` / `</think>`.
                    # Masking that single prompt-prefilled tag token aligns Token 0 of SFT gradient with Token 0 of vLLM decode!
                    _prefilled_think_tag_tids: set[int] = set()
                    if family_spec.family == "deepseek_frontier" and use_native_reasoning_field:
                        for _ttok in ("<think>", "</think>"):
                            try:
                                _tid = tokenizer.convert_tokens_to_ids(_ttok)
                                if isinstance(_tid, int) and _tid >= 0 and _tid != _unk_tid:
                                    _prefilled_think_tag_tids.add(_tid)
                            except Exception:
                                pass

                    _empty_think_prefix_len = 0
                    if any(padded_empty_think_flags):
                        try:
                            _et_str = (
                                " to=self<|message|><|eom|><|start|>assistant to=user<|message|>"
                                if family_spec.family == "muse_glimmer"
                                else "<think>\n\n</think>\n"
                            )
                            _et_ids = tokenizer.encode(_et_str, add_special_tokens=False)
                            if isinstance(_et_ids, list) and 1 <= len(_et_ids) <= 24:
                                _empty_think_prefix_len = len(_et_ids)
                        except Exception:
                            _empty_think_prefix_len = 0

                    if hasattr(tr, "train_dataset") and "labels" in tr.train_dataset.column_names and (
                        any(flag for flag, _ in row_mask_meta)
                        or any(bool(s) for s in row_rejected_turns)
                        or _boundary_tids
                        or _empty_think_prefix_len > 0
                        or _prefilled_think_tag_tids
                    ):
                        def _mask_prior_and_interior_eos(example: dict[str, Any], idx: int) -> dict[str, Any]:
                            lbls = list(example["labels"])
                            spans: list[tuple[int, int]] = []
                            in_span = False
                            s0 = 0
                            for pos, val in enumerate(lbls):
                                if val != -100 and not in_span:
                                    in_span = True
                                    s0 = pos
                                elif val == -100 and in_span:
                                    in_span = False
                                    spans.append((s0, pos))
                            if in_span:
                                spans.append((s0, len(lbls)))
                            # 0. Mask template-prefilled `<think>` / `</think>` at `sp_start` on `deepseek_frontier`
                            if _prefilled_think_tag_tids:
                                for sp_start, sp_end in spans:
                                    if (sp_end - sp_start) >= 2 and lbls[sp_start] in _prefilled_think_tag_tids:
                                        lbls[sp_start] = -100
                            # 1. Mask accidental interior `<|im_end|>` / `<|im_start|>` tokens strictly inside a span
                            #    (keep the final 2 tokens of each span untouched so real turn-ending `<|im_end|>\n` stays supervised!)
                            if _boundary_tids:
                                for sp_start, sp_end in spans:
                                    for p_i in range(sp_start, max(sp_start, sp_end - 2)):
                                        if lbls[p_i] in _boundary_tids:
                                            lbls[p_i] = -100
                            # 2. Mask earlier stripped assistant turns under `--cot keep` (never producing all -100 -> NaN!)
                            if idx < len(row_mask_meta) and row_mask_meta[idx][0] and len(spans) >= 2:
                                last_start = spans[-1][0]
                                lbls = [-100] * last_start + lbls[last_start:]
                            # 2b. On full-episode multi-turn rows (`needs_final_only=False`), mask any intermediate
                            #     assistant span (`0 .. len(spans)-2`) that triggered `BATCH REJECTED` / `[PROTOCOL_ERROR]`!
                            elif idx < len(row_rejected_turns) and row_rejected_turns[idx] and len(spans) >= 2:
                                bad_set = row_rejected_turns[idx]
                                for sp_idx in range(len(spans) - 1):
                                    if sp_idx in bad_set:
                                        b0, b1 = spans[sp_idx]
                                        for p_b in range(b0, b1):
                                            lbls[p_b] = -100
                            # 3. On CoT-less harvested `davai` rows padded with `<think>\n\n</think>\n`, mask those
                            #    tag tokens (`-100`) so only the post-`</think>` body (`da_ops` / prose) gets gradient!
                            if (
                                _empty_think_prefix_len > 0
                                and idx < len(padded_empty_think_flags)
                                and padded_empty_think_flags[idx]
                                and spans
                            ):
                                f_start, f_end = spans[-1]
                                if (f_end - f_start) >= (_empty_think_prefix_len + 2):
                                    for p_j in range(f_start, f_start + _empty_think_prefix_len):
                                        lbls[p_j] = -100
                            example["labels"] = lbls
                            return example

                        tr.train_dataset = tr.train_dataset.map(_mask_prior_and_interior_eos, with_indices=True)

                    # 4. Install SFT per-row turn-mass (`1/sqrt(K)`) + marginality NLL saturation (`min_ce_margin=0.18` on
                    #    RL-calibrated instruct checkpoints; `0.0` on blank-slate pretrain bases) so 15-turn already-solved
                    #    trajectories cannot drown out concise 1-turn RFT & stop-convergence examples!
                    sft_row_weights = [
                        _compute_sft_row_marginal_weight(
                            r,
                            needs_final_only=row_mask_meta[ri][0] if ri < len(row_mask_meta) else False,
                            rejected_turn_count=len(row_rejected_turns[ri]) if ri < len(row_rejected_turns) else 0,
                        )
                        for ri, r in enumerate(sft_rows)
                    ]
                    eff_sft_min_ce = 0.0 if family_spec.inject_sovereign_chatml else 0.18
                    _install_weighted_marginal_sft_loss(
                        tr,
                        sft_row_weights,
                        min_ce_margin=eff_sft_min_ce,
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
                        "rejected_spans_masked": sum(len(s) for s in row_rejected_turns),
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
            return tr

        trainer = _build_sft_trainer(sft_batch_size, sft_grad_accum)

        # Enable masked-token-only `lm_head` + right-pad causal fast-path on `RicursiveForCausalLM` during SFT,
        # with automatic fallback if `trainer.compute_loss` inspects dense `outputs.logits`!
        _ric_causal = None
        for _cand in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
            if _cand is not None and _cand.__class__.__name__ == "RicursiveForCausalLM":
                _ric_causal = _cand
                break
        if _ric_causal is not None and ricursive_fast_report.get("maskedLmHead"):
            _ric_causal._baffle_sft_masked_ce = True
            if hasattr(_ric_causal, "model"):
                _ric_causal.model._baffle_sft_right_pad_fast = True

            def _bind_safe_compute_loss(tr_obj: SFTTrainer) -> None:
                _orig_cl = tr_obj.compute_loss

                def _safe_cl(m, inputs, *args, **kwargs):
                    if kwargs.get("return_outputs", False):
                        _ric_causal._baffle_sft_masked_ce = False
                    try:
                        return _orig_cl(m, inputs, *args, **kwargs)
                    except torch.cuda.OutOfMemoryError:
                        # NEVER disable `_baffle_sft_masked_ce` on OOM (`OutOfMemoryError` subclasses `RuntimeError`,
                        # and falling back to dense `[1, 65536, 100352]` logits would allocate +25 GiB!).
                        raise
                    except (AttributeError, TypeError, RuntimeError, IndexError):
                        if getattr(_ric_causal, "_baffle_sft_masked_ce", False):
                            _ric_causal._baffle_sft_masked_ce = False
                            return _orig_cl(m, inputs, *args, **kwargs)
                        raise

                tr_obj.compute_loss = _safe_cl

            _bind_safe_compute_loss(trainer)
        else:
            _bind_safe_compute_loss = None

        _record_ev(
            {
                "event": "stage",
                "stage": "sft_train",
                "job_id": job_id,
                "rows": len(sft_rows),
                "start_step": prev_sft_step,
                "target_steps": target_sft_steps,
                "micro_batch_size": sft_batch_size,
                "grad_accum": sft_grad_accum,
            }
        )
        t_sft0 = time.monotonic()
        _retried_reentrant_gc = False
        try:
            while True:
                try:
                    sft_res = trainer.train(resume_from_checkpoint=str(latest_sft_ckpt) if latest_sft_ckpt else None)
                    break
                except torch.utils.checkpoint.CheckpointError as ckpt_exc:
                    import gc

                    ckpt_msg = str(ckpt_exc)
                    del trainer
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if _retried_reentrant_gc:
                        raise RuntimeError(f"Activation CheckpointError persisted after reentrant fallback: {ckpt_msg}") from None
                    _retried_reentrant_gc = True
                    os.environ["UNSLOTH_ENABLE_SMART_GC"] = "0"
                    _enable_activation_checkpointing_any_arch(model, use_reentrant=True)
                    _record_ev(
                        {
                            "event": "stage",
                            "stage": "sft_reentrant_gc_fallback",
                            "job_id": job_id,
                            "reason": ckpt_msg[:220],
                        }
                    )
                    trainer = _build_sft_trainer(sft_batch_size, sft_grad_accum)
                    if _bind_safe_compute_loss is not None:
                        _bind_safe_compute_loss(trainer)
                except torch.cuda.OutOfMemoryError as oom_exc:
                    import gc

                    oom_msg = str(oom_exc)
                    del trainer
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if sft_batch_size <= 1:
                        # Emergency-save any completed steps before raising built-in `RuntimeError` (so Modal host
                        # environments without local `torch` never fail deserializing `torch.OutOfMemoryError`!).
                        last_done = int(ctl_state.get("last_completed_step") or 0)
                        last_saved = int(ctl_state.get("last_saved_step") or 0)
                        if last_done > last_saved:
                            try:
                                _save_rolling_latest("sft", last_done, reason="emergency_oom_save")
                            except Exception:
                                pass
                        _record_ev(
                            {
                                "event": "stage",
                                "stage": "oom_error",
                                "job_id": job_id,
                                "step": last_done,
                                "error": oom_msg[:400],
                            }
                        )
                        raise RuntimeError(f"CUDA OutOfMemoryError after step {last_done}: {oom_msg}") from None

                    sft_batch_size = max(1, sft_batch_size // 2)
                    sft_grad_accum = max(1, eff_target_batch // sft_batch_size)
                    _record_ev(
                        {
                            "event": "stage",
                            "stage": "sft_batch_backoff_oom",
                            "job_id": job_id,
                            "new_micro_batch_size": sft_batch_size,
                            "new_grad_accum": sft_grad_accum,
                        }
                    )
                    trainer = _build_sft_trainer(sft_batch_size, sft_grad_accum)
                    if _bind_safe_compute_loss is not None:
                        _bind_safe_compute_loss(trainer)
        finally:
            tokenizer.padding_side = _prev_pad_side
            if _ric_causal is not None:
                _ric_causal._baffle_sft_masked_ce = False
                if hasattr(_ric_causal, "model"):
                    _ric_causal.model._baffle_sft_right_pad_fast = False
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
        root_ts = out_dir / "sft_ckpt" / "trainer_state.json"
        if root_ts.is_file() and not (end_ckpt / "trainer_state.json").is_file():
            import shutil as _sh_ts

            _sh_ts.copy2(root_ts, end_ckpt / "trainer_state.json")
        # Release `SFTTrainer` + AdamW8bit buffers before DPO / 16-bit merge!
        import gc as _gc_sft

        del trainer
        model.zero_grad(set_to_none=True)
        _gc_sft.collect()
        torch.cuda.empty_cache()
        _save_rolling_latest("sft_complete", sft_steps, reason="end_of_sft")
        # Always snapshot pre-DPO `sft_final_backup` right after SFT finishes so `--unwrap-dpo` /
        # `--from-adapter` works identically on combined SFT+DPO runs and standalone `--dpo-only` runs!
        import shutil as _sh_sft_bak

        sft_bak = out_dir / "sft_final_backup"
        sft_bak.mkdir(parents=True, exist_ok=True)
        for _bfn in ("adapter_config.json", "adapter_model.safetensors", "chat_template.jinja"):
            if (out_dir / _bfn).is_file():
                _sh_sft_bak.copy2(out_dir / _bfn, sft_bak / _bfn)
        hf_vol.commit()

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

        dpo_rows, dpo_weights, dpo_weight_summary = _order_and_weight_dpo_rows(dpo_rows, family_spec)

        eff_loss_type = str(dpo_loss_type or "robust").strip().lower()
        if eff_loss_type in ("c_dpo", "cdpo"):
            eff_loss_type = "robust"
        eff_label_smoothing = (
            min(0.45, max(0.0, float(dpo_label_smoothing)))
            if eff_loss_type == "robust"
            else 0.0
        )

        if dpo_steps and dpo_steps > 0:
            eff_dpo_steps = (prev_dpo_step + dpo_steps) if (prev_dpo_step > 0 and not from_adapter) else dpo_steps
        elif dpo_only:
            eff_dpo_steps = (
                (prev_dpo_step + add_steps)
                if add_steps > 0
                else (max_steps if (max_steps and max_steps > 0) else 30)
            )
        else:
            # Surgical post-SFT DPO budget: cap automatic post-SFT steps to 25-30 (never `max_steps // 2` = 225!)
            if add_steps > 0:
                eff_dpo_steps = prev_dpo_step + min(25, max(4, add_steps // 5))
            elif max_steps and max_steps > 0:
                eff_dpo_steps = (
                    max(2, max_steps // 2)
                    if max_steps <= 10
                    else min(30, max(6, max_steps // 8))
                )
            else:
                eff_dpo_steps = 25

        # Never over-iterate tiny tag-filtered DPO slices (e.g. `119` pairs in `tx_v2` hammered for 34 steps!)
        if len(dpo_rows) < 240 and eff_dpo_steps > 0 and not dpo_only:
            eff_dpo_steps = min(eff_dpo_steps, max(4, len(dpo_rows) // 12))

        eff_dpo_lr = dpo_lr if dpo_lr > 0 else (learning_rate * 0.04)
        eff_dpo_warmup = min(5, max(1, eff_dpo_steps // 5))

        _record_ev(
            {
                "event": "stage",
                "stage": "dpo_train",
                "job_id": job_id,
                "pairs": len(dpo_rows),
                "target_steps": eff_dpo_steps,
                "loss_type": eff_loss_type,
                "label_smoothing": eff_label_smoothing,
                "rpo_alpha": dpo_rpo_alpha,
                "beta": dpo_beta,
                "dpo_lr": eff_dpo_lr,
                "max_margin": dpo_max_margin,
                "weight_summary": dpo_weight_summary,
            }
        )

        def _dpo_row_tpl_kwargs(r_orig: dict[str, Any], c_txt: str) -> dict[str, Any] | None:
            raw_kw = dict(r_orig.get("chat_template_kwargs") or {})
            # Under `--cot keep` on `<think>`-enabled RL models (`Ripple-65B-Preview`), ~91% of `dpo_pairs.jsonl`
            # lack `<think>` in `chosen`. Prefilling `enable_thinking: False` (`<think>\n\n</think>\n`) on CoT-less
            # pairs evaluates preference right after `</think>\n` instead of hammering `P("<think>") -> 0` at turn start!
            if (
                str(cot_mode or "strip").lower() == "keep"
                and family_spec.supports_enable_thinking_kwarg
                and "enable_thinking" not in raw_kw
                and str(r_orig.get("failureMode") or "") != "leaked-cot-think-tag"
                and not c_txt.lstrip().startswith(("<think>", "to=self<|message|>"))
            ):
                raw_kw["enable_thinking"] = False
            return raw_kw or None

        dpo_ds = Dataset.from_list(
            [
                {
                    "prompt": _render_chat(p_msgs, add_gen=True, extra_tpl_kwargs=_dpo_row_tpl_kwargs(r_orig, c_txt)),
                    "chosen": c_txt,
                    "rejected": r_txt,
                    "dpo_weight": float(w_val),
                }
                for r_orig, (p_msgs, c_txt, r_txt), w_val in zip(
                    dpo_rows,
                    (_apply_cot_mode_to_dpo_row(r, cot_mode, family_name=family_spec.family) for r in dpo_rows),
                    dpo_weights,
                )
            ]
        )

        import inspect as _inspect_dpo

        _dpo_cfg_params = set(_inspect_dpo.signature(DPOConfig.__init__).parameters.keys())
        dpo_cfg_kwargs: dict[str, Any] = dict(
            output_dir=str(out_dir / "dpo_ckpt"),
            beta=dpo_beta,
            max_length=max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=eff_dpo_warmup,
            learning_rate=eff_dpo_lr,
            max_grad_norm=0.25,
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
        if "loss_type" in _dpo_cfg_params:
            dpo_cfg_kwargs["loss_type"] = eff_loss_type
        if eff_label_smoothing > 0 and "label_smoothing" in _dpo_cfg_params:
            dpo_cfg_kwargs["label_smoothing"] = eff_label_smoothing
        if dpo_rpo_alpha > 0 and "rpo_alpha" in _dpo_cfg_params:
            dpo_cfg_kwargs["rpo_alpha"] = float(dpo_rpo_alpha)
        if eff_dpo_steps > 0:
            dpo_cfg_kwargs["max_steps"] = eff_dpo_steps
        else:
            dpo_cfg_kwargs["num_train_epochs"] = 1

        if not skip_unsloth:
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
        _install_weighted_marginal_dpo_loss(
            dpo_trainer,
            beta=dpo_beta,
            max_margin=dpo_max_margin,
            chosen_floor_weight=0.25,
        )
        dpo_out = dpo_trainer.train(resume_from_checkpoint=str(latest_dpo_ckpt) if latest_dpo_ckpt else None)
        dpo_sec = round(time.monotonic() - t_dpo0, 2)
        dpo_loss = float(getattr(dpo_out, "training_loss", 0.0))
        import gc as _gc_dpo

        del dpo_trainer
        model.zero_grad(set_to_none=True)
        _gc_dpo.collect()
        torch.cuda.empty_cache()

    # ── Dual-Adapter Hindsight Self-OPD (`--opd-self` / `--opd-only`, `OPD_DESIGN.md` §4-5) ──
    opd_loss: float | None = None
    opd_sec = 0.0
    opd_ran_steps = 0
    if (opd_self or opd_only or opd_steps > 0) and sft_rows and not merge_only and not ctl_state["stopped_all"]:
        import gc as _gc_opd

        eff_opd_steps = (
            int(opd_steps)
            if int(opd_steps or 0) > 0
            else (int(max_steps) if (opd_only and max_steps and max_steps > 0) else 40)
        )
        eff_opd_lr = float(opd_lr) if float(opd_lr or 0.0) > 0 else max(1e-6, float(learning_rate) * 0.25)
        eff_opd_accum = int(grad_accum) if int(grad_accum or 0) >= 1 else 4
        eff_opd_topk = max(8, min(256, int(opd_topk or 64)))
        eff_opd_max_tok = max(64, min(2048, int(opd_max_new_tokens or 512)))

        # Locate frozen SFT teacher adapter directory (`sft_final_backup` or `peft_source_dir`)
        teacher_src_dir = (
            (out_dir / "sft_final_backup")
            if (out_dir / "sft_final_backup" / "adapter_config.json").is_file()
            else peft_source_dir
        )
        has_dual_adapter = False
        student_adapter_name = getattr(model, "active_adapter", "default")
        if isinstance(student_adapter_name, (list, tuple)):
            student_adapter_name = student_adapter_name[0] if student_adapter_name else "default"
        if hasattr(model, "load_adapter") and hasattr(model, "set_adapter") and (teacher_src_dir / "adapter_config.json").is_file():
            try:
                model.load_adapter(str(teacher_src_dir), adapter_name="sft_teacher", is_trainable=False)
                model.set_adapter(student_adapter_name)
                has_dual_adapter = True
            except Exception as _opd_ad_err:
                _record_ev(
                    {
                        "event": "stage",
                        "stage": "opd_single_adapter_context_fallback",
                        "job_id": job_id,
                        "reason": str(_opd_ad_err)[:160],
                    }
                )

        # Extract `(prompt_msgs, expected_sentinels, require_ops, tpl_kw)` prefixes from `sft_rows`
        opd_tasks: list[dict[str, Any]] = []
        _sent_re = re.compile(r"@(?:vault|sym):[A-Za-z0-9_./-]+")
        for r in sft_rows:
            msgs = r.get("messages") or []
            last_u_idx = -1
            for idx_m in range(len(msgs) - 1, -1, -1):
                if msgs[idx_m].get("role") == "user":
                    last_u_idx = idx_m
                    break
            if last_u_idx < 0:
                continue
            prefix_msgs = [dict(m) for m in msgs[: last_u_idx + 1]]
            ref_asst = next((m.get("content") or "" for m in msgs[last_u_idx + 1 :] if m.get("role") == "assistant"), "")
            exp_sents = sorted(set(_sent_re.findall("\n".join(str(m.get("content") or "") for m in prefix_msgs))))
            req_ops = ("```bf_ops" in ref_asst) or ("```da_ops" in ref_asst) or (len(msgs) <= last_u_idx + 1)
            opd_tasks.append(
                {
                    "messages": prefix_msgs,
                    "expected_sentinels": exp_sents,
                    "require_ops": req_ops,
                    "tpl_kwargs": r.get("chat_template_kwargs") or {},
                }
            )

        if opd_tasks:
            _record_ev(
                {
                    "event": "stage",
                    "stage": "opd_train",
                    "job_id": job_id,
                    "tasks": len(opd_tasks),
                    "target_steps": eff_opd_steps,
                    "topk": eff_opd_topk,
                    "max_new_tokens": eff_opd_max_tok,
                    "opd_lr": eff_opd_lr,
                    "dual_adapter": has_dual_adapter,
                }
            )
            t_opd0 = time.monotonic()
            trainable_params_list = [p for p in model.parameters() if p.requires_grad]
            opd_opt = torch.optim.AdamW(trainable_params_list, lr=eff_opd_lr, betas=(0.9, 0.95), weight_decay=0.0)
            opd_opt.zero_grad(set_to_none=True)
            dev_opd = next(model.parameters()).device
            opd_loss_ema: float | None = None
            opd_losses: list[float] = []
            prompt_cap = max(1024, max_seq_length - eff_opd_max_tok - 256)

            for step_idx in range(1, eff_opd_steps + 1):
                if ctl_state["stopped_all"]:
                    break
                step_t0 = time.monotonic()
                accum_loss = 0.0
                hindsight_hits = 0

                for micro_i in range(eff_opd_accum):
                    task_item = opd_tasks[((step_idx - 1) * eff_opd_accum + micro_i) % len(opd_tasks)]
                    student_msgs = [dict(m) for m in task_item["messages"]]
                    s_prompt = _render_chat(student_msgs, add_gen=True, extra_tpl_kwargs=task_item["tpl_kwargs"])
                    x_s_ids = tokenizer(
                        s_prompt,
                        return_tensors="pt",
                        add_special_tokens=False,
                        truncation=True,
                        max_length=prompt_cap,
                    )["input_ids"].to(dev_opd)

                    # 1. Student on-policy rollout
                    if has_dual_adapter:
                        model.set_adapter(student_adapter_name)
                    model.eval()
                    _opd_eos_ids: list[int] = []
                    if isinstance(tokenizer.eos_token_id, int):
                        _opd_eos_ids.append(tokenizer.eos_token_id)
                    elif isinstance(tokenizer.eos_token_id, (list, tuple)):
                        _opd_eos_ids.extend(int(x) for x in tokenizer.eos_token_id if isinstance(x, int))
                    for _bt in getattr(family_spec, "atomic_boundary_tokens", ()) or ():
                        _bt_id = tokenizer.convert_tokens_to_ids(_bt)
                        if isinstance(_bt_id, int) and _bt_id >= 0 and _bt_id != getattr(tokenizer, "unk_token_id", None) and _bt_id not in _opd_eos_ids:
                            _opd_eos_ids.append(_bt_id)
                    with torch.no_grad():
                        gen_seq = model.generate(
                            input_ids=x_s_ids,
                            max_new_tokens=eff_opd_max_tok,
                            do_sample=True,
                            temperature=0.6,
                            top_p=0.95,
                            eos_token_id=_opd_eos_ids if len(_opd_eos_ids) > 1 else (_opd_eos_ids[0] if _opd_eos_ids else tokenizer.eos_token_id),
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        )
                    y_ids = gen_seq[:, x_s_ids.shape[1] :]
                    gen_len = int(y_ids.shape[1])
                    if gen_len < 2:
                        continue

                    y_text = tokenizer.decode(y_ids[0], skip_special_tokens=False)
                    hint_str, _ = build_hindsight_teacher_hint(
                        y_text,
                        expected_sentinels=task_item["expected_sentinels"],
                        require_ops=task_item["require_ops"],
                    )
                    if hint_str:
                        hindsight_hits += 1

                    # 2. Teacher rich rulebook + verifier-hindsight grading pass (`logits_to_keep=gen_len + 1`!)
                    teacher_msgs = [dict(m) for m in task_item["messages"]]
                    extra_sys = SOVEREIGN_OPD_TEACHER_CONSTITUTION + (f"\n{hint_str}" if hint_str else "")
                    if teacher_msgs and teacher_msgs[0].get("role") == "system":
                        teacher_msgs[0] = {
                            **teacher_msgs[0],
                            "content": str(teacher_msgs[0].get("content") or "") + extra_sys,
                        }
                    else:
                        teacher_msgs.insert(0, {"role": "system", "content": extra_sys.strip()})
                    t_prompt = _render_chat(teacher_msgs, add_gen=True, extra_tpl_kwargs=task_item["tpl_kwargs"])
                    x_t_ids = tokenizer(
                        t_prompt,
                        return_tensors="pt",
                        add_special_tokens=False,
                        truncation=True,
                        max_length=prompt_cap + 512,
                    )["input_ids"].to(dev_opd)

                    if has_dual_adapter:
                        model.set_adapter("sft_teacher")
                    with torch.no_grad():
                        seq_t = torch.cat([x_t_ids, y_ids], dim=1)
                        try:
                            out_t = model(input_ids=seq_t, logits_to_keep=gen_len + 1, use_cache=False)
                            logits_t = out_t.logits[:, -(gen_len + 1) : -1, :].detach()
                        except TypeError:
                            out_t = model(input_ids=seq_t, use_cache=False)
                            logits_t = out_t.logits[:, -(gen_len + 1) : -1, :].detach()

                    # 3. Student backward pass on its own rollout tokens
                    if has_dual_adapter:
                        model.set_adapter(student_adapter_name)
                    model.train()
                    seq_s = torch.cat([x_s_ids, y_ids], dim=1)
                    try:
                        out_s = model(input_ids=seq_s, logits_to_keep=gen_len + 1, use_cache=False)
                        logits_s = out_s.logits[:, -(gen_len + 1) : -1, :]
                    except TypeError:
                        out_s = model(input_ids=seq_s, use_cache=False)
                        logits_s = out_s.logits[:, -(gen_len + 1) : -1, :]

                    kl_loss = compute_self_opd_reverse_kl_loss(logits_s, logits_t, topk=eff_opd_topk)
                    (kl_loss / eff_opd_accum).backward()
                    accum_loss += float(kl_loss.detach().item()) / eff_opd_accum
                    del out_t, out_s, logits_t, logits_s, kl_loss

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params_list, 0.5).item())
                opd_opt.step()
                opd_opt.zero_grad(set_to_none=True)
                opd_ran_steps = step_idx
                opd_losses.append(accum_loss)
                opd_loss_ema = accum_loss if opd_loss_ema is None else (0.85 * opd_loss_ema + 0.15 * accum_loss)
                wall_now = round(time.monotonic() - t0, 1)
                _record_ev(
                    {
                        "event": "telemetry",
                        "job_id": job_id,
                        "phase": "opd",
                        "step": step_idx,
                        "total_steps": eff_opd_steps,
                        "loss": round(accum_loss, 5),
                        "loss_ema": round(opd_loss_ema, 5),
                        "grad_norm": round(grad_norm, 4),
                        "lr": eff_opd_lr * ctl_state["lr_scale"],
                        "hindsight_hits": hindsight_hits,
                        "step_ms": round((time.monotonic() - step_t0) * 1000, 1),
                        "vram_gib": round(torch.cuda.max_memory_reserved(0) / (1024**3), 2),
                        "wall_s": wall_now,
                        "cost_usd": round((wall_now / 3600.0) * hourly_usd, 4),
                        "ts": round(time.time(), 3),
                    }
                )
                try:
                    c_opd = ctl_dict.get(job_id) or {}
                except Exception:
                    c_opd = {}
                if c_opd.get("stop_early"):
                    ctl_state["stopped_all"] = True
                    break
                if c_opd.get("stop_phase"):
                    break

            opd_sec = round(time.monotonic() - t_opd0, 2)
            opd_loss = round(sum(opd_losses) / len(opd_losses), 5) if opd_losses else 0.0
            del opd_opt

        # Remove frozen `"sft_teacher"` adapter before saving/merging so ONLY student weights are exported!
        if has_dual_adapter:
            try:
                model.set_adapter(student_adapter_name)
                if hasattr(model, "delete_adapter"):
                    model.delete_adapter("sft_teacher")
            except Exception:
                pass
        model.zero_grad(set_to_none=True)
        _gc_opd.collect()
        torch.cuda.empty_cache()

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
                model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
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
                model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
                tokenizer.save_pretrained(str(merged_dir))
            elif local_snapshot and Path(local_snapshot).exists():
                from transformers import AutoModelForCausalLM

                del model
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    bf16_base = AutoModelForCausalLM.from_pretrained(
                        local_snapshot,
                        torch_dtype=torch.bfloat16,
                        device_map="auto" if gpu_total_gib >= 140 else "cpu",
                        trust_remote_code=family_spec.trust_remote_code,
                    )
                except ValueError:
                    from transformers import AutoModelForImageTextToText

                    bf16_base = AutoModelForImageTextToText.from_pretrained(
                        local_snapshot,
                        torch_dtype=torch.bfloat16,
                        device_map="auto" if gpu_total_gib >= 140 else "cpu",
                        trust_remote_code=family_spec.trust_remote_code,
                    )
                if len(tokenizer) > bf16_base.get_input_embeddings().weight.shape[0]:
                    bf16_base.resize_token_embeddings(len(tokenizer))
                model = PeftModel.from_pretrained(bf16_base, str(peft_source_dir)).merge_and_unload()
                model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
                tokenizer.save_pretrained(str(merged_dir))
            else:
                raise
            # Copy custom `modeling_*.py` / `configuration_*.py` files + clean `auto_map` into `merged_dir`
            # when `trust_remote_code=True` so vLLM and private HF Hub repos are 100% self-contained!
            if family_spec.trust_remote_code and local_snapshot and Path(local_snapshot).is_dir():
                for py_f in Path(local_snapshot).glob("*.py"):
                    if not (merged_dir / py_f.name).exists():
                        _sh_m.copy2(py_f, merged_dir / py_f.name)
                src_cfg_p = Path(local_snapshot) / "config.json"
                dst_cfg_p = merged_dir / "config.json"
                if src_cfg_p.is_file() and dst_cfg_p.is_file():
                    try:
                        src_c = json.loads(src_cfg_p.read_text(encoding="utf-8"))
                        dst_c = json.loads(dst_cfg_p.read_text(encoding="utf-8"))
                        if "auto_map" in src_c:
                            dst_c["auto_map"] = src_c["auto_map"]
                            dst_cfg_p.write_text(json.dumps(dst_c, indent=2) + "\n", encoding="utf-8")
                    except (OSError, ValueError):
                        pass
        # Preserve VLM `processor_config.json` / `preprocessor_config.json` on merged VLM-wrapped checkpoints
        # (`MuseGlimmerForConditionalGeneration`, `Gemma3`, `Inkling2`) so vLLM's `AutoProcessor` init succeeds offline!
        if raw_vlm_processor is not None and hasattr(raw_vlm_processor, "save_pretrained"):
            try:
                raw_vlm_processor.save_pretrained(str(merged_dir))
            except Exception:
                pass
        if local_snapshot and Path(local_snapshot).is_dir():
            import shutil as _sh_proc

            for proc_fn in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
                src_pf = Path(local_snapshot) / proc_fn
                dst_pf = merged_dir / proc_fn
                if src_pf.is_file() and not dst_pf.is_file():
                    _sh_proc.copy2(src_pf, dst_pf)
        _persist_chat_template_jinja(merged_dir)
        if local_snapshot and Path(local_snapshot).is_dir():
            try:
                vocab_rep = repair_merged_vocab_tail_from_base(
                    merged_dir,
                    Path(local_snapshot),
                    hf_vol=None,
                    log_prefix="[baffle-forge]",
                )
                if vocab_rep.get("repaired"):
                    _record_ev({"event": "stage", "stage": "repaired_merged_vocab_tail", "job_id": job_id, **vocab_rep})
            except Exception:
                pass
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
        is_merged_upload = bool(merged_path and Path(merged_path).is_dir())
        upload_folder_src = Path(merged_path) if is_merged_upload else out_dir
        chosen_kind = "merged" if is_merged_upload else "lora"
        san = _sanitize_checkpoint_hub_metadata(
            upload_folder_src,
            canonical_base_repo=target_repo,
            chosen_kind=chosen_kind,
            adapter_slug=adapter_name,
            repo_target=repo_target,
            lora_meta_dir=out_dir,
        )
        tot_b_up = sum(
            f.stat().st_size
            for f in upload_folder_src.rglob("*")
            if f.is_file()
            and not any(part in HUB_UPLOAD_IGNORE_DIRS for part in f.relative_to(upload_folder_src).parts)
            and ".tmp" not in f.name
        )
        tot_gib_up = round(tot_b_up / (1024**3), 2)
        _record_ev(
            {
                "event": "stage",
                "stage": "pushing_to_hub",
                "job_id": job_id,
                "repo_id": repo_target,
                "source_dir": str(upload_folder_src),
                "total_gib": tot_gib_up,
                "private": True,
            }
        )
        api = HfApi(token=eff_tok)
        api.create_repo(repo_id=repo_target, repo_type="model", private=True, exist_ok=True)
        _upload_sanitized_dir_to_hub(
            api=api,
            src_dir=upload_folder_src,
            repo_target=repo_target,
            chosen_kind=chosen_kind,
            slug=adapter_name,
            resolved_base=san["resolvedBase"],
            private=True,
            total_gib=tot_gib_up,
            lora_meta_dir=out_dir,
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
        "reasoningEffort": eff_reasoning_effort,
        "sftCount": len(sft_rows),
        "sftSteps": sft_steps,
        "sftSec": sft_sec,
        "secPerStep": sec_per_step,
        "sftLoss": sft_final_loss,
        "dpoCount": len(dpo_rows) if not ctl_state["stopped_all"] else 0,
        "dpoSec": dpo_sec,
        "dpoLoss": dpo_loss,
        "opdSteps": opd_ran_steps,
        "opdSec": opd_sec,
        "opdLoss": opd_loss,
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
    dpo_beta: float = 0.35,
    dpo_lr: float = 2e-6,
    dpo_max_margin: float = 1.5,
    dpo_loss_type: str = "robust",
    dpo_label_smoothing: float = 0.1,
    dpo_rpo_alpha: float = 0.1,
    dpo_steps: int = 0,
    no_hesitant_dpo: bool = False,
    reasoning_effort: str = "",
    resume_adapter: bool = False,
    merge_16bit: bool = False,
    export_gguf: str = "",
    push_to_hub: str = "",
    push_only: bool = False,
    push_artifact: str = "auto",
    push_public: bool = False,
    push_ctl_json: str = "",
    probe_every: int = 0,
    probe_prompts: int = 4,
    probe_max_tokens: int = 256,
    include_tags: str = "",
    exclude_tags: str = "",
    replay_ratio: float = 0.0,
    cot_mode: str = "strip",
    grad_accum: int = 0,
    opd_self: bool = False,
    opd_only: bool = False,
    opd_steps: int = 0,
    opd_topk: int = 64,
    opd_max_tokens: int = 512,
    opd_lr: float = 0.0,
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

    # Zero-GPU Hub push (`baffle forge push --adapter ripple65b_instruct_tx_64k_v3 --push-to-hub <user>/<repo>`)
    if push_only:
        if not push_to_hub or not push_to_hub.strip():
            raise SystemExit("Pass --push-to-hub <hf-user>/<repo-name> with `baffle forge push` / `--push-only`")
        eff_job_id = job_id or f"push_{adapter_name}_{int(time.time())}"
        hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
        _emit_ev({
            "event": "stage",
            "stage": "pushing_to_hub_cpu",
            "job_id": eff_job_id,
            "adapter": adapter_name,
            "repo_id": push_to_hub.strip(),
            "artifact": push_artifact,
            "private": not push_public,
        })
        pushed = push_existing_checkpoint_to_hub.remote(
            adapter_name=adapter_name,
            repo_id=push_to_hub.strip(),
            base_model=base_model,
            hf_token=hf_token,
            artifact=push_artifact,
            private=not push_public,
        )
        done_push = {"jobId": eff_job_id, **pushed}
        _emit_ev({"event": "done", **done_push})
        print("BAFFLE_FORGE_DONE", json.dumps(done_push), flush=True)
        return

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
        from_adapter=from_adapter if (from_adapter and from_adapter.strip() != adapter_name) else "",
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

    def _read_maybe_slice(file_path: str, limit_lines: int, *, stride_across_file: bool = False) -> bytes:
        # When `cot_mode == "strip"`, drop banked `reasoning_content` / `chosenReasoning` on the host before
        # gzipping so large Ergo-distilled corpora (~4.8 KB CoT/row) stay 3-4x smaller over Modal gRPC!
        if limit_lines <= 0 and not inc_tags and not exc_tags and not strip_host_cot:
            return Path(file_path).read_bytes()
        eff_host_rep = min(0.85, max(0.0, float(replay_ratio or 0.0))) if inc_tags else 0.0
        kept: list[bytes] = []
        replay_pool: list[bytes] = []
        with open(file_path, "rb") as f:
            for ln in f:
                if not ln.strip():
                    continue
                if inc_tags or exc_tags or strip_host_cot:
                    try:
                        obj = json.loads(ln)
                        is_match = _row_matches_tag_filter(obj, inc_tags, exc_tags)
                        is_replay_cand = (
                            eff_host_rep > 0.0
                            and not is_match
                            and _row_matches_tag_filter(obj, set(), exc_tags)
                        )
                        if (inc_tags or exc_tags) and not is_match and not is_replay_cand:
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
                        norm_ln = ln if ln.endswith(b"\n") else ln + b"\n"
                        if is_replay_cand:
                            replay_pool.append(norm_ln)
                            continue
                    except ValueError:
                        continue
                kept.append(ln if ln.endswith(b"\n") else ln + b"\n")
                if 0 < limit_lines <= len(kept) and not stride_across_file and eff_host_rep <= 0.0:
                    break
        if eff_host_rep > 0.0 and kept and replay_pool:
            want_r = min(len(replay_pool), max(1, int(round(len(kept) * eff_host_rep / max(0.05, 1.0 - eff_host_rep)))))
            r_stride = len(replay_pool) / float(want_r)
            picked_r = [replay_pool[min(len(replay_pool) - 1, int(i * r_stride))] for i in range(want_r)]
            blended_b: list[bytes] = []
            ri = 0
            r_step = len(kept) / float(max(1, len(picked_r)))
            for mi, kb in enumerate(kept):
                blended_b.append(kb)
                while ri < len(picked_r) and (mi + 1) >= int((ri + 1) * r_step):
                    blended_b.append(picked_r[ri])
                    ri += 1
            while ri < len(picked_r):
                blended_b.append(picked_r[ri])
                ri += 1
            kept = blended_b
        if 0 < limit_lines < len(kept) and stride_across_file:
            # Preserve curated sovereign seed/calibration/flow rows at the head (up to 50% of `limit_lines`)
            # before striding across bulk harvested/distilled rows so narrow calibration slices are never dropped!
            pinned_b: list[bytes] = []
            bulk_b: list[bytes] = []
            pin_cap = limit_lines // 2
            for kb in kept:
                if len(pinned_b) < pin_cap and any(
                     marker in kb
                    for marker in (
                        b'"tx-readonly-audit"',
                        b'"implicit-tx"',
                        b'"context-budget"',
                        b'"anti-repetition"',
                        b'"tx-vs-replace-calibration"',
                        b'"tx-meta-quoting"',
                        b'"template-switch"',
                        b'"code-mode-gate-guard"',
                        b'"zero-cot-conditioning"',
                    )
                ):
                    pinned_b.append(kb)
                else:
                    bulk_b.append(kb)
            rem_n = max(0, limit_lines - len(pinned_b))
            if rem_n > 0 and bulk_b:
                if len(bulk_b) <= rem_n:
                    kept = pinned_b + bulk_b
                else:
                    step_f = len(bulk_b) / float(rem_n)
                    kept = pinned_b + [bulk_b[min(len(bulk_b) - 1, int(i * step_f))] for i in range(rem_n)]
            else:
                kept = pinned_b[:limit_lines]
        return b"".join(kept)

    # Slice huge datasets cleanly on short smoke bursts while keeping curated <=1,800-row corpora intact
    # and scaling the slice floor with `grad_accum` (`steps * max(6, eff_accum + 2)`).
    is_continuing_same_ckpt = bool((resume_adapter or (add_steps > 0)) and not from_adapter)
    eff_host_accum = int(grad_accum) if int(grad_accum or 0) >= 1 else 4
    raw_slice_n = (smoke_steps * max(6, eff_host_accum + 2)) if (0 < smoke_steps <= 400 and not is_continuing_same_ckpt) else 0
    # Never stride-truncate curated 64k / on-policy RFT / Stage-1 Agentic SFT files
    # (`sft_tx_64ctx*.jsonl`, `sft_onpolicy_rft*.jsonl`, `ds1214_agent_sft*.jsonl`)!
    sft_base_name = Path(sft_file).name if sft_file else ""
    is_curated_tx_sft = (
        ("tx_64ctx" in sft_base_name)
        or ("onpolicy_rft" in sft_base_name)
        or ("sft_glimmer" in sft_base_name)
        or ("ds1214_agent" in sft_base_name)
        or ("agent_sft" in sft_base_name)
        or ("ut_sft" in sft_base_name)
        or ("ultraterminal" in sft_base_name)
    )
    # Keep curated RFT / UltraTerminal / 64k corpora 100% un-skewed on surgical >=12-step runs
    # (preventing `stride_across_file`'s 50% `tx-*` tag pinning from over-concentrating `tx` rows!).
    slice_n = 0 if (smoke_steps >= 12 and is_curated_tx_sft) else raw_slice_n
    dpo_slice_n = ((dpo_steps * 8) if (0 < dpo_steps <= 150) else raw_slice_n)
    sft_arg: str | bytes = b""
    dpo_arg: str | bytes = b""
    if merge_only or inspect_only:
        sft_gz = b""
        dpo_gz = b""
    else:
        sft_gz = gzip.compress(_read_maybe_slice(sft_file, slice_n, stride_across_file=True), compresslevel=6) if not dpo_only else b""
        dpo_gz = (
            gzip.compress(_read_maybe_slice(dpo_file, dpo_slice_n, stride_across_file=True), compresslevel=6)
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
        sft_arg = sft_gz
        dpo_arg = dpo_gz
        # Modal gRPC `.remote()` arguments cap around 64 MB; stream larger long-context corpora
        # (`398 MB` `sft_tx_64ctx.jsonl`) via `hf_vol.batch_upload()` so full-epoch 64k runs never fail!
        if (len(sft_gz) + len(dpo_gz)) > 28 * 1024 * 1024:
            import io as _io

            with hf_vol.batch_upload(force=True) as _up:
                if len(sft_gz) > 16 * 1024 * 1024:
                    _sft_rel = f"/forge_staging/{eff_job_id}_sft.jsonl.gz"
                    _up.put_file(_io.BytesIO(sft_gz), _sft_rel)
                    sft_arg = f"VOL_GZ:/cache{_sft_rel}"
                if len(dpo_gz) > 16 * 1024 * 1024:
                    _dpo_rel = f"/forge_staging/{eff_job_id}_dpo.jsonl.gz"
                    _up.put_file(_io.BytesIO(dpo_gz), _dpo_rel)
                    dpo_arg = f"VOL_GZ:/cache{_dpo_rel}"

    _emit_ev(
        {
            "event": "stage",
            "stage": "allocating_gpu_and_uploading",
            "job_id": eff_job_id,
            "gpu": modal_gpu,
            "upload_mb": round((len(sft_gz) + len(dpo_gz)) / 1048576, 2),
        }
    )

    tp_est = int(modal_gpu.split(":", 1)[1]) if ":" in modal_gpu and modal_gpu.split(":", 1)[1].isdigit() else 1
    host_mem_mib = compute_host_memory_mib(base_model, tp_est, for_training=True)
    fn = run_lora_training.with_options(gpu=modal_gpu, memory=host_mem_mib)
    res = fn.remote(
        job_id=eff_job_id,
        base_model=base_model,
        sft_jsonl=sft_arg,
        dpo_jsonl=dpo_arg,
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
        dpo_loss_type=dpo_loss_type,
        dpo_label_smoothing=dpo_label_smoothing,
        dpo_rpo_alpha=dpo_rpo_alpha,
        dpo_steps=dpo_steps,
        no_hesitant_dpo=no_hesitant_dpo,
        reasoning_effort=reasoning_effort,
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
        replay_ratio=replay_ratio,
        cot_mode=cot_mode,
        grad_accum=grad_accum,
        opd_self=opd_self,
        opd_only=opd_only,
        opd_steps=opd_steps,
        opd_topk=opd_topk,
        opd_max_new_tokens=opd_max_tokens,
        opd_lr=opd_lr,
    )
    print("BAFFLE_FORGE_DONE", json.dumps(res), flush=True)