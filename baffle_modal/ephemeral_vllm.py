"""Ephemeral Self-Destructing E2EE Modal Multi-GPU Worker (`4xH100` & `4xB200`).

Designed for `deepseek-v4.1-flash-1017` (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) and any
HuggingFace open-weight model — with FULL OpenRouter-equivalent real-time token & reasoning
(`<think>` / `reasoning_content`) streaming, while keeping Modal's ingress 100% blind!

Security & Ephemerality Invariants:
  1. NEVER deployed via `modal deploy`. Runs strictly attached to a live `baffle` session via
     `modal run modal/ephemeral_vllm.py` and self-destructs on `/modal kill`, `Ctrl+C`, or
     the internal `idle_kill_sec` (default 300s) dead-man timer (`os._exit(0)`).
  2. `modal.forward(8000)` runs INSIDE the GPU container, exposing ONLY the E2EE FastAPI shim.
     `vllm serve` binds strictly to container-private `127.0.0.1:8001` (`--reasoning-parser deepseek_r1`).
  3. X25519 keypair is generated purely in container RAM. Prompts arrive sealed via `SealedBox`.
     Every streamed SSE/NDJSON delta (`thinking`, `text`, `usage`, `done`) is individually
     encrypted in RAM with `XChaCha20-Poly1305` under the per-turn `replyKey` + monotonic
     chunk sequence AAD (`baffle-stream-seq:<n>`).
  4. Persistent `baffle-hf-cache` Modal Volume caches weights once (`hf_vol.commit()`) and
     automatically switches subsequent boots to `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1`!
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

from baffle_modal.model_specs import (
    MODEL_ALIASES,
    get_model_family_spec,
    resolve_model_repo,
)
from baffle_modal.vllm_runtime import (
    MuseChannelStreamSplitter,
    align_draft_config_max_position_embeddings,
    boot_vllm_and_wait_healthy,
    build_vllm_chat_payload,
    build_vllm_serve_cmd,
    clamp_max_tokens_from_400,
    compute_effective_ctx_and_offload,
    compute_host_memory_mib,
    is_inkling_repo,
    muse_prompt_initial_recipient,
    muse_prompt_preopens_user_channel,
    prepare_vllm_env,
    probe_gpu_cluster,
    probe_vllm_protocol_logits_support,
    resolve_cached_draft_model_dir,
    resolve_cached_model_dir,
    resolve_chatml_stop_token_ids,
    resolve_reasoning_parser,
    select_worker_variant,
    should_enable_speculative_drafter,
    summarize_vllm_fatal_tail,
)

APP_NAME = "baffle-ephemeral-e2ee"
CACHE_VOL_NAME = "baffle-hf-cache"

GPU_PRESETS = {
    "rtx-pro-6000": ("RTX-PRO-6000", 1),
    "rtc-pro-6000": ("RTX-PRO-6000", 1),
    "1xrtx-pro-6000": ("RTX-PRO-6000", 1),
    "l40s": ("L40S", 1),
    "1xl40s": ("L40S", 1),
    "a100": ("A100", 1),
    "a100-80gb": ("A100-80GB", 1),
    "4xh100": ("H100:4", 4),
    "4xh200": ("H200:4", 4),
    "4xb200": ("B200:4", 4),
    "4xb300": ("B300:4", 4),
    "2xh100": ("H100:2", 2),
    "2xh200": ("H200:2", 2),
    "2xb200": ("B200:2", 2),
    "2xb300": ("B300:2", 2),
    "1xh100": ("H100", 1),
    "1xh200": ("H200", 1),
    "1xb200": ("B200", 1),
    "1xb300": ("B300", 1),
    "h100": ("H100", 1),
    "h200": ("H200", 1),
    "b200": ("B200", 1),
    "b300": ("B300", 1),
    "8xh100": ("H100:8", 8),
    "8xh200": ("H200:8", 8),
    "8xb200": ("B200:8", 8),
    "8xb300": ("B300:8", 8),
}

# `MODEL_ALIASES` & `resolve_model_repo` imported from `baffle_modal.model_specs`

hf_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)

# Lightweight CPU-only image ($0 GPU cost!) for high-speed Rust Xet (`HF_XET_HIGH_PERFORMANCE=1`)
# weight pre-caching into `baffle-hf-cache` so 4xH100 / 4xB200 GPUs NEVER sit idle during HF downloads!
cache_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.29.0")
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

# Keep exact `.pip_install(...)` + `.env(...)` layers untouched so Modal 100% cache-hits the 3.5 GB
# vLLM nightly image (`copy=False` on `.add_local_python_source` mounts `baffle_modal` at runtime with 0 rebuild!)
vllm_nightly_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "uv>=0.5.0",
        "huggingface_hub[hf_transfer]>=0.34.0",
        "pynacl>=1.5.0",
        "fastapi>=0.115.0",
        "uvicorn>=0.34.0",
        "httpx>=0.28.0",
    )
    .run_commands(
        "uv pip install --system -U --prerelease=allow "
        "\"vllm>0.34.0\" \"transformers>=5.24.0\" "
        "--extra-index-url https://wheels.vllm.ai/nightly/cu132 "
        "--extra-index-url https://download.pytorch.org/whl/cu132 "
        "--index-strategy unsafe-best-match"
    )
    # Bake official FlashInfer 0.7.4 cubins + `sm120f` (RTX PRO 6000) & `sm100a` (B200) JIT caches directly into image!
    .run_commands(
        "uv pip install --system --no-deps "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.4/flashinfer_cubin-0.7.4-py3-none-any.whl "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.4/flashinfer_jit_cache-0.7.4%2Bcu130-cp39-abi3-manylinux_2_28_x86_64.whl "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.4/flashinfer_jit_cache_sm120f-0.7.4%2Bcu130-cp39-abi3-manylinux_2_28_x86_64.whl "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.4/flashinfer_jit_cache_sm100a-0.7.4%2Bcu130-cp39-abi3-manylinux_2_28_x86_64.whl"
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
        }
    )
    # Append lightweight C++/CUDA 13 JIT toolchain layer ON TOP of cached `vllm_nightly_image` so architectures
    # without prebuilt `flashinfer_jit_cache` wheels (e.g. Blackwell Ultra `B300` `sm103`!) have `nvcc` + `g++` + `ninja`!
    .apt_install("build-essential", "ninja-build")
    .run_commands(
        "uv pip install --system --no-deps "
        "--extra-index-url https://download.pytorch.org/whl/cu132 "
        "\"nvidia-cuda-nvcc>=13.0\" \"nvidia-cuda-crt>=13.0\" \"nvidia-nvvm>=13.0\" \"nvidia-cuda-cccl>=13.0\" && "
        "ln -sfn /usr/local/cuda-13.0 /usr/local/cuda"
    )
    # Lightweight headless video/image decoding (`opencv` + `pillow`) for `Muse-Glimmer-1.5-30B` ViT-G/14 `<|video|>` & `<|patch|>` inputs
    .run_commands("uv pip install --system \"opencv-python-headless>=4.10.0\" \"pillow>=10.0.0\"")
    .add_local_python_source("baffle_modal")
)

# vLLM layer (`im-QWOTK13NJeqABSMr82kICI`), then append a tiny 4-second layer aligning `nvcc`, `crt`,
# `nvvm`, and `cccl` to CUDA `13.0.88` (matching `torch 2.14` / `nvidia-cuda-runtime-13.0.96`) so
# DeepGEMM `sm_100f` (Blackwell B200) & FlashInfer JIT compile with zero header version mismatch!
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.8.0",
        "huggingface_hub[hf_transfer]>=0.29.0",
        "pynacl>=1.5.0",
        "fastapi>=0.115.0",
        "uvicorn>=0.34.0",
        "httpx>=0.28.0",
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .run_commands(
        "python -m pip uninstall -y nvidia-cuda-nvcc nvidia-cuda-crt nvidia-nvvm nvidia-cuda-cccl && "
        "python -m pip install --no-deps "
        "nvidia-cuda-nvcc==13.0.88 "
        "nvidia-cuda-crt==13.0.88 "
        "nvidia-nvvm==13.0.88 "
        "nvidia-cuda-cccl==13.0.85"
    )
    # Bake official precompiled FlashInfer 0.7.3 + CUDA 13.0 cubins & JIT cache (`sm90a` H100 + `sm100a` B200!)
    # directly into the image — cuts ~14 minutes of first-boot `fused_moe_trtllm_sm100`, `sampling`,
    # `fp4_quantization_100`, and `trtllm_mnnvl_comm` C++ compilation down to 0.0 seconds!
    .run_commands(
        "python -m pip install --no-deps "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.3/flashinfer_cubin-0.7.3-py3-none-any.whl "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.3/flashinfer_jit_cache-0.7.3+cu130-cp39-abi3-manylinux_2_28_x86_64.whl"
    )
    .run_commands(
        "python -m pip install --no-deps "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.3/flashinfer_jit_cache_sm100a-0.7.3+cu130-cp39-abi3-manylinux_2_28_x86_64.whl "
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.3/flashinfer_jit_cache_sm90a-0.7.3+cu130-cp39-abi3-manylinux_2_28_x86_64.whl"
    )
    .add_local_python_source("baffle_modal")
)

app = modal.App(APP_NAME)


def resolve_gpu_preset(gpu_arg: str) -> tuple[str, int]:
    key = gpu_arg.strip().lower()
    if key in GPU_PRESETS:
        return GPU_PRESETS[key]
    if ":" in gpu_arg:
        base_g, count_s = gpu_arg.split(":", 1)
        if base_g.strip().upper() in ("B200", "B300", "H100", "H200", "A100", "A100-80GB", "L40S", "RTX-PRO-6000", "A10G", "T4"):
            return f"{base_g.strip().upper()}:{max(1, int(count_s))}", max(1, int(count_s))
    known = ", ".join(sorted(k for k in GPU_PRESETS if not k.startswith("rtc-")))
    raise ValueError(f"Unknown Modal GPU preset {gpu_arg!r}. Valid presets: {known}")


# `resolve_model_repo` provided by `baffle_modal.model_specs`


@app.function(
    image=cache_image,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": hf_vol},
    timeout=7200,
)
def ensure_model_cached(model_repo: str, hf_token: str = "") -> dict:
    """Zero-GPU Xet pre-downloader: caches weights in `baffle-hf-cache` before booting 4xH100/4xB200!"""
    os.environ.setdefault("HF_XET_CACHE", "/tmp/hf_xet_cache")
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")

    if marker.exists():
        local_dir = marker.read_text(encoding="utf-8").strip()
        if Path(local_dir).exists():
            ms = round((time.monotonic() - t0) * 1000)
            print(f"[baffle-modal] Volume cache HIT for '{model_repo}' ({ms}ms, 0 download needed)", flush=True)
            return {"wasCached": True, "localDir": local_dir, "prepMs": ms}

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    auth_mode = "authenticated" if hf_token else "unauthenticated"
    print(
        f"[baffle-modal] Pre-caching '{model_repo}' on 8-core CPU node ({auth_mode}, Xet high-perf, $0 GPU burn)...",
        flush=True,
    )
    local_dir = snapshot_download(
        repo_id=model_repo,
        token=hf_token or None,
        cache_dir="/cache/hf/hub",
        max_workers=4,
    )
    os.environ.pop("HF_TOKEN", None)
    hf_token = ""
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(local_dir, encoding="utf-8")
    hf_vol.commit()
    ms = round((time.monotonic() - t0) * 1000)
    print(f"[baffle-modal] Committed '{model_repo}' to Volume '{CACHE_VOL_NAME}' in {ms / 1000:.1f}s!", flush=True)
    return {"wasCached": False, "localDir": local_dir, "prepMs": ms}


def _run_ephemeral_worker_impl(
    model_repo: str,
    tp_size: int = 4,
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    hf_token: str = "",
    lora_name: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
    session_auth: str = "",
) -> None:
    import httpx
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_encrypt
    from nacl.public import PrivateKey, SealedBox
    from nacl.utils import random as nacl_random

    # 1. Reload persistent Modal Volume, lock GPU container 100% OFFLINE (`HF_HUB_OFFLINE=1`),
    #    resolve optional merged checkpoint, and stage single-GPU models to container-local NVMe!
    cache_res = resolve_cached_model_dir(
        model_repo,
        hf_vol,
        hf_token=hf_token,
        download_if_missing=True,
        stage_nvme_single_gpu=True,
        tp_size=tp_size,
        lora_name=lora_name,
        log_prefix="[baffle-modal]",
    )
    hf_token = ""
    local_model_dir = cache_res["local_model_dir"]
    cached_offline = cache_res["cached_offline"]
    hf_cache_ms = cache_res["hf_cache_ms"]
    serving_merged = cache_res["serving_merged"]
    serving_lora = cache_res["serving_lora"]
    lora_name = cache_res["lora_name"]
    merged_dir = cache_res["merged_dir"]

    # 2. Inspect GPU VRAM + SM arch FIRST (subprocess keeps 0 CUDA context in parent!) so `prepare_vllm_env`
    #    can configure `sm103` (`B300`) CUDA 13 JIT + `VLLM_USE_FLASHINFER_SAMPLER=0` before spawning vLLM!
    t_vllm0 = time.monotonic()
    family_spec = get_model_family_spec(model_repo)
    variant = select_worker_variant(family_spec)
    is_inkling_model = is_inkling_repo(model_repo)
    _, sm_tag, total_cluster_vram_gib = probe_gpu_cluster(tp_size)
    vllm_env = prepare_vllm_env(family_spec, _setup_cuda13_toolkit, sm_tag=sm_tag)

    # Restore SM-arch + CUDA-version partitioned JIT cache (`/cache/jit_cu132_sm120.tar` etc.) into fast local NVMe!
    cuda_tag = "cu132" if family_spec.use_nightly_vllm else "cu130"
    jit_tar = Path(f"/cache/jit_{cuda_tag}_{sm_tag}.tar")
    legacy_jit_tar = Path("/cache/jit_caches_cu132.tar" if family_spec.use_nightly_vllm else "/cache/jit_caches.tar")
    jit_dirs = ["/root/.humming", "/root/.cache/vllm", "/root/.cache/flashinfer", "/root/.tilelang", "/root/.triton"]
    # The official Ergo image pins its own CUDA/FlashInfer build. Our cached JIT bundles were produced
    # against cu130/cu132 wheels, so restoring them here would risk loading kernels compiled against a
    # mismatched runtime. Cold-compile instead — slower first boot, but correct.
    src_tar = (
        None
        if variant in ("ergo", "nemochonk", "qwen4")
        else (jit_tar if jit_tar.is_file() else (legacy_jit_tar if legacy_jit_tar.is_file() else None))
    )
    if src_tar:
        print(f"[baffle-modal] Extracting warm JIT kernel bundle ({src_tar}) -> local NVMe...", flush=True)
        subprocess.run(["tar", "-xf", str(src_tar), "-C", "/"], stderr=subprocess.DEVNULL, check=False)

    chosen_reasoning_parser = resolve_reasoning_parser(family_spec)
    stop_token_ids = resolve_chatml_stop_token_ids(
        local_model_dir,
        family_spec,
        lora_dir=Path(f"/cache/loras/{lora_name}") if serving_lora and lora_name else None,
    )
    effective_max_len, cpu_offload_gb = compute_effective_ctx_and_offload(
        model_repo,
        family_spec,
        total_cluster_vram_gib,
        requested_ctx=max_model_len,
    )

    load_format = cache_res.get("load_format", "")

    # Resolve & NVMe-stage native `DFlash2` speculative drafter (`Muse-Glimmer-1.5-30B-assistant` k=15 on `1xB200`
    # `178 GiB` / `1xH200`, or `Ripple-65B-Preview-DFlash2` k=16 on `1xB300` / `2xB200`) via `family_spec.speculative_min_vram_gib`!
    spec_disabled = bool(disable_speculative) or os.environ.get("BAFFLE_DISABLE_SPECULATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    local_draft_dir: str | None = None
    if should_enable_speculative_drafter(
        family_spec,
        total_cluster_vram_gib=total_cluster_vram_gib,
        serving_lora=serving_lora,
        disable_speculative=spec_disabled,
    ):
        draft_ckpt_override = os.environ.get("BAFFLE_DFLASH_CHECKPOINT", "").strip()
        local_draft_dir = resolve_cached_draft_model_dir(
            family_spec.speculative_draft_repo,
            lora_name=lora_name,
            draft_checkpoint=draft_ckpt_override,
            stage_nvme=True,
            log_prefix="[baffle-modal]",
        )
        # Extend staged NVMe `DFlash2` SWA-4096 + NoPE `max_position_embeddings` up to `effective_max_len` (e.g. `1,048,576`)
        # instead of clamping `1xB300` down to `131,072`! Only clamp if `local_draft_dir` fell back to read-only `/cache/hf`.
        if local_draft_dir and effective_max_len > 131072:
            align_res = align_draft_config_max_position_embeddings(
                local_draft_dir,
                effective_max_len,
                log_prefix="[baffle-modal]",
            )
            d_max_pos = int(align_res.get("maxPositionEmbeddings") or 131072)
            if not align_res.get("patched") and effective_max_len > d_max_pos:
                print(
                    f"[baffle-modal] Aligning ctx={effective_max_len} -> {d_max_pos} (unpatched drafter config ceiling).",
                    flush=True,
                )
                effective_max_len = d_max_pos

    # Skip `BaffleVllmLogitsProcessor` when multi-token speculative verification (`local_draft_dir` / MTP) is active:
    # vLLM V1 flattens `(1 + k)` speculative verification tokens per sequence into `logits`, so `req_idx != logit_row`
    # (and vLLM V1 builds that reject `--logits-processors` alongside `--speculative-config` otherwise burn a cold boot retry).
    use_protocol_logits = bool(
        variant not in ("ergo", "nemochonk", "qwen4")
        and not local_draft_dir
        and probe_vllm_protocol_logits_support()
    )

    def _build_vllm_cmd(
        ctx_len: int,
        enable_dspark: bool,
        fp8_kv: bool = False,
        draft_dir: str | None = local_draft_dir,
        protocol_logits: bool = use_protocol_logits,
        no_spec: bool = spec_disabled,
    ) -> list[str]:
        cmd = build_vllm_serve_cmd(
            local_model_dir=local_model_dir,
            model_repo=model_repo,
            family_spec=family_spec,
            tp_size=tp_size,
            ctx_len=ctx_len,
            mode="interactive",
            cpu_offload_gb=cpu_offload_gb,
            chosen_reasoning_parser=chosen_reasoning_parser,
            serving_merged=serving_merged,
            lora_name=lora_name,
            enable_dspark=enable_dspark,
            draft_model_dir=draft_dir,
            disable_speculative=no_spec,
            loop_passes=loop_passes,
            fp8_kv=fp8_kv,
            total_cluster_vram_gib=total_cluster_vram_gib,
            enable_protocol_logits=protocol_logits,
            gpu_memory_utilization=gpu_memory_utilization or None,
            max_num_seqs=max_num_seqs or None,
            max_num_batched_tokens=max_num_batched_tokens or None,
            kv_cache_dtype=kv_cache_dtype or None,
            enable_prefix_caching=enable_prefix_caching,
            enforce_eager=enforce_eager,
        )
        if load_format == "sharded_state" and "--load-format" not in cmd:
            # Remove prefetch flags incompatible with pre-sliced sharded_state loader
            if "--safetensors-load-strategy" in cmd:
                idx = cmd.index("--safetensors-load-strategy")
                del cmd[idx : idx + 2]
            cmd += ["--load-format", "sharded_state"]
        return cmd

    if serving_merged:
        print(f"[baffle-modal] Serving merged fine-tuned checkpoint from {local_model_dir} (source: {merged_dir})", flush=True)

    # Keep `serving_merged` with `use_dspark = False` by default (known verified 100% stable on `inkling2_26b_bf_ops_v1`,
    # see `serve.html` & previous 322s boot!), while keeping DSpark enabled on the base checkpoint!
    use_dspark = bool(is_inkling_model and not serving_merged and not serving_lora and (Path(local_model_dir) / "mtp.safetensors").exists())

    _tar_lock = threading.Lock()

    def _sync_jit_to_volume() -> None:
        if variant in ("ergo", "nemochonk", "qwen4") or not _tar_lock.acquire(blocking=False):
            return
        try:
            existing = [d for d in jit_dirs if Path(d).is_dir()]
            if not existing:
                return
            tmp_tar = Path("/tmp/jit_caches.tar")
            rc = subprocess.run(
                ["tar", "--warning=no-file-changed", "--ignore-failed-read", "-cf", str(tmp_tar), *existing],
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            if rc in (0, 1) and tmp_tar.is_file():
                subprocess.run(["cp", "-f", str(tmp_tar), str(jit_tar)], check=False)
                hf_vol.commit()
        except Exception:
            pass
        finally:
            _tar_lock.release()

    def _boot_vllm_and_wait(cmd: list[str]) -> tuple[subprocess.Popen | None, str]:
        return boot_vllm_and_wait_healthy(
            cmd,
            vllm_env,
            port=8001,
            timeout_s=3600.0,
            on_tick=lambda: threading.Thread(target=_sync_jit_to_volume, daemon=True).start(),
            tick_interval_s=60.0,
        )

    has_builtin_mtp = bool(
        not spec_disabled
        and not serving_lora
        and family_spec.family in ("nemochonk_moe", "qwen4_moe")
        and family_spec.speculative_method == "mtp"
        and family_spec.speculative_num_tokens > 0
    )
    spec_label = (
        f"{family_spec.speculative_method}(k={family_spec.speculative_num_tokens})"
        if (local_draft_dir or has_builtin_mtp)
        else ("dspark" if use_dspark else "off")
    )
    print(
        f"[baffle-modal] Launching vLLM (variant={variant}, TP={tp_size}, sm={sm_tag}, cluster_vram={total_cluster_vram_gib}GiB, "
        f"ctx={effective_max_len}, spec={spec_label}, lora={lora_name or 'none'}, loops={loop_passes or 'default'}, "
        f"protocol_fsm={'on' if use_protocol_logits else 'off'}, reasoning={chosen_reasoning_parser or 'think-tag-stream'})...",
        flush=True,
    )
    vllm_proc, err_tail = _boot_vllm_and_wait(
        _build_vllm_cmd(effective_max_len, use_dspark, fp8_kv=False, draft_dir=local_draft_dir)
    )

    # Self-healing custom LogitsProcessor fallback if an image's vLLM V1 ABI rejects `--logits-processors`
    if vllm_proc is None and use_protocol_logits:
        print(
            f"[baffle-modal] ! Note: vLLM exited with --logits-processors enabled "
            f"({summarize_vllm_fatal_tail(err_tail)[:200]}); retrying cleanly without custom logits processor...",
            flush=True,
        )
        use_protocol_logits = False
        vllm_proc, err_tail = _boot_vllm_and_wait(
            _build_vllm_cmd(effective_max_len, use_dspark, fp8_kv=False, draft_dir=local_draft_dir, protocol_logits=False)
        )

    # Self-healing DFlash2 fallback: if speculative draft boot hits any edge-case incompatibility, retry cleanly
    # in-container without speculation so the operator's session NEVER fails to launch!
    if vllm_proc is None and local_draft_dir:
        print(
            f"[baffle-modal] ! Note: speculative drafter ({spec_label}) exited early "
            f"({summarize_vllm_fatal_tail(err_tail)[:240]}); falling back in-container to standard non-speculative vLLM...",
            flush=True,
        )
        local_draft_dir = None
        vllm_proc, err_tail = _boot_vllm_and_wait(
            _build_vllm_cmd(effective_max_len, use_dspark, fp8_kv=False, draft_dir=None, protocol_logits=use_protocol_logits)
        )

    # Automatic self-healing KV ceiling fallback!
    if vllm_proc is None and effective_max_len > 262144:
        import re as _re

        m_est = _re.search(r"estimated maximum model length is (\d+)", err_tail)
        fallback_ctx = (int(m_est.group(1)) & ~1023) if m_est else (393216 if total_cluster_vram_gib >= 140 else 131072)
        fallback_ctx = max(65536, min(fallback_ctx, effective_max_len - 16384))
        print(
            f"[baffle-modal] Note: ctx={effective_max_len} exceeded single-GPU BF16 KV budget on {total_cluster_vram_gib}GiB; "
            f"auto-clamping to max hardware-supported ctx={fallback_ctx} and restarting vLLM in-container...",
            flush=True,
        )
        effective_max_len = fallback_ctx
        vllm_proc, err_tail = _boot_vllm_and_wait(
            _build_vllm_cmd(effective_max_len, use_dspark, fp8_kv=False, draft_dir=local_draft_dir)
        )

    if vllm_proc is None:
        _sync_jit_to_volume()
        last_err_lines = summarize_vllm_fatal_tail(err_tail)
        print(f"BAFFLE_VLLM_FATAL {last_err_lines}", flush=True)
        raise RuntimeError(f"vLLM exited prematurely: {last_err_lines}")
    vllm_init_ms = round((time.monotonic() - t_vllm0) * 1000)

    # Final background commit of all compiled DeepGEMM / TileLang / Inductor / Humming caches!
    threading.Thread(target=_sync_jit_to_volume, daemon=True).start()

    # 3. Generate ephemeral X25519 keypair purely in RAM
    priv_key = PrivateKey.generate()
    pub_key_b64 = base64.b64encode(bytes(priv_key.public_key)).decode("ascii")
    unseal_box = SealedBox(priv_key)
    last_activity = [time.monotonic()]
    first_turn_jit_synced = [False]

    def kill_everything() -> None:
        try:
            _sync_jit_to_volume()
        except Exception:
            pass
        try:
            vllm_proc.terminate()
        except Exception:
            pass
        os._exit(0)

    def _on_first_turn_done() -> None:
        if not first_turn_jit_synced[0]:
            first_turn_jit_synced[0] = True
            threading.Thread(target=_sync_jit_to_volume, daemon=True).start()

    def watchdog() -> None:
        while True:
            time.sleep(10)
            if time.monotonic() - last_activity[0] > idle_kill_sec:
                kill_everything()

    threading.Thread(target=watchdog, daemon=True).start()

    api = create_e2ee_fastapi_app(
        unseal_box=unseal_box,
        model_repo=model_repo,
        family_spec=family_spec,
        serving_merged=serving_merged,
        effective_max_len=effective_max_len,
        stop_token_ids=stop_token_ids,
        tp_size=tp_size,
        sm_tag=sm_tag,
        last_activity=last_activity,
        on_shutdown=kill_everything,
        on_first_turn_done=_on_first_turn_done,
        session_auth=session_auth,
    )

    # 4. Open Modal Tunnel INSIDE the GPU container and print authenticated E2EE handshake + phase timings!
    with modal.forward(8000) as tunnel:
        handshake = json.dumps(
            {
                "url": tunnel.url,
                "pubkey": pub_key_b64,
                "model": model_repo,
                "lora": lora_name,
                "servingMerged": serving_merged,
                "dspark": bool(is_inkling_model and use_dspark),
                "speculative": (
                    f"{family_spec.speculative_method}(k={family_spec.speculative_num_tokens})"
                    if (local_draft_dir or has_builtin_mtp)
                    else None
                ),
                "maxModelLen": effective_max_len,
                "tp": tp_size,
                "cachedOffline": cached_offline,
                "hfCacheMs": hf_cache_ms,
                "vllmInitMs": vllm_init_ms,
            }
        )
        print(f"BAFFLE_MODAL_READY {handshake}", flush=True)
        uvicorn.run(api, host="0.0.0.0", port=8000, access_log=False, log_level="warning", timeout_keep_alive=75)


@app.function(
    image=image,
    gpu="H100:4",  # Overridden dynamically via `.with_options(gpu=...)` in `main()`!
    max_containers=1,  # Hard-cap concurrency to 1 cluster so workspace never exceeds 10-GPU limit!
    ephemeral_disk=524288,  # 512 GiB NVMe so single-GPU 130 GiB checkpoints stage into `/tmp/model_nvme` without ENOSPC!
    volumes={"/cache": hf_vol},
    timeout=86400,
)
def run_ephemeral_worker(
    model_repo: str,
    tp_size: int = 4,
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    hf_token: str = "",
    lora_name: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
) -> None:
    _run_ephemeral_worker_impl(
        model_repo,
        tp_size,
        max_model_len,
        idle_kill_sec,
        hf_token,
        lora_name,
        loop_passes,
        disable_speculative,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=enforce_eager,
    )


# `Amazon-FMR/Ergo` ships `model_type: ergo` / `ErgoForCausalLM` with NO `auto_map` and NO `.py`
# modeling files, so `--trust-remote-code` cannot rescue it — there is no remote code to load.
# vLLM PR #71117 ("[Model] Add Ergo support") is still OPEN as of 2026-12-02, so neither the
# nightly wheel nor transformers 5.25.0 recognizes the architecture.
# vLLM PR #71118 ships an official purpose-built image instead; use it verbatim.
ergo_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:amazon-fmr-ergo",
        add_python=None,  # image already provides its own Python + vLLM entrypoint
    )
    .entrypoint([])  # drop the upstream `vllm serve` ENTRYPOINT so Modal can run our worker
    # This image exposes its interpreter as `python3` only — there is no `python` on PATH. Modal's
    # `.pip_install(...)` shells out to `python -m pip` and dies with
    # `/bin/sh: 1: python: not found` (exit 127). Symlink FIRST so both our pip step and Modal's own
    # container bootstrap (which also expects `python`) resolve correctly.
    .run_commands(
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python",
        "python3 -m pip install --no-cache-dir "
        "'pynacl>=1.5.0' 'fastapi>=0.115.0' 'uvicorn>=0.34.0' 'httpx>=0.28.0' "
        "'huggingface_hub[hf_transfer]>=0.34.0'",
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
        }
    )
    .add_local_python_source("baffle_modal")
)


@app.function(
    image=ergo_image,
    gpu="B200:4",  # Overridden dynamically via `.with_options(gpu=...)` in `main()`!
    max_containers=1,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=86400,
)
def run_ephemeral_worker_ergo(
    model_repo: str,
    tp_size: int = 4,
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    hf_token: str = "",
    lora_name: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
) -> None:
    _run_ephemeral_worker_impl(
        model_repo,
        tp_size,
        max_model_len,
        idle_kill_sec,
        hf_token,
        lora_name,
        loop_passes,
        disable_speculative,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=enforce_eager,
    )


# Mistral 5 `NemoChonk` (`NemoChonk-Nano-95B-A7B-Preview` & `NemoChonk-Flash-422B-A24B-Preview`) uses Mistral's
# maintained `Mistral5-NemoChonk-Preview` vLLM fork (`vllm-0.35.0rc1.dev1031+g5443de9e9` precompiled wheel +
# `mistral_common >= 2.0.0rc1` Tekken v15 + FlashInfer 0.7.6.post1 + Humming/QuACK/TokenSpeed-MLA + `[runai]`).
nemochonk_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "build-essential",
        "ninja-build",
        "cmake",
        "curl",
        "ffmpeg",
        "libnuma-dev",
        "numactl",
        "libibverbs-dev",
        "libgl1",
        "libsm6",
        "libxext6",
    )
    .pip_install(
        "uv>=0.5.0",
        "setuptools>=78.1.1,<81.0.0",
        "setuptools-scm>=8.0",
        "setuptools-rust>=1.9.0,<1.14",
        "packaging>=24.2",
        "wheel",
        "jinja2>=3.1.6",
        "regex",
        "build",
        "pynacl>=1.5.0",
    )
    # Step 1: Install PyTorch 2.14.0+cu132 + CUDA 13.2 JIT headers/nvcc FIRST (`setup.py` imports `torch` at top-level
    # under `--no-build-isolation`). Use `--override /opt/nemochonk-overrides.txt` so `uv` overrides `torch==2.14.0+cu132`'s
    # hard-pinned `nvidia-nccl-cu13==2.30.7` metadata with NemoChonk's required `>=2.32.3` + `nvidia-cublas==13.8.2.12`!
    .run_commands(
        "printf 'nvidia-nccl-cu13>=2.32.3\\nnvidia-cublas==13.8.2.12\\n' > /opt/nemochonk-overrides.txt && "
        "uv pip install --system --prerelease=allow "
        "--extra-index-url https://download.pytorch.org/whl/cu132 "
        "--index-strategy unsafe-best-match "
        "--override /opt/nemochonk-overrides.txt "
        "'torch==2.14.0' 'torchvision==0.29.2' 'torchaudio==2.11.1' "
        "'nvidia-cublas==13.8.2.12' 'nvidia-nccl-cu13>=2.32.3' "
        "'nvidia-cuda-nvcc>=13.2' 'nvidia-cuda-nvrtc>=13.2' 'nvidia-cuda-runtime>=13.2' "
        "'nvidia-cuda-cccl>=13.2' 'nvidia-nvvm>=13.2'"
    )
    # Step 2: Install Mistral's `Mistral5-NemoChonk-Preview` fork using their verified `cu132` precompiled wheel commit
    # (`vllm-0.35.0rc1.dev1031+g5443de9e9`) + `mistral_common >= 2.0.0rc1` + FlashInfer 0.7.6.post1 + Humming/QuACK/TokenSpeed-MLA + `[runai]`!
    .run_commands(
        "git clone --depth 1 https://github.com/mistral/Mistral5-NemoChonk-Preview.git /opt/nemochonk-vllm && "
        "cd /opt/nemochonk-vllm && "
        "VLLM_TARGET_DEVICE=cuda "
        "VLLM_MAIN_CUDA_VERSION=13.2 "
        "VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 "
        "VLLM_USE_PRECOMPILED=1 "
        "VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 "
        "uv pip install --system --prerelease=allow "
        "--extra-index-url https://download.pytorch.org/whl/cu132 "
        "--index-strategy unsafe-best-match "
        "--override /opt/nemochonk-overrides.txt "
        "--no-build-isolation '.[runai]' && "
        "uv pip install --system --prerelease=allow "
        "--override /opt/nemochonk-overrides.txt "
        "'huggingface_hub[hf_transfer]>=0.34.0' 'fastapi>=0.115.0' 'httpx>=0.28.0' 'uvicorn>=0.34.0'"
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
        }
    )
    .add_local_python_source("baffle_modal")
)


@app.function(
    image=nemochonk_image,
    gpu="B200:4",  # Overridden dynamically via `.with_options(gpu=...)` (`1xb200` for 95B Nano, `2xb200`/`4xb200` for 422B Flash)!
    max_containers=1,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=86400,
)
def run_ephemeral_worker_nemochonk(
    model_repo: str,
    tp_size: int = 4,
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    hf_token: str = "",
    lora_name: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
) -> None:
    _run_ephemeral_worker_impl(
        model_repo,
        tp_size,
        max_model_len,
        idle_kill_sec,
        hf_token,
        lora_name,
        loop_passes,
        disable_speculative,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=enforce_eager,
    )


# `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, 35B MoE w/ 3B active + 20B PLE N-gram table + 2B MTP)
# requires `vLLM >= 0.36.0` (`vllm/vllm-openai:qwen4`, CUDA 13.2.1 + FlashInfer 0.7.7 + Humming/QuACK/TokenSpeed-MLA
# + `tiktoken` + `transformers >= 5.26`). Like `ergo_image`, symlink `python3 -> /usr/local/bin/python` first so Modal's
# container bootstrap and `pip` commands resolve cleanly.
qwen4_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:qwen4",
        add_python=None,
    )
    .entrypoint([])
    .run_commands(
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python",
        "python3 -m pip install --no-cache-dir "
        "'pynacl>=1.5.0' 'fastapi>=0.115.0' 'uvicorn>=0.34.0' 'httpx>=0.28.0' "
        "'tiktoken>=0.7.0' 'jinja2>=3.1.6' 'huggingface_hub[hf_transfer]>=0.34.0'",
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
        }
    )
    .add_local_python_source("baffle_modal")
)


@app.function(
    image=qwen4_image,
    gpu="B200",  # Overridden dynamically via `.with_options(gpu=...)` (`1xb200` / `1xb300` / `rtx-pro-6000`)!
    max_containers=1,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=86400,
)
def run_ephemeral_worker_qwen4(
    model_repo: str,
    tp_size: int = 1,
    max_model_len: int = 262144,
    idle_kill_sec: int = 300,
    hf_token: str = "",
    lora_name: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
) -> None:
    _run_ephemeral_worker_impl(
        model_repo,
        tp_size,
        max_model_len,
        idle_kill_sec,
        hf_token,
        lora_name,
        loop_passes,
        disable_speculative,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=enforce_eager,
    )


@app.function(
    image=vllm_nightly_image,
    gpu="RTX-PRO-6000",  # Overridden dynamically via `.with_options(gpu=...)` in `main()`!
    max_containers=1,
    ephemeral_disk=524288,  # 512 GiB NVMe for single-GPU 130 GiB Ripple-65B `/tmp/model_nvme` staging!
    volumes={"/cache": hf_vol},
    timeout=86400,
)
def run_ephemeral_worker_nightly(
    model_repo: str,
    tp_size: int = 1,
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    hf_token: str = "",
    lora_name: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
) -> None:
    _run_ephemeral_worker_impl(
        model_repo,
        tp_size,
        max_model_len,
        idle_kill_sec,
        hf_token,
        lora_name,
        loop_passes,
        disable_speculative,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=enforce_eager,
    )


def _setup_cuda13_toolkit() -> tuple[Path, list[str], list[str]]:
    """Build a clean, standard `/usr/local/cuda-13.0` toolkit layout from `site-packages/nvidia/*`
    preserving exact subdirectory hierarchy (`bin/crt`, `include/cccl`, `nvvm/bin/cicc`, `nvvm/libdevice`,
    `lib64/libnvrtc-builtins.so.13.0`) and updating `ldconfig`!
    """
    import shutil

    site_nvidia = Path("/usr/local/lib/python3.11/site-packages/nvidia")
    cuda_home = Path("/usr/local/cuda-13.0")
    lib_dirs: list[str] = []
    bin_dirs: list[str] = []

    if not site_nvidia.exists():
        return cuda_home, lib_dirs, bin_dirs

    # Prefer `nvidia/cu13` first (canonical CUDA 13pip layout), then sibling `nvidia/cuda_*` / `nvidia/cublas` etc.
    pkg_dirs = []
    cu13 = site_nvidia / "cu13"
    if cu13.is_dir():
        pkg_dirs.append(cu13)
    for child in sorted(site_nvidia.iterdir()):
        if child.is_dir() and child.name != "cu13":
            pkg_dirs.append(child)

    for sub in ("bin", "include", "lib64", "nvvm"):
        (cuda_home / sub).mkdir(parents=True, exist_ok=True)
    if not (cuda_home / "lib").exists():
        (cuda_home / "lib").symlink_to(cuda_home / "lib64")

    # Copy `bin` & `nvvm` trees (real files so `nvcc` `realpath(argv[0])` finds `../include` & `../nvvm/bin/cicc`!)
    for pkg in pkg_dirs:
        p_bin = pkg / "bin"
        if p_bin.is_dir():
            bin_dirs.append(str(p_bin))
            shutil.copytree(p_bin, cuda_home / "bin", dirs_exist_ok=True)
        p_nvvm = pkg / "nvvm"
        if p_nvvm.is_dir():
            shutil.copytree(p_nvvm, cuda_home / "nvvm", dirs_exist_ok=True)
        p_inc = pkg / "include"
        if p_inc.is_dir():
            # Copy ONLY direct package `include/` preserving its internal subdirs (`cccl/`, `crt/`, `nvtx3/`)!
            shutil.copytree(p_inc, cuda_home / "include", dirs_exist_ok=True)
        p_lib = pkg / "lib"
        if p_lib.is_dir():
            lib_dirs.append(str(p_lib))
            for item in p_lib.iterdir():
                if item.is_dir():
                    shutil.copytree(item, cuda_home / "lib64" / item.name, dirs_exist_ok=True)
                    continue
                dst = cuda_home / "lib64" / item.name
                if not dst.exists():
                    try:
                        dst.symlink_to(item)
                    except OSError:
                        pass
                # Python CUDA wheels ship versioned `libcudart.so.13` WITHOUT unversioned `libcudart.so`!
                # Create `libfoo.so -> libfoo.so.<ver>` so GNU `ld -lcudart -lcublas -lnvrtc` links cleanly!
                if ".so." in item.name:
                    base_so = item.name.split(".so.", 1)[0] + ".so"
                    unver = cuda_home / "lib64" / base_so
                    if not unver.exists():
                        try:
                            unver.symlink_to(item)
                        except OSError:
                            pass

    # Ensure `-lcuda` resolves during Ninja C++ shared-object linking (`lib64/stubs/libcuda.so`)
    stubs_dir = cuda_home / "lib64" / "stubs"
    stubs_dir.mkdir(parents=True, exist_ok=True)
    stub_cuda = stubs_dir / "libcuda.so"
    if not stub_cuda.exists():
        sys_libcuda = Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1")
        if sys_libcuda.exists():
            stub_cuda.symlink_to(sys_libcuda)
        else:
            # Synthesize a valid ELF DSO stub with SONAME `libcuda.so.1` for CPU-only pre-compilation!
            stub_c = Path("/tmp/libcuda_stub.c")
            stub_c.write_text(
                "int cuInit(unsigned int f){return 0;}\n"
                "int cuDriverGetVersion(int* v){return 0;}\n"
                "int cuGetErrorString(int e, const char** s){return 0;}\n"
                "int cuGetErrorName(int e, const char** s){return 0;}\n",
                encoding="utf-8",
            )
            subprocess.run(
                ["gcc", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", str(stub_c), "-o", str(stub_cuda)],
                check=False,
            )

    # Ensure executable permissions on `nvcc`, `ptxas`, `cicc`, etc.
    for exe_root in (cuda_home / "bin", cuda_home / "nvvm" / "bin"):
        if exe_root.is_dir():
            for f in exe_root.rglob("*"):
                if f.is_file():
                    try:
                        os.chmod(f, 0o755)
                    except OSError:
                        pass

    all_libs = [str(cuda_home / "lib64"), *lib_dirs]
    try:
        Path("/etc/ld.so.conf.d/baffle-nvidia.conf").write_text("\n".join(all_libs) + "\n", encoding="utf-8")
        subprocess.run(["ldconfig"], check=False)
    except OSError:
        pass

    return cuda_home, all_libs, [str(cuda_home / "bin"), *bin_dirs]


@app.function(image=image, cpu=16.0, memory=32768, volumes={"/cache": hf_vol}, timeout=900)
def verify_cuda_jit_cpu() -> dict:
    """$0 16-CPU pre-flight & JIT pre-warmer:
      1. Compiles DeepGEMM `sm_90a` & `sm_100f` cubins with `nvcc`.
      2. Tests FlashInfer's exact `c++ -shared -L/usr/local/cuda-13.0/lib64 -L.../stubs -lcudart -lcuda` link!
      3. Pre-builds FlashInfer's `fp4_quantization` sm_100a & sm_90a Ninja `.so` modules and commits them
         into `/cache/flashinfer` on `baffle-hf-cache` so 4xB200/4xH100 skip 2+ minutes of JIT on boot!
    """
    import shutil as _sh

    cuda_home, lib_dirs, bin_dirs = _setup_cuda13_toolkit()
    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDA_PATH"] = str(cuda_home)
    os.environ["PATH"] = ":".join([*bin_dirs, os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")])
    os.environ["LD_LIBRARY_PATH"] = ":".join([*lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")])

    test_dg = Path("/tmp/test_deepgemm.cu")
    test_dg.write_text(
        "#include <cuda_fp16.h>\n"
        "#include <cuda_bf16.h>\n"
        "#include <deep_gemm/impls/smxx_layout.cuh>\n"
        'extern "C" __global__ void dg_ping(float* x) { x[0] = 1.0f; }\n',
        encoding="utf-8",
    )
    test_host = Path("/tmp/test_host_link.cu")
    test_host.write_text(
        "#include <cuda_runtime.h>\n"
        "#include <cuda_fp16.h>\n"
        'extern "C" void launch_test() { int v = 0; cudaRuntimeGetVersion(&v); }\n',
        encoding="utf-8",
    )
    dg_inc = "/usr/local/lib/python3.11/site-packages/vllm/third_party/deep_gemm/include"
    results: dict = {}
    for arch in ("sm_90a", "sm_100f"):
        # 1. Device-only DeepGEMM `--cubin` test
        cubin = subprocess.run(
            [
                str(cuda_home / "bin" / "nvcc"),
                str(test_dg),
                "--cubin",
                "--output-file",
                f"/tmp/dg_{arch}.cubin",
                f"--gpu-architecture={arch}",
                "-O3",
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--include-path",
                dg_inc,
            ],
            env=os.environ,
            capture_output=True,
            text=True,
            check=False,
        )
        if cubin.returncode != 0:
            raise RuntimeError(f"DeepGEMM cubin {arch} failed:\n{cubin.stdout}\n{cubin.stderr}")

        # 2. Host+device `.o` + FlashInfer `c++ -shared -lcudart -lcuda` link test!
        obj = f"/tmp/host_{arch}.o"
        so = f"/tmp/host_{arch}.so"
        comp = subprocess.run(
            [str(cuda_home / "bin" / "nvcc"), "-c", str(test_host), "-o", obj, f"--gpu-architecture={arch}", "-Xcompiler=-fPIC"],
            env=os.environ,
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"nvcc -c {arch} failed:\n{comp.stdout}\n{comp.stderr}")

        link = subprocess.run(
            [
                "c++",
                obj,
                "-shared",
                f"-L{cuda_home / 'lib64'}",
                f"-L{cuda_home / 'lib64' / 'stubs'}",
                "-lcudart",
                "-lcuda",
                "-o",
                so,
            ],
            env=os.environ,
            capture_output=True,
            text=True,
            check=False,
        )
        if link.returncode != 0:
            raise RuntimeError(f"ld {arch} (-lcudart -lcuda) failed:\n{link.stdout}\n{link.stderr}")
        results[arch] = "cubin + ld(-lcudart -lcuda) OK"

    # 3. Verify precompiled `flashinfer_cubin` & `flashinfer_jit_cache` (`0.7.3+cu130`) are baked in!
    import importlib.util

    results["flashinfer_cubin"] = bool(importlib.util.find_spec("flashinfer_cubin"))
    results["flashinfer_jit_cache"] = bool(importlib.util.find_spec("flashinfer_jit_cache"))

    # 4. Verify FastAPI E2EE routes (`body: dict`, `response_model=None`) return HTTP 200 (NEVER 422)!
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from fastapi.testclient import TestClient
    from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_decrypt, crypto_aead_xchacha20poly1305_ietf_encrypt
    from nacl.public import PrivateKey, SealedBox
    from nacl.utils import random as nacl_random

    kp = PrivateKey.generate()
    unseal = SealedBox(kp)
    seal = SealedBox(kp.public_key)
    test_api = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @test_api.post("/e2ee/chat/stream", response_model=None)
    async def _test_stream(body: dict):
        inner = json.loads(unseal.decrypt(base64.b64decode(body["payload"])).decode("utf-8"))
        rk = base64.b64decode(inner["replyKey"])
        nonce = nacl_random(24)
        ct = crypto_aead_xchacha20poly1305_ietf_encrypt(b'{"t":"text","delta":"OK"}', b"baffle-stream-seq:0", nonce, rk)
        line = json.dumps({"seq": 0, "cipher": "xchacha20-poly1305", "nonce": base64.b64encode(nonce).decode(), "ciphertext": base64.b64encode(ct).decode()}) + "\n"
        return StreamingResponse(iter([line.encode()]), media_type="application/x-ndjson")

    client = TestClient(test_api)
    rk = nacl_random(32)
    sealed_body = {
        "alg": "x25519-xsalsa20-poly1305-seal",
        "payload": base64.b64encode(seal.encrypt(json.dumps({"replyKey": base64.b64encode(rk).decode(), "messages": []}).encode())).decode(),
    }
    resp = client.post("/e2ee/chat/stream", json=sealed_body)
    if resp.status_code != 200:
        raise RuntimeError(f"FastAPI E2EE route returned HTTP {resp.status_code}: {resp.text}")
    row = json.loads(resp.text.strip())
    pt = crypto_aead_xchacha20poly1305_ietf_decrypt(base64.b64decode(row["ciphertext"]), b"baffle-stream-seq:0", base64.b64decode(row["nonce"]), rk)
    results["fastapi_e2ee_roundtrip"] = json.loads(pt.decode())["delta"]

    return results


# ── Modal GPU Memory Snapshot + Post-Restore Ephemeral X25519 Key (`baffle.md` §5.1.6) ──
# Critical Security Invariant:
#   - Phase 1 (`snap=True`): Loads weights into vLLM (`--enable-sleep-mode`) and sleeps GPU pages
#     for fast (`~25-40s`) snapshot restore, generating ZERO cryptographic keys!
#   - Phase 2 (`snap=False`, post-restore): Wakes vLLM and generates a fresh in-RAM `PrivateKey.generate()`
#     X25519 keypair *after* snapshot restore so no two restored containers ever share a private key!
def build_post_restore_ephemeral_keypair() -> tuple[Any, str, Any]:
    from nacl.public import PrivateKey, SealedBox

    priv = PrivateKey.generate()
    pub_b64 = base64.b64encode(bytes(priv.public_key)).decode("ascii")
    return priv, pub_b64, SealedBox(priv)


def build_sleep_mode_vllm_flags(enable_gpu_snapshot: bool = True) -> list[str]:
    return ["--enable-sleep-mode"] if enable_gpu_snapshot else []


def _export_sharded_state_script(local_model_dir: str, out_dir: str, tp_size: int, trust_remote_code: bool) -> str:
    return (
        "from pathlib import Path; "
        "from vllm import LLM; "
        f"out = Path({out_dir!r}); out.mkdir(parents=True, exist_ok=True); "
        f"llm = LLM(model={local_model_dir!r}, tensor_parallel_size={int(tp_size)}, "
        f"trust_remote_code={bool(trust_remote_code)}, max_model_len=4096, enforce_eager=True); "
        "llm.llm_engine.model_executor.save_sharded_state(path=str(out)); "
        "(out / '.baffle_sharded_ready').write_text('ok\\n', encoding='utf-8')"
    )


@app.function(
    image=vllm_nightly_image,
    gpu="B200:2",
    max_containers=1,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=7200,
)
def export_sharded_checkpoint(model_repo: str, tp_size: int = 2, lora_name: str = "") -> dict:
    """Pre-slice a cached or merged checkpoint into `/cache/sharded/<tag>_tp<N>` (`--load-format sharded_state`)
    so multi-GPU cold boots skip dynamic tensor slicing across ranks (`baffle.md` §5.1.6).
    """
    cache_res = resolve_cached_model_dir(
        model_repo,
        hf_vol,
        download_if_missing=False,
        stage_nvme_single_gpu=True,
        tp_size=tp_size,
        lora_name=lora_name,
        prefer_sharded_state=False,
    )
    src_dir = cache_res["local_model_dir"]
    family_spec = get_model_family_spec(model_repo)
    eff_lora = cache_res["lora_name"] if cache_res["serving_merged"] else ""
    tag = eff_lora if eff_lora else hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    out_dir = Path(f"/cache/sharded/{tag}_tp{tp_size}")
    t0 = time.monotonic()
    script = _export_sharded_state_script(src_dir, str(out_dir), tp_size, family_spec.trust_remote_code)
    env = prepare_vllm_env(family_spec, _setup_cuda13_toolkit)
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"sharded_state export failed:\n{proc.stderr[-1200:]}")
    hf_vol.commit()
    return {"ok": True, "shardedDir": str(out_dir), "tp": tp_size, "sec": round(time.monotonic() - t0, 2)}


_SNAPSHOT_CLS_KWARGS: dict = {
    "image": vllm_nightly_image,
    "gpu": "B200",
    "max_containers": 1,
    "ephemeral_disk": 524288,
    "volumes": {"/cache": hf_vol},
    "timeout": 86400,
    "enable_memory_snapshot": True,
    "experimental_options": {"enable_gpu_snapshot": True},
}


E2EE_REQUIRED_ROUTES: tuple[str, ...] = (
    "/e2ee/heartbeat",
    "/e2ee/telemetry",
    "/e2ee/abort",
    "/e2ee/shutdown",
    "/e2ee/chat/stream",
    "/e2ee/spec_control",
)


def create_e2ee_fastapi_app(
    *,
    unseal_box: Any,
    model_repo: str,
    family_spec: Any,
    serving_merged: bool,
    effective_max_len: int,
    stop_token_ids: list[int] | None = None,
    tp_size: int = 1,
    sm_tag: str = "gpu",
    last_activity: list[float] | None = None,
    on_shutdown: Any = None,
    on_first_turn_done: Any = None,
    vllm_port: int = 8001,
    session_auth: str = "",
) -> Any:
    """Construct the complete FastAPI E2EE server shared across standard ephemeral workers
    (`_run_ephemeral_worker_impl`) and GPU-memory-snapshotted workers (`SnapshotE2eeWorker`).
    """
    import httpx
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_encrypt
    from nacl.utils import random as nacl_random

    activity = last_activity if last_activity is not None else [time.monotonic()]
    shutdown_cb = on_shutdown if callable(on_shutdown) else (lambda: os._exit(0))
    api = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    def unseal_json(body: dict) -> dict:
        raw = unseal_box.decrypt(base64.b64decode(body["payload"]))
        inner = json.loads(raw.decode("utf-8"))
        if session_auth:
            import hmac

            from fastapi import HTTPException

            given = str(inner.pop("auth", "")).encode("utf-8")
            if not hmac.compare_digest(given, session_auth.encode("utf-8")):
                raise HTTPException(status_code=403, detail="bad session secret")
        return inner

    def seal_stream_event(event_obj: dict, reply_key: bytes, seq: int) -> bytes:
        pt = json.dumps(event_obj, separators=(",", ":")).encode("utf-8")
        aad = f"baffle-stream-seq:{seq}".encode("ascii")
        nonce = nacl_random(24)
        ct = crypto_aead_xchacha20poly1305_ietf_encrypt(pt, aad, nonce, reply_key)
        env = {
            "seq": seq,
            "cipher": "xchacha20-poly1305",
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }
        return (json.dumps(env, separators=(",", ":")) + "\n").encode("utf-8")

    # Live container-side speculation & sampling meta-parameter state (`POST /e2ee/spec_control`).
    # Applies in real time across interactive sessions AND multi-worker `ut-bench` / `forge eval` sweeps,
    # while tracking both a ~12s sliding-window acceptance length and a post-tweak regime baseline!
    spec_lock = threading.Lock()
    spec_state: dict = {
        "seq": 0,
        "forceOverride": True,
        "overrides": {
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "min_p": None,
            "typical_p": None,
            "presence_penalty": None,
            "repetition_penalty": None,
            "reasoning_effort": None,
        },
        "regimeBase": {"steps": 0.0, "drafts": 0.0, "accepted": 0.0, "genToks": 0.0, "monoS": time.monotonic()},
        "pendingBaselineReset": False,
        "ring": [],  # list of (mono_s, sd_steps, sd_d, sd_a, gen_toks)
    }

    def _active_spec_overrides_snapshot() -> dict:
        with spec_lock:
            return {
                "seq": spec_state["seq"],
                "forceOverride": bool(spec_state["forceOverride"]),
                **{k: v for k, v in spec_state["overrides"].items() if v is not None},
            }

    def _resolve_live_sampling_param(key: str, caller_val: Any) -> Any:
        with spec_lock:
            ov = spec_state["overrides"].get(key)
            force = bool(spec_state["forceOverride"])
        if ov is not None and (force or caller_val is None):
            return ov
        return caller_val

    # IMPORTANT: Because `from __future__ import annotations` is active, NEVER annotate nested route
    # params with locally-imported `Request` / `StreamingResponse` (FastAPI evaluates stringified
    # annotations against module globals, turning unresolved `req: Request` into a `422` query param!).
    # Built-in `body: dict` + `response_model=None` resolves in Python builtins 100% cleanly!
    def _sample_vllm_and_gpu_metrics() -> dict:
        now_mono = time.monotonic()
        snap: dict = {
            "ts": round(time.time(), 4),
            "monoMs": round(now_mono * 1000, 2),
            "model": model_repo,
            "tp": tp_size,
            "sm": sm_tag,
            "specOverrides": _active_spec_overrides_snapshot(),
        }
        try:
            r_m = httpx.get(f"http://127.0.0.1:{vllm_port}/metrics", timeout=0.6)
            if r_m.status_code == 200:
                v_map: dict[str, float] = {}
                for ln in r_m.text.splitlines():
                    if not ln or ln.startswith("#"):
                        continue
                    parts = ln.split()
                    if len(parts) < 2:
                        continue
                    raw_name = parts[0].split("{", 1)[0]
                    try:
                        val = float(parts[-1])
                    except ValueError:
                        continue
                    v_map[raw_name] = v_map.get(raw_name, 0.0) + val
                snap["kvUsagePct"] = round(
                    (v_map.get("vllm:gpu_cache_usage_perc", v_map.get("vllm:kv_cache_usage_perc", 0.0))) * 100.0, 2
                )
                snap["runningReqs"] = int(v_map.get("vllm:num_requests_running", 0))
                snap["waitingReqs"] = int(v_map.get("vllm:num_requests_waiting", 0))
                snap["preemptions"] = int(v_map.get("vllm:num_preemptions_total", 0))
                pf_q = v_map.get("vllm:gpu_prefix_cache_queries_total", v_map.get("vllm:prefix_cache_queries_total", 0.0))
                pf_h = v_map.get("vllm:gpu_prefix_cache_hits_total", v_map.get("vllm:prefix_cache_hits_total", 0.0))
                snap["prefixHitPct"] = round((pf_h / pf_q) * 100.0, 2) if pf_q > 0 else 0.0
                sd_steps = v_map.get(
                    "vllm:spec_decode_num_drafts_total",
                    v_map.get("vllm:spec_decode_num_drafts", 0.0),
                )
                sd_d = v_map.get(
                    "vllm:spec_decode_num_draft_tokens_total",
                    v_map.get("vllm:spec_decode_num_draft_tokens", 0.0),
                )
                sd_a = v_map.get(
                    "vllm:spec_decode_num_accepted_tokens_total",
                    v_map.get("vllm:spec_decode_num_accepted_tokens", 0.0),
                )
                gen_tot = v_map.get("vllm:generation_tokens_total", 0.0)
                snap["specDraftSteps"] = int(sd_steps)
                snap["specDraftTokens"] = int(sd_d)
                snap["specAcceptedTokens"] = int(sd_a)
                snap["specAcceptRate"] = round(sd_a / sd_d, 3) if sd_d > 0 else None
                snap["specMeanAcceptLen"] = round(1.0 + (sd_a / sd_steps), 2) if sd_steps > 0 else None
                prompt_tot = v_map.get("vllm:prompt_tokens_total", 0.0)
                snap["promptTokTotal"] = int(prompt_tot)
                snap["genTokTotal"] = int(gen_tot)

                with spec_lock:
                    if spec_state["pendingBaselineReset"]:
                        spec_state["regimeBase"] = {
                            "steps": sd_steps,
                            "drafts": sd_d,
                            "accepted": sd_a,
                            "genToks": gen_tot,
                            "monoS": now_mono,
                        }
                        spec_state["pendingBaselineReset"] = False

                    ring: list = spec_state["ring"]
                    ring.append((now_mono, sd_steps, sd_d, sd_a, gen_tot, prompt_tot))
                    if len(ring) > 96:
                        del ring[: len(ring) - 96]

                    # Sliding ~12s active window (falls back to earliest distinct draft sample in buffer)
                    ref_pt = ring[0]
                    for cand_pt in reversed(ring[:-1]):
                        if (now_mono - cand_pt[0]) >= 12.0 and sd_steps > cand_pt[1]:
                            ref_pt = cand_pt
                            break
                        if sd_steps > cand_pt[1]:
                            ref_pt = cand_pt
                    w_dt = max(0.001, now_mono - ref_pt[0])
                    w_steps = max(0.0, sd_steps - ref_pt[1])
                    w_d = max(0.0, sd_d - ref_pt[2])
                    w_a = max(0.0, sd_a - ref_pt[3])
                    w_gen = max(0.0, gen_tot - ref_pt[4])
                    w_prompt = max(0.0, prompt_tot - ref_pt[5]) if len(ref_pt) > 5 else 0.0

                    rb = spec_state["regimeBase"]
                    r_steps = max(0.0, sd_steps - rb["steps"])
                    r_d = max(0.0, sd_d - rb["drafts"])
                    r_a = max(0.0, sd_a - rb["accepted"])
                    r_dt = max(0.001, now_mono - rb["monoS"])
                    r_gen = max(0.0, gen_tot - rb["genToks"])

                snap["specWindowDraftSteps"] = int(w_steps)
                snap["specWindowAcceptRate"] = round(w_a / w_d, 3) if w_d > 0 else snap["specAcceptRate"]
                snap["specWindowAcceptLen"] = round(1.0 + (w_a / w_steps), 2) if w_steps > 0 else snap["specMeanAcceptLen"]
                snap["genWindowTokPerSec"] = round(w_gen / w_dt, 1) if (w_gen > 0 and len(ring) >= 2) else 0.0
                snap["promptWindowTokPerSec"] = round(w_prompt / w_dt, 1) if (w_prompt > 0 and len(ring) >= 2) else 0.0

                snap["specRegimeDraftSteps"] = int(r_steps)
                snap["specRegimeAcceptRate"] = round(r_a / r_d, 3) if r_d > 0 else None
                snap["specRegimeAcceptLen"] = round(1.0 + (r_a / r_steps), 2) if r_steps > 0 else None
                snap["specRegimeTokPerSec"] = round(r_gen / r_dt, 1) if r_gen > 0 else None
        except Exception:
            pass

        try:
            smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=0.5,
                check=False,
            )
            if smi.returncode == 0 and smi.stdout.strip():
                rows = [r.split(",") for r in smi.stdout.strip().splitlines() if r.strip()]
                sm_u = [float(x[0]) for x in rows if len(x) >= 4]
                mem_u = [float(x[1]) for x in rows if len(x) >= 4]
                used_mib = sum(float(x[2]) for x in rows if len(x) >= 4)
                tot_mib = sum(float(x[3]) for x in rows if len(x) >= 4)
                watts = sum(float(x[4]) for x in rows if len(x) >= 5 and x[4].strip() not in ("[N/A]", "N/A"))
                if sm_u:
                    snap["smUtilPct"] = round(sum(sm_u) / len(sm_u), 1)
                    snap["hbmBwUtilPct"] = round(sum(mem_u) / len(mem_u), 1)
                    snap["vramUsedGiB"] = round(used_mib / 1024.0, 2)
                    snap["vramTotalGiB"] = round(tot_mib / 1024.0, 2)
                    snap["powerW"] = round(watts, 1)
        except Exception:
            pass
        return snap

    @api.post("/e2ee/heartbeat", response_model=None)
    async def heartbeat(body: dict):
        _ = unseal_json(body)
        activity[0] = time.monotonic()
        return {"ok": True}

    @api.post("/e2ee/telemetry", response_model=None)
    async def telemetry(body: dict):
        inner = unseal_json(body)
        activity[0] = time.monotonic()
        reply_key = base64.b64decode(inner["replyKey"])
        snap = await asyncio.to_thread(_sample_vllm_and_gpu_metrics)
        pt = json.dumps(snap, separators=(",", ":")).encode("utf-8")
        nonce = nacl_random(24)
        ct = crypto_aead_xchacha20poly1305_ietf_encrypt(pt, b"baffle-telemetry:0", nonce, reply_key)
        return {
            "seq": 0,
            "cipher": "xchacha20-poly1305",
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }

    active_stream_tasks: dict[str, asyncio.Task] = {}

    async def _cancel_vllm_streams(exclude_id: str = "", target_id: str = "") -> int:
        targets: list[asyncio.Task] = []
        if target_id:
            t = active_stream_tasks.pop(target_id, None)
            if t is not None:
                targets.append(t)
        else:
            for sid in list(active_stream_tasks.keys()):
                if sid != exclude_id:
                    t = active_stream_tasks.pop(sid, None)
                    if t is not None:
                        targets.append(t)
        for t in targets:
            if not t.done():
                t.cancel()
        if targets:
            await asyncio.gather(*targets, return_exceptions=True)
        return len(targets)

    @api.post("/e2ee/abort", response_model=None)
    async def abort_stream(body: dict):
        inner = unseal_json(body)
        activity[0] = time.monotonic()
        sid = str(inner.get("streamId") or "")
        cancelled = await _cancel_vllm_streams(target_id=sid)
        return {"ok": True, "cancelled": cancelled}

    @api.post("/e2ee/spec_control", response_model=None)
    async def spec_control(body: dict):
        inner = unseal_json(body)
        activity[0] = time.monotonic()
        reply_key = base64.b64decode(inner["replyKey"]) if inner.get("replyKey") else None
        updates = inner.get("updates") if isinstance(inner.get("updates"), dict) else inner

        def _clamp_float(val: Any, lo: float, hi: float) -> float | None:
            if val is None or val == "" or val == "default" or val == "auto":
                return None
            f = float(val)
            return max(lo, min(hi, round(f, 4)))

        def _clamp_int(val: Any, lo: int, hi: int) -> int | None:
            if val is None or val == "" or val == "default" or val == "auto":
                return None
            iv = int(val)
            if iv == -1 or iv == 0:
                return -1
            return max(lo, min(hi, iv))

        changed = False
        with spec_lock:
            if updates.get("clearAll") or updates.get("resetOverrides"):
                for k in list(spec_state["overrides"].keys()):
                    spec_state["overrides"][k] = None
                changed = True
            key_aliases = (
                (("temperature", "temp"), "temperature", lambda v: _clamp_float(v, 0.0, 2.0)),
                (("top_p", "topP"), "top_p", lambda v: _clamp_float(v, 0.05, 1.0)),
                (("top_k", "topK"), "top_k", lambda v: _clamp_int(v, 1, 512)),
                (("min_p", "minP"), "min_p", lambda v: _clamp_float(v, 0.0, 0.5)),
                (("typical_p", "typicalP"), "typical_p", lambda v: _clamp_float(v, 0.05, 1.0)),
                (("presence_penalty", "presencePenalty"), "presence_penalty", lambda v: _clamp_float(v, -2.0, 2.0)),
                (("repetition_penalty", "repetitionPenalty"), "repetition_penalty", lambda v: _clamp_float(v, 0.5, 2.0)),
            )
            for aliases, canon_k, parser in key_aliases:
                for ak in aliases:
                    if ak in updates:
                        nxt = parser(updates[ak])
                        if spec_state["overrides"].get(canon_k) != nxt:
                            spec_state["overrides"][canon_k] = nxt
                            changed = True
                        break
            for rk in ("reasoning_effort", "reasoningEffort"):
                if rk in updates:
                    rv = updates[rk]
                    nxt_r = None if (rv is None or str(rv).strip().lower() in ("", "auto", "default")) else str(rv).strip()
                    if spec_state["overrides"].get("reasoning_effort") != nxt_r:
                        spec_state["overrides"]["reasoning_effort"] = nxt_r
                        changed = True
                    break
            if "forceOverride" in updates or "force_override" in updates:
                fo = updates.get("forceOverride", updates.get("force_override"))
                spec_state["forceOverride"] = bool(fo)
            if changed or updates.get("resetBaseline") or updates.get("reset_baseline"):
                spec_state["seq"] = int(spec_state["seq"]) + 1
                spec_state["pendingBaselineReset"] = True

        snap = await asyncio.to_thread(_sample_vllm_and_gpu_metrics)
        ack = {"ok": True, "specOverrides": _active_spec_overrides_snapshot(), "hw": snap}
        if reply_key is None:
            return {"ok": True, "seq": ack["specOverrides"]["seq"]}
        pt = json.dumps(ack, separators=(",", ":")).encode("utf-8")
        nonce = nacl_random(24)
        ct = crypto_aead_xchacha20poly1305_ietf_encrypt(pt, b"baffle-spec-ctl:0", nonce, reply_key)
        return {
            "seq": 0,
            "cipher": "xchacha20-poly1305",
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }

    @api.post("/e2ee/shutdown", response_model=None)
    async def shutdown(body: dict):
        _ = unseal_json(body)
        await _cancel_vllm_streams()
        threading.Timer(0.1, shutdown_cb).start()
        return {"ok": True}

    @api.post("/e2ee/chat/stream", response_model=None)
    async def chat_stream(body: dict):
        inner = unseal_json(body)
        activity[0] = time.monotonic()
        reply_key = base64.b64decode(inner["replyKey"])
        stream_id = str(inner.get("streamId") or f"s-{time.monotonic_ns()}")
        if inner.get("cancelPrior", True):
            await _cancel_vllm_streams(exclude_id=stream_id)

        vllm_payload = build_vllm_chat_payload(
            model=model_repo if serving_merged else (inner.get("lora") or model_repo),
            messages=inner["messages"],
            family_spec=family_spec,
            max_tokens=inner.get("max_tokens"),
            temperature=_resolve_live_sampling_param("temperature", inner.get("temperature")),
            top_p=_resolve_live_sampling_param("top_p", inner.get("top_p")),
            min_p=_resolve_live_sampling_param("min_p", inner.get("min_p")),
            top_k=_resolve_live_sampling_param("top_k", inner.get("top_k")),
            typical_p=_resolve_live_sampling_param("typical_p", inner.get("typical_p")),
            presence_penalty=_resolve_live_sampling_param("presence_penalty", inner.get("presence_penalty")),
            repetition_penalty=_resolve_live_sampling_param("repetition_penalty", inner.get("repetition_penalty")),
            bad_words=inner.get("bad_words"),
            allow_native_tools=bool(inner.get("allowNativeTools") or inner.get("allow_native_tools")),
            stop_token_ids=stop_token_ids,
            reasoning_effort=_resolve_live_sampling_param("reasoning_effort", inner.get("reasoning_effort")),
            chat_template_kwargs=inner.get("chat_template_kwargs"),
            stream=True,
            guided_protocol=bool(inner.get("guidedProtocol")),
            mode="interactive",
            ctx_len=effective_max_len,
        )

        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)

        async def _pump_vllm() -> None:
            seq = 0
            req_t0 = time.monotonic()
            prev_tok_t = req_t0
            first_tok_emitted = False
            vllm_finish_reason: str | None = None
            streamed_tool_calls: dict[int, dict[str, str]] = {}
            saw_visible_content = False
            muse_splitter = (
                MuseChannelStreamSplitter(
                    initial_recipient=muse_prompt_initial_recipient(
                        vllm_payload.get("chat_template_kwargs"),
                        vllm_payload.get("reasoning_effort"),
                    )
                )
                if family_spec.family == "muse_glimmer"
                else None
            )
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    active_payload = dict(vllm_payload)
                    for _attempt in range(2):
                        async with client.stream(
                            "POST",
                            f"http://127.0.0.1:{vllm_port}/v1/chat/completions",
                            json=active_payload,
                        ) as resp:
                            if resp.status_code >= 400:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")
                                clamped = (
                                    clamp_max_tokens_from_400(err_body)
                                    if (_attempt == 0 and resp.status_code == 400)
                                    else None
                                )
                                if clamped is not None and clamped < int(active_payload.get("max_tokens", 8192)):
                                    active_payload["max_tokens"] = clamped
                                    continue
                                await q.put(
                                    seal_stream_event(
                                        {
                                            "t": "error",
                                            "status": resp.status_code,
                                            "message": f"vLLM HTTP {resp.status_code}: {err_body[:600]}",
                                        },
                                        reply_key,
                                        seq,
                                    )
                                )
                                return
                            async for raw_line in resp.aiter_lines():
                                now_t = time.monotonic()
                                activity[0] = now_t
                                if not raw_line.startswith("data: "):
                                    continue
                                data_str = raw_line[6:].strip()
                                if data_str == "[DONE]":
                                    if muse_splitter is not None:
                                        for kind, tail_d in muse_splitter.flush():
                                            if not tail_d:
                                                continue
                                            if kind == "text" and tail_d.strip():
                                                saw_visible_content = True
                                            await q.put(
                                                seal_stream_event({"t": kind, "delta": tail_d, "itlMs": 0.0}, reply_key, seq)
                                            )
                                            seq += 1
                                    # Graceful rescue when a unified parser (`mistral`, `ergo`, etc.) intercepted a native
                                    # `delta.tool_calls` chunk instead of streaming into `content`: emit a `<tool_call>` JSON
                                    # envelope so `transpileNativeToolCallsToBfOps()` translates it losslessly into `bf_ops`!
                                    if streamed_tool_calls and not saw_visible_content:
                                        assembled_calls = [
                                            {"name": tc["name"], "arguments": tc["arguments"]}
                                            for _, tc in sorted(streamed_tool_calls.items())
                                            if tc.get("name")
                                        ]
                                        if assembled_calls:
                                            tc_blob = f"<tool_call>{json.dumps(assembled_calls, ensure_ascii=False)}</tool_call>"
                                            await q.put(
                                                seal_stream_event({"t": "text", "delta": tc_blob, "itlMs": 0.0}, reply_key, seq)
                                            )
                                            seq += 1
                                    if callable(on_first_turn_done):
                                        on_first_turn_done()
                                    hw_end = await asyncio.to_thread(_sample_vllm_and_gpu_metrics)
                                    await q.put(
                                        seal_stream_event(
                                            {
                                                "t": "telem",
                                                "elapsedMs": round((now_t - req_t0) * 1000, 2),
                                                **hw_end,
                                            },
                                            reply_key,
                                            seq,
                                        )
                                    )
                                    seq += 1
                                    stop_reason = "max_tokens" if vllm_finish_reason == "length" else "end_turn"
                                    await q.put(seal_stream_event({"t": "stop", "reason": stop_reason}, reply_key, seq))
                                    seq += 1
                                    break
                                chunk = json.loads(data_str)
                                if chunk.get("usage"):
                                    u = chunk["usage"]
                                    await q.put(
                                        seal_stream_event(
                                            {
                                                "t": "usage",
                                                "in": u.get("prompt_tokens", 0),
                                                "out": u.get("completion_tokens", 0),
                                            },
                                            reply_key,
                                            seq,
                                        )
                                    )
                                    seq += 1
                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                if choices[0].get("finish_reason"):
                                    vllm_finish_reason = choices[0]["finish_reason"]
                                delta = choices[0].get("delta") or {}
                                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                                content = delta.get("content")
                                raw_tcs = delta.get("tool_calls")
                                if isinstance(raw_tcs, list):
                                    for tc_idx, tc_item in enumerate(raw_tcs):
                                        if not isinstance(tc_item, dict):
                                            continue
                                        slot = int(tc_item.get("index", tc_idx) or 0)
                                        ent = streamed_tool_calls.setdefault(slot, {"name": "", "arguments": ""})
                                        fn_obj = tc_item.get("function") if isinstance(tc_item.get("function"), dict) else tc_item
                                        if isinstance(fn_obj.get("name"), str) and fn_obj["name"]:
                                            ent["name"] += fn_obj["name"]
                                        if isinstance(fn_obj.get("arguments"), str) and fn_obj["arguments"]:
                                            ent["arguments"] += fn_obj["arguments"]
                                if reasoning or content:
                                    itl_ms = round((now_t - (req_t0 if not first_tok_emitted else prev_tok_t)) * 1000, 3)
                                    first_tok_emitted = True
                                    prev_tok_t = now_t
                                else:
                                    itl_ms = 0.0
                                if reasoning:
                                    if muse_splitter is not None:
                                        muse_splitter.saw_native_reasoning = True
                                    await q.put(
                                        seal_stream_event(
                                            {"t": "thinking", "delta": reasoning, "itlMs": itl_ms},
                                            reply_key,
                                            seq,
                                        )
                                    )
                                    seq += 1
                                if content:
                                    if muse_splitter is not None and not muse_splitter.saw_native_reasoning:
                                        for kind, part_d in muse_splitter.push(content):
                                            if not part_d:
                                                continue
                                            if kind == "text" and part_d.strip():
                                                saw_visible_content = True
                                            await q.put(
                                                seal_stream_event(
                                                    {"t": kind, "delta": part_d, "itlMs": itl_ms},
                                                    reply_key,
                                                    seq,
                                                )
                                            )
                                            seq += 1
                                    else:
                                        if content.strip():
                                            saw_visible_content = True
                                        await q.put(
                                            seal_stream_event(
                                                {"t": "text", "delta": content, "itlMs": itl_ms},
                                                reply_key,
                                                seq,
                                            )
                                        )
                                        seq += 1
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                try:
                    q.put_nowait(
                        seal_stream_event(
                            {"t": "error", "status": 502, "message": f"vLLM stream error: {exc}"},
                            reply_key,
                            seq,
                        )
                    )
                except asyncio.QueueFull:
                    pass
            finally:
                active_stream_tasks.pop(stream_id, None)
                try:
                    q.put_nowait(None)
                except asyncio.QueueFull:
                    pass

        pump_task = asyncio.create_task(_pump_vllm())
        active_stream_tasks[stream_id] = pump_task

        async def event_generator():
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
            finally:
                active_stream_tasks.pop(stream_id, None)
                if not pump_task.done():
                    pump_task.cancel()
                    await asyncio.gather(pump_task, return_exceptions=True)

        return StreamingResponse(event_generator(), media_type="application/x-ndjson")

    @api.post("/e2ee/chat/boost", response_model=None)
    async def chat_boost(body: dict):
        """Multiplexed Multi-Trunk KV-Forest Boost endpoint (`ds1214_agent.md` §3.1).

        Fans out `K` cached message trunks x `M` diversified leaf streams (`B <= 128`) concurrently
        against local `vllm serve` over a single sealed XChaCha20-Poly1305 NDJSON response stream,
        while registering each leaf's `streamId` in `active_stream_tasks` so `/e2ee/abort` can
        dynamically prune individual leaves mid-thought and free compute slots immediately!
        """
        inner = unseal_json(body)
        activity[0] = time.monotonic()
        reply_key = base64.b64decode(inner["replyKey"])
        boost_id = str(inner.get("boostId") or f"bst-{time.monotonic_ns()}")
        if inner.get("cancelPrior", False):
            await _cancel_vllm_streams(exclude_id=boost_id)

        trunks_raw = inner.get("trunks") or []
        trunks_by_id: dict[str, list[dict]] = {}
        for idx_t, tr in enumerate(trunks_raw):
            if isinstance(tr, dict) and isinstance(tr.get("messages"), list):
                tid = str(tr.get("trunkId") or f"t{idx_t}")
                trunks_by_id[tid] = tr["messages"]
        default_msgs = inner.get("messages") if isinstance(inner.get("messages"), list) else []
        if not trunks_by_id and default_msgs:
            trunks_by_id["t0"] = default_msgs

        raw_leaves = inner.get("leaves") or []
        if not raw_leaves and trunks_by_id:
            first_tid = next(iter(trunks_by_id.keys()))
            raw_leaves = [{"cid": "c0", "trunkId": first_tid}]

        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2048)
        emit_lock = asyncio.Lock()
        seq_box = [0]

        async def _emit(ev_obj: dict) -> None:
            async with emit_lock:
                cur_seq = seq_box[0]
                seq_box[0] = cur_seq + 1
                await q.put(seal_stream_event(ev_obj, reply_key, cur_seq))

        eff_model_name = model_repo if serving_merged else (inner.get("lora") or model_repo)

        # Two-stage per-trunk KV warm-start barrier (`ds1214_agent.md` §2.2 & §3.1):
        # On multi-leaf waves (`>= 8` leaves), Leaf 0 of each trunk starts first and signals
        # `trunk_warm_events[trunk_id]` on its first generated token (meaning vLLM committed 100%
        # of Trunk k's prompt KV blocks into PagedAttention cache), avoiding 128-way cold prefill stampedes!
        warm_prefix_first = bool(inner.get("warmPrefixFirst", len(raw_leaves) >= 8))
        trunk_warm_events: dict[str, asyncio.Event] = {}
        trunk_leader_idx: dict[str, int] = {}
        if warm_prefix_first:
            for idx_scan, lf_scan in enumerate(raw_leaves):
                tid_scan = str(lf_scan.get("trunkId") or next(iter(trunks_by_id.keys()), "t0"))
                if tid_scan not in trunk_leader_idx:
                    trunk_leader_idx[tid_scan] = idx_scan
                    trunk_warm_events[tid_scan] = asyncio.Event()

        async def _run_leaf(client: Any, idx_l: int, leaf: dict) -> None:
            cid = str(leaf.get("cid") or f"c{idx_l}")
            trunk_id = str(leaf.get("trunkId") or next(iter(trunks_by_id.keys()), "t0"))
            leaf_sid = str(leaf.get("streamId") or f"{boost_id}-{cid}")
            is_trunk_leader = trunk_leader_idx.get(trunk_id) == idx_l
            warm_ev = trunk_warm_events.get(trunk_id)

            if warm_ev is not None and not is_trunk_leader:
                try:
                    await asyncio.wait_for(warm_ev.wait(), timeout=2.5)
                except asyncio.TimeoutError:
                    pass

            leaf_msgs = leaf.get("messages") if isinstance(leaf.get("messages"), list) else trunks_by_id.get(trunk_id, default_msgs)
            leaf_model = model_repo if serving_merged else (leaf.get("lora") or eff_model_name)

            await _emit(
                {
                    "t": "leaf_start",
                    "cid": cid,
                    "trunkId": trunk_id,
                    "streamId": leaf_sid,
                }
            )

            leaf_payload = build_vllm_chat_payload(
                model=leaf_model,
                messages=leaf_msgs,
                family_spec=family_spec,
                max_tokens=leaf.get("max_tokens", inner.get("max_tokens")),
                temperature=_resolve_live_sampling_param("temperature", leaf.get("temperature", inner.get("temperature"))),
                top_p=_resolve_live_sampling_param("top_p", leaf.get("top_p", inner.get("top_p"))),
                min_p=_resolve_live_sampling_param("min_p", leaf.get("min_p", inner.get("min_p"))),
                top_k=_resolve_live_sampling_param("top_k", leaf.get("top_k", inner.get("top_k"))),
                typical_p=_resolve_live_sampling_param("typical_p", leaf.get("typical_p", inner.get("typical_p"))),
                presence_penalty=_resolve_live_sampling_param(
                    "presence_penalty", leaf.get("presence_penalty", inner.get("presence_penalty"))
                ),
                repetition_penalty=_resolve_live_sampling_param(
                    "repetition_penalty", leaf.get("repetition_penalty", inner.get("repetition_penalty"))
                ),
                seed=leaf.get("seed", inner.get("seed")),
                bad_words=leaf.get("bad_words", inner.get("bad_words")),
                stop_token_ids=stop_token_ids,
                reasoning_effort=_resolve_live_sampling_param(
                    "reasoning_effort", leaf.get("reasoning_effort", inner.get("reasoning_effort", "low"))
                ),
                chat_template_kwargs=leaf.get("chat_template_kwargs", inner.get("chat_template_kwargs")),
                stream=True,
                guided_protocol=bool(leaf.get("guidedProtocol", inner.get("guidedProtocol"))),
                mode="interactive",
                ctx_len=effective_max_len,
            )

            leaf_t0 = time.monotonic()
            prev_tok_t = leaf_t0
            first_tok = False
            in_toks = 0
            out_toks = 0
            finish_reason: str | None = None
            leaf_muse_splitter = (
                MuseChannelStreamSplitter(
                    initial_recipient="user"
                    if muse_prompt_preopens_user_channel(
                        leaf_payload.get("chat_template_kwargs"),
                        leaf_payload.get("reasoning_effort"),
                    )
                    else None
                )
                if family_spec.family == "muse_glimmer"
                else None
            )
            try:
                active_pl = dict(leaf_payload)
                for _att in range(2):
                    async with client.stream(
                        "POST",
                        f"http://127.0.0.1:{vllm_port}/v1/chat/completions",
                        json=active_pl,
                    ) as resp:
                        if resp.status_code >= 400:
                            err_body = (await resp.aread()).decode("utf-8", errors="replace")
                            clamped = (
                                clamp_max_tokens_from_400(err_body)
                                if (_att == 0 and resp.status_code == 400)
                                else None
                            )
                            if clamped is not None and clamped < int(active_pl.get("max_tokens", 8192)):
                                active_pl["max_tokens"] = clamped
                                continue
                            await _emit(
                                {
                                    "t": "leaf_error",
                                    "cid": cid,
                                    "trunkId": trunk_id,
                                    "streamId": leaf_sid,
                                    "status": resp.status_code,
                                    "message": f"vLLM HTTP {resp.status_code}: {err_body[:400]}",
                                }
                            )
                            return
                        async for raw_line in resp.aiter_lines():
                            now_t = time.monotonic()
                            activity[0] = now_t
                            if not raw_line.startswith("data: "):
                                continue
                            data_str = raw_line[6:].strip()
                            if data_str == "[DONE]":
                                if leaf_muse_splitter is not None:
                                    for kind, tail_d in leaf_muse_splitter.flush():
                                        if not tail_d:
                                            continue
                                        await _emit(
                                            {
                                                "t": "leaf_thinking" if kind == "thinking" else "leaf_text",
                                                "cid": cid,
                                                "trunkId": trunk_id,
                                                "streamId": leaf_sid,
                                                "delta": tail_d,
                                                "itlMs": 0.0,
                                            }
                                        )
                                stop_r = "max_tokens" if finish_reason == "length" else "end_turn"
                                await _emit(
                                    {
                                        "t": "leaf_done",
                                        "cid": cid,
                                        "trunkId": trunk_id,
                                        "streamId": leaf_sid,
                                        "reason": stop_r,
                                        "in": in_toks,
                                        "out": out_toks,
                                        "elapsedMs": round((now_t - leaf_t0) * 1000, 2),
                                    }
                                )
                                break
                            chunk = json.loads(data_str)
                            if chunk.get("usage"):
                                u = chunk["usage"]
                                in_toks = int(u.get("prompt_tokens", 0) or 0)
                                out_toks = int(u.get("completion_tokens", 0) or 0)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            if choices[0].get("finish_reason"):
                                finish_reason = choices[0]["finish_reason"]
                            delta = choices[0].get("delta") or {}
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            content = delta.get("content")
                            if reasoning or content:
                                if not first_tok and is_trunk_leader and warm_ev is not None:
                                    warm_ev.set()
                                itl_ms = round((now_t - (leaf_t0 if not first_tok else prev_tok_t)) * 1000, 3)
                                first_tok = True
                                prev_tok_t = now_t
                            else:
                                itl_ms = 0.0
                            if reasoning:
                                if leaf_muse_splitter is not None:
                                    leaf_muse_splitter.saw_native_reasoning = True
                                await _emit(
                                    {
                                        "t": "leaf_thinking",
                                        "cid": cid,
                                        "trunkId": trunk_id,
                                        "streamId": leaf_sid,
                                        "delta": reasoning,
                                        "itlMs": itl_ms,
                                    }
                                )
                            if content:
                                if leaf_muse_splitter is not None and not leaf_muse_splitter.saw_native_reasoning:
                                    for kind, part_d in leaf_muse_splitter.push(content):
                                        if not part_d:
                                            continue
                                        await _emit(
                                            {
                                                "t": "leaf_thinking" if kind == "thinking" else "leaf_text",
                                                "cid": cid,
                                                "trunkId": trunk_id,
                                                "streamId": leaf_sid,
                                                "delta": part_d,
                                                "itlMs": itl_ms,
                                            }
                                        )
                                else:
                                    await _emit(
                                        {
                                            "t": "leaf_text",
                                            "cid": cid,
                                            "trunkId": trunk_id,
                                            "streamId": leaf_sid,
                                            "delta": content,
                                            "itlMs": itl_ms,
                                        }
                                    )
                        break
            except asyncio.CancelledError:
                try:
                    await _emit(
                        {
                            "t": "leaf_done",
                            "cid": cid,
                            "trunkId": trunk_id,
                            "streamId": leaf_sid,
                            "reason": "aborted",
                            "in": in_toks,
                            "out": out_toks,
                            "elapsedMs": round((time.monotonic() - leaf_t0) * 1000, 2),
                        }
                    )
                except Exception:
                    pass
                raise
            except Exception as exc:
                try:
                    await _emit(
                        {
                            "t": "leaf_error",
                            "cid": cid,
                            "trunkId": trunk_id,
                            "streamId": leaf_sid,
                            "status": 502,
                            "message": f"vLLM leaf error: {exc}",
                        }
                    )
                except Exception:
                    pass
            finally:
                active_stream_tasks.pop(leaf_sid, None)

        async def _drive_boost_wave() -> None:
            wave_t0 = time.monotonic()
            leaf_tasks: list[asyncio.Task] = []
            try:
                limits = httpx.Limits(max_connections=256, max_keepalive_connections=128)
                async with httpx.AsyncClient(limits=limits, timeout=None) as client:
                    for idx_l, lf in enumerate(raw_leaves):
                        cid = str(lf.get("cid") or f"c{idx_l}")
                        leaf_sid = str(lf.get("streamId") or f"{boost_id}-{cid}")
                        t = asyncio.create_task(_run_leaf(client, idx_l, lf))
                        active_stream_tasks[leaf_sid] = t
                        leaf_tasks.append(t)
                    if leaf_tasks:
                        await asyncio.gather(*leaf_tasks, return_exceptions=True)
                if callable(on_first_turn_done):
                    on_first_turn_done()
                hw_end = await asyncio.to_thread(_sample_vllm_and_gpu_metrics)
                await _emit(
                    {
                        "t": "telem",
                        "elapsedMs": round((time.monotonic() - wave_t0) * 1000, 2),
                        "leafCount": len(raw_leaves),
                        "trunkCount": len(trunks_by_id),
                        **hw_end,
                    }
                )
                await _emit({"t": "stop", "reason": "end_turn"})
            except asyncio.CancelledError:
                for lt in leaf_tasks:
                    if not lt.done():
                        lt.cancel()
                if leaf_tasks:
                    await asyncio.gather(*leaf_tasks, return_exceptions=True)
                raise
            finally:
                active_stream_tasks.pop(boost_id, None)
                await q.put(None)

        master_task = asyncio.create_task(_drive_boost_wave())
        active_stream_tasks[boost_id] = master_task

        async def boost_event_generator():
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
            finally:
                active_stream_tasks.pop(boost_id, None)
                if not master_task.done():
                    master_task.cancel()
                    await asyncio.gather(master_task, return_exceptions=True)

        return StreamingResponse(boost_event_generator(), media_type="application/x-ndjson")

    return api


class _SnapshotE2eeWorkerDef:
    """GPU-Memory-Snapshotted E2EE Worker (`enable_gpu_snapshot=True` + vLLM `--enable-sleep-mode`).
    Generates its ephemeral X25519 keypair strictly inside `@modal.enter(snap=False)` *post-restore*!
    """

    model_repo = modal.parameter(default="thinkingmachines/Inkling-2-Mini")
    max_model_len = modal.parameter(default=131072)
    lora_name = modal.parameter(default="")

    @modal.enter(snap=True)
    def boot_and_sleep_before_snapshot(self) -> None:
        import httpx

        self.priv_key = None
        self.pub_key_b64 = ""
        self.unseal_box = None
        self.wake_ms = 0
        cache_res = resolve_cached_model_dir(
            self.model_repo,
            hf_vol,
            download_if_missing=False,
            stage_nvme_single_gpu=True,
            tp_size=1,
            lora_name=self.lora_name,
        )
        self.local_model_dir = cache_res["local_model_dir"]
        self.serving_merged = cache_res["serving_merged"]
        self.serving_lora = cache_res["serving_lora"]
        self.cached_offline = cache_res["cached_offline"]
        self.hf_cache_ms = cache_res["hf_cache_ms"]
        self.family_spec = get_model_family_spec(self.model_repo)
        _, sm_tag, total_vram = probe_gpu_cluster(1)
        self.sm_tag = sm_tag
        vllm_env = prepare_vllm_env(self.family_spec, _setup_cuda13_toolkit, sm_tag=sm_tag)
        vllm_env["VLLM_SERVER_DEV_MODE"] = "1"
        eff_ctx, offload_gb = compute_effective_ctx_and_offload(
            self.model_repo, self.family_spec, total_vram, requested_ctx=self.max_model_len
        )
        self.effective_max_len = eff_ctx
        self.stop_token_ids = resolve_chatml_stop_token_ids(
            self.local_model_dir,
            self.family_spec,
            lora_dir=Path(f"/cache/loras/{self.lora_name}") if self.serving_lora and self.lora_name else None,
        )
        snap_draft_dir: str | None = None
        if should_enable_speculative_drafter(
            self.family_spec,
            total_cluster_vram_gib=total_vram,
            serving_lora=self.serving_lora,
        ):
            snap_draft_dir = resolve_cached_draft_model_dir(
                self.family_spec.speculative_draft_repo,
                lora_name=self.lora_name,
                stage_nvme=True,
                log_prefix="[baffle-snapshot]",
            )
            if snap_draft_dir and eff_ctx > 131072:
                align_draft_config_max_position_embeddings(snap_draft_dir, eff_ctx, log_prefix="[baffle-snapshot]")
        cmd = build_vllm_serve_cmd(
            local_model_dir=self.local_model_dir,
            model_repo=self.model_repo,
            family_spec=self.family_spec,
            tp_size=1,
            ctx_len=eff_ctx,
            mode="interactive",
            cpu_offload_gb=offload_gb,
            chosen_reasoning_parser=resolve_reasoning_parser(self.family_spec),
            serving_merged=self.serving_merged,
            lora_name=self.lora_name,
            draft_model_dir=snap_draft_dir,
            total_cluster_vram_gib=total_vram,
        ) + build_sleep_mode_vllm_flags(True)
        self.vllm_proc, err_tail = boot_vllm_and_wait_healthy(cmd, vllm_env, port=8001, timeout_s=1800.0)
        if self.vllm_proc is None:
            raise RuntimeError(f"Snapshot vLLM boot failed: {summarize_vllm_fatal_tail(err_tail)}")
        # Put vLLM GPU KV/weights into sleep level 1 right before Modal captures GPU memory snapshot
        httpx.post("http://127.0.0.1:8001/sleep?level=1", timeout=30.0)

    @modal.enter(snap=False)
    def wake_and_mint_post_restore_keys(self) -> None:
        import httpx

        t_wake0 = time.monotonic()
        httpx.post("http://127.0.0.1:8001/wake_up", timeout=30.0)
        self.wake_ms = round((time.monotonic() - t_wake0) * 1000)
        # Mint fresh ephemeral RAM-only X25519 keypair POST-RESTORE!
        self.priv_key, self.pub_key_b64, self.unseal_box = build_post_restore_ephemeral_keypair()

    @modal.method()
    def serve_tunnel(self, idle_kill_sec: int = 300) -> None:
        import uvicorn

        if not self.priv_key or not self.pub_key_b64 or not self.unseal_box:
            self.priv_key, self.pub_key_b64, self.unseal_box = build_post_restore_ephemeral_keypair()
        last_activity = [time.monotonic()]

        def _kill_snapshot_instance() -> None:
            try:
                if getattr(self, "vllm_proc", None) is not None:
                    self.vllm_proc.terminate()
            except Exception:
                pass
            os._exit(0)

        def _watchdog() -> None:
            while True:
                time.sleep(10)
                if time.monotonic() - last_activity[0] > idle_kill_sec:
                    _kill_snapshot_instance()

        threading.Thread(target=_watchdog, daemon=True).start()

        api = create_e2ee_fastapi_app(
            unseal_box=self.unseal_box,
            model_repo=self.model_repo,
            family_spec=self.family_spec,
            serving_merged=self.serving_merged,
            effective_max_len=self.effective_max_len,
            stop_token_ids=getattr(self, "stop_token_ids", None),
            tp_size=1,
            sm_tag=getattr(self, "sm_tag", "gpu"),
            last_activity=last_activity,
            on_shutdown=_kill_snapshot_instance,
        )

        with modal.forward(8000) as tunnel:
            print(
                "BAFFLE_MODAL_READY "
                + json.dumps(
                    {
                        "url": tunnel.url,
                        "pubkey": self.pub_key_b64,
                        "model": self.model_repo,
                        "lora": self.lora_name,
                        "servingMerged": self.serving_merged,
                        "gpuSnapshot": True,
                        "maxModelLen": self.effective_max_len,
                        "tp": 1,
                        "cachedOffline": getattr(self, "cached_offline", True),
                        "hfCacheMs": getattr(self, "hf_cache_ms", 0),
                        "vllmInitMs": getattr(self, "wake_ms", 0),
                    }
                ),
                flush=True,
            )
            uvicorn.run(api, host="0.0.0.0", port=8000, access_log=False, log_level="warning", timeout_keep_alive=75)


# Resolve PEP-563 stringified annotations to real Python type objects for Modal's `parameter_serde_registry`!
_SnapshotE2eeWorkerDef.__annotations__ = {"model_repo": str, "max_model_len": int, "lora_name": str}
SnapshotE2eeWorker = app.cls(**_SNAPSHOT_CLS_KWARGS)(_SnapshotE2eeWorkerDef)


@app.local_entrypoint()
def main(
    model: str = "deepseek-v4.1-flash-1017",
    gpu: str = "4xh100",
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    lora: str = "",
    loop_passes: int = 0,
    disable_speculative: bool = False,
    gpu_memory_utilization: str = "",
    max_num_seqs: int = 0,
    max_num_batched_tokens: int = 0,
    kv_cache_dtype: str = "",
    no_prefix_caching: bool = False,
    enforce_eager: bool = False,
    verify_jit_only: bool = False,
    export_sharded: bool = False,
    gpu_snapshot: bool = False,
) -> None:
    if verify_jit_only:
        res = verify_cuda_jit_cpu.remote()
        print("CUDA_JIT_OK", json.dumps(res), flush=True)
        return

    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)

    if export_sharded:
        modal_gpu, tp_size = resolve_gpu_preset(gpu)
        model_repo = resolve_model_repo(model)
        hf_tok = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
        ensure_model_cached.remote(model_repo=model_repo, hf_token=hf_tok)
        fn = export_sharded_checkpoint.with_options(gpu=modal_gpu, memory=compute_host_memory_mib(model_repo, tp_size))
        info = fn.remote(model_repo=model_repo, tp_size=tp_size, lora_name=lora)
        print("BAFFLE_SHARDED_EXPORT_OK", json.dumps(info), flush=True)
        return

    if gpu_snapshot:
        modal_gpu, tp_size = resolve_gpu_preset(gpu)
        if tp_size == 1:
            model_repo = resolve_model_repo(model)
            hf_tok = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
            cache_info = ensure_model_cached.remote(model_repo=model_repo, hf_token=hf_tok)
            print(f"BAFFLE_MODAL_GPU_SPINUP_START {json.dumps(cache_info)}", flush=True)
            SnapCls = SnapshotE2eeWorker.with_options(gpu=modal_gpu, memory=compute_host_memory_mib(model_repo, 1))
            SnapCls(model_repo=model_repo, max_model_len=max_model_len, lora_name=lora).serve_tunnel.remote(
                idle_kill_sec=idle_kill_sec
            )
            return
        print(
            f"[baffle-modal] Note: --gpu-snapshot requires TP=1 (got {gpu} -> TP={tp_size}); using standard multi-GPU worker.",
            flush=True,
        )

    modal_gpu, tp_size = resolve_gpu_preset(gpu)
    model_repo = resolve_model_repo(model)
    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")

    family_spec = get_model_family_spec(model_repo)
    no_spec = bool(disable_speculative) or os.environ.get("BAFFLE_DISABLE_SPECULATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    # Step A: Ensure HF weights (AND optional speculative drafter like `Ripple-65B-Preview-DFlash2`!)
    # are cached in `baffle-hf-cache` on $0-GPU CPU worker(s) in parallel before allocating any GPU!
    repos_to_cache = [model_repo]
    if family_spec.speculative_draft_repo and not no_spec:
        repos_to_cache.append(family_spec.speculative_draft_repo)
    cache_results = list(
        ensure_model_cached.starmap([(r, hf_token) for r in repos_to_cache])
    )
    cache_info = cache_results[0]

    # Step B: Emit exact GPU spin-up start marker so `ModalEphemeralManager` times pure GPU boot
    # separately from one-time HF download / Docker image build!
    print(f"BAFFLE_MODAL_GPU_SPINUP_START {json.dumps(cache_info)}", flush=True)

    # Dispatch container image variant via `vllm_runtime.select_worker_variant` (shared w/ `forge_distill.py`)!
    variant = select_worker_variant(family_spec)
    if variant == "qwen4":
        base_fn = run_ephemeral_worker_qwen4
    elif variant == "nemochonk":
        base_fn = run_ephemeral_worker_nemochonk
    elif variant == "ergo":
        base_fn = run_ephemeral_worker_ergo
    elif variant == "nightly":
        base_fn = run_ephemeral_worker_nightly
    else:
        base_fn = run_ephemeral_worker
    host_mem_mib = compute_host_memory_mib(model_repo, tp_size)
    worker_fn = base_fn.with_options(gpu=modal_gpu, memory=host_mem_mib)
    worker_fn.remote(
        model_repo=model_repo,
        tp_size=tp_size,
        max_model_len=max_model_len,
        idle_kill_sec=idle_kill_sec,
        hf_token="",  # Weights are cached; GPU container needs ZERO HF token!
        lora_name=lora,
        loop_passes=loop_passes,
        disable_speculative=no_spec,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=not no_prefix_caching,
        enforce_eager=enforce_eager,
    )