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
    "2xh100": ("H100:2", 2),
    "2xh200": ("H200:2", 2),
    "2xb200": ("B200:2", 2),
    "1xh100": ("H100", 1),
    "1xh200": ("H200", 1),
    "1xb200": ("B200", 1),
    "h100": ("H100", 1),
    "h200": ("H200", 1),
    "b200": ("B200", 1),
    "8xh100": ("H100:8", 8),
    "8xh200": ("H200:8", 8),
    "8xb200": ("B200:8", 8),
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
        _, count_s = gpu_arg.split(":", 1)
        return gpu_arg, max(1, int(count_s))
    return gpu_arg, 1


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
) -> None:
    import httpx
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse
    from huggingface_hub import snapshot_download
    from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_encrypt
    from nacl.public import PrivateKey, SealedBox
    from nacl.utils import random as nacl_random

    # 1. Reload persistent Modal Volume & lock GPU container 100% OFFLINE (`HF_HUB_OFFLINE=1`)!
    t_cache0 = time.monotonic()
    hf_vol.reload()
    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")

    if marker.exists():
        cached_offline = True
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        local_model_dir = marker.read_text(encoding="utf-8").strip()
        print(f"[baffle-modal] GPU mounted Volume '{CACHE_VOL_NAME}' -> HF_HUB_OFFLINE=1", flush=True)
    else:
        cached_offline = False
        local_model_dir = snapshot_download(
            repo_id=model_repo,
            token=hf_token or None,
            cache_dir="/cache/hf/hub",
            max_workers=16,
        )
        hf_token = ""
        os.environ.pop("HF_TOKEN", None)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(local_model_dir, encoding="utf-8")
        hf_vol.commit()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    hf_cache_ms = round((time.monotonic() - t_cache0) * 1000)

    # 2. Configure the genuine, unflattened CUDA 13.0 toolkit root (`/usr/local/cuda-13.0`) from
    #    `site-packages/nvidia/*` when running on `debian_slim` pip wheels (skipped if official
    #    `vllm/vllm-openai:nightly` image already provides `/usr/local/cuda/bin/nvcc`!).
    t_vllm0 = time.monotonic()
    if Path("/usr/local/cuda/bin/nvcc").is_file():
        cuda_home, lib_dirs, bin_dirs = Path("/usr/local/cuda"), [], []
    else:
        cuda_home, lib_dirs, bin_dirs = _setup_cuda13_toolkit()

    # Resolve fine-tuned merged checkpoint (`/cache/merged/<lora_name>`) BEFORE local NVMe staging
    # so single-GPU Blackwell containers stage the active 18.6 GiB NVFP4+MXFP8 merged model directly to `/tmp/model_nvme`!
    merged_dir = Path(f"/cache/merged/{lora_name}") if lora_name else None
    lora_peft_dir = Path(f"/cache/loras/{lora_name}") if lora_name else None
    serving_merged = bool(merged_dir and merged_dir.is_dir())
    serving_lora = bool(not serving_merged and lora_peft_dir and lora_peft_dir.is_dir())
    if serving_merged:
        local_model_dir = str(merged_dir)
        print(f"[baffle-modal] Resolved merged fine-tuned checkpoint: {merged_dir}", flush=True)
    elif lora_name and not serving_lora:
        print(f"[baffle-modal] Note: checkpoint '{lora_name}' not found on Volume; serving base '{model_repo}'.", flush=True)
        lora_name = ""

    # Stage single-GPU (~20 GB) checkpoints to container-local NVMe (`/tmp/model_nvme`) for 10x faster mmap + DSpark load!
    if tp_size == 1 and (cached_offline or serving_merged) and Path(local_model_dir).is_dir():
        nvme_model_dir = Path("/tmp/model_nvme")
        if not nvme_model_dir.exists():
            t_nv0 = time.monotonic()
            nvme_model_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-Lr", f"{local_model_dir}/.", str(nvme_model_dir)], check=False)
            print(f"[baffle-modal] Staged model to local NVMe in {time.monotonic() - t_nv0:.1f}s", flush=True)
        local_model_dir = str(nvme_model_dir)

    # Inspect GPU VRAM + SM arch BEFORE spawning vLLM (in a subprocess so parent process keeps 0 CUDA context!)
    vram_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; p=torch.cuda.get_device_properties(0); print(f'{p.total_memory // (1024**3)},sm{p.major}{p.minor}')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    probe_parts = (vram_probe.stdout.strip() or "80,sm90").split(",") if vram_probe.returncode == 0 else ["80", "sm90"]
    per_gpu_gib = int(probe_parts[0] or "80")
    sm_tag = probe_parts[1] if len(probe_parts) > 1 else "sm90"
    total_cluster_vram_gib = per_gpu_gib * tp_size

    # Restore SM-arch + CUDA-version partitioned JIT cache (`/cache/jit_cu132_sm120.tar` etc.) into fast local NVMe!
    family_spec = get_model_family_spec(model_repo)
    is_inkling_model = "inkling" in model_repo.lower() or "varloop" in model_repo.lower()
    use_ergo_image = getattr(family_spec, "use_ergo_image", False)
    cuda_tag = "cu132" if family_spec.use_nightly_vllm else "cu130"
    jit_tar = Path(f"/cache/jit_{cuda_tag}_{sm_tag}.tar")
    legacy_jit_tar = Path("/cache/jit_caches_cu132.tar" if family_spec.use_nightly_vllm else "/cache/jit_caches.tar")
    jit_dirs = ["/root/.humming", "/root/.cache/vllm", "/root/.cache/flashinfer", "/root/.tilelang", "/root/.triton"]
    # The official Ergo image pins its own CUDA/FlashInfer build. Our cached JIT bundles were produced
    # against cu130/cu132 wheels, so restoring them here would risk loading kernels compiled against a
    # mismatched runtime. Cold-compile instead — slower first boot, but correct.
    src_tar = None if use_ergo_image else (jit_tar if jit_tar.is_file() else (legacy_jit_tar if legacy_jit_tar.is_file() else None))
    if src_tar:
        print(f"[baffle-modal] Extracting warm JIT kernel bundle ({src_tar}) -> local NVMe...", flush=True)
        subprocess.run(["tar", "-xf", str(src_tar), "-C", "/"], stderr=subprocess.DEVNULL, check=False)

    vllm_env = dict(os.environ)
    # Remove `expandable_segments:True` — its 20 MiB virtual page granularity causes allocator map OOM near 95% VRAM!
    vllm_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if lib_dirs:
        prev_ld = vllm_env.get("LD_LIBRARY_PATH", "")
        vllm_env["LD_LIBRARY_PATH"] = ":".join([str(cuda_home / "lib64"), *lib_dirs, *([prev_ld] if prev_ld else [])])
    if bin_dirs:
        prev_path = vllm_env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        vllm_env["PATH"] = ":".join([str(cuda_home / "bin"), *bin_dirs, prev_path])
        vllm_env["CUDA_HOME"] = str(cuda_home)
        vllm_env["CUDA_PATH"] = str(cuda_home)

    # IMPORTANT: In vLLM V1 (`0.34.1+`), `ReasoningParserManager.reasoning_parsers` uses lazy plugin registration
    # so `getattr(ReasoningParserManager, "reasoning_parsers", {})` is empty before engine boot! Always honor
    # `family_spec.direct_reasoning_parser` (`"qwen3"`, `"inkling"`) directly so `--reasoning-parser qwen3` is NEVER skipped!
    chosen_reasoning_parser = family_spec.direct_reasoning_parser
    if not chosen_reasoning_parser and family_spec.reasoning_parser_candidates:
        try:
            from vllm.reasoning import ReasoningParserManager

            avail = set(getattr(ReasoningParserManager, "reasoning_parsers", {}).keys())
            for cand in family_spec.reasoning_parser_candidates:
                if cand in avail:
                    chosen_reasoning_parser = cand
                    break
        except Exception:
            chosen_reasoning_parser = None

    # Model-family aware KV & CPU offload sizing (`model_specs.py`):
    cpu_offload_gb = 0
    effective_max_len = max_model_len
    use_fp8_kv = False
    if "deepseek-v4" in model_repo.lower() and total_cluster_vram_gib < 400:
        cpu_offload_gb = 24
        effective_max_len = min(max_model_len if max_model_len > 0 else 32768, 32768)
    elif effective_max_len <= 0:
        effective_max_len = (
            family_spec.default_ctx_140g
            if total_cluster_vram_gib >= 140
            else (family_spec.default_ctx_75g if total_cluster_vram_gib >= 75 else family_spec.default_ctx_small)
        )

    eff_gpu_util = "0.96" if (is_inkling_model and effective_max_len >= 524288) else "0.92"
    eff_max_seqs = "2" if (is_inkling_model and effective_max_len >= 524288) else ("4" if is_inkling_model else "16")

    def _build_vllm_cmd(ctx_len: int, enable_dspark: bool, fp8_kv: bool = False) -> list[str]:
        cmd = [
            "vllm",
            "serve",
            local_model_dir,
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
            "--served-model-name",
            model_repo,
            "--tensor-parallel-size",
            str(tp_size),
            "--max-model-len",
            str(ctx_len),
            *(
                []
                if getattr(family_spec, "omit_gpu_memory_utilization", False)
                else ["--gpu-memory-utilization", eff_gpu_util]
            ),
            "--max-num-seqs",
            eff_max_seqs,
            "--safetensors-load-strategy",
            "prefetch",
            "--safetensors-prefetch-num-threads",
            "16",
            "--disable-flashinfer-autotune",
            "--enable-prefix-caching",
            "--disable-log-requests",
            "--disable-uvicorn-access-log",
            *(["--kv-cache-dtype", "fp8"] if fp8_kv else []),
        ]
        if cpu_offload_gb > 0:
            cmd += [
                "--cpu-offload-gb",
                str(cpu_offload_gb),
                "--offload-backend",
                "uva",
                "--cpu-offload-params",
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
                "embed_tokens",
                "lm_head",
                "--disable-custom-all-reduce",
                "--enforce-eager",
            ]
        # Ergo computes a per-expert output RMSNorm before the top-k sum, which requires all expert
        # outputs on one rank. Pure TP shards them, so vLLM raises `NotImplementedError` at TP>1
        # unless expert parallelism is enabled. Only meaningful when tp_size > 1.
        if getattr(family_spec, "requires_expert_parallel", False) and tp_size > 1:
            cmd += ["--enable-expert-parallel"]
        if family_spec.trust_remote_code:
            cmd += ["--trust-remote-code"]
        if not serving_merged and lora_name:
            lora_dir = Path(f"/cache/loras/{lora_name}")
            if lora_dir.is_dir():
                cmd += ["--enable-lora", "--lora-modules", f"{lora_name}={lora_dir}"]
                if (lora_dir / "chat_template.jinja").is_file():
                    cmd += ["--chat-template", str(lora_dir / "chat_template.jinja")]
        elif family_spec.inject_sovereign_chatml and not serving_merged:
            tpl_file = Path("/tmp/sovereign_chatml.jinja")
            if not tpl_file.is_file():
                from baffle_modal.model_specs import SOVEREIGN_CHATML_TEMPLATE

                tpl_file.write_text(SOVEREIGN_CHATML_TEMPLATE, encoding="utf-8")
            cmd += ["--chat-template", str(tpl_file)]
        if family_spec.disable_multimodal_images and not is_inkling_model:
            cmd += ["--limit-mm-per-prompt", '{"image":0,"video":0}']
        if is_inkling_model:
            cmd += [
                "--limit-mm-per-prompt",
                '{"image":0}',
                "--generation-config",
                "vllm",
                "--compilation-config",
                json.dumps(
                    {
                        "decode_cudagraph_capture_request_sizes": [1, 2],
                        "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8],
                    }
                ),
                *(
                    [
                        "--speculative-config",
                        json.dumps(
                            {
                                "method": "dspark",
                                "num_speculative_tokens": 7,
                                "draft_sample_method": "probabilistic",
                            }
                        ),
                    ]
                    if enable_dspark
                    else []
                ),
            ]
            if loop_passes and 1 <= loop_passes <= 5:
                cmd += ["--hf-overrides", json.dumps({"num_loop_passes": loop_passes})]
        if chosen_reasoning_parser:
            cmd += ["--reasoning-parser", chosen_reasoning_parser]
        return cmd

    if serving_merged:
        print(f"[baffle-modal] Serving merged fine-tuned checkpoint from {local_model_dir} (source: {merged_dir})", flush=True)

    # Keep `serving_merged` with `use_dspark = False` by default (known verified 100% stable on `inkling2_26b_bf_ops_v1`,
    # see `serve.html` & previous 322s boot!), while keeping DSpark enabled on the base checkpoint!
    use_dspark = bool(is_inkling_model and not serving_merged and not serving_lora and (Path(local_model_dir) / "mtp.safetensors").exists())

    _tar_lock = threading.Lock()

    def _sync_jit_to_volume() -> None:
        if not _tar_lock.acquire(blocking=False):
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
        """Spawn vLLM, tee its stdout/stderr BOTH to console AND a ring buffer so the real Python
        `ValueError` / KV memory hint is preserved above Modal's Rich traceback if vLLM exits!
        """
        from collections import deque

        ring: deque[str] = deque(maxlen=60)
        proc = subprocess.Popen(
            cmd,
            env=vllm_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _pump() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                sys.stdout.write(ln)
                sys.stdout.flush()
                s = ln.strip()
                if s:
                    ring.append(s)

        threading.Thread(target=_pump, daemon=True).start()

        deadline = time.monotonic() + 3600
        last_jit_checkpoint = time.monotonic()
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                time.sleep(0.25)  # let _pump drain final error line!
                return None, "\n".join(ring)
            try:
                r = httpx.get("http://127.0.0.1:8001/health", timeout=2.0)
                if r.status_code == 200:
                    return proc, ""
            except Exception:
                pass
            if time.monotonic() - last_jit_checkpoint >= 60.0:
                last_jit_checkpoint = time.monotonic()
                threading.Thread(target=_sync_jit_to_volume, daemon=True).start()
            time.sleep(1.5)
        proc.kill()
        return None, "Timed out waiting for vLLM /health"

    print(
        f"[baffle-modal] Launching vLLM (TP={tp_size}, sm={sm_tag}, cluster_vram={total_cluster_vram_gib}GiB, "
        f"ctx={effective_max_len}, dspark={use_dspark}, lora={lora_name or 'none'}, loops={loop_passes or 'default'}, "
        f"reasoning={chosen_reasoning_parser or 'think-tag-stream'})...",
        flush=True,
    )
    vllm_proc, err_tail = _boot_vllm_and_wait(_build_vllm_cmd(effective_max_len, use_dspark, fp8_kv=False))

    # Automatic self-healing KV ceiling fallback!
    # If the user asked for `--ctx 1m` (`1048576`) on a single 180 GiB B200 and vLLM reported its exact maximum
    # supported BF16 KV length (e.g. `estimated maximum model length is 393216` or `KV cache memory` shortfall),
    # clamp `effective_max_len` to the exact hardware ceiling on that GPU and immediately reboot vLLM in the SAME
    # already-warmed container (<15s) instead of crashing the Modal run!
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
        vllm_proc, err_tail = _boot_vllm_and_wait(_build_vllm_cmd(effective_max_len, use_dspark, fp8_kv=False))

    if vllm_proc is None:
        _sync_jit_to_volume()
        last_err_lines = " | ".join(
            ln for ln in err_tail.splitlines()[-12:] if any(k in ln for k in ("Error", "Exception", "ValueError", "RuntimeError", "OOM", "memory", "kv_cache"))
        ) or (err_tail.splitlines()[-1] if err_tail else "unknown error")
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

    def watchdog() -> None:
        while True:
            time.sleep(10)
            if time.monotonic() - last_activity[0] > idle_kill_sec:
                kill_everything()

    threading.Thread(target=watchdog, daemon=True).start()

    api = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    def unseal_json(body: dict) -> dict:
        raw = unseal_box.decrypt(base64.b64decode(body["payload"]))
        return json.loads(raw.decode("utf-8"))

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

    # IMPORTANT: Because `from __future__ import annotations` is active, NEVER annotate nested route
    # params with locally-imported `Request` / `StreamingResponse` (FastAPI evaluates stringified
    # annotations against module globals, turning unresolved `req: Request` into a `422` query param!).
    # Built-in `body: dict` + `response_model=None` resolves in Python builtins 100% cleanly!
    def _sample_vllm_and_gpu_metrics() -> dict:
        """Sample container-private vLLM `/metrics` (KV cache, prefix hits, preemptions, spec-decode)
        plus NVML / nvidia-smi SM & HBM controller utilization for E2EE hardware replay!
        """
        snap: dict = {
            "ts": round(time.time(), 4),
            "monoMs": round(time.monotonic() * 1000, 2),
            "model": model_repo,
            "tp": tp_size,
            "sm": sm_tag,
        }
        try:
            r_m = httpx.get("http://127.0.0.1:8001/metrics", timeout=0.6)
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
                sd_d = v_map.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
                sd_a = v_map.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
                snap["specAcceptRate"] = round(sd_a / sd_d, 3) if sd_d > 0 else None
                snap["promptTokTotal"] = int(v_map.get("vllm:prompt_tokens_total", 0))
                snap["genTokTotal"] = int(v_map.get("vllm:generation_tokens_total", 0))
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
        last_activity[0] = time.monotonic()
        return {"ok": True}

    @api.post("/e2ee/telemetry", response_model=None)
    async def telemetry(body: dict):
        inner = unseal_json(body)
        last_activity[0] = time.monotonic()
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

    @api.post("/e2ee/shutdown", response_model=None)
    async def shutdown(body: dict):
        _ = unseal_json(body)
        threading.Timer(0.1, kill_everything).start()
        return {"ok": True}

    @api.post("/e2ee/chat/stream", response_model=None)
    async def chat_stream(body: dict):
        last_activity[0] = time.monotonic()
        inner = unseal_json(body)
        reply_key = base64.b64decode(inner["replyKey"])

        # Mask post-trained vendor tool-call special tokens at the logit layer so models stay
        # strictly inside `bf_ops` / `da_ops` fenced blocks even at 64k+ context!
        default_bad_words = [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>",
            "<｜DSML｜",
            "<tool_call>",
            "</tool_call>",
            "<function_calls>",
            "<tool_code>",
            "<|tool_call_start|>",
            "<|content_invoke_tool_json|>",
        ]
        chat_tpl_kw: dict = {}
        if family_spec.supports_reasoning_effort_kwarg:
            chat_tpl_kw["reasoning_effort"] = inner.get("reasoning_effort", "low")
        elif family_spec.supports_enable_thinking_kwarg and inner.get("reasoning_effort") == "minimal":
            # `/model effort minimal` cleanly disables `<think>` on Qwen3 / AREX-2 for instant 0-CoT turns!
            chat_tpl_kw["enable_thinking"] = False

        vllm_payload = {
            "model": model_repo if serving_merged else (inner.get("lora") or model_repo),
            "messages": inner["messages"],
            "temperature": inner.get("temperature", family_spec.default_temperature),
            "max_tokens": inner.get("max_tokens", family_spec.default_max_tokens),
            "bad_words": inner.get("bad_words", [*default_bad_words, *family_spec.extra_bad_words]),
            "stream": True,
            "stream_options": {"include_usage": True},
            **(
                {"top_p": inner.get("top_p", family_spec.default_top_p)}
                if (inner.get("top_p") is not None or family_spec.default_top_p is not None)
                else {}
            ),
            **(
                {"top_k": inner.get("top_k", family_spec.default_top_k)}
                if (inner.get("top_k") is not None or family_spec.default_top_k is not None)
                else {}
            ),
            **(
                {"presence_penalty": inner.get("presence_penalty", family_spec.default_presence_penalty)}
                if (inner.get("presence_penalty") is not None or family_spec.default_presence_penalty is not None)
                else {}
            ),
            **({"chat_template_kwargs": chat_tpl_kw} if chat_tpl_kw else {}),
        }
        # Optional xgrammar guided protocol constraint (`baffle.md` §9.2 Rule 3)
        if inner.get("guidedProtocol"):
            vllm_payload["guided_regex"] = (
                r"(?s)[^\x00]*?(?:```bf_ops\n\{\"ops\":\s*\[.+?\]\}(?:\n--baffle:[A-Za-z0-9_-]+--\n.+?\n--baffle:end--)*\n```[^\x00]*)?"
            )

        async def event_generator():
            seq = 0
            req_t0 = time.monotonic()
            prev_tok_t = req_t0
            first_tok_emitted = False
            async with httpx.AsyncClient(timeout=None) as client:
                def _clamp_max_tokens_from_400(err_text: str) -> int | None:
                    # vLLM HTTP 400 format:
                    #   "'max_tokens' or 'max_completion_tokens' is too large: 8192. This model's maximum context length is 65536 tokens and your request has 59120 input tokens (8192 > 65536 - 59120)."
                    import re as _re

                    m_ctx = _re.search(r"maximum context length is (\d+)\s+tokens.*?(\d+)\s+input tokens", err_text)
                    if m_ctx:
                        avail = int(m_ctx.group(1)) - int(m_ctx.group(2)) - 64
                        if avail >= 256:
                            return avail
                    return None

                active_payload = dict(vllm_payload)
                for _attempt in range(2):
                    async with client.stream(
                        "POST",
                        "http://127.0.0.1:8001/v1/chat/completions",
                        json=active_payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            err_body = (await resp.aread()).decode("utf-8", errors="replace")
                            clamped = _clamp_max_tokens_from_400(err_body) if (_attempt == 0 and resp.status_code == 400) else None
                            if clamped is not None and clamped < int(active_payload.get("max_tokens", 8192)):
                                active_payload["max_tokens"] = clamped
                                continue
                            yield seal_stream_event(
                                {
                                    "t": "error",
                                    "status": resp.status_code,
                                    "message": f"vLLM HTTP {resp.status_code}: {err_body[:600]}",
                                },
                                reply_key,
                                seq,
                            )
                            return
                        async for raw_line in resp.aiter_lines():
                            now_t = time.monotonic()
                            last_activity[0] = now_t
                            if not raw_line.startswith("data: "):
                                continue
                            data_str = raw_line[6:].strip()
                            if data_str == "[DONE]":
                                # Archive the 7 first-request Triton MoE routing kernels (`_route_tokens_kernel`,
                                # `_situ_quantize_kernel`, etc.) into `jit_cu132_sm100.tar` once after Turn 1!
                                if not first_turn_jit_synced[0]:
                                    first_turn_jit_synced[0] = True
                                    threading.Thread(target=_sync_jit_to_volume, daemon=True).start()
                                hw_end = await asyncio.to_thread(_sample_vllm_and_gpu_metrics)
                                yield seal_stream_event(
                                    {
                                        "t": "telem",
                                        "elapsedMs": round((now_t - req_t0) * 1000, 2),
                                        **hw_end,
                                    },
                                    reply_key,
                                    seq,
                                )
                                seq += 1
                                yield seal_stream_event({"t": "stop", "reason": "end_turn"}, reply_key, seq)
                                seq += 1
                                break
                            chunk = json.loads(data_str)
                            if chunk.get("usage"):
                                u = chunk["usage"]
                                yield seal_stream_event(
                                    {
                                        "t": "usage",
                                        "in": u.get("prompt_tokens", 0),
                                        "out": u.get("completion_tokens", 0),
                                    },
                                    reply_key,
                                    seq,
                                )
                                seq += 1
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            content = delta.get("content")
                            if reasoning or content:
                                itl_ms = round((now_t - (req_t0 if not first_tok_emitted else prev_tok_t)) * 1000, 3)
                                first_tok_emitted = True
                                prev_tok_t = now_t
                            else:
                                itl_ms = 0.0
                            if reasoning:
                                yield seal_stream_event(
                                    {"t": "thinking", "delta": reasoning, "itlMs": itl_ms},
                                    reply_key,
                                    seq,
                                )
                                seq += 1
                            if content:
                                yield seal_stream_event(
                                    {"t": "text", "delta": content, "itlMs": itl_ms},
                                    reply_key,
                                    seq,
                                )
                                seq += 1
                        break

        return StreamingResponse(event_generator(), media_type="application/x-ndjson")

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
                "maxModelLen": effective_max_len,
                "tp": tp_size,
                "cachedOffline": cached_offline,
                "hfCacheMs": hf_cache_ms,
                "vllmInitMs": vllm_init_ms,
            }
        )
        print(f"BAFFLE_MODAL_READY {handshake}", flush=True)
        uvicorn.run(api, host="0.0.0.0", port=8000, access_log=False, log_level="warning")


@app.function(
    image=image,
    gpu="H100:4",  # Overridden dynamically via `.with_options(gpu=...)` in `main()`!
    max_containers=1,  # Hard-cap concurrency to 1 cluster so workspace never exceeds 10-GPU limit!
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
) -> None:
    _run_ephemeral_worker_impl(model_repo, tp_size, max_model_len, idle_kill_sec, hf_token, lora_name, loop_passes)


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
) -> None:
    _run_ephemeral_worker_impl(model_repo, tp_size, max_model_len, idle_kill_sec, hf_token, lora_name, loop_passes)


@app.function(
    image=vllm_nightly_image,
    gpu="RTX-PRO-6000",  # Overridden dynamically via `.with_options(gpu=...)` in `main()`!
    max_containers=1,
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
) -> None:
    _run_ephemeral_worker_impl(model_repo, tp_size, max_model_len, idle_kill_sec, hf_token, lora_name, loop_passes)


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


@app.local_entrypoint()
def main(
    model: str = "deepseek-v4.1-flash-1017",
    gpu: str = "4xh100",
    max_model_len: int = 65536,
    idle_kill_sec: int = 300,
    lora: str = "",
    loop_passes: int = 0,
    verify_jit_only: bool = False,
) -> None:
    if verify_jit_only:
        res = verify_cuda_jit_cpu.remote()
        print("CUDA_JIT_OK", json.dumps(res), flush=True)
        return

    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)

    modal_gpu, tp_size = resolve_gpu_preset(gpu)
    model_repo = resolve_model_repo(model)
    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")

    # Step A: Ensure HF weights are cached in `baffle-hf-cache` on a $0-GPU CPU worker first!
    cache_info = ensure_model_cached.remote(model_repo=model_repo, hf_token=hf_token)

    # Step B: Emit exact GPU spin-up start marker so `ModalEphemeralManager` times pure GPU boot
    # separately from one-time HF download / Docker image build!
    print(f"BAFFLE_MODAL_GPU_SPINUP_START {json.dumps(cache_info)}", flush=True)

    # Scale host RAM reservation & pick `run_ephemeral_worker_nightly` whenever `family_spec.use_nightly_vllm`
    # is set (`Inkling-2-Mini` AND `Qwen3.8-27B` / `BAAI/AREX-2` Gated DeltaNet require `vLLM >= 0.35` + `transformers >= 5.24`)!
    family_spec = get_model_family_spec(model_repo)
    if getattr(family_spec, "use_ergo_image", False):
        base_fn = run_ephemeral_worker_ergo
    elif family_spec.use_nightly_vllm:
        base_fn = run_ephemeral_worker_nightly
    else:
        base_fn = run_ephemeral_worker
    host_mem_mib = 393216 if ("deepseek-v4" in model_repo.lower() or tp_size >= 4) else 98304
    worker_fn = base_fn.with_options(gpu=modal_gpu, memory=host_mem_mib)
    worker_fn.remote(
        model_repo=model_repo,
        tp_size=tp_size,
        max_model_len=max_model_len,
        idle_kill_sec=idle_kill_sec,
        hf_token="",  # Weights are cached; GPU container needs ZERO HF token!
        lora_name=lora,
        loop_passes=loop_passes,
    )