"""Shared vLLM Runtime Helpers for Modal Serve, Bench & Batch Teacher Distillation (`baffle_modal/vllm_runtime.py`).

Single source of truth imported by BOTH `baffle_modal/ephemeral_vllm.py` (interactive E2EE serve +
`forge bench`) and `baffle_modal/forge_distill.py` (batch teacher continuous-batching sweeps).

Keeping zero Modal `@app.function` decorators here ensures pure CPU unit testability while preventing
any drift across container image routing, CUDA toolkit preparation, expert parallelism, KV memory
flags, ChatML template injection, reasoning parser resolution, crash ring-buffer diagnostics, and
`/v1/chat/completions` payload / HTTP 400 clamping!
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Literal

from baffle_modal.model_specs import (
    SOVEREIGN_CHATML_TEMPLATE,
    ModelFamilySpec,
    apply_harness_mode_to_messages,
    normalize_harness_template_kwargs,
)

WorkerVariant = Literal["ergo", "nightly", "stable"]
VllmServeMode = Literal["interactive", "batch"]

DEFAULT_BAD_WORDS: tuple[str, ...] = (
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜DSML｜",
    "<tool_call>",
    "</tool_call>",
    "<function_calls>",
    "<tool_code>",
    "<|tool_call_start|>",
    "<|content_invoke_tool_json|>",
)

ALWAYS_REASONING_BATCH_MAX_TOKENS_FLOOR = 24576


def select_worker_variant(family_spec: ModelFamilySpec) -> WorkerVariant:
    """Select the Modal container image variant required to boot `family_spec`."""
    if getattr(family_spec, "use_ergo_image", False):
        return "ergo"
    if family_spec.use_nightly_vllm:
        return "nightly"
    return "stable"


def is_inkling_repo(model_repo: str) -> bool:
    low = model_repo.lower()
    return "inkling" in low or "varloop" in low


def compute_host_memory_mib(model_repo: str, tp_size: int) -> int:
    """Size Modal container cgroup RAM so multi-GPU / 65B+ checkpoints never trigger cgroup page-cache reclaim thrash.

    vLLM's `weight_utils.py` reads physical host `/proc/meminfo` (~1015 GiB) and assumes the checkpoint fits
    in page cache; if the container's cgroup limit is 96 GiB (`98304` MiB) on a 120.7 GiB model (`Ripple-65B`),
    prefetching into page cache thrashes cgroup reclaim against the 9P Volume mount.
    """
    low = model_repo.lower()
    if tp_size >= 4 or any(k in low for k in ("deepseek-v4", "ergo", "kimi-k3")):
        return 393216  # 384 GiB
    if tp_size >= 2 or any(k in low for k in ("ripple", "ricursive", "65b", "70b")):
        return 262144  # 256 GiB
    return 98304  # 96 GiB


def measure_directory_bytes(src_dir: Path) -> int:
    """Sum regular file sizes under `src_dir` (following symlinks into HF Hub `blobs/`)."""
    total = 0
    for root, _, files in os.walk(src_dir, followlinks=True):
        for fname in files:
            p = os.path.join(root, fname)
            try:
                total += os.path.getsize(os.path.realpath(p))
            except OSError:
                continue
    return total


def stage_dir_to_nvme_parallel(
    src_dir: Path,
    dst_dir: Path,
    *,
    workers: int = 8,
    stripe_bytes: int = 256 * 1024 * 1024,
    block_bytes: int = 4 * 1024 * 1024,
    log_prefix: str = "[baffle-modal]",
) -> dict[str, Any]:
    """Copy a checkpoint directory from Modal's 9P Volume mount into container-local NVMe (`/tmp/model_nvme`).

    Why stripe-level parallel `read`/`write` instead of `cp -Lr` or `9P` `mmap`:
      1. `transformers >= 5.20` `save_pretrained` defaults `max_shard_size="50GB"`, producing 3 × ~40 GiB shards.
         File-level `cp -Lr` is single-threaded, and vLLM's `9P` `prefetch` + `mmap` page-faulting deadlocks on
         40 GiB 9P files (`0/3` stall for 15+ min).
      2. Splitting files > `stripe_bytes` (256 MiB) into independent non-overlapping byte stripes across `workers`
         threads uses pure sequential `read`/`write` syscalls (zero `mmap` on 9P), saturates all worker threads
         even on a 3-file checkpoint, warms host RAM page cache, and logs live progress every 5s.
    """
    src_resolved = str(src_dir.resolve())
    ready_marker = dst_dir / ".baffle_nvme_ready"
    if ready_marker.is_file():
        try:
            if ready_marker.read_text(encoding="utf-8").strip() == src_resolved:
                return {"staged": True, "reused": True, "bytes": 0, "sec": 0.0}
        except OSError:
            pass
    if dst_dir.exists():
        shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    total_bytes = 0
    discovered: list[tuple[str, Path, int]] = []

    for root, dirs, files in os.walk(src_dir, followlinks=True):
        rel_root = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel_root == "." else (dst_dir / rel_root)
        target_root.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (target_root / d).mkdir(parents=True, exist_ok=True)
        for fname in sorted(files):
            if fname == ".baffle_nvme_ready":
                continue
            src_f = os.path.realpath(os.path.join(root, fname))
            dst_f = target_root / fname
            fsize = os.path.getsize(src_f)
            total_bytes += fsize
            discovered.append((src_f, dst_f, fsize))

    # Avoid intra-file 9P FUSE read-ahead thrashing!
    #   - When `num_large >= workers` (e.g. 27 × 4.6 GiB merged shards across 8 threads), stream 1 whole shard
    #     sequentially per worker (0 concurrent random seeks on the same 9P file -> 10x higher Volume read-ahead!).
    #   - When `num_large < workers` (e.g. 3 × 40 GiB shards across 8 threads), split into `stripe_bytes` AND
    #     interleave stripes round-robin across files so threads spread across distinct 9P file descriptors!
    eff_workers = max(1, workers)
    large_count = sum(1 for _, _, fs_b in discovered if fs_b > stripe_bytes)
    tasks: list[tuple[str, Path, int, int, bool]] = []
    per_file_stripes: list[list[tuple[str, Path, int, int, bool]]] = []

    for src_f, dst_f, fsize in discovered:
        if fsize <= stripe_bytes or large_count >= eff_workers:
            tasks.append((src_f, dst_f, 0, fsize, True))
        else:
            with open(dst_f, "wb") as wf:
                wf.truncate(fsize)
            stripes: list[tuple[str, Path, int, int, bool]] = []
            off = 0
            while off < fsize:
                span = min(stripe_bytes, fsize - off)
                stripes.append((src_f, dst_f, off, span, False))
                off += span
            per_file_stripes.append(stripes)

    if per_file_stripes:
        max_s = max(len(s) for s in per_file_stripes)
        for si in range(max_s):
            for s_list in per_file_stripes:
                if si < len(s_list):
                    tasks.append(s_list[si])

    lock = threading.Lock()
    copied = [0]
    last_log_t = [t0]
    total_gib = total_bytes / (1024**3)

    def _note_bytes(n_bytes: int) -> None:
        with lock:
            copied[0] += n_bytes
            now = time.monotonic()
            if now - last_log_t[0] >= 5.0:
                last_log_t[0] = now
                done_gib = copied[0] / (1024**3)
                pct = (copied[0] / max(1, total_bytes)) * 100.0
                rate = done_gib / max(0.01, now - t0)
                print(
                    f"{log_prefix} Staging checkpoint -> local NVMe: "
                    f"{done_gib:.1f}/{total_gib:.1f} GiB ({pct:.0f}%, {rate:.2f} GiB/s)...",
                    flush=True,
                )

    def _run_task(item: tuple[str, Path, int, int, bool]) -> None:
        s_path, d_path, offset, length, whole_file = item
        if whole_file:
            if length <= block_bytes:
                shutil.copyfile(s_path, d_path)
                _note_bytes(length)
                return
            with open(s_path, "rb", buffering=0) as rf, open(d_path, "wb", buffering=0) as wf:
                while True:
                    buf = rf.read(block_bytes)
                    if not buf:
                        break
                    mv = memoryview(buf)
                    written = 0
                    while written < len(mv):
                        n = wf.write(mv[written:])
                        if not n:
                            raise IOError(f"Zero-byte write staging {d_path}")
                        written += n
                    _note_bytes(len(buf))
            return
        with open(s_path, "rb", buffering=0) as rf, open(d_path, "r+b", buffering=0) as wf:
            rf.seek(offset)
            wf.seek(offset)
            rem = length
            while rem > 0:
                buf = rf.read(min(rem, block_bytes))
                if not buf:
                    raise IOError(f"Unexpected EOF staging {s_path} at offset {offset + (length - rem)}")
                mv = memoryview(buf)
                written = 0
                while written < len(mv):
                    n = wf.write(mv[written:])
                    if not n:
                        raise IOError(f"Zero-byte write staging {d_path}")
                    written += n
                rem -= len(buf)
                with lock:
                    copied[0] += len(buf)
                    now = time.monotonic()
                    if now - last_log_t[0] >= 5.0:
                        last_log_t[0] = now
                        done_gib = copied[0] / (1024**3)
                        pct = (copied[0] / max(1, total_bytes)) * 100.0
                        rate = done_gib / max(0.01, now - t0)
                        print(
                            f"{log_prefix} Staging checkpoint -> local NVMe: "
                            f"{done_gib:.1f}/{total_gib:.1f} GiB ({pct:.0f}%, {rate:.2f} GiB/s)...",
                            flush=True,
                        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_run_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    ready_marker.write_text(src_resolved + "\n", encoding="utf-8")
    elapsed = round(time.monotonic() - t0, 2)
    rate_gib = total_gib / max(0.01, elapsed)
    print(
        f"{log_prefix} Staged {total_gib:.2f} GiB to local NVMe ({dst_dir}) in {elapsed:.1f}s ({rate_gib:.2f} GiB/s)",
        flush=True,
    )
    return {"staged": True, "reused": False, "bytes": total_bytes, "sec": elapsed}


def resolve_cached_model_dir(
    model_repo: str,
    hf_vol: Any | None = None,
    *,
    hf_token: str = "",
    download_if_missing: bool = False,
    stage_nvme_single_gpu: bool = False,
    tp_size: int = 1,
    lora_name: str = "",
    log_prefix: str = "[baffle-modal]",
) -> dict[str, Any]:
    """Resolve `/cache/hf/.baffle_cached_<sha>` on `baffle-hf-cache`, lock offline env vars,
    resolve optional `/cache/merged/<lora_name>`, and optionally stage single-GPU checkpoints
    to container-local `/tmp/model_nvme`.
    """
    t0 = time.monotonic()
    if hf_vol is not None:
        hf_vol.reload()

    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")

    cached_offline = False
    local_model_dir = model_repo

    if marker.exists():
        cand = marker.read_text(encoding="utf-8").strip()
        if Path(cand).exists():
            cached_offline = True
            local_model_dir = cand
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            print(f"{log_prefix} GPU mounted Volume -> HF_HUB_OFFLINE=1 ({local_model_dir})", flush=True)

    if not cached_offline and download_if_missing:
        from huggingface_hub import snapshot_download

        local_model_dir = snapshot_download(
            repo_id=model_repo,
            token=hf_token or None,
            cache_dir="/cache/hf/hub",
            max_workers=16,
        )
        os.environ.pop("HF_TOKEN", None)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(local_model_dir, encoding="utf-8")
        if hf_vol is not None:
            hf_vol.commit()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    hf_cache_ms = round((time.monotonic() - t0) * 1000)

    eff_lora = lora_name
    merged_dir = Path(f"/cache/merged/{eff_lora}") if eff_lora else None
    lora_peft_dir = Path(f"/cache/loras/{eff_lora}") if eff_lora else None
    serving_merged = bool(merged_dir and merged_dir.is_dir())
    serving_lora = bool(not serving_merged and lora_peft_dir and lora_peft_dir.is_dir())

    if serving_merged and merged_dir is not None:
        local_model_dir = str(merged_dir)
        print(f"{log_prefix} Resolved merged fine-tuned checkpoint: {merged_dir}", flush=True)
    elif serving_lora and lora_peft_dir is not None:
        acfg_file = lora_peft_dir / "adapter_config.json"
        if acfg_file.is_file():
            try:
                acfg_obj = json.loads(acfg_file.read_text(encoding="utf-8"))
                mods_to_save = acfg_obj.get("modules_to_save") or []
                if mods_to_save:
                    raise RuntimeError(
                        f"Adapter '{eff_lora}' trained full modules_to_save={mods_to_save} (resized vocab / special-token embeddings), "
                        f"which vLLM --enable-lora cannot load dynamically without '/cache/merged/{eff_lora}'. "
                        f"Merge it once first: node ./bin/baffle.js forge merge -m {model_repo} --adapter {eff_lora} --gpu B200"
                    )
            except ValueError:
                pass
    elif eff_lora and not serving_lora:
        print(
            f"{log_prefix} Note: checkpoint '{eff_lora}' not found on Volume; serving base '{model_repo}'.",
            flush=True,
        )
        eff_lora = ""

    # Stage cached/merged checkpoints onto container-local NVMe (`/tmp/model_nvme`, 512 GiB `ephemeral_disk`)
    # regardless of `tp_size` whenever the checkpoint fits with >= 64 GiB headroom! Skipping NVMe at `tp_size=2`
    # forced `2xB200` to `mmap` + `prefetch` 3 × 40 GiB shards over Modal's 9P mount, stalling at `0/3` for 15m.
    if stage_nvme_single_gpu and (cached_offline or serving_merged) and Path(local_model_dir).is_dir():
        nvme_model_dir = Path("/tmp/model_nvme")
        nvme_parent = nvme_model_dir.parent
        nvme_parent.mkdir(parents=True, exist_ok=True)
        ckpt_bytes = measure_directory_bytes(Path(local_model_dir))
        try:
            free_nvme_bytes = shutil.disk_usage(nvme_parent).free
        except OSError:
            free_nvme_bytes = 0
        reserve_bytes = 64 * (1024**3)
        if 0 < ckpt_bytes <= (free_nvme_bytes - reserve_bytes):
            stage_dir_to_nvme_parallel(Path(local_model_dir), nvme_model_dir, workers=8, log_prefix=log_prefix)
            local_model_dir = str(nvme_model_dir)
        elif ckpt_bytes > 0:
            print(
                f"{log_prefix} Checkpoint ({ckpt_bytes / (1024**3):.1f} GiB) exceeds NVMe budget "
                f"({free_nvme_bytes / (1024**3):.1f} GiB free); streaming directly from Volume.",
                flush=True,
            )

    return {
        "local_model_dir": local_model_dir,
        "cached_offline": cached_offline,
        "hf_cache_ms": hf_cache_ms,
        "serving_merged": serving_merged,
        "serving_lora": serving_lora,
        "lora_name": eff_lora,
        "merged_dir": str(merged_dir) if serving_merged and merged_dir else "",
    }


def prepare_vllm_env(
    family_spec: ModelFamilySpec,
    setup_cuda_fn: Callable[[], tuple[Path, list[str], list[str]]] | None = None,
    *,
    base_env: dict[str, str] | None = None,
    nvcc_path: Path = Path("/usr/local/cuda/bin/nvcc"),
    sm_tag: str = "",
) -> dict[str, str]:
    """Prepare clean subprocess environment for `vllm serve`.

    1. Strips `PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments:True` virtual page granularity causes
       allocator map OOM near 95% VRAM).
    2. On `nightly` (`cu132`), prebuilt `flashinfer_jit_cache` wheels exist ONLY for `sm100` (B200) and
       `sm120` (RTX PRO 6000). On `sm103` (Blackwell Ultra B300!) or `sm90`, FlashInfer's `sampling` JIT
       falls back to `nvcc`: disable FlashInfer sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`) AND materialize
       `CUDA_HOME=/usr/local/cuda-13.0` via `setup_cuda_fn()` when `/usr/local/cuda/bin/nvcc` is absent!
    """
    vllm_env = dict(os.environ if base_env is None else base_env)
    vllm_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if getattr(family_spec, "allow_long_max_model_len", False):
        vllm_env.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    variant = select_worker_variant(family_spec)
    needs_nightly_jit_nvcc = bool(variant == "nightly" and sm_tag and sm_tag not in ("sm100", "sm120"))
    if needs_nightly_jit_nvcc:
        vllm_env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    if variant == "ergo":
        # Official Ergo recipe (`recipes.vllm.ai/Amazon-FMR/Ergo.md`): enables fast `tokenizer.json`
        # Rust frontend (eliminating slow `tokenizer.model` warning) and structured `<ctrl1>...<ctrl2>` parsing.
        vllm_env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
    elif (variant == "stable" or needs_nightly_jit_nvcc) and setup_cuda_fn is not None and not nvcc_path.is_file():
        cuda_home, lib_dirs, bin_dirs = setup_cuda_fn()
        if lib_dirs:
            prev_ld = vllm_env.get("LD_LIBRARY_PATH", "")
            dedup_libs = list(dict.fromkeys([str(cuda_home / "lib64"), *lib_dirs]))
            vllm_env["LD_LIBRARY_PATH"] = ":".join([*dedup_libs, *([prev_ld] if prev_ld else [])])
        if bin_dirs:
            prev_path = vllm_env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
            dedup_bins = list(dict.fromkeys([str(cuda_home / "bin"), *bin_dirs]))
            vllm_env["PATH"] = ":".join([*dedup_bins, prev_path])
            vllm_env["CUDA_HOME"] = str(cuda_home)
            vllm_env["CUDA_PATH"] = str(cuda_home)

    return vllm_env


def probe_gpu_cluster(tp_size: int) -> tuple[int, str, int]:
    """Inspect per-GPU VRAM GiB + SM arch in a short-lived subprocess (keeps 0 CUDA context in parent)."""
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
    if vram_probe.returncode == 0 and vram_probe.stdout.strip():
        last_line = vram_probe.stdout.strip().splitlines()[-1]
        parts = last_line.split(",")
    else:
        parts = ["80", "sm90"]
    try:
        per_gpu_gib = int(parts[0] or "80")
    except ValueError:
        per_gpu_gib = 80
    sm_tag = parts[1] if len(parts) > 1 and parts[1] else "sm90"
    return per_gpu_gib, sm_tag, per_gpu_gib * max(1, tp_size)


def resolve_reasoning_parser(family_spec: ModelFamilySpec) -> str | None:
    """Resolve `--reasoning-parser` flag for `vllm serve`.

    Always honors `family_spec.direct_reasoning_parser` directly (vLLM V1 lazy-registers plugins
    so `ReasoningParserManager.reasoning_parsers` can be empty pre-boot), else probes
    `ReasoningParserManager` against `family_spec.reasoning_parser_candidates`.
    """
    if family_spec.direct_reasoning_parser:
        return family_spec.direct_reasoning_parser
    if family_spec.reasoning_parser_candidates:
        try:
            from vllm.reasoning import ReasoningParserManager

            avail = set(getattr(ReasoningParserManager, "reasoning_parsers", {}).keys())
            for cand in family_spec.reasoning_parser_candidates:
                if cand in avail:
                    return cand
        except Exception:
            return None
    return None


def compute_effective_ctx_and_offload(
    model_repo: str,
    family_spec: ModelFamilySpec,
    total_cluster_vram_gib: int,
    requested_ctx: int = 0,
) -> tuple[int, int]:
    """Compute `(effective_ctx_len, cpu_offload_gb)` from `family_spec` and cluster VRAM."""
    cpu_offload_gb = 0
    effective_max_len = int(requested_ctx or 0)
    if "deepseek-v4" in model_repo.lower() and total_cluster_vram_gib < 400:
        cpu_offload_gb = 24
        effective_max_len = min(effective_max_len if effective_max_len > 0 else 32768, 32768)
    elif effective_max_len <= 0:
        effective_max_len = (
            family_spec.default_ctx_140g
            if total_cluster_vram_gib >= 140
            else (
                family_spec.default_ctx_75g
                if total_cluster_vram_gib >= 75
                else family_spec.default_ctx_small
            )
        )
    return effective_max_len, cpu_offload_gb


def build_vllm_serve_cmd(
    *,
    local_model_dir: str,
    model_repo: str,
    family_spec: ModelFamilySpec,
    tp_size: int,
    ctx_len: int,
    mode: VllmServeMode = "interactive",
    port: int = 8001,
    cpu_offload_gb: int = 0,
    chosen_reasoning_parser: str | None = None,
    serving_merged: bool = False,
    lora_name: str = "",
    enable_dspark: bool = False,
    loop_passes: int = 0,
    fp8_kv: bool = False,
    concurrency: int = 32,
    chatml_template_path: Path = Path("/tmp/sovereign_chatml.jinja"),
    write_template_file: bool = True,
) -> list[str]:
    """Build the canonical `vllm serve` command for both `interactive` and `batch` modes."""
    is_inkling = is_inkling_repo(model_repo)

    if mode == "batch":
        eff_gpu_util = "0.93"
        eff_max_seqs = str(min(max(8, concurrency), 16 if is_inkling else 128))
    else:
        eff_gpu_util = "0.96" if (is_inkling and ctx_len >= 524288) else "0.92"
        eff_max_seqs = "2" if (is_inkling and ctx_len >= 524288) else ("4" if is_inkling else "16")

    cmd: list[str] = [
        "vllm",
        "serve",
        local_model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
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
        str(
            max(4, 16 // max(1, tp_size))
            if tp_size > 1 and str(local_model_dir).startswith(("/cache/", "/__modal/volumes/"))
            else 16
        ),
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

    if getattr(family_spec, "requires_expert_parallel", False) and tp_size > 1:
        cmd += ["--enable-expert-parallel"]

    # Ergo's upstream `generation_config.json` sets `temperature: 1.0, top_p: 0.99, max_tokens: 131072`
    # and prints a startup warning unless `--generation-config vllm` is passed.
    if getattr(family_spec, "use_ergo_image", False):
        cmd += ["--generation-config", "vllm"]

    if family_spec.trust_remote_code:
        cmd += ["--trust-remote-code"]

    lora_attached = False
    lora_supplied_template = False
    if mode == "interactive" and not serving_merged and lora_name:
        lora_dir = Path(f"/cache/loras/{lora_name}")
        if lora_dir.is_dir():
            lora_attached = True
            lora_rank = 16
            acfg_p = lora_dir / "adapter_config.json"
            if acfg_p.is_file():
                try:
                    lora_rank = max(16, int(json.loads(acfg_p.read_text(encoding="utf-8")).get("r") or 16))
                except (OSError, ValueError, TypeError):
                    lora_rank = 64
            cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank), "--lora-modules", f"{lora_name}={lora_dir}"]
            if (lora_dir / "chat_template.jinja").is_file():
                lora_supplied_template = True
                cmd += ["--chat-template", str(lora_dir / "chat_template.jinja")]

    if serving_merged and (Path(local_model_dir) / "chat_template.jinja").is_file():
        lora_supplied_template = True
        cmd += ["--chat-template", str(Path(local_model_dir) / "chat_template.jinja")]

    if not lora_supplied_template and family_spec.inject_sovereign_chatml and not serving_merged:
        if write_template_file and not chatml_template_path.is_file():
            try:
                chatml_template_path.parent.mkdir(parents=True, exist_ok=True)
                chatml_template_path.write_text(SOVEREIGN_CHATML_TEMPLATE, encoding="utf-8")
            except OSError:
                pass
        cmd += ["--chat-template", str(chatml_template_path)]

    if family_spec.disable_multimodal_images and not is_inkling:
        cmd += ["--limit-mm-per-prompt", '{"image":0,"video":0}']

    if is_inkling:
        if mode == "interactive":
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
        elif family_spec.disable_multimodal_images:
            cmd += ["--limit-mm-per-prompt", '{"image":0}']
    elif getattr(family_spec, "allow_long_max_model_len", False):
        base_pos = int(getattr(family_spec, "base_max_position_embeddings", 0) or 8192)
        if ctx_len > base_pos:
            cmd += ["--hf-overrides", json.dumps({"max_position_embeddings": ctx_len})]

    if chosen_reasoning_parser:
        cmd += ["--reasoning-parser", chosen_reasoning_parser]

    if getattr(family_spec, "unified_tool_call_parser", None):
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", str(family_spec.unified_tool_call_parser)]

    return cmd


def summarize_vllm_fatal_tail(err_tail: str) -> str:
    lines = err_tail.splitlines()
    tail = lines[-60:]
    matched: list[str] = []
    for idx, ln in enumerate(tail):
        low = ln.lower()
        if any(
            k in low
            for k in (
                "error",
                "exception",
                "oom",
                "memory",
                "kv_cache",
                "max_model_len",
                "max_lora_rank",
                "modules_to_save",
                "nvcc",
                "cuda_home",
            )
        ):
            if ln not in matched:
                matched.append(ln)
            # Include indented Pydantic v2 field detail line right after `ValidationError:` if not already matched
            if "validationerror" in low and idx + 1 < len(tail):
                nxt = tail[idx + 1]
                if nxt.strip() and nxt not in matched:
                    matched.append(nxt.strip())
    if matched:
        return " | ".join(matched)
    return lines[-1] if lines else "unknown error"


def boot_vllm_and_wait_healthy(
    cmd: list[str],
    env: dict[str, str],
    *,
    port: int = 8001,
    timeout_s: float = 1800.0,
    on_tick: Callable[[], None] | None = None,
    tick_interval_s: float = 60.0,
) -> tuple[subprocess.Popen[str] | None, str]:
    """Spawn `vllm serve`, tee stdout/stderr to console + a 60-line ring buffer, and poll `/health`.

    Preserves the real Python traceback / KV hint above Modal's outer exception whenever vLLM exits early!
    """
    import httpx

    ring: deque[str] = deque(maxlen=60)
    proc = subprocess.Popen(
        cmd,
        env=env,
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

    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    last_tick = time.monotonic()
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            time.sleep(0.25)  # let _pump drain final traceback line
            return None, "\n".join(ring)
        try:
            r = httpx.get(health_url, timeout=2.5)
            if r.status_code == 200:
                return proc, ""
        except Exception:
            pass
        if on_tick is not None and (time.monotonic() - last_tick) >= tick_interval_s:
            last_tick = time.monotonic()
            on_tick()
        time.sleep(1.5)

    proc.kill()
    return None, "Timed out waiting for vLLM /health"


def resolve_batch_max_tokens(
    family_spec: ModelFamilySpec,
    requested_max_tokens: int,
    *,
    explicit_override: bool = False,
    ctx_len: int = 65536,
) -> int:
    """Ensure `always_reasoning` teachers (e.g. `Amazon-FMR/Ergo`, which burns ~1.5k-5.7k CoT tokens
    before `</think>`) get at least `12288` max_tokens in batch distillation unless the operator
    explicitly passed `--max-tokens`.
    """
    req = max(256, int(requested_max_tokens or 4096))
    if getattr(family_spec, "always_reasoning", False) and not explicit_override:
        floor = min(ALWAYS_REASONING_BATCH_MAX_TOKENS_FLOOR, max(4096, ctx_len // 2))
        return max(req, floor)
    return req


def build_vllm_chat_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    family_spec: ModelFamilySpec,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    bad_words: list[str] | None = None,
    reasoning_effort: str = "low",
    chat_template_kwargs: dict[str, Any] | None = None,
    stream: bool = False,
    guided_protocol: bool = False,
    mode: VllmServeMode = "interactive",
    explicit_max_tokens: bool = True,
    ctx_len: int = 65536,
) -> dict[str, Any]:
    """Construct `/v1/chat/completions` JSON body with unified bad-words, sampling, CoT + harness kwargs, and token floors."""
    uses_sovereign_jinja = bool(
        family_spec.inject_sovereign_chatml or getattr(family_spec, "use_sovereign_template_on_lora", False)
    )
    norm_harness_kw = normalize_harness_template_kwargs(chat_template_kwargs)
    eff_messages = messages if uses_sovereign_jinja else apply_harness_mode_to_messages(messages, norm_harness_kw)

    chat_tpl_kw: dict[str, Any] = {}
    if family_spec.supports_reasoning_effort_kwarg:
        chat_tpl_kw["reasoning_effort"] = reasoning_effort or "low"
    elif family_spec.supports_enable_thinking_kwarg and reasoning_effort == "minimal":
        chat_tpl_kw["enable_thinking"] = False

    if uses_sovereign_jinja and norm_harness_kw:
        chat_tpl_kw.update(norm_harness_kw)
    elif family_spec.supports_enable_thinking_kwarg and "enable_thinking" in norm_harness_kw:
        chat_tpl_kw["enable_thinking"] = norm_harness_kw["enable_thinking"]

    if max_tokens is None:
        eff_max_tokens = family_spec.default_max_tokens
    elif mode == "batch":
        eff_max_tokens = resolve_batch_max_tokens(
            family_spec,
            max_tokens,
            explicit_override=explicit_max_tokens,
            ctx_len=ctx_len,
        )
    else:
        eff_max_tokens = int(max_tokens)

    eff_temp = family_spec.default_temperature if temperature is None else temperature
    eff_top_p = top_p if top_p is not None else family_spec.default_top_p
    if eff_top_p is None and mode == "batch":
        eff_top_p = 0.95
    eff_top_k = top_k if top_k is not None else family_spec.default_top_k
    eff_pp = presence_penalty if presence_penalty is not None else family_spec.default_presence_penalty

    payload: dict[str, Any] = {
        "model": model,
        "messages": eff_messages,
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
        "bad_words": bad_words if bad_words is not None else [*DEFAULT_BAD_WORDS, *family_spec.extra_bad_words],
    }
    if (family_spec.instruction_part or "").startswith("<|im_start|>"):
        payload["stop"] = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if eff_top_p is not None:
        payload["top_p"] = eff_top_p
    if eff_top_k is not None:
        payload["top_k"] = eff_top_k
    if eff_pp is not None:
        payload["presence_penalty"] = eff_pp
    if chat_tpl_kw:
        payload["chat_template_kwargs"] = chat_tpl_kw
    if guided_protocol:
        payload["guided_regex"] = (
            r"(?s)[^\x00]*?(?:```(?:bf_ops|da_ops)\n\{\"ops\":\s*\[.+?\]\}(?:\n--(?:baffle|davai):[A-Za-z0-9_-]+--\n.+?\n--(?:baffle|davai):end--)*\n```[^\x00]*)?"
        )
    return payload


_CTX_400_PATTERNS = (
    # vLLM V0/V1 standard: "This model's maximum context length is 65536 tokens and your request has 59120 input tokens"
    re.compile(r"maximum context length is (\d+)\s+tokens.*?(\d+)\s+input tokens", re.IGNORECASE | re.DOTALL),
    # Alternate vLLM V1 phrasing: "decoder prompt (length 59120) + max_tokens (16384) ... max_model_len (65536)"
    re.compile(
        r"prompt\s*\(?length\s+(\d+)\)?.*?max_model_len\s*\(?(\d+)\)?",
        re.IGNORECASE | re.DOTALL,
    ),
)


def clamp_max_tokens_from_400(err_text: str, *, min_Floor: int = 256) -> int | None:
    """Parse vLLM's HTTP 400 context-overflow error message and return a safe clamped `max_tokens`."""
    if not err_text:
        return None
    m1 = _CTX_400_PATTERNS[0].search(err_text)
    if m1:
        max_ctx = int(m1.group(1))
        in_toks = int(m1.group(2))
        avail = max_ctx - in_toks - 64
        return avail if avail >= min_Floor else None
    m2 = _CTX_400_PATTERNS[1].search(err_text)
    if m2:
        in_toks = int(m2.group(1))
        max_ctx = int(m2.group(2))
        avail = max_ctx - in_toks - 64
        return avail if avail >= min_Floor else None
    return None