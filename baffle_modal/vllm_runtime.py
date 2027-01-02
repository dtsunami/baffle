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
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Literal

from baffle_modal.baffle_templates import normalize_muse_glimmer_reasoning_effort
from baffle_modal.model_specs import (
    BAFFLE_CHAT_TEMPLATE_FILENAME_BY_FAMILY,
    BAFFLE_DEEPSEEK_V41_TEMPLATE,
    SOVEREIGN_CHATML_TEMPLATE,
    ModelFamilySpec,
    apply_harness_mode_to_messages,
    normalize_harness_template_kwargs,
    resolve_baffle_chat_template_for_family,
)
from baffle_modal.nemochonk_template import (
    install_nemochonk_sitecustomize_hook,
    normalize_nemochonk_reasoning_effort,
)
from baffle_modal.qwen4_template import (
    install_qwen4_sitecustomize_hook,
    normalize_qwen4_reasoning_effort,
)

WorkerVariant = Literal["ergo", "nemochonk", "qwen4", "nightly", "stable"]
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
    "<da_ops>",
    "</da_ops>",
    "<bf_ops>",
    "</bf_ops>",
)

ALWAYS_REASONING_BATCH_MAX_TOKENS_FLOOR = 24576


def select_worker_variant(family_spec: ModelFamilySpec) -> WorkerVariant:
    """Select the Modal container image variant required to boot `family_spec`."""
    if getattr(family_spec, "use_qwen4_image", False):
        return "qwen4"
    if getattr(family_spec, "use_nemochonk_image", False):
        return "nemochonk"
    if getattr(family_spec, "use_ergo_image", False):
        return "ergo"
    if family_spec.use_nightly_vllm:
        return "nightly"
    return "stable"


def is_inkling_repo(model_repo: str) -> bool:
    low = model_repo.lower()
    return "inkling" in low or "varloop" in low


def compute_host_memory_mib(model_repo: str, tp_size: int, *, for_training: bool = False) -> int:
    """Size Modal container cgroup RAM so multi-GPU / 65B+ / 422B / 763B checkpoints never trigger cgroup page-cache reclaim thrash.

    vLLM's `weight_utils.py` reads physical host `/proc/meminfo` (~1015 GiB) and assumes the checkpoint fits
    in page cache; if the container's cgroup limit is 96 GiB (`98304` MiB) on a 120.7 GiB model (`Ripple-65B`),
    prefetching into page cache thrashes cgroup reclaim against the 9P Volume mount.
    For sharded 763B `DeepSeek-V4.1` or 422B `NemoChonk-Flash` LoRA training (`for_training=True`), allocate `512 GiB` (`524288` MiB).
    """
    low = model_repo.lower()
    is_nemochonk_flash = ("nemochonk" in low or "mistral-5" in low) and not ("nano" in low or "95b" in low)
    is_nemochonk_nano = ("nemochonk" in low or "mistral-5" in low) and ("nano" in low or "95b" in low)
    is_muse_glimmer = "muse-glimmer" in low or "muse_glimmer" in low or "glimmer-1.5" in low
    is_qwen4 = "qwen4" in low or "qwen3.8-flash" in low
    if for_training and (tp_size >= 4 or is_nemochonk_flash or any(k in low for k in ("deepseek-v4", "ergo", "kimi-k3"))):
        return 524288  # 512 GiB
    if tp_size >= 4 or is_nemochonk_flash or any(k in low for k in ("deepseek-v4", "ergo", "kimi-k3")):
        return 393216  # 384 GiB
    if tp_size >= 2 or any(k in low for k in ("ripple", "ricursive", "65b", "70b")):
        return 262144  # 256 GiB
    if is_qwen4:
        return 196608  # 192 GiB for 41 GB host-offloaded 20B PLE N-gram table + 106 GiB BF16 NVMe page cache
    if is_nemochonk_nano or is_muse_glimmer:
        return 131072  # 128 GiB for ~58-65 GiB single-GPU BF16/MXFP4 shards + DFlash2 drafter + NVMe page cache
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


def resolve_sharded_state_dir(
    model_dir: str | Path,
    model_repo: str,
    tp_size: int,
    *,
    lora_name: str = "",
) -> Path | None:
    """Locate a pre-sliced `--load-format sharded_state` directory for `(model_repo / lora_name, tp_size)`
    if previously exported onto `/cache/sharded/` (`baffle.md` §5.1.6 fast cold-boot path).
    """
    tag = lora_name if lora_name else hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    candidates = [
        Path(f"/cache/sharded/{tag}_tp{tp_size}"),
        Path(model_dir) / f"sharded_tp{tp_size}",
    ]
    for cand in candidates:
        if cand.is_dir() and (
            (cand / ".baffle_sharded_ready").is_file()
            or any(cand.glob("model-rank-0-part-*.safetensors"))
        ):
            return cand
    return None


def _read_safetensors_header(sf_path: Path) -> tuple[dict[str, Any], int]:
    import struct

    with open(sf_path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors header in {sf_path}")
        (hlen,) = struct.unpack("<Q", raw_len)
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def repair_merged_vocab_tail_from_base(
    merged_dir: Path,
    base_dir: Path,
    *,
    hf_vol: Any | None = None,
    log_prefix: str = "[baffle-modal]",
) -> dict[str, Any]:
    """Restore truncated unreferenced tail vocabulary rows (`[len(tokenizer) : base_vocab_size]`) on merged
    checkpoints where `forge_trainer.py` previously called `resize_token_embeddings(len(tokenizer))`!

    Why this is critical for `Ripple-65B-Preview` + `DFlash2`:
      - `Ripple-65B-Preview` has `len(tokenizer) == 100,278` (`0..100277`) but `config.vocab_size == 100,352`,
        and `Ripple-65B-Preview-DFlash2` stores its trained parallel-drafting `mask_token_id = 100278` embedding
        inside row `100278` of the target model's shared `model.embed_tokens.weight` + `lm_head.weight`!
      - Shrinking `vocab_size` to `100,278` during PEFT merge zeroed out `embed_tokens[100278]` via vLLM's
        `VocabParallelEmbedding` OOB mask, causing `0 / 3,056` (`0%`) speculative draft acceptance across all regimes.
      - Pure-stdlib binary safetensors splicing appends the exact 74 untouched base BF16 rows (`740 KiB`) in ~1s
        with zero `torch` / GPU overhead and commits the repaired shard to `baffle-hf-cache` once.
    """
    import struct

    m_cfg_p = Path(merged_dir) / "config.json"
    b_cfg_p = Path(base_dir) / "config.json"
    if not m_cfg_p.is_file() or not b_cfg_p.is_file():
        return {"repaired": False, "reason": "missing_config"}

    def _extract_vocab_size(cfg_obj: dict[str, Any]) -> int:
        for top_k in ("vocab_size",):
            if cfg_obj.get(top_k):
                return int(cfg_obj[top_k])
        for sub_k in ("text_config", "language_config", "llm_config"):
            sub = cfg_obj.get(sub_k)
            if isinstance(sub, dict) and sub.get("vocab_size"):
                return int(sub["vocab_size"])
        return 0

    m_cfg = json.loads(m_cfg_p.read_text(encoding="utf-8"))
    b_cfg = json.loads(b_cfg_p.read_text(encoding="utf-8"))
    m_vocab = _extract_vocab_size(m_cfg)
    b_vocab = _extract_vocab_size(b_cfg)
    if b_vocab <= 0 or m_vocab >= b_vocab:
        return {"repaired": False, "vocabSize": m_vocab}

    vocab_tensor_candidates = (
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
        "model.language_model.lm_head.weight",
    )

    def _locate_shards(root: Path) -> dict[str, Path]:
        idx_p = root / "model.safetensors.index.json"
        if idx_p.is_file():
            wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
            return {k: root / v for k, v in wm.items() if k in vocab_tensor_candidates}
        single = root / "model.safetensors"
        if single.is_file():
            return {k: single for k in vocab_tensor_candidates}
        return {}

    m_map = _locate_shards(Path(merged_dir))
    b_map = _locate_shards(Path(base_dir))
    target_keys = [k for k in vocab_tensor_candidates if k in m_map and k in b_map]
    if not target_keys:
        return {"repaired": False, "reason": "missing_vocab_tensors"}

    # Group keys by merged shard so a single-file checkpoint (`model.safetensors`) updates both tensors in 1 pass
    by_m_shard: dict[Path, list[str]] = {}
    for tk in target_keys:
        if m_map[tk].is_file() and b_map[tk].is_file():
            by_m_shard.setdefault(m_map[tk], []).append(tk)

    added_bytes_total = 0
    repaired_tensors: list[str] = []

    for m_shard, tkeys in by_m_shard.items():
        m_hdr, m_data_start = _read_safetensors_header(m_shard)
        tail_specs: dict[str, tuple[Path, int, int, int]] = {}
        for tk in tkeys:
            if tk not in m_hdr:
                continue
            b_shard = Path(os.path.realpath(b_map[tk]))
            b_hdr, b_data_start = _read_safetensors_header(b_shard)
            if tk not in b_hdr:
                continue
            m_info = m_hdr[tk]
            b_info = b_hdr[tk]
            m_shape = list(m_info.get("shape") or [])
            b_shape = list(b_info.get("shape") or [])
            if (
                len(m_shape) != 2
                or len(b_shape) != 2
                or m_shape[1] != b_shape[1]
                or m_info.get("dtype") != b_info.get("dtype")
                or m_shape[0] >= b_shape[0]
            ):
                continue
            b_s, b_e = int(b_info["data_offsets"][0]), int(b_info["data_offsets"][1])
            m_s, m_e = int(m_info["data_offsets"][0]), int(m_info["data_offsets"][1])
            row_bytes = (b_e - b_s) // int(b_shape[0])
            if (b_e - b_s) != int(b_shape[0]) * row_bytes or (m_e - m_s) != int(m_shape[0]) * row_bytes:
                continue
            tail_file_off = b_data_start + b_s + int(m_shape[0]) * row_bytes
            tail_byte_len = (int(b_shape[0]) - int(m_shape[0])) * row_bytes
            tail_specs[tk] = (b_shard, tail_file_off, tail_byte_len, int(b_shape[0]))

        if not tail_specs:
            continue

        ordered_items = sorted(
            ((k, v) for k, v in m_hdr.items() if k != "__metadata__"),
            key=lambda kv: int(kv[1]["data_offsets"][0]),
        )
        new_hdr: dict[str, Any] = {}
        if "__metadata__" in m_hdr:
            new_hdr["__metadata__"] = m_hdr["__metadata__"]

        cur_off = 0
        copy_plan: list[tuple[int, int, tuple[Path, int, int] | None]] = []
        for k, v in ordered_items:
            old_s, old_e = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            old_len = old_e - old_s
            if k in tail_specs:
                b_shard, tail_off, tail_len, new_rows = tail_specs[k]
                new_len = old_len + tail_len
                new_hdr[k] = {
                    "dtype": v["dtype"],
                    "shape": [new_rows, int(v["shape"][1])],
                    "data_offsets": [cur_off, cur_off + new_len],
                }
                copy_plan.append((m_data_start + old_s, old_len, (b_shard, tail_off, tail_len)))
                cur_off += new_len
                added_bytes_total += tail_len
                repaired_tensors.append(k)
            else:
                new_hdr[k] = {
                    "dtype": v["dtype"],
                    "shape": v["shape"],
                    "data_offsets": [cur_off, cur_off + old_len],
                }
                copy_plan.append((m_data_start + old_s, old_len, None))
                cur_off += old_len

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        pad_n = (8 - (len(hdr_bytes) % 8)) % 8
        if pad_n:
            hdr_bytes += b" " * pad_n

        tmp_shard = m_shard.with_name(f".{m_shard.name}.vocab_repair.tmp")
        chunk_sz = 8 * 1024 * 1024
        with open(m_shard, "rb") as rf, open(tmp_shard, "wb") as wf:
            wf.write(struct.pack("<Q", len(hdr_bytes)))
            wf.write(hdr_bytes)
            for src_off, src_len, extra_tail in copy_plan:
                rf.seek(src_off)
                rem = src_len
                while rem > 0:
                    buf = rf.read(min(chunk_sz, rem))
                    if not buf:
                        raise IOError(f"Unexpected EOF reading {m_shard} at {src_off}")
                    wf.write(buf)
                    rem -= len(buf)
                if extra_tail is not None:
                    b_sh_p, t_off, t_len = extra_tail
                    with open(b_sh_p, "rb") as bf:
                        bf.seek(t_off)
                        t_buf = bf.read(t_len)
                        if len(t_buf) != t_len:
                            raise IOError(f"Unexpected EOF reading tail rows from {b_sh_p}")
                        wf.write(t_buf)
        os.replace(tmp_shard, m_shard)

    if not repaired_tensors:
        return {"repaired": False, "vocabSize": m_vocab}

    if "vocab_size" in m_cfg or not any(isinstance(m_cfg.get(sk), dict) for sk in ("text_config", "language_config", "llm_config")):
        m_cfg["vocab_size"] = b_vocab
    for sub_k in ("text_config", "language_config", "llm_config"):
        if isinstance(m_cfg.get(sub_k), dict) and "vocab_size" in m_cfg[sub_k]:
            m_cfg[sub_k]["vocab_size"] = b_vocab
    m_cfg_p.write_text(json.dumps(m_cfg, indent=2) + "\n", encoding="utf-8")

    idx_p = Path(merged_dir) / "model.safetensors.index.json"
    if idx_p.is_file():
        try:
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            if isinstance(idx_obj.get("metadata"), dict) and "total_size" in idx_obj["metadata"]:
                idx_obj["metadata"]["total_size"] = int(idx_obj["metadata"]["total_size"]) + added_bytes_total
                idx_p.write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError):
            pass

    if hf_vol is not None:
        try:
            hf_vol.commit()
        except Exception:
            pass

    print(
        f"{log_prefix} Repaired merged checkpoint vocab_size {m_vocab} -> {b_vocab} "
        f"({repaired_tensors}, +{added_bytes_total}B tail restored for DFlash2 mask_token_id!).",
        flush=True,
    )
    return {
        "repaired": True,
        "previousVocabSize": m_vocab,
        "newVocabSize": b_vocab,
        "repairedTensors": repaired_tensors,
    }


def resolve_cached_model_dir(
    model_repo: str,
    hf_vol: Any | None = None,
    *,
    hf_token: str = "",
    download_if_missing: bool = False,
    stage_nvme_single_gpu: bool = False,
    tp_size: int = 1,
    lora_name: str = "",
    prefer_sharded_state: bool = True,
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
        os.environ.setdefault("HF_XET_CACHE", "/tmp/hf_xet_cache")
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

    base_snapshot_dir = local_model_dir
    if serving_merged and merged_dir is not None:
        base_snap_p = Path(base_snapshot_dir)
        repair_merged_vocab_tail_from_base(merged_dir, base_snap_p, hf_vol=hf_vol, log_prefix=log_prefix)
        # Backfill VLM image/video processor configs from cached base snapshot if an older merged
        # checkpoint (`MuseGlimmerForConditionalGeneration`, etc.) was exported without them.
        if base_snap_p.is_dir():
            backfilled_proc: list[str] = []
            for proc_fn in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
                src_pf = base_snap_p / proc_fn
                dst_pf = merged_dir / proc_fn
                if src_pf.is_file() and not dst_pf.is_file():
                    try:
                        shutil.copy2(src_pf, dst_pf)
                        backfilled_proc.append(proc_fn)
                    except OSError:
                        pass
            if backfilled_proc and hf_vol is not None:
                try:
                    hf_vol.commit()
                except Exception:
                    pass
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

    load_format = ""
    if prefer_sharded_state and not serving_lora:
        sharded_dir = resolve_sharded_state_dir(local_model_dir, model_repo, tp_size, lora_name=eff_lora if serving_merged else "")
        if sharded_dir is not None:
            local_model_dir = str(sharded_dir)
            load_format = "sharded_state"
            print(f"{log_prefix} Using pre-sliced TP={tp_size} sharded_state checkpoint: {sharded_dir}", flush=True)

    return {
        "local_model_dir": local_model_dir,
        "cached_offline": cached_offline,
        "hf_cache_ms": hf_cache_ms,
        "serving_merged": serving_merged,
        "serving_lora": serving_lora,
        "lora_name": eff_lora,
        "merged_dir": str(merged_dir) if serving_merged and merged_dir else "",
        "load_format": load_format,
    }


def align_draft_config_max_position_embeddings(
    draft_dir: str | Path | None,
    target_ctx_len: int,
    *,
    log_prefix: str = "[baffle-modal]",
) -> dict[str, Any]:
    """Raise an NVMe-staged SWA + NoPE speculative drafter's `max_position_embeddings` (e.g. `DFlash2`
    `131,072 -> 1,048,576`) so vLLM's `DraftModelSpeculatorConfig.max_model_len` does NOT clamp 1M target context!

    Why this is architecturally exact for `RicursiveDFlash2Model`:
      - Layers 0..3 use `sliding_attention` (`sliding_window=4096`) with standard dynamic FP32 RoPE (`theta=10000`),
        so relative attention offsets stay strictly `<= 4096` while `cos_sin_cache` expands to `[1048576, 128]` (~256 MiB).
      - Layer 4 uses `_NoRope` (`no_rope_layers=[4]`), which applies zero positional rotation.
      - Because `no_rope_layers` is non-empty, vLLM's `_rope_only_sizes_cache()` returns `False` and refuses to
        auto-raise `draft.max_position_embeddings` unless `config.json` itself declares `>= target_ctx_len`.
    """
    if not draft_dir or int(target_ctx_len or 0) <= 0:
        return {"patched": False, "reason": "no_draft_or_ctx"}
    d_path = Path(draft_dir)
    cfg_p = d_path / "config.json"
    if not cfg_p.is_file():
        return {"patched": False, "reason": "missing_config_json"}
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"patched": False, "reason": "unreadable_config_json"}

    cur_max = int(cfg.get("max_position_embeddings") or 0)
    if cur_max >= target_ctx_len:
        return {"patched": False, "maxPositionEmbeddings": cur_max}

    has_swa_nope = bool(cfg.get("no_rope_layers")) and bool(cfg.get("sliding_window") or cfg.get("use_sliding_window"))
    is_writable_nvme = str(d_path).startswith("/tmp/") or os.environ.get("BAFFLE_PATCH_DRAFT_CTX_INPLACE") == "1"
    if not has_swa_nope:
        return {"patched": False, "reason": "not_swa_nope_drafter", "maxPositionEmbeddings": cur_max}
    if not is_writable_nvme:
        return {"patched": False, "reason": "readonly_volume_path", "maxPositionEmbeddings": cur_max}

    cfg["max_position_embeddings"] = int(target_ctx_len)
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(
        f"{log_prefix} Extended DFlash2 SWA+NoPE draft max_position_embeddings {cur_max} -> {target_ctx_len} (1M speculative ctx unlocked).",
        flush=True,
    )
    return {"patched": True, "previousMaxPositionEmbeddings": cur_max, "maxPositionEmbeddings": int(target_ctx_len)}


def should_enable_speculative_drafter(
    family_spec: ModelFamilySpec,
    *,
    total_cluster_vram_gib: int,
    serving_lora: bool = False,
    disable_speculative: bool = False,
) -> bool:
    """Return True when `family_spec.speculative_draft_repo` should be co-loaded in `vllm serve`.

    Uses `family_spec.speculative_min_vram_gib` (`90` GiB on `Muse-Glimmer-1.5-30B` + `5.5 GB` DFlash2,
    `180` GiB on `Ripple-65B-Preview` + `8.1 GB` DFlash2) so `1xB200` (`probe_gpu_cluster -> 178 GiB`)
    and `1xH200` (`141 GiB`) automatically enable `DFlash2 (k=15)` on Glimmer while keeping 65B+DFlash2
    gated to `1xB300` / `2xB200`. Unmerged PEFT `--enable-lora` remains excluded (`serving_lora=True`).
    """
    if disable_speculative or serving_lora or not getattr(family_spec, "speculative_draft_repo", None):
        return False
    min_vram = int(getattr(family_spec, "speculative_min_vram_gib", 180) or 180)
    return int(total_cluster_vram_gib or 0) >= min_vram


def resolve_cached_draft_model_dir(
    draft_repo: str | None,
    *,
    lora_name: str = "",
    draft_checkpoint: str = "",
    stage_nvme: bool = True,
    log_prefix: str = "[baffle-modal]",
) -> str | None:
    """Resolve & NVMe-stage an auxiliary speculative draft checkpoint into `/tmp/draft_model_nvme`!

    Resolution precedence:
      1. Explicit fine-tuned Volume drafter `/cache/dflash/<draft_checkpoint>` (if `draft_checkpoint` passed)
      2. Paired fine-tuned Volume drafter `/cache/dflash/<lora_name>` (e.g. `DFlash2` aligned to `ripple65b_instruct_tx_64k_v4`!)
      3. Cached HuggingFace drafter `/cache/hf/.baffle_cached_<sha>` (`ricursiveAI/Ripple-65B-Preview-DFlash2`)
    """
    cand: str = ""
    for slug in (draft_checkpoint.strip(), lora_name.strip()):
        if not slug:
            continue
        vol_dflash = Path(f"/cache/dflash/{slug}")
        if (vol_dflash / "config.json").is_file() and any(vol_dflash.glob("*.safetensors")):
            cand = str(vol_dflash)
            print(f"{log_prefix} Matched fine-tuned Volume DFlash2 drafter: {vol_dflash}", flush=True)
            break

    if not cand:
        if not draft_repo:
            return None
        slug_hash = hashlib.sha256(draft_repo.encode("utf-8")).hexdigest()[:16]
        marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")
        if not marker.is_file():
            return None
        cand = marker.read_text(encoding="utf-8").strip()

    if not cand or not Path(cand).is_dir():
        return None
    if stage_nvme:
        nvme_draft_dir = Path("/tmp/draft_model_nvme")
        nvme_parent = nvme_draft_dir.parent
        nvme_parent.mkdir(parents=True, exist_ok=True)
        draft_bytes = measure_directory_bytes(Path(cand))
        try:
            free_nvme = shutil.disk_usage(nvme_parent).free
        except OSError:
            free_nvme = 0
        if 0 < draft_bytes <= (free_nvme - 16 * (1024**3)):
            stage_dir_to_nvme_parallel(Path(cand), nvme_draft_dir, workers=8, log_prefix=f"{log_prefix} [draft]")
            return str(nvme_draft_dir)
    return cand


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
    if getattr(family_spec, "allow_long_max_model_len", False) or getattr(family_spec, "speculative_draft_repo", None):
        vllm_env.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    variant = select_worker_variant(family_spec)
    needs_nightly_jit_nvcc = bool(variant == "nightly" and sm_tag and sm_tag not in ("sm100", "sm120"))
    if needs_nightly_jit_nvcc:
        vllm_env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    if variant == "nemochonk":
        # Force Python frontend (`VLLM_USE_RUST_FRONTEND=0`) and auto-register `tokenizer_mode="baffle_mistral"` +
        # `renderer_mode="baffle_mistral"` via `sitecustomize.py` so `baffle_nemochonk_v15.jinja` compiles to exact Tekken v15 IDs!
        vllm_env["BAFFLE_ENABLE_NEMOCHONK_RENDERER"] = "1"
        vllm_env["VLLM_USE_RUST_FRONTEND"] = "0"
        vllm_env.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
        try:
            hook_dir = install_nemochonk_sitecustomize_hook()
            repo_parent = str(Path(__file__).resolve().parents[1])
            prev_py = vllm_env.get("PYTHONPATH", "")
            py_parts = [str(hook_dir), repo_parent, *([prev_py] if prev_py else [])]
            vllm_env["PYTHONPATH"] = ":".join(dict.fromkeys(p for p in py_parts if p))
        except OSError:
            pass
        if setup_cuda_fn is not None and not nvcc_path.is_file():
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
    elif variant == "qwen4":
        # Auto-register `tokenizer_mode="baffle_qwen4"` + `renderer_mode="baffle_qwen4"` via `sitecustomize.py`
        # on the Python frontend (`VLLM_USE_RUST_FRONTEND=0`) so `baffle_qwen4.jinja` compiles directly into
        # segment-exact `Qwen4ChatEncoder` `tiktoken` IDs (opt-out via `BAFFLE_RAW_QWEN4_TOKENIZER=1`).
        raw_qwen4_tok = os.environ.get("BAFFLE_RAW_QWEN4_TOKENIZER", "").strip().lower() in ("1", "true", "yes")
        if raw_qwen4_tok:
            vllm_env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
        else:
            vllm_env["BAFFLE_ENABLE_QWEN4_RENDERER"] = "1"
            vllm_env["VLLM_USE_RUST_FRONTEND"] = "0"
            try:
                hook_dir = install_qwen4_sitecustomize_hook()
                repo_parent = str(Path(__file__).resolve().parents[1])
                prev_py = vllm_env.get("PYTHONPATH", "")
                py_parts = [str(hook_dir), repo_parent, *([prev_py] if prev_py else [])]
                vllm_env["PYTHONPATH"] = ":".join(dict.fromkeys(p for p in py_parts if p))
            except OSError:
                pass
        # First start on Blackwell/Hopper can JIT-compile FlashInfer kernels beyond the default 600s ready timeout
        vllm_env.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")
    elif variant == "ergo":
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


CHATML_ATOMIC_STOP_TOKENS: tuple[str, ...] = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")
MUSE_ATOMIC_STOP_TOKENS: tuple[str, ...] = ("<|eot|>", "<|end_of_text|>")


def resolve_chatml_stop_token_ids(
    local_model_dir: str | Path,
    family_spec: ModelFamilySpec,
    *,
    lora_dir: str | Path | None = None,
) -> list[int]:
    """Resolve atomic integer special-token IDs for turn boundaries (`<|im_end|>` / `<|eot|>` / `<|end_of_text|>`).

    Why integer `stop_token_ids` instead of string `stop=["<|im_end|>", ...]`:
      - vLLM's string `stop` list matches *detokenized output substrings*, so whenever a reasoning model
        like `Ripple-65B-Preview` spells literal `` `<|im_end|>` `` out of ordinary subword tokens inside
        `<think>...</think>` or a code block, vLLM halts generation mid-thought with 0 visible reply!
      - On `Muse-Glimmer-1.5`, `<|eom|>` (`200007`) closes intermediate `to=self` / `to=commentary` messages
        within the same assistant turn, so ONLY `<|eot|>` (`200008`) and `<|end_of_text|>` (`200001`) are stop IDs.
    """
    is_muse = family_spec.family == "muse_glimmer"
    is_chatml = (family_spec.instruction_part or "").startswith("<|im_start|>")
    if not (is_chatml or is_muse):
        return []
    target_stop_tokens = MUSE_ATOMIC_STOP_TOKENS if is_muse else CHATML_ATOMIC_STOP_TOKENS

    search_dirs: list[Path] = []
    for cand in (lora_dir, local_model_dir):
        if cand:
            p = Path(cand)
            if p.is_dir() and p not in search_dirs:
                search_dirs.append(p)

    by_token: dict[str, int] = {}
    eos_ids: list[int] = []

    for d in search_dirs:
        tcfg_p = d / "tokenizer_config.json"
        if tcfg_p.is_file():
            try:
                tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
                dec = tcfg.get("added_tokens_decoder")
                if isinstance(dec, dict):
                    for raw_id, meta in dec.items():
                        if not isinstance(meta, dict) or meta.get("special") is False:
                            continue
                        content = meta.get("content")
                        if content in target_stop_tokens and content not in by_token:
                            by_token[content] = int(raw_id)
            except (OSError, ValueError, TypeError):
                pass

        tok_p = d / "tokenizer.json"
        if len(by_token) < len(target_stop_tokens) and tok_p.is_file():
            try:
                tok_obj = json.loads(tok_p.read_text(encoding="utf-8"))
                added = tok_obj.get("added_tokens")
                if isinstance(added, list):
                    for entry in added:
                        if not isinstance(entry, dict) or entry.get("special") is False:
                            continue
                        content = entry.get("content")
                        tid = entry.get("id")
                        if content in target_stop_tokens and isinstance(tid, int) and content not in by_token:
                            by_token[content] = tid
            except (OSError, ValueError, TypeError):
                pass

        for cfg_name in ("generation_config.json", "config.json"):
            cfg_p = d / cfg_name
            if cfg_p.is_file():
                try:
                    cobj = json.loads(cfg_p.read_text(encoding="utf-8"))
                    raw_eos = cobj.get("eos_token_id")
                    if isinstance(raw_eos, int):
                        eos_ids.append(raw_eos)
                    elif isinstance(raw_eos, list):
                        for x in raw_eos:
                            if isinstance(x, int):
                                eos_ids.append(x)
                except (OSError, ValueError, TypeError):
                    pass

    ordered: list[int] = []
    for tok_name in target_stop_tokens:
        tid = by_token.get(tok_name)
        if tid is not None and tid >= 0 and tid not in ordered:
            ordered.append(tid)
    for eid in eos_ids:
        if eid >= 0 and eid not in ordered:
            ordered.append(eid)
    return ordered


_MUSE_BOUNDARY_TOKENS: tuple[str, ...] = ("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>")
_MUSE_SELF_HOLDBACK_TOKENS: tuple[str, ...] = (*_MUSE_BOUNDARY_TOKENS, "<|message|>")
_MUSE_BARE_SWITCH_RE = re.compile(r"to=([^\s<]+)<\|message\|>")
_MUSE_TAIL_TO_PREFIX_RE = re.compile(r"(?:^|\s)(?:t|to|to=[^\s<]*)$")


def muse_prompt_initial_recipient(
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_effort: Any = None,
) -> str | None:
    """Return the pre-opened Muse recipient channel (`'self'`, `'user'`, or `None`) in `baffle_muse_glimmer.jinja`."""
    kw = chat_template_kwargs if isinstance(chat_template_kwargs, dict) else {}
    if kw.get("prefill_thinking") and kw.get("continue_thinking") and not kw.get("prefill_assistant"):
        return "self"
    if kw.get("prefill_thinking") or kw.get("prefill_assistant"):
        return "user"
    if kw.get("enable_thinking") is False:
        return "user"
    eff_re = kw.get("reasoning_effort") if kw.get("reasoning_effort") is not None else reasoning_effort
    if eff_re is not None:
        _, zero_cot = normalize_muse_glimmer_reasoning_effort(eff_re)
        if zero_cot and kw.get("enable_thinking") is not True:
            return "user"
    return None


def muse_prompt_preopens_user_channel(
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_effort: Any = None,
) -> bool:
    """Return True when `baffle_muse_glimmer.jinja` pre-opens `<|start|>assistant to=user<|message|>`."""
    return muse_prompt_initial_recipient(chat_template_kwargs, reasoning_effort) == "user"


def _partial_marker_holdback(text: str, markers: tuple[str, ...]) -> int:
    hold = 0
    for marker in markers:
        max_k = min(len(text), len(marker) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(marker[:k]):
                if k > hold:
                    hold = k
                break
    return hold


def _could_be_muse_header_prefix(s: str) -> bool:
    """Return True if `s` could still be an in-flight Muse header prefix before `<|message|>`."""
    cur = s.lstrip()
    if not cur:
        return True
    if len(cur) > 96 or "\n" in cur:
        return False
    for tok in ("<|eom|>", "<|eot|>", "<|end_of_text|>"):
        if tok.startswith(cur):
            return True
    if "<|start|>".startswith(cur):
        return True
    if cur.startswith("<|start|>"):
        cur = cur[len("<|start|>") :].lstrip()
        if not cur:
            return True
    if "assistant".startswith(cur):
        return True
    if cur.startswith("assistant"):
        rest = cur[len("assistant") :]
        if not rest or rest[0].isspace() or rest.startswith("<"):
            cur = rest.lstrip()
            if not cur:
                return True
    if "to=".startswith(cur):
        return True
    if cur.startswith("to="):
        m_rec = re.match(r"^to=[^\s<]*", cur)
        cur = cur[m_rec.end() :].lstrip() if m_rec else ""
        if not cur:
            return True
    return "<|message|>".startswith(cur)


def _format_rescued_muse_tool_channel(recipient: str, raw_body: str) -> str:
    body = (raw_body or "").strip()
    if not body:
        return ""
    if "```bf_ops" in body or "```da_ops" in body or "<tool_call>" in body or "<atem:invoke" in body:
        return body
    clean_rec = recipient.strip()
    short_rec = clean_rec.split(".")[-1].lower()
    if "<atem:parameter" in body:
        return f'<atem:function_calls>\n<atem:invoke name="{clean_rec}">\n{body}\n</atem:invoke>\n</atem:function_calls>'
    if short_rec in ("bf_ops", "da_ops") and body.startswith(("{", "[")):
        return f"```bf_ops\n{body}\n```"
    if body.startswith("{"):
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                return f"<tool_call>{json.dumps({'name': clean_rec, 'arguments': parsed}, ensure_ascii=False)}</tool_call>"
        except ValueError:
            pass
    if short_rec in ("bash", "sh", "shell", "terminal", "exec_command", "run_command", "execute_bash"):
        return f"<tool_call>{json.dumps({'name': 'bash', 'arguments': {'cmd': body}}, ensure_ascii=False)}</tool_call>"
    if short_rec in ("python", "python3", "code_execution", "execute_code", "execute_python", "run_python"):
        return f"<tool_call>{json.dumps({'name': 'python', 'arguments': {'code': body}}, ensure_ascii=False)}</tool_call>"
    return body


class MuseChannelStreamSplitter:
    """Lossless in-band streaming splitter for Meta `Muse-Glimmer-1.5` (`skip_special_tokens=False`).

    Replaces vLLM's `--reasoning-parser muse` so Baffle:
      1. Avoids vLLM's `[vllm.py:2335]` `reasoning_token_ids` auto-init warning.
      2. Preserves 100% of tokens on `:nocot`, `[EMPTY_THINKING_TURN]`, and `prefill_thinking` turns
         where `<|start|>assistant to=user<|message|>` is pre-opened in the prompt (`initial_recipient='user'`).
      3. Rescues non-`user` tool recipient channels (`to=bash<|message|>...`, `to=code_execution<|message|>...`,
         or `bad_words`-clipped `<atem:parameter>` blocks) into `<tool_call>` / `<atem:function_calls>` envelopes
         that `extractBfOps` transpiles directly into `bf_ops`!
    """

    def __init__(self, *, initial_recipient: str | None = None) -> None:
        self.recipient: str | None = initial_recipient
        self._check_redundant_initial_hdr: bool = initial_recipient == "user"
        self.saw_native_reasoning: bool = False
        self.buf: str = ""
        self._last_visible_ended_nl: bool = True
        self._needs_visible_sep: bool = False

    def _emit_visible(self, out: list[tuple[str, str]], text: str) -> None:
        if not text:
            return
        if self._needs_visible_sep:
            self._needs_visible_sep = False
            if not self._last_visible_ended_nl and not text.startswith("\n"):
                text = "\n\n" + text
        self._last_visible_ended_nl = text.endswith("\n")
        out.append(("text", text))

    def _find_earliest_boundary(self, *, allow_bare_switch: bool) -> tuple[int, int, bool]:
        best_idx = -1
        best_len = 0
        best_keep = False
        for tok in _MUSE_BOUNDARY_TOKENS:
            pos = self.buf.find(tok)
            if pos != -1 and (best_idx == -1 or pos < best_idx):
                best_idx = pos
                best_len = len(tok)
                best_keep = False
        if allow_bare_switch:
            m_sw = _MUSE_BARE_SWITCH_RE.search(self.buf)
            if m_sw is not None and (best_idx == -1 or m_sw.start() < best_idx):
                best_idx = m_sw.start()
                best_len = 0
                best_keep = True
        return best_idx, best_len, best_keep

    def push(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        self.buf += chunk
        out: list[tuple[str, str]] = []

        while self.buf:
            if self.recipient is None:
                # Strip any leading turn/message close tokens between channels
                stripped_any = False
                for lead_tok in ("<|eom|>", "<|eot|>", "<|end_of_text|>"):
                    if self.buf.startswith(lead_tok):
                        self.buf = self.buf[len(lead_tok) :]
                        stripped_any = True
                        break
                if stripped_any:
                    continue

                msg_idx = self.buf.find("<|message|>")
                if msg_idx != -1:
                    hdr = self.buf[:msg_idx]
                    self.buf = self.buf[msg_idx + len("<|message|>") :]
                    m_rec = re.search(r"to=([^\s<]+)", hdr)
                    self.recipient = m_rec.group(1).strip() if m_rec else "self"
                    continue

                if _could_be_muse_header_prefix(self.buf):
                    break

                # Fallback if model emitted unframed visible text directly without `<|message|>`
                self.recipient = "user"
                continue

            # Optional one-time guard when `to=user<|message|>` was pre-opened in the prompt:
            # if the model redundantly re-emits `to=user<|message|>` at byte 0, strip it cleanly.
            if self._check_redundant_initial_hdr:
                ls = self.buf.lstrip()
                if not ls:
                    break
                cand_hdr = "to=user<|message|>"
                if cand_hdr.startswith(ls):
                    if len(ls) < len(cand_hdr):
                        break
                    self.buf = ls[len(cand_hdr) :]
                    self._check_redundant_initial_hdr = False
                    continue
                self._check_redundant_initial_hdr = False

            is_self = self.recipient == "self"
            is_visible_stream = self.recipient in ("user", "commentary")
            is_dev = self.recipient == "developer"

            b_idx, b_len, keep_boundary = self._find_earliest_boundary(allow_bare_switch=is_self)
            if b_idx != -1:
                seg = self.buf[:b_idx]
                self.buf = self.buf[b_idx:] if keep_boundary else self.buf[b_idx + b_len :]
                if is_self:
                    if seg:
                        out.append(("thinking", seg))
                elif is_visible_stream:
                    if seg:
                        self._emit_visible(out, seg)
                    if not self._last_visible_ended_nl:
                        self._needs_visible_sep = True
                elif not is_dev:
                    rescued = _format_rescued_muse_tool_channel(self.recipient, seg)
                    if rescued:
                        self._emit_visible(out, rescued)
                        if not self._last_visible_ended_nl:
                            self._needs_visible_sep = True
                self.recipient = None
                continue

            # No complete closing boundary yet:
            if not (is_self or is_visible_stream or is_dev):
                # Buffer non-standard `to=<tool>` body until `<|eom|>` / `<|eot|>` / `flush()`
                break

            hold_markers = _MUSE_SELF_HOLDBACK_TOKENS if is_self else _MUSE_BOUNDARY_TOKENS
            hold = _partial_marker_holdback(self.buf, hold_markers)
            safe_end = len(self.buf) - hold
            if is_self and safe_end > 0:
                m_tail = _MUSE_TAIL_TO_PREFIX_RE.search(self.buf[:safe_end])
                if m_tail is not None:
                    safe_end = m_tail.start()
            if safe_end <= 0:
                break
            emit_seg = self.buf[:safe_end]
            self.buf = self.buf[safe_end:]
            if is_self:
                out.append(("thinking", emit_seg))
            elif is_visible_stream:
                self._emit_visible(out, emit_seg)
            # `developer` channel is intentionally dropped
            break

        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        rem = self.buf
        self.buf = ""
        for trail_tok in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
            if rem.endswith(trail_tok):
                rem = rem[: -len(trail_tok)]
        if not rem:
            return []
        out: list[tuple[str, str]] = []
        if self.recipient is None:
            if not _could_be_muse_header_prefix(rem):
                self._emit_visible(out, rem)
        elif self.recipient == "self":
            out.append(("thinking", rem))
        elif self.recipient in ("user", "commentary"):
            self._emit_visible(out, rem)
        elif self.recipient != "developer":
            rescued = _format_rescued_muse_tool_channel(self.recipient, rem)
            if rescued:
                self._emit_visible(out, rescued)
        self.recipient = None
        return out


def split_muse_channel_completion(
    raw_text: str,
    *,
    initial_recipient: str | None = None,
) -> tuple[str, str]:
    """Batch helper splitting a non-streaming Muse completion (`skip_special_tokens=False`) into `(thinking, content)`."""
    sp = MuseChannelStreamSplitter(initial_recipient=initial_recipient)
    think_parts: list[str] = []
    text_parts: list[str] = []
    for kind, delta in [*sp.push(raw_text or ""), *sp.flush()]:
        if kind == "thinking":
            think_parts.append(delta)
        elif kind == "text":
            text_parts.append(delta)
    return "".join(think_parts).strip(), "".join(text_parts).strip()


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
        cpu_offload_gb = 28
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


_DSV41_HF_TO_CKPT_SUBSTR: tuple[tuple[str, str], ...] = (
    (".self_attn.q_a_proj.", ".attn.wq_a."),
    (".self_attn.q_b_proj.", ".attn.wq_b."),
    (".self_attn.kv_a_proj_with_mqa.", ".attn.wkv."),
    (".self_attn.o_a_proj.", ".attn.wo_a."),
    (".self_attn.o_proj.", ".attn.wo_b."),
    (".mlp.shared_experts.gate_proj.", ".ffn.shared_experts.w1."),
    (".mlp.shared_experts.up_proj.", ".ffn.shared_experts.w3."),
    (".mlp.shared_experts.down_proj.", ".ffn.shared_experts.w2."),
    (".mlp.shared_expert.gate_proj.", ".ffn.shared_experts.w1."),
    (".mlp.shared_expert.up_proj.", ".ffn.shared_experts.w3."),
    (".mlp.shared_expert.down_proj.", ".ffn.shared_experts.w2."),
    (".mlp.gate_proj.", ".ffn.w1."),
    (".mlp.up_proj.", ".ffn.w3."),
    (".mlp.down_proj.", ".ffn.down_proj."),
)


def remap_deepseek_v41_lora_tensor_key(key: str) -> str:
    """Translate an Unsloth/HF PEFT `DeepseekV41ForCausalLM` tensor key into the native
    `DeepSeek-V4.1` checkpoint namespace expected by vLLM's `DeepseekV41ForCausalLM`
    (`vllm/models/deepseek_v41/nvidia/vl_model.py` -> `hf_to_vllm_mapper`).

    Why this is required (`CP-4` live `4xB200` finding):
      - HF/Unsloth wraps `DeepseekV41` using Llama/V3-style module paths:
        `base_model.model.model.layers.{i}.self_attn.{q_a_proj,q_b_proj}` and
        `base_model.model.model.layers.{i}.mlp.shared_experts.{gate_proj,up_proj,down_proj}`.
      - vLLM's native `DeepseekV41ForCausalLM` builds `language_model.model.layers.{i}.attn.{fused_wqa_wkv,wq_b}`
        and `ffn.shared_experts.{gate_up_proj,down_proj}`, and its `hf_to_vllm_mapper` maps from
        DeepSeek-V4.1's raw checkpoint namespace (`layers.{i}.attn.{wq_a,wkv,wq_b}`,
        `layers.{i}.ffn.shared_experts.{w1,w2,w3}` -> `down_proj`).
    """
    out = key
    if out.startswith("base_model.model.model.layers."):
        out = "base_model.model.layers." + out[len("base_model.model.model.layers.") :]
    elif out.startswith("model.model.layers."):
        out = "model.layers." + out[len("model.model.layers.") :]
    for old_sub, new_sub in _DSV41_HF_TO_CKPT_SUBSTR:
        if old_sub in out:
            out = out.replace(old_sub, new_sub)
            break
    return out


def _is_deepseek_v41_native_vllm_arch(local_model_dir: str | Path, model_repo: str, family_spec: ModelFamilySpec) -> bool:
    if family_spec.family != "deepseek_frontier":
        return False
    cfg_p = Path(local_model_dir) / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            mtype = str(cfg.get("model_type") or "").lower()
            archs = [str(a) for a in (cfg.get("architectures") or [])]
            return mtype in ("deepseek_v4", "deepseek_v4_text", "deepseek_v41", "deepseek_v41_text") or any(
                "DeepseekV4" in a for a in archs
            )
        except (OSError, ValueError):
            pass
    low_repo = model_repo.lower()
    return "deepseek-v4" in low_repo


def stage_vllm_compatible_lora_dir(
    *,
    lora_dir: Path,
    lora_name: str,
    local_model_dir: str | Path,
    model_repo: str,
    family_spec: ModelFamilySpec,
    staging_root: Path = Path("/tmp/baffle_vllm_loras"),
    log_prefix: str = "[baffle-modal]",
) -> Path:
    """Zero-copy-payload NVMe LoRA adapter normalizer for vLLM `--enable-lora`.

    For `DeepseekV41ForCausalLM` (`deepseek_v41`), rewrites ONLY the JSON header of
    `adapter_model.safetensors` (8-byte aligned, preserving raw BF16/FP32 tensor buffers
    and `data_offsets` byte-for-byte in <0.15s) + `adapter_config.json["target_modules"]`
    into `/tmp/baffle_vllm_loras/<lora_name>`, leaving `/cache/loras/<lora_name>` intact
    for HF/PEFT `--resume` and `--opd-self` training!
    """
    if not _is_deepseek_v41_native_vllm_arch(local_model_dir, model_repo, family_spec):
        return lora_dir

    sf_src = lora_dir / "adapter_model.safetensors"
    acfg_src = lora_dir / "adapter_config.json"
    if not sf_src.is_file() or not acfg_src.is_file():
        return lora_dir

    try:
        with open(sf_src, "rb") as fh:
            len_bytes = fh.read(8)
            if len(len_bytes) < 8:
                return lora_dir
            old_hlen = struct.unpack("<Q", len_bytes)[0]
            old_hdr = json.loads(fh.read(old_hlen).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return lora_dir

    tensor_keys = [k for k in old_hdr.keys() if k != "__metadata__"]
    remapped_map = {k: remap_deepseek_v41_lora_tensor_key(k) for k in tensor_keys}
    needs_tensor_remap = any(new_k != old_k for old_k, new_k in remapped_map.items())

    try:
        acfg = json.loads(acfg_src.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return lora_dir

    # Compute exact vLLM post-mapper leaf `target_modules` present in the adapter tensors
    # (`wq_a`, `wq_b`, `wkv`, `wo_b`, `w1`, `w3`, `down_proj`).
    vllm_leaf_targets: set[str] = set()
    for new_k in remapped_map.values():
        parts = new_k.split(".")
        if len(parts) >= 3 and parts[-2] in ("lora_A", "lora_B"):
            leaf = parts[-3]
            if leaf == "w2" and ".shared_experts.w2." in new_k:
                vllm_leaf_targets.add("down_proj")
            else:
                vllm_leaf_targets.add(leaf)

    cur_targets = acfg.get("target_modules")
    sorted_vllm_targets = sorted(vllm_leaf_targets)
    base_path_str = str(acfg.get("base_model_name_or_path") or "")
    needs_cfg_remap = (
        needs_tensor_remap
        or (sorted_vllm_targets and cur_targets != sorted_vllm_targets)
        or base_path_str.startswith(("/__modal/", "/tmp/"))
    )
    if not needs_cfg_remap:
        return lora_dir

    dst_dir = staging_root / lora_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    # 1. Rewrite 8-byte-aligned `adapter_model.safetensors` header while streaming raw tensor bytes untouched
    new_hdr: dict[str, Any] = {}
    if "__metadata__" in old_hdr:
        new_hdr["__metadata__"] = old_hdr["__metadata__"]
    for old_k, meta_val in old_hdr.items():
        if old_k == "__metadata__":
            continue
        new_hdr[remapped_map[old_k]] = meta_val

    raw_hdr_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (8 - (len(raw_hdr_bytes) % 8)) % 8
    padded_hdr_bytes = raw_hdr_bytes + (b" " * pad_len)

    sf_dst = dst_dir / "adapter_model.safetensors"
    with open(sf_src, "rb") as src_f, open(sf_dst, "wb") as dst_f:
        src_f.seek(8 + old_hlen)
        dst_f.write(struct.pack("<Q", len(padded_hdr_bytes)))
        dst_f.write(padded_hdr_bytes)
        shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)

    # 2. Write normalized `adapter_config.json` and copy companion tokenizer / template files
    new_acfg = dict(acfg)
    if sorted_vllm_targets:
        new_acfg["target_modules"] = sorted_vllm_targets
    if base_path_str.startswith(("/__modal/", "/tmp/")):
        new_acfg["base_model_name_or_path"] = model_repo
    (dst_dir / "adapter_config.json").write_text(json.dumps(new_acfg, indent=2) + "\n", encoding="utf-8")

    for extra_fn in (
        "chat_template.jinja",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ):
        src_extra = lora_dir / extra_fn
        if src_extra.is_file():
            shutil.copy2(src_extra, dst_dir / extra_fn)

    print(
        f"{log_prefix} Staged vLLM DeepSeek-V4.1 LoRA '{lora_name}' -> {dst_dir} "
        f"({len(tensor_keys)} tensors, target_modules={sorted_vllm_targets})",
        flush=True,
    )
    return dst_dir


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
    draft_model_dir: str | None = None,
    disable_speculative: bool = False,
    enable_batch_speculative: bool = False,
    loop_passes: int = 0,
    fp8_kv: bool = False,
    concurrency: int = 32,
    total_cluster_vram_gib: int = 0,
    max_num_seqs_override: int = 0,
    max_logprobs: int = 0,
    enable_protocol_logits: bool = False,
    chatml_template_path: Path = Path("/tmp/sovereign_chatml.jinja"),
    write_template_file: bool = True,
    gpu_memory_utilization: str | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    kv_cache_dtype: str | None = None,
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
) -> list[str]:
    """Build the canonical `vllm serve` command for both `interactive` and `batch` modes."""
    is_inkling = is_inkling_repo(model_repo)
    is_nemochonk = family_spec.family == "nemochonk_moe"
    is_qwen4 = family_spec.family == "qwen4_moe"
    is_muse_glimmer = family_spec.family == "muse_glimmer"
    # Ultra-lean KV architectures on single-GPU B200/H200 (`NemoChonk` 1-head MLA, `Qwen4` 3:1 GDN+NVFP4 QSA,
    # and `Muse-Glimmer` 39×SWA-2048 + 13×NoPE 2-KV-head GQA = 13 KiB/tok -> 3.4 GiB/seq @ 262k in >110 GiB free KV!)
    has_lean_256k_kv = is_nemochonk or is_qwen4 or (is_muse_glimmer and total_cluster_vram_gib >= 135)
    is_vllm_035_plus = is_nemochonk or is_qwen4

    if mode == "batch":
        eff_gpu_util = "0.93"
        eff_max_seqs = str(min(max(8, concurrency), 16 if is_inkling else 128))
    else:
        eff_gpu_util = "0.96" if ctx_len >= 524288 else "0.92"
        if max_num_seqs_override > 0:
            eff_max_seqs = str(int(max_num_seqs_override))
        elif ctx_len >= 524288 or is_inkling or (
            ctx_len >= 262144 and not has_lean_256k_kv and total_cluster_vram_gib < 400
        ):
            eff_max_seqs = "8"
        elif total_cluster_vram_gib >= 400 and cpu_offload_gb == 0:
            # `4xB200` (712 GiB HBM3e, 5.78M KV slots on DeepSeek-V4.1 MLA / NemoChonk fp8_ds_mla) & `4xB300`:
            # unlock `B=128` concurrent sequences for Multi-Trunk KV-Forest boosting & UltraTerminal rollouts!
            eff_max_seqs = "128"
        elif has_lean_256k_kv:
            # NemoChonk (`fp8_ds_mla`), Qwen4 (`nvfp4` QSA), and Muse-Glimmer (`39×SWA + 13×2KV` = 13 KiB/tok)
            # hold 32+ concurrent 256k sequences natively on a single `1xB200` / `1xH200`!
            eff_max_seqs = "32"
        else:
            eff_max_seqs = "16"

    if gpu_memory_utilization is not None and str(gpu_memory_utilization).strip():
        eff_gpu_util = str(gpu_memory_utilization).strip()
    if max_num_seqs is not None and int(max_num_seqs) > 0:
        eff_max_seqs = str(int(max_num_seqs))

    load_strategy_flags = (
        []
        if is_nemochonk
        else [
            "--safetensors-load-strategy",
            "prefetch",
            "--safetensors-prefetch-num-threads",
            str(
                max(4, 16 // max(1, tp_size))
                if tp_size > 1 and str(local_model_dir).startswith(("/cache/", "/__modal/volumes/"))
                else 16
            ),
        ]
    )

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
        *load_strategy_flags,
        # `vllm >= 0.35` (`Mistral5-NemoChonk-Preview` & `vllm-openai:qwen4`) removed `--disable-flashinfer-autotune`
        # and `--disable-log-requests` (`enable_flashinfer_autotune` & `enable_log_requests` default to `False`).
        *([] if is_vllm_035_plus else ["--disable-flashinfer-autotune"]),
        *([] if not enable_prefix_caching else ["--enable-prefix-caching"]),
        *([] if is_vllm_035_plus else ["--disable-log-requests"]),
        "--disable-uvicorn-access-log",
        *(
            ["--kv-cache-dtype", str(kv_cache_dtype)]
            if kv_cache_dtype and not is_qwen4
            else (["--kv-cache-dtype", "fp8"] if (fp8_kv and not is_qwen4) else [])
        ),
    ]

    if max_num_batched_tokens and int(max_num_batched_tokens) > 0:
        cmd += ["--max-num-batched-tokens", str(int(max_num_batched_tokens))]
    if enforce_eager and cpu_offload_gb == 0:
        cmd += ["--enforce-eager"]

    if is_nemochonk:
        # NemoChonk ships consolidated safetensors + `params.json` + `tekken.json` (v15) with NO HF `config.json`.
        # `baffle_mistral` compiles `baffle_nemochonk_v15.jinja` directly into exact Tekken v15 control token IDs!
        raw_mistral_tok = os.environ.get("BAFFLE_RAW_MISTRAL_TOKENIZER", "").strip().lower() in ("1", "true", "yes")
        cmd += [
            "--tokenizer-mode",
            "mistral" if raw_mistral_tok else "baffle_mistral",
            "--config-format",
            "mistral",
            *(
                ["--load-format", "runai_streamer", "--model-loader-extra-config", json.dumps({"distributed": True})]
                if tp_size > 1
                else ["--load-format", "mistral"]
            ),
        ]
    elif is_qwen4:
        # Qwen4 ships `tiktoken.model` + segment-based `Qwen4ChatEncoder` (`encoding_qwen4.py`).
        # `baffle_qwen4` compiles `baffle_qwen4.jinja` directly into exact segment `tiktoken` IDs while enabling
        # Qwen4's QAT-trained `nvfp4` KV cache, `fp8` QSA indexer cache, and `--language-model-only` (skipping ViT)!
        raw_qwen4_tok = os.environ.get("BAFFLE_RAW_QWEN4_TOKENIZER", "").strip().lower() in ("1", "true", "yes")
        cmd += [
            "--tokenizer-mode",
            "qwen4" if raw_qwen4_tok else "baffle_qwen4",
            "--kv-cache-dtype",
            "fp8" if fp8_kv else "nvfp4",
            "--attention-config.indexer_kv_dtype",
            "fp8",
            "--language-model-only",
        ]

    if cpu_offload_gb > 0:
        # Include BOTH V3/1017 (`q_a_proj`, `kv_a_proj_with_mqa`, `o_proj`) AND native vLLM 0.34+ `DeepseekV41ForCausalLM`
        # (`1214`: `fused_wqa_wkv`, `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`) non-MoE projection names! Without `1214`'s
        # native `attn.*` names, only `embed_tokens`/`lm_head` (~1.8 GiB/rank) matched on `4xH100` (`79.19 GiB`/rank),
        # leaving `76.82 GiB` on GPU and OOMing inside Humming's 1.2 GiB `transform_humming_weight_scale` transpose.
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
            "fused_wqa_wkv",
            "wq_a",
            "wq_b",
            "wkv",
            "wo_a",
            "wo_b",
            "embed_tokens",
            "lm_head",
            "--disable-custom-all-reduce",
            "--enforce-eager",
        ]

    if getattr(family_spec, "requires_expert_parallel", False) and tp_size > 1:
        cmd += ["--enable-expert-parallel"]

    # Ergo, Qwen4, DeepSeek-V4.1, and Ripple/AREX checkpoints ship `generation_config.json` with `temperature: 1.0`,
    # which overrides vLLM defaults unless `--generation-config vllm` is passed.
    if (
        getattr(family_spec, "use_ergo_image", False)
        or getattr(family_spec, "use_qwen4_image", False)
        or getattr(family_spec, "use_nightly_vllm", False)
        or family_spec.family == "deepseek_frontier"
    ):
        cmd += ["--generation-config", "vllm"]

    if family_spec.trust_remote_code:
        cmd += ["--trust-remote-code"]

    lora_attached = False
    lora_supplied_template = False
    if not serving_merged and lora_name and not is_nemochonk:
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
            eff_lora_dir = (
                stage_vllm_compatible_lora_dir(
                    lora_dir=lora_dir,
                    lora_name=lora_name,
                    local_model_dir=local_model_dir,
                    model_repo=model_repo,
                    family_spec=family_spec,
                )
                if write_template_file
                else lora_dir
            )
            cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank), "--lora-modules", f"{lora_name}={eff_lora_dir}"]
    is_ergo = family_spec.family == "ergo_moe"
    uses_deepseek_v41_tpl = family_spec.family == "deepseek_frontier"
    # Three families omit `--chat-template` on the `vllm serve` CLI:
    #   1. NemoChonk renders `baffle_nemochonk_v15.jinja` directly inside `BaffleMistralTokenizer` (`--tokenizer-mode baffle_mistral`).
    #   2. Qwen4 renders `baffle_qwen4.jinja` directly inside `BaffleQwen4Tokenizer` (`--tokenizer-mode baffle_qwen4`) so segment
    #      scaffolding (`allow_special=True`) and message data (`allow_special=False`) match `Qwen4ChatEncoder` token-for-token!
    #   3. Ergo (`VLLM_USE_RUST_FRONTEND=1`) uses `vllm-rs`'s compiled `ErgoChatRenderer` (`<ctrl0>..<ctrl4>`, `<ctrl100>` IDs
    #      with `sanitize_control_tokens`), which hard-fails startup if `--chat-template` or `--tokenizer-mode hf` is passed;
    #      `build_vllm_chat_payload` projects `<harness_mode />`, active-episode CoT scoping, and tail `<turn_mode />` onto `messages`!
    # Every other family receives its co-optimized custom Baffle Jinja template via `--chat-template`.
    desired_serve_tpl = (
        None if (is_nemochonk or is_ergo or is_qwen4) else resolve_baffle_chat_template_for_family(family_spec)
    )
    family_tpl_fname = BAFFLE_CHAT_TEMPLATE_FILENAME_BY_FAMILY.get(family_spec.family, "baffle_sovereign_chatml.jinja")
    eff_tpl_path = (
        Path(f"/tmp/{family_tpl_fname}")
        if chatml_template_path == Path("/tmp/sovereign_chatml.jinja")
        and family_spec.family not in ("ripple_dense", "ripple_instruct")
        else chatml_template_path
    )

    if lora_attached and not is_qwen4 and (Path(f"/cache/loras/{lora_name}") / "chat_template.jinja").is_file():
        lora_tpl_p = Path(f"/cache/loras/{lora_name}") / "chat_template.jinja"
        chosen_lora_tpl = lora_tpl_p
        if write_template_file and desired_serve_tpl:
            try:
                cur_lora_tpl = lora_tpl_p.read_text(encoding="utf-8")
                if uses_deepseek_v41_tpl or "<harness_mode " in cur_lora_tpl:
                    if cur_lora_tpl != desired_serve_tpl:
                        eff_tpl_path.parent.mkdir(parents=True, exist_ok=True)
                        eff_tpl_path.write_text(desired_serve_tpl, encoding="utf-8")
                        chosen_lora_tpl = eff_tpl_path
            except OSError:
                pass
        lora_supplied_template = True
        cmd += ["--chat-template", str(chosen_lora_tpl)]

    if serving_merged and desired_serve_tpl and (Path(local_model_dir) / "chat_template.jinja").is_file():
        merged_tpl_p = Path(local_model_dir) / "chat_template.jinja"
        chosen_merged_tpl = merged_tpl_p
        # Refresh Baffle templates (`<harness_mode `) with latest `desired_serve_tpl` so already-merged
        # Volume checkpoints (`muse_glimmer_30b_bf_ops_v3`, etc.) immediately gain multimodal & CoT upgrades
        # whether staged on `/tmp/model_nvme` or streamed directly from `/cache/merged/...`!
        if write_template_file and desired_serve_tpl:
            try:
                cur_tpl = merged_tpl_p.read_text(encoding="utf-8")
                if (uses_deepseek_v41_tpl or "<harness_mode " in cur_tpl) and cur_tpl != desired_serve_tpl:
                    if str(local_model_dir).startswith("/tmp/"):
                        merged_tpl_p.write_text(desired_serve_tpl, encoding="utf-8")
                        tcfg_nvme = Path(local_model_dir) / "tokenizer_config.json"
                        if tcfg_nvme.is_file():
                            try:
                                tcfg_obj = json.loads(tcfg_nvme.read_text(encoding="utf-8"))
                                if tcfg_obj.get("chat_template") != desired_serve_tpl:
                                    tcfg_obj["chat_template"] = desired_serve_tpl
                                    tcfg_nvme.write_text(
                                        json.dumps(tcfg_obj, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8",
                                    )
                            except (OSError, ValueError):
                                pass
                    else:
                        eff_tpl_path.parent.mkdir(parents=True, exist_ok=True)
                        eff_tpl_path.write_text(desired_serve_tpl, encoding="utf-8")
                        chosen_merged_tpl = eff_tpl_path
            except OSError:
                pass
        lora_supplied_template = True
        cmd += ["--chat-template", str(chosen_merged_tpl)]

    if not lora_supplied_template and desired_serve_tpl:
        if write_template_file:
            try:
                eff_tpl_path.parent.mkdir(parents=True, exist_ok=True)
                eff_tpl_path.write_text(desired_serve_tpl, encoding="utf-8")
            except OSError:
                pass
        cmd += ["--chat-template", str(eff_tpl_path)]

    # CRITICAL FOR MULTIMODAL JINJA TEMPLATES (`Muse-Glimmer-1.5-30B` `<|patch|>` & `<|video|>`):
    # Force `--chat-template-content-format openai` whenever `--chat-template` is active on a multimodal
    # perception-encoder model. Under `"auto"`, if vLLM falls back to `"string"`, it pre-flattens
    # `[{"type": "video_url", ...}]` into `"<|video|>\n..."`, which `baffle_muse_glimmer.jinja`'s `esc()`
    # defangs into `"< |video|>"`, causing `Failed to apply prompt replacement for mm_items['video'][0]` (HTTP 400)!
    if is_muse_glimmer and "--chat-template" in cmd:
        cmd += ["--chat-template-content-format", "openai"]

    mm_disabled_env = os.environ.get("BAFFLE_DISABLE_MULTIMODAL", "").strip().lower() in ("1", "true", "yes")
    if (family_spec.disable_multimodal_images or mm_disabled_env) and not is_inkling and not is_qwen4:
        cmd += ["--limit-mm-per-prompt", '{"image":0}' if is_nemochonk else '{"image":0,"video":0}']
    elif getattr(family_spec, "multimodal_limits_json", None) and not is_inkling and not is_qwen4:
        cmd += [
            "--limit-mm-per-prompt",
            '{"image":0,"video":0}' if mode == "batch" else str(family_spec.multimodal_limits_json),
        ]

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

    # Speculative decoding:
    #   - External auxiliary drafter (`DFlash2` on Ripple-65B-Preview / Muse-Glimmer-1.5-30B): passes `"model": draft_model_dir`
    #   - Built-in checkpoint MTP (`mtp` k=3 on NemoChonk 95B/422B & Qwen4-35B-A3B): ships inside the main safetensors!
    if (
        (mode == "interactive" or enable_batch_speculative)
        and not disable_speculative
        and not lora_attached
        and getattr(family_spec, "speculative_method", None)
        and int(getattr(family_spec, "speculative_num_tokens", 0) or 0) > 0
        and (draft_model_dir or ((is_nemochonk or is_qwen4) and not family_spec.speculative_draft_repo))
    ):
        spec_cfg: dict[str, Any] = {
            "method": family_spec.speculative_method,
            "num_speculative_tokens": int(family_spec.speculative_num_tokens),
        }
        if is_qwen4 and family_spec.speculative_method == "mtp":
            spec_cfg["index_share_for_mtp_iteration"] = True
        if draft_model_dir:
            spec_cfg["model"] = draft_model_dir
        cmd += ["--speculative-config", json.dumps(spec_cfg)]

    if chosen_reasoning_parser:
        cmd += ["--reasoning-parser", chosen_reasoning_parser]

    if getattr(family_spec, "unified_tool_call_parser", None):
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", str(family_spec.unified_tool_call_parser)]

    if max_logprobs and int(max_logprobs) > 0:
        cmd += ["--max-logprobs", str(int(max_logprobs))]

    if enable_protocol_logits:
        cmd += ["--logits-processors", "baffle_modal.protocol_logits:BaffleVllmLogitsProcessor"]

    return cmd


def probe_vllm_protocol_logits_support() -> bool:
    """Return True when the active container's `vllm serve` CLI supports V1 `--logits-processors`."""
    if os.environ.get("BAFFLE_DISABLE_PROTOCOL_LOGITS", "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        import vllm.v1.sample.logits_processor as _lp_mod

        return hasattr(_lp_mod, "LogitsProcessor")
    except Exception:
        return False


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
                "caused by:",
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
            # Include indented Pydantic v2 field detail or Rust `anyhow` cause lines right after `ValidationError:` / `Caused by:`
            if ("validationerror" in low or "caused by:" in low) and idx + 1 < len(tail):
                for look_idx in range(idx + 1, min(idx + 4, len(tail))):
                    nxt = tail[look_idx].strip()
                    if not nxt:
                        continue
                    if nxt not in matched:
                        matched.append(nxt)
                    if "validationerror" in low:
                        break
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
    min_p: float | None = None,
    top_k: int | None = None,
    typical_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    seed: int | None = None,
    bad_words: list[str] | None = None,
    allow_native_tools: bool = False,
    stop_token_ids: list[int] | tuple[int, ...] | None = None,
    reasoning_effort: str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    stream: bool = False,
    guided_protocol: bool = False,
    mode: VllmServeMode = "interactive",
    explicit_max_tokens: bool = True,
    ctx_len: int = 65536,
    logprobs_top_k: int = 0,
) -> dict[str, Any]:
    """Construct `/v1/chat/completions` JSON body with unified bad-words, atomic EOS token IDs, sampling, CoT + harness kwargs, and token floors.

    IMPORTANT: NEVER pass string `payload["stop"] = ["<|im_end|>", ...]` on ChatML models!
    vLLM's `stop` matches detokenized text substrings, so any subword mention of `` `<|im_end|>` ``
    or `"<|im_end|>"` inside `<think>` reasoning or code blocks halts generation mid-thought with 0 visible text!
    Always pass integer `stop_token_ids` resolved from atomic special tokens via `resolve_chatml_stop_token_ids()`.
    """
    is_nemochonk = family_spec.family == "nemochonk_moe"
    is_muse_glimmer = family_spec.family == "muse_glimmer"
    is_qwen4 = family_spec.family == "qwen4_moe"
    is_ergo = family_spec.family == "ergo_moe"
    raw_mistral_tok = is_nemochonk and os.environ.get("BAFFLE_RAW_MISTRAL_TOKENIZER", "").strip().lower() in ("1", "true", "yes")
    raw_qwen4_tok = is_qwen4 and os.environ.get("BAFFLE_RAW_QWEN4_TOKENIZER", "").strip().lower() in ("1", "true", "yes")
    uses_sovereign_jinja = bool(
        family_spec.inject_sovereign_chatml or getattr(family_spec, "use_sovereign_template_on_lora", False)
    )
    norm_harness_kw = normalize_harness_template_kwargs(chat_template_kwargs)
    # `baffle_nemochonk_v15.jinja`, `baffle_muse_glimmer.jinja`, and `baffle_qwen4.jinja` synthesize `<harness_mode ... />` natively inside system
    eff_messages = (
        messages
        if (
            uses_sovereign_jinja
            or is_muse_glimmer
            or (is_nemochonk and not raw_mistral_tok)
            or (is_qwen4 and not raw_qwen4_tok)
        )
        else apply_harness_mode_to_messages(messages, norm_harness_kw)
    )
    if is_ergo and eff_messages:
        # Project `baffle_ergo.jinja`'s observation-aware CoT scoping + tail `<turn_mode />` directly onto `eff_messages`
        # for `vllm-rs`'s compiled `ErgoChatRenderer` (which forbids `--chat-template` on the CLI).
        drop_cot = norm_harness_kw.get("drop_thinking", True) is not False
        last_human_idx = -1
        last_user_idx = -1
        for _mi, _m in enumerate(eff_messages):
            if isinstance(_m, dict) and _m.get("role") == "user":
                last_user_idx = _mi
                _utxt = str(_m.get("content") or "").strip()
                if (
                    "```bf_results" not in _utxt
                    and "```da_results" not in _utxt
                    and not _utxt.startswith("Results of your bf_ops batch")
                    and not _utxt.startswith("Results of your da_ops batch")
                ):
                    last_human_idx = _mi
        _eff_ag = str(norm_harness_kw.get("agentic_mode") or "")
        _eff_role = str(norm_harness_kw.get("turn_role") or "")
        _eff_lens = str(norm_harness_kw.get("turn_lens") or "")
        _use_tail = bool(
            norm_harness_kw.get("tail_turn_mode") or _eff_role or _eff_lens or _eff_ag in ("boost", "shard")
        )
        projected_ergo_msgs: list[dict[str, Any]] = []
        for _mi, _m in enumerate(eff_messages):
            if not isinstance(_m, dict):
                projected_ergo_msgs.append(_m)
                continue
            _mc = dict(_m)
            if _mc.get("role") == "assistant" and drop_cot and _mi <= last_human_idx:
                _mc.pop("reasoning_content", None)
                _mc.pop("reasoning", None)
            elif _mc.get("role") == "user" and _use_tail and _mi == last_user_idx:
                _r_attr = _eff_role or "candidate"
                _l_attr = f' lens="{_eff_lens}"' if _eff_lens else ""
                _mc["content"] = f'{_mc.get("content") or ""}\n<turn_mode role="{_r_attr}"{_l_attr} />'
            projected_ergo_msgs.append(_mc)
        eff_messages = projected_ergo_msgs

    chat_tpl_kw: dict[str, Any] = {}
    top_level_reasoning_effort: str | None = None
    q4_zero_cot = False
    fallback_re = getattr(family_spec, "default_reasoning_effort", None) or "low"
    raw_re = (
        chat_template_kwargs.get("reasoning_effort")
        if isinstance(chat_template_kwargs, dict) and chat_template_kwargs.get("reasoning_effort") is not None
        else (reasoning_effort if reasoning_effort is not None else fallback_re)
    )
    eff_re = str(raw_re if raw_re is not None else "").strip().lower()
    if is_nemochonk:
        nc_eff, nc_zero_cot = normalize_nemochonk_reasoning_effort(raw_re)
        top_level_reasoning_effort = nc_eff
        if not raw_mistral_tok:
            chat_tpl_kw["reasoning_effort"] = nc_eff
            if nc_zero_cot and "enable_thinking" not in norm_harness_kw:
                chat_tpl_kw["enable_thinking"] = False
    elif is_muse_glimmer:
        mg_eff, mg_zero_cot = normalize_muse_glimmer_reasoning_effort(raw_re)
        top_level_reasoning_effort = mg_eff
        chat_tpl_kw["reasoning_effort"] = mg_eff
        if mg_zero_cot and "enable_thinking" not in norm_harness_kw:
            chat_tpl_kw["enable_thinking"] = False
    elif is_qwen4:
        q4_eff, q4_zero_cot = normalize_qwen4_reasoning_effort(
            raw_re,
            enable_thinking=norm_harness_kw.get("enable_thinking"),
            default_effort=fallback_re,
        )
        # vLLM's top-level `ReasoningEffort` Literal accepts `"none"` (mapped to `"off"` by `Qwen4Renderer`),
        # while `chat_template_kwargs` takes Qwen4's native `"xhigh" | "high" | "low" | "off"` + `preserve_thinking`.
        top_level_reasoning_effort = "none" if q4_eff == "off" else q4_eff
        chat_tpl_kw["reasoning_effort"] = q4_eff
        chat_tpl_kw["preserve_thinking"] = (
            bool(norm_harness_kw["preserve_thinking"]) if "preserve_thinking" in norm_harness_kw else True
        )
        if q4_zero_cot:
            chat_tpl_kw["enable_thinking"] = False
        elif norm_harness_kw.get("prefill_thinking") and not raw_qwen4_tok:
            # Align `Qwen4Parser` state machine to `CONTENT` when `<think>...</think>` is already closed in prompt!
            chat_tpl_kw["thinking"] = False
    elif family_spec.supports_reasoning_effort_kwarg:
        if isinstance(raw_re, int) and not isinstance(raw_re, bool) and 0 <= raw_re <= 100:
            chat_tpl_kw["reasoning_effort"] = raw_re
        elif eff_re.isdigit() and 0 <= int(eff_re) <= 100:
            chat_tpl_kw["reasoning_effort"] = int(eff_re)
        elif family_spec.family == "deepseek_frontier" and eff_re == "medium":
            # vLLM's DeepSeek-V4.1 validator rejects `"medium"` (accepts `low|high|xhigh|max` or `1..100`); `"high"` == 75.
            chat_tpl_kw["reasoning_effort"] = "high"
        elif family_spec.family == "deepseek_frontier" and eff_re == "minimal":
            chat_tpl_kw["reasoning_effort"] = 20
        else:
            chat_tpl_kw["reasoning_effort"] = eff_re or fallback_re
    elif family_spec.supports_enable_thinking_kwarg:
        if eff_re in ("minimal", "none"):
            chat_tpl_kw["enable_thinking"] = False
        elif eff_re in ("low", "medium", "high", "xhigh", "max") and "enable_thinking" not in norm_harness_kw:
            chat_tpl_kw["enable_thinking"] = True

    continue_final_msg = False
    if uses_sovereign_jinja and norm_harness_kw:
        chat_tpl_kw.update(norm_harness_kw)
    elif (is_nemochonk and not raw_mistral_tok) or is_muse_glimmer or (is_qwen4 and not raw_qwen4_tok):
        for _nc_k in (
            "enable_thinking",
            "drop_thinking",
            "preserve_thinking",
            "tail_turn_mode",
            "turn_role",
            "turn_lens",
            "agentic_mode",
            "enable_ops",
            "enable_tx",
            "enable_engineer",
            "prefill_thinking",
            "continue_thinking",
            "prefill_assistant",
        ):
            if _nc_k in norm_harness_kw:
                chat_tpl_kw[_nc_k] = norm_harness_kw[_nc_k]
    elif is_ergo:
        # `vllm-rs`'s compiled `ErgoChatRenderer` takes structured `messages` (already projected above)
        # rather than Jinja `chat_template_kwargs`; use `continue_final_message` for mid-turn prefills.
        pf_think = norm_harness_kw.get("prefill_thinking") or ""
        pf_asst = norm_harness_kw.get("prefill_assistant") or ""
        if pf_think or pf_asst:
            eff_messages = [
                *eff_messages,
                {
                    "role": "assistant",
                    "reasoning_content": pf_think,
                    "content": pf_asst,
                },
            ]
            continue_final_msg = True
    else:
        if family_spec.supports_enable_thinking_kwarg and "enable_thinking" in norm_harness_kw:
            chat_tpl_kw["enable_thinking"] = norm_harness_kw["enable_thinking"]
        for _ag_k in ("drop_thinking", "tail_turn_mode", "turn_role", "turn_lens", "agentic_mode"):
            if _ag_k in norm_harness_kw:
                chat_tpl_kw[_ag_k] = norm_harness_kw[_ag_k]
        if family_spec.family == "deepseek_frontier" and "allow_dsml" in norm_harness_kw:
            chat_tpl_kw["allow_dsml"] = norm_harness_kw["allow_dsml"]
        pf_think = norm_harness_kw.get("prefill_thinking") or ""
        pf_asst = norm_harness_kw.get("prefill_assistant") or ""
        pf_cont = bool(norm_harness_kw.get("continue_thinking") and pf_think and not pf_asst)
        if pf_think or pf_asst:
            if family_spec.family == "deepseek_frontier":
                # DeepSeek-V4.1 opens `<｜Assistant｜><think>` on the user transition and renders
                # `(m.reasoning_content or "") ~ "</think>" ~ m.content` inside the assistant block
                # (or leaves `<think>...` open when `open_thinking=True` for mid-thought nudges);
                # `wo_eos=True` omits `<｜end▁of▁sentence｜>` cleanly for KV-cached continuation!
                eff_messages = [
                    *eff_messages,
                    {
                        "role": "assistant",
                        "reasoning_content": pf_think,
                        "content": pf_asst,
                        "wo_eos": True,
                        **({"open_thinking": True} if pf_cont else {}),
                    },
                ]
                continue_final_msg = True
                chat_tpl_kw.pop("enable_thinking", None)
            elif family_spec.family in ("inkling2", "inkling2_varloop", "gemma"):
                # Custom Baffle Jinja templates for Inkling-2 and Gemma-4 render native channel
                # prefills (`<|content_thinking|>...`, `<|channel>thought...`) via kwargs!
                if pf_think:
                    chat_tpl_kw["prefill_thinking"] = pf_think
                if pf_asst:
                    chat_tpl_kw["prefill_assistant"] = pf_asst
                chat_tpl_kw.pop("enable_thinking", None)
            else:
                asst_prefix = (f"<think>\n{pf_think}\n</think>\n" if pf_think else "") + pf_asst
                eff_messages = [*eff_messages, {"role": "assistant", "content": asst_prefix}]
                continue_final_msg = True
                chat_tpl_kw.pop("enable_thinking", None)

    if raw_mistral_tok or is_ergo:
        chat_tpl_kw = {}
    elif raw_qwen4_tok:
        chat_tpl_kw = {
            k: v for k, v in chat_tpl_kw.items() if k in ("enable_thinking", "reasoning_effort", "preserve_thinking")
        }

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

    # Qwen4 model card recommends distinct sampling regimes for Thinking vs Non-Thinking (`effort == "off"`):
    #   - Thinking Mode     : `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`
    #   - Non-Thinking Mode : `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`
    if is_qwen4 and q4_zero_cot:
        eff_temp = 0.7 if temperature is None else temperature
        eff_top_p = 0.80 if top_p is None else top_p
        eff_pp = 1.5 if presence_penalty is None else presence_penalty
    else:
        eff_temp = family_spec.default_temperature if temperature is None else temperature
        eff_top_p = top_p if top_p is not None else family_spec.default_top_p
        eff_pp = presence_penalty if presence_penalty is not None else family_spec.default_presence_penalty
    if eff_top_p is None and mode == "batch":
        eff_top_p = 0.95
    eff_min_p = min_p if min_p is not None else getattr(family_spec, "default_min_p", None)
    eff_top_k = top_k if top_k is not None else family_spec.default_top_k

    eff_allow_native_tools = bool(
        allow_native_tools
        or (isinstance(chat_template_kwargs, dict) and chat_template_kwargs.get("allow_native_tools"))
        or (isinstance(chat_template_kwargs, dict) and chat_template_kwargs.get("allow_dsml"))
    )
    if bad_words is not None:
        eff_bad_words: list[str] = list(bad_words)
    elif eff_allow_native_tools:
        # Uninhibited policy mode (`--allow-native-tools` / `--allow-dsml`): keep `<da_ops>` / `<bf_ops>` XML
        # pseudo-tags masked while lifting vendor tool tokens (`<｜DSML｜`, `<tool_call>`, `[TOOL_CALLS]`, etc.)
        # so native RL tool calls stream through and transpile losslessly via `transpileNativeToolCallsToBfOps`!
        eff_bad_words = ["<da_ops>", "</da_ops>", "<bf_ops>", "</bf_ops>"]
    else:
        eff_bad_words = [*DEFAULT_BAD_WORDS, *family_spec.extra_bad_words]

    payload: dict[str, Any] = {
        "model": model,
        "messages": eff_messages,
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
        "bad_words": eff_bad_words,
    }
    if is_muse_glimmer:
        # Preserve `<|start|>`, `<|message|>`, `<|eom|>`, and `<|eot|>` in decoded chunks so
        # `MuseChannelStreamSplitter` splits `to=self` vs `to=user` / `to=commentary` / `to=<tool>`
        # losslessly (including `:nocot` / `prefill_thinking` turns where `to=user<|message|>` is pre-opened!).
        payload["skip_special_tokens"] = False
    if top_level_reasoning_effort is not None:
        payload["reasoning_effort"] = top_level_reasoning_effort
    if stop_token_ids:
        payload["stop_token_ids"] = [int(tid) for tid in stop_token_ids]
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if eff_top_p is not None:
        payload["top_p"] = eff_top_p
    if eff_min_p is not None:
        payload["min_p"] = eff_min_p
    if eff_top_k is not None:
        payload["top_k"] = eff_top_k
    if typical_p is not None:
        payload["typical_p"] = float(typical_p)
    if eff_pp is not None:
        payload["presence_penalty"] = eff_pp
    if repetition_penalty is not None:
        payload["repetition_penalty"] = float(repetition_penalty)
    if seed is not None:
        payload["seed"] = int(seed)
    if continue_final_msg:
        payload["continue_final_message"] = True
        payload["add_generation_prompt"] = False
    if chat_tpl_kw:
        payload["chat_template_kwargs"] = chat_tpl_kw
    if logprobs_top_k and int(logprobs_top_k) > 0:
        payload["logprobs"] = True
        payload["top_logprobs"] = int(logprobs_top_k)
        # Emit integer `"token_id:<id>"` tokens instead of decoded text strings so sidecars
        # never depend on lossy string re-tokenization (`logprobs_sidecar.py`).
        payload["return_tokens_as_token_ids"] = True
    if guided_protocol:
        payload["guided_regex"] = (
            r"(?s)[^\x00]*?(?:```(?:bf_ops|da_ops)\n\{\"ops\":\s*\[.+?\]\}(?:\n--(?:baffle|davai):[A-Za-z0-9_-]+--\n.+?\n--(?:baffle|davai):end--)*\n```[^\x00]*)?"
        )
    return payload


_CTX_400_PATTERNS = (
    # vLLM V0/V1 standard: "This model's maximum context length is 65536 tokens and your request has 59120 input tokens"
    re.compile(r"maximum context length is (\d+)\s+tokens.*?(\d+)\s+input tokens", re.IGNORECASE | re.DOTALL),
    # Alternate vLLM V1 phrasing: "decoder prompt (length 59120) + max_tokens (16384) ... max_model_len (65536)"
    # or "input_tokens (195000) + max_tokens (32768) cannot exceed max_model_len (262144)"
    re.compile(
        r"(?:prompt\s*\(?length|input[ _]tokens)\s*\(?(\d+)\)?.*?max_model_len\s*\(?(\d+)\)?",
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