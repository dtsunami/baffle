"""Sovereign Ephemeral Modal Batch Distiller & HF Seed Streamer (`baffle_modal/forge_distill.py`).

Runs 100% inside ephemeral self-terminating Modal containers (`baffle-forge-distill`) using the
already-warmed `baffle-hf-cache` Volume and pre-built `ephemeral_vllm` Docker images (0 image rebuild!).

Two stages:
  1. `fetch_hf_seed_prompts` (CPU-only, $0 GPU):
     Streams public instruction/agentic/tool-calling datasets from HuggingFace (`datasets` streaming=True
     so multi-million-row corpora like `Nemotron-SFT-Agentic-v2` or `Toucan-1.5M` start in 2 seconds
     without downloading 50 GB!), normalizes ShareGPT / OpenAI / xLAM schemas into clean `{id, kind, messages}`,
     and strips any vendor `<tool_call>` syntax from user/system prompts!
  2. `run_vllm_batch_teacher` / `run_vllm_batch_teacher_nightly` (GPU continuous-batching sweep):
     Boots `vllm serve` locally inside the GPU container (`127.0.0.1:8001`, `--max-num-seqs 64`) and
     drives `N` async concurrent `/v1/chat/completions` requests over loopback (`0` network egress,
     `0` tunnel overhead, maximum prefill+decode tok/s), then tears down immediately on completion!
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

from baffle_modal.ephemeral_vllm import (
    CACHE_VOL_NAME,
    _setup_cuda13_toolkit,
    cache_image,
    hf_vol,
    image as vllm_stable_image,
    resolve_gpu_preset,
    vllm_nightly_image,
)
from baffle_modal.model_specs import get_model_family_spec, resolve_model_repo

APP_NAME = "baffle-forge-distill"

seed_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets>=3.2.0,<5.0.0", "huggingface_hub[hf_transfer]>=0.34.0")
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

app = modal.App(APP_NAME)


@app.function(
    image=cache_image,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": hf_vol},
    timeout=7200,
)
def ensure_teacher_cached(model_repo: str, hf_token: str = "") -> dict:
    """Zero-GPU Xet pre-downloader for teacher weights.

    Mirrors `ephemeral_vllm.ensure_model_cached` (identical `/cache/hf/.baffle_cached_<sha>` marker
    layout, so the two apps share Volume cache hits), but is bound to THIS Modal App — a
    `@app.function` from another `modal.App` is not callable from `baffle-forge-distill`'s
    `local_entrypoint`, which previously raised `ExecutionError: Function has not been hydrated`.
    """
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    hf_vol.reload()
    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")

    if marker.exists():
        local_dir = marker.read_text(encoding="utf-8").strip()
        if Path(local_dir).exists():
            ms = round((time.monotonic() - t0) * 1000)
            print(f"[baffle-distill] Volume cache HIT for '{model_repo}' ({ms}ms, 0 download)", flush=True)
            return {"wasCached": True, "localDir": local_dir, "prepMs": ms}

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    auth_mode = "authenticated" if hf_token else "unauthenticated"
    print(
        f"[baffle-distill] Pre-caching teacher '{model_repo}' on 8-core CPU node ({auth_mode}, $0 GPU burn)...",
        flush=True,
    )
    local_dir = snapshot_download(
        repo_id=model_repo,
        token=hf_token or None,
        cache_dir="/cache/hf/hub",
        max_workers=4,
    )
    os.environ.pop("HF_TOKEN", None)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(local_dir, encoding="utf-8")
    hf_vol.commit()
    ms = round((time.monotonic() - t0) * 1000)
    print(f"[baffle-distill] Committed '{model_repo}' to Volume '{CACHE_VOL_NAME}' in {ms / 1000:.1f}s!", flush=True)
    return {"wasCached": False, "localDir": local_dir, "prepMs": ms}


def _normalize_hf_example(row: dict[str, Any], repo: str, kind: str) -> dict[str, Any] | None:
    """Convert diverse HF schemas (messages, conversations/ShareGPT, xLAM query+tools, prompt/instruction)
    into a clean `{id, repo, kind, messages: [{role, content}, ...]}` seed ending on a `user` turn.
    """
    msgs: list[dict[str, str]] = []

    raw_list = row.get("messages") or row.get("conversations") or row.get("conversation")
    if isinstance(raw_list, list) and raw_list:
        role_map = {
            "system": "system",
            "user": "user",
            "human": "user",
            "assistant": "assistant",
            "gpt": "assistant",
            "model": "assistant",
        }
        for turn in raw_list:
            if not isinstance(turn, dict):
                continue
            r_raw = str(turn.get("role") or turn.get("from") or "").lower().strip()
            r = role_map.get(r_raw)
            content = str(turn.get("content") or turn.get("value") or "").strip()
            if not r or not content:
                continue
            # Stop before tool-call XML/JSON assistant turns on multi-turn agentic traces so our
            # sovereign teachers generate clean responses without inheriting foreign `<tool_call>` schemas!
            if r == "assistant" and ("<tool_call>" in content or '"tool_calls"' in content):
                break
            if r == "system":
                # Drop vendor `<tools>` system headers from raw function-calling datasets
                if "<tools>" in content or "tool_call" in content.lower():
                    continue
            msgs.append({"role": r, "content": content})
    elif isinstance(row.get("query"), str) and row["query"].strip():
        # Salesforce `xlam-function-calling-60k` style (`query` + `tools`)
        q = row["query"].strip()
        msgs = [{"role": "user", "content": q}]
    elif isinstance(row.get("instruction"), str) and row["instruction"].strip():
        inst = row["instruction"].strip()
        inp = str(row.get("input") or "").strip()
        msgs = [{"role": "user", "content": f"{inst}\n\n{inp}" if inp else inst}]
    elif isinstance(row.get("prompt"), str) and row["prompt"].strip():
        msgs = [{"role": "user", "content": row["prompt"].strip()}]

    # Trim trailing assistant turns so we always end on a `user` prompt
    non_sys = [m for m in msgs if m["role"] != "system"]
    while non_sys and non_sys[-1]["role"] != "user":
        non_sys.pop()
    if not non_sys:
        return None

    # Enforce strict user/assistant alternation & reasonable prompt length (16..16000 chars)
    cleaned: list[dict[str, str]] = []
    for m in non_sys:
        if len(m["content"]) > 16000:
            return None
        if cleaned and cleaned[-1]["role"] == m["role"]:
            cleaned[-1]["content"] += "\n\n" + m["content"]
        else:
            cleaned.append(m)
    if len(cleaned[-1]["content"]) < 16:
        return None

    sig = hashlib.sha256(
        "\0".join(f"{m['role']}:{m['content']}" for m in cleaned).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "id": f"{repo.split('/')[-1].lower()[:14]}_{sig}",
        "repo": repo,
        "kind": kind,
        "messages": cleaned,
    }


@app.function(
    image=seed_image,
    cpu=4.0,
    memory=16384,
    volumes={"/cache": hf_vol},
    timeout=1800,
)
def fetch_hf_seed_prompts(sources: list[dict[str, Any]], total_count: int, hf_token: str = "") -> bytes:
    """Stream & reservoir-sample normalized prompt seeds across public HF datasets at $0 GPU cost!"""
    from datasets import load_dataset

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for src in sources:
        repo = src["repo"]
        cfg = src.get("config") or None
        split = src.get("split") or "train"
        kind = src.get("kind") or "general"
        quota = max(1, round(total_count * float(src.get("weight") or (1.0 / max(1, len(sources))))))
        added = 0
        print(f"[baffle-distill] Streaming up to {quota} seeds from '{repo}' ({split})...", flush=True)
        try:
            ds = (
                load_dataset(repo, cfg, split=split, streaming=True, token=hf_token or None)
                if cfg
                else load_dataset(repo, split=split, streaming=True, token=hf_token or None)
            )
            for raw_row in ds:
                norm = _normalize_hf_example(raw_row, repo=repo, kind=kind)
                if not norm or norm["id"] in seen_ids:
                    continue
                seen_ids.add(norm["id"])
                collected.append(norm)
                added += 1
                if added >= quota:
                    break
            print(f"[baffle-distill] ✓ Pulled {added} clean seeds from '{repo}'", flush=True)
        except Exception as exc:
            print(f"[baffle-distill] Warning: skipped '{repo}' ({exc})", flush=True)

    os.environ.pop("HF_TOKEN", None)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in collected) + ("\n" if collected else "")
    return gzip.compress(payload.encode("utf-8"), compresslevel=6)


def _run_batch_vllm_impl(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
) -> bytes:
    import httpx

    t0 = time.monotonic()
    hf_vol.reload()
    family_spec = get_model_family_spec(model_repo)
    is_inkling = "inkling" in model_repo.lower() or "varloop" in model_repo.lower()

    # Locate cached snapshot on `baffle-hf-cache`
    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")
    local_model_dir = model_repo
    if marker.exists():
        cand = marker.read_text(encoding="utf-8").strip()
        if Path(cand).exists():
            local_model_dir = cand
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

    vllm_env = dict(os.environ)
    vllm_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if not family_spec.use_nightly_vllm:
        cuda_home, lib_dirs, bin_dirs = _setup_cuda13_toolkit()
        if lib_dirs:
            prev_ld = vllm_env.get("LD_LIBRARY_PATH", "")
            vllm_env["LD_LIBRARY_PATH"] = ":".join([str(cuda_home / "lib64"), *lib_dirs, *([prev_ld] if prev_ld else [])])
        if bin_dirs:
            prev_path = vllm_env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
            vllm_env["PATH"] = ":".join([str(cuda_home / "bin"), *bin_dirs, prev_path])
            vllm_env["CUDA_HOME"] = str(cuda_home)
            vllm_env["CUDA_PATH"] = str(cuda_home)

    # Probe cluster VRAM
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.get_device_properties(0).total_memory // (1024**3))"],
        capture_output=True,
        text=True,
        check=False,
    )
    per_gpu_gib = int((probe.stdout.strip() or "80").splitlines()[-1]) if probe.returncode == 0 else 80
    total_vram = per_gpu_gib * tp_size

    cpu_offload_gb = 24 if ("deepseek-v4" in model_repo.lower() and total_vram < 400) else 0
    ctx_len = 32768
    max_seqs = str(min(max(8, concurrency), 16 if is_inkling else 64))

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
        "--gpu-memory-utilization",
        "0.93",
        "--max-num-seqs",
        max_seqs,
        "--safetensors-load-strategy",
        "prefetch",
        "--safetensors-prefetch-num-threads",
        "16",
        "--disable-flashinfer-autotune",
        "--enable-prefix-caching",
        "--disable-log-requests",
        "--disable-uvicorn-access-log",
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
    if family_spec.trust_remote_code:
        cmd += ["--trust-remote-code"]
    if family_spec.disable_multimodal_images:
        cmd += ["--limit-mm-per-prompt", '{"image":0}' if is_inkling else '{"image":0,"video":0}']
    if family_spec.direct_reasoning_parser:
        cmd += ["--reasoning-parser", family_spec.direct_reasoning_parser]

    print(f"[baffle-distill] Booting batch teacher '{model_repo}' (tp={tp_size}, max_seqs={max_seqs})...", flush=True)
    proc = subprocess.Popen(cmd, env=vllm_env)

    try:
        # Wait for local vLLM health
        deadline = time.monotonic() + 1500
        ready = False
        with httpx.Client(timeout=3.0) as hc:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
                try:
                    r = hc.get("http://127.0.0.1:8001/health")
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(1.5)
        if not ready:
            raise RuntimeError("Timed out waiting for batch vLLM /health")

        boot_s = round(time.monotonic() - t0, 1)
        prompts = [
            json.loads(ln)
            for ln in gzip.decompress(prompts_gz).decode("utf-8").splitlines()
            if ln.strip()
        ]
        print(
            f"[baffle-distill] ✓ '{model_repo}' ready in {boot_s}s — running {len(prompts)} prompts × {samples_per_teacher} sample(s) @ concurrency={concurrency}...",
            flush=True,
        )

        default_bad_words = [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>",
            "<｜DSML｜",
            "<tool_call>",
            "</tool_call>",
            "<function_calls>",
            "<|tool_call_start|>",
        ]

        async def _drive_all() -> list[dict[str, Any]]:
            sem = asyncio.Semaphore(concurrency)
            results: list[dict[str, Any] | None] = [None] * len(prompts)
            done_n = 0
            t_gen0 = time.monotonic()
            total_out_toks = 0

            limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 8)
            async with httpx.AsyncClient(timeout=httpx.Timeout(360.0), limits=limits) as client:

                async def _one_prompt(idx: int, item: dict[str, Any]) -> None:
                    nonlocal done_n, total_out_toks
                    cands: list[dict[str, Any]] = []
                    for s_i in range(samples_per_teacher):
                        base_temp = family_spec.default_temperature or 0.3
                        temp = base_temp if s_i == 0 else min(0.85, base_temp + 0.25 * s_i)
                        chat_tpl_kw: dict[str, Any] = {}
                        if family_spec.supports_reasoning_effort_kwarg:
                            chat_tpl_kw["reasoning_effort"] = "low"
                        payload: dict[str, Any] = {
                            "model": model_repo,
                            "messages": item["messages"],
                            "temperature": temp,
                            "max_tokens": max_tokens,
                            "bad_words": [*default_bad_words, *family_spec.extra_bad_words],
                            **(
                                {"top_p": family_spec.default_top_p}
                                if family_spec.default_top_p is not None
                                else {"top_p": 0.95}
                            ),
                            **(
                                {"top_k": family_spec.default_top_k}
                                if family_spec.default_top_k is not None
                                else {}
                            ),
                            **(
                                {"presence_penalty": family_spec.default_presence_penalty}
                                if family_spec.default_presence_penalty is not None
                                else {}
                            ),
                            **({"chat_template_kwargs": chat_tpl_kw} if chat_tpl_kw else {}),
                        }
                        async with sem:
                            try:
                                r = await client.post("http://127.0.0.1:8001/v1/chat/completions", json=payload)
                                if r.status_code == 200:
                                    data = r.json()
                                    ch = (data.get("choices") or [{}])[0]
                                    msg = ch.get("message") or {}
                                    usage = data.get("usage") or {}
                                    total_out_toks += int(usage.get("completion_tokens") or 0)
                                    cands.append(
                                        {
                                            "model": f"{model_repo}{f'#s{s_i + 1}' if samples_per_teacher > 1 else ''}",
                                            "text": msg.get("content") or "",
                                            "thinking": msg.get("reasoning_content") or msg.get("reasoning") or "",
                                            "finishReason": ch.get("finish_reason") or "stop",
                                        }
                                    )
                            except Exception as req_err:
                                cands.append(
                                    {"model": model_repo, "text": "", "thinking": "", "finishReason": f"err:{req_err}"}
                                )
                    results[idx] = {"seedId": item["seedId"], "candidates": cands}
                    done_n += 1
                    if done_n % max(1, min(25, len(prompts) // 4 or 1)) == 0 or done_n == len(prompts):
                        el = max(0.1, time.monotonic() - t_gen0)
                        tps = round(total_out_toks / el, 1)
                        print(
                            f"[baffle-distill] [{model_repo}] {done_n}/{len(prompts)} prompts complete ({tps} out tok/s)",
                            flush=True,
                        )

                await asyncio.gather(*[_one_prompt(i, p) for i, p in enumerate(prompts)])
            return [r for r in results if r is not None]

        rows = asyncio.run(_drive_all())
        out_str = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        return gzip.compress(out_str.encode("utf-8"), compresslevel=6)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


@app.function(
    image=vllm_stable_image,
    gpu="H100:4",
    memory=98304,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
) -> bytes:
    return _run_batch_vllm_impl(model_repo, tp_size, prompts_gz, samples_per_teacher, concurrency, max_tokens)


@app.function(
    image=vllm_nightly_image,
    gpu="B200",
    memory=98304,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher_nightly(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
) -> bytes:
    return _run_batch_vllm_impl(model_repo, tp_size, prompts_gz, samples_per_teacher, concurrency, max_tokens)


@app.local_entrypoint()
def main(
    fetch_seeds_only: bool = False,
    sources_json: str = "[]",
    count: int = 500,
    prompts_file: str = "",
    out_file: str = "",
    teachers_json: str = "[]",
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
) -> None:
    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)

    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")

    if fetch_seeds_only:
        sources = json.loads(sources_json)
        gz = fetch_hf_seed_prompts.remote(sources=sources, total_count=count, hf_token=hf_token)
        Path(out_file).write_bytes(gzip.decompress(gz))
        return

    prompts_bytes = Path(prompts_file).read_bytes()
    prompts_gz = gzip.compress(prompts_bytes, compresslevel=6)
    teachers = json.loads(teachers_json)

    # Pre-warm all teacher weights on $0-GPU CPU containers first (parallel fan-out, $0 GPU burn).
    # De-duplicate so a repeated teacher repo isn't downloaded twice.
    unique_repos = list(dict.fromkeys(resolve_model_repo(t["model"]) for t in teachers))
    list(
        ensure_teacher_cached.starmap(
            [(r, hf_token) for r in unique_repos],
            return_exceptions=True,
        )
    )

    merged_by_seed: dict[str, list[dict[str, Any]]] = {}
    for t in teachers:
        m_repo = resolve_model_repo(t["model"])
        modal_gpu, tp_size = resolve_gpu_preset(t.get("gpu") or "1xb200")
        f_spec = get_model_family_spec(m_repo)
        base_fn = run_vllm_batch_teacher_nightly if f_spec.use_nightly_vllm else run_vllm_batch_teacher
        host_mem = 393216 if ("deepseek-v4" in m_repo.lower() or tp_size >= 4) else 98304
        fn = base_fn.with_options(gpu=modal_gpu, memory=host_mem)
        res_gz = fn.remote(
            model_repo=m_repo,
            tp_size=tp_size,
            prompts_gz=prompts_gz,
            samples_per_teacher=samples_per_teacher,
            concurrency=concurrency,
            max_tokens=max_tokens,
        )
        for ln in gzip.decompress(res_gz).decode("utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            sid = obj["seedId"]
            merged_by_seed.setdefault(sid, []).extend(obj.get("candidates") or [])

    out_lines = [
        json.dumps({"seedId": sid, "candidates": cands}, ensure_ascii=False)
        for sid, cands in merged_by_seed.items()
    ]
    Path(out_file).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")