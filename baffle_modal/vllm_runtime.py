"""Shared vLLM Runtime Helpers for Modal Serve, Bench & Batch Teacher Distillation (`baffle_modal/vllm_runtime.py`).

Single source of truth imported by BOTH `baffle_modal/ephemeral_vllm.py` (interactive E2EE serve +
`forge bench`) and `baffle_modal/forge_distill.py` (batch teacher continuous-batching sweeps).

Keeping zero Modal `@app.function` decorators here ensures pure CPU unit testability while preventing
any drift across container image routing, CUDA toolkit preparation, expert parallelism, KV memory
flags, ChatML template injection, reasoning parser resolution, crash ring-buffer diagnostics, and
`/v1/chat/completions` payload / HTTP 400 clamping!
"""

from __future__ import annotations

import hashlib
import json
import os
import re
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
    elif eff_lora and not serving_lora:
        print(
            f"{log_prefix} Note: checkpoint '{eff_lora}' not found on Volume; serving base '{model_repo}'.",
            flush=True,
        )
        eff_lora = ""

    if stage_nvme_single_gpu and tp_size == 1 and (cached_offline or serving_merged) and Path(local_model_dir).is_dir():
        nvme_model_dir = Path("/tmp/model_nvme")
        if not nvme_model_dir.exists():
            t_nv0 = time.monotonic()
            nvme_model_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-Lr", f"{local_model_dir}/.", str(nvme_model_dir)], check=False)
            print(f"{log_prefix} Staged model to local NVMe in {time.monotonic() - t_nv0:.1f}s", flush=True)
        local_model_dir = str(nvme_model_dir)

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
) -> dict[str, str]:
    """Prepare clean subprocess environment for `vllm serve`.

    1. Strips `PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments:True` virtual page granularity causes
       allocator map OOM near 95% VRAM).
    2. Runs `setup_cuda_fn()` ONLY on the `stable` debian-slim wheel image when `/usr/local/cuda/bin/nvcc`
       is absent — NEVER inside `ergo` or `nightly` images where official CUDA toolchains are pre-installed!
    """
    vllm_env = dict(os.environ if base_env is None else base_env)
    vllm_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    variant = select_worker_variant(family_spec)
    if variant == "ergo":
        # Official Ergo recipe (`recipes.vllm.ai/Amazon-FMR/Ergo.md`): enables fast `tokenizer.json`
        # Rust frontend (eliminating slow `tokenizer.model` warning) and structured `<ctrl1>...<ctrl2>` parsing.
        vllm_env.setdefault("VLLM_USE_RUST_FRONTEND", "1")
    elif variant == "stable" and setup_cuda_fn is not None and not nvcc_path.is_file():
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
            cmd += ["--enable-lora", "--lora-modules", f"{lora_name}={lora_dir}"]
            if (lora_dir / "chat_template.jinja").is_file():
                lora_supplied_template = True
                cmd += ["--chat-template", str(lora_dir / "chat_template.jinja")]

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

    if chosen_reasoning_parser:
        cmd += ["--reasoning-parser", chosen_reasoning_parser]

    if getattr(family_spec, "unified_tool_call_parser", None):
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", str(family_spec.unified_tool_call_parser)]

    return cmd


def summarize_vllm_fatal_tail(err_tail: str) -> str:
    lines = err_tail.splitlines()
    matched = [
        ln
        for ln in lines[-16:]
        if any(
            k in ln
            for k in (
                "Error",
                "Exception",
                "ValueError",
                "RuntimeError",
                "NotImplementedError",
                "OOM",
                "memory",
                "kv_cache",
            )
        )
    ]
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
    stream: bool = False,
    guided_protocol: bool = False,
    mode: VllmServeMode = "interactive",
    explicit_max_tokens: bool = True,
    ctx_len: int = 65536,
) -> dict[str, Any]:
    """Construct `/v1/chat/completions` JSON body with unified bad-words, sampling, CoT kwargs, and token floors."""
    chat_tpl_kw: dict[str, Any] = {}
    if family_spec.supports_reasoning_effort_kwarg:
        chat_tpl_kw["reasoning_effort"] = reasoning_effort or "low"
    elif family_spec.supports_enable_thinking_kwarg and reasoning_effort == "minimal":
        chat_tpl_kw["enable_thinking"] = False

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
        "messages": messages,
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
        "bad_words": bad_words if bad_words is not None else [*DEFAULT_BAD_WORDS, *family_spec.extra_bad_words],
    }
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
            r"(?s)[^\x00]*?(?:```bf_ops\n\{\"ops\":\s*\[.+?\]\}(?:\n--baffle:[A-Za-z0-9_-]+--\n.+?\n--baffle:end--)*\n```[^\x00]*)?"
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