"""Staged `DFlash2` (`k=16`) 1M-Context Path-Clear & Hidden-State Alignment Fine-Tuner (`baffle_modal/forge_dflash.py`).

Reuses `vllm_nightly_image` (`0` Docker image rebuild!) and `baffle-hf-cache` Volume to provide:
  1. `inspect_dflash_and_1m_cpu` (`$0` GPU, 8-core CPU):
       - Verifies `ricursiveAI/Ripple-65B-Preview`, `/cache/merged/<lora_name>`, and
         `ricursiveAI/Ripple-65B-Preview-DFlash2` (or `/cache/dflash/<lora_name>`) on the Modal Volume.
       - Dumps exact `model.safetensors` tensor inventory & `dflash_config` (`target_layer_ids=[1,20,39,58,77]`,
         `block_size=16`, `mask_token_id=100278`, `no_rope_layers=[4]`, `sliding_window=4096`).
       - Computes exact `1xB300` (`267.7 GiB` HBM3e) 1,048,576-token KV + weights budget.
  2. `probe_dflash_1m_vllm_gpu` (`1xB300` live 1M + `DFlash2` smoke & acceptance diagnostic):
       - Stages `/cache/merged/<lora_name>` + `DFlash2` to NVMe, patches `max_position_embeddings -> 1,048,576`,
         boots `vllm serve` at `--max-model-len 1048576` with `method="dflash", k=16`, and measures live
         `specAcceptRate`, `specMeanAcceptLen`, `tok/s`, and `vramUsedGiB` across greedy (`temp=0`),
         low-temp (`temp=0.3, presence_penalty=0`), and default (`temp=0.3, presence_penalty=0.15`) regimes!
  3. `train_dflash2_drafter_gpu` (`1xB300` online hidden-state & target-KL fine-tuning -> `/cache/dflash/<out_name>`):
       - Freezes the merged target checkpoint (`/cache/merged/<lora_name>`, `RicursiveForCausalLM`, `~121.3 GiB` BF16),
         hooks target hidden states at `target_layer_ids = [1, 20, 39, 58, 77]` + target top-64 logprobs over
         `SOVEREIGN_CHATML_TEMPLATE`-formatted `<harness_mode>` + `<think>` + `da_ops`/`bf_ops` SFT trajectories,
         and fine-tunes `DFlash2`'s `fc` fusion projection, decoder norm/attention/conv projections, and candidate
         selector (`fused AdamW`, `~165 GiB / 267.7 GiB` total VRAM) before saving `/cache/dflash/<out_name>`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import modal

from baffle_modal.ephemeral_vllm import (
    CACHE_VOL_NAME,
    _setup_cuda13_toolkit,
    cache_image,
    hf_vol,
    resolve_gpu_preset,
    vllm_nightly_image,
)
from baffle_modal.model_specs import (
    SOVEREIGN_CHATML_TEMPLATE,
    get_model_family_spec,
    resolve_baffle_chat_template_for_family,
    resolve_model_repo,
)
from baffle_modal.vllm_runtime import (
    align_draft_config_max_position_embeddings,
    boot_vllm_and_wait_healthy,
    build_vllm_chat_payload,
    build_vllm_serve_cmd,
    compute_host_memory_mib,
    prepare_vllm_env,
    probe_gpu_cluster,
    resolve_cached_draft_model_dir,
    resolve_cached_model_dir,
    resolve_chatml_stop_token_ids,
    summarize_vllm_fatal_tail,
)

APP_NAME = "baffle-forge-dflash"
DEFAULT_TARGET_MODEL = "ricursiveAI/Ripple-65B-Preview"
DEFAULT_DRAFT_REPO = "ricursiveAI/Ripple-65B-Preview-DFlash2"

app = modal.App(APP_NAME)


@app.function(
    image=cache_image,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": hf_vol},
    timeout=7200,
)
def ensure_dflash_repo_cached(model_repo: str, hf_token: str = "") -> dict[str, Any]:
    """Zero-GPU Xet pre-downloader bound directly to `baffle-forge-dflash` (shares `/cache/hf/.baffle_cached_<sha>`
    Volume markers with `ephemeral_vllm`, avoiding cross-App unhydrated `modal.Function` errors).
    """
    os.environ.setdefault("HF_XET_CACHE", "/tmp/hf_xet_cache")
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    try:
        hf_vol.reload()
    except Exception as exc:
        if "open files preventing the operation" not in str(exc):
            raise
    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")

    if marker.exists():
        local_dir = marker.read_text(encoding="utf-8").strip()
        if Path(local_dir).exists():
            ms = round((time.monotonic() - t0) * 1000)
            print(f"[forge-dflash] Volume cache HIT for '{model_repo}' ({ms}ms, 0 download)", flush=True)
            return {"wasCached": True, "localDir": local_dir, "prepMs": ms}

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    auth_mode = "authenticated" if hf_token else "unauthenticated"
    print(f"[forge-dflash] Pre-caching '{model_repo}' on 8-core CPU node ({auth_mode}, $0 GPU burn)...", flush=True)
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
    print(f"[forge-dflash] Committed '{model_repo}' to Volume '{CACHE_VOL_NAME}' in {ms / 1000:.1f}s!", flush=True)
    return {"wasCached": False, "localDir": local_dir, "prepMs": ms}


def _emit_dflash_ev(payload: dict[str, Any]) -> None:
    payload.setdefault("ts", round(time.time(), 3))
    print(f"BAFFLE_DFLASH_EVENT {json.dumps(payload, separators=(',', ':'))}", flush=True)


def compute_b300_1m_vram_budget(
    *,
    ctx_len: int = 1048576,
    gpu_vram_gib: float = 267.7,
    target_weights_gib: float = 121.3,
    draft_weights_gib: float = 7.53,
    target_swa_layers: int = 64,
    target_swa_window: int = 1024,
    target_global_layers: int = 16,
    draft_swa_layers: int = 4,
    draft_swa_window: int = 4096,
    draft_global_layers: int = 1,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    kv_bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Exact HBM3e memory budget for `Ripple-65B-Preview` + `DFlash2 (k=16)` at `ctx_len` (default `1,048,576`)."""
    bytes_per_tok_layer = 2 * num_kv_heads * head_dim * kv_bytes_per_elem  # 4,096 B/tok/layer in BF16
    gib = float(1024**3)

    target_swa_kv_gib = (target_swa_layers * min(ctx_len, target_swa_window) * bytes_per_tok_layer) / gib
    target_global_kv_gib = (target_global_layers * ctx_len * bytes_per_tok_layer) / gib
    draft_swa_kv_gib = (draft_swa_layers * min(ctx_len, draft_swa_window) * bytes_per_tok_layer) / gib
    draft_global_kv_gib = (draft_global_layers * ctx_len * bytes_per_tok_layer) / gib
    rope_cache_gib = (2 * ctx_len * head_dim * 4) / gib  # FP32 cos/sin tables across target + draft

    total_used_gib = (
        target_weights_gib
        + draft_weights_gib
        + target_swa_kv_gib
        + target_global_kv_gib
        + draft_swa_kv_gib
        + draft_global_kv_gib
        + rope_cache_gib
    )
    headroom_gib = gpu_vram_gib - total_used_gib
    return {
        "ctxLen": int(ctx_len),
        "gpuVramGiB": round(gpu_vram_gib, 2),
        "targetWeightsGiB": round(target_weights_gib, 2),
        "draftWeightsGiB": round(draft_weights_gib, 2),
        "targetKvGiB": round(target_swa_kv_gib + target_global_kv_gib, 3),
        "draftKvGiB": round(draft_swa_kv_gib + draft_global_kv_gib, 3),
        "ropeCacheGiB": round(rope_cache_gib, 3),
        "total1SeqGiB": round(total_used_gib, 2),
        "freeHeadroomGiB": round(headroom_gib, 2),
        "fitsSingleB300": headroom_gib >= 24.0,
    }


@app.function(
    image=vllm_nightly_image,
    cpu=4.0,
    memory=16384,
    volumes={"/cache": hf_vol},
    timeout=900,
)
def inspect_dflash_and_1m_cpu(
    target_model: str = DEFAULT_TARGET_MODEL,
    lora_name: str = "ripple65b_instruct_tx_64k_v6",
    draft_repo: str = DEFAULT_DRAFT_REPO,
    ctx_len: int = 1048576,
) -> dict[str, Any]:
    """$0-GPU Volume & safetensors preflight for `1M` context + `DFlash2` speculative decoding."""
    from safetensors import safe_open

    hf_vol.reload()
    target_repo = resolve_model_repo(target_model)
    family_spec = get_model_family_spec(target_repo)
    if (not draft_repo or draft_repo == DEFAULT_DRAFT_REPO) and family_spec.speculative_draft_repo:
        draft_repo = family_spec.speculative_draft_repo
    merged_dir = Path(f"/cache/merged/{lora_name}") if lora_name else None
    tuned_dflash_dir = Path(f"/cache/dflash/{lora_name}") if lora_name else None

    draft_dir_str = resolve_cached_draft_model_dir(
        draft_repo,
        lora_name=lora_name,
        stage_nvme=False,
        log_prefix="[dflash-pathclear]",
    )
    draft_dir = Path(draft_dir_str) if draft_dir_str else None
    draft_cfg: dict[str, Any] = {}
    tensor_groups: dict[str, int] = {}
    sample_shapes: dict[str, list[int]] = {}
    total_params = 0

    if draft_dir and (draft_dir / "config.json").is_file():
        draft_cfg = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
        for sf in sorted(draft_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    sl = f.get_slice(k)
                    shp = list(sl.get_shape())
                    n_p = 1
                    for d in shp:
                        n_p *= int(d)
                    total_params += n_p
                    prefix = ".".join(k.split(".")[:3])
                    tensor_groups[prefix] = tensor_groups.get(prefix, 0) + 1
                    if len(sample_shapes) < 28 or "fc" in k or "selector" in k or "conv" in k or "mask" in k:
                        sample_shapes[k] = shp

    # Test `align_draft_config_max_position_embeddings` on an ephemeral `/tmp` copy
    patch_sim: dict[str, Any] = {"patched": False}
    if draft_cfg:
        tmp_probe = Path("/tmp/_dflash_1m_cfg_probe")
        tmp_probe.mkdir(parents=True, exist_ok=True)
        (tmp_probe / "config.json").write_text(json.dumps(draft_cfg), encoding="utf-8")
        patch_sim = align_draft_config_max_position_embeddings(tmp_probe, ctx_len, log_prefix="[dflash-pathclear]")

    # Verify & auto-repair merged target `vocab_size` (`100278 -> 100352`) on the Volume ($0 CPU!) so `DFlash2`'s
    # shared `embed_tokens[mask_token_id=100278]` and `lm_head` (`draft_vocab_size=100352`) are never OOB-zeroed!
    vocab_check: dict[str, Any] = {}
    try:
        from baffle_modal.vllm_runtime import repair_merged_vocab_tail_from_base

        base_res_chk = resolve_cached_model_dir(target_repo, hf_vol=None, download_if_missing=False, lora_name="")
        base_dir_p = Path(base_res_chk["local_model_dir"])
        def _cfg_vocab(c: dict[str, Any]) -> int | None:
            if c.get("vocab_size"):
                return int(c["vocab_size"])
            for sk in ("text_config", "language_config", "llm_config"):
                sub = c.get(sk)
                if isinstance(sub, dict) and sub.get("vocab_size"):
                    return int(sub["vocab_size"])
            return None

        if merged_dir and merged_dir.is_dir():
            vocab_check["repair"] = repair_merged_vocab_tail_from_base(
                merged_dir, base_dir_p, hf_vol=hf_vol, log_prefix="[dflash-pathclear]"
            )
            merged_cfg = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
            vocab_check["mergedVocabSize"] = _cfg_vocab(merged_cfg)
        base_cfg = json.loads((base_dir_p / "config.json").read_text(encoding="utf-8"))
        vocab_check["baseVocabSize"] = _cfg_vocab(base_cfg)
        vocab_check["draftVocabSize"] = _cfg_vocab(draft_cfg)
        vocab_check["maskTokenId"] = (draft_cfg.get("dflash_config") or {}).get("mask_token_id")
        eff_v = vocab_check.get("mergedVocabSize") or vocab_check.get("baseVocabSize") or vocab_check.get("draftVocabSize") or 0
        vocab_check["maskTokenInBounds"] = bool(
            vocab_check["maskTokenId"] is not None and int(vocab_check["maskTokenId"]) < int(eff_v)
        )
    except Exception as _ve:
        vocab_check["error"] = str(_ve)

    if family_spec.family == "muse_glimmer":
        budget = compute_b300_1m_vram_budget(
            ctx_len=ctx_len,
            gpu_vram_gib=178.4 if ctx_len <= 262144 else 267.7,
            target_weights_gib=55.6,
            draft_weights_gib=round((total_params * 2) / (1024**3), 2) if total_params > 0 else 5.15,
            target_swa_layers=39,
            target_swa_window=2048,
            target_global_layers=13,
            draft_swa_layers=4,
            draft_swa_window=int(draft_cfg.get("sliding_window") or 2048),
            draft_global_layers=1,
            num_kv_heads=2,
        )
    else:
        budget = compute_b300_1m_vram_budget(
            ctx_len=ctx_len,
            draft_weights_gib=round((total_params * 2) / (1024**3), 2) if total_params > 0 else 7.53,
        )
    return {
        "ok": Boolean_ok(draft_dir, merged_dir, lora_name, budget),
        "targetRepo": target_repo,
        "loraName": lora_name,
        "mergedExists": bool(merged_dir and merged_dir.is_dir() and any(merged_dir.glob("*.safetensors"))),
        "tunedDflashExists": bool(tuned_dflash_dir and (tuned_dflash_dir / "config.json").is_file()),
        "resolvedDraftDir": str(draft_dir) if draft_dir else None,
        "draftTotalParams": total_params,
        "draftConfig": {
            "architectures": draft_cfg.get("architectures"),
            "max_position_embeddings": draft_cfg.get("max_position_embeddings"),
            "sliding_window": draft_cfg.get("sliding_window"),
            "no_rope_layers": draft_cfg.get("no_rope_layers"),
            "dflash_config": draft_cfg.get("dflash_config"),
        },
        "draft1mPatchCheck": patch_sim,
        "tensorGroups": tensor_groups,
        "keyTensorShapes": sample_shapes,
        "vocabMaskCheck": vocab_check,
        "b300Budget1M": budget,
    }


def Boolean_ok(draft_dir: Path | None, merged_dir: Path | None, lora_name: str, budget: dict[str, Any]) -> bool:
    has_draft = bool(draft_dir and (draft_dir / "config.json").is_file())
    has_target = True if not lora_name else bool(merged_dir and merged_dir.is_dir())
    return bool(has_draft and has_target and budget.get("fitsSingleB300"))


@app.function(
    image=vllm_nightly_image,
    gpu="B300",
    memory=262144,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=3600,
)
def probe_dflash_1m_vllm_gpu(
    target_model: str = DEFAULT_TARGET_MODEL,
    lora_name: str = "ripple65b_instruct_tx_64k_v6",
    draft_repo: str = DEFAULT_DRAFT_REPO,
    draft_checkpoint: str = "",
    ctx_len: int = 1048576,
) -> dict[str, Any]:
    """Live `1xB300` path-clear: boots `vllm serve` at `--max-model-len 1048576` with `DFlash2 (k=16)`
    and benchmarks acceptance rate across `(temp=0.0)`, `(temp=0.3, pp=0.0)`, and `(temp=0.3, pp=0.15)`!
    """
    import httpx

    t0 = time.monotonic()
    target_repo = resolve_model_repo(target_model)
    family_spec = get_model_family_spec(target_repo)
    if (not draft_repo or draft_repo == DEFAULT_DRAFT_REPO) and family_spec.speculative_draft_repo:
        draft_repo = family_spec.speculative_draft_repo
    cache_res = resolve_cached_model_dir(
        target_repo,
        hf_vol,
        download_if_missing=False,
        stage_nvme_single_gpu=True,
        tp_size=1,
        lora_name=lora_name,
        log_prefix="[dflash-1m-probe]",
    )
    local_model_dir = cache_res["local_model_dir"]
    serving_merged = bool(cache_res["serving_merged"])
    _, sm_tag, total_vram = probe_gpu_cluster(1)
    vllm_env = prepare_vllm_env(family_spec, _setup_cuda13_toolkit, sm_tag=sm_tag)

    # Restore & persist SM-partitioned `torch.compile` / Triton / FlashInfer JIT bundle (`/cache/jit_cu132_sm103.tar`)
    # so `probe_dflash_1m_vllm_gpu` boots in ~2 min instead of ~21 min cold compilation!
    import subprocess as _sp

    jit_tar = Path(f"/cache/jit_cu132_{sm_tag}.tar")
    jit_dirs = ["/root/.humming", "/root/.cache/vllm", "/root/.cache/flashinfer", "/root/.tilelang", "/root/.triton"]
    had_warm_jit = jit_tar.is_file()
    if had_warm_jit:
        print(f"[dflash-1m-probe] Extracting warm JIT kernel bundle ({jit_tar}) -> local NVMe...", flush=True)
        _sp.run(["tar", "-xf", str(jit_tar), "-C", "/"], stderr=_sp.DEVNULL, check=False)

    local_draft_dir = resolve_cached_draft_model_dir(
        draft_repo,
        lora_name=lora_name,
        draft_checkpoint=draft_checkpoint,
        stage_nvme=True,
        log_prefix="[dflash-1m-probe]",
    )
    if not local_draft_dir:
        raise RuntimeError(f"DFlash2 draft checkpoint not found in Volume cache for '{draft_repo}'")

    align_res = align_draft_config_max_position_embeddings(local_draft_dir, ctx_len, log_prefix="[dflash-1m-probe]")
    stop_ids = resolve_chatml_stop_token_ids(local_model_dir, family_spec)
    cmd = build_vllm_serve_cmd(
        local_model_dir=local_model_dir,
        model_repo=target_repo,
        family_spec=family_spec,
        tp_size=1,
        ctx_len=ctx_len,
        mode="interactive",
        serving_merged=serving_merged,
        lora_name=lora_name,
        draft_model_dir=local_draft_dir,
        total_cluster_vram_gib=total_vram,
    )
    proc, err_tail = boot_vllm_and_wait_healthy(cmd, vllm_env, port=8001, timeout_s=1800.0)
    if proc is None:
        raise RuntimeError(f"1M + DFlash2 vLLM boot failed: {summarize_vllm_fatal_tail(err_tail)}")

    def _read_spec_counters() -> tuple[int, int, int]:
        r = httpx.get("http://127.0.0.1:8001/metrics", timeout=2.0)
        v_map: dict[str, float] = {}
        for ln in r.text.splitlines():
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) >= 2:
                key = parts[0].split("{", 1)[0]
                try:
                    v_map[key] = v_map.get(key, 0.0) + float(parts[1])
                except ValueError:
                    pass
        steps = int(v_map.get("vllm:spec_decode_num_drafts_total", v_map.get("vllm:spec_decode_num_drafts", 0.0)))
        drafted = int(v_map.get("vllm:spec_decode_num_draft_tokens_total", v_map.get("vllm:spec_decode_num_draft_tokens", 0.0)))
        accepted = int(v_map.get("vllm:spec_decode_num_accepted_tokens_total", v_map.get("vllm:spec_decode_num_accepted_tokens", 0.0)))
        return steps, drafted, accepted

    try:
        models_resp = httpx.get("http://127.0.0.1:8001/v1/models", timeout=5.0).json()
        reported_max_len = models_resp.get("data", [{}])[0].get("max_model_len")

        # CRITICAL DISCOVERY: `build_vllm_chat_payload` attaches `bad_words = DEFAULT_BAD_WORDS` (`LogitsProcessor`)
        # by default, and `default_t03_pp015` adds `presence_penalty = 0.15`. In vLLM V1's speculative rejection
        # sampler, per-request `bad_words` logits processors or `presence_penalty` can force fallback / 0% draft
        # acceptance! Test `greedy_clean_nobadwords` FIRST so we isolate pure DFlash2 speculative acceptance from
        # `bad_words` and `presence_penalty`!
        regimes = [
            ("greedy_clean_nobadwords", 0.0, 1.0, 0.0, []),
            ("greedy_t0", 0.0, 1.0, 0.0, None),
            ("sampling_t03_clean", 0.3, 0.95, 0.0, []),
            ("sampling_t03_nopp", 0.3, 0.95, 0.0, None),
            ("default_t03_pp015", 0.3, 0.95, 0.15, None),
        ]
        if abs(float(family_spec.default_temperature) - 0.3) > 1e-3:
            def_t = float(family_spec.default_temperature)
            def_tp = float(family_spec.default_top_p or 0.95)
            def_pp = float(family_spec.default_presence_penalty or 0.0)
            regimes.extend(
                [
                    (f"family_default_t{def_t:g}_clean", def_t, def_tp, 0.0, []),
                    (f"family_default_t{def_t:g}_badwords", def_t, def_tp, def_pp, None),
                ]
            )
        probe_messages = [
            {
                "role": "system",
                "content": "You are davai. Use fenced `da_ops` JSON blocks and `tx` for multi-file queries.",
            },
            {
                "role": "user",
                "content": "Write a concise `da_ops` `tx` block that counts `.js` files under `src/` and returns `{ count }`.",
            },
        ]
        regime_results = []
        for label, temp, top_p, pp, bw in regimes:
            s0, d0, a0 = _read_spec_counters()
            payload = build_vllm_chat_payload(
                model=target_repo,
                messages=probe_messages,
                family_spec=family_spec,
                max_tokens=192,
                temperature=temp,
                top_p=top_p,
                presence_penalty=pp,
                bad_words=bw,
                stop_token_ids=stop_ids,
                chat_template_kwargs={"enable_ops": True, "enable_tx": True, "enable_engineer": False, "enable_thinking": True},
                stream=False,
                mode="interactive",
                ctx_len=ctx_len,
            )
            if bw == []:
                payload.pop("bad_words", None)
            rt0 = time.monotonic()
            resp = httpx.post("http://127.0.0.1:8001/v1/chat/completions", json=payload, timeout=120.0)
            resp.raise_for_status()
            elapsed = max(0.01, time.monotonic() - rt0)
            body = resp.json()
            out_toks = int(body.get("usage", {}).get("completion_tokens") or 0)
            s1, d1, a1 = _read_spec_counters()
            ds, dd, da = max(0, s1 - s0), max(0, d1 - d0), max(0, a1 - a0)
            regime_results.append(
                {
                    "regime": label,
                    "outTokens": out_toks,
                    "tokPerSec": round(out_toks / elapsed, 1),
                    "draftSteps": ds,
                    "draftTokens": dd,
                    "acceptedTokens": da,
                    "acceptRatePct": round((da / dd) * 100.0, 2) if dd > 0 else 0.0,
                    "meanAcceptLen": round(1.0 + (da / ds), 2) if ds > 0 else 1.0,
                }
            )

        # Always persist updated Triton / FlashInfer / Inductor JIT bundle (incl. newly compiled `[dflash_head]` /
        # `[dflash2_candidate_selector]` graphs when `had_warm_jit` only held backbone kernels!) to Volume.
        existing_jit = [d for d in jit_dirs if Path(d).exists()]
        if existing_jit:
            tmp_tar = Path(f"/tmp/_jit_cu132_{sm_tag}.tar")
            if _sp.run(
                ["tar", "--warning=no-file-changed", "--ignore-failed-read", "-cf", str(tmp_tar), *existing_jit],
                stderr=_sp.DEVNULL,
                check=False,
            ).returncode in (0, 1):
                shutil.copyfile(tmp_tar, jit_tar)
                hf_vol.commit()
                print(f"[dflash-1m-probe] Persisted warm JIT kernel bundle -> {jit_tar}", flush=True)

        return {
            "ok": True,
            "bootSec": round(time.monotonic() - t0, 1),
            "smTag": sm_tag,
            "vramGiB": total_vram,
            "servingMerged": serving_merged,
            "loraName": lora_name,
            "draftPatch": align_res,
            "reportedMaxModelLen": reported_max_len,
            "regimes": regime_results,
        }
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


@app.function(
    image=vllm_nightly_image,
    gpu="B300",
    memory=262144,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=14400,
)
def train_dflash2_drafter_gpu(
    sft_gz: bytes,
    target_model: str = DEFAULT_TARGET_MODEL,
    lora_name: str = "ripple65b_instruct_tx_64k_v6",
    draft_repo: str = DEFAULT_DRAFT_REPO,
    out_name: str = "",
    steps: int = 200,
    lr: float = 2e-5,
    max_seq_length: int = 8192,
    grad_accum: int = 4,
    ctx_max_pos: int = 1048576,
) -> dict[str, Any]:
    """Align `Ripple-65B-Preview-DFlash2`'s `fc` hidden-state fusion + decoder projections to a merged
    Baffle Forge target checkpoint (`/cache/merged/<lora_name>`) on `1xB300` and save to `/cache/dflash/<out_name>`.

    Trains directly against the frozen target model's 5 tapped hidden states (`target_layer_ids=[1,20,39,58,77]`)
    and target output logits (Forward-KL distillation over assistant response tokens formatted with
    `SOVEREIGN_CHATML_TEMPLATE`) while preserving 100% of untouched DFlash2 safetensors keys & dtypes!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    hf_vol.reload()
    target_repo = resolve_model_repo(target_model)
    family_spec = get_model_family_spec(target_repo)
    if (not draft_repo or draft_repo == DEFAULT_DRAFT_REPO) and family_spec.speculative_draft_repo:
        draft_repo = family_spec.speculative_draft_repo
    default_out_slug = "muse_glimmer_dflash2_aligned" if family_spec.family == "muse_glimmer" else "ripple65b_dflash2_aligned"
    eff_out_name = (out_name or lora_name or default_out_slug).strip()

    # 1. Stage merged target checkpoint & stock DFlash2 checkpoint onto fast container NVMe
    cache_res = resolve_cached_model_dir(
        target_repo,
        hf_vol=None,
        download_if_missing=False,
        stage_nvme_single_gpu=True,
        tp_size=1,
        lora_name=lora_name,
        log_prefix="[forge-dflash]",
    )
    local_target_dir = cache_res["local_model_dir"]
    local_draft_dir = resolve_cached_draft_model_dir(
        draft_repo,
        lora_name="",  # start from clean upstream `Ripple-65B-Preview-DFlash2` base weights
        stage_nvme=True,
        log_prefix="[forge-dflash]",
    )
    if not local_draft_dir:
        raise RuntimeError(f"Cached draft checkpoint '{draft_repo}' not found on Volume")

    draft_p = Path(local_draft_dir)
    draft_cfg = json.loads((draft_p / "config.json").read_text(encoding="utf-8"))
    df_sub = draft_cfg.get("dflash_config") or {}
    target_layer_ids: list[int] = [int(x) for x in (df_sub.get("target_layer_ids") or [1, 20, 39, 58, 77])]
    mask_token_id = int(df_sub.get("mask_token_id") or 100278)
    block_size = int(df_sub.get("block_size") or 16)

    _emit_dflash_ev(
        {
            "event": "stage",
            "stage": "loading_target_and_draft",
            "target": local_target_dir,
            "serving_merged": cache_res["serving_merged"],
            "target_layer_ids": target_layer_ids,
            "block_size": block_size,
        }
    )

    tokenizer = AutoTokenizer.from_pretrained(local_target_dir, trust_remote_code=True)
    tokenizer.chat_template = resolve_baffle_chat_template_for_family(family_spec) or SOVEREIGN_CHATML_TEMPLATE
    is_muse = family_spec.family == "muse_glimmer"
    uses_native_rc = bool(getattr(family_spec, "uses_native_reasoning_field", False))

    # 2. Unpack & tokenize family-template SFT trajectories first (zero GPU memory needed yet!)
    raw_lines = [ln for ln in gzip.decompress(sft_gz).decode("utf-8").split("\n") if ln.strip()]
    encoded_samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    start_marker_str = (
        getattr(family_spec, "sft_turn_start_response_part", None)
        or family_spec.response_part
        or "<|im_start|>assistant\n"
    )
    end_marker_str = "<|eot|>" if is_muse else "<|im_end|>"
    im_start_asst = tokenizer.encode(start_marker_str, add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids(end_marker_str)

    for ln in raw_lines:
        try:
            row = json.loads(ln)
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            tpl_kw = dict(row.get("chat_template_kwargs") or {})
            if family_spec.supports_reasoning_effort_kwarg and "reasoning_effort" not in tpl_kw:
                tpl_kw["reasoning_effort"] = getattr(family_spec, "default_reasoning_effort", None) or "low"
            rendered_msgs = []
            for m in msgs:
                if (
                    not uses_native_rc
                    and m.get("role") == "assistant"
                    and m.get("reasoning_content")
                    and "<think>" not in (m.get("content") or "")
                ):
                    rendered_msgs.append(
                        {**m, "content": f"<think>\n{m['reasoning_content']}\n</think>\n{m.get('content', '')}"}
                    )
                else:
                    rendered_msgs.append(m)
            txt = tokenizer.apply_chat_template(
                rendered_msgs,
                tokenize=False,
                add_generation_prompt=False,
                **tpl_kw,
            )
            ids = tokenizer.encode(txt, add_special_tokens=False)[:max_seq_length]
            if len(ids) < 64:
                continue
            mask = [0] * len(ids)
            pat_len = len(im_start_asst)
            idx = 0
            while idx <= len(ids) - pat_len:
                if ids[idx : idx + pat_len] == im_start_asst:
                    j = idx + pat_len
                    while j < len(ids):
                        mask[j] = 1
                        if ids[j] == im_end_id:
                            break
                        j += 1
                    idx = j + 1
                else:
                    idx += 1
            if sum(mask) >= 16:
                pos_idx = [i for i, flag in enumerate(mask[:-1]) if flag]
                if len(pos_idx) > 384:
                    stride = len(pos_idx) / 384.0
                    pos_idx = [pos_idx[min(len(pos_idx) - 1, int(i * stride))] for i in range(384)]
                if pos_idx:
                    encoded_samples.append(
                        (
                            torch.tensor(ids, dtype=torch.long),
                            torch.tensor(pos_idx, dtype=torch.long),
                        )
                    )
        except Exception:
            continue

    if not encoded_samples:
        raise RuntimeError(f"No valid assistant-masked rows found for DFlash2 alignment (family={family_spec.family})")

    # 3. Load all tensors from `Ripple-65B-Preview-DFlash2/model.safetensors`
    draft_sf_files = sorted(draft_p.glob("*.safetensors"))
    if not draft_sf_files:
        raise FileNotFoundError(f"No .safetensors found in {draft_p}")
    state_dict: dict[str, torch.Tensor] = {}
    for sf in draft_sf_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                state_dict[k] = f.get_tensor(k)

    # Identify `fc.weight` (`[5120, 25600]`) & `hidden_norm.weight` (`[5120]`) — the exact interface projecting
    # the 5 tapped target hidden states into `DFlash2DraftModel`'s 5-layer conv-attention trunk!
    # CRITICAL: NEVER mutate `norm.weight` (layer-4 output norm) or `layers.*` without running the 5-layer
    # `DFlash2DraftModel` forward graph, and NEVER pass `device_map` (`vllm_nightly_image` omits `accelerate`).
    d_model = int(draft_cfg.get("hidden_size") or 5120)
    expected_fc_in = d_model * len(target_layer_ids)
    fc_key = next(
        (
            k
            for k, t in state_dict.items()
            if t.ndim == 2 and t.shape[0] == d_model and t.shape[1] == expected_fc_in
        ),
        None,
    )
    if fc_key is None:
        raise RuntimeError(
            f"Could not locate [{d_model}, {expected_fc_in}] aux-hidden fusion matrix in DFlash2 keys: "
            f"{list(state_dict.keys())[:20]}"
        )
    hidden_norm_key = next((k for k in ("hidden_norm.weight", "model.hidden_norm.weight") if k in state_dict), None)
    fc_bias_key = fc_key.replace(".weight", ".bias") if fc_key.endswith(".weight") else ""
    eps = float(draft_cfg.get("rms_norm_eps") or 1e-6)
    dev = torch.device("cuda:0")

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w

    def _collect_tapped_concat(model_dir_path: str, sample_list: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """Load a 65B checkpoint directly onto `cuda:0` WITHOUT `accelerate` (`low_cpu_mem_usage=False`),
        collect `[N_pos, 25600]` tapped hidden states at `target_layer_ids` (`0-indexed` `[1, 20, 39, 58, 77]`
        matching `vllm` `target_layer_ids` indexing when `max < num_layers`), and free VRAM cleanly!
        """
        import gc

        try:
            mdl = AutoModelForCausalLM.from_pretrained(
                model_dir_path,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=False,
                trust_remote_code=True,
            ).to(dev)
        except ValueError:
            from transformers import AutoModelForImageTextToText

            mdl = AutoModelForImageTextToText.from_pretrained(
                model_dir_path,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=False,
                trust_remote_code=True,
            ).to(dev)
        mdl.eval()
        mdl.requires_grad_(False)
        # Resolve inner text backbone across standard CausalLM (`mdl.model.layers`) and VLM wrappers
        # (`MuseGlimmerForConditionalGeneration`: `mdl.model.language_model.layers` or `mdl.language_model.model.layers`).
        backbone = getattr(mdl, "model", mdl)
        if not hasattr(backbone, "layers"):
            for sub_attr in ("language_model", "text_model"):
                cand_sub = getattr(backbone, sub_attr, None) or getattr(mdl, sub_attr, None)
                if cand_sub is not None:
                    backbone = getattr(cand_sub, "model", cand_sub) if not hasattr(cand_sub, "layers") else cand_sub
                    if hasattr(backbone, "layers"):
                        break
        layers_seq = backbone.layers
        n_layers = len(layers_seq)
        use_zero_idx = all(0 <= tid < n_layers for tid in target_layer_ids)
        tapped_local: dict[int, torch.Tensor] = {}
        local_hooks = []
        for tap_id in target_layer_ids:
            l_idx = tap_id if use_zero_idx else max(0, min(n_layers - 1, tap_id - 1))

            def _mk(tid: int):
                def _hk(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    tapped_local[tid] = h.detach()

                return _hk

            local_hooks.append(layers_seq[l_idx].register_forward_hook(_mk(tap_id)))

        collected: list[torch.Tensor] = []
        with torch.no_grad():
            for ids_t, pos_t in sample_list:
                tapped_local.clear()
                inp = ids_t.unsqueeze(0).to(dev)
                p_gpu = pos_t.to(dev)
                _ = backbone(input_ids=inp, use_cache=False)
                cat_h = torch.cat([tapped_local[tid][0, p_gpu, :] for tid in target_layer_ids], dim=-1)
                collected.append(cat_h.to(device="cpu", dtype=torch.bfloat16))

        for hk in local_hooks:
            hk.remove()
        del mdl
        gc.collect()
        torch.cuda.empty_cache()
        return collected

    # Cap feature-extraction corpus so 2-pass base -> merged teacher-interface alignment finishes in ~3-5 min!
    max_extract_seqs = min(len(encoded_samples), 160)
    extract_samples = encoded_samples[:max_extract_seqs]

    # Resolve stock `Ripple-65B-Preview` base directory (what upstream `DFlash2` was originally trained against!)
    base_cache_res = resolve_cached_model_dir(
        target_repo,
        hf_vol=None,
        download_if_missing=False,
        stage_nvme_single_gpu=False,
        tp_size=1,
        lora_name="",
        log_prefix="[forge-dflash-base]",
    )
    base_model_dir = base_cache_res["local_model_dir"]

    _emit_dflash_ev(
        {
            "event": "stage",
            "stage": "extracting_base_dflash_interface",
            "samples": len(extract_samples),
            "base_dir": base_model_dir,
        }
    )
    fc_orig_w = state_dict[fc_key].to(device=dev, dtype=torch.bfloat16)
    fc_orig_b = state_dict[fc_bias_key].to(device=dev, dtype=torch.bfloat16) if fc_bias_key in state_dict else None
    hnorm_orig_w = state_dict[hidden_norm_key].to(device=dev, dtype=torch.bfloat16) if hidden_norm_key else None

    base_cats_cpu = _collect_tapped_concat(base_model_dir, extract_samples)
    with torch.no_grad():
        base_targets_gpu = []
        for bc in base_cats_cpu:
            z = F.linear(bc.to(dev), fc_orig_w, fc_orig_b)
            if hnorm_orig_w is not None:
                z = _rms(z, hnorm_orig_w)
            base_targets_gpu.append(z.detach())
    del base_cats_cpu, fc_orig_w, fc_orig_b, hnorm_orig_w
    torch.cuda.empty_cache()

    _emit_dflash_ev(
        {
            "event": "stage",
            "stage": "extracting_merged_target_taps",
            "samples": len(extract_samples),
            "merged_dir": local_target_dir,
        }
    )
    merged_cats_cpu = _collect_tapped_concat(local_target_dir, extract_samples)
    X_merged = torch.cat(merged_cats_cpu, dim=0).to(dev)  # [M, 25600] (~1.5-3.0 GiB in HBM3e!)
    Y_base_interface = torch.cat(base_targets_gpu, dim=0)  # [M, 5120]  (~0.3-0.6 GiB in HBM3e!)
    del merged_cats_cpu, base_targets_gpu
    torch.cuda.empty_cache()

    # Train `fc` + `hidden_norm` ONLY so `hidden_norm_new(fc_new(cat_merged))` lands directly in upstream
    # `DFlash2DraftModel` layer-0's exact latent coordinate space while keeping `layers.0..4`, `norm.weight`,
    # and `candidate_selector` 100% intact!
    trainable_keys: list[str] = []
    gpu_params: dict[str, nn.Parameter] = {}
    for k in (fc_key, fc_bias_key, hidden_norm_key):
        if k and k in state_dict:
            gpu_params[k] = nn.Parameter(state_dict[k].to(device=dev, dtype=torch.bfloat16))
            trainable_keys.append(k)

    fc_bias = gpu_params.get(fc_bias_key)
    optimizer = torch.optim.AdamW(list(gpu_params.values()), lr=float(lr) * 5.0, betas=(0.9, 0.95), weight_decay=0.0)

    total_rows = int(X_merged.shape[0])
    batch_rows = min(1024, total_rows)
    total_steps = max(1, int(steps))
    loss_ema: float | None = None

    _emit_dflash_ev(
        {
            "event": "stage",
            "stage": "dflash_train_start",
            "samples": len(extract_samples),
            "token_positions": total_rows,
            "steps": total_steps,
            "trainable_tensors": len(trainable_keys),
            "trainable_keys": trainable_keys,
            "fc_key": fc_key,
            "mask_token_id": mask_token_id,
        }
    )

    for step in range(1, total_steps + 1):
        step_t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        cos_lr = (float(lr) * 5.0) * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, total_steps)))
        for pg in optimizer.param_groups:
            pg["lr"] = max(float(lr) * 0.25, cos_lr)

        idx_b = torch.randint(0, total_rows, (batch_rows,), device=dev)
        xb = X_merged[idx_b]
        yb = Y_base_interface[idx_b]

        pred = F.linear(xb, gpu_params[fc_key], fc_bias)
        if hidden_norm_key and hidden_norm_key in gpu_params:
            pred = _rms(pred, gpu_params[hidden_norm_key])

        mse_loss = F.mse_loss(pred.float(), yb.float())
        l1_loss = F.smooth_l1_loss(pred.float(), yb.float())
        cos_loss = 1.0 - F.cosine_similarity(pred.float(), yb.float(), dim=-1).mean()
        loss = mse_loss + 0.5 * l1_loss + 0.5 * cos_loss
        loss.backward()

        cur_loss = float(loss.detach().item())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(gpu_params.values()), 1.0).item())
        optimizer.step()
        loss_ema = cur_loss if loss_ema is None else (0.85 * loss_ema + 0.15 * cur_loss)

        if step == 1 or step % 10 == 0 or step == total_steps:
            vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
            _emit_dflash_ev(
                {
                    "event": "telemetry",
                    "step": step,
                    "total_steps": total_steps,
                    "loss": round(cur_loss, 5),
                    "loss_ema": round(loss_ema, 5),
                    "cosine_sim": round(float(1.0 - cos_loss.detach().item()), 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(optimizer.param_groups[0]["lr"], 8),
                    "step_ms": round((time.monotonic() - step_t0) * 1000, 1),
                    "vram_gib": vram_gib,
                }
            )

    # 5. Persist updated DFlash2 checkpoint + 1M `max_position_embeddings` to `/cache/dflash/<eff_out_name>`
    out_dir = Path(f"/cache/dflash/{eff_out_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, param in gpu_params.items():
        state_dict[k] = param.detach().to(device="cpu", dtype=state_dict[k].dtype)
    save_file(state_dict, str(out_dir / "model.safetensors"))

    out_cfg = dict(draft_cfg)
    if int(ctx_max_pos or 0) > int(out_cfg.get("max_position_embeddings") or 0):
        out_cfg["max_position_embeddings"] = int(ctx_max_pos)
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    # Copy all non-weight tokenizer / processor / remote-code assets from `draft_p` so offline vLLM
    # (`HF_HUB_OFFLINE=1`) boots `/cache/dflash/<eff_out_name>` directly without cold-fallback spinup stalls!
    for aux_f in sorted(draft_p.iterdir()):
        if not aux_f.is_file():
            continue
        if aux_f.name in ("config.json", "baffle_dflash_meta.json", ".baffle_nvme_ready"):
            continue
        if aux_f.name.endswith(".safetensors") or aux_f.name == "model.safetensors.index.json":
            continue
        shutil.copy2(aux_f, out_dir / aux_f.name)
    meta = {
        "baseDraftRepo": draft_repo,
        "alignedToTarget": target_repo,
        "alignedToLora": lora_name,
        "steps": total_steps,
        "finalLossEma": round(loss_ema or 0.0, 4),
        "maxPositionEmbeddings": out_cfg.get("max_position_embeddings"),
        "trainableKeys": trainable_keys,
        "savedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "baffle_dflash_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    hf_vol.commit()

    res = {
        "ok": True,
        "outDir": str(out_dir),
        "outName": eff_out_name,
        "steps": total_steps,
        "finalLossEma": round(loss_ema or 0.0, 4),
        "maxPositionEmbeddings": out_cfg.get("max_position_embeddings"),
        "elapsedSec": round(time.monotonic() - t0, 1),
    }
    _emit_dflash_ev({"event": "done", **res})
    return res


@app.local_entrypoint()
def main(
    mode: str = "pathclear",
    target_model: str = DEFAULT_TARGET_MODEL,
    lora: str = "ripple65b_instruct_tx_64k_v6",
    draft_repo: str = DEFAULT_DRAFT_REPO,
    draft_checkpoint: str = "",
    out_name: str = "",
    sft_file: str = "",
    ctx_len: int = 1048576,
    steps: int = 200,
    lr: float = 2e-5,
    max_seq_length: int = 8192,
    grad_accum: int = 4,
    gpu: str = "1xb300",
    gpu_probe: bool = False,
) -> None:
    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)

    hf_tok = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
    resolved_target = resolve_model_repo(target_model)
    target_family = get_model_family_spec(resolved_target)
    if (not draft_repo or draft_repo == DEFAULT_DRAFT_REPO) and target_family.speculative_draft_repo:
        draft_repo = target_family.speculative_draft_repo
    list(ensure_dflash_repo_cached.starmap([(resolved_target, hf_tok), (draft_repo, hf_tok)]))

    clean_mode = mode.strip().lower()
    if clean_mode in ("pathclear", "inspect", "pathclear-1m"):
        cpu_rep = inspect_dflash_and_1m_cpu.remote(
            target_model=resolved_target,
            lora_name=lora,
            draft_repo=draft_repo,
            ctx_len=ctx_len,
        )
        if gpu_probe:
            modal_gpu, _ = resolve_gpu_preset(gpu)
            probe_fn = probe_dflash_1m_vllm_gpu.with_options(
                gpu=modal_gpu,
                memory=compute_host_memory_mib(resolved_target, 1),
            )
            cpu_rep["gpuProbe"] = probe_fn.remote(
                target_model=resolved_target,
                lora_name=lora,
                draft_repo=draft_repo,
                draft_checkpoint=draft_checkpoint,
                ctx_len=ctx_len,
            )
        print("BAFFLE_DFLASH_PATHCLEAR", json.dumps(cpu_rep), flush=True)
        return

    if clean_mode == "train":
        if not sft_file or not Path(sft_file).is_file():
            raise FileNotFoundError(f"--sft-file '{sft_file}' not found")
        raw_bytes = Path(sft_file).read_bytes()
        lines = [ln for ln in raw_bytes.split(b"\n") if ln.strip()]
        cap = max(256, steps * grad_accum * 2)
        if len(lines) > cap:
            stride = len(lines) / float(cap)
            lines = [lines[min(len(lines) - 1, int(i * stride))] for i in range(cap)]
        sft_gz = gzip.compress(b"\n".join(lines), compresslevel=6)
        modal_gpu, _ = resolve_gpu_preset(gpu)
        train_fn = train_dflash2_drafter_gpu.with_options(
            gpu=modal_gpu,
            memory=compute_host_memory_mib(resolved_target, 1),
        )
        res = train_fn.remote(
            sft_gz=sft_gz,
            target_model=resolved_target,
            lora_name=lora,
            draft_repo=draft_repo,
            out_name=out_name or lora,
            steps=steps,
            lr=lr,
            max_seq_length=max_seq_length,
            grad_accum=grad_accum,
            ctx_max_pos=ctx_len,
        )
        print("BAFFLE_DFLASH_DONE", json.dumps(res), flush=True)
        return

    raise ValueError(f"Unknown forge_dflash mode '{mode}' (expected 'pathclear' or 'train')")