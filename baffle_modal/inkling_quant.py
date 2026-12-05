"""Post-Merge NVFP4 + MXFP8 Re-Quantizer for Inkling-2 Merged Checkpoints (`baffle_modal/inkling_quant.py`).

Converts Unsloth's BF16 merged checkpoint (`/cache/merged/<adapter>`) into Thinking Machines'
exact hybrid serving layout required by `vllm/models/inkling2/nvidia/{model,moe}.py`:
  - Layers 0..19 (`nvfp4_nearest`):
      * `w{13,2}_weight`                        : `uint8` `[E, N, K // 2]` (packed E2M1 nibbles, RNE)
      * `w{13,2}_weight_scale`                  : `float8_e4m3fn` `[E, N, K // 16]`
      * `w{13,2}_weight_amax`                   : `float32` `[E]`
      * `w{13,2}_weight_outer_scale_denominator`: `float32` `[1]` (`2688.0 = 6.0 * 448.0`)
  - Layers 20..23 (`mxfp8_nearest`):
      * `w{13,2}_weight`                        : `float8_e4m3fn` `[E, N, K]`
      * `w{13,2}_weight_scale`                  : `uint8` `[E, N, K // 32]` (UE8M0 ceil-pow2 exponent)
  - Copies `hf_quant_config.json`, `mtp.safetensors`, `tiktoken` (if present), and sets
    `config.json["quantization_config"]` so `vllm serve` boots natively at ~18.6 GiB.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import time
from pathlib import Path

import modal

CACHE_VOL_NAME = "baffle-hf-cache"
NVFP4_OUTER_DENOM = 2688.0  # 6.0 (max E2M1) * 448.0 (max FP8 E4M3FN)

# Exact identical layer chain as `ephemeral_vllm.vllm_nightly_image` -> 100% Modal image cache hit!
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
)

GPU_ALIASES = {
    "rtx-pro-6000": "RTX-PRO-6000",
    "rtc-pro-6000": "RTX-PRO-6000",
    "1xrtx-pro-6000": "RTX-PRO-6000",
    "b300": "B300",
    "1xb300": "B300",
    "b200": "B200",
    "1xb200": "B200",
    "h100": "H100",
    "1xh100": "H100",
    "h200": "H200",
    "1xh200": "H200",
    "l40s": "L40S",
    "1xl40s": "L40S",
    "l4": "L4",
    "a100": "A100",
    "a100-80gb": "A100-80GB",
}

app = modal.App("baffle-inkling-quant")
hf_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)


def _read_safetensors_header(sf_path: Path) -> dict:
    with open(sf_path, "rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr


def quantize_nvfp4_experts_gpu(w_bf16, torch_mod):
    """Quantize `[E, N, K]` BF16 expert tensor to Inkling2 `nvfp4_nearest` (`amax_denominator = 2688.0`)."""
    e_cnt, n_dim, k_dim = w_bf16.shape
    assert k_dim % 16 == 0, f"NVFP4 K={k_dim} must be divisible by 16"
    w_f32 = w_bf16.float()
    w_amax = w_f32.abs().amax(dim=(1, 2))  # [E], float32
    safe_amax = torch_mod.clamp(w_amax, min=1e-12)
    outer_scale = w_amax / NVFP4_OUTER_DENOM  # [E]

    blocks = w_f32.view(e_cnt, n_dim, k_dim // 16, 16)
    block_max = blocks.abs().amax(dim=-1)  # [E, N, K // 16]
    # Max E2M1 is 6.0 and outer_scale = amax / 2688 -> block_max / (6 * outer_scale) = block_max * (448 / amax)
    raw_scale = torch_mod.where(
        w_amax[:, None, None] > 0,
        (block_max * (448.0 / safe_amax[:, None, None])).clamp(max=448.0),
        torch_mod.zeros_like(block_max),
    )
    w_scale_fp8 = raw_scale.to(torch_mod.float8_e4m3fn)
    eff_scale = w_scale_fp8.float() * outer_scale[:, None, None]  # [E, N, K // 16]

    normed = torch_mod.where(
        eff_scale[..., None] > 0,
        blocks / eff_scale[..., None],
        torch_mod.zeros_like(blocks),
    )
    a = normed.abs()
    # Exact IEEE round-to-nearest-even thresholds matching `vllm/models/inkling2/nvidia/ops/nvfp4.py:_e2m1`
    code = torch_mod.zeros(a.shape, dtype=torch_mod.uint8, device=a.device)
    code = torch_mod.where(a > 0.25, torch_mod.ones_like(code), code)
    code = torch_mod.where(a >= 0.75, torch_mod.full_like(code, 2), code)
    code = torch_mod.where(a > 1.25, torch_mod.full_like(code, 3), code)
    code = torch_mod.where(a >= 1.75, torch_mod.full_like(code, 4), code)
    code = torch_mod.where(a > 2.50, torch_mod.full_like(code, 5), code)
    code = torch_mod.where(a >= 3.50, torch_mod.full_like(code, 6), code)
    code = torch_mod.where(a > 5.00, torch_mod.full_like(code, 7), code)
    sign = torch_mod.signbit(normed).to(torch_mod.uint8) << 3
    e2m1 = (code | sign).view(e_cnt, n_dim, k_dim // 2, 2)
    packed_u8 = (e2m1[..., 0] | (e2m1[..., 1] << 4)).contiguous()
    denom = torch_mod.tensor([NVFP4_OUTER_DENOM], dtype=torch_mod.float32)
    return packed_u8.cpu(), w_scale_fp8.contiguous().cpu(), w_amax.contiguous().cpu(), denom


def quantize_mxfp8_experts_gpu(w_bf16, torch_mod):
    """Quantize `[E, N, K]` BF16 expert tensor to Inkling2 `mxfp8_nearest` (E4M3 + UE8M0 block-32 scales)."""
    e_cnt, n_dim, k_dim = w_bf16.shape
    assert k_dim % 32 == 0, f"MXFP8 K={k_dim} must be divisible by 32"
    groups = w_bf16.float().view(e_cnt, n_dim, k_dim // 32, 32)
    amax = groups.abs().amax(dim=-1)  # [E, N, K // 32]
    raw_scale = amax * (1.0 / 448.0)
    min_scale = 2.0**-127

    # Exact ceil-pow2 UE8M0 exponent rule matching `vllm/models/inkling2/nvidia/ops/mxfp8.py:_mxfp8_block`
    raw_bits = raw_scale.view(torch_mod.int32)
    exponent = ((raw_bits + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = torch_mod.where(
        raw_scale <= min_scale,
        torch_mod.zeros_like(exponent),
        torch_mod.clamp(exponent, max=254),
    )
    scale_fp32 = torch_mod.where(
        exponent == 0,
        torch_mod.full_like(raw_scale, min_scale),
        (exponent << 23).view(torch_mod.float32),
    )
    q_vals = (groups / scale_fp32[..., None]).clamp(-448.0, 448.0).to(torch_mod.float8_e4m3fn)
    return q_vals.view(e_cnt, n_dim, k_dim).contiguous().cpu(), exponent.to(torch_mod.uint8).contiguous().cpu()


def _verify_grid_roundtrip_against_base(base_sf_path: Path, torch_mod) -> dict:
    """Self-test: dequantize 2 experts of layer 0 (NVFP4) and layer 20 (MXFP8) from the official
    `thinkingmachines/Inkling-2-Mini` checkpoint, run our quantizers, and verify reconstruction!
    """
    from safetensors import safe_open

    e2m1_lut = torch_mod.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch_mod.float32,
        device="cuda",
    )
    with safe_open(str(base_sf_path), framework="pt", device="cpu") as f:
        # 1. NVFP4 check (layer 0, first 2 experts)
        u8_ref = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight")[:2].cuda()
        sc_ref = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_scale")[:2].cuda()
        am_ref = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_amax")[:2].cuda()
        dn_ref = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator").cuda()
        lo = e2m1_lut[(u8_ref & 0x0F).long()]
        hi = e2m1_lut[(u8_ref >> 4).long()]
        vals16 = torch_mod.stack([lo, hi], dim=-1).view(2, u8_ref.shape[1], -1, 16)
        deq_nv = (vals16 * sc_ref.float()[..., None] * (am_ref / dn_ref)[:, None, None, None]).view(
            2, u8_ref.shape[1], u8_ref.shape[2] * 2
        )
        # Ensure exact expert amax anchor on grid input by setting 1 element if needed, then round-trip
        u8_got, sc_got, am_got, dn_got = quantize_nvfp4_experts_gpu(deq_nv.bfloat16(), torch_mod)
        lo_g = e2m1_lut[(u8_got.cuda() & 0x0F).long()]
        hi_g = e2m1_lut[(u8_got.cuda() >> 4).long()]
        re_nv = (
            torch_mod.stack([lo_g, hi_g], dim=-1).view(2, u8_ref.shape[1], -1, 16)
            * sc_got.cuda().float()[..., None]
            * (am_got.cuda() / dn_got.cuda())[:, None, None, None]
        ).view_as(deq_nv)
        nvfp4_rel_rmse = float((re_nv - deq_nv).pow(2).mean().sqrt() / deq_nv.pow(2).mean().sqrt())

        # 2. MXFP8 check (layer 20, first 2 experts)
        fp8_ref = f.get_tensor("model.llm.layers.20.mlp.experts.w13_weight")[:2].cuda()
        ue_ref = f.get_tensor("model.llm.layers.20.mlp.experts.w13_weight_scale")[:2].cuda().to(torch_mod.int32)
        sc_mxfp = torch_mod.where(
            ue_ref == 0,
            torch_mod.full(ue_ref.shape, 2.0**-127, dtype=torch_mod.float32, device="cuda"),
            (ue_ref << 23).view(torch_mod.float32),
        )
        deq_mx = (fp8_ref.float().view(2, fp8_ref.shape[1], -1, 32) * sc_mxfp[..., None]).view_as(fp8_ref.float())
        fp8_got, ue_got = quantize_mxfp8_experts_gpu(deq_mx.bfloat16(), torch_mod)
        ue_g32 = ue_got.cuda().to(torch_mod.int32)
        sc_g = torch_mod.where(
            ue_g32 == 0,
            torch_mod.full(ue_g32.shape, 2.0**-127, dtype=torch_mod.float32, device="cuda"),
            (ue_g32 << 23).view(torch_mod.float32),
        )
        re_mx = (fp8_got.cuda().float().view(2, fp8_ref.shape[1], -1, 32) * sc_g[..., None]).view_as(deq_mx)
        mxfp8_rel_rmse = float((re_mx - deq_mx).pow(2).mean().sqrt() / deq_mx.pow(2).mean().sqrt())

    assert nvfp4_rel_rmse < 0.05, f"NVFP4 self-test failed: rel_rmse={nvfp4_rel_rmse}"
    assert mxfp8_rel_rmse < 0.02, f"MXFP8 self-test failed: rel_rmse={mxfp8_rel_rmse}"
    return {"nvfp4GridRelRmse": round(nvfp4_rel_rmse, 6), "mxfp8GridRelRmse": round(mxfp8_rel_rmse, 6)}


def quantize_merged_inkling_checkpoint(
    merged_dir: Path,
    base_dir: Path,
    *,
    force: bool = False,
    max_shard_bytes: int = 4_800_000_000,
    log_fn=print,
) -> dict:
    """Convert BF16 `merged_dir` in place (via crash-safe NVMe staging) to native Inkling2 `NVFP4 + MXFP8`."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    meta_marker = merged_dir / "baffle_quant_meta.json"
    if meta_marker.is_file() and (merged_dir / "hf_quant_config.json").is_file() and not force:
        existing = json.loads(meta_marker.read_text(encoding="utf-8"))
        log_fn(f"[inkling-quant] {merged_dir} is already quantized ({existing.get('totalGiB')} GiB); skipping.")
        return {"skipped": True, **existing}

    if not merged_dir.is_dir():
        raise FileNotFoundError(f"Merged checkpoint directory not found: {merged_dir}")
    qcfg_path = base_dir / "hf_quant_config.json"
    if not qcfg_path.is_file():
        raise FileNotFoundError(f"Missing hf_quant_config.json in base checkpoint: {base_dir}")

    sf_dtype_map = {
        "F32": torch.float32,
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F8_E4M3": torch.float8_e4m3fn,
        "U8": torch.uint8,
    }

    # 1. Read exact target schema (`base_tensors` key -> {dtype, shape, shard}) from `thinkingmachines/Inkling-2-Mini`
    base_qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
    mxfp8_set: set[str] = set()
    nvfp4_set: set[str] = set()
    for grp in base_qcfg.get("model", {}).get("parameter_groups", []):
        if grp.get("compute_dtype") == "mxfp8":
            mxfp8_set.update(grp.get("tensors", []))
        elif grp.get("compute_dtype") == "nvfp4":
            nvfp4_set.update(grp.get("tensors", []))

    base_tensors: dict[str, dict] = {}
    base_sfs = sorted(p for p in base_dir.glob("*.safetensors") if p.name != "mtp.safetensors")
    for bsf in base_sfs:
        hdr = _read_safetensors_header(bsf)
        for k, v in hdr.items():
            base_tensors[k] = {"shard": bsf, "dtype": v["dtype"], "shape": list(v["shape"])}

    selftest = _verify_grid_roundtrip_against_base(base_sfs[0], torch)
    log_fn(f"[inkling-quant] Self-test vs base checkpoint PASSED: {selftest}")

    # 2. Stage conversion on fast container-local NVMe (`/tmp/baffle_quant_stage`)
    stage_dir = Path("/tmp/baffle_quant_stage")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    merged_idx_file = merged_dir / "model.safetensors.index.json"
    if merged_idx_file.is_file():
        wmap = json.loads(merged_idx_file.read_text(encoding="utf-8"))["weight_map"]
        src_shards = sorted({merged_dir / sh for sh in wmap.values()})
    else:
        src_shards = sorted(p for p in merged_dir.glob("*.safetensors") if p.name != "mtp.safetensors")

    written_shards: list[tuple[Path, list[str]]] = []
    cur_tensors: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    emitted_meta: dict[str, tuple[str, list[int]]] = {}
    nvfp4_count = 0
    mxfp8_count = 0
    restored_f32_count = 0

    torch_to_sf = {v: k for k, v in sf_dtype_map.items()}
    expert_re = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight$")

    def flush_shard() -> None:
        nonlocal cur_tensors, cur_bytes
        if not cur_tensors:
            return
        tmp_path = stage_dir / f"_part_{len(written_shards) + 1:05d}.safetensors"
        save_file(cur_tensors, str(tmp_path), metadata={"format": "pt"})
        written_shards.append((tmp_path, list(cur_tensors.keys())))
        cur_tensors = {}
        cur_bytes = 0
        gc.collect()

    def add_out_tensor(name: str, tensor: torch.Tensor) -> None:
        nonlocal cur_bytes, total_bytes
        nbytes = tensor.numel() * tensor.element_size()
        if cur_tensors and (cur_bytes + nbytes > max_shard_bytes):
            flush_shard()
        cur_tensors[name] = tensor.contiguous()
        cur_bytes += nbytes
        total_bytes += nbytes
        emitted_meta[name] = (torch_to_sf[tensor.dtype], list(tensor.shape))

    base_handles: dict[Path, object] = {}

    def get_base_tensor(tname: str) -> torch.Tensor:
        binfo = base_tensors[tname]
        bpath: Path = binfo["shard"]
        if bpath not in base_handles:
            base_handles[bpath] = safe_open(str(bpath), framework="pt", device="cpu")
        return base_handles[bpath].get_tensor(tname)

    for s_idx, sf_path in enumerate(src_shards, 1):
        log_fn(f"[inkling-quant] Processing BF16 shard {s_idx}/{len(src_shards)}: {sf_path.name}...")
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                m_exp = expert_re.match(key)
                if m_exp:
                    w_gpu = f.get_tensor(key).to(device="cuda", non_blocking=True)
                    if key in mxfp8_set:
                        q_w, q_s = quantize_mxfp8_experts_gpu(w_gpu, torch)
                        del w_gpu
                        add_out_tensor(key, q_w)
                        add_out_tensor(f"{key}_scale", q_s)
                        mxfp8_count += 1
                    else:
                        assert key in nvfp4_set or not mxfp8_set
                        q_w, q_s, q_amax, q_denom = quantize_nvfp4_experts_gpu(w_gpu, torch)
                        del w_gpu
                        add_out_tensor(key, q_w)
                        add_out_tensor(f"{key}_scale", q_s)
                        add_out_tensor(f"{key}_amax", q_amax)
                        add_out_tensor(f"{key}_outer_scale_denominator", q_denom)
                        nvfp4_count += 1
                    continue

                if key not in base_tensors:
                    log_fn(f"[inkling-quant] Skipping non-checkpoint auxiliary tensor: {key}")
                    continue

                t_cpu = f.get_tensor(key)
                exp_sf_dtype = base_tensors[key]["dtype"]
                exp_torch_dtype = sf_dtype_map[exp_sf_dtype]
                if t_cpu.dtype != exp_torch_dtype:
                    # If Unsloth downcast an untouched FP32 tensor (e.g. `attn_res`, `gate.bias`, `cross_pass_queries`)
                    # to BF16 during merge, restore exact FP32 bits from base when BF16-rounded values match!
                    if exp_torch_dtype == torch.float32 and t_cpu.dtype == torch.bfloat16:
                        b_f32 = get_base_tensor(key)
                        if b_f32.shape == t_cpu.shape and torch.equal(b_f32.bfloat16(), t_cpu):
                            t_cpu = b_f32
                            restored_f32_count += 1
                        else:
                            t_cpu = t_cpu.to(exp_torch_dtype)
                    else:
                        t_cpu = t_cpu.to(exp_torch_dtype)
                add_out_tensor(key, t_cpu)

    # Backfill any untouched frozen tensors present in `base_tensors` that Unsloth omitted
    missing_from_merged = sorted(set(base_tensors.keys()) - set(emitted_meta.keys()))
    for mkey in missing_from_merged:
        log_fn(f"[inkling-quant] Backfilling untouched base tensor: {mkey}")
        add_out_tensor(mkey, get_base_tensor(mkey))

    flush_shard()
    base_handles.clear()
    torch.cuda.empty_cache()

    # 3. Strict byte-schema verification against `thinkingmachines/Inkling-2-Mini` BEFORE touching `/cache/merged`!
    if set(emitted_meta.keys()) != set(base_tensors.keys()):
        missing = sorted(set(base_tensors.keys()) - set(emitted_meta.keys()))[:10]
        extra = sorted(set(emitted_meta.keys()) - set(base_tensors.keys()))[:10]
        raise RuntimeError(f"Checkpoint tensor key mismatch vs base! missing={missing} extra={extra}")
    for k, (got_dt, got_sh) in emitted_meta.items():
        exp_dt, exp_sh = base_tensors[k]["dtype"], base_tensors[k]["shape"]
        if got_dt != exp_dt or got_sh != exp_sh:
            raise RuntimeError(f"Schema mismatch on {k}: got ({got_dt}, {got_sh}) != expected ({exp_dt}, {exp_sh})")

    num_shards = len(written_shards)
    out_weight_map: dict[str, str] = {}
    for idx, (tmp_path, keys) in enumerate(written_shards, 1):
        final_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        tmp_path.rename(stage_dir / final_name)
        for k in keys:
            out_weight_map[k] = final_name

    (stage_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Copy non-weight files from `merged_dir`, plus `hf_quant_config.json`, `mtp.safetensors`, `tiktoken` from `base_dir`
    for item in merged_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        dst = stage_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    for aux_name in ("hf_quant_config.json", "mtp.safetensors", "tiktoken", "processor_config.json", "chat_template.jinja"):
        src_aux = base_dir / aux_name
        dst_aux = stage_dir / aux_name
        if src_aux.exists() and not dst_aux.exists():
            if src_aux.is_dir():
                shutil.copytree(src_aux, dst_aux, dirs_exist_ok=True)
            else:
                shutil.copy2(src_aux, dst_aux)
    # Always overwrite `hf_quant_config.json` from `base_dir`
    shutil.copy2(qcfg_path, stage_dir / "hf_quant_config.json")

    cfg_file = stage_dir / "config.json"
    base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    cfg_data = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else dict(base_cfg)
    cfg_data.pop("unsloth_version", None)
    if "quantization_config" in base_cfg:
        cfg_data["quantization_config"] = base_cfg["quantization_config"]
    cfg_file.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.monotonic() - t0, 2)
    quant_meta = {
        "quantMethod": "inkling2_nvfp4_mxfp8",
        "nvfp4Projections": nvfp4_count,
        "mxfp8Projections": mxfp8_count,
        "restoredFp32Tensors": restored_f32_count,
        "numShards": num_shards,
        "totalBytes": total_bytes,
        "totalGiB": round(total_bytes / (1024**3), 2),
        "elapsedSec": elapsed,
        **selftest,
    }
    (stage_dir / "baffle_quant_meta.json").write_text(json.dumps(quant_meta, indent=2) + "\n", encoding="utf-8")

    # 5. Atomic-style swap into `/cache/merged/<adapter>` on Modal Volume
    log_fn(f"[inkling-quant] Verified 100% tensor parity ({len(emitted_meta)} tensors, {quant_meta['totalGiB']} GiB). Committing to {merged_dir}...")
    for old_sf in merged_dir.glob("model-*.safetensors"):
        old_sf.unlink()
    if (merged_dir / "model.safetensors.index.json").is_file():
        (merged_dir / "model.safetensors.index.json").unlink()
    for staged_item in stage_dir.iterdir():
        dst = merged_dir / staged_item.name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(staged_item), str(dst))
    shutil.rmtree(stage_dir, ignore_errors=True)
    return quant_meta


@app.function(
    image=vllm_nightly_image,
    gpu="RTX-PRO-6000",
    memory=65536,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=3600,
)
def run_post_merge_quant(
    adapter_name: str = "inkling2_26b_bf_ops_v1",
    force: bool = False,
) -> dict:
    hf_vol.reload()
    snaps = sorted(Path("/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots").glob("*"))
    if not snaps:
        from huggingface_hub import snapshot_download

        base_dir = Path(
            snapshot_download(
                repo_id="thinkingmachines/Inkling-2-Mini",
                cache_dir="/cache/hf/hub",
                token=os.environ.get("BAFFLE_HF_TOKEN") or os.environ.get("HF_TOKEN") or None,
                max_workers=16,
            )
        )
    else:
        base_dir = snaps[-1]

    merged_dir = Path(f"/cache/merged/{adapter_name}")
    meta = quantize_merged_inkling_checkpoint(merged_dir, base_dir, force=force)
    hf_vol.commit()
    return {"adapterName": adapter_name, "mergedDir": str(merged_dir), **meta}


@app.local_entrypoint()
def main(
    adapter_name: str = "inkling2_26b_bf_ops_v1",
    gpu: str = "RTX-PRO-6000",
    force: bool = False,
) -> None:
    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)
    modal_gpu = GPU_ALIASES.get(gpu.strip().lower(), gpu.strip())
    fn = run_post_merge_quant.with_options(gpu=modal_gpu)
    res = fn.remote(adapter_name=adapter_name, force=force)
    print("BAFFLE_QUANT_DONE", json.dumps(res), flush=True)