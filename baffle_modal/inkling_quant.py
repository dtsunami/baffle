"""Post-Merge NVFP4 + MXFP8 Re-Quantizer for Inkling-2 Merged Checkpoints (`baffle_modal/inkling_quant.py`).

Reuses the cached `vllm_nightly_image` and `baffle-hf-cache` Modal Volume so quantization runs with
zero image rebuilds and matches `vllm/models/inkling2/nvidia/model.py`'s exact per-tensor layout.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import modal

from ephemeral_vllm import CACHE_VOL_NAME, vllm_nightly_image

app = modal.App("baffle-inkling-quant")
hf_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)


def _read_safetensors_header(sf_path: Path) -> dict:
    with open(sf_path, "rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr


@app.function(
    image=vllm_nightly_image,
    cpu=4.0,
    memory=16384,
    volumes={"/cache": hf_vol},
    timeout=600,
)
def inspect_inkling_formats(adapter_name: str = "inkling2_26b_bf_ops_v1") -> dict:
    import vllm.models.inkling2.nvidia.model as ink_mod

    hf_vol.reload()
    src_code = inspect.getsource(ink_mod)

    # Locate base `thinkingmachines/Inkling-2-Mini` snapshot on volume
    snaps = sorted(Path("/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots").glob("*"))
    base_dir = snaps[-1] if snaps else None
    merged_dir = Path(f"/cache/merged/{adapter_name}")

    out: dict = {
        "inkling_model_py_len": len(src_code),
        "inkling_model_py": src_code,
        "base_dir": str(base_dir) if base_dir else None,
        "merged_dir_exists": merged_dir.is_dir(),
    }

    if base_dir and base_dir.is_dir():
        out["base_files"] = sorted(p.name for p in base_dir.iterdir())
        qcfg = base_dir / "hf_quant_config.json"
        if qcfg.is_file():
            out["base_hf_quant_config"] = json.loads(qcfg.read_text(encoding="utf-8"))
        cfg = base_dir / "config.json"
        if cfg.is_file():
            out["base_config"] = json.loads(cfg.read_text(encoding="utf-8"))
        idx_file = base_dir / "model.safetensors.index.json"
        if idx_file.is_file():
            idx = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            sample_shards = set()
            for k, sh in idx.items():
                if any(p in k for p in ("layers.0.", "layers.19.", "layers.20.", "layers.23.", "embed_tokens")):
                    sample_shards.add(sh)
            base_tensors = {}
            for sh in sorted(sample_shards):
                hdr = _read_safetensors_header(base_dir / sh)
                for k, v in hdr.items():
                    if any(p in k for p in ("layers.0.", "layers.19.", "layers.20.", "layers.23.", "embed_tokens", "lm_head")):
                        base_tensors[k] = v
            out["base_sample_tensors"] = base_tensors
        else:
            sfs = sorted(base_dir.glob("*.safetensors"))
            base_tensors = {}
            for sf in sfs:
                hdr = _read_safetensors_header(sf)
                for k, v in hdr.items():
                    if any(p in k for p in ("layers.0.", "layers.19.", "layers.20.", "layers.23.", "embed_tokens", "lm_head")):
                        base_tensors[k] = {"shard": sf.name, **v}
            out["base_sample_tensors"] = base_tensors

    if merged_dir.is_dir():
        out["merged_files"] = sorted(p.name for p in merged_dir.iterdir())
        mcfg = merged_dir / "config.json"
        if mcfg.is_file():
            out["merged_config"] = json.loads(mcfg.read_text(encoding="utf-8"))
        midx_file = merged_dir / "model.safetensors.index.json"
        if midx_file.is_file():
            midx = json.loads(midx_file.read_text(encoding="utf-8"))["weight_map"]
            sample_shards = set()
            for k, sh in midx.items():
                if any(p in k for p in ("layers.0.", "layers.19.", "layers.20.", "layers.23.", "embed_tokens", "lm_head")):
                    sample_shards.add(sh)
            merged_tensors = {}
            for sh in sorted(sample_shards):
                hdr = _read_safetensors_header(merged_dir / sh)
                for k, v in hdr.items():
                    if any(p in k for p in ("layers.0.", "layers.19.", "layers.20.", "layers.23.", "embed_tokens", "lm_head")):
                        merged_tensors[k] = {"shard": sh, **v}
            out["merged_sample_tensors"] = merged_tensors

    # Also check available FP4 / MXFP8 quant helpers inside `vllm_nightly_image`
    avail = {}
    for mod_name in ("flashinfer", "flashinfer.fp4_quantization", "vllm._custom_ops", "torchao", "modelopt"):
        try:
            m = __import__(mod_name, fromlist=["*"])
            avail[mod_name] = [x for x in dir(m) if any(t in x.lower() for t in ("fp4", "fp8", "mxfp", "nvfp", "quant", "scale"))]
        except Exception as e:
            avail[mod_name] = f"ERR: {e}"
    out["available_quant_ops"] = avail
    return out


@app.local_entrypoint()
def main(adapter_name: str = "inkling2_26b_bf_ops_v1", inspect_only: bool = False) -> None:
    if inspect_only:
        res = inspect_inkling_formats.remote(adapter_name=adapter_name)
        Path("_inkling_inspect.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE _inkling_inspect.json", "base_dir=", res.get("base_dir"), "merged=", res.get("merged_dir_exists"))