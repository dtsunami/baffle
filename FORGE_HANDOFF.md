# Baffle Forge — Completed `Inkling-2-Mini` SFT + DPO + Native `NVFP4/MXFP8` Handoff

## 1. Completed & Production-Verified State (`107/107` unit tests · `100%` Forge Eval Pass@1)

### A. Air-Gap Multi-Harness Sync (`Rig A -> iPhone -> Rig B`)
- **Live transfer completed:** `124` sentinel-scrubbed cross-machine sessions (`davai: 87`, `davag: 26`, `blenderbot: 11` + `742` `@sym` tokens, `10.78 MB` AES-256-GCM archive) imported into `C:\Users\lostboy\.baffle\imported_sessions`.
- **Single-chirp air-gap re-seal (`src/ui/commands.js`, `src/ui/pocket/pocket.js`, `src/server/pocket_server.js`):**
  - Rig B embeds a fresh 256-bit `rigBOneTimeKey` (`K_B`) in its acoustic dropoff beacon (`Rig B speaker -> iPhone mic`).
  - iPhone decrypts under `K_A` and re-encrypts under `K_B` in RAM via WebCrypto `AES-256-GCM`, then POSTs with `x-baffle-reencrypted: 1`.
  - Neither `K_A` nor `K_B` ever crosses Wi-Fi/LAN, and Rig B unlocks immediately with zero iPhone speaker chirp or PC mic capture.
- **Windows multi-channel audio & iOS Root CA fixes:**
  - `src/audio/devices.js`: 16 kHz $\rightarrow$ 48 kHz bandlimited polyphase FL+FR stereo WAV played via `ffplay` SDL2 WASAPI (`ffplay-wasapi-stereo48k`) with stderr + elapsed-duration guards.
  - `src/ui/pocket/sw.js` (`baffle-pocket-v13`), `pocket_tls.js`, `pocket_server.js`: Per-rig named Root CA (`Baffle Pocket Root CA (<rig-name>)`), `inline` DER `/ca.crt`, plain `http://` link rewrite, and Service Worker `.crt` bypass.

---

## 2. Staged Forge Dataset on Disk (`C:\Users\lostboy\.baffle\forge_data`)

Generated and validated via `node ./bin/baffle.js forge dataset` (`0` raw-secret turns leaked across `SentinelSanitizer` + `scanForRawSecrets`):

| Artifact | Path | Count | Size | Breakdown |
|---|---|---:|---:|---|
| **SFT Trajectories** | `C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl` | **2,847** | `132.59 MB` | `davai: 2775`, `davag: 37`, `blenderbot: 23`, `baffle: 9`, `seed: 3` (`bf_ops: 2705`, `da_ops: 90`, `dr_ops: 29`, `bl_ops: 23`) |
| **5-Way DPO Pairs** | `C:\Users\lostboy\.baffle\forge_data\dpo_pairs.jsonl` | **2,413** | `112.07 MB` | `native-tool-bleed: 483`, `inline-json-escaping: 483`, `unclosed-payload: 483`, `hallucinated-field: 482`, `hesitant-prose-no-op: 482` |

---

## 3. Trained & Quantized Artifacts on Modal Volume `baffle-hf-cache`

Trained on ephemeral Modal `1×B200` (`modal run`, zero standing deployment; all containers verified `stopped` with `0` active tasks):

| Volume Path | Contents & Precision | Details |
|---|---|---|
| `/cache/loras/inkling2_26b_bf_ops_v1` | **SFT (`712` steps) + 5-Way DPO (`150` steps)** LoRA (`r=16, α=32`, `405.1M` trainable params across Attention + 128-expert MoE) | SFT final loss `0.4789` (`$9.54`); DPO loss `0.6931 -> 0.0017` EMA, `100%` reward accuracy, `~91%` SFT token accuracy preserved (`$3.27`). |
| `/cache/loras/inkling2_26b_bf_ops_v1/sft_final_backup` | Clean pre-DPO **SFT-only (`712` steps)** backup | Preserved automatically before DPO preference updates for clean `A2` vs `A3` comparisons. |
| `/cache/merged/inkling2_26b_bf_ops_v1` | **`18.18 GiB` Native `NVFP4 + MXFP8` (`5` shards)** (`1,244/1,244` tensors byte-schema verified against `thinkingmachines/Inkling-2-Mini`) | Merged `168` LoRA weights into BF16 (`49.15 GiB`) and post-quantized via `inkling2_nvfp4_mxfp8`: **layers `0..19` (`40` expert matrices)** in `nvfp4_nearest` (`outer_scale_denominator = 2688.0`, RNE E2M1 + E4M3 `[1, 16]` scales, `0.00177` rel-RMSE) + **layers `20..23` (`8` coda expert matrices)** in `mxfp8_nearest` (E4M3 + UE8M0 `[1, 32]` ceil-pow2 scales, `0.0` grid RMSE). Loads into vLLM in `3.1s` (`17.64 GiB` VRAM, leaving `141.2 GiB` / `296k` tokens KV cache on `1×B200`). |

### Empirical Ablation Progression (`baffle forge eval A1 --modal 1xb200`)

| Metric | Arm `A2` — SFT-Only (`712` steps) | Arm `A3 + A5` — SFT (`712`) + DPO (`150`) + `NVFP4/MXFP8` |
|---|---:|---:|
| **Protocol Pass@1** | `66.7%` | **`100.0%`** |
| **Action Eagerness** | `66.7%` *(prose hesitation on `long-ctx-swa-edit`)* | **`100.0%`** |
| **Unique `replace` Hit Rate** | `66.7%` | **`100.0%`** |
| **Sentinel Hygiene (`@vault:*` / `@sym:*`)** | `66.7%` | **`100.0%`** |
| **Mean Verifier Reward** | `0.733 / 1.100` | **`1.100 / 1.100`** (`retried: false` on all tasks) |
| **Single-Stream Speed (`1×B200` E2EE)** | `238–255 tok/s` | **`200–224 tok/s`** (`1.08–2.43s` TTFT) |

---

## 4. Pipeline Hardening Shipped in This Session

1. **Hybrid `NVFP4 + MXFP8` Post-Merge Quantizer (`baffle_modal/inkling_quant.py` & `forge_trainer.py`):**
   - Upstream `vllm/models/inkling2/nvidia/model.py` rejects BF16 MoE expert weights (`w13_weight` / `w2_weight`) and requires `NVFP4` (layers `0..19`) + `MXFP8` (layers `20..23`) matching `hf_quant_config.json`.
   - `forge_trainer.py` now runs this post-merge GPU quantizer automatically after `save_pretrained_merged(..., save_method="merged_16bit")`, and `baffle forge quantize --adapter <name>` exposes it standalone with a round-trip self-test against the base checkpoint.
2. **Unsloth Native Adapter Resume & `--merge-only` (`baffle forge merge`):**
   - Resumed adapters (`--dpo-only` and `--merge-only`) load directly via `FastModel.from_pretrained(model_name=str(out_dir), ...)` so Unsloth's LoRA save hooks remain attached (with an automatic `transformers` + `peft` BF16 `merge_and_unload()` fallback on `>=90 GiB` GPUs).
   - `--dpo-only` snapshots `sft_final_backup/` before modifying `out_dir` and applies `--steps N` 1:1 with `beta=0.1`, `lr=1e-5`.
3. **E2EE Serving Fixes (`baffle_modal/ephemeral_vllm.py`):**
   - Resolves `/cache/merged/<lora_name>` *before* `/tmp/model_nvme` staging so single-GPU containers stage the `18.18 GiB` merged checkpoint to local NVMe (`3.1s` shard load).
   - Routes chat completions to `model_repo` when `serving_merged` is active so vLLM's `--served-model-name` check never `404`s on `inner["lora"]`.

---

## 5. Quick Reference Commands

```powershell
# Launch interactive sovereign E2EE Baffle session on your fine-tuned Inkling-2-Mini checkpoint:
node ./bin/baffle.js --modal 1xb200 -m inkling-2-mini --lora inkling2_26b_bf_ops_v1

# Or inside an existing Baffle REPL:
#   /modal spawn 1xb200 inkling-2-mini inkling2_26b_bf_ops_v1
#   /forge eval A1 --pad-context
#   /modal kill

# Standalone merge+quantize or re-quantize utilities:
node ./bin/baffle.js forge merge --gpu B200 --adapter inkling2_26b_bf_ops_v1
node ./bin/baffle.js forge quantize --gpu RTX-PRO-6000 --adapter inkling2_26b_bf_ops_v1
```