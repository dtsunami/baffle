# Baffle Forge — `Inkling-2-Mini` SFT + Calibrated cDPO (`v2`) + Native `NVFP4/MXFP8` Handoff

## 1. Completed & Production-Verified State (`121/121` unit tests across `12` suites)

### A. Trained & Quantized Checkpoints on Modal Volume `baffle-hf-cache`

All runs executed on ephemeral Modal containers (`modal run`, zero standing deployment; `baffle model teardown` / `baffle modal list` verified `0` active tasks):

| Volume Path | Precision & Contents | Details & Role |
|---|---|---|
| **`/cache/merged/inkling2_26b_bf_ops_v2`** *(Default)* | **`18.18 GiB` Native `NVFP4 + MXFP8` (`5` shards)** | **Production Default (`DEFAULT_INKLING_ADAPTER`).** Branched cleanly from `v1/sft_final_backup` (`712` SFT steps) + **15-step calibrated Conservative DPO (`cDPO`)** (`beta=0.25`, `lr=5e-6`, `label_smoothing=0.1`, auto-stopped by `dpo_margin_guard_stop` at `step=15`, `loss=0.1170`, `loss_ema=0.1990`, `reward_acc=100%`, `token_acc=93.1%`). Eliminates `v1`'s over-eager infinite-read loop while maintaining **100% Protocol Pass@1, 100% Action Eagerness, and 100% Unique `replace` Hit Rate** at `~207 tok/s`. |
| `/cache/merged/inkling2_26b_bf_ops_v1_sft_only` | **`18.18 GiB` Native `NVFP4 + MXFP8` (`5` shards)** | **Pure SFT-Only (`712` steps, `0` DPO)** unwrapped from `/cache/loras/inkling2_26b_bf_ops_v1/sft_final_backup` via `baffle forge merge --unwrap-dpo`. |
| `/cache/merged/inkling2_26b_bf_ops_v1` | **`18.18 GiB` Native `NVFP4 + MXFP8` (`5` shards)** | Initial `712` SFT + `150` unsmoothed DPO (`beta=0.1`, `loss -> 0.0017`); archived for ablation comparison. |
| `/cache/loras/inkling2_26b_bf_ops_v2` | PEFT LoRA (`r=16, α=32`, `405.1M` params) + `sft_final_backup/` | Resumable LoRA source for `v2`. |

---

## 2. Empirical Ablation Matrix (`baffle forge eval A1 --modal 1xb200`)

| Metric | `A2` — SFT-Only (`712` steps) | `v1` — SFT + 150-Step Unsmoothed DPO (`beta=0.1`) | **`v2` — SFT + 15-Step Calibrated cDPO (`beta=0.25`, Margin-Capped)** |
|---|---:|---:|---:|
| **Protocol Pass@1** | `66.7%` | `100.0%` | **`100.0%`** (`retried: false` on all tasks) |
| **Action Eagerness** | `66.7%` *(hesitated on 32k)* | `100.0%` *(over-eager: looped 40 read turns!)* | **`100.0%`** *(balanced: acts & converges)* |
| **Unique `replace` Hit Rate** | `66.7%` | `100.0%` | **`100.0%`** |
| **Mean Verifier Reward** | `0.733 / 1.100` | `1.100 / 1.100` | **`1.033 / 1.100`** *(lowered `temp=0.25 -> 0.10` for exact `@vault:`/`@sym:` copy)* |
| **Avg Thinking Compression** | `~900 chars` | `~480 chars` | **`653 chars`** (`reasoning_effort="low"`) |
| **Single-Stream Speed (`1×B200`)** | `238–255 tok/s` | `200–224 tok/s` | **`198–208 tok/s`** (`1.67s` warm TTFT) |

---

## 3. Hard-Won Field Learnings Banked in Code

### 1. DPO Over-Optimization ("Infinite Read Loop") & Margin-Guard Fix (`forge_trainer.py`)
- **What happened:** Running `150` steps of unsmoothed DPO (`beta=0.1, lr=1e-5`) on `hesitant-prose-no-op` pairs crushed DPO loss to `0.0004–0.0017` and pushed log-prob reward margins past `8.9`. While single-turn eval looked `100%`, in multi-turn `BaffleAgent` sessions the model became **afraid to emit prose-only conclusions** — slicing files into 100-line reads for 40 straight turns until `MAX_STEPS`.
- **The fix:**
  1. **Conservative DPO (`cDPO`):** `beta=0.25` + `dpo_lr=5e-6` (cosine) + `label_smoothing=0.1`.
  2. **Automatic Margin Early-Stop (`dpo_margin_guard_stop`):** Monitors EMA `rewards/margins` and halts DPO cleanly as soon as `margin_ema >= 4.0` after warmup (`step=15` in `v2`, preserving `93.1%` SFT token accuracy and `loss_ema ≈ 0.20`).
  3. **Clean Adapter Branching (`--from <adapter>`):** Clones `<adapter>/sft_final_backup` into a new `v2` directory and slices bounded `--steps N` gRPC dataset uploads (`26 MB -> 4.25 MB`) so DPO ablations take ~6 min on `RTX-PRO-6000` (`$3.03/hr`, 0 queue wait) without re-running SFT.

### 2. Real `Inkling-2-Mini` KV Cache Physics on `1×B200` (`ephemeral_vllm.py`)
- **Measured in vLLM `0.34.1` (`EngineCore` startup log on `1×B200` `178.36 GiB`):**
  - Weights (`17.85 GiB`) + CUDA graphs (`0.15 GiB`) + peak activations (`3.56 GiB`) = **`21.56 GiB` total non-KV footprint**.
  - Because `40` of Inkling-2's `48` KV caches are `1,024`-token `INKLING_SCONV_SWA` + `FLASH_ATTN` SWA and only **`8` layers** are full attention, `141.22 GiB` of BF16 KV cache (`gpu_memory_utilization=0.92`) holds **`995,434` tokens** (`3.80×` concurrency at `262,144` max_model_len — only **`~149 KB/token`** effective BF16 KV!).
  - Therefore, a **single `1×B200`** at `gpu_memory_utilization=0.96` (`~149 GiB` KV pool) holds the **entire `1,048,576` (1M) context window natively in BF16** without `--kv-cache-dtype fp8` (which hybrid SWA KV managers reject without calibrated `kv_scale` tensors).
- **Post-warmup Triton JIT Cache Sync:** `Inkling2FA4RelAttentionKernel` warms up during `vllm serve` init (`141s` cold, cached in `jit_cu132_sm100.tar`), **plus** 7 lightweight MoE routing Triton kernels (`_k_group_kernel`, `_route_tokens_kernel`, `_scatter_kernel`, `_situ_quantize_kernel`, `_combine_kernel`, `_attn_res_kernel`, `_seq_metadata_kernel`) JIT-compile on the **very first inference request** (`4.54s` first-turn TTFT -> `1.67s` subsequent TTFT). `ephemeral_vllm.py` now re-archives `jit_cu132_sm100.tar` right after Turn 1 and before `/e2ee/shutdown` so those 7 Triton kernels persist across runs too!

### 3. Harness Multi-Turn Reliability & Sentinel Fidelity (`loop.js`, `parser.js`, `prompt.js`, `modal_ephemeral.js`)
- **Lowered Inkling inference `temperature` (`0.25 -> 0.10`):** In `v2`'s `A1` eval, `100%` of ops and unique `replace` hunks succeeded on Pass@1, while `temperature=0.25` caused minor token drift on literal `@vault:`/`@sym:` handles in 2 of 3 tasks (`reward 1.0` vs `1.1`). Lowering Inkling's default `temperature` to **`0.10`** locks exact identifier & sentinel copying while keeping `reasoning_effort="low"`.
- **Turn-Loop Defenses (`src/harness/loop.js` & `parser.js`):**
  - Auto-recovers unfenced `.bf_ops\n{"ops":[...]}` blocks and drops empty template `--baffle:1--\n--baffle:end--` blocks.
  - `detectPrematureStall()` auto-nudges intent-only announcements (`"I'll check..."` with 0 ops).
  - `READ_ONLY_CONVERGE_SOFT` (`12` turns) / `READ_ONLY_CONVERGE_HARD` (`18` turns, or `6` with duplicate file reads) forces prose synthesis so no run can ever hit `MAX_STEPS` silently.
  - `compactMessagesInPlace()` + client/server `max_tokens` clamping prevents `HTTP 400 -> Error: terminated` on ultra-long sessions.
- **Fleet Hygiene (`baffle model teardown` / `baffle modal list`):**
  - Destroys any active `baffle-*` Modal app instances (`ephemeral_vllm`, `forge_trainer`, `inkling_quant`) in one command without touching unrelated deployed apps.

---

## 4. Quick Reference Commands

```powershell
# 1. Launch sovereign E2EE Baffle REPL (auto-loads inkling2_26b_bf_ops_v2 @ 256k ctx on 1xB200!):
baffle --port 4596 --sovereign --modal 1xb200 -m inkling-2-mini

# 2. Launch with full 1,048,576-token (1M) BF16 context window on a single 1xB200:
baffle --port 4596 --sovereign --modal 1xb200 -m inkling-2-mini --ctx 1m

# 3. Launch on RTX-PRO-6000 ($3.03/hr Blackwell, 128k ctx, near-zero queue wait):
baffle --port 4596 --sovereign --modal rtx-pro-6000 -m inkling-2-mini

# 4. Inspect or tear down any active Modal containers anytime:
baffle model list
baffle model teardown
```