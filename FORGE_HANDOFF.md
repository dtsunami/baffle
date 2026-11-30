# Baffle Forge — Staged Dataset & LoRA Training Handoff

## 1. Completed & Verified State (`105/105` tests passing)

### A. Air-Gap Multi-Harness Sync (`Rig A -> iPhone -> Rig B`)
- **Live transfer completed:** `124` sentinel-scrubbed cross-machine sessions (`davai: 87`, `davag: 26`, `blenderbot: 11` + `742` `@sym` tokens, `10.78 MB` AES-256-GCM archive) imported into `C:\Users\lostboy\.baffle\imported_sessions`.
- **Single-chirp air-gap re-seal (`src/ui/commands.js`, `src/ui/pocket/pocket.js`, `src/server/pocket_server.js`):**
  - Rig B embeds a fresh 256-bit `rigBOneTimeKey` (`K_B`) in its acoustic dropoff beacon (`Rig B speaker -> iPhone mic`).
  - iPhone decrypts under `K_A` and re-encrypts under `K_B` in RAM via WebCrypto `AES-256-GCM`, then POSTs with `x-baffle-reencrypted: 1`.
  - Neither `K_A` nor `K_B` ever crosses Wi-Fi/LAN, and Rig B unlocks immediately with zero iPhone speaker chirp or PC mic capture.
- **Windows multi-channel audio & iOS Root CA fixes:**
  - `src/audio/devices.js`: 16 kHz $\rightarrow$ 48 kHz bandlimited polyphase FL+FR stereo WAV played via `ffplay` SDL2 WASAPI (`ffplay-wasapi-stereo48k`) with stderr + elapsed-duration guards (eliminates silent `DirectSound 0x88780064` exit on 4-channel Focusrite `Saffire 6USB2.0`).
  - `src/ui/pocket/sw.js` (`baffle-pocket-v13`), `pocket_tls.js`, `pocket_server.js`: Per-rig named Root CA (`Baffle Pocket Root CA (<rig-name>)`), `inline` DER `/ca.crt`, plain `http://` link rewrite, and Service Worker `.crt` bypass.

---

## 2. Staged Forge Dataset on Disk (`C:\Users\lostboy\.baffle\forge_data`)

Generated and validated via `node ./bin/baffle.js forge dataset` (streaming JSONL writer in `src/forge/dataset.js` with `maxPromptChars = 56_000` context-window bounding + deduplication across local and imported session trees):

| Artifact | Path | Count | Size | Breakdown |
|---|---|---:|---:|---|
| **SFT Trajectories** | `C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl` | **2,847** | `132.59 MB` | `davai: 2775`, `davag: 37`, `blenderbot: 23`, `baffle: 9`, `seed: 3` (`bf_ops: 2705`, `da_ops: 90`, `dr_ops: 29`, `bl_ops: 23`) |
| **5-Way DPO Pairs** | `C:\Users\lostboy\.baffle\forge_data\dpo_pairs.jsonl` | **2,413** | `112.07 MB` | `native-tool-bleed: 483`, `inline-json-escaping: 483`, `unclosed-payload: 483`, `hallucinated-field: 482`, `hesitant-prose-no-op: 482` |

- **Zero raw secrets leaked:** `0` raw-secret turns (`SentinelSanitizer` + `scanForRawSecrets` verified every row).
- **Window-safe:** Every row is bounded to fit cleanly inside `max_seq_length = 16384` tokens while preserving the initial user goal (`history[0]`) + most recent causal turns.

---

## 3. Next Session: LoRA Training & Ablation Execution Checklist (`baffle.md` §9.3)

### Step 1: Verify Dry-Run Command (`G:\dfstar\baffle`)
```bash
node ./bin/baffle.js forge train --model inkling-2-mini --adapter inkling2_26b_bf_ops_v1 --dry-run
```
*(Or target `qwen3.8-27b`: `--model qwen3.8-27b --adapter qwen38_27b_bf_ops_v1`.)*

### Step 2: Run Baseline `A1` Eval Before Fine-Tuning (Optional Control)
Inside `baffle` REPL:
```text
/modal spawn 1xb200 inkling-2-mini
/forge eval A1
/modal kill
```

### Step 3: Launch Ephemeral Modal `1×B200` LoRA SFT + DPO Training (`baffle_modal/forge_trainer.py`)
```bash
node ./bin/baffle.js forge train --model inkling-2-mini --adapter inkling2_26b_bf_ops_v1 --gpu B200 --rank 32
```
What `forge_trainer.py` does automatically:
1. Pre-caches `thinkingmachines/Inkling-2-Mini` into Modal Volume `baffle-hf-cache` (`/cache/hf/hub`) on a `$0`-GPU 8-core CPU container (`ensure_base_model_cached`) so the `B200` never sits idle downloading weights.
2. Gzip-compresses `sft_trajectories.jsonl` + `dpo_pairs.jsonl` (`~244 MB` $\rightarrow$ `~15 MB`) over gRPC into `run_lora_training`.
3. Runs **SFT** (`r=32, alpha=64`, `"LoRA Without Regret"` across `q/k/v/o_proj` + `gate/up/down_proj`) followed by **5-way DPO** (`hesitant-prose-no-op`, `native-tool-bleed`, `inline-json-escaping`, `unclosed-payload`, `hallucinated-field`).
4. Saves the trained adapter + `baffle_forge_meta.json` directly to `/cache/loras/inkling2_26b_bf_ops_v1` on `baffle-hf-cache` and self-terminates (`modal run`, zero standing deployment).
   - *Watchout for next session:* `thinkingmachines/Inkling-2-Mini` ships with `NVFP4` + `MXFP8` layers (`trust_remote_code=True`). Verify in the first minute of `run_lora_training` that `peft` `LoraConfig` attaches cleanly to `AutoModelForCausalLM` (or if `Inkling-2-Mini`'s custom linear modules require explicit dequantization / module-name inspection on `named_modules()`, or running first on `Qwen/Qwen3.8-27B` BF16).

### Step 4: Hot-Load Trained LoRA in E2EE Modal Worker & Run `A3` Eval
Inside `baffle` REPL:
```text
/modal spawn 1xb200 inkling-2-mini inkling2_26b_bf_ops_v1
/forge eval A1
```
Compare `Protocol Pass@1`, `Action Eagerness`, `Replace Exact`, and `Sentinel Hygiene` against the untuned baseline!