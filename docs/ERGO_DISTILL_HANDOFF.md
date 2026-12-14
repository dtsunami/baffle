# Ergo Teacher Distillation Handoff — 2026-12-02

Closes the Ergo batch-teacher bring-up (`vllm-rs` unified parser fix), lossless `reasoning_content`
banking + train-time `--cot` projection, Modal Volume streaming reply checkpoints, and host-side
attempted-seed resume deduplication. Verified on disk and on live `4×B200` hardware (`ap-G6aDi71aXjglf42kIRjli3`).

---

## 1. Live `4×B200` Smoke Verification (`14/14` Accepted, `0` Errors)

Run `ap-G6aDi71aXjglf42kIRjli3` against `~/.baffle/forge_data/staged_agentic_xl.jsonl` (`14` stratified
prompts across all `7` corpora):

- **Boot & KV Cache (`vllm/vllm-openai:amazon-fmr-ergo`):**
  - `variant=ergo`, `tp=4`, `enable_expert_parallel=True`, `ctx=65536`, `max_tokens=12288`
  - Extensible KV cache: **`376,141` tokens (`5.74×` concurrency @ 64K, `14.50 GiB`)**
- **Results (`~/.baffle/forge_data/smoke_ergo_sft.jsonl`):**
  - **`valid = 14/14` · `accepted = 14/14` · `httpErr = 0` · `hitCap = 0`**
  - **`avgThink = 4,808 ch` · `avgText = 771 ch`**
  - `assistant.content` is 100% pure post-CoT answer / `bf_ops` (`0` `<ctrl1>`/`<ctrl2>`/`<think>` bleed).
  - `assistant.reasoning_content` is banked verbatim on **`14/14` rows** (tagged `"has-cot"`).

---

## 2. What Changed in This Session (`218 / 218` Tests Passing Across `20` Suites)

### A. Fixed `vllm-rs` Unified Parser HTTP 500 on Ergo (`baffle_modal/model_specs.py`, `baffle_modal/vllm_runtime.py`)
- **Root cause caught in `ap-LXAaK9qjFKb9UvETacA6yR`:** Under `VLLM_USE_RUST_FRONTEND=1`, `vllm-rs`
  implements `ergo` as a **unified** tool + reasoning parser (`<ctrl1>...<ctrl2>` reasoning +
  `<ctrl3>...<ctrl4>` tool calls). Passing `--reasoning-parser ergo` without `--tool-call-parser ergo`
  caused `vllm-rs` to fail every `/v1/chat/completions` call with:
  `HTTP 500: unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool=none`.
- **Fix:** Added `unified_tool_call_parser="ergo"` on `FAMILY_SPECS["ergo_moe"]` and updated
  `build_vllm_serve_cmd` to emit `--enable-auto-tool-choice --tool-call-parser ergo` alongside
  `--reasoning-parser ergo` in both `interactive` and `batch` modes (while keeping `tools` omitted
  from chat payloads so Ergo never receives foreign tool schemas). If an unrequested `tool_calls`
  object is ever emitted with empty `content`, `forge_distill.py` surfaces `<tool_call>...</tool_call>`
  so `scoreDistillCandidate` flags `native-tool-bleed` explicitly.

### B. Lossless `reasoning_content` Banking + Train-Time `--cot strip|keep` (`src/forge/distill.js`, `src/forge/client.js`, `baffle_modal/forge_trainer.py`)
- **Distill time (`rankDistillCandidates` & `validateDatasetRecord`):**
  - Even when distilling with the default `--cot strip`, `sftRow` now writes `reasoning_content` on
    the final `assistant` message (`{ role: "assistant", content, reasoning_content }`), appends
    `"has-cot"` to `row.tags`, and stores `chosenReasoning` on any emitted `dpoPair`.
  - `validateDatasetRecord` scans `reasoning_content` / `chosenReasoning` via `scanForRawSecrets`,
    and strips closed `<think>...</think>` blocks before checking `FOREIGN_HARNESS_TAG_RE` /
    `VENDOR_TOOL_BLEED_RE` so teacher thoughts mentioning `"no <tool_call> schema present"` never
    trigger false-positive bleed errors.
- **Train time (`baffle forge train` / `resume`):**
  - Added `--cot <strip|keep>` (aliases `--strip-cot`, `--keep-cot`; default `strip`) to
    `parseForgeTrainArgs`, `ForgeTrainController`, and `forge_trainer.py` (`_apply_cot_mode_to_messages`
    & `_apply_cot_mode_to_dpo_row`):
    - `--cot strip` *(default)*: strips all inline `<think>`/`<ctrl1>` spans and drops `reasoning_content`,
      supervising pure direct answers/ops.
    - `--cot keep`: strips historical CoT on earlier turns (`clear_thinking` KV hygiene) and projects
      `reasoning_content` onto the target assistant turn as `<think>\n...\n</think>\n<body>` without
      needing to re-run `$25/hr` teacher GPUs.

### C. Durable Modal Volume Reply Checkpoints + Host Resume Deduplication (`baffle_modal/forge_distill.py`, `src/forge/distill.js`)
- **In-container Volume streaming cache (`/cache/forge_distill_ckpt/<model_slug>_k<K>.jsonl`):**
  - `_run_batch_vllm_impl` hashes each `(model_repo, samples_per_teacher, messages)` prompt (`_prompt_cache_key`),
    rehydrates already-completed HTTP-200 prompts from `baffle-hf-cache` before booting `vllm serve`
    (skipping GPU boot completely if `100%` of the batch was already generated), and streams newly
    completed prompts to the Volume every `20` completions (or `45s`) plus on `finally:`.
  - Transient `http_*` / `err:*` failures are never cached (`_is_cacheable_candidates`) and `--overwrite`
    passes `--no-reply-cache`.
- **Host attempted-seed ledger (`<outSft>.attempted.jsonl`):**
  - When `--append` (default) is active, `ForgeDistillController` loads both accepted `seedId`s from
    `outSft` and non-transiently rejected `seedId`s from `<outSft>.attempted.jsonl` into `existingSeedIds`.
  - Transient `http_*` / `err:*` failures are **not** written to `.attempted.jsonl`, so they retry
    automatically on the next run, while genuinely verifier-rejected seeds are never re-sampled or re-billed.

---

## 3. Ready-to-Run Commands for Next Session

### 1. Full Resumable Ergo Distillation Sweeps (`4×B200` @ `$25/hr`, ~`450 out tok/s`)
```powershell
# A. Agentic XL stratified sweep (appends to ~/.baffle/forge_data/sft_distilled.jsonl & merges into sft_trajectories.jsonl)
node ./bin/baffle.js forge distill `
  --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
  --teachers ergo `
  --count 1000 `
  --concurrency 32

# B. General SFT sweep (appends into the same sft_distilled.jsonl with automatic seed + hash dedup)
node ./bin/baffle.js forge distill `
  --seeds C:\Users\lostboy\.baffle\forge_data\staged_general.jsonl `
  --teachers ergo `
  --count 1000 `
  --concurrency 32

# C. Validate merged corpus health & tag distribution ($0 local CPU, constant-RAM 4 MiB streaming)
node ./bin/baffle.js forge distill --validate C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl
```
*(Re-run Step A or B as many times as desired; each invocation automatically skips all prior accepted + rejected `seedId`s and advances cleanly through the 325,030-row staged corpus.)*

### 2. Ripple-65B Post-Training (`--cot strip` vs `--cot keep` Ablation Ready)
```powershell
# Direct non-thinking ChatML + bf_ops SFT (default --cot strip)
node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_bf_v1 --gpu B200 --rank 64 --ctx 8192 --no-dpo

# Deliberative <think>...</think> SFT using the banked Ergo reasoning_content (--cot keep)
node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_think_v1 --gpu B200 --rank 64 --ctx 16384 --cot keep --no-dpo

# Slice filtering example (e.g. exclude ALFWorld text-games or policy-roleplay turns at train time)
node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_code_v1 --gpu B200 --rank 64 --exclude-tags alfworld,policy-roleplay --no-dpo
```

---

## 4. Watchouts for Large-Scale (`50K+` Row) Training Runs
- **Trainer gRPC dataset upload size (`baffle_modal/forge_trainer.py:2095`):**
  `forge_trainer.py` currently gzips `sft_trajectories.jsonl` on the host and passes `sft_gz: bytes`
  as a Modal function argument. With `reasoning_content` (`~4.8 KB` raw / row) stored inside
  `sft_trajectories.jsonl`, `10,000` Ergo rows is `~55 MB` raw (`~16 MB` gzipped — well inside Modal's
  gRPC payload ceiling). Before scaling past `~40,000–50,000` rows with full `reasoning_content`
  (`>80 MB` gzipped), either strip `reasoning_content` inside `_read_maybe_slice` on the host when
  `cot_mode == "strip"`, or upload `sft_gz` once to `/cache/forge_datasets/` on `hf_vol` rather than
  passing raw `bytes` via `fn.remote(...)`.