# Serve / Bench / Teacher vLLM Parity Refactor Handoff — 2026-12-02

## 1. Session State Banked Before This Refactor (`211/211` tests passing across `19` suites)

### A. Dataset Scrubbing, Tagging, Validation & Constant-RAM Streaming (Complete)
- **Normalizer & Scrubbing (`baffle_modal/forge_distill.py`, `src/baffle/sanitizer.js`, `src/forge/distill.js`, `src/forge/verifier.js`):**
  - Fixed undefined `_HARNESS_TAG_RE` (`import re`) on ZeroSearch fallback rows.
  - Truncated multi-turn HF conversations before the first structured `tool_calls` / `function_call` / `role in ("tool", "function", "observation")` turn so assistant turns never cite stripped database/tool results; stripped dangling *"call the appropriate function..."* tails.
  - Fixed `SENTINEL_TOKEN_RE` trailing-punctuation capture (`@sym:EMAIL_01.`) and `PHONE_RE` unbalanced parens (`(@sym:PHONE_01)`).
  - Gated `bf_ops` workspace wrapping + code twists on `SOFTWARE_INTENT_RE && !NON_CODE_ROLEPLAY_RE`.
  - Updated `stripPayloadAndCodeSpans` to strip outer `bf_results`/`da_results`/`dr_results`/`bl_results` and `bf_ops`/`da_ops` blocks first so nested ` ``` ` fences inside read/shell outputs never cause false-positive `<tool_call>` bleed flags.
- **Multi-Harness Transcript Alternation Fix (`src/forge/multi_harvest.js`, `src/forge/dataset.js`):**
  - Reconstructed `bf_results` / `bl_results` turns from structured `baffle` / `blenderbot` `ops-result` events (`{ status, results, errors }`) and coalesced adjacent same-role turns (`+291` recovered clean multi-turn SFT trajectories -> `2,058` total, `100%` strict `user`/`assistant` alternation).
- **Slice Tagging & Train-Time Filtering (`distill.js`, `dataset.js`, `client.js`, `forge_trainer.py`):**
  - Every staged, distilled, and sovereign SFT/DPO row carries normalized `tags` (`src:*`, `harness:*`, `mcp`, `alfworld`, `policy-roleplay`, `tool-schema`, `search-qa`, `code`, `sentinel`, `multi-turn`/`single-turn`, `mode:*`, `dialect:*`).
  - `baffle forge train` / `resume` supports `--include-tags <csv>` and `--exclude-tags <csv>`.
- **Constant-RAM Streaming (`forEachJsonlLineSync` in 4 MiB byte chunks):**
  - Eliminated V8 `ERR_STRING_TOO_LONG` (`0x1fffffe8` ~512 MB limit) across `distill.js`, `validateForgeJsonlFile`, and `dataset.js`.
- **Verified Live Corpus in `~/.baffle/forge_data/`:**
  - `staged_agentic_xl.jsonl`: **`325,030 / 325,030` valid** (`375 MB`, `0` invalid, `47,765` sentinel-bearing seeds).
  - `staged_general.jsonl`: **`104 MB`** staged general SFT seeds.
  - `sft_trajectories.jsonl`: **`2,058 / 2,058` valid** (`0` invalid, `0` untagged).
  - `dpo_pairs.jsonl`: **`3,539 / 3,539` valid** (`0` invalid, `0` untagged).

---

## 2. Why a Refactor Is Needed Before the Ergo Teacher Smoke Test

Auditing the three Modal inference paths side-by-side revealed that **Serve** (`ephemeral_vllm.py` + `modal_ephemeral.js`) and **Bench** (`modelbench.js` -> `ephemeral_vllm.py`) share the interactive worker, while **Teacher Distill** (`forge_distill.py` + `distill.js`) maintains a **second copy-pasted vLLM launcher and `/v1/chat/completions` client** that has drifted in **8 concrete ways**:

| # | Capability / Quirk | Serve & Bench (`ephemeral_vllm.py` / `modal_ephemeral.js`) | Teacher Distill (`forge_distill.py` / `distill.js`) — **DRIFTED** | Impact on Ergo / Frontier Teachers |
|---|---|---|---|---|
| **1** | **Container Image Routing** | Routes `family_spec.use_ergo_image` -> `ergo_image` (`vllm/vllm-openai:amazon-fmr-ergo`), `use_nightly_vllm` -> `vllm_nightly_image`, else `image` (`ephemeral_vllm.py:976,1320`). | Only defines `run_vllm_batch_teacher` (`vllm_stable_image`) and `run_vllm_batch_teacher_nightly` (`forge_distill.py:725-755,799`). `ergo_image` is not imported or routed. | `forge distill --teachers ergo` crashes immediately on boot with `Unknown model_type: ergo`. |
| **2** | **CUDA Toolkit Env Prep** | Skips `_setup_cuda13_toolkit()` when `/usr/local/cuda/bin/nvcc` already exists in official images (`ephemeral_vllm.py:290`). | Checks only `if not family_spec.use_nightly_vllm:` (`forge_distill.py:503`). Since `ergo_moe` has `use_nightly_vllm=False`, it runs `_setup_cuda13_toolkit()` inside `ergo_image`. | Risk of clobbering `PATH` / `LD_LIBRARY_PATH` inside `vllm/vllm-openai:amazon-fmr-ergo`. |
| **3** | **Expert Parallelism (`TP>1`)** | Appends `--enable-expert-parallel` when `family_spec.requires_expert_parallel and tp_size > 1` (`ephemeral_vllm.py:445`). | Missing (`forge_distill.py:528-578`). | Ergo `4xb200` (`tp=4`) crashes with `NotImplementedError` (per-expert RMSNorm). |
| **4** | **KV Memory Flag Omission** | Honors `family_spec.omit_gpu_memory_utilization` (`ephemeral_vllm.py:409`). | Hardcodes `"--gpu-memory-utilization", "0.93"` (`forge_distill.py:542`). | Caps Ergo KV concurrency at `1.88x` on `4xB200` (`PATHCLEAR_HANDOFF.md` §1 #4). |
| **5** | **Base ChatML Injection & Reasoning Parser Fallback** | Injects `--chat-template /tmp/sovereign_chatml.jinja` when `inject_sovereign_chatml` (`ephemeral_vllm.py:454`) and falls back through `reasoning_parser_candidates` (`:365`). | Missing `inject_sovereign_chatml`; checks only `direct_reasoning_parser`, ignoring `reasoning_parser_candidates` (`forge_distill.py:576`). | `deepseek_frontier` gets no `--reasoning-parser` in batch teacher mode; raw base checkpoints fail `/v1/chat/completions`. |
| **6** | **vLLM Boot Crash Diagnostics** | Tees `vllm serve` stdout/stderr into a 60-line ring buffer (`_boot_vllm_and_wait`, `ephemeral_vllm.py:525`) so Python `ValueError` / `NotImplementedError` / OOM prints above Modal's traceback. | Bare `subprocess.Popen(cmd, env=vllm_env)` (`forge_distill.py:580`); raises opaque `RuntimeError("vLLM exited early with code 1")`. | Blind debugging whenever any teacher fails vLLM init. |
| **7** | **Always-Reasoning Token Budget & HTTP 400 Clamping** | `model_specs.py:303` sets Ergo `default_max_tokens=32768`; `ephemeral_vllm.py:846` retries HTTP 400 by clamping `max_tokens` to `ctx_len - input_tokens - 64`. *(Note: `modal_ephemeral.js:911` still hardcodes non-Inkling `familyMax = 16384` instead of reading `modelSpec`!)* | `parseForgeDistillArgs` defaults `maxTokens = 4096` (`distill.js:704`) and `forge_distill.py:665` silently drops any `r.status_code != 200` (`if r.status_code == 200:` -> else `candidates: []`!). | Ergo always reasons (~1.5k–5.7k CoT tokens before `</think>`). At `4096` max tokens it hits `finish_reason="length"` inside `<think>` -> `cleanBody=""` -> `100%` rejected! And if `max_tokens` + prompt > `ctx_len` (`32768`), HTTP 400 silently drops every row with zero log! |
| **8** | **Bench TTFT & Seed-Order / Rejection Visibility** | `modelbench.js:64` (`measureDecode`) triggers `ttftMs` on the first delta even if it is empty/whitespace from a synthetic `<think>\n` boundary (`PATHCLEAR_HANDOFF.md` §1 & §4.3). | 1) `ForgeDistillController.run` returns `acceptedSft: 0` with **no `rejectedReasons` breakdown** (`distill.js:1160`), hiding why a smoke test failed. 2) `staged_agentic_xl.jsonl` is grouped by repo (`130k` Nemotron first), so `--seeds staged_agentic_xl.jsonl --count 20` only samples `Nemotron` unless stratified/shuffled, AND double-perturbs unless `--stage-only` records (`perturbation` already present) auto-skip re-perturbation! | Skewed TTFT in `forge bench`; blind/unrepresentative teacher smoke tests in `forge distill`. |

---

## 3. Refactor Architecture Blueprint

### Step 1: Extract `baffle_modal/vllm_runtime.py` (Single Source of Truth in Python)
Create `baffle_modal/vllm_runtime.py` imported by **both** `baffle_modal/ephemeral_vllm.py` and `baffle_modal/forge_distill.py` (no Modal `@app.function` decorators inside `vllm_runtime.py` — pure runtime helpers + image definitions or image selector):

1. **`select_worker_variant(family_spec: ModelFamilySpec) -> Literal["ergo", "nightly", "stable"]`**
   - `"ergo"` if `family_spec.use_ergo_image`, `"nightly"` if `family_spec.use_nightly_vllm`, else `"stable"`.
   - Unit-testable invariant: both `ephemeral_vllm.py` (`run_ephemeral_worker*`) and `forge_distill.py` (`run_vllm_batch_teacher*`) dispatch on `select_worker_variant(family_spec)` and expose all 3 Modal function variants (`stable`, `nightly`, `ergo`) with `baffle_modal` mounted on every image.
2. **`resolve_cached_model_dir(model_repo: str, hf_vol, *, hf_token: str = "", download_if_missing: bool = False, stage_nvme_single_gpu: bool = False, tp_size: int = 1, lora_name: str = "") -> dict`**
   - Centralizes `/cache/hf/.baffle_cached_<hash>` lookup, `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`, optional `/cache/merged/<lora_name>` resolution, and optional `/tmp/model_nvme` staging.
3. **`prepare_vllm_env(family_spec: ModelFamilySpec, setup_cuda_fn) -> dict[str, str]`**
   - Pops `PYTORCH_CUDA_ALLOC_CONF`.
   - Calls `setup_cuda_fn()` **only** when `select_worker_variant(family_spec) == "stable"` and `not Path("/usr/local/cuda/bin/nvcc").is_file()`.
4. **`resolve_reasoning_parser(family_spec: ModelFamilySpec) -> str | None`**
   - Honors `family_spec.direct_reasoning_parser`, else probes `ReasoningParserManager` against `family_spec.reasoning_parser_candidates`.
5. **`compute_effective_ctx_and_offload(model_repo: str, family_spec: ModelFamilySpec, total_cluster_vram_gib: int, requested_ctx: int = 0) -> tuple[int, int]`**
   - Returns `(effective_ctx_len, cpu_offload_gb)`.
   - Notice: for `ergo_moe` on `4xB200` (`720 GiB >= 140`), `default_ctx_140g` is `65536` (`ephemeral_vllm.py` used `65536`, whereas `forge_distill.py` hardcoded `32768`!). Using `compute_effective_ctx_and_offload` gives Ergo `65536` context in teacher mode too, leaving plenty of room for long prompts + `12k–16k` CoT+answer tokens!
6. **`build_vllm_serve_cmd(...) -> list[str]`**
   - Single command builder parameterized by `mode: Literal["interactive", "batch"]`:
     - Honors `omit_gpu_memory_utilization`, `requires_expert_parallel` (`tp_size > 1`), `trust_remote_code`, `inject_sovereign_chatml`, `disable_multimodal_images`, `cpu_offload_gb`, `chosen_reasoning_parser`, plus Inkling `dspark`/`lora` in interactive mode and higher `max_num_seqs` in batch mode.
7. **`boot_vllm_and_wait_healthy(cmd: list[str], env: dict[str, str], *, port: int = 8001, timeout_s: float = 1800.0, on_tick=None) -> tuple[subprocess.Popen | None, str]`**
   - Shared 60-line stdout/stderr tee + ring buffer + `/health` poller so `forge_distill.py` gets the exact same crash diagnostics (`BAFFLE_VLLM_FATAL ...`) as `ephemeral_vllm.py`.
8. **`build_vllm_chat_payload(...)` + `clamp_max_tokens_from_400(err_text: str) -> int | None`**
   - Shared `DEFAULT_BAD_WORDS` + `family_spec.extra_bad_words`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `chat_template_kwargs` (`reasoning_effort` / `enable_thinking`), and automatic `max_tokens` floor for `always_reasoning` models (`family_spec.always_reasoning: bool = True` on `ergo_moe`, raising teacher batch `max_tokens` to at least `12288` unless explicitly overridden, and clamping automatically if HTTP 400 reports `input_tokens + max_tokens > max_model_len`).
   - In `forge_distill.py`, log non-200 HTTP responses and record `finishReason: f"http_{r.status_code}:{body[:160]}"` instead of silently emitting `candidates: []`.

### Step 2: JS Spec, Adapter, Bench & Distill Parity (`src/baffle/` + `src/forge/`)

1. **`src/baffle/model_specs.js` & `src/baffle/modal_ephemeral.js`:**
   - Add `alwaysReasoning: true` and `defaultMaxTokens: 32768` to `SOVEREIGN_MODEL_PROFILES['ergo']` (matching `baffle_modal/model_specs.py:303`).
   - In `modal_ephemeral.js:911` (`asProviderAdapter`), read `modelSpec.defaultMaxTokens` (falling back to Inkling's ctx-scaled ceiling or `16384`) instead of hardcoding `16384` for all non-Inkling models.
2. **`src/forge/modelbench.js` (`measureDecode` TTFT fix — `PATHCLEAR_HANDOFF.md` §4.3):**
   - Record `ttftMs` on the first delta containing **non-whitespace content** (`/\S/.test(ev.delta)`), falling back to the first raw delta only if the entire stream was whitespace, while still accumulating all `thinkingChars` / `textChars` accurately.
   - For `alwaysReasoning` models (`spec.alwaysReasoning`), add an optional `--max-tokens` override on `baffle forge bench` (or keep `512` default with `[HIT CAP]` clearly noted, since `measureDecode` already counts `thinkingChars` for steady-state `decodeTokPerSec`).
3. **`src/forge/distill.js` & `bin/baffle.js` (Teacher Smoke-Test Ergonomics):**
   - **Auto-detect already-staged seed rows:** When `--seeds <file>` points to `staged_agentic_xl.jsonl` / `staged_seeds.jsonl` (rows that already have `seedId`, `mode`, `perturbation`, and `expectedSentinels`), preserve them as-is instead of re-running `perturbSeedPrompt` (which would double-wrap `bf_ops` system prompts or re-mutate twists!).
   - **Stratified / shuffled sampling when `--count < file size`:** Add `--shuffle` (default `true` when reading a multi-source `--seeds` file with `count` smaller than the file, or deterministic seeded round-robin across `repo`) so `--seeds staged_agentic_xl.jsonl --count 14` pulls ~2 rows from each of the 7 corpora instead of 14 rows from line 1 (`Nemotron` only)!
   - **Rejection & CoT Telemetry in `ForgeDistillController.run()`:** Return `rejectedByReason` (e.g. `{ hit_max_tokens_length: 2, hesitant_prose_no_op: 1 }`) and per-teacher `{ candidates, accepted, avgThinkChars, avgTextChars, httpErrors }`, and print them in `bin/baffle.js` so any 5–20 row teacher smoke test gives instant signal even when a candidate fails verification.

---

## 4. Regression Tests to Add (`test/vllm-parity.test.js`)

1. **Python AST + Runtime Parity Test (CPU, 0 GPU):**
   - Asserts `ephemeral_vllm.py` and `forge_distill.py` both route `ergo`, `arex-2`, `inkling-2-mini`, `deepseek-v4.1-flash`, and `ripple-65b` through `vllm_runtime.select_worker_variant`.
   - Asserts `forge_distill` exposes `run_vllm_batch_teacher`, `run_vllm_batch_teacher_nightly`, and `run_vllm_batch_teacher_ergo`, and **every** Modal `Image` across `ephemeral_vllm`, `forge_distill`, and `forge_trainer` includes `add_local_python_source("baffle_modal")`.
   - Asserts `build_vllm_serve_cmd` for `Amazon-FMR/Ergo` (`tp=4`, both `interactive` and `batch` modes):
     - includes `--enable-expert-parallel`
     - omits `--gpu-memory-utilization`
     - does **not** inject `/tmp/sovereign_chatml.jinja`
   - Asserts `build_vllm_chat_payload` raises Ergo's batch `max_tokens` floor (`>= 12288`) and `clamp_max_tokens_from_400` parses vLLM's HTTP 400 context error string accurately.
2. **JS Bench + Distill Smoke Parity Tests:**
   - `measureDecode` ignores leading synthetic whitespace/tag-boundary deltas (`"\n"`) when latching `ttftMs`.
   - `ForgeDistillController` / `perturbSeedPrompt` skips double-perturbing already-staged rows (`seedId` + `mode` + `perturbation` present) and stratifies across `repo` when slicing `--seeds staged_agentic_xl.jsonl --count 14`.
   - `ForgeDistillController` surfaces `rejectedByReason` and `teacherStats` when candidates fail `scoreDistillCandidate`.

---

## 5. Completed Refactor & Live 4×B200 Verification Results (2026-12-02)

### A. Test Suite Status
- **`218 / 218` tests passing across `20` suites** (including `test/vllm-parity.test.js` covering Python AST + `vllm_runtime.py` parity, E2EE adapter `defaultMaxTokens=32768`, non-whitespace TTFT latching, staged-seed passthrough, 7-corpus stratified sampling, and `hit_max_tokens_length` / `rejectedByReason` / `teacherStats` telemetry).

### B. Live `forge bench --models ergo` on `4×B200` (`ap-mKu8xgMjw2eGLcdS0LmezA`)
- **KV Cache Concurrency Tripled (`omit_gpu_memory_utilization=True` confirmed on hardware):**
  - Previously capped at `123,218` tokens (`1.88×` concurrency @ 64K) under `--gpu-memory-utilization 0.92`.
  - Now measured at **`377,762` tokens (`5.76×` concurrency @ 65,536 tokens/req, `14.56 GiB` extensible KV cache)**.
- **Corrected TTFT & Decode Throughput:**
  - `short-ack`: `TTFT = 1137 ms`, `decode = 69.2 tok/s` (`out = 64 [HIT CAP]`)
  - `long-decode`: `TTFT = 942 ms`, `decode = 76.0 tok/s` (`13.15 ms/tok`, `out = 512 [HIT CAP]`) — synthetic `<think>` whitespace boundary skew (`82 ms`) eliminated.

### C. Live 14-Prompt Stratified Ergo Teacher Smoke Test (`ap-VjJPs1lsJCqTnMJ44cvt14`)
- **Stratified Sampling & Staged Passthrough:** Sampled exact `[Toucan-1.5M=2, ZeroSearch_dataset=2, hermes-function-calling-v1=2, xlam-function-calling-60k=2, agent-data-collection=2, Nemotron-SFT-Agentic-v2=2, agentforge-multiturn-toolcall=2]` (`staged_passthrough=14`) in ~1.2s from the 375 MB `staged_agentic_xl.jsonl`.
- **Batch Throughput on `4×B200`:** Booted `run_vllm_batch_teacher_ergo` (`tp=4`, `ctx=65536`, `max_tokens=12288`), peaking at **`453.4 out tok/s`** across 12 concurrent sequences (`14/14` prompts completed cleanly, `0` HTTP 400s, `0` length truncations, `14/14` valid in `forge validate`).
- **Critical `<ctrl1>...<ctrl2>` CoT Finding Caught & Fixed Before Full Sweep:**
  - Inspecting `smoke_ergo_sft.jsonl` (`avgThink=0ch · avgText=5975ch`) revealed that `Amazon-FMR/Ergo` delimits chain-of-thought with `<ctrl1>...<ctrl2>` (`tokenizer_config.json`) rather than `<think>...</think>`. Without `--reasoning-parser ergo`, vLLM stripped `<ctrl1>`/`<ctrl2>` as special tokens and concatenated raw CoT onto `message.content`!
  - **Fixed in `model_specs.py`, `vllm_runtime.py`, and `src/harness/loop.js`:**
    1. Added `direct_reasoning_parser="ergo"` + `reasoning_parser_candidates=("ergo",)` to `ergo_moe` so both interactive serve and batch teacher pass `--reasoning-parser ergo` (routing `<ctrl1>...<ctrl2>` cleanly into `reasoning_content`).
    2. Set `VLLM_USE_RUST_FRONTEND=1` for `variant == "ergo"` (per official `recipes.vllm.ai/Amazon-FMR/Ergo` recipe, loading fast `tokenizer.json` instead of slow `tokenizer.model`) and `--generation-config vllm`.
    3. Extended `stripResidualThinkTags` in `src/harness/loop.js` to also strip `<ctrl1>...<ctrl2>` as defense-in-depth.
  - Re-run `--overwrite` on `smoke_ergo_sft.jsonl` before merging any Ergo rows into `sft_distilled.jsonl` so `avgThink > 0` and `content` is 100% pure post-CoT answer!
- **Zero Lingering Containers:** Confirmed via `node ./bin/baffle.js model list`.