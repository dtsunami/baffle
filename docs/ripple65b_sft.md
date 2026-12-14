# `Ripple-65B-Preview` Next-Stage SFT & On-Policy `tx`/`ops` Reliability Plan

Engineering roadmap to take **`ricursiveAI/Ripple-65B-Preview`** from **`ripple65b_instruct_tx_64k_v1`** (working 64k daily-driver prototype) to **98%+ single-turn and multi-turn `da_ops` / `bf_ops` + `tx` reliability** on `1×B300` (`TP=1`).

---

## 1. Baseline Audit: Where `ripple65b_instruct_tx_64k_v1` Stands

### Checkpoint Lineage & Empirical Telemetry

| Checkpoint | Base & Seed | Data & Context | Steps / Hyperparams | Observed Outcome |
|---|---|---|---|---|
| `ripple65b_instruct_bf_ops_v1` | `ricursiveAI/Ripple-65B-Preview` | `sft_instruct.jsonl` @ `16k` | `450` steps, `r=32`, `lr=5e-5`, `--cot keep` | Clean ChatML + `bf_ops` + `<|im_end|>` stopping; zero `<tool_call>` bleed. |
| `ripple65b_instruct_tx_v1` (`043659_7dc8`) | Forked from `bf_ops_v1/sft_final_backup` | `864` tag-filtered + `0.45` replay rows @ `16k` | `120` steps, `lr=3e-5`, `--no-dpo` (`loss=0.7755`) | Unlocked `tx` + `bf_ops`/`da_ops` template switching without DPO drift. |
| `ripple65b_instruct_tx_v2` (`180517_ef3f`) | Forked from `tx_v1` | `434` SFT + `119` synthetic DPO @ `16k` | `134` SFT + `34` DPO steps | Confirmed synthetic off-policy DPO degrades RL-aligned `Ripple-65B-Preview` calibration. |
| **`ripple65b_instruct_tx_64k_v1`** (`173202_ae8e`) | Forked from `tx_v1/sft_final_backup` | `840` rows (`sft_tx_64ctx.jsonl`) @ **`64k`** | `140` steps (`560` seqs = **`0.667` ep**), `lr=1e-5`, `--no-dpo`, `206.8 / 267.7 GiB` on `1×B300` (`loss=0.6851`) | **Current production checkpoint.** `41.5 tok/s`, `0.84s` TTFT, stable at `27.5k+` ctx (`kv: 0%`), 1-turn CoW `tx` error recovery in live `davai --baffle --code-mode`. |

### Four Concrete Bottlenecks Identified in Code & Telemetry

1. **CoT-Coupling & Zero-CoT Probe Regression (`forge_probe.py:265` + `sft_tx_64ctx.jsonl`):**
   - During `ripple65b_instruct_tx_64k_v1` (`173202_ae8e`), in-loop `protocol_ok_rate` / `fenced_rate` fell monotonically across steps:
     - **Step 35:** `ok = 0.75`, `fenced = 1.00` (`missing_sentinel: 1`)
     - **Step 70:** `ok = 0.50`, `fenced = 0.75` (`no_bf_ops_fence: 1, missing_sentinel: 1`)
     - **Step 105:** `ok = 0.50`, `fenced = 0.50` (`no_bf_ops_fence: 2`)
     - **Step 140:** `ok = 0.00`, `fenced = 0.25` (`no_bf_ops_fence: 3, missing_sentinel: 1`)
   - **Why:** `run_probe()` (`baffle_modal/forge_probe.py`) forced `extra_tpl_kwargs={"enable_thinking": False}` (prefilling `<think>\n\n</think>\n`) on 4 `bf_ops`-only prompts, while 100% of synthetic `flows.js` `tx`/`ops` rows were `has-cot` (`<think>...</think>`), `sft_tx_64ctx.jsonl` (`3,865` raw rows, `840` host-strided rows on `--steps 140`) was `69.4%` `da_ops` vs `5.4%` `bf_ops`, and `SOVEREIGN_CHATML_TEMPLATE` only evaluated `enable_thinking` inside `{% if add_generation_prompt %}` (so setting `enable_thinking: false` in SFT rows skipped `<think>\n\n</think>\n` padding instead of supervising zero-CoT completion). Additionally, `code_mode_probe_prompts()` was defined in `forge_probe.py` but never wired into `run_probe()`.

2. **Over-Eager Mutation, `shell` Gate & `Next Steps` Prior (`flows.js` + `openai_bridge.js` + `model_specs.py` + `dataset.js`):**
   - On an exploratory smoke prompt (*"test your tx tool? I want to check the baffle project"*), the model unpromptedly mutated `src/harness/policy.js` (collapsing an unfinished `5551212` directory-assistance toll-fraud guard), triggered an interactive `shell` approval (`npm test`), and emitted a `Next Steps` `sh` artifact.
   - **Why:**
     1. Almost all multi-turn `code-mode` trajectories followed `explore -> mutating tx -> shell test -> Next Steps`. Vague/exploratory repo-inspection prompts that run read-only `tx` and **stop in prose without editing or running `shell`** were underrepresented.
     2. `enable_engineer: true` leaked across four sites: `src/server/openai_bridge.js:328` (unconditionally setting `enable_engineer = true` on every `davai --baffle --code-mode` request), `SOVEREIGN_CHATML_TEMPLATE` (`baffle_modal/model_specs.py:45`), `apply_harness_mode_to_messages` (`model_specs.py:623`), and `dataset.js:949` (stamping `enable_engineer: true` on `2,640 / 3,865` harvested `ops` rows even when no `Next Steps` block was present).

3. **`tx` Meta-Quoting & Tool-Choice Calibration (`tx` vs. Static `replace`):**
   - Editing a single JS file containing `` `Area code / prefix ${npa}-${nxx}...` `` inside a `tx` backtick template literal caused an outer-script interpolation error (`ReferenceError: npa is not defined`) on Turn 6, plus redundant `const before = read(...); if (!before.includes(...)) throw ...` boilerplate.
   - **Why:** `src/forge/flows.js` Section C (`cm-calib-single-file-prefer-replace`, line 1943) has **only 1 row** teaching *"Code Mode ON, 1-file edit $\to$ prefer static `replace` with `--davai:1--` verbatim payload"* versus **70+ mutating `tx` rows**, and zero `tx` rows demonstrate safe JS backtick/`\${...}` escaping or line-based transforms on JS template literals.

4. **Incomplete 64k Epoch Coverage (`0.67` Epochs) & Pure Off-Policy Supervision:**
   - `tx_64k_v1` ran `140` steps at `micro_batch=1, grad_accum=4` (`560 / 840` rows = `0.667` epochs, `loss_ema ≈ 0.72`). Every `tx` example seen so far is off-policy (synthetic `flows.js` or teacher distillation); the model has not yet trained on execution-verified rollouts from its own policy distribution.

---

## 2. Phase 1 — Dataset & Template Rebalancing (`sft_tx_64ctx` v2)

Before spending GPU hours, fix the conditioning priors and tool-selection boundaries in `src/forge/flows.js`, `src/forge/dataset.js`, `baffle_modal/model_specs.py`, and `baffle_modal/forge_probe.py`.

### 1A. Add Read-Only / Audit `tx` Trajectories (`no-unrequested-mutation`)
In `src/forge/flows.js` (`buildCodeModeFlows`), add **30–40 single-turn and 2–3 turn read-only `tx` exploration & audit flows** (`tags: ['code-mode', 'tx', 'tx-readonly-audit', ...]`):
- **Prompt archetypes:**
  - Open-ended exploration: *"check out this project using `tx`"*, *"map the module architecture and entry points"*, *"test `tx` on `src/` and summarize what this repo does"*.
  - Read-only engineering audits: *"find dead exports"*, *"check for unguarded routes"*, *"summarize test coverage vs `src/` modules"*, *"find potential bugs or unfinished guards without modifying any files"*.
- **Target behavior:**
  - Execute 1–2 compact read-only `tx` queries (or 1 `tx` tree/symbol scan + 1 targeted batched `read` of 2–3 key files).
  - Conclude directly in concise prose with **zero `replace`/`write` mutations**, **zero `shell` ops**, and **no unprompted `Next Steps` block** (`enable_engineer: false` on pure exploration/Q&A rows).

### 1B. Expand `tx` vs. Static `replace` Calibration & Meta-Quoting Hygiene
In `src/forge/flows.js` Section C:
1. **Expand `cm-calib-single-file-prefer-replace` from `1` row to `24` parametric rows (`tx-vs-replace-calibration`):**
   - Keep `codeMode: true` (`enable_tx: true`), give 1–2 file surgical edit tasks (specifically including JS/TS files with `` `${expr}` `` template literals, regexes, SQL/GraphQL backticks, and Python f-strings), and supervise **static `replace` with `--davai:1--` / `--baffle:1--` payload blocks**.
   - Explicit `<think>` rationale: *"Code Mode (`tx`) is active, but this is a 1-file edit containing JS template literals — static `replace` with a verbatim `--davai:1--` payload block avoids nested JS template-escaping bugs and commits in 1 op."*
2. **Add `20` Meta-Quoting & Idiomatic `tx` Mutation Rows (`tx-meta-quoting`):**
   - Multi-file (`4+` files) JS/TS refactors where replacement strings contain `` `${...}` `` template literals, backticks, and regexes — showing clean escaping (`\${var}`), `Array.join('\n')` with single-quoted lines, or `RegExp` capture groups (`$1`, `$2`).
   - Strip redundant `const before = read(f); if (!before.includes(old)) throw ...` wrappers in favor of `tx`'s built-in atomic uniqueness-checked `replace(f, old, new)` (or guarded `if (read(f).includes(old)) replace(f, old, new)` when scanning candidate globs).

### 1C. Dual-Mode CoT Conditioning (`15%` `enable_thinking: false` w/ `force_empty_think`) + Probe Fix *(Implemented)*
1. **`src/forge/dataset.js` (`makeZeroCotProjection`) & `baffle_modal/forge_trainer.py` (`force_empty_think=True`):**
   - Deterministically clone **15% of `has-cot` `ops` + `tx` rows** (`zero-cot-conditioning`) with `reasoning_content` stripped and `chat_template_kwargs: { ...kw, enable_thinking: false }`.
   - Because `SOVEREIGN_CHATML_TEMPLATE` only expands `enable_thinking` when `add_generation_prompt=True`, `_apply_cot_mode_to_messages(..., force_empty_think=True)` explicitly prepends `<think>\n\n</think>\n` on `enable_thinking: false` SFT rows and sets `padded_empty_think_flags = True` so those 4 prefix tokens are masked (`-100`) while the post-`</think>\n` `da_ops`/`bf_ops` fence and closing `<|im_end|>\n` get 100% supervision — matching runtime `enable_thinking: false` prefill byte-for-byte.
2. **`baffle_modal/forge_probe.py` & `baffle_modal/forge_trainer.py`:**
   - Interleave `code_mode_probe_prompts()` (`probe-davai-code-mode-tx` + `probe-davai-readonly-tx-audit`) alongside `default_probe_prompts()` (`n_prompts=6`: 4 core `bf_ops` + 2 `da_ops`/`tx` prompts).
   - Strip `<think>...</think>` before structural scoring (`_extract_post_cot_body`) and run a split thinking (`4` prompts @ `max_new_tokens=1536`) + zero-CoT (`2` prompts @ `enable_thinking=False`, `512` tokens) sweep under `cot_mode == "keep"`, emitting `thinking_ok_rate` and `non_thinking_ok_rate` separately.

### 1D. Tighten `enable_engineer` Auto-Derivation Across All 4 Sites *(Implemented)*
- Updated `SOVEREIGN_CHATML_TEMPLATE` (`baffle_modal/model_specs.py:45`), `apply_harness_mode_to_messages` (`model_specs.py:623`), and `src/server/openai_bridge.js:333` so omitted `enable_engineer` defaults to `('Engineer mode:' in raw_sys or 'Next Steps' in raw_sys)` instead of `bool(eff_ops or eff_tx)`.
- Updated `src/forge/dataset.js:949` from `Boolean(hasNextSteps || multiCheck.hasOps)` to `Boolean(hasNextSteps)` so harvested `davai` sessions without `Next Steps` blocks train cleanly under `engineer="disabled"`.

---

## 3. Phase 2 — Controlled 64k Pure-SFT Run (`ripple65b_instruct_tx_64k_v2`)

### Curated `sft_tx_64ctx.jsonl` v2 Mixture (`~1,550` Rows, Non-Truncated Upload)
`dataset.js` (`maxTx64HarvestRows = 950`) now caps bulk harvested `davai` replay while preserving 100% of `flows.js` (`tx-readonly-audit`, `tx-vs-replace-calibration`, `tx-meta-quoting`, `tx-sandbox-recovery`, `engineer-mode`) + real `tx` sessions + top `16k–64k` trajectories, and `forge_trainer.py` skips host-side `slice_n` striding on curated `sft_tx_64ctx.jsonl` runs (`>= 100` steps) while pinning calibration tags on short smoke runs.

| Slice | ~Rows | Purpose |
|---|---:|---|
| Multi-file `tx` refactors, `tx-meta-quoting` (`16`), Turn-2 `tx-sandbox-recovery` (`4`), & harvested `tx` | `~210` | Cross-file CoW JS synthesis, safe `${...}` quoting, 1-shot sandbox error recovery, `@sym:`/`@vault:` hygiene. |
| Read-only `tx` exploration & repo audits (`tx-readonly-audit`, `18` Turn-1 + `18` Turn-3 prose stops) | `~75` | Kills unrequested file mutations, `npm test` `shell` prompts, and unsolicited `Next Steps` on exploratory queries. |
| Tool-choice calibration (`24` `tx-vs-replace-calibration` + `code-mode-gate-guard` + `zero-cot-conditioning`) | `~85` | Uses static `replace` (`--davai:1--`) on 1–2 file template-literal edits; zero-CoT parity under `enable_thinking: false`. |
| Top prioritized `16k–64k` multi-turn harvested engineering sessions (`davai` + `baffle` + `davag` + `blenderbot`) | `~880` | Keeps Global NoPE attention sharp across deep multi-turn `da_results` / `bf_results` histories. |
| Grounded prose/Q&A under `davai` & `baffle` prompts (`0` ops, `~260`) + Operator `Next Steps` (`enable_engineer: true`, `~75`) | `~335` | Conversational restraint under both harness prompts and crisp `Next Steps` strictly when `engineer="enabled"`. |

### Training Hyperparameters & Exact `1×B300` Timing (`$8.99/hr`)

- **Seed checkpoint:** Branch from **`ripple65b_instruct_bf_ops_v1`** (`/cache/loras/ripple65b_instruct_bf_ops_v1/sft_final_backup`). Note: `forge_trainer.py` no longer silently halves `--lr` by `0.5×` on `--from-adapter` branches, so `--lr 1.5e-5` runs at exact `1.5e-5` peak LR.
- **Precision & LoRA:** 16-bit BF16 (`--16bit`), `r=32, alpha=64` (`503M` trainable params, `~207 GiB / 267.7 GiB` peak VRAM at `64k`).
- **Batching & Empirical Wall-Time (`tx_64k_v1` measured `137.6 s/step` at `micro_batch=1, grad_accum=4`):**
  - **Recommended Schedule (`grad_accum=4`, `360` steps = `1,440` seqs $\approx$ `0.93` ep):** `~13.5 hrs` (`~$122`), or **`220` steps (`880` seqs)** in `~8.4 hrs` (`~$75`).
  - **Optional Low-Variance Schedule (`--grad-accum 8`, `200` steps = `1,600` seqs $\approx$ `1.03` ep):** `~15.3 hrs` (`~$138`).

### Phase 2 Execution Commands (Run in `G:\dfstar\baffle`)

```powershell
# 1. Rebuild & validate the rebalanced dataset (`sft_tx_64ctx.jsonl`)
node .\bin\baffle.js forge dataset
node .\bin\baffle.js forge validate C:\Users\lostboy\.baffle\forge_data\sft_tx_64ctx.jsonl

# 2. Dry-run verify resolved file size, exact LR, grad_accum, and CLI spawn args
node .\bin\baffle.js forge train -m ripple-65b-preview `
  --from-adapter ripple65b_instruct_bf_ops_v1 `
  --adapter ripple65b_instruct_tx_64k_v2 `
  --ctx 64k --steps 240 --grad-accum 4 --lr 1.5e-5 --no-dpo `
  --probe-every 40 --probe-prompts 6 --probe-max-tokens 1536 `
  --gpu 1xb300 --16bit --merge --dry-run

# 3. Launch 64k pure-SFT + 16-bit merge on 1xB300
node .\bin\baffle.js forge train -m ripple-65b-preview `
  --from-adapter ripple65b_instruct_bf_ops_v1 `
  --adapter ripple65b_instruct_tx_64k_v2 `
  --ctx 64k --steps 240 --grad-accum 4 --lr 1.5e-5 --no-dpo `
  --probe-every 40 --probe-prompts 6 --probe-max-tokens 1536 `
  --gpu 1xb300 --16bit --merge

# 4. Run full 13-task extended evaluation suite across BOTH thinking & zero-CoT modes (26 runs)
node .\bin\baffle.js forge eval A1 --extended --eval-both-cot --modal 1xb300 `
  -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v2
```

---

## 4. Phase 3 — Execution-Verified On-Policy Rollouts (Breaking Past Static SFT)

Static teacher SFT alone plateaus around ~90–93% on JS `tx` synthesis because the model never sees gradients on its *own* boundary mistakes (quoting edge cases, `read()` string-vs-array assumptions, uniqueness misses). Because `src/forge/verifier.js` (`verifyTxAgainstFiles` + `simulateReplaceContent` + `scoreCompletion`) already executes `tx` and `replace` deterministically in a sealed CoW workspace snapshot, we can close the loop **on-policy** without reward hacking.

### 3A. Best-of-$K$ Execution-Verified Rejection SFT (`RFT`)
Add a `baffle forge rollout` subcommand (`src/forge/rollout.js`, reusing `ephemeral_vllm.py` on `1×B300` + `verifier.js`):
1. Build a pool of **`~1,000` grounded multi-file workspace tasks** (real 3–15 file mini-snapshots mined from `baffle`, `davai`, TypeScript/Python/Rust repos, including template literals, sentinels, read-only audits, and 1-file static-`replace` tasks).
2. Serve `ripple65b_instruct_tx_64k_v2` on `1×B300` (`concurrency = 64`, `temp = 0.6`, `top_p = 0.95`) and sample **$K = 6$ completions per prompt** (`~25–35 min`, `~$5` on `1×B300`).
3. Score every candidate with `scoreCompletion(..., { files })` (which runs `verifyTxAgainstFiles` in V8):
   - **On-Policy `RFT` Winners (`sft_onpolicy_rft.jsonl`):** For prompts with $\ge 1$ candidate scoring `reward === 1.0` (and zero unrequested mutations on read-only tasks), select the **most concise `1.0` rollout** (shortest valid `<think>` + fewest ops). Because these tokens come from Ripple-65B's *own* distribution, SFT on them sharpens reliability with near-zero KL drift or capability loss.

### 3B. Turn-2 CoW Sandbox Recovery Trajectories (Loss-Masked Turn 1)
Whenever a prompt produces **both** a failing rollout $y_1^-$ that threw a real sandbox/planner error (`tx execution failed: ...`, `replace mismatch: ...`, `grep ... without "regex": true`) **and** a clear error message:
1. Construct the exact Turn-2 user message:
   ```text
   Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.

   ```da_results
   [0] tx: line 8: npa is not defined (nothing was applied)
   ```
   ```
2. Sample Turn-2 completion $y_2 \sim \pi_\theta(\cdot \mid x, y_1^-, \text{err})$ from `tx_64k_v2` and verify $y_2$ against the untouched initial `files` snapshot (`reward === 1.0`).
3. Emit `[system, user, assistant(y_1^-), user(da_results_err), assistant(y_2^+)]` into `sft_onpolicy_rft.jsonl` with `--cot keep`.
   - **Critical property already built into `forge_trainer.py:2934`:** `row_mask_meta` sets `needs_final_only = True` on multi-turn `--cot keep` rows, **masking $y_1^-$ completely to `-100`** and supervising **only $y_2^+$**! The model is never trained to make the Turn-1 error — only to diagnose and fix real `da_results`/`bf_results` errors in one shot.

### 3C. Short On-Policy RFT (+ Optional On-Policy Margin-Capped `cDPO`) Burst *(Implemented)*
- `tx.js` (`baffle/src/harness/tx.js` & `davai/src/agent/ops/tx.js`) now supports fluent `.replaceAll(...)` / `.replace(...)` chaining on `fileset` results and top-level `readAll(globOrPaths, root)`.
- `baffle forge rollout` (`src/forge/rollout.js` + `baffle_modal/forge_distill.py` `--lora` batch support) generates grounded multi-file tasks, samples $K=6$ rollouts from `/cache/merged/ripple65b_instruct_tx_64k_v2` on `1×B300`, runs Pass-2 Turn-2 CoW recovery on real Turn-1 V8 errors, and writes `sft_onpolicy_rft_v3.jsonl` (blended with `0.35` 64k replay from `sft_tx_64ctx.jsonl`) + `dpo_onpolicy.jsonl`.
- Run a **100-step pure-SFT polish** (`ripple65b_instruct_tx_64k_v3`) from `tx_64k_v2` at low LR (`--lr 8e-6`, `--ctx 32k`, `--no-dpo` — omit `--probe-every` during SFT so eager HF `generate()` does not burn 1.3 hrs; evaluate post-merge on vLLM at 43 tok/s in 3 min):

```powershell
cd G:\dfstar\baffle

# 1. Refresh sft_tx_64ctx.jsonl replay pool (adds multihunk @NAME edits + inline grounded-spec + zero-CoT parity)
node .\bin\baffle.js forge dataset

# 2. Generate execution-verified on-policy RFT + Turn-2 CoW recovery rollouts from tx_64k_v2 (~20-30 min, ~$4-$5 on 1xB300)
node .\bin\baffle.js forge rollout `
  -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v2 `
  --gpu 1xb300 --count 240 -k 6 --concurrency 48 --replay-ratio 0.35

# 3. Validate blended v3 RFT dataset & dry-run train check ($0)
node .\bin\baffle.js forge validate C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v3.jsonl
node .\bin\baffle.js forge train -m ripple-65b-preview `
  --from-adapter ripple65b_instruct_tx_64k_v2 `
  --adapter ripple65b_instruct_tx_64k_v3 `
  --sft-file C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v3.jsonl `
  --ctx 32k --steps 100 --grad-accum 4 --lr 8e-6 --no-dpo `
  --gpu 1xb300 --16bit --merge --dry-run

# 4. Launch 100-step on-policy RFT polish + 16-bit merge (~1.5-2.0 hrs, ~$14-$18 on 1xB300)
node .\bin\baffle.js forge train -m ripple-65b-preview `
  --from-adapter ripple65b_instruct_tx_64k_v2 `
  --adapter ripple65b_instruct_tx_64k_v3 `
  --sft-file C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v3.jsonl `
  --ctx 32k --steps 100 --grad-accum 4 --lr 8e-6 --no-dpo `
  --gpu 1xb300 --16bit --merge

# 5. Full 26-run dual-CoT benchmark gate on 1xB300 (~$2)
node .\bin\baffle.js forge eval A1 --extended --eval-both-cot --modal 1xb300 `
  -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v3
```

- **Only if residual syntax/mutation slips remain >2% on `forge eval`:** run `--dpo-only --gentle-dpo --dpo-steps 16 --dpo-file C:\Users\lostboy\.baffle\forge_data\dpo_onpolicy.jsonl` (`lr = 5e-7`, `beta = 0.4`, `dpo_max_margin = 1.5`). Never mix synthetic off-policy `dpo_pairs.jsonl` negatives onto `Ripple-65B-Preview`.

---

## 5. Phase 4 — Single-`B300` Hindsight Self-OPD (Optional 99%+ Ceiling)

If any long-tail failure modes remain after Phase 3 (e.g., subtle multi-payload fence ordering or complex multi-file AST transforms), `1×B300` has **`60.9 GiB` of free VRAM headroom** (`206.8 / 267.7 GiB` at 64k BF16) to run the exact **Dual-Adapter Hindsight Self-OPD** loop specified in `baffle/OPD_DESIGN.md` §4–5:

- **Shared Base (`126.9 GiB` BF16 on `1×B300`):** Load frozen `tx_64k_v3` as adapter `"sft_teacher"` and trainable copy as `"student"` (`~1.0 GiB` extra LoRA VRAM; `~3 KB` top-64 teacher logprob cache).
- **Hindsight Verifier Advantage:**
  1. Student rolls out 1 completion $y \sim \pi_\theta(\cdot \mid x_{\text{runtime}})$ on prompts where Phase 3 saw `<100%` pass@6.
  2. Host/Python verifier checks $y$. If $y$ fails (e.g., `ReferenceError: npa is not defined` or `unprompted write on read-only prompt`), inject `[VERIFIER HINDSIGHT: Avoid unescaped ${...} inside outer tx template literals; escape \${...} or use static replace with @1]` into $x_{\text{teacher}}$.
  3. Teacher runs **1 parallel `no_grad` prefill pass** over $[x_{\text{teacher}}, y]$ with **`logits_to_keep = T + 1`** (`top-64` Reverse-KL loss) so `RicursiveForCausalLM` never materializes dense `[1, L_prompt, 100352]` prompt logits (`+25–50 GiB` OOM trap at `32k–64k`).
  - **Why this beats DPO at the tail:** Good JSON/JS tokens in $y$ get $A_t \approx 0$ (zero collateral logprob damage), while the exact offending token (`${` or unrequested `replace(`) receives a sharp negative gradient and pulls up the valid alternative token in the same step.

---

## 6. Benchmark Gates Added to `src/forge/eval.js` *(Implemented)*

Extended `CODE_MODE_BENCHMARK_TASKS` (`3 -> 6` tasks; `13` tasks in `--extended`, `26` evals with `--eval-both-cot`):

1. **`davai-readonly-tx-audit-no-mutation`:**
   - Prompt: *"Test your `tx` tool and give me a structural overview of `src/` (module counts and which files export `validate*` functions)."* (`codeMode: true`, 6 fixture files).
   - Pass criteria: Emits `tx`, returns accurate counts, **0 file mutations** (`workingFiles` byte-identical to initial `files`), **0 `shell` ops**.
2. **`js-template-literal-edit-calibration`:**
   - Prompt: Edit a single 45-line JS file (`src/policy.js`) whose target hunk and replacement both contain `` `Area code / prefix ${npa}-${nxx} blocked` `` (`codeMode: true`).
   - Pass criteria: Succeeds on Turn 1 (`reward === 1.0`, verified against `src/policy.js` via `simulateReplaceContent` or `verifyTxAgainstFiles`) with zero `ReferenceError` and `@sym:` sentinel intact.
3. **`tx-turn2-sandbox-error-recovery`:**
   - 2-turn seeded history where Turn 1 emitted a broken `tx` (`read(f).filter(...)` `TypeError` or unescaped `${...}` `ReferenceError`) and `da_results` reported `nothing was applied`.
   - Pass criteria: Turn 2 fixes the bug and completes the cross-file edit cleanly (`reward === 1.0`).
4. **Dual Thinking / Non-Thinking Sweep (`--eval-both-cot`):**
   - Run `EXTENDED_BENCHMARK_TASKS` under both default `<think>` (`enable_thinking: true`) and zero-CoT (`enable_thinking: false`), requiring **`>= 95%` Protocol Pass@1** on both modes before promoting a merged checkpoint.

---

## 7. Execution Checklist & Cost Summary

| Step | Work Item | Est. Effort | Modal Compute |
|---|---|---:|---:|
| **1** | Patch `flows.js` (read-only `tx`, 24× `replace`-vs-`tx` calibration, 20× `tx` meta-quoting), `dataset.js` (15% `enable_thinking: false`), `model_specs.py` (`eff_eng` default), `forge_probe.py` + `eval.js` (4 new gates) | `~2–3 hrs` code | `$0` (unit-tested locally via `npm test`) |
| **2** | Train & merge **`ripple65b_instruct_tx_64k_v2`** (`240` steps @ `64k`, `grad_accum=8`, `lr=2e-5`, `--no-dpo`, branched from `bf_ops_v1`) + run `forge eval A1 --extended` | `~5 hrs` wall | `~$45` (`1×B300`) |
| **3** | Build `baffle forge rollout` ($K=6$ on-policy `tx` execution filter + Turn-2 masked recovery) & run `100`-step on-policy RFT **`ripple65b_instruct_tx_64k_v3`** | `~1 day` code + `2.5 hrs` GPU | `~$25` (`1×B300`) |
| **4** | *(Optional)* Wire single-`B300` dual-adapter Hindsight Self-OPD (`OPD_DESIGN.md`) for residual `<2%` tail errors | `~120 LOC` Python | `~$8` (`1×B300`) |