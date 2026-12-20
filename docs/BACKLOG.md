# `baffle forge` Dataset & Post-Training Backlog

Tracks deferred dataset/verification/curriculum patterns harvested from `@moonshiner/` alongside what has already been shipped into `baffle/src/forge/` and `baffle_modal/`.

---

## Shipped (Patterns A, B, C — Live)

| ID | Pattern | Implementation | CLI / API Entrypoint |
|---|---|---|---|
| **A** | **Moonshiner Verified Seed & Behavior-World Harvest** (`systems` + `behavior-*` executable CLI/SQLite worlds, `verification/` exclusion, protected `test_files` SHA-256 pinning, round-robin category interleaving) | `src/forge/moonshiner_harvest.js`, `src/forge/rollout.js`, `src/forge/distill.js` | `baffle forge rollout --moonshiner [all\|systems\|behavior] [--moonshiner-only]`<br>`baffle forge distill --moonshiner [all\|systems\|behavior] [--stage-only]` |
| **B** | **Columnar Token-ID Logprob Sidecars (`tokenizer_free`, `renormalized=false`) + `(K+1)`-Tail Offline KL** | `baffle_modal/logprobs_sidecar.py`, `baffle_modal/vllm_runtime.py`, `baffle_modal/forge_distill.py`, `baffle_modal/forge_trainer.py` | `baffle forge distill --logprobs-topk 64`<br>`baffle forge rollout --logprobs-topk 64`<br>`compute_unrenormalized_sidecar_kl_loss()` |
| **C** | **Shared-CoT Minimal Synthetic Corrections** (reasoning-frozen repair on `0/K` failures, isolated companion SFT file, zero-CoT-drift `shared-cot-minimal-repair` `cDPO` pairs) | `src/forge/synthetic_corrections.js`, `src/forge/rollout.js`, `src/forge/dataset.js`, `baffle_modal/forge_trainer.py` | `baffle forge rollout --synthetic-corrections [--out-corrections <file.jsonl>]` |

---

## Deferred Backlog (Patterns D, E, F, G)

Pull items from this backlog only when empirical evals (`baffle forge eval`, `baffle forge ut-bench`) show a concrete failure slice they address.

### D. Double-Pass Idempotency Replay & Structural Source-Contract Verifiers
- **Moonshiner reference:** `moonshiner/src/validate_seeds.py` (7-step zero-model solvability check) and `moonshiner/src/screen_traces.py` (`verify_double_pass`, `failed_run: "first" | "second"`, and `tests/test_source_contract.py`).
- **What it solves:**
  1. Distinguishes genuinely wrong candidate patches (`failed_run == "first"`) from flaky/state-polluting solutions or non-idempotent verifiers (`failed_run == "second"`), automatically filtering brittle tasks without manual `brittle_verifier_flag` lists in `scripts/filter_ultraterminal.py`.
  2. Rejects sham test-passing workarounds (e.g., global serialization locks, `sleep()` padding, or bypassing a mandated module/transport) via comment-stripped AST/method-body contract checks.
- **Note:** `runLocalMoonshinerVerification(..., { doublePass: true })` in `src/forge/moonshiner_harvest.js` already supports double-pass execution locally; remaining work is wiring double-pass `/tests/test.sh` execution + `failed_run` telemetry into `baffle_modal/harbor_runner.py` (`ut-bench` / Harbor RFT).
- **When to pull:** If Harbor / `UltraTerminal` RFT rollouts exhibit reward noise from stateful tests or test-gaming patches.

### E. Target-Token Mix Accounting, Per-Step Prefix Weighting & Weakness-Directed Curriculum Tags
- **Moonshiner reference:** `moonshiner/src/dataset_prep.py` (`_mix` by `target_tokens` rather than row count), `moonshiner/src/expand_next_steps.py` (`cumulative-next-assistant-v1`), and `moonshiner/docs/BEHAVIOR_SEED_ROADMAP.md` (`round:N`, `weakness:<slice>`, `source:benchmark-directed` vs `source:breadth-reserve`).
- **What it solves:**
  1. In `baffle forge dataset`, a 35-turn exploratory `davai`/`baffle` transcript contributes many more supervised tokens/prefixes than 35 single-turn decisive `replace` or prose-stop examples, skewing gradient mass toward long exploration chains.
  2. Reporting and balancing composition by **supervised assistant `target_tokens` per tag** (and optionally weighting cumulative prefix steps by `1 / assistant_steps`) prevents long sessions from drowning out concise single-turn actions and abstention/stop examples.
  3. Explicit `weakness:<slice>` + `source:benchmark-directed` (60%) / `source:breadth-reserve` (40%) tagging formalizes targeted post-eval dataset expansion rounds without copying rows.
- **Target Baffle files:** `src/forge/dataset.js`, `src/forge/distill.js` (`validateForgeJsonlFile` mix report), `baffle_modal/forge_trainer.py` (per-row SFT sample weights).
- **When to pull:** Before scaling mixed multi-turn + single-turn SFT runs past ~10k trajectories or running Round-2 post-benchmark slice repairs.

### F. Reasoning-Effort Step-Down Retries & 3-Way Durable Attempt Ledger
- **Moonshiner reference:** `moonshiner/src/reasoning_stepdown.py` (`xhigh -> medium -> low` across retries), `moonshiner/src/generate_traces.py` (`safeguard_refusal` terminal vs `interactive_question` retryable vs `ModelUnavailable` quota pause), and `moonshiner/src/run_state.py` (WAL SQLite attempt ledger).
- **What it solves:**
  1. When an always-reasoning teacher (`Ergo`, `DeepSeek-V4.1-Flash-1214`, `NemoChonk`) hits `finish_reason == "length"` (`hit_max_tokens_length`) at `<turn_mode effort="75" />`, re-sampling at the same effort wastes GPU tokens. Stepping retry attempts down (`75 -> 35 -> 15`) recovers a concise passing trace on the hard prompt.
  2. Upgrades `<outSft>.attempted.jsonl` from a binary attempted set into a 3-way durable ledger:
     - `transient_transport` (`http_5xx`, socket timeout) $\rightarrow$ do not charge attempt budget; retry next run.
     - `safeguard_refusal` $\rightarrow$ mark **terminal immediately** on Attempt 1 so deterministic refusals never re-bill prefill.
     - `verifier_reject` / `hit_max_tokens_length` $\rightarrow$ retry up to `max_attempts` (default 3) with stepped-down `<turn_mode effort="..." />`.
- **Target Baffle files:** `src/forge/distill.js`, `src/forge/rollout.js`, `baffle_modal/forge_distill.py`.
- **When to pull:** When `hitCap` (`hit_max_tokens_length`) or deterministic refusals exceed ~3–5% on frontier teacher sweeps.

### G. Independent Cross-Family Semantic Judge, Leaf-String Scrubbing Audit & Upward CLI Workspace Isolation
- **Moonshiner reference:** `moonshiner/src/screen_traces.py` + `moonshiner/schemas/review_verdict.schema.json` (`added_scope`, `missing_requirements`, `bad_behaviors`, `bugs_and_regressions`, `non_working_code`), `moonshiner/src/runtimes/credential_proxy.py` (upstream wire `model` attestation), `moonshiner/src/build_dataset.py` (`scrub_session` leaf-string walker), and `moonshiner/src/common.py` (`model_workspace_root` + sibling `verify-homes`).
- **What it solves:**
  1. **Cross-family semantic judge:** `src/forge/verifier.js` verifies `bf_ops` schema + V8 CoW execution, and `harbor_runner.py` checks `/tests/test.sh`, neither catches scope creep, dead files, or unrequested behavior changes that still pass unit tests. Running a fast read-only judge pass from a *different* model family (e.g., `AREX-2` / `NemoChonk-Nano` judging `1214` / `Ergo` diffs against `review_verdict.schema.json`) filters sloppy test-passing trajectories before SFT.
  2. **Leaf-string sanitization invariant:** Enforce AST leaf-string walking for all future redactors (never regex-replacing over `JSON.stringify(row)`, which can consume `\` before `\"` and corrupt JSONL quotes).
  3. **Bare-metal workspace isolation:** Ensure `ut-bench --runner baremetal` materializes workspaces outside any parent directory containing `CLAUDE.md`, `AGENTS.md`, or `.baffle`, with a sibling `HOME` directory so runtime caches/dotfiles never dirty candidate workspace tree walks.
- **Target Baffle files:** `src/forge/ultraterminal.js`, `src/forge/rollout.js`, `src/forge/dataset.js`.
- **When to pull:** Before publishing open SFT/RFT trajectory datasets or running `ut-bench --runner baremetal` on shared Linux hosts.