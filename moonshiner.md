 Implemented Patterns A, B, and C across baffle/src/forge/ and baffle/baffle_modal/, recorded D–G into baffle/docs/BACKLOG.md, and verified the full suite (35/35 test files, 337 passing
 tests).

 Shipped Changes

 1. Pattern A — Moonshiner Verified Seed & Behavior-World Harvest (baffle/src/forge/moonshiner_harvest.js, rollout.js, distill.js):
    · Auto-discovers ../moonshiner/tasks/seeds (or --moonshiner-dir <path>), classifies seeds into systems (boundary-integrity/*, bugfix, concurrency/fencing, resource budgets, stdlib builds)
 and behavior (executable behavior-* CLI/SQLite worlds), and round-robin interleaves categories (interleaveByCategory).
    · Enforces Moonshiner's core isolation invariants: rejects legacy synthetic_tool_contract simulator seeds, never exposes verification/ files in task.files or prompts, scrubs leaf strings
 through SentinelSanitizer, and SHA-256 pins candidate-visible test_files in verifyPostState so test-tampering rollouts fail verification.
    · Pre-grounds small single-turn systems workspaces (<= 14 KB, no binary fixtures) as a Turn-1 read + bf_results history so single-step baffle forge rollout candidates edit grounded file
 contents instead of guessing, and provides runLocalMoonshinerVerification() with outside-repo tmpdir materialization, symlink-safe verification/ overlay, and back-to-back double-pass
 execution.
    · Wired --moonshiner [all|systems|behavior], --moonshiner-only, --moonshiner-ratio, and --moonshiner-dir into both baffle forge rollout and baffle forge distill.

 2. Pattern B — Columnar Token-ID Logprob Sidecars & (K+1)-Tail KL (baffle/baffle_modal/logprobs_sidecar.py, vllm_runtime.py, forge_distill.py, forge_trainer.py):
    · vllm_runtime.py now supports max_logprobs (--max-logprobs on vllm serve) and logprobs_top_k (logprobs: True, top_logprobs: K, return_tokens_as_token_ids: True).
    · forge_distill.py runs a 1-token preflight probe when --logprobs-top-k is enabled and fails closed (LogprobsUnavailable) if the server returns decoded strings instead of token_id:<int>,
 truncates < K alternatives, or mismatches completion_tokens.
    · materialize_candidate_logprob_sidecars() unpacks token-ID distributions into out-of-band Zstd Parquet sidecars (.parquet via pyarrow, with a pure-Python .bflp.gz binary columnar
 fallback) + logprobs/MANIFEST.json with renormalized: false and tokenizer_free: true, attaching compact logprobs_sidecar metadata onto winning SFT rows.
    · Added compute_unrenormalized_sidecar_kl_loss() (imported in forge_trainer.py) to compute forward/reverse Top-$K$ KL with an explicit (K+1)-th residual tail-mass bucket 1 - 
 sum(exp(top_logprobs)).

 3. Pattern C — Shared-CoT Minimal Synthetic Corrections (baffle/src/forge/synthetic_corrections.js, rollout.js, dataset.js, forge_trainer.py, bin/baffle.js):
    · Opt-in --synthetic-corrections on baffle forge rollout inspects up to 3 failures on never-accepted (0/K) tasks where <think> reasoning is clean (>= 32 chars, 0 tag bleed, 0 secrets) and
 only a narrow mechanical bf_ops defect occurred (inline \n JSON strings, unclosed --baffle:end-- / fence, missing grep "regex": true, DSML bleed, or CRLF/whitespace replace span drift).
    · Enforces byte-identical reasoning_content (validateSyntheticCorrectionDelta), minimal message/file delta bounds, and full scoreCompletion (>= 1.05, 0 reasons) + validateDatasetRecord
 re-verification.
    · Keeps primary sft_onpolicy_rft.jsonl / sft_onpolicy_rft_v7.jsonl strictly untouched, writing repaired SFT trajectories to an isolated companion file (sft_synthetic_corrections.jsonl) and
  emitting shared-cot-minimal-repair (weight: 1.0) cDPO pairs where chosen and rejected share the exact same <think>...</think> prefix under --cot keep.

 4. Backlog & Tests (baffle/docs/BACKLOG.md, baffle/docs/README.md, baffle/test/moonshiner-harvest-abc.test.js):
    · Recorded deferred Patterns D (Harbor double-pass idempotency replay & AST source-contract checks), E (target_tokens mix accounting, 1/N prefix weighting & weakness:* tags), F (effort
 step-down retries & 3-way durable attempt ledger), and G (cross-family semantic judge, leaf-string redaction invariant & bare-metal workspace isolation) in baffle/docs/BACKLOG.md.

 CLI Usage

 ─── powershell ───
 # 1. Stage or distill verified local Moonshiner seeds with Top-64 token-ID logprob sidecars:
 node ./bin/baffle.js forge distill --moonshiner all --count 200 --stage-only
 node ./bin/baffle.js forge distill --moonshiner systems --teachers ergo --count 200 --logprobs-topk 64

 # 2. Run execution-verified on-policy rollouts blending Moonshiner workspaces + opt-in Shared-CoT synthetic corrections:
 node ./bin/baffle.js forge rollout -m deepseek-v4.1-flash-1214 --moonshiner all --moonshiner-ratio 0.5 --synthetic-corrections --logprobs-topk 64 --count 200
   · artifact #2 (powershell, 6 lines) — ctrl+a to save or copy
                                                                                                                                                           137.7 tok/s · ttft 5.96s · 469.9k ctx
