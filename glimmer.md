

with  bf16 it takes ~56G but omg it just smoked other small models on my ultraterminal eval.

│ Model                                │ Tag                │ GPU      │ Det Pass │ Overall  │ Void % │ Med Turn │ OutTok │ GPU Cost   │
│ meta-models/Muse-Glimmer-1.5-30B     │ v2-baked-harness   │ 1xb200   │    69.3% │    69.3% │   0.0% │        8 │   8926 │      $2.89 │
│ deepseek-ai/DeepSeek-V4.1-Flash-1214 │ v2-baked-harness   │ 4xb200   │    57.3% │    57.3% │   0.0% │        7 │   8823 │      $8.09 │
│ Qwen/Qwen4-35B-A3B                   │ v2-baked-harness   │ 1xb200   │    54.7% │    54.7% │   0.0% │        9 │  28494 │      $2.99 │
│ ricursiveAI/Ripple-65B-Preview       │ v2-baked-harness   │ 1xb300   │    52.7% │    52.7% │   1.3% │       11 │  18502 │      $2.95 │
│ mistralai/NemoChonk-Nano-95B-A7B-Pre │ v2-baked-harness   │ 1xb200   │    34.7% │    34.7% │   0.0% │        4 │  11153 │      $1.51 │
│ mistralai/NemoChonk-Flash-422B-A24B- │ v2-baked-harness   │ 4xb200   │    30.7% │    30.7% │   0.0% │        5 │  17778 │      $8.12 │
│ Amazon-FMR/Ergo                      │ v2-baked-harness   │ 4xb200   │    16.4% │    16.4% │  10.7% │        4 │   3446 │     $22.78 │
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ BAFFLE FORGE × ULTRATERMINAL — AIR-GAPPED OPEN-WEIGHT LEADERBOARD (bf_ops + CoW tx + block_network=True)                                 │
├──────────────────────────────────────┬────────────────────┬──────────┬──────────┬──────────┬────────┬──────────┬────────┬────────────┤
│ Model                                │ Tag                │ GPU      │ Det Pass │ Overall  │ Void % │ Med Turn │ OutTok │ GPU Cost   │
├──────────────────────────────────────┼────────────────────┼──────────┼──────────┼──────────┼────────┼──────────┼────────┼────────────┤
│ meta-models/Muse-Glimmer-1.5-30B     │ v4-dflash15-boost2 │ 1xb200   │    70.0% │    70.0% │   6.7% │       10 │  48735 │      $4.62 │
└──────────────────────────────────────┴────────────────────┴──────────┴──────────┴──────────┴────────┴──────────┴────────┴────────────┘

── powershell 
   cd G:\dfstar\baffle

   # 1. Pre-cache Muse-Glimmer-1.5-30B + Muse-Glimmer-1.5-30B-assistant (DFlash2 k=15) on $0 CPU node
   node .\bin\baffle.js forge cache -m muse-glimmer-1.5-30b

   # 2. Verify DFlash2 (k=15) + max-num-seqs=32 speedup on smoke5, then re-bench det75 (solo & KV-Forest boost)
   node .\bin\baffle.js forge ut-bench -m muse-glimmer-1.5-30b@1xb200 --suite smoke5 --tag v3-dflash15 --fresh
   node .\bin\baffle.js forge ut-bench -m muse-glimmer-1.5-30b@1xb200 --suite det75 --tag v3-dflash15 --concurrency 24
   node .\bin\baffle.js forge ut-bench -m muse-glimmer-1.5-30b@1xb200 --suite det75 --tag v3-dflash15-boost --agentic boost --boost-trunks 2 --boost-leaves 2

   # 3. Harvest execution-verified on-policy Glimmer rollouts across Moonshiner (systems + behavior) + CoW tx tasks
   #    with Top-64 token-ID logprob sidecars and Shared-CoT synthetic corrections
   node .\bin\baffle.js forge rollout `
     -m muse-glimmer-1.5-30b `
     --gpu 1xb200 `
     --moonshiner all `
     --moonshiner-ratio 0.6 `
     --synthetic-corrections `
     --logprobs-topk 64 `
     --count 300 `
     -k 4

   # ── v1 Post-Mortem (`76.0%` v3-dflash15-t03 -> `69.3%` v5-sft1-dflash15) & v2 Cure ──
   # Why v1 regressed (`57/75 -> 52/75`, mean thinkChars `18.6k -> 45.7k`, TermGrade `11/25 -> 7/25`):
   #   1. `forge_trainer.py` hardcoded `reasoning_effort="low"` (`Reasoning strength: 8.`) while supervising
   #      `xhigh` (`512`) rollout CoTs, inflating eval `to=self` length 2.46x at `Reasoning strength: 512.`.
   #   2. `--dpo-steps 40` loaded synthetic `dpo_pairs.jsonl` (which punished `op: "shell"` in favor of V8 `tx`),
   #      causing `tx` over-triggering on pandas CSV tasks and premature turn exits on TermGrade CLI tasks.
   #   3. Multi-turn `--cot keep` masked intermediate assistant tool turns (`0..k-1`) even when `muse_glimmer`
   #      preserved native `to=self` CoT across every active-episode observation step.
   #
   # All three trainer bugs are fixed for `muse_glimmer_30b_bf_ops_v2` (`effort=xhigh`, `--no-dpo` default,
   # full active-episode multi-turn loss supervision, zero anti-`shell` synthetic DPO negatives):

   # 4A. Harvest real multi-turn Harbor (`shell` + `bf_ops` + `tx`) winners from non-held-out `rl_prime` tasks
   node .\bin\baffle.js forge ut-bench `
     -m muse-glimmer-1.5-30b@1xb200 `
     --base `
     --suite rl_prime `
     --limit 160 `
     --temp 0.6 `
     --concurrency 24 `
     --tag harvest-glimmer-v2 `
     --save-sft .\eval_sweep\ultraterminal\ut_sft_trajectories.jsonl

   # 4B. Preflight `--inspect-only` (verifies `Reasoning strength: 512.`), then run surgical 24-step BF16 RFT + merge
   node .\bin\baffle.js forge train -m muse-glimmer-1.5-30b --gpu 1xb200 --adapter muse_glimmer_30b_bf_ops_v2 --inspect-only
   node .\bin\baffle.js forge train `
     -m muse-glimmer-1.5-30b `
     --gpu 1xb200 `
     --adapter muse_glimmer_30b_bf_ops_v2 `
     --cot keep `
     --effort xhigh `
     --steps 24 `
     --grad-accum 8 `
     --lr 6e-6 `
     --no-dpo `
     --merge

   # 5. Align DFlash2 (k=15) drafter (`Reasoning strength: 512.`) -> /cache/dflash/muse_glimmer_30b_bf_ops_v2
   node .\bin\baffle.js forge dflash train -m muse-glimmer-1.5-30b --gpu 1xb200 --lora muse_glimmer_30b_bf_ops_v2 --steps 120

   # 6. Benchmark `muse_glimmer_30b_bf_ops_v2` against `v3-dflash15-t03` (`76.0%`) on `det75`
   node .\bin\baffle.js forge ut-bench --config .\eval_sweep\ultraterminal\ut-glimmer-v2.yaml
   📎 artifact #2 [python] (6 lines · Ctrl+A or /copy 2)
   📎 artifact #3 [python] (4 lines · Ctrl+A or /copy 3)
   📎 artifact #4 [powershell] (36 lines · Ctrl+A or /copy 4)
 last turn #24: 105.7 tok/s (peak 242) · 9921 tok in 124.9s · ttft 31.12s  ▆▇▄▆█▆▆▃▆▆▅█▇▆▆▆        