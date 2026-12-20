# `baffle` Engineering & Post-Training Documentation Index

Root documents remain at the repository top level for workspace & harness discovery:
- [`../README.md`](../README.md) — Countervailing Stack thesis, system overview, and threat posture.
- [`../baffle.md`](../baffle.md) — Master `baffle` (`bf_ops`) architecture, security invariants, iPhone Baffle Pocket (air-gap sync + offline 2FA), SIP/Home Appliance, and Anti-ARTEX / Anti-Decepticon deception engine.
- [`../ds1214_agent.md`](../ds1214_agent.md) — `DeepSeek-V4.1-Flash-1214` Multi-Trunk KV-Forest `boost` (`B=128`), `baffle_deepseek_v41.jinja`, and `BaffleVllmLogitsProcessor` specification.
- [`../ultraterminal.md`](../ultraterminal.md) — `harness-hub/UltraTerminal` execution-verified RFT/RL pipeline & `davai` $\to$ `baffle` transcript harvesting specification.
- [`../nemochonk.md`](../nemochonk.md) — Mistral 5 `NemoChonk` (`95B` Nano & `422B` Flash) custom Tekken-v15 `baffle_nemochonk_v15.jinja` renderer & air-gapped `UltraTerminal` multi-model benchmark (`baffle forge ut-bench`) handoff.

## Deep-Dive Design & Handoff Notes (`docs/`)

| Document | Scope |
|---|---|
| [`FORGE_HANDOFF.md`](./FORGE_HANDOFF.md) | `Inkling-2-Mini` SFT + calibrated `cDPO` (`v2`) + native `NVFP4/MXFP8` Modal checkpoints & ablations. |
| [`ripple65b.md`](./ripple65b.md) | `Ripple-65B-Base-Preview` $\to$ ChatML + `bf_ops` 2-stage post-training architecture. |
| [`ripple65b_sft.md`](./ripple65b_sft.md) | `Ripple-65B-Preview` 64k `tx` + `da_ops`/`bf_ops` SFT & `1×B300` `DFlash2` (`k=16`) speculative serving notes. |
| [`OPD_DESIGN.md`](./OPD_DESIGN.md) | On-Policy Distillation (`OPD` / Dual-Adapter Hindsight Self-OPD) vs. Filtered DPO design. |
| [`ERGO_DISTILL_HANDOFF.md`](./ERGO_DISTILL_HANDOFF.md) | `Amazon-FMR/Ergo` (1.1T MoE) `4×B200` teacher distillation, `reasoning_content` banking & resume dedupe. |
| [`PATHCLEAR_HANDOFF.md`](./PATHCLEAR_HANDOFF.md) | `Ergo` `vllm-openai` container bring-up & 7-corpus HuggingFace dataset vetting. |
| [`VLLM_PARITY_HANDOFF.md`](./VLLM_PARITY_HANDOFF.md) | Shared `baffle_modal/vllm_runtime.py` parity across `serve`, `bench`, and `forge distill`, plus 4 MiB constant-RAM JSONL streaming. |
| [`BACKLOG.md`](./BACKLOG.md) | Shipped Moonshiner harvest patterns (A/B/C) & deferred `baffle forge` dataset/judge/curriculum backlog (D/E/F/G). |
| [`parity.md`](./parity.md) | `davai` $\to$ `baffle` REPL UX parity tracker (paste store, shell-grade line editor, `/context`, `/tps`, `/stream`). |