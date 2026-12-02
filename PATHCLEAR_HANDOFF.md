# Pathclear session handoff — 2026-12-02

Closes the Ergo bring-up and the dataset vetting pass. Everything below was verified on disk or
against live HuggingFace APIs; nothing here is inferred from a model card alone.

---

## 1. Ergo is serving

`Amazon-FMR/Ergo` (1.1T MoE, 55B active, MXFP4) runs on **4×B200** at **78.2 tok/s** sustained
decode. vLLM's own engine logger independently confirmed this across six consecutive 10s windows
(78.3/78.3/78.3/78.2/78.2/78.1), so the number is trustworthy.

Five distinct failures stood between "registered" and "serving", each one layer deeper:

| # | Failure | Fix |
|---|---|---|
| 1 | `model_type: ergo` unknown to Transformers | official `vllm/vllm-openai:amazon-fmr-ergo` image |
| 2 | `/bin/sh: 1: python: not found` (exit 127) | symlink `python3` → `/usr/local/bin/python` |
| 3 | `NotImplementedError` per-expert RMSNorm at TP>1 | `--enable-expert-parallel` |
| 4 | KV cache capped at 1.88× concurrency | omit `--gpu-memory-utilization` for this family |
| 5 | bench printed `out=5720` under a "512 max tokens" header | adapter now honors caller `maxTokens` |

`trust_remote_code` was never going to help: the repo ships **no `.py` files and no `auto_map`**.
vLLM PR #71117 ("[Model] Add Ergo support") is still OPEN, so no published wheel can load this
checkpoint — the purpose-built image is the only path.

**Unverified:** fix #4 is reasoned from vLLM's own warning, not yet observed on hardware. On the
next run watch `GPU KV cache size` — it should rise above 123,218 tokens and concurrency above
1.88×.

**Known-bad measurement:** TTFT. The long prompt reported 82 ms vs the short prompt's 244 ms,
which is backwards. `ThinkTagStreamSplitter` emits a boundary event the instant the stream opens,
so for an always-reasoning model the first "delta" is a synthetic think marker rather than a real
token. Decode throughput is unaffected. Not fixed — see Next session.

---

## 2. Datasets: 8 verified, 2 rejected

`pathclear` proves a repo resolves. It says nothing about whether `_normalize_hf_example` can
parse it. Both checks now exist, and the gap between them was real — two reachable datasets
yielded **zero** seeds.

Real first-rows were pulled from the HF datasets-server and committed as fixtures in
`test/fixtures/dataset-schemas/`, then run through the actual normalizer.

| Dataset | Yield | Note |
|---|---|---|
| nvidia/Nemotron-SFT-Agentic-v2 | 3/3 | config `default`, split `interactive_agent` |
| Agent-Ark/Toucan-1.5M | 3/3 | **after fix** — needs config `Kimi-K2` |
| neulab/agent-data-collection | 3/3 | config `agenttuning_alfworld`, split `raw` |
| NousResearch/hermes-function-calling-v1 | 3/3 | config `func_calling_singleturn` |
| Alibaba-NLP/ZeroSearch_dataset | 3/3 | **after fix** |
| Salesforce/xlam-function-calling-60k | 3/3 | config `dataset` (control) |
| voxozi/agentforge-multiturn-toolcall | 3/3 | datasets-server 501; read `train.jsonl` via CDN |
| pyromind/agentic-tool-call-dataset-12k | 3/3 | config `long` (control) |

### Two normalizer fixes

- **Toucan-1.5M** stores `messages` as a **JSON-encoded string**, not a list. The list branch never
  fired → 0 seeds. Now decoded before dispatch.
- **ZeroSearch_dataset** ships `prompt` as a **chat list** (only `str` was handled) with the real
  user intent in a separate `question` field. Now walks the list and appends `question` so the seed
  ends on the actual query.

Both are locked behind regression tests asserting the *upstream shape*, so a refactor that breaks
either will fail loudly rather than silently emptying a corpus.

### Rejected — do not re-add without new evidence

- **`zenlm/zen-agentic-dataset`** — the repo contains **only** `README.md`, `DATASET_CARD.md`,
  `AGENTS.md`, `LICENSE`, and CI workflows. No parquet, no jsonl. The advertised "5.2M entries /
  12B tokens" is **not in the repo**. A card is not data.
- **`SALT-NLP/SWE-chat`** — `gated=auto` and ships 11 *relational* parquet tables
  (`conversations`, `sessions`, `commits`, `skill_invocations`, …) with no `train` split. Usable,
  but needs a bespoke join, not a streaming loader. Real work, not a one-line preset entry.

---

## 3. Staged: the `agentic_xl` preset

```
node ./bin/baffle.js forge distill --preset agentic_xl --teachers <pool> --count <n>
```

| Repo | Weight |
|---|---|
| nvidia/Nemotron-SFT-Agentic-v2 | 0.26 |
| Agent-Ark/Toucan-1.5M | 0.24 |
| neulab/agent-data-collection | 0.14 |
| voxozi/agentforge-multiturn-toolcall | 0.12 |
| NousResearch/hermes-function-calling-v1 | 0.10 |
| Salesforce/xlam-function-calling-60k | 0.08 |
| Alibaba-NLP/ZeroSearch_dataset | 0.06 |

Leads with the two million-trajectory corpora, keeps the high-signal error-recovery and
strict-schema sets as seasoning, adds deep-research search loops at the tail. Existing `balanced` /
`agentic` / `general` presets are untouched.

---

## 3b. Staging and scrubbing (added 2026-12-02, after this handoff)

Next-session item 1 is now a flag rather than a procedure:

```
node ./bin/baffle.js forge distill --preset agentic_xl --stage-only --count 200
```

`--stage-only` (alias `--seeds-only`) runs the CPU half of the pipeline and stops: HF pull →
sentinel scrub → perturb → dedupe → write `~/.baffle/forge_data/staged_seeds.jsonl`. No teacher
container is dispatched, no `_perturbed_prompts_batch.jsonl` is written, `sft_distilled.jsonl` is
untouched. Override the destination with `--out-staged <file>`.

It prints the **realized** mixture — seeds actually produced per repo — not the configured weights.
Any configured source that yielded zero rows is listed separately and the command **exits 1**, which
is the silent-shortfall failure `pathclear` structurally cannot catch (reachability ≠ parseability).

Scrubbing is not a separate step. `perturbSeedPrompt` runs `SentinelSanitizer{level:'pii'}` over
every seed turn before the seed is written anywhere, so `staged_seeds.jsonl` is already free of live
keys, emails, and account IDs. Teacher completions are scrubbed again on the way back in
`scoreDistillCandidate`, which rejects any completion failing `scanForRawSecrets`. Sentinels are
idempotent: an already-scrubbed `@sym:*` / `@vault:*` token passes through a second scrub unchanged.
Staging is deterministic — same seed in, same `seedId`, same perturbation mode, same text.

## 4. Next session

1. ~~Smoke the preset before spending teacher GPU time.~~ **Done** — see §3b. Still worth *reading*
   200 staged seeds by eye once; the exit code only proves non-zero yield, not quality.
2. **Re-run `forge bench --models ergo`** to validate the KV cache fix and get a true 512-token
   comparison (`[HIT CAP]` now marks truncated runs).
3. **Fix TTFT measurement** — don't count the synthetic think-boundary as first content.
4. **Optional:** `--models ergo@8xb200`. Amazon advertises 400+ tok/s on Bedrock; 78 single-stream
   on 4 GPUs with 1.88× concurrency is plausibly a concurrency ceiling, not a kernel ceiling.
5. **Optional:** `SALT-NLP/SWE-chat` via a parquet join, if interactive SWE dialogues are worth it.

## Test status

**187/187 passing** (17 files), up from 179 at session start. New: 5 dataset-schema contracts,
2 bench token-cap regressions, 1 teardown `-y` regression.