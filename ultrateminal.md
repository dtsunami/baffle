# UltraTerminal Post-Training & Baffle Harness Pipeline Specification

## 1. Objective & Why UltraTerminal Replaces Synthetic SFT (`CP-4` Lessons)

Configure an end-to-end execution-verified post-training and benchmarking pipeline (Disaggregated AsyncGRPO / CISPO RFT + verified trajectory distillation) using `harness-hub/UltraTerminal` (`4,923` Harbor-formatted terminal tasks) inside **`baffle` (`bf_ops` + `tx` + `boost` + `shard`)**.

### Post-Mortem Guardrails Learned from `ds1214_agent_sft_v1`
1. **No Synthetic Template Memorization:** `ds1214_agent_sft_v1` regressed stock `DeepSeek-V4.1-Flash-1214` (`96.7%` $\rightarrow$ `90.0%` on Extended, `100%` $\rightarrow$ `75.0%` on Frontier Solo) because `93.6%` of its 4,000 rows were synthetic 12-module clones trained for `250` steps (`loss_ema -> 0.102`), breaking `<think>` length calibration. UltraTerminal replaces synthetic clones with **real `@sha256:` Docker workspaces and private `tests/test.sh` binary grading** where stock models have genuine headroom (`0 < pass_rate < 1`).
2. **Precision & Scaling Invariants (`4×B200` `1214`):**
   * **Weights:** Keep `load_in_4bit=False` (16-bit `torch.bfloat16` on all dense MLA projections, early dense MLPs, MoE `shared_experts`, norms, and embeddings; native frozen **MXFP4** on the `384` routed MoE experts/layer; frozen `189 GiB` `Engram` tables in pinned DDR5).
   * **Gentler LoRA Coupling (`alpha / r = 1.0`):** Use `r=32, lora_alpha=32` (`eff_batch = 16..32`, `lr = 5e-6`), preserving `1214`'s natural `<think>` deliberation rather than overwriting CoT with canned stubs.
   * **Zero Punica Serving Tax:** vLLM's dynamic `--enable-lora` Triton hooks cut `4×B200` throughput by `2.3×` (`B=1`) to `5.6×` (`B=128`: `2,606` $\rightarrow$ `466 tok/s`). Always evaluate/rollout stock `1214` natively, and merge winning LoRA deltas offline into the BF16/FP8 dense MLA + `shared_experts` tensors (hardlinking untouched MXFP4 expert shards on `baffle-hf-cache`) before production serving.
3. **Active Runtime Protections (Already Live in `baffle`):**
   * `BaffleVllmLogitsProcessor` (`--logits-processors baffle_modal.protocol_logits:BaffleVllmLogitsProcessor`) enforces Rule A (no inline `\n` in JSON `"old"/"new"/"text"/"code"`), Rule B (`@NAME` fence lock), Rule C (soft `</think>` hazard ramp), and Rule D (`@sym:*` / `@vault:*` trie guard).
   * `src/harness/boost.js` prevents fast read-only scouts from triggering `earlyConsensusCancel` or outvoting verified CoW `mutation` clusters on edit prompts.
   * `src/baffle/modal_ephemeral.js` enforces a `75%` `<think>` token ceiling with KV-cached Pass-2 continuation (`prefill_thinking`) and `tail_turn_mode` parity.

### Target Hardware & Model Tiers
* **Tier 1 (`1×B200` / `1×B300` — `180–288 GiB` VRAM):** `27B–65B` dense, hybrid, or MoE models (`BAAI/AREX-2` / `Qwen3.8-27B`, `Qwen/Qwen3.6-35B-A3B`, `ricursiveAI/Ripple-65B-Preview`).
* **Tier 2 (`4×B200` — `712 GiB` VRAM + `384–512 GiB` DDR5):** Frontier MoE (`deepseek-ai/DeepSeek-V4.1-Flash-1214`).

---

## 2. Daily-Driver Transition (`davai` $\rightarrow$ `baffle`) & Legacy Transcript Harvesting

Switching daily engineering work from `davai` (`da_ops`) to `baffle` (`bf_ops` + `--code-mode` + `--agentic boost`) preserves **100% of historical `davai` transcripts** (`~/.davai/sessions/` and `~/.baffle/imported_sessions/davai/`) as first-class `bf_ops` + `tx` training data and 20% anti-forgetting replay during UltraTerminal RL/RFT:

1. **Permanent Non-Pruning Archival (`--archive-davai`):**
   * `davai` prunes `~/.davai/sessions/` on startup (`keep = 100, days = 30`).
   * Running `node .\bin\baffle.js forge dataset --archive-davai` (or `/forge dataset --archive-davai` in the Baffle REPL) scrubs all local `~/.davai/sessions`, `~/.davag/sessions`, and `~/.blenderbot/sessions` through `SentinelSanitizer` (`pii` + API keys + private URLs $\rightarrow$ `@sym:*`) and archives them permanently into `~/.baffle/imported_sessions/<harness>/` (`baffle` never auto-deletes `imported_sessions` or `~/.baffle/sessions`).
2. **Full-Fidelity `davai` Transcript Normalization (`src/forge/multi_harvest.js` + `src/forge/dataset.js`):**
   * **`--resume` Chain Stitching:** Automatically resolves `{"type":"resume","id":"<parent>"}` headers across sessions so `"continue"` continuation sessions inherit their full multi-turn file-read context instead of starting as orphan fragments.
   * **`paste` & Operator Events:** Preserves `{"type":"paste"}` terminal/log pastes (`[paste#1]`), `ops-rejected`, `parse-error`, `operator-shell`, `operator-tx`, and `native-calls` in exact causal order.
   * **Gemini Thought-Leak Recovery:** Splits historical `<ctrl94>...<ctrl95>`, `sthought\n`, `düşünceler\n`, and `{% endraw %}` leaks out of `ev.text` into clean `reasoning_content` + pure `bf_ops` / prose targets.
   * **`da_ops` + `tx` $\rightarrow$ `bf_ops` + `tx` Unification:** Translates `da_ops` / `--davai:ID--` / `da_results` (including multi-file Copy-on-Write `tx` sessions!) into canonical `bf_ops` / `--baffle:ID--` / `bf_results` under `BAFFLE_SYSTEM_PROMPT` (`codeMode: true`), while still emitting native `64k` `da_ops` trajectories to `sft_tx_64ctx.jsonl` (pass `--keep-davai-dialect` only if training a dedicated `da_ops` bridge adapter).

---

## 3. Dataset Ingestion & Filtering Rules (`harness-hub/UltraTerminal`)

Load the dataset from Hugging Face (`harness-hub/UltraTerminal`, snapshot `5c40b497d359`). **Do not train on unfiltered rows.**

### Mandatory Exclusions
1. **Held-out eval:** Exclude `pool == "dev_panel_100"` and `usage == "held_out_eval"` (these lack `solution/` and are strictly reserved for held-out evaluation).
2. **Quarantined / Inadmissible rows:** Exclude `training_admissible is False` (`coding_baseline`, `quarantine_unsolved`).
3. **Noisy / Fragile Tasks:** Parse `source_record_json` and drop:
   * `brittle_verifier_flag == True` (6 tasks)
   * `crashes_fix_binary_flag == True` (12 tasks)
   * `strict_offline_ready == False` (4 train/val SETA tasks requiring `apt` internet access during setup, unless the runner explicitly permits egress during build).
4. **Missing Images (when runner uses prebuilt `@sha256:` images):** Exclude rows where `docker_image is None` (215 legacy `coding` tasks). All `2,326` `hard` tasks ship pinned `@sha256:` images.

### Difficulty & Split Hygiene
* **GRPO Informativeness:** Filter `source_record_json["rl_informative"] is True` (or run a $K=4$ baseline pass with the target model and keep strictly mixed-outcome tasks where $0 < \text{pass\_rate} < 1$).
* **Group-Aware Splitting (`0` Repo Leakage):** Partition internal validation sets by `source_record_json["split_group_id"]` (falling back to `source_group` for Cedar) so shared repositories, ARVO C/C++ projects, and Kaggle datasets never leak across `ut_train_manifest.jsonl` and `ut_val_manifest.jsonl`.

### Reference Manifest Builder (`scripts/filter_ultraterminal.py`)
```python
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset

SNAPSHOT_REV = "5c40b497d359"

def export_ultraterminal_manifests(
    out_dir: str = "eval_sweep/ultraterminal",
    splits: tuple[str, ...] = ("hard", "knowledge_work", "cyber", "coding"),
    val_group_pct: int = 10,
) -> dict:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dev_panel_rows = []
    grouped_train_candidates = defaultdict(list)
    seen_dev_ids = set()

    for split_name in splits:
        ds = load_dataset("harness-hub/UltraTerminal", split=split_name)
        for row in ds:
            tid = str(row.get("task_id") or row.get("id") or "")
            meta = json.loads(row["source_record_json"]) if row.get("source_record_json") else {}

            # 1. Capture held-out dev_panel_100 strictly for evaluation
            if row.get("pool") == "dev_panel_100" or row.get("usage") == "held_out_eval":
                if row.get("pool") == "dev_panel_100" and tid not in seen_dev_ids and row.get("docker_image"):
                    seen_dev_ids.add(tid)
                    dev_panel_rows.append({**dict(row), "_split": split_name, "_meta": meta})
                continue

            # 2. Enforce mandatory training exclusions
            if row.get("usage") == "quarantine_only" or row.get("training_admissible") is False:
                continue
            if row.get("docker_image") is None:
                continue
            if meta.get("brittle_verifier_flag") or meta.get("crashes_fix_binary_flag"):
                continue
            if meta.get("strict_offline_ready") is False:
                continue
            if split_name == "hard" and meta.get("rl_informative") is not True:
                continue

            group_key = str(meta.get("split_group_id") or meta.get("source_group") or tid)
            grouped_train_candidates[group_key].append({**dict(row), "_split": split_name, "_meta": meta})

    # 3. Deterministic group-disjoint Train / Val split
    train_rows, val_rows = [], []
    train_groups, val_groups = set(), set()
    for g_key, items in sorted(grouped_train_candidates.items()):
        bucket = int(hashlib.sha256(g_key.encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < val_group_pct:
            val_groups.add(g_key)
            val_rows.extend(items)
        else:
            train_groups.add(g_key)
            train_rows.extend(items)

    assert train_groups.isdisjoint(val_groups), "FATAL: split_group_id leaked across train and val!"

    for fname, rows in (
        ("ut_dev_panel_100.jsonl", dev_panel_rows),
        ("ut_train_manifest.jsonl", train_rows),
        ("ut_val_manifest.jsonl", val_rows),
    ):
        with open(out_p / fname, "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "dev_panel_100": len(dev_panel_rows),
        "train_tasks": len(train_rows),
        "val_tasks": len(val_rows),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "group_overlap": len(train_groups & val_groups),
    }
    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    export_ultraterminal_manifests()
```

---

## 4. Disaggregated Modal + Harbor Sandbox Architecture (Zero Docker-in-Docker on GPU Nodes)

Each Harbor task bundle contains:
* `task.toml`: Timeouts, CPU/RAM limits, `network_mode`, and `[environment] docker_image` (`@sha256:...`).
* `instruction.md`: Prompt given to `baffle`.
* `environment/`: Initial workspace files.
* `tests/test.sh`: Private grading suite (**never mounted during Phase 1**).
* `solution/`: Oracle reference (`solve.sh`, `patch.diff`, or `poc.bin` — **never mounted during Phase 1**).

### Disaggregated 3-Plane Topology on Modal
1. **Plane 1 — Dedicated Inference GPU Node (`4×B200` `ephemeral_vllm.py` for `1214`, or `1×B200` for Tier 1):**
   * Runs `vllm serve` (`TP=4`, `--max-num-seqs 128`, `--logits-processors baffle_modal.protocol_logits:BaffleVllmLogitsProcessor`, `baffle_deepseek_v41.jinja` with `tools=[]` and `DEFAULT_BAD_WORDS` blocking `<｜DSML｜>`).
   * **Never colocate `1214` vLLM and HF/PEFT training in VRAM simultaneously** (`301 GiB` vLLM + `468 GiB` trainer > `712 GiB` HBM3e). Time-slice cleanly: run parallel rollout wave $\rightarrow$ tear down / sleep vLLM $\rightarrow$ run 8-step LoRA update.
2. **Plane 2 — Parallel `modal.Sandbox` Harbor CPU Pool (`64–128` Workers, `$0` GPU Stall):**
   * Spawns isolated container sandboxes directly from the pinned digest: `modal.Image.from_registry(row["docker_image"])`.
   * **Strict Zero-Leakage Mount:** Materializes **only** `instruction.md` and `environment/` inside `/workspace`. `tests/` and `solution/` remain strictly on the host/verifier orchestrator so `grep`/`find`/`tx` inside the agent container can never see grading scripts.
   * **Network Enforcement:** Sets `block_network=True` whenever `task.toml` specifies `network_mode = "no-network"` (`2,157` hard tasks); allows container-local loopback (`127.0.0.1`) for local service tasks (`65` hard tasks).
   * **Exact `baffle` Harness Parity (`bf_ops` + `tx` + `shell`):** Runs the exact `baffle` prompt (`codeMode: true`) and `bf_ops` parser/executor (`read`, `write`, `replace`, `list`, `glob`, `grep`, `tx`, plus non-interactive container-jailed `shell` with per-command timeout from `task.toml`), keeping slow C++ ASan/MSan builds and `iverilog` simulations 100% off the GPU clock.
3. **Plane 3 — Two-Phase Privileged Verifier & `void` Masking:**
   * After Phase 1 terminates (`end_turn` prose convergence, `max_turns = 30`, or timeout), Phase 2 copies the mutated workspace state into a clean verifier sandbox, injects `tests/test.sh`, and executes it to emit binary reward $r \in \{0.0, 1.0\}$.
   * **Infrastructure vs. Agent Failure (`void` Exclusion):** Modal Sandbox transport glitches, registry pull timeouts, or E2EE tunnel drops are tagged `status = "void"` (never `0.0`) and **excluded** from GRPO/CISPO group-advantage normalization.

### Rollout & Harness Hyperparameters (§4 Critical Ceilings)
* **Never cap `max_tokens` at `8192`:** Long-horizon terminal tasks suffer severe `<think>` + payload truncation below `24k`.
  * `max_tokens` (per turn): `24576` to `32768` (`autoThinkCap` reserves `>= 25%` for post-`</think>` `bf_ops`)
  * `max_turns`: `25` to `35` (default `30`)
  * `temperature`: `0.7` to `1.0` during `K`-way RL exploration (`0.2` for `dev_panel_100` Solo eval)
  * `rollouts_per_prompt (K)`: `4` to `8`

---

## 5. Hardware & Training Recipes

### Tier 1: `27B–35B` Models on `1×B200` / `1×B300` (`180–288 GiB` VRAM)
* **Targets:** `BAAI/AREX-2` (`Qwen3.8-27B` 3:1 Gated DeltaNet hybrid) or `Qwen/Qwen3.6-35B-A3B`.
* **Precision & Adapter:** `bf16` base weights (`~55–70 GiB`) + BF16 LoRA (`r=32, lora_alpha=64`, all linear targets) + `8-bit AdamW` + activation checkpointing.
* **Batching & Early-Stop Cadence:** $K = 8$ rollouts/task, `eff_batch = 16–32`, evaluate `ut_val_manifest.jsonl` / `dev_panel_100` **every 8 steps** (curated `<300`-task pools peak at **`16–24` steps** before overfitting).

### Tier 2: `DeepSeek-V4.1-Flash-1214` (`763B` MoE) on `4×B200` (`712 GiB` VRAM + `512 GiB` DDR5)
* **Time-Sliced Execution RFT / CISPO (`--no-dpo`) $\rightarrow$ Self-OPD:**
  1. **Phase A (Rollout Wave on `4×B200`):** `vllm serve` (`TP=4`, native BF16/FP8 + MXFP4 experts, `B=128`, `BaffleVllmLogitsProcessor` ON) drives $K = 4..8$ `bf_ops` trajectories per task across `128` concurrent `modal.Sandbox` Harbor containers.
  2. **Informative Group Sieve + Replay Blend:** Keep strictly informative tasks ($0 < \text{pass\_rate} < 1$, `status != "void"`), score winning trajectories by binary `test.sh` pass + turn/KV efficiency:
     $$R(\tau) = R_{\text{test.sh}}(\tau) - 0.02 \cdot \max(0, \text{turns} - \text{turns}_{\min}) - 0.02 \cdot \frac{\text{obs\_bytes}}{8192}$$
     Blend `80%` UltraTerminal winners with `20%` harvested `baffle` + `davai` (`sft_trajectories.jsonl`) multi-turn engineering replay so local Windows/POSIX repo editing & sentinel hygiene stay sharp.
  3. **Phase B (Surgical 8-Step LoRA Burst on `4×B200`):** `forge_trainer.py` (`load_in_4bit=False`, `Engram` pinned in `512 GiB` DDR5, `384` routed MXFP4 experts frozen, BF16 LoRA `r=32, lora_alpha=32` [`alpha/r = 1.0`] on MLA + dense/shared-expert linears, `eff_batch = 16`, `lr = 5e-6`, `--cot keep` with natural `<think>` preserved).
  4. **Offline Dense-Pathway Merge (Zero Punica Tax):** Merge winning LoRA weights into the BF16/FP8 MLA + `shared_experts` safetensors on `baffle-hf-cache` while hardlinking untouched MXFP4 expert shards, restoring full `246 tok/s` (`B=1`) and `2,600+ tok/s` (`B=128`) decode speed.

---

## 6. Path-Clear Protocol (`UT-PC-0` $\rightarrow$ `UT-PC-5`): `$0` CPU Gates Before GPU Spend

Never boot a `$29.96/hr` `4×B200` rollout or training job until **`UT-PC-0` through `UT-PC-3` exit `0`**.

### `UT-PC-0` — Fleet Hygiene & HuggingFace Reachability Gate (`$0` CPU, `~15s`)
Verifies `0` orphan Modal GPU containers are active and probes `harness-hub/UltraTerminal` + Tier-1/Tier-2 model repos:
```powershell
cd G:\dfstar\baffle

# 1. Confirm 0 stray Modal GPU containers active
node .\bin\baffle.js model list

# 2. Probe UltraTerminal dataset + Tier-1 / Tier-2 checkpoints on HuggingFace ($0 HTTP probe)
node .\bin\baffle.js forge pathclear `
  --teachers deepseek-v4.1-flash-1214,arex-2,qwen3.6-35b-a3b `
  --datasets harness-hub/UltraTerminal `
  --no-profiles
```
* **Pass Criteria:** `0` active Modal apps; `harness-hub/UltraTerminal` and all 3 model repos report `✓ ok` (`0` missing, `0` blocked gates).

### `UT-PC-1` — Legacy `davai` Transcript Archival & Harness Regression Gate (`$0` Local CPU, `~15s`)
Archives all local `~/.davai/sessions` permanently into `~/.baffle/imported_sessions/davai/` (sentinel-scrubbed), builds the unified `bf_ops` + `tx` replay corpus, and runs the 31-suite Vitest + Python FSM/Jinja gates:
```powershell
cd G:\dfstar\baffle

# 1. Archive & scrub all ~/.davai sessions + synthesize unified bf_ops/tx replay dataset
node .\bin\baffle.js forge dataset --archive-davai

# 2. Run full CPU unit + Python AST/FSM/Jinja parity suite (31 suites)
npx vitest run
```
* **Pass Criteria:** `archived` + `already archived` covers 100% of `~/.davai/sessions`; `0` raw-secret leaks; `31/31` test suites pass (`BaffleVllmLogitsProcessor` Rules A–D, Boost read-only scout guard, `--resume` stitching, and `PC-1`/`PC-3` template checks green).

### `UT-PC-2` — Manifest Filtering & `split_group_id` Zero-Leak Audit (`$0` CPU, `~45s`)
Runs `scripts/filter_ultraterminal.py` to export `ut_dev_panel_100.jsonl`, `ut_train_manifest.jsonl`, and `ut_val_manifest.jsonl`:
```powershell
cd G:\dfstar\baffle
.\.venv\Scripts\python.exe .\scripts\filter_ultraterminal.py
```
* **Pass Criteria:**
  * `group_overlap == 0` between `ut_train_manifest.jsonl` and `ut_val_manifest.jsonl`.
  * `0` rows in `ut_train_manifest.jsonl` with `pool == "dev_panel_100"`, `usage in ("held_out_eval", "quarantine_only")`, `training_admissible == False`, `docker_image == None`, `brittle_verifier_flag == True`, or `crashes_fix_binary_flag == True`.
  * `ut_dev_panel_100.jsonl` contains all `100` held-out benchmark tasks with pinned `@sha256:` images.

### `UT-PC-3` — Harbor Sandbox Isolation: `No-Op` (`0.0`) vs. `Oracle` (`1.0`) Gate (`~$0.10` CPU Sandbox, `$0` GPU, `~2 min`)
Before touching a GPU, validate the 2-phase Modal CPU Harbor runner on 5 stratified tasks (`2 hard`, `1 cyber`, `1 coding`, `1 knowledge_work`):
* **Assertions (Hard Fail on Any Miss):**
  1. **Zero Grading Leakage:** Inside the Phase-1 agent sandbox, `/tests`, `/solution`, and `*test.sh*` do **not** exist anywhere on the mounted filesystem.
  2. **Network Jail:** On `network_mode == "no-network"` tasks, outbound socket/DNS probes fail immediately while `127.0.0.1` loopback works on local-service tasks.
  3. **Verifier Calibration:** A dummy `No-Op` agent scores **`0.0` on `5/5`** tasks, and an `Oracle` rollout applying `solution/solve.sh` (or `patch.diff`) scores **`1.0` on `5/5`** tasks (`0` `void` errors).

### `UT-PC-4` — Held-Out `dev_panel_100` Stock Baseline (`Tier 1` & `Tier 2` Stock `1214`, `~15–25 min` GPU)
Lock the true pre-RL scoreboard on `ut_dev_panel_100.jsonl` (`max_tokens=24576`, `max_turns=30`, `BaffleVllmLogitsProcessor` enabled, **no LoRA attached**):
1. **Tier 1 (`1×B200`):** `BAAI/AREX-2` / `Qwen3.6-35B-A3B` (`Solo` @ `T=0.2`).
2. **Tier 2 (`4×B200`):** Stock `deepseek-v4.1-flash-1214` (`Solo` @ `T=0.2` and `Boost B=16..32` on multi-modal turns).
* **Pass Criteria:** Infrastructure `void` rate **`< 2.0%`**; `0` `<｜DSML｜>` leaks; establishes baseline Pass@1, median turns-to-solve, and token burn per task; `node .\bin\baffle.js model teardown` confirms `0` containers post-eval.

### `UT-PC-5` — 8-Step Burst Training & Early-Stop Loop (`Every 8 Steps` `ut_val` / `dev_panel_100` Gate)
1. Harvest $K = 4..8$ rollouts (`temp = 0.85, max_tokens = 24576, max_turns = 30`) on a 200-task stratified batch of `ut_train_manifest.jsonl`; retain strictly informative tasks ($0 < \text{pass\_rate} < 1$, non-`void`) + `20%` `sft_trajectories.jsonl` replay.
2. Run **8-step bursts** (`--steps 8`, then `--resume --add-steps 8` up to `24–32` steps max):
   ```powershell
   node .\bin\baffle.js forge train -m deepseek-v4.1-flash-1214 `
     --adapter ds1214_ut_rft_v1 `
     --sft-file .\eval_sweep\ultraterminal\ut_rft_round1_blend.jsonl `
     --rank 32 --grad-accum 16 --ctx 32k --steps 8 --lr 5e-6 --cot keep --no-dpo `
     --gpu 4xb200

   node .\bin\baffle.js model teardown
   ```
3. Gate every 8-step checkpoint on `ut_val_manifest.jsonl` / `dev_panel_100`: promote **only** if held-out Pass@1 strictly exceeds `UT-PC-4` stock baseline without increasing median token burn or regressing `baffle forge eval A1 --extended`.

---

## 7. Execution Checklist
- [x] Fix `CP-4` post-mortem bugs (`BaffleVllmLogitsProcessor` wired into `vllm serve`, Boost read-only scout preemption guard, Solo `75%` `<think>` cap + `tail_turn_mode` parity, `1214` `alpha/r = 1.0` + `eff_batch = 16`).
- [x] Harden `davai` $\rightarrow$ `baffle` transcript archiver & harvester (`--archive-davai`, `--resume` parent stitching, `paste` preservation, Gemini `<ctrl94>`/`sthought` split, `da_ops`+`tx` $\rightarrow$ `bf_ops`+`tx` unification).
- [ ] Run `UT-PC-0` & `UT-PC-1` (`baffle forge pathclear --datasets harness-hub/UltraTerminal` + `baffle forge dataset --archive-davai`).
- [ ] Implement `scripts/filter_ultraterminal.py` and pass `UT-PC-2` (`group_overlap == 0`, `ut_dev_panel_100.jsonl` exported).
- [ ] Implement 2-phase Modal CPU Harbor sandbox runner (`src/forge/ultraterminal.js` + `baffle_modal/harbor_runner.py`) and pass `UT-PC-3` (`5/5` `No-Op == 0.0`, `5/5` `Oracle == 1.0`, `0` `/tests` or `/solution` leakage).
- [ ] Run `UT-PC-4` stock baseline on `ut_dev_panel_100.jsonl` (`Tier 1` `1×B200` + `Tier 2` `4×B200` stock `1214`).
- [ ] Execute `UT-PC-5` informative-group rollout harvest + 8-step gated bursts with offline dense-pathway LoRA merge.