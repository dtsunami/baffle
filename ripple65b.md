# `baffle forge` Post-Training Plan: `ricursiveAI/Ripple-65B-Base-Preview`

End-to-end engineering plan to adapt `baffle forge` from instruct-model LoRA tuning (`Inkling-2-Mini`, `BAAI/AREX-2`) to full **Base $\to$ ChatML + `bf_ops` Post-Training** on **`ricursiveAI/Ripple-65B-Base-Preview`**.

---

## 1. Target Checkpoint Physics & Architectural Delta

| Property | `ricursiveAI/Ripple-65B-Base-Preview` | Impact on `baffle forge` |
|---|---|---|
| **Parameters & Precision** | `65B` dense Transformer, `BF16` (`~130 GB` on disk) | Exceeds `RTX-PRO-6000` (`96 GiB`) in BF16; fits **natively in BF16 on `1×B200` (`180 GiB`)** for LoRA training, or `RTX-PRO-6000` via 4-bit QLoRA (`~36 GiB` weights). |
| **Pretraining State** | `12T` text + code tokens @ `8K` seq len; **zero midtraining, zero SFT, zero ChatML turns** | Cannot train on `~2,000` `bf_ops` trajectories alone without narrowing general intelligence or failing turn-stopping (`<|im_end|>`). Requires a **2-stage curriculum (General SFT + Sovereign `bf_ops` SFT/cDPO)** and explicit special-token/embedding handling. |
| **Topology** | Thin-and-deep (`80` layers, `d_model = 5120`), overprovisioned heads, **Sliding Window Attention (SWA) + Global NoPE**, FFN activation clipping, value residuals | Custom architecture (`custom_code` / `--trust-remote-code`). SWA + Global NoPE means KV cache is far smaller than Llama-70B and natively extrapolates to `1M` context once trained past `8K`. |
| **Serving Target** | `2×B200` (`BF16`, `250 tok/s` @ `batch=8`) or **`1×B200` / `1×RTX-PRO-6000` (`NVFP4` ~32.5 GB / `FP8` ~65 GB)** | Post-merge `NVFP4` or `FP8` quantization lets a single `1×B200` (`180 GiB`) or `1×RTX-PRO-6000` (`96 GiB`) serve the tuned checkpoint with massive KV headroom. |

---

## 2. Where `baffle forge` Needs Extensions for a Pure Base Model

`baffle forge` (`baffle_modal/forge_trainer.py`, `baffle_modal/ephemeral_vllm.py`, `src/forge/dataset.js`) already solves live telemetry, rolling 50-step checkpoints, response-only loss masking, `cDPO` margin-guard early stopping (`dpo_max_margin = 4.0`), and offline Modal Volume staging. Starting from **Ripple-65B-Base** introduces **five base-model-specific requirements**:

1. **Custom Modeling Code (`trust_remote_code=True`):**
   - `Ripple-65B-Base-Preview` uses custom `ricursive` modeling files (FFN clipping, value residuals, global NoPE).
   - Both `FastModel.from_pretrained(...)` / `AutoModelForCausalLM.from_pretrained(...)` in `forge_trainer.py` and `vllm serve` in `ephemeral_vllm.py` must pass `trust_remote_code=True` / `--trust-remote-code`.
   - Because Unsloth's custom Triton patches target known `model_type` families, `forge_trainer.py` needs a clean fallback path to standard `AutoModelForCausalLM(..., attn_implementation="sdpa" | "flash_attention_2", torch_dtype=torch.bfloat16, trust_remote_code=True)` + `peft.get_peft_model` when `FastModel` does not recognize `ricursive` natively.
2. **ChatML Special Token Verification & Embedding Training (`embed_tokens` + `lm_head`):**
   - Target Jinja chat template:
     ```jinja
     {% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}
     ```
   - **Critical check in `baffle forge inspect`:** Verify whether `<|im_start|>` and `<|im_end|>` already exist as single atomic IDs in Ripple's vocabulary:
     - **Case A (Present as unused/reserved special tokens in vocab):** Map `tokenizer.eos_token = "<|im_end|>"`, `pad_token` safely, and **include `embed_tokens` and `lm_head` in `modules_to_save` (or LoRA targets)** during Stage 1 SFT. Even when token IDs exist in a base tokenizer, their embedding/unembedding rows received near-zero gradient updates during raw web pretraining!
     - **Case B (Missing or split into subwords):** Add `["<|im_start|>", "<|im_end|>"]` via `tokenizer.add_special_tokens`, call `model.resize_token_embeddings(len(tokenizer))`, initialize new rows to the **mean of existing embeddings** (`E[:-2].mean(dim=0)`), and add `modules_to_save=["embed_tokens", "lm_head"]`.
   - Set `generation_config.eos_token_id` to `[tokenizer.convert_tokens_to_ids("<|im_end|>"), orig_eos_id]` so the model stops cleanly at turn boundaries instead of hallucinating `<|im_start|>user`.
3. **Strict Assistant-Only Loss Masking Including `<|im_end|>`:**
   - `detect_response_delimiters` in `baffle_modal/model_specs.py` already matches `("<|im_start|>user\n", "<|im_start|>assistant\n")`.
   - Verify in `inspect_only` mode that masked `labels` keep `-100` on `system`, `user`, and `bf_results` blocks, and supervise every assistant token **through `<|im_end|>\n` inclusive**.
4. **Sequence Length Extension (`8K` Pretrain $\to$ `32K–64K` Agentic Context):**
   - Ripple-65B-Base was pretrained at `8,192` sequence length, while real `baffle` / `davai` transcripts span `16K–64K` tokens.
   - Because Ripple uses **Global NoPE + SWA** (no RoPE frequency base to blow up out-of-distribution, or minimal RoPE scaling on SWA layers), mixing `16K–32K` multi-turn trajectories directly into SFT adapts its global NoPE attention distribution past `8K`.
5. **NVMe Staging Budget for `~130 GB` BF16 Checkpoints:**
   - `run_lora_training` already provisions `ephemeral_disk=524288` (`512 GiB` NVMe), which comfortably holds `/tmp/local_model_nvme` (`130 GB`) + merged output (`130 GB`).
   - In `ephemeral_vllm.py`, ensure `ephemeral_disk` is bumped when staging `>50 GB` single-node checkpoints to `/tmp/model_nvme` (or stream directly from `/cache` when `tp_size >= 2`).

---

## 3. Data Strategy: Blending Distilled Logs + Open General SFT

Because `Ripple-65B-Base-Preview` has **zero midtraining or synthetic QA**, training exclusively on harness logs would create a brittle syntax specialist. Conversely, ChatML is clean enough that **~100K–140K total examples (`30/70` Sovereign/General blend)** is sufficient with high-rank LoRA (`r=64, alpha=128`).

### Target Mixture (`~120,000` SFT Conversations + `~8,000` cDPO Pairs)

| Slice | Share | Examples | Source & Distillation Pipeline | Purpose |
|---|---:|---:|---|---|
| **1. Harvested Multi-Harness Sovereign Trajectories** | `~10%` | `8K – 15K` | Existing `baffle forge dataset` harvester across `~/.baffle`, `~/.davai`, `~/.davag`, `~/.blenderbot` (sentinel-redacted, strict `scoreCompletion >= 1.0`, inline-JSON lifted to `--baffle:p1--`) | Ground-truth real engineering workflows, multi-turn `bf_ops` error recovery, exact `@vault:` / `@sym:` sentinel preservation. |
| **2. Distilled Chatbot & Agent Seed Logs** | `~20%` | `20K – 30K` | Replay your raw conversation/chatbot logs as **user/system prompt seeds** through a frontier teacher (`DeepSeek-V4.1` / `Claude` / `GPT`), wrapping assistant turns in target ChatML (`<|im_start|>...<|im_end|>`) and `bf_ops` where applicable (`35%+` `3+` turn dialogues + `16K–32K` long-context seeds) | Locks in desired chatbot persona, custom system-prompt obedience, prose conciseness, and multi-turn stability past Turn 3. |
| **3. Open-Source General, Code & Reasoning SFT** | `~70%` | `80K – 95K` | Curated HF mix normalized to **identical ChatML** (strip `<think>` tags if training non-thinking mode, or standardize `<think>...</think>` if keeping deliberative CoT):<br>• `allenai/tulu-3-sft-mixture` (instruction following, refusals, precise constraints)<br>• `open-thoughts/OpenThoughts-114k` / code & math subsets<br>• `HuggingFaceTB/smoltalk` / multi-turn chat & summarization | Replaces missing midtraining/instruct phase; preserves Ripple-65B's `12T`-token pretrain coding, math, and general world knowledge. |
| **4. Contrastive 8-Way `cDPO` Pairs** *(Stage 3)* | — | `5K – 10K` | `dpo_pairs.jsonl` from `src/forge/dataset.js` (`native-tool-bleed`, `inline-json-escaping`, `unclosed-payload`, `hallucinated-field`, `hesitant-prose-no-op`, + base-model **`missing-im-end-runon`** negative!) | Sharpens `bf_ops` Pass@1 to `100%` and kills vendor `<tool_call>` bleed and base-model turn run-on. |

> **Important CoT Decision Before Distilling:**
> Decide upfront whether `ripple-65b-bf` will run as a **direct non-thinking assistant** (`<|im_start|>assistant\n<prose/bf_ops><|im_end|>`, fastest TTFT) or a **deliberative `<think>` model** (`<|im_start|>assistant\n<think>\n...\n</think>\n...<|im_end|>`, parsed via `--reasoning-parser qwen3` / `deepseek_r1`). Never mix unmarked CoT and stripped-CoT inconsistently across the `70%` open SFT and `30%` distilled slices.

---

## 4. Hardware & Compute Plan on Modal (`baffle-forge-ephemeral`)

### Why `1×B200` (`180 GiB` HBM3e, `$6.25/hr`) or `2×B200` Beats 4-Bit QLoRA for Base Post-Training
- **16-Bit BF16 LoRA (`load_in_4bit=False`) on `1×B200` (`180 GiB`):**
  - `65B` BF16 weights = **`~130 GiB`**.
  - High-rank LoRA (`r=64, alpha=128` across `q/k/v/o/gate/up/down` + value-residual projections + `embed_tokens`/`lm_head` in `8-bit AdamW`) = **`~6–8 GiB`**.
  - Gradient checkpointing + FlashAttention/SDPA activations at `8K–16K` seq len (`batch=1, grad_accum=8`) = **`~18–26 GiB`**.
  - **Total Peak VRAM: `~156–164 GiB`** — fits on a **single `1×B200` (`178.4 GiB` usable)** with zero NF4 quantization noise and clean lossless `merge_and_unload()`!
  - For **`32K–64K` long-context Stage 2 SFT**, step up to **`2×B200` (`360 GiB`, FSDP / device-sharded)** or `4-bit QLoRA` on `1×B200` (`~35 GiB` weights + `140 GiB` activation headroom).
- **Preflight & Rapid DPO Burst Tier (`RTX-PRO-6000`, `96 GiB`, `$3.03/hr`):**
  - Use `--4bit` (`load_in_4bit=True`, `~36 GiB` NF4 weights) on `RTX-PRO-6000` for `<20s` `baffle forge inspect`, smoke runs, and `15–30` step Stage 3 `cDPO` ablations.

### Compute & Cost Estimate

| Stage | Objective | Dataset & Seq Len | Hyperparameters | Modal GPU & Est. Cost |
|---|---|---|---|---|
| **Stage 0: Cache & Inspect** | Pre-stage `130 GB` HF weights on CPU + verify ChatML tokens, custom modules & loss mask | `0` steps (`cache_only` + `inspect_only`) | — | CPU (`$0` GPU) + `2 min` `1×B200` (`~$0.25`) |
| **Stage 1: General + Seed ChatML SFT** | Teach ChatML turn structure, `<|im_end|>` stopping, general instruction following & reasoning | `~100K` packed sequences @ `max_seq_length = 8192` (`neftune_noise_alpha = 5`) | `LoRA r=64, α=128` + `modules_to_save=["embed_tokens","lm_head"]`, `lr=1e-4`, cosine, `eff_batch=32` (`~3,000` steps) | `1×B200` (`~4–6 hrs`, `~$25–$38`) or `4×B200` DDP (`~1.2 hrs`) |
| **Stage 2: Long-Context Sovereign `bf_ops` SFT** | Specialize on distilled chatbot logs + multi-harness `bf_ops` (`@NAME` payloads, sentinels) & extend `8K -> 32K` | `~25K` Sovereign + `10K` replay sequences @ `max_seq_length = 32768` | Resume Stage 1 adapter, `lr=3e-5`, cosine, `~800–1,200` steps | `1×B200` (`--4bit` or act-offload) or `2×B200` BF16 (`~$15–$25`) |
| **Stage 3: Margin-Capped `cDPO`** | Eliminate tool-bleed, inline JSON escaping, hesitant prose, and `<|im_end|>` run-on | `~8K` 8-way contrastive pairs @ `16384` | Branch `--from ripple65b_sft_v1`, `beta=0.25`, `dpo_lr=5e-6`, `label_smoothing=0.1`, `dpo_max_margin=4.0` (`~15–40` steps auto-stopped) | `1×B200` (`~12 min`, `~$1.25`) |
| **Stage 4: Merge + Quantize (`FP8` / `NVFP4`)** | Export BF16 merged checkpoint + single-GPU `FP8` (`~65 GB`) / `NVFP4` (`~33 GB`) serving shards | `merge_only` | `llm-compressor` / `torchao` FP8 dynamic or ModelOpt NVFP4 | `1×B200` (`~20 min`, `~$2.10`) |

---

## 5. Concrete Code Changes in `baffle`

### Phase A — Declarative Registry (`src/baffle/model_specs.js` & `baffle_modal/model_specs.py`)
1. Add aliases in both JS and Python `MODEL_ALIASES`:
   - `'ripple-65b': 'ricursiveAI/Ripple-65B-Base-Preview'`
   - `'ripple-65b-base': 'ricursiveAI/Ripple-65B-Base-Preview'`
2. Add `ModelFamilySpec("ripple_dense")` in `baffle_modal/model_specs.py`:
   - `default_load_in_4bit=False`
   - `min_vram_gib_for_16bit_lora=165.0` (uses native BF16 on `1×B200` `180 GiB`, auto-falls back to 4-bit QLoRA on `RTX-PRO-6000` `96 GiB` / `H200` `141 GiB`)
   - `trust_remote_code=True` *(new boolean field on `ModelFamilySpec`)*
   - `inject_chatml_template=True` *(new boolean field: applies exact ChatML Jinja template + `<|im_end|>` EOS binding when base `tokenizer_config.json` lacks a `chat_template`)*
   - `save_embed_and_lm_head=True` *(new boolean field: attaches `modules_to_save=["embed_tokens", "lm_head"]` when adapting a base checkpoint)*
   - `instruction_part="<|im_start|>user\n"`, `response_part="<|im_start|>assistant\n"`
   - `lora_target_modules`: populated dynamically from `baffle forge inspect -m ripple-65b` (standard `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` plus any custom value-residual projections discovered in `ricursive` layers)
   - `use_nightly_vllm=True`, `default_ctx_140g=131072` (when quantized FP8/NVFP4 on `1×B200`, or `32768` in raw `130 GB` BF16 on `1×B200`).

### Phase B — Base-Model Support in `baffle_modal/forge_trainer.py`
1. **ChatML Injection & Special Token Initializer (`_prepare_base_chatml_tokenizer`):**
   - If `family_spec.inject_chatml_template` and not `tokenizer.chat_template`, set the exact ChatML Jinja string.
   - Check `tokenizer.convert_tokens_to_ids("<|im_start|>")` and `"<|im_end|>"`. If either equals `unk_token_id` or splits into `>1` tokens on `tokenizer.encode("<|im_end|>", add_special_tokens=False)`:
     - Register via `tokenizer.add_special_tokens({"additional_special_tokens": [...]})`.
     - Resize embeddings and initialize new vectors to `input_embeddings[:-num_new].mean(dim=0)` (and `output_embeddings` likewise).
   - Set `tokenizer.eos_token = "<|im_end|>"` and update `model.generation_config.eos_token_id`.
2. **`trust_remote_code` + HF PEFT Fallback Loader:**
   - Pass `trust_remote_code=family_spec.trust_remote_code` to `FastModel.from_pretrained`.
   - Wrap `FastModel.from_pretrained` in a clean fallback to `transformers.AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True, torch_dtype=torch.bfloat16)` + `peft.get_peft_model(..., modules_to_save=["embed_tokens", "lm_head"])` + `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` so custom `ricursive` FFN-clipping / value-residual layers never break on Unsloth model-type dispatch.
3. **Sequence Packing & Volume-Backed Dataset Streaming (`--hf-dataset` / Volume JSONL):**
   - Currently `forge_trainer.py` uploads `sft_file` over gRPC (`sft_gz`), which is ideal for `5–30 MB` local `bf_ops` datasets (`2K–10K` rows) but slow for `120K` mixed SFT rows (`~350 MB` raw).
   - Add a Modal CPU prep function `build_mixed_base_sft_on_volume(...)` that pulls the `70%` open HF datasets (`tulu-3`, `OpenThoughts`, `SmolTalk`) directly inside Modal's datacenter onto `/cache/forge_datasets/ripple65b_stage1.parquet`, merges your uploaded `30%` distilled + multi-harness `sft_trajectories.jsonl`, and enables `packing=True` in `SFTConfig` for `3–4×` higher GPU token utilization on short turns.
4. **Post-Merge `FP8` / `NVFP4` Export (`post_merge_quant = "fp8_dynamic" | "nvfp4"`):**
   - After `merge_and_unload()` writes `/cache/merged/ripple65b_bf_ops_v1_bf16` (`~130 GB`), run an optional post-merge quantization pass (`llmcompressor` / `torchao` FP8 or NVIDIA `modelopt` NVFP4) to emit `/cache/merged/ripple65b_bf_ops_v1_fp8` (`~65 GB`) or `_nvfp4` (`~33 GB`) so single-GPU `1×B200` and `RTX-PRO-6000` boots at `200+ tok/s` with `128K–256K` KV cache.

### Phase C — Distillation & Base-Model DPO Modes (`src/forge/distill.js` & `src/forge/dataset.js`)
1. Create `src/forge/distill.js` (`baffle forge distill --seeds <logs.jsonl> --teacher <model> --out ~/.baffle/forge_data/distilled_sft.jsonl`):
   - Reads raw chatbot/agent logs, scrubs secrets via `SentinelSanitizer` + `scanForRawSecrets`, replays multi-turn prompts against a teacher endpoint, validates `bf_ops` turns through `scoreCompletion` (`reward >= 1.0`), and emits clean ChatML messages.
2. Add a 9th DPO failure mode in `src/forge/dataset.js` (`FAILURE_MODES`):
   - `'base-runon-user-turn'`: appends `\n<|im_start|>user\nThanks! Now can you also...` without stopping at `<|im_end|>` so Stage 3 `cDPO` explicitly penalizes base-model turn continuation.

### Phase D — Ephemeral E2EE Serving (`baffle_modal/ephemeral_vllm.py`)
1. Pass `--trust-remote-code` to `_build_vllm_cmd` whenever `family_spec.trust_remote_code` is `True`.
2. Explicitly pass `--chat-template /cache/loras/<adapter>/chat_template.jinja` (or write ChatML `chat_template` directly into `/cache/merged/<name>/tokenizer_config.json`) and `--stop "<|im_end|>"` in the E2EE FastAPI shim so vLLM stops deterministically.
3. Support `2xb200` (`tp_size=2`, already in `GPU_PRESETS`) as default serve preset for unquantized BF16 `ripple-65b`, and `1xb200` (`tp_size=1`) once quantized to `FP8` / `NVFP4`.

---

## 6. Execution Sequence & Verification Gates

```powershell
# Gate 0 — Zero-GPU Xet pre-cache (~130 GB) onto Modal Volume `baffle-hf-cache`
node ./bin/baffle.js forge cache -m ricursiveAI/Ripple-65B-Base-Preview

# Gate 1 — <30s GPU Architecture, Tokenizer & Loss-Mask Preflight (`inspect_only`)
# Confirms:
#   1. Exact `ricursive` linear module names for LoRA targeting
#   2. Whether `<|im_start|>` & `<|im_end|>` are atomic token IDs or require embedding resize
#   3. Exact `response_loss_mask_enabled` (`<|im_start|>user\n` -> `<|im_start|>assistant\n`)
#   4. Reserved BF16 VRAM on `1xB200` vs 4-bit VRAM on `RTX-PRO-6000`
node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200

# Gate 2 — Build Sovereign Dataset + Distill Raw Chatbot Logs
node ./bin/baffle.js forge dataset
node ./bin/baffle.js forge distill --seeds ./raw_chat_logs.jsonl --out ~/.baffle/forge_data/distilled_chat.jsonl

# Gate 3 — 50-Step Smoke Run on 1xB200 (Verify loss drop, grad_norm < 1.5, and `<|im_end|>` stopping!)
node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_bf_v1 --gpu B200 --rank 64 --ctx 8192 --steps 50 --no-dpo

# Gate 4 — Stage 1 (General + Seed ChatML SFT @ 8K) -> Stage 2 (Sovereign Long-Ctx SFT @ 32K)
node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_bf_v1 --gpu B200 --rank 64 --ctx 8192 --mix-open-sft --no-dpo
node ./bin/baffle.js forge resume -m ripple-65b --adapter ripple65b_bf_v1 --gpu 2xB200 --ctx 32768 --lr 3e-5 --add-steps 1000 --no-dpo

# Gate 5 — Stage 3 Calibrated cDPO (`beta=0.25`, `margin_ema <= 4.0` auto-stop) + Merge & Quantize
node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_bf_v2 --from ripple65b_bf_v1 --dpo-only --beta 0.25 --dpo-lr 5e-6 --gpu B200 --merge-16bit

# Gate 6 — Sovereign 7-Task `full` Benchmark & Multi-Turn Chat Sanity Eval
node ./bin/baffle.js forge eval full --modal 2xb200 -m ripple-65b --lora ripple65b_bf_v2
```

---

## 7. Open Decisions Before Writing Phase A–D Code

1. **Thinking vs. Non-Thinking Template:** Should `ripple65b_bf_v2` emit direct responses (`<|im_start|>assistant\n...<|im_end|>`) for lowest latency, or standardize `<think>\n...\n</think>\n` reasoning blocks across both the distilled logs and open-source SFT mix?
2. **Seed Log Location & Format:** Where are your raw chatbot/agent logs stored right now, and which teacher provider/model (`OpenRouter`, `Modal DeepSeek-V4.1`, `Anthropic`, `OpenAI`) do you want `baffle forge distill` to use?
3. **Target Serving Footprint:** After post-training, will you primarily serve on Modal (`1×B200` FP8/NVFP4 or `2×B200` BF16) or local hardware (`RTX PRO 6000` / `DGX Spark` NVFP4)?