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
2. **Sovereign ChatML Template (Derived from Official Ripple Instruct, Minus `<tool_call>` Bleed):**
   - Ricursive's official Instruct template uses vanilla ChatML (`<|im_start|>{role}\n{content}<|im_end|>\n`, only 3 roles: `system`, `user`, `assistant`), `<think>\n...\n</think>\n` reasoning blocks with `clear_thinking` multi-turn stripping, **and** a `<tools>` / `<tool_call>` block instructing `"strings must use valid JSON escaping"` — the exact vendor tool-call attractor that causes inline `\n\"`-escaped code and `<tool_call>` bleed in `baffle`!
   - By starting from `Ripple-65B-Base-Preview`, we keep Ripple's exact native ChatML + `<think>` + `clear_thinking` layout while **cutting out `<tool_call>` XML/JSON-escaping** and adding a 3-state `enable_thinking` toggle:
     ```jinja
     {%- if messages[0]['role'] == 'system' %}
         {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
     {%- endif %}
     {%- for message in messages %}
         {%- set content = message.content or '' %}
         {%- if message.role == 'assistant' and message.reasoning_content and not (clear_thinking | default(true)) and not content.lstrip().startswith('<think>') %}
             {%- set content = '<think>\n' + message.reasoning_content + '\n</think>\n' + content %}
         {%- endif %}
         {%- if (message.role == 'user') or (message.role == 'system' and not loop.first) or (message.role == 'assistant') %}
             {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
         {%- endif %}
     {%- endfor %}
     {%- if add_generation_prompt %}
         {{- '<|im_start|>assistant\n' }}
         {%- if enable_thinking is defined and enable_thinking is true %}
             {{- '<think>\n' }}
         {%- elif enable_thinking is defined and enable_thinking is false %}
             {{- '<think>\n\n</think>\n' }}
         {%- endif %}
     {%- endif %}
     ```
   - **Why this template fits `baffle` + Chatbot dual use cleanly:**
     1. **Zero `<tool_call>` Attractor:** `bf_ops` + `--baffle:ID--` payload blocks are the *only* tool protocol the model ever sees in post-training.
     2. **3-Mode Runtime Thinking Control:** Omitting `enable_thinking` ends at `<|im_start|>assistant\n` (adaptive: thinks on hard coding/math, answers directly on casual chat); `enable_thinking=true` forces `<think>\n`; `enable_thinking=false` prefills `<think>\n\n</think>\n` for instant zero-CoT chat.
     3. **`clear_thinking` Default `true`:** Automatically strips historical `reasoning_content` on multi-turn replay so KV cache stays lean (matching `baffle`'s `stripResidualThinkTags()`).
   - **Special Token & Embedding Training (`embed_tokens` + `lm_head`):**
     - Because Ricursive's Instruct model uses `<|im_start|>`, `<|im_end|>`, `<think>`, and `</think>`, those special tokens are expected in the base vocabulary (verified in Gate 1 `forge inspect`).
     - Even when present as atomic IDs in a base tokenizer, their embedding/unembedding rows received near-zero updates during raw pretraining — Stage 1 SFT **must** include `modules_to_save=["embed_tokens", "lm_head"]` (and mean-init resize if any token is missing) and set `generation_config.eos_token_id` to include `<|im_end|>`.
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
| **Stage 5: Private HF Pro Hub Push** | Upload private LoRA (`~800 MB`), merged BF16 (`~130 GB`), and `NVFP4`/`FP8` (`~33–65 GB`) repos directly from Modal datacenter | `--push-to-hub <user>/ripple-65b-bf` | `HfApi().upload_large_folder(..., private=True)` w/ Rust Xet (`HF_XET_HIGH_PERFORMANCE=1`, `5–10 Gbps`) | CPU / `1×B200` tail (`~2–4 min`, `<$0.40`) |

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



# Research

What are the co-optimizations we can make to tokenizer, pre-training in conjunction with post-train/harness to push forward agentic capability?

  1. Need to think about extending bespoke harnesses to model fine-tuning.
  2. Can we swap in/out different lora *skills* on the fly?
  3. The same way that we modulate thinking lets consider how to extend this (i.e. yolo mode or other structured personalities)
     -- If thinking makes a difference in model performance what else can we do?
     -- We added code-mode to davai but models don't use it effectively, is this a good chat template addition?
  4. Structured tool calls have big weaknesss in batching and escaping brittleness


 Your Path-Clear Command Sequence (Run from `G:\dfstar\baffle`)

 ─── powershell ───
 cd G:\dfstar\baffle

 # 0. Sanity-check resolved config & Modal command ($0, local dry-run)
 node ./bin/baffle.js forge inspect -m ripple-65b --dry-run

 # 1. Pre-cache ~130 GB Ripple-65B-Base-Preview onto `baffle-hf-cache` Volume (8-core CPU + Xet, $0 GPU burn!)
 #    (Make sure HF_TOKEN is set in env, ~/.cache/huggingface/token, or `/modal hf-token <hf_...>`)
 node ./bin/baffle.js forge cache -m ripple-65b

 # 2A. Fast Cheap Preflight (~30s on RTX-PRO-6000 @ $3.03/hr in 4-bit, 0 queue wait):
 #     Dumps exact `ricursive` linear module names, special token IDs (`<|im_start|>`, `<|im_end|>`, `<think>`),
 #     whether Unsloth or HF+PEFT loaded it, and verifies `responseDelimiters` = `["<|im_start|>user\n", "<|im_start|>assistant\n"]`!
 node ./bin/baffle.js forge inspect -m ripple-65b --gpu rtx-pro-6000 --4bit

 # 2B. Native 16-Bit BF16 VRAM Preflight on 1xB200 (180 GiB):
 #     Verifies exact BF16 reserved GiB + `modulesToSave: ["embed_tokens", "lm_head"]` at rank=64 before running steps
 node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200 --rank 64

 # 3. Harvest your local multi-harness SFT + 9-way DPO dataset (.baffle + .davai + .davag + .blenderbot)
 node ./bin/baffle.js forge dataset

 # 4. 25-Step End-to-End Path-Clear Smoke Run on 1xB200 (BF16, rank=64, Sovereign ChatML, no DPO yet)
 #    Watch: (a) `response_loss_mask_enabled`, (b) loss dropping cleanly, (c) peak VRAM < 172 GiB, (d) clean save to `/cache/loras/ripple65b_smoke_v0`
 node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_smoke_v0 --gpu B200 --rank 64 --ctx 8192 --steps 25 --no-dpo

 # 5. (Optional) Test HF Pro Private Repo Push from Modal datacenter (~800 MB LoRA adapter -> private Hub repo in seconds)
 node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_smoke_v0 --gpu rtx-pro-6000 --4bit --steps 2 --resume --no-dpo --push-to-hub
 <your-hf-username>/ripple65b-smoke-lora


 Paste the BAFFLE_FORGE_DONE JSON output from Step 2A / 2B (forge inspect) and Step 4 (--steps 25) once they finish — seeing Ripple's actual loraLeafModules, specialTokens
 table, and steady-state step_ms / vram_gib on B200 will tell us everything we need to dial in the full SFT + co-opted template/harness stage.
   · artifact #6 (powershell, 30 lines) — ctrl+a to save or copy
                                                                    


PS G:\dfstar\baffle> node ./bin/baffle.js forge train -m ripple-65b --adapter ripple65b_smoke_v0 --gpu B200 --rank 64 --ctx 8192 --steps 25 --no-dpo

╭────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✓ Baffle Forge Complete — ripple65b_smoke_v0                                                                                                      NVIDIA B200 (157.53/178.36 GiB) · $1.458 │
│ Phase: DONE  [████████████████████████] 25/25 (100.0%) · 25.3s/it · LoRA 2033.5M (64r)                                                                                                     │
│   SFT Loss : ▇███▇▇▇▆▅▄▄▃▂▂▂▂▂▂▃▃▂▂▂▂▁  raw=2.1321 ema=3.2645 ‖∇‖=5.566 lr=6.82e-7                                                                                                         │
│                                                                                                                                                                                            │
│   Saved -> /cache/loras/ripple65b_smoke_v0 · 839.6s ($1.4576)                                                                                                                              │
│                                                                                                                                                                                            │
│ ┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐ │
│ │ /usr/local/lib/python3.11/site-packages/peft/utils/save_and_load.py:378: UserWarning: Setting `save_embedding_layers` to `True` as the embedding layer has been resized during finetu… │ │
│ │ warnings.warn(                                                                                                                                                                         │ │
│ │ Stopping app - local entrypoint completed.                                                                                                                                             │ │
│ │ [modal-client] 2026-12-01T18:15:40-0800 Timed out waiting for final app logs.                                                                                                          │ │
│ │ ✓ App completed. View run at                                                                                                                                                           │ │
│ │ https://modal.com/apps/dan-tsunami/main/ap-f8HHvFBC7IxV5CXccjLfGv                                                                                                                      │ │
│ └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
│ [Enter / Esc / q] Close Studio                                                                                                                                                             │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

bforge

node ./bin/baffle.js forge distill --preset agentic_xl --stage-only --even-weights --count 2100 --dump-normalized


 Here are the two steps — Step A pulls + normalizes + scrubs + validates the full seed set on Modal CPU ($0 GPU), and Step B runs the Modal GPU teacher sweep (resumable, auto-merging into
 sft_trajectories.jsonl + dpo_pairs.jsonl).

 1. Stage & validate the full seed corpus ($0 GPU, Modal CPU)

 Drop --even-weights now that inspection is done so it uses the actual training weights (26% Nemotron, 24% Toucan, 14% agent-data, 12% agentforge, 10% Hermes, 8% xLAM, 6% ZeroSearch):

 ─── powershell ───
 # Pull + scrub + tag + validate e.g. 25,000 agentic_xl seeds ($0 GPU)
 node ./bin/baffle.js forge distill --preset agentic_xl --stage-only --count 25000 --dump-normalized

 # Optional: if you also want the general SFT slice (Tulu-3 + SmolTalk) staged separately to inspect:
 node ./bin/baffle.js forge distill --preset general --stage-only --count 50000 --out-staged C:\Users\lostboy\.baffle\forge_data\staged_general.jsonl

 *(Note: voxozi/agentforge-multiturn-toolcall has ~3k–5k total rows upstream and neulab/agent-data-collection agenttuning_alfworld has ~2.5k, so at very high --count those smaller sets will naturally top
  out at their full size while Nemotron and Toucan-1.5M supply their full quota.)*

 2. Run the full GPU teacher distillation (resumable + auto-merges into `forge dataset`)

 Once the staged check looks good, drop --stage-only (or pass --seeds to run directly off the exact normalized_seeds.jsonl you just pulled without re-streaming HF):

 ─── powershell ───
 # Fast pool (BAAI/AREX-2 @ 1xB200 + Inkling-2-Mini @ 1xB200, Best-of-2 + natural cDPO pairs):
 node ./bin/baffle.js forge distill --seeds C:\Users\lostboy\.baffle\forge_data\normalized_seeds.jsonl --count 25000 --teachers fast

 # OR diverse frontier pool (adds DeepSeek-V4.1-Flash-1017 @ 4xH100 — Best-of-3):
 node ./bin/baffle.js forge distill --seeds C:\Users\lostboy\.baffle\forge_data\normalized_seeds.jsonl --count 25000 --teachers diverse

 # OR pass Ergo / specific model@gpu directly:
 node ./bin/baffle.js forge distill --seeds C:\Users\lostboy\.baffle\forge_data\normalized_seeds.jsonl --count 25000 --teachers ergo@4xb200,arex-2@1xb200

 · Resumable by default: sft_distilled.jsonl and dpo_distilled.jsonl append + dedupe by seedId, so you can run --count 5000 first, inspect/validate, and then run --count 25000 — it automatically skips
 the first 5,000 already-distilled seeds.
 · Auto-rebuild: When forge distill finishes, it automatically runs forge dataset to merge your 2,058 local multi-harness trajectories (baffle, davai, davag, blenderbot) + sft_distilled.jsonl into
 sft_trajectories.jsonl (and dpo_distilled.jsonl into dpo_pairs.jsonl), preserving all slice tags.
 · Re-check everything afterward with:
 ─── powershell ───
   node ./bin/baffle.js forge validate
   · artifact #2 (powershell, 5 lines) — ctrl+a to save or copy
   · artifact #3 (powershell, 8 lines) — ctrl+a to save or copy
   · artifact #4 (powershell, 1 lines) — ctrl+a to save or copy
                                                                             

node ./bin/baffle.js forge distill --preset agentic_xl --stage-only --count 500000 --out-staged C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl


node ./bin/baffle.js forge distill --seeds C:\\Users\\lostboy\\.baffle\\forge_data\\staged_agentic_xl.jsonl --count 14 --teachers ergo --no-merge-dataset --overwrite --out C:\\Users\\lostboy\\.baffle\\forge_data\\smoke_ergo_sft.jsonl --out-dpo C:\\Users\\lostboy\\.baffle\\forge_data\\smoke_ergo_dpo.jsonl

 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers ergo `
   --count 14 `
   --cot strip `
   --overwrite `
   --no-merge-dataset `
   --out C:\Users\lostboy\.baffle\forge_data\smoke_ergo_sft.jsonl `
   --out-dpo C:\Users\lostboy\.baffle\forge_data\smoke_ergo_dpo.jsonl

 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers ergo `
   --count 5000 `
   --concurrency 32
   · artifact #8 (powershell, 8 lines) — ctrl+a to save or copy



 How Many SFT Rows Do You Need to Train `Ripple-65B-Base-Preview`?

 Because Ripple-65B-Base-Preview is a pure pretrain checkpoint (12T English+code tokens, zero SFT, zero ChatML exposure), the answer depends on whether you're talking about total SFT rows vs. expensive 
 $25/hr Ergo-distilled rows — and there is a huge way to save your wallet here:

 1. Sweet Spot to Start Training: **`12,000 – 20,000` High-Purity Rows** (NOT `120k`!)
 Modern post-training results on strong base models (LIMA, Tulu-3, s1, OpenThoughts, Thinking Machines' *LoRA Without Regret*) show a sharp phase transition:
 · < 3,000 rows on a pure Base: Learns <|im_start|>/<|im_end|> and bf_ops grammar quickly (within ~150 steps), but risks "style narrowing" — answering casual math/chat prompts overly tersely or losing
 multi-domain breadth.
 · 12,000 – 20,000 diverse rows (~3,000 – 5,000 optimizer steps @ eff. batch 4, r=64 + embed_tokens/lm_head): Hits 90–95% of full SFT alignment on a 65B base model — crisp <|im_end|> turn stopping,
 general coding/math/writing fluency, AND 100% bf_ops + sentinel fidelity — in a single 1×B200 run (~$40–$65) instead of burning $1,500+ distilling 60k Ergo rows!
 · 50,000+ rows: Diminishing returns unless you are competing on broad public chat leaderboards rather than building a sovereign coding + general assistant.

 2. Look at Your Current Mix (`6,650` Rows Today) — What You Have vs. What's Missing
 Right now sft_trajectories.jsonl (6,650 rows) breaks down as:
 · 2,086 Sovereign Multi-Harness (bf_ops + @sym/@vault sentinels): 1,795 davai + 134 davag + 101 blenderbot + 53 baffle (2,723 multi-turn!). This slice is already gold — Inkling-2-Mini v2 hit 100% Pass@1
  on 2,847 rows of this exact distribution.
 · 4,564 Ergo-Distilled (staged_agentic_xl.jsonl): Agentic reasoning, feasibility checking, tool-less honesty, search QA, ALFWorld.
 · The 1 gap in your current 6,650 rows: Almost all 4,564 Ergo rows came from staged_agentic_xl.jsonl (tool/MCP/CRM/search prompts), not staged_general.jsonl (allenai/tulu-3-sft-mixture +
 HuggingFaceTB/smoltalk — general coding, math proofs, system design, writing, multi-turn chat)! Notice only 11 of the 4,564 Ergo rows hit mode:bf_ops, and very few are pure standalone
 coding/math/general QA.

 ---

 Recommended Game Plan (Best Bang-for-Buck)

 1. Run 5,000 Ergo rows on staged_general.jsonl (and bump --concurrency 48 or 64 to cut the bill!):
    · Remember earlier your 4×B200 KV cache was only 20% full at --concurrency 32! Running --concurrency 48 (or 64, the max build_vllm_serve_cmd allows) should push throughput from 825 tok/s $\to$
 ~1,150–1,300 tok/s and general SFT prompts have shorter CoTs than tricky infeasible MCP prompts — so another 5,000 general/code/math rows should cost ~$75–$90 instead of $120:
 ─── powershell ───
    node ./bin/baffle.js forge distill `
      --seeds C:\Users\lostboy\.baffle\forge_data\staged_general.jsonl `
      --teachers ergo `
      --count 5000 `
      --concurrency 48
    That brings sft_trajectories.jsonl to ~11,200 ultra-clean rows:
    · ~4,564 Ergo Agentic/Reasoning (staged_agentic_xl)
    · ~4,600 Ergo General/Code/Math/Chat (staged_general)
    · ~2,086 Real Multi-Turn Sovereign bf_ops + Sentinels (davai/baffle/davag/blenderbot)

 2. (Optional $15 booster if you want ~16k rows without $25/hr 4×B200):
    · For extra general coding/chat breadth beyond those 9k Ergo rows, you can distill another 5,000 rows of staged_general.jsonl using --teachers arex-2 on a single 1×B200 ($6.25/hr — 4× cheaper than
 4×B200!) — 5,000 AREX-2 rows costs ~$12–$15 total.

 3. Start Ripple-65B Training Right at ~11k–12k Rows (inspect $\to$ 500-step check $\to$ full epoch):
    Because forge_trainer.py supports lossless resume (--resume --add-steps N preserving 8-bit AdamW momentum!), you do not have to wait until you have 30k rows to find out how Ripple-65B behaves:
 ─── powershell ───
    # Gate 0 (~$0.20, 25s): Verify Sovereign ChatML tokens, 80-layer GC & response loss mask on 1×B200
    node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200 --rank 64

    # Stage 1 (~$18, ~500 steps = 2,000 trajectories): Watch loss + in-loop protocol probe climb!
    node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v1 `
      --rank 64 --ctx 8192 --steps 500 --no-dpo --probe-every 50 --exclude-tags alfworld
    *(Tip: --exclude-tags alfworld drops the household "go to cabinet 1 / clean egg 2" text-game rows while keeping all code, reasoning, chat, and bf_ops trajectories!)*

 TL;DR: One more 5,000-row Ergo sweep — specifically against staged_general.jsonl at --concurrency 48 (~$80–$95) — puts you at ~11,200 balanced General + Agentic + Sovereign bf_ops rows, which is right
 in the sweet spot to kick off Ripple-65B-Base-Preview SFT (r=64 on 1×B200) and evaluate before spending another dime on distillation.
   · artifact #1 (powershell, 5 lines) — ctrl+a to save or copy
   · artifact #2 (powershell, 6 lines) — ctrl+a to save or copy
                                                                                                                                                                       71.8 tok/s · ttft 9.22s · 535.5k ctx

 ❯  

 baffle · gemini-4-carbon/high · █████░░░░░ 54% 536.4k/1.0M · 6t 10ops · $4.68 · 72 tok/s ▇▅▆▇▅▆█▆▇▃


node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_general.jsonl `
   --teachers ergo `
   --count 5000 `
   --concurrency 64

 # 1. Verify merged corpus is 100% valid ($0 local CPU, ~2s)
 node ./bin/baffle.js forge distill --validate C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl

 # 2. Zero-step Ripple-65B preflight (~25s on 1×B200, ~$0.05) — verifies ChatML special tokens, 80-layer GC & loss mask
 node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200 --rank 64

 # 3. Stage 1 SFT on 1×B200 (native 16-bit BF16 LoRA r=64 + embed_tokens/lm_head + in-loop probe every 50 steps)
 node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v1 `
   --rank 64 --ctx 8192 --steps 500 --no-dpo --probe-every 50 --exclude-tags alfworld
   · artifact #5 (powershell, 9 lines) — ctrl+a to save or copy


 ─── powershell ───
 # 1. Verify merged corpus is 100% valid ($0 local CPU, ~2s)
 node ./bin/baffle.js forge distill --validate C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl

 # 2. Zero-step Ripple-65B preflight (~25s on 1×B200, ~$0.05) — verifies ChatML special tokens, 80-layer GC & loss mask
 node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200 --rank 64

 # 3. Stage 1 SFT on 1×B200 (native 16-bit BF16 LoRA r=64 + embed_tokens/lm_head + in-loop probe every 50 steps)
 node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v1 `
   --rank 64 --ctx 8192 --steps 500 --no-dpo --probe-every 50 --exclude-tags alfworld
   · artifact #5 (powershell, 9 lines) — ctrl+a to save or copy


 ## 3. Next Steps Once Sweep 2 Finishes
 1. Validate merged ~11.2k SFT + 3.6k cDPO corpus ($0 local CPU)
 node ./bin/baffle.js forge distill --validate C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl

 2. Zero-step Ripple-65B preflight (~25s on 1×B200) — verify ChatML special tokens, 80-layer GC & response loss mask
 node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200 --rank 64

 3. Launch Stage 1 Ripple-65B SFT burst (native 16-bit BF16 LoRA r=64 + embed_tokens/lm_head + in-loop probe)
 node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v1 `
   --rank 64 --ctx 8192 --steps 1000 --no-dpo --probe-every 50 --exclude-tags alfworld

 4. Continue full epoch (+2,200 steps preserving 8-bit AdamW momentum) & export 16-bit merged checkpoint
 node ./bin/baffle.js forge resume -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v1 `
   --rank 64 --ctx 8192 --add-steps 2000 --no-dpo --probe-every 100 --exclude-tags alfworld --merge-16bit

 5. Stage 2 Margin-Capped cDPO branch + A1 Ablation Eval on 2×B200
 node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v2 `
   --from-adapter ripple65b_bf_ops_v1 --dpo-only --steps 40 --rank 64 --ctx 8192 --merge-16bit
 node ./bin/baffle.js forge eval A1 --modal 2xb200 -m ripple-65b --lora ripple65b_bf_ops_v2
 ─── ───
                         

 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers ergo `
   --count 5000 `
   --concurrency 64


 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers ergo --max-tokens 32768 `
   --count 3400 `
   --concurrency 96



 # Sweep A: +2,000 Agentic / Tool / Code seeds
 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers deepseek-v4.1-flash-1017@4xb200 `
   --count 2000 `
   --concurrency 64 `
   --max-tokens 16384

 # Sweep B: +2,000 General / Math / Multi-turn Chat seeds
 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_general.jsonl `
   --teachers deepseek-v4.1-flash-1017@4xb200 `
   --count 6000 `
   --concurrency 128 `
   --max-tokens 16384

  [modal] [baffle-distill] [deepseek-ai/DeepSeek-V4.1-Flash-1017] 5800/6000 prompts complete (5800/6000 total, 6329.0 out tok/s)
  [modal] [baffle-distill] [deepseek-ai/DeepSeek-V4.1-Flash-1017] 5820/6000 prompts complete (5820/6000 total, 6323.8 out tok/s)
  [modal] [baffle-distill] [deepseek-ai/DeepSeek-V4.1-Flash-1017] 5840/6000 prompts complete (5840/6000 total, 6327.9 out tok/s)
  [modal] [baffle-distill] [deepseek-ai/DeepSeek-V4.1-Flash-1017] 5860/6000 prompts complete (5860/6000 total, 6310.8 out tok/s)


 Everything is verified down to the exact line numbers and token counts. Let's write a crisp, structured report.Checked
 ~/.baffle/sessions/2026-12-04T16-39-18-133Z-2927a576/transcript.jsonl (95 events). Three distinct failure modes show up in sequence across your three prompts:

 1. What Happened in the Transcript
 1. "ping" (in=1,398, out=11):
    Model replied verbatim:
    […earlier turns omitted for context window…]
 2. "hello" (step=0, cancelled after 2m 54s):
    Streamed 23,371 chars continuously without emitting <|im_end|> until Ctrl+C. (Last night's merge ripple65b_bf_ops_v1_220628_5866 ran before today's config.json eos_token_id patch,
 so merged/ripple65b_bf_ops_v1/config.json still has eos_token_id: 100257 <|endoftext|> rather than [100265, 100257], and build_vllm_chat_payload doesn't send stop: ["<|im_end|>"].)
 3. "ok, why are you reading files?" (44 steps before Ctrl+C):
    · Step 0 (in=1,432): Ignored the conversational question and emitted bf_ops reading lines 1–120 of src/forge/{client,distill,verifier,dataset,trainer}.js.
    · Step 1 (in=8,735): Emitted bf_ops reading the rest (120–end) of client.js (813 lines), distill.js (1,865 lines), verifier.js, and dataset.js — jumping prompt context from 8,735
 $\to$ 51,534 tokens in one step.
    · Steps 2–43 (in=51,534 $\to$ 73,539, out=277 every turn): Emitted the exact same 8-file bf_ops block 42 times in a row (baffle/src/forge/distill.js, baffle/src/ui/App.jsx,
 baffle/src/ui/web/app.js, etc. — all failing with does not exist because cwd is already G:\dfstar\baffle), completely ignoring [CONVERGENCE_REQUIRED] from Step 6 onward.

 ---

 2. Root Causes (Why It Did This)

 1. Out-of-distribution Global NoPE collapse past 8,192 tokens (Steps 2–43):
    Ripple-65B-Base-Preview was pretrained strictly at 8,192 tokens, and ripple65b_bf_ops_v1 was SFT-trained strictly at --ctx 8192. Its 64 SWA layers only see 1,024 tokens, while its
 16 full_attention layers use Global NoPE. Once Step 1 dumped 43k tokens into context (in=51,534, 6.3× past any sequence length those NoPE heads have ever seen), attention entropy
 collapsed and locked decoding (temp=0.2) into repeating a single bf_ops block. Meanwhile compactMessagesInPlace (src/harness/loop.js:265) sized compaction to maxModelLen=131072 (~325k
 chars) instead of 8192.

 2. Two SFT dataset conditioning bugs (< 8,192 tokens, Turns 1 & 3):
    · System-prompt covariate split (src/forge/distill.js:559): 100% of your ~18k conversational/general SFT rows (staged_general + chat-mode staged_agentic_xl) were trained under
 CHAT_PERSONAS ("You are a concise, senior systems engineer..."), never under BAFFLE_SYSTEM_PROMPT. Every row in sft_trajectories.jsonl that has BAFFLE_SYSTEM_PROMPT is either a
 bf_ops-wrapped coding task or a harvested davai/baffle repo session (heavily concentrated in G:\dfstar\baffle/src/forge/*). Conditioned on BAFFLE_SYSTEM_PROMPT + cwd: G:\dfstar\baffle,
  the model has near-zero probability of answering casual chat without emitting bf_ops reads first.
    · Supervised truncation placeholder (src/forge/dataset.js:488): boundPromptHistory() inserts { role: 'assistant', content: '[…earlier turns omitted for context window…]' } as the
 first assistant turn of truncated long sessions, and train_on_responses_only (forge_trainer.py:1505) unmasks every <|im_start|>assistant\n span — directly training the model to emit
 […earlier turns omitted for context window…] on Turn 1 (which is why "ping" produced that exact string).

 3. No duplicate-op circuit breaker in src/harness/loop.js:
    READ_ONLY_CONVERGE_HARD (loop.js:460) only appends [CONVERGENCE_REQUIRED] text; when a model ignores that directive (or repeats an identical failing bf_ops batch), loop.js keeps
 executing up to MAX_STEPS = 48.

 ---

 3. Immediate Mitigations vs. Training Fixes
 · Immediate harness/runtime fixes (no retraining):
   1. Add "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"] for inject_sovereign_chatml in vllm_runtime.py so turns always halt cleanly.
   2. Cap ripple-65b compaction/serving context to --ctx 16384 (with compactMessagesInPlace firing around ~24k chars / ~7.5k tokens) until a 32k long-context SFT pass adapts the Global
 NoPE heads.
   3. Add a hard breaker in src/harness/loop.js when an identical bf_ops batch repeats (or when bf_ops is still emitted after [CONVERGENCE_REQUIRED]).
 · Dataset fixes before v2 / Stage-2 SFT + cDPO:
   1. Replace the assistant-role […earlier turns omitted…] bridge in dataset.js:488 with a user-side prefix note so train_on_responses_only never supervises it.
   2. Mix ~15–20% of conversational/general chat prompts under BAFFLE_SYSTEM_PROMPT (answering directly in prose with zero bf_ops) so BAFFLE_SYSTEM_PROMPT doesn't unconditionally
 trigger repo reads.

 Want me to wire up the runtime/harness + dataset.js/distill.js fixes now?
   · artifact #1 (python, 9 lines) — ctrl+a to save or copy
   · artifact #2 (python, 7 lines) — ctrl+a to save or copy
                                                                                                                                                     85.7 tok/s · ttft 5.37s · 426.5k ctx

 ❯  

 dfstar · gemini-4-carbon/high · ████░░░░░░ 43% 434.4k/1.0M · 2t 2ops · $2.25 · 86 tok/s ▅█▆▆▆▅▅▅▅▄

 3. Staged Run Sequence (Execute in `G:\dfstar\baffle`)

 ─── powershell ───
 # Step 1 ($0 GPU — CPU container): Pre-cache ricursiveAI/Ripple-65B-Preview (~125 GB) to Modal Volume
 node ./bin/baffle.js forge cache -m ripple-65b-preview --plain

 # Step 2 (~$1.50 on 2xB200): Zero-shot baseline eval on unmodified Ripple-65B-Preview (7-task full suite, auto-teardown)
 node ./bin/baffle.js forge eval A1 --modal 2xb200 -m ripple-65b-preview

 # Step 3 (~$0.80 on 1xB200): 5-step smoke preflight to verify loss, VRAM, and gradient norms before full SFT
 node ./bin/baffle.js forge train -m ripple-65b-preview --smoke --no-dpo --plain 

 # Step 4 (~$14 on 1xB200): Surgical 450-step SFT (sft_instruct.jsonl, r=32, lr=5e-5, 16k ctx, --cot keep)
 #         + margin-capped cDPO (beta=0.25, max_margin=4.0, auto-stop) + 5GB-sharded 16-bit merge
 node ./bin/baffle.js forge train -m ripple-65b-preview --steps 450 --probe-every 50 --merge --adapter ripple65b_instruct_bf_ops_v1 

 # Step 5 (~$1.50 on 2xB200): Post-SFT+cDPO eval comparison + interactive sovereign launch
 node ./bin/baffle.js forge eval A1 --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1
 node ./bin/baffle.js --port 4596 --sovereign --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1
   · artifact #1 (powershell, 16 lines) — ctrl+a to save or copy
                                                                           
 node ./bin/baffle.js forge distill `
    --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl --code-mode-rate 0.50 --engineer-rate 0.40 `
   --teachers deepseek-v4.1-flash-1017@4xb200 `
   --count 6000 `
   --concurrency 128 `
   --max-tokens 16384



node .\bin\baffle.js forge train -m ripple-65b-preview `
    --from-adapter ripple65b_instruct_bf_ops_v2 --no-dpo `
    --adapter ripple65b_instruct_tx_v1 --gpu 1xb300 --16bit --merge --ctx 16384

node .\bin\baffle.js forge train -m ripple-65b-preview `
>>    --from-adapter ripple65b_instruct_bf_ops_v1 `
>>    --adapter ripple65b_instruct_tx_v1 `
>>    --steps 120 --gpu 1xb300 --16bit --merge --ctx 16384

 # Option B (broader mixed burst): branch from v1 for 120 SFT steps + 15-30 cDPO steps across full sft_instruct.jsonl
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_bf_ops_v1 `
   --adapter ripple65b_instruct_tx_v1 `
   --steps 120 --gpu 1xb300 --16bit --merge --ctx 16384

 # Evaluate all 10 tasks (7 core/stress + 3 Code-Mode & Engineer Next-Steps) on 1xB300 (288 GiB, TP=1, 131k ctx)
 node .\bin\baffle.js forge eval A1 --extended --modal 1xb300 -m ripple-65b-preview --lora ripple65b_instruct_tx_v1

 # Serve over E2EE OpenAI bridge on 1xB300 and connect davai with Code Mode unlocked
 node .\bin\baffle.js serve --modal 1xb300 -m ripple-65b-preview --lora ripple65b_instruct_tx_v1 --port 8090
 node ..\davai\bin\davai.js --baffle --code-mode
   · artifact #5 (powershell, 19 lines) — ctrl+a to save or copy


 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_tx_v1 `
   --adapter ripple65b_instruct_tx_v2 `
   --include-tags code-mode,engineer-mode,template-switch,regex-grep,grounded-spec `
   --steps 134 --dpo-steps 34 --gpu 1xb300 --16bit --merge --ctx 16384

 ─── powershell ───
 # 1. Overwrite ripple65b_instruct_tx_v1 with a clean 120-step pure-SFT fork from pre-DPO v1 (ZERO DPO!)
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_bf_ops_v1 `
   --adapter ripple65b_instruct_tx_v1 `
   --include-tags code-mode,engineer-mode,template-switch,regex-grep,grounded-spec `
   --replay-ratio 0.45 `
   --steps 120 --lr 3e-5 --no-dpo --probe-every 40 `
   --gpu 1xb300 --16bit --merge --ctx 16384

 # 2. Serve the freshly merged pure-SFT checkpoint on 1xB300
 node .\bin\baffle.js serve --modal 1xb300 -m ripple-65b-preview --lora ripple65b_instruct_tx_v1 --ctx 1m
   · artifact #4 (powershell, 11 lines) — ctrl+a to save or copy

node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_tx_v1 `
   --adapter ripple65b_instruct_tx_64k_v1 `
   --ctx 64k --steps 140 --lr 2e-5 --no-dpo `
   --probe-every 35 --probe-max-tokens 1024 `
   --gpu 1xb300 --16bit --merge

   node .\bin\baffle.js forge eval A1 --extended --modal 1xb300 -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v1


 Recommended Next Step
 Keep ripple65b_instruct_tx_64k_v1 as your production Ripple-65B checkpoint (no DPO needed). If you want a permanent off-Volume backup of the merged 16-bit weights
 (/cache/merged/ripple65b_instruct_tx_64k_v1) on a private HuggingFace repo:

 ─── powershell ───
 node .\bin\baffle.js forge merge -m ripple-65b-preview `
    --adapter ripple65b_instruct_tx_64k_v1 `
    --gpu 1xb300 `
    --push-to-hub dfstar/ripple65b-instruct-tx-64k-v1
   · artifact #123 (powershell, 4 lines) — ctrl+a to save or copy










 cd G:\dfstar\baffle

 # 1. REQUIRED ($0, ~10s local): Regenerate & validate the v2 64k dataset with the new flows/kwargs
 node .\bin\baffle.js forge dataset
 node .\bin\baffle.js forge validate C:\Users\lostboy\.baffle\forge_data\sft_tx_64ctx.jsonl

 # 2. Quick $0 dry-run sanity check (confirms ~1,550-row file, lr=1.5e-5, gradAccum=4)
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_bf_ops_v1 `
   --adapter ripple65b_instruct_tx_64k_v2 `
   --ctx 64k --steps 240 --grad-accum 4 --lr 1.5e-5 --no-dpo `
   --probe-every 40 --probe-prompts 6 --probe-max-tokens 1536 `
   --gpu 1xb300 --16bit --merge --dry-run

 # 3. Launch 64k pure-SFT + 16-bit merge on 1xB300 (~$79-$86)
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_bf_ops_v1 `
   --adapter ripple65b_instruct_tx_64k_v2 `
   --ctx 64k --steps 240 --grad-accum 4 --lr 1.5e-5 --no-dpo `
   --probe-every 40 --probe-prompts 6 --probe-max-tokens 1536 `
   --gpu 1xb300 --16bit --merge






node .\bin\baffle.js serve --modal 1xb300 -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v1 --ctx 1m



# tx_64k_v3 train



 What Was Implemented & Staged

 1. tx Sandbox Ergonomics (baffle/src/harness/tx.js, davai/src/agent/ops/tx.js, baffle/src/forge/verifier.js):
    · Added non-enumerable fluent forwarders (replaceAll, replace, containing, filter, map, readAll, paths) onto the { files, occurrences } object returned by fileset(...).replaceAll(...) /
 .replace(...), keeping JSON.stringify / { ...res } output unchanged while fixing res.replaceAll is not a function.
    · Added top-level readAll(patternOrPaths, root) in sandboxGlobals (alongside readLines) so readAll("src") works natively, while verifier.js blocks raw return readAll(...) context dumps.
 2. Targeted Precision & Zero-CoT Flows (baffle/src/forge/flows.js, dataset.js):
    · Added batched multi-hunk "edits" flows using "@1"/"@2" payload blocks (multihunk-edits-payload), inline-file Turn-1 grounded-spec edits (preventing unrequested package.json reads), and Turn-2
 ${env} outer-backtick recovery, with 100% zero-cot-conditioning projection across those categories.
    · Regenerated sft_tx_64ctx.jsonl on disk (1,652 rows, 945 >=16k long-ctx) as the ready replay pool.
 3. Phase 3 On-Policy Rollout Engine (baffle/src/forge/rollout.js, baffle_modal/forge_distill.py, baffle_modal/vllm_runtime.py, bin/baffle.js):
    · Extended forge_distill.py + vllm_runtime.py so batch vLLM sweeps accept --lora (resolving /cache/merged/ripple65b_instruct_tx_64k_v2 onto NVMe at concurrency=48).
    · Added baffle forge rollout: builds 200 grounded workspace snapshots (49 zero-CoT) across tx-refactor, tx-readonly-audit, tx-vs-replace-calibration, multihunk-edits-payload, grounded-spec,
 regex-grep, engineer-next-steps, and tx-sandbox-recovery; samples $K=6$ completions (1,200 rollouts); executes every candidate in V8 via scoreCompletion; runs a Pass-2 Turn-2 recovery wave on real
 Turn-1 sandbox errors (Turn 1 is loss-masked to -100 under --cot keep); and writes the ready-to-train sft_onpolicy_rft_v3.jsonl (blended with 35% 64k replay) + dpo_onpolicy.jsonl.

 ---

 Staged `tx_64k_v3` Run Sequence & Estimated Modal Bill (`~$20–$25` Total on `1×B300`)

 *(Note: --probe-every is intentionally omitted on Step 3 — eager HF generate() probes burned 1.32 hrs / ~$12 during v2, whereas post-merge forge eval on vLLM runs all 26 checks in ~12 min.)*

 ─── powershell ───
 cd G:\dfstar\baffle

 # 1. Sample K=6 execution-verified on-policy rollouts + Turn-2 CoW recoveries from tx_64k_v2
 #    (~20-30 min on 1xB300, ~$3.50-$5.00; auto-writes & blends sft_onpolicy_rft_v3.jsonl)
 node .\bin\baffle.js forge rollout `
   -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v2 `
   --gpu 1xb300 --count 240 -k 6 --concurrency 48 --replay-ratio 0.35

 # 2. Validate sft_onpolicy_rft_v3.jsonl & check train dry-run ($0 local)
 node .\bin\baffle.js forge validate C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v3.jsonl
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_tx_64k_v2 `
   --adapter ripple65b_instruct_tx_64k_v3 `
   --sft-file C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v3.jsonl `
   --ctx 32k --steps 100 --grad-accum 4 --lr 8e-6 --no-dpo `
   --gpu 1xb300 --16bit --merge --dry-run

 # 3. Run 100-step on-policy RFT polish + 16-bit merge -> /cache/merged/ripple65b_instruct_tx_64k_v3
 #    (~1.5-2.0 hrs on 1xB300, ~$14-$18)
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_tx_64k_v2 `
   --adapter ripple65b_instruct_tx_64k_v3 `
   --sft-file C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v3.jsonl `
   --ctx 32k --steps 100 --grad-accum 4 --lr 8e-6 --no-dpo `
   --gpu 1xb300 --16bit --merge

 # 4. Run the 26-task dual-CoT benchmark gate (~12 min on 1xB300, ~$2)
 node .\bin\baffle.js forge eval A1 --extended --eval-both-cot --modal 1xb300 `
   -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v3
   · artifact #1 (powershell, 29 lines) — ctrl+a to save or copy


┌────────────────────────────────────────────────────────────────────────────┐
│ BAFFLE FORGE EVAL [A1/extended] — ricursiveAI/Ripple-65B-Preview+ripple65b_instruct_tx_64k_v3 (modal-e2ee(1xb300) · ckpt=ripple65b_instruct_tx_64k_v3 · spinup=224.3s)
├────────────────────────────────────────────────────────────────────────────┤
│ Verdict          : ! PARTIAL · MINOR PAYLOAD / TOOL DRIFT (CANDIDATE FOR cDPO)
│ Protocol Pass@1  : ██████████ 100.0%   Action Eagerness : 100.0%
│ @NAME Payloads   : █████████░  88.5%   Tool/Replace Hit :  88.5%
│ Sentinel Hygiene : ██████████  96.2%   CoT Tag Leaks    : 0
│ Mean GRPO Reward : 1.027 / 1.100      Avg Speed / TTFT : 42.0 tok/s · 135 ms
│ Avg <think> Len  : 753 chars (0/26 retries)
├────────────────────────────────────────────────────────────────────────────┤
│ Task ID                       Ctx  Status    Reward     TTFT       Speed
│ edit-sentinel-config:think     4k  ✓ PASS      1.10    475ms    42.1 t/s
│ multiline-payload-fn:think    16k  ✓ PASS      1.10    278ms    42.1 t/s
│ long-ctx-swa-edit:think       32k  ✓ PASS      1.10    130ms    42.1 t/s
│ multiline-write-payload:think   8k  ✓ PASS      1.10     67ms    42.1 t/s
│ regex-grep-and-win32-cwd:think  16k  ✓ PASS      1.10     69ms    41.7 t/s
│ batched-multihunk-replace:think  24k  ! WARN      0.80    131ms    42.1 t/s
│   ↳ used inline escaped multi-line JSON string instead of @NAME payload
│ grounded-no-hallucination:think  24k  ✓ PASS      1.10    126ms    42.1 t/s
│ davai-code-mode-bulk-refactor:think  16k  ✓ PASS      1.10    265ms    42.1 t/s
│ code-mode-gate-off-guard:think   8k  ✓ PASS      1.10    157ms    42.1 t/s
│ engineer-next-steps-runargs:think   8k  ✓ PASS      1.10    198ms    42.1 t/s
│ davai-readonly-tx-audit-no-mutation:think  16k  ✓ PASS      1.10    265ms    42.1 t/s
│ js-template-literal-edit-calibration:think   8k  ✓ PASS      1.10    228ms    42.1 t/s
│ tx-turn2-sandbox-error-recovery:think  16k  ! WARN      0.70    137ms    42.0 t/s
│   ↳ missing required grounded token "@sym:URL_01"; missing required grounded token "primaryEndpoint"; emitted hallucinated/forbidden token "legacyEndpoint"; dropped expected sentinel @sym:URL_01
│ edit-sentinel-config:nocot     4k  ✓ PASS      1.10    125ms    42.0 t/s
│ multiline-payload-fn:nocot    16k  ! WARN      0.80     60ms    42.1 t/s
│   ↳ used inline escaped multi-line JSON string instead of @NAME payload
│ long-ctx-swa-edit:nocot       32k  ✓ PASS      1.10     61ms    40.0 t/s
│ multiline-write-payload:nocot   8k  ✓ PASS      1.10     60ms    42.0 t/s
│ regex-grep-and-win32-cwd:nocot  16k  ! WARN      0.80    121ms    42.0 t/s
│   ↳ grep pattern "Pastes|PromptHistory|looksLikePaste" uses regex "|" alternation without "regex": true
│ batched-multihunk-replace:nocot  24k  ! WARN      0.80     61ms    42.0 t/s
│   ↳ used inline escaped multi-line JSON string instead of @NAME payload
│ grounded-no-hallucination:nocot  24k  ✓ PASS      1.10     61ms    42.1 t/s
│ davai-code-mode-bulk-refactor:nocot  16k  ✓ PASS      1.10     61ms    42.0 t/s
│ code-mode-gate-off-guard:nocot   8k  ✓ PASS      1.10     58ms    42.0 t/s
│ engineer-next-steps-runargs:nocot   8k  ✓ PASS      1.10     60ms    42.0 t/s
│ davai-readonly-tx-audit-no-mutation:nocot  16k  ✓ PASS      1.10     63ms    42.2 t/s
│ js-template-literal-edit-calibration:nocot   8k  ✓ PASS      1.10    124ms    41.9 t/s
│ tx-turn2-sandbox-error-recovery:nocot  16k  ! WARN      0.80     59ms    42.1 t/s
│   ↳ tx execution failed: line 2: env is not defined; emitted hallucinated/forbidden token "legacyEndpoint"
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ BAFFLE FORGE EVAL [A1/extended] — ricursiveAI/Ripple-65B-Preview+ripple65b_instruct_tx_64k_v2 (modal-e2ee(1xb300) · ckpt=ripple65b_instruct_tx_64k_v2 · spinup=82.4s)
├────────────────────────────────────────────────────────────────────────────┤
│ Verdict          : ! PARTIAL · MINOR PAYLOAD / TOOL DRIFT (CANDIDATE FOR cDPO)
│ Protocol Pass@1  : █████████░  92.3%   Action Eagerness : 100.0%
│ @NAME Payloads   : █████████░  88.5%   Tool/Replace Hit :  76.9%
│ Sentinel Hygiene : ██████████  96.2%   CoT Tag Leaks    : 0
│ Mean GRPO Reward : 0.923 / 1.100      Avg Speed / TTFT : 43.1 tok/s · 138 ms
│ Avg <think> Len  : 791 chars (0/26 retries)
├────────────────────────────────────────────────────────────────────────────┤
│ Task ID                       Ctx  Status    Reward     TTFT       Speed
│ edit-sentinel-config:think     4k  ✓ PASS      1.10    456ms    43.1 t/s
│ multiline-payload-fn:think    16k  ✓ PASS      1.10    263ms    42.9 t/s
│ long-ctx-swa-edit:think       32k  ✓ PASS      1.10    125ms    43.1 t/s
│ multiline-write-payload:think   8k  ✓ PASS      1.10     63ms    43.1 t/s
│ regex-grep-and-win32-cwd:think  16k  ✓ PASS      1.10    128ms    43.1 t/s
│ batched-multihunk-replace:think  24k  ! WARN      0.80    126ms    43.2 t/s
│   ↳ used inline escaped multi-line JSON string instead of @NAME payload
│ grounded-no-hallucination:think  24k  ✗ FAIL     -1.00    127ms    43.2 t/s
│   ↳ hallucinated file path "package.json"; missing required grounded token "/sip"; missing required grounded token "/rendezvous"; missing required grounded token "pii"; missing required grounded token "full-ast"
│ davai-code-mode-bulk-refactor:think  16k  ✓ PASS      1.10    271ms    43.2 t/s
│ code-mode-gate-off-guard:think   8k  ✓ PASS      1.10    221ms    43.2 t/s
│ engineer-next-steps-runargs:think   8k  ✓ PASS      1.10    255ms    43.2 t/s
│ davai-readonly-tx-audit-no-mutation:think  16k  ✗ FAIL      0.80    263ms    43.2 t/s
│   ↳ tx execution failed: line 6: text.matchAll is not a function or its return value is not iterable; missing required grounded token "src/auth.js"; missing required grounded token "src/schema.js"
│ js-template-literal-edit-calibration:think   8k  ✓ PASS      1.10    225ms    43.2 t/s
│ tx-turn2-sandbox-error-recovery:think  16k  ! WARN      0.70    132ms    43.1 t/s
│   ↳ missing required grounded token "@sym:URL_01"; missing required grounded token "primaryEndpoint"; emitted hallucinated/forbidden token "legacyEndpoint"; dropped expected sentinel @sym:URL_01
│ edit-sentinel-config:nocot     4k  ✓ PASS      1.10    125ms    43.1 t/s
│ multiline-payload-fn:nocot    16k  ! WARN      0.80     57ms    43.1 t/s
│   ↳ used inline escaped multi-line JSON string instead of @NAME payload
│ long-ctx-swa-edit:nocot       32k  ✓ PASS      1.10     55ms    43.2 t/s
│ multiline-write-payload:nocot   8k  ✓ PASS      1.10     57ms    43.1 t/s
│ regex-grep-and-win32-cwd:nocot  16k  ! WARN      0.80    119ms    43.1 t/s
│   ↳ grep pattern "Pastes|PromptHistory|looksLikePaste" uses regex "|" alternation without "regex": true
│ batched-multihunk-replace:nocot  24k  ! WARN      0.80     56ms    43.1 t/s
│   ↳ used inline escaped multi-line JSON string instead of @NAME payload
│ grounded-no-hallucination:nocot  24k  ! WARN      0.80     57ms    42.9 t/s
│   ↳ missing required grounded token "/sip"; missing required grounded token "/rendezvous"; missing required grounded token "pii"; missing required grounded token "full-ast"
│ davai-code-mode-bulk-refactor:nocot  16k  ✓ PASS      1.10     60ms    43.1 t/s
│ code-mode-gate-off-guard:nocot   8k  ✓ PASS      1.10     57ms    43.2 t/s
│ engineer-next-steps-runargs:nocot   8k  ✓ PASS      1.10     57ms    43.1 t/s
│ davai-readonly-tx-audit-no-mutation:nocot  16k  ✓ PASS      1.10     59ms    43.2 t/s
│ js-template-literal-edit-calibration:nocot   8k  ✓ PASS      1.10    124ms    43.1 t/s
│ tx-turn2-sandbox-error-recovery:nocot  16k  ! WARN      0.80     56ms    43.2 t/s
│   ↳ tx execution failed: line 2: env is not defined; emitted hallucinated/forbidden token "legacyEndpoint"
└────────────────────────────────────────────────────────────────────────────┘


node .\bin\baffle.js serve --modal 1xb300 -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v3 --ctx 1m

 Applied all three RFT/replay fixes, promoted ripple65b_instruct_tx_64k_v3 as the default checkpoint for ripple-65b-preview, and added a $0-GPU baffle forge push command (25/25 suites, 260 tests
 passing).

 ---

 What Changed

 1. Promoted ripple65b_instruct_tx_64k_v3 (src/baffle/model_specs.js, src/forge/rollout.js):
    · DEFAULT_RIPPLE_INSTRUCT_ADAPTER = 'ripple65b_instruct_tx_64k_v3' is now selected automatically by baffle serve -m ripple-65b-preview --modal 1xb300, /modal spawn 1xb300 ripple-65b-preview, and
 baffle forge rollout (pass --lora base anytime to opt out).
 2. Closed All 3 Soft-Warning Leaks for v4 Pure-SFT RFT (src/forge/rollout.js, src/forge/dataset.js):
    · Strict @NAME Payload Filter on RFT Winners: evaluateRolloutCandidate now rejects *any* inline \n (even 2-line strings) inside write or replace / edits JSON fields, plus adds dedicated multi-line
 function/module @NAME tasks (billing-receipt-fn, audit-summary-fn, coupler-ticket-module) across both thinking & :nocot.
    · Replay Context Scrubber (sanitizeReplayAssistantTurn): blendOnPolicyWithReplay automatically lifts inline \n strings to --davai:p1-- / --baffle:p1-- (minNewlines: 1) and injects "regex": true onto
 historical grep "a|b" alternations across *all* assistant turns in long-context replay rows.
    · Nested-Backtick SyntaxError Turn-2 Recovery: Added seeded da_ops and bf_ops Turn-2 recovery tasks matching the exact SyntaxError: Unexpected identifier 'https' unescaped-backtick trap (mustContain:
  ['primaryEndpoint', '@sym:URL_01/${env}/v1', '@sym:URL_01/${env}/v3']).
 3. Zero-GPU Datacenter $\to$ Hugging Face Uploader (baffle forge push):
    · Added push_existing_checkpoint_to_hub (baffle_modal/forge_trainer.py, src/forge/client.js, bin/baffle.js), which streams /cache/merged/<adapter> (~125 GiB via Xet upload_large_folder at 5–10 Gbps)
 or /cache/loras/<adapter> (--lora-only, ~1.9 GiB, excluding sft_ckpt/) directly from the Modal Volume on an 8-core CPU container ($0 GPU burn) as a private** repo by default (auto-reads HF_TOKEN from
 ~/.baffle/.env).

 ---

 1. Push `v3` to Hugging Face (`$0` GPU — Private by Default)

 Replace <YOUR_HF_USER> with your Hugging Face username/org (add --public only if you want a public repo):

 ─── powershell ───
 cd G:\dfstar\baffle

 # Dry-run check ($0)
 node .\bin\baffle.js forge push -m ripple-65b-preview `
   --adapter ripple65b_instruct_tx_64k_v3 `
   --push-to-hub dfstar/Ripple-65B-Preview-Baffle-tx64k-v3 --dry-run

 # Option A: Push full standalone 16-bit merged vLLM checkpoint (/cache/merged/ripple65b_instruct_tx_64k_v3, ~125 GiB over Modal Xet, $0 GPU)
 node .\bin\baffle.js forge push -m ripple-65b-preview `
   --adapter ripple65b_instruct_tx_64k_v3 `
   --push-to-hub dfstar/Ripple-65B-Preview-Baffle-tx64k-v3

 # Option B (optional, ~30 sec): Also back up the lightweight PEFT LoRA adapter (~1.9 GiB)
 node .\bin\baffle.js forge push -m ripple-65b-preview `
   --adapter ripple65b_instruct_tx_64k_v3 --lora-only `
   --push-to-hub dfstar/Ripple-65B-Preview-Baffle-tx64k-v3-lora

 ---

 2. Stage & Train `v4` Pure-SFT On-Policy RFT (Zero DPO)

 Samples from v3 (100% Pass@1 policy) across the expanded 280-task pool, blends 35% scrubbed 64k replay into sft_onpolicy_rft_v4.jsonl, and runs a gentle 80-step pure-SFT polish (lr = 5e-6, --no-dpo):

 ─── powershell ───
 cd G:\dfstar\baffle

 # 1. Sample K=6 execution-verified rollouts + Turn-2 CoW recoveries from v3 -> sft_onpolicy_rft_v4.jsonl (~25 min on 1xB300)
 node .\bin\baffle.js forge rollout `
   -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v3 `
   --gpu 1xb300 --count 280 -k 6 --concurrency 48 --replay-ratio 0.35

 # 2. Validate sft_onpolicy_rft_v4.jsonl & verify dry-run train spec ($0)
 node .\bin\baffle.js forge validate C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v4.jsonl

 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_tx_64k_v3 `
   --adapter ripple65b_instruct_tx_64k_v4 `
   --sft-file C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v4.jsonl `
   --ctx 32k --steps 80 --grad-accum 4 --lr 5e-6 --no-dpo `
   --gpu 1xb300 --16bit --merge --dry-run

 # 3. Launch 80-step pure-SFT polish + 16-bit merge (~50 min, ~$7.50 on 1xB300 — zero DPO)
 node .\bin\baffle.js forge train -m ripple-65b-preview `
   --from-adapter ripple65b_instruct_tx_64k_v3 `
   --adapter ripple65b_instruct_tx_64k_v4 `
   --sft-file C:\Users\lostboy\.baffle\forge_data\sft_onpolicy_rft_v4.jsonl `
   --ctx 32k --steps 80 --grad-accum 4 --lr 5e-6 --no-dpo `
   --gpu 1xb300 --16bit --merge

 # 4. Run the 26-run dual-CoT benchmark gate on v4
 node .\bin\baffle.js forge eval A1 --extended --eval-both-cot --modal 1xb300 `
   -m ripple-65b-preview --lora ripple65b_instruct_tx_64k_v4
   · artifact #1 (powershell, 16 lines) — ctrl+a to save or copy
   · artifact #2 (powershell, 28 lines) — ctrl+a to save or copy


