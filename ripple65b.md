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

 💭
 The user pasted logs from the --concurrency 64 Ergo run on staged_general.jsonl!
 Look at those numbers:
 · Avg generation tput: 1285.1 -> 1304.8 -> 1310.8 toks/s!
 · Reqs Running: 64, Waiting: 0
 · GPU KV cache used: ~25–27%
 · Finishing 40 prompts (120 -> 160) in 40 seconds (~1.0 prompt/s = 5,000 prompts in ~83–95 min ≈ ~$35–$45 instead of $120!).
 No file ops needed — give a crisp, concrete read on the numbers and what to run once it finishes.1,250 – 1,311 tok/s live decode (~55% faster than the --concurrency 32 run) with Waiting: 0 and KV cache
 sitting comfortably at 24–27%.

 Look at the completion pace too:
 · 120 -> 160 finished in 40 seconds (~1.0 prompt/sec — general/code/math CoTs are noticeably tighter than the infeasible MCP/CRM seeds).
 · At ~0.9–1.0 prompts/sec (~1,260 tok/s), all 5,000 prompts will wrap in ~1.4 – 1.7 hours (~$38 – $45 instead of $120!).

 When this finishes, it will automatically append to sft_distilled.jsonl and rebuild sft_trajectories.jsonl (~11,200 total SFT rows + 3,582 9-way cDPO pairs). Then you're ready to run the 30-second
 preflight and kick off Ripple-65B-Base-Preview:

 ─── powershell ───
 # 1. Verify merged corpus is 100% valid ($0 local CPU, ~2s)
 node ./bin/baffle.js forge distill --validate C:\Users\lostboy\.baffle\forge_data\sft_trajectories.jsonl

 # 2. Zero-step Ripple-65B preflight (~25s on 1×B200, ~$0.05) — verifies ChatML special tokens, 80-layer GC & loss mask
 node ./bin/baffle.js forge inspect -m ripple-65b --gpu B200 --rank 64

 # 3. Stage 1 SFT on 1×B200 (native 16-bit BF16 LoRA r=64 + embed_tokens/lm_head + in-loop probe every 50 steps)
 node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v1 `
   --rank 64 --ctx 8192 --steps 500 --no-dpo --probe-every 50 --exclude-tags alfworld
   · artifact #5 (powershell, 9 lines) — ctrl+a to save or copy

 ❯ ok, wrap up session for next agent

 💭
 Let's check ERGO_DISTILL_HANDOFF.md / ripple65b.md and git status (read / shell? No need for shell unless checking git status — wait: read ERGO_DISTILL_HANDOFF.md is already in context, let's update
 ERGO_DISTILL_HANDOFF.md or write a crisp RIPPLE_TRAIN_HANDOFF.md / update ERGO_DISTILL_HANDOFF.md so the next agent has the exact authoritative state on disk, plus deliver a concise wrap-up in chat).
 Let's check ERGO_DISTILL_HANDOFF.md and see if updating ERGO_DISTILL_HANDOFF.md (which is already tracked/uncommitted or tracked) is cleanest. Let's check recent files in root via list.```da_ops
 {"ops": [
   {"op": "list", "path": "."}
 ]}
 ─── ───

   · artifact #6 (text, 1 lines) — ctrl+a to save or copy
   no ops in that turn — asking it to continue (1)

 💭
 Oops, wait — why did it say "That turn contained no da_ops block"? Let me check my previous turn — maybe a formatting glitch? Let's write RIPPLE_TRAIN_HANDOFF.md (with overwrite: true) and read
 ERGO_DISTILL_HANDOFF.md tail if needed? No, we already read all 120 lines of ERGO_DISTILL_HANDOFF.md in turn 1! Let's update ERGO_DISTILL_HANDOFF.md via replace so there is zero file clutter and the
 next agent immediately sees the current state on disk. Let's read lines 65-120 of ERGO_DISTILL_HANDOFF.md first to be 100% byte-exact.```da_ops
 {"ops": [
   {"op": "read", "path": "ERGO_DISTILL_HANDOFF.md", "lines": [65, 120]}
 ]}
 ─── ───

   · artifact #7 (text, 1 lines) — ctrl+a to save or copy
   no ops in that turn — asking it to continue (2)

 💭
 Aha! The operator just wants a prose session wrap-up / handoff block (or maybe da_ops wasn't parsed? Wait: why did it say "That turn contained no da_ops block and no conclusion"? Let me emit a clean
 prose handoff + fenced markdown artifact with no da_ops block so the turn concludes cleanly!). Let's make sure it's crystal-clear, comprehensive, and has a fenced code block the operator can copy or
 hand directly to the next agent.Session wrap-up complete — 218 / 218 tests passing across 20 suites (npm test), sft_trajectories.jsonl validated 100% clean, and your staged_general.jsonl Ergo sweep
 (--concurrency 64, ~1,250–1,310 tok/s) is actively running untouched on Modal.

 Here is the handoff card for the next session:

 ─── markdown ───
 # Session Handoff — Ergo 10k Distillation + Ripple-65B Path-Clearing (2026-12-03)

 ## 1. Corpus & Active Distillation State (`C:\Users\lostboy\.baffle\forge_data\`)
 - **Sweep 1 (Completed — `staged_agentic_xl.jsonl`, `5,000` seeds @ `concurrency=32`):**
   - Sustained **`825.0 out tok/s`** (`0` HTTP errors), **`4,564 / 5,000` accepted (`91.3%`)** into `sft_distilled.jsonl` (`44.3 MB`).
   - `100%` lossless `reasoning_content` banked (`avgThink = 7,750 ch`, `avgText = 1,106 ch`, `0` `<ctrl1>`/`<tool_call>` bleed).
   - Merged with `2,086` multi-harness (`davai` + `davag` + `blenderbot` + `baffle`) rows -> `6,650 / 6,650` valid in `sft_trajectories.jsonl` + `3,582` 9-way `cDPO` pairs in `dpo_pairs.jsonl`.
 - **Sweep 2 (In Flight — `staged_general.jsonl`, `5,000` seeds @ `concurrency=64`):**
   - Sustaining **`1,250–1,311 out tok/s`** (`~25%` GPU KV cache used, `Waiting: 0`).
   - On completion, auto-appends to `sft_distilled.jsonl` and rebuilds `sft_trajectories.jsonl` to **`~11,200` SFT rows** (`~4.5k` Ergo agentic + `~4.6k` Ergo general/code/math/chat + `~2.1k` multi-turn 
 sovereign `bf_ops`/sentinels).

 ## 2. Code Fixes Landed This Session (`218 / 218` Tests Passing)
 1. **Python JSONL Unicode Line-Break Fix (`baffle_modal/forge_distill.py`, `baffle_modal/forge_trainer.py`):**
    - Replaced `.splitlines()` with `.split("\n")` (and `newline="\n"` on Volume checkpoint files) so `U+2028`/`U+2029`/`U+0085` inside JS `JSON.stringify` strings (`46` rows in `staged_general.jsonl`) 
 never tear JSONL lines in half during distillation or training.
 2. **Ripple-65B Training & Serving Path-Clearing:**
    - `baffle_modal/ephemeral_vllm.py`: Provisioned `ephemeral_disk=524288` (`512 GiB` NVMe) on all 3 GPU serving workers (`stable`, `nightly`, `ergo`) so single-GPU 130 GiB `/tmp/model_nvme` staging 
 never hits `ENOSPC`.
    - `baffle_modal/forge_trainer.py` + `baffle_modal/vllm_runtime.py`: Persist `chat_template.jinja` into `/cache/loras/<adapter>` on rolling/final saves and fall back to `SOVEREIGN_CHATML_TEMPLATE` 
 when serving unmerged LoRAs on base checkpoints; also bound `<|im_end|>` onto `model.generation_config.eos_token_id` in the `load_saved_peft_directly` branch (`--resume`, `--dpo-only`, `--from-adapter`,
  `merge_only`).
    - `baffle_modal/forge_trainer.py`: Host-side `_read_maybe_slice` now drops banked `reasoning_content` / `chosenReasoning` before `gzip.compress` when `cot_mode != "keep"`, cutting Modal gRPC dataset 
 uploads `3–4×`.
    - `baffle_modal/forge_probe.py`: Added `PROBE_SYSTEM_PROMPT` to `default_probe_prompts()` so `--probe-every` evaluates `Ripple-65B-Base-Preview` with `system` + `user` Sovereign ChatML framing.
    - `src/baffle/modal_ephemeral.js` + `src/ui/App.js`: Added `'b200'`/`'h200'`/`'h100'` aliases to `MODAL_GPU_CONFIGS` and routed `[h]` hot-spawn on `ripple-65b` to `2xb200`.
 3. **Harvest & Validator Hygiene (`src/harness/loop.js`, `src/forge/dataset.js`, `src/forge/verifier.js`, `src/forge/distill.js`):**
    - Masked code fences, `--<ns>:NAME--` payloads, and inline backticks inside `stripResidualThinkTags` (with iterative unmasking) and balanced truncated assistant fences so meta-sessions discussing 
 `<think>` / `<tool_call>` validate `100%` clean.
 4. **Live Monitor SSE & Web Workbenches (`src/server/monitor_server.js`, `serve.html`, `forge.html`):**
    - Wired active `ForgeTrainController` events (`telemetry`, `probe`, `stage`) into `/api/monitor/stream` SSE.
    - Updated `serve.html` with `ripple-65b` (`2×B200`) and `ergo` (`4×B200` `TP=4 + EP` + unified `ergo` parser) presets.
    - Updated `forge.html` with a multi-model (`Ripple-65B`, `Inkling-2-Mini`, `AREX-2`) VRAM/cost/CLI simulator, `--cot strip|keep`, purple diamond `--probe-every` trajectory markers, and 
 `base-runon-user-turn` / `leaked-cot-think-tag` `cDPO` tabs.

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
   --rank 64 --ctx 8192 --add-steps 2200 --no-dpo --probe-every 100 --exclude-tags alfworld --merge-16bit

 5. Stage 2 Margin-Capped cDPO branch + A1 Ablation Eval on 2×B200
 node ./bin/baffle.js forge train -m ripple-65b --gpu B200 --adapter ripple65b_bf_ops_v2 `
   --from-adapter ripple65b_bf_ops_v1 --dpo-only --steps 40 --rank 64 --ctx 8192 --merge-16bit
 node ./bin/baffle.js forge eval A1 --modal 2xb200 -m ripple-65b --lora ripple65b_bf_ops_v2
 ─── ───

   · artifact #8 (markdown, 47 lines) — ctrl+a to save or copy
                                                                      

 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers ergo `
   --count 5000 `
   --concurrency 64
 *(Or add --max-tokens 32768 / --concurrency 96 if you want even longer CoT or higher KV utilization.)*

 node ./bin/baffle.js forge distill `
   --seeds C:\Users\lostboy\.baffle\forge_data\staged_agentic_xl.jsonl `
   --teachers ergo --max-tokens 32768 `
   --count 3400 `
   --concurrency 96








3. Now let's contrast the current ripple65b (baffle forge) strategy against OPD / MOPD / On-Policy Self-Distillation across every concrete engineering axis:
    · Where you are in the SFT -> RL -> OPD stack right now:
      Ripple-65B-Base-Preview is a pure pretrain checkpoint (0 ChatML, 0 <|im_end|>, <think>/</think> freshly mean-initialized at IDs 100278/100279). OPD cannot run cold on a raw base model
  — if you sample y ~ pi_student(. | x) before SFT, Ripple-65B emits raw web/code continuation without <|im_end|> or bf_ops, so the teacher is grading gibberish prefixes. Even
 DeepSeek-V4.1, Qwen3, Kimi K3, and MiMo-V2 run off-policy SFT first (SFT -> ... -> OPD). Your current ripple65b_bf_ops_v1 run is that mandatory Stage 1 SFT bootstrap.
    · Core Algorithmic Contrast (Off-Policy SFT + 9-Way cDPO vs. OPD / MOPD):
      1. Rollout distribution (x, y source):
         · *Current Ripple-65B (forge distill + SFT + cDPO)*: Off-policy. Amazon-FMR/Ergo (1.1T MoE) + harvested human/agent sessions (davai, baffle, davag, blenderbot) generate the
 trajectories; Ripple-65B minimizes forward KL / cross-entropy $-\sum_t \log \pi_\theta(y^*_t \mid x, y^*_{<t})$ on teacher prefixes, followed by sequence-level cDPO on
 synthetic/multi-teacher rejected pairs.
         · *Exposure-bias gap (the "chess blunder" problem in the video)*: During multi-turn bf_ops execution, the moment Ripple-65B writes a slightly off-distribution thought, sentinel, or
  partial replace block at turn 2, it lands in a state Ergo never visited. Off-policy SFT never taught it how to recover from *its own* intermediate token distribution.
         · *OPD*: On-policy student rollouts + token-level reverse KL. Ripple-65B generates its own trajectory $y \sim \pi_\theta(\cdot \mid x)$ (including inside the real baffle
 filesystem/verifier loop), and the teacher evaluates $\log \pi_{\text{teacher}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$ at every token $t$.
      2. Credit assignment granularity:
         · *SFT*: Dense per-token, but off-policy (imitates teacher states only).
         · *RL (GRPO / scoreCompletion verifier)*: On-policy, but sparse sequence-level scalar (0/1 at <|im_end|> — if token 412 had an inline JSON escape or bad path, all 1,500 tokens
 share one penalty, costing 10–25× more GPU hours).
         · *cDPO (current Stage 2 in forge_trainer.py)*: Off-policy (unless regenerated from student) and sequence-level log-ratio margin ($\beta \log
 \frac{\pi_\theta(y^+)}{\pi_{\text{ref}}(y^+)} - \beta \log \frac{\pi_\theta(y^-)}{\pi_{\text{ref}}(y^-)}$). Great for killing categorical syntax attractors (<tool_call>, missing
 <|im_end|>), weak at pinpointing *which move* in a 6-turn debugging trace went sideways.
         · *OPD*: On-policy + dense per-token advantage $A_t = \text{clip}(\log \pi_{\text{teacher}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t}), -R_{\max}, R_{\max})$. Grades
  every token of Ripple-65B's actual rollout.
      3. Multi-Teacher Routing (Your Best-of-K vs. Xiaomi/DeepSeek/Kimi MOPD):
         · *Current forge distill*: Runs Best-of-K sequence selection across teachers (ergo, arex-2, deepseek-v4.1-flash) offline, or mixes datasets (staged_agentic_xl + staged_general +
 local bf_ops) in data space.
         · *MOPD*: Routes each domain (bf_ops coding, general math/QA, tool-repetition recovery) or reasoning effort (low/high/max via enable_thinking) to a specialized teacher in logit 
 space on student rollouts—fusing skills without weight-averaging interference or style tug-of-war.
      4. Cross-Tokenizer Hurdle (Why Ergo -> Ripple-65B did SFT, and what OPD requires):
         · Crucial practical constraint the video glosses over: Exact token-level OPD ($\log \pi_{\text{teacher}}(y_t \mid x, y_{<t})$) requires the teacher and student to share the same 
 tokenizer/vocabulary (like Qwen3-235B -> Qwen3-8B, DeepSeek-V4 -> V4-Flash, Inkling-2 -> Inkling-2-Small), OR use a cross-tokenizer alignment loss (ULDs / byte-level span logprobs), OR
 On-Policy Self-Distillation.
         · Here, Ripple-65B-Base has ricursive vocab (100,280 tokens, <|im_start|>=100264), whereas Amazon-FMR/Ergo (ergo_moe), Qwen3.8/AREX-2 (151,936), and DeepSeek-V4.1 use different 
 tokenizers! So Ergo *could not* directly grade Ripple-65B token-by-token without cross-vocab byte-span projection.
      5. **Where OPD unlocks massive leverage for Ripple-65B *immediately after* your current SFT run finishes**:
         · Trick 1 — Thinking Machines' On-Policy Self-Distillation (Zero Tokenizer Mismatch!):
           Once ripple65b_bf_ops_v1 finishes SFT, Ripple-65B itself becomes both student and teacher (100% identical 100,280 tokenizer!):
           · Context/Rulebook Distillation (Inkling-2 Small pattern): Student rolls out with a lean/zero system prompt; Teacher (ripple65b_bf_ops_v1 frozen base+adapter, i.e.,
 disable_adapter() vs rulebook-prompted adapter, or same weights conditioned on the full bf_ops rulebook + anti-repetition spec + repo context / verifier error trace) scores the student's
 exact token IDs in a single forward pass! Internalizes bf_ops rules, conciseness, and tool-repetition avoidance into weights so runtime prompts stay tiny.
           · CoT-to-Direct Effort Distillation (Kimi K3 pattern): Teacher conditioned with <think>...</think> (enable_thinking=true) or privileged workspace hints grades student rollouts
 across effort levels.
         · Trick 2 — Fixing MiMo-style Agentic Failure Modes (Tool-Call Repetition / Bad Edits):
           Just like MiMo-V2.6-Flash-MOPD targeted read_file("main.py") loops for 4% of RL cost, once you evaluate ripple65b_bf_ops_v1 on baffle forge eval, any multi-turn loops (repeated
 read/grep, replace mismatch retries) can be fixed with 200–400 steps of on-policy self-distillation or on-policy cDPO (student generates rollout $\to$ verifier catches failure $\to$
 teacher/prompted-self scores/rewrites from the divergence point).
         · VRAM / Compute Math on your B200 setup:
           Right now 1×B200 uses 156.89 / 178.36 GiB (126.72 GiB BF16 base + LoRA + embed_tokens/lm_head + ~30 GiB activations/optimizer).
           In LoRA Self-OPD, the teacher and student share the exact same 126.7 GiB frozen BF16 base weights in VRAM! You don't load a second 65B model:
           1. Roll out batch with active student LoRA (fast with SWA + Global NoPE KV cache).
           2. Forward pass 1 (torch.no_grad(), teacher prompt / rulebook + teacher adapter) $\to$ cache target token logprobs logp_T ([B, T] floats = kilobytes, not full [B, T, 100280]
 logits!).
           3. Forward+backward pass 2 (student prompt + student LoRA) $\to$ minimize reverse-KL / OPD policy gradient loss against logp_T. Fits on the exact same 1×B200 ($6.25/hr)!
