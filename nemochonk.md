# `NemoChonk` (`95B` & `422B`) Custom Tekken-v15 Template & `UltraTerminal` Multi-Model Benchmark Specification (`nemochonk.md`)

## 1. Objective & Scope

Deliver two tightly integrated capabilities in `baffle`:

1. **First-Class Sovereign Support for Mistral 5 `NemoChonk` (`95B` Nano & `422B` Flash) with Full Custom `baffle_nemochonk_v15.jinja`:**
   - Enable **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`95B` total / `7B` active, `~58 GiB` MXFP4, **single-GPU `TP=1`** on `1×B200`, `1×H200`, `1×H100`, or `RTX-PRO-6000`) and **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (`422.1B` total / `24.1B` active, `258 GB` MXFP4, `TP=2` on `2×B200`/`2×B300` or `TP=4` on `4×B200`/`4×H200`) across `baffle serve`, `baffle --modal`, `baffle forge bench`, `baffle forge eval`, `baffle forge distill`, `baffle forge template`, and `baffle forge ut-bench`.
   - Ship **`baffle_modal/templates/baffle_nemochonk_v15.jinja`** + a control-token-exact **Tekken v15 Renderer (`baffle_modal/nemochonk_template.py`)** so NemoChonk gains 100% of `baffle_deepseek_v41.jinja`'s ergonomics: KV-prefix-invariant tail `<turn_mode />`, multi-step active-episode `[THINK]...[/THINK]` retention across `bf_results` observations, `prefill_thinking` / `prefill_assistant` stream continuation, Multi-Trunk KV-Forest `boost`, and `-100` response-only SFT loss masking — **with zero Tekken control-token ID drift**.
2. **Air-Gapped `UltraTerminal` Open-Source Model Benchmark Suite (`baffle forge ut-bench`):**
   - Benchmark all registered open-weight models head-to-head on `harness-hub/UltraTerminal` (`ut_dev_panel_100.jsonl`, `100` held-out tasks across `4` strata) with **zero local Docker** on the operator machine and **strictly zero network access (`block_network=True` / `unshare -rn`) for the LLM** during Phase-1 execution.
   - Support both `--runner modal-sandbox` (pinned `cr.hf.co/harness-hub/uth-base:<tag>` images on Modal CPU sandboxes) and `--runner baremetal` (isolated local workspace + network namespace jail on bare-metal Linux/WSL2 hosts).

---

## 2. `NemoChonk` Architecture, Checkpoint Physics & Serving Requirements

### 2.1 Grounded Checkpoint Specifications (`params.json` + `tekken.json`)

Both checkpoints ship Mistral's consolidated safetensors format (`consolidated-00001-of-NNNNN.safetensors`, `consolidated.safetensors.index.json`, `params.json`, `tekken.json` v15 — **no `config.json`, no `tokenizer.json`, and no `tokenizer_config.json`**):

| Property | `NemoChonk-Nano-95B-A7B-Preview` *(Mistral 5 Nano)* | `NemoChonk-Flash-422B-A24B-Preview` *(Mistral 5 Flash)* |
|---|---|---|
| **Aliases in `baffle`** | `nemochonk-nano`, `nemochonk-95b`, `mistral-5-nano` | `nemochonk-flash`, `nemochonk-422b`, `mistral-5-flash`, `nemochonk` |
| **Total / Active Params** | `95B` total · `7B` active/token | `422.1B` total · `24.1B` active/token |
| **Checkpoint Footprint** | `~58 GiB` (`4` safetensors shards, MXFP8 trunk + MXFP4 experts) | `~241 GiB` / `258 GB` (`13` × `20 GB` shards, BF16 trunk + MXFP4 experts) |
| **Hybrid Backbone** | GDP Linear Attention + DSA Sparse-MQA (`fp8_ds_mla` KV) | `92` sublayers: GDP (`40` heads, `mamba2` gate, `3` Householder) + DSA Sparse-MQA (`32` Q / `1` KV head, `head_dim=256`, `topk=2048`, `fp8_indexer`, `fp8_kv_cache`) + `3`-stream Wide Residual |
| **MoE Topology** | Routed MXFP4 experts + shared expert | `512` routed MXFP4 experts (`top-10` active + `1` shared, `shortcut_moe_pos1=true`, `expert_latent_dim=1536`) |
| **Context Window** | `1,048,576` (`1M` tokens, `nope="nope"`) | `1,048,576` (`1M` tokens, `nope="nope"`) |
| **Built-In Speculative** | `3`-token Multi-Token Prediction (`mtp.depth=3`) | `3`-token Multi-Token Prediction (`mtp.depth=3, is_moe=true`) |
| **Vision Encoder** | Pixtral ViT (`1540px`; bypassed via `--limit-mm-per-prompt '{"image":0}'` for CLI/code) | `30`-layer Pixtral ViT (`hidden=2048`; bypassed via `--limit-mm-per-prompt '{"image":0}'` for CLI/code) |
| **Modal Serve GPU** | **`1×B200` (`TP=1`, default)**, `RTX-PRO-6000` (`96 GiB`), `1×H200`, `1×H100` | **`4×B200` (`TP=4`, default)**, `2×B200` (`TP=2`), `2×B300` (`TP=2`), `4×H200` (`TP=4`), `8×H100` (`TP=8`) |
| **Host Container RAM** | `128 GiB` (`131072` MiB) | `384 GiB` (`393216` MiB) serve · `512 GiB` (`524288` MiB) train |
| **Parallelism Constraint** | `TP=1` | **Pure Tensor Parallelism ONLY** (`requires_expert_parallel=False`; EP is unvalidated in `Mistral5-NemoChonk-Preview`) |

### 2.2 Mandatory Sampling & Request Invariants

1. **Sampling (`temperature=1.0, top_p=1.0, min_p=0.005`):**
   - Mistral's serving specification explicitly warns that **`top_p=0.95` increases endless generation loops** on NemoChonk, and **`min_p` is NOT a server default** — it must be sent in every `/v1/chat/completions` JSON payload.
   - Extend `ModelFamilySpec` (`baffle_modal/model_specs.py`), `SOVEREIGN_MODEL_PROFILES` (`src/baffle/model_specs.js`), `build_vllm_chat_payload()` (`baffle_modal/vllm_runtime.py`), and `ModalEphemeralManager.asProviderAdapter()` (`src/baffle/modal_ephemeral.js`) with `default_min_p: float | None = None` (`0.005` on `nemochonk_moe`).
2. **Reasoning Effort Enum (`"low" | "high" | "max"`):**
   - `tekken.json` (`model_settings_builder.reasoning_effort`) accepts `None` or `{"low", "high", "max"}` (default `"high"` in `tekken.json`; vLLM defaults to `"low"` if omitted).
   - Normalize Baffle's continuous (`0..100`) and named (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) efforts in `normalize_nemochonk_reasoning_effort()`:
     - `none` / `minimal` / `low` / `0..30` $\rightarrow$ `"low"` (plus `enable_thinking=False` empty `[THINK][/THINK]` prefill when `none` or `0` is requested under `baffle_nemochonk_v15.jinja`!)
     - `medium` / `high` / `31..75` $\rightarrow$ `"high"`
     - `xhigh` / `max` / `76..100` $\rightarrow$ `"max"`
3. **Native Tool-Token Masking (`extra_bad_words`):**
   - Mask `("[TOOL_CALLS]", "[AVAILABLE_TOOLS]", "[ARGS]", "[CALL_ID]")` alongside `DEFAULT_BAD_WORDS` so NemoChonk never drifts out of fenced ```` ```bf_ops ```` / `tx` into raw Tekken tool-call control tokens.

### 2.3 Dedicated Modal Container Image (`variant = "nemochonk"`)

Upstream PyPI/nightly vLLM does not yet contain NemoChonk's GDP + DSA Sparse-MQA + `PackMxfp4RoutedExperts` model classes. Mirroring `ergo_image`, add `nemochonk_image` to `baffle_modal/ephemeral_vllm.py` (reused by `baffle_modal/forge_distill.py` with zero duplicate builds):

- Base: `nvidia/cuda:13.2.1-devel-ubuntu24.04` (or `debian_slim(python_version="3.11")` + CUDA 13.2 toolchain) with Python `3.11`, `uv`, `pynacl>=1.5.0`, `fastapi>=0.133.0,<0.137.0`, `uvicorn>=0.34.0`, `httpx>=0.28.0`, `huggingface_hub[hf_transfer]>=2.6.0`.
- Install `mistral/Mistral5-NemoChonk-Preview` (`commit 16916ca8d880553d3fa46e40715654c1b6d2f2c3`):
  - **Fast precompiled wheel layer (Hopper + Blackwell compatible, ~90s image build):**
    `VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 uv pip install --system --no-build-isolation '.[runai]'` (pulls `vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl` + `mistral_common[image]>=2.0.0rc1`, `flashinfer-python==0.7.6.post1`, `humming-kernels[cu13]==0.1.20`, `quack-kernels==0.6.5`, `tokenspeed-mla==2.0.3`, `nvidia-cutlass-dsl[cu13]==4.8.0`).
  - *(Optional Phase-2 SM100/SM103 FlashMLA source-build toggle via `BAFFLE_NEMOCHONK_BUILD_SM100=1` compiling `TORCH_CUDA_ARCH_LIST="10.0;10.3"` once into a cached Modal image layer if Triton Sparse-MQA prefill ever bottlenecks >256k context.)*
- `build_vllm_serve_cmd()` flags for `nemochonk_moe`:
  - `--tokenizer-mode baffle_mistral` (registered by our custom renderer wrapper; falls back to `mistral` if `--raw-mistral-renderer` is requested)
  - `--config-format mistral`
  - `tp_size > 1`: `--load-format runai_streamer --model-loader-extra-config '{"distributed": true}'` (or `--load-format mistral` when `tp_size == 1`)
  - `mode == "interactive"` and speculative enabled: `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`
  - `--reasoning-parser mistral` (extracts `[THINK]...[/THINK]` token `34..35` spans into `reasoning_content` / `reasoning` deltas)
  - `--limit-mm-per-prompt '{"image":0}'` (skips 30-layer Pixtral ViT warmup & frees KV memory).

---

## 3. Full Custom `baffle_nemochonk_v15.jinja` & Control-Token-Exact Tekken v15 Renderer

### 3.1 Why Stock `MistralTokenizer` Rejects `--chat-template` (and How We Solve It Cleanly)

In `vllm/tokenizers/mistral.py`:
1. `validate_request_params()` raises `VLLMValidationError("chat_template is not supported for Mistral tokenizers")` whenever `request.chat_template` or `request.chat_template_kwargs` is non-`None`.
2. Tekken v15 (`tekken.json`, `vocab_size = 262,144`, `default_num_special_tokens = 1,000`) marks structural chat delimiters as `is_control: true`, meaning standard `tekken.encode(text)` treats literal `"[INST]"` in plain text as ordinary BPE subwords rather than control token ID `3`:

| Tekken v15 ID | Literal Token String | `is_control` | Semantics |
|---:|---|---:|---|
| `1` | `<s>` | `true` | BOS |
| `2` | `</s>` | `true` | EOS (turn stop) |
| `3` | `[INST]` | `true` | Open user / observation turn |
| `4` | `[/INST]` | `true` | Close user / observation turn |
| `5` / `6` | `[AVAILABLE_TOOLS]` / `[/AVAILABLE_TOOLS]` | `true` | Tool schema block *(omitted when `enable_ops=true` — saves ~1,000 prompt tokens!)* |
| `7` / `8` | `[TOOL_RESULTS]` / `[/TOOL_RESULTS]` | `true` | Native tool result block |
| `9` | `[TOOL_CALLS]` | `true` | Native tool invoke *(masked in `extra_bad_words`)* |
| `17` | `[SYSTEM_PROMPT]` | `true` | Open system prompt |
| `18` | `[/SYSTEM_PROMPT]` | `true` | Close system prompt |
| `34` | `[THINK]` | `false` | Open reasoning trace |
| `35` | `[/THINK]` | `false` | Close reasoning trace |
| `36` | `[MODEL_SETTINGS]` | `true` | Open per-turn model settings JSON (`{"reasoning_effort": "high"}`) |
| `37` | `[/MODEL_SETTINGS]` | `true` | Close per-turn model settings JSON |

### 3.2 `baffle_modal/templates/baffle_nemochonk_v15.jinja` Blueprint

Our custom Jinja template renders human-readable Tekken v15 markup (inspectable in `baffle forge template nemochonk-flash` and `/template.html`) while preserving **100% of NemoChonk's pretrained control-token grammar**:

```jinja
{#- Baffle Custom Tekken-v15 Agentic Template for Mistral 5 NemoChonk (95B Nano & 422B Flash) -#}
{%- set has_sys = (messages | length > 0) and (messages[0]['role'] == 'system') -%}
{%- set raw_sys = messages[0]['content'] if has_sys else '' -%}
{%- set eff_ops = (enable_ops if enable_ops is defined else ('# The bf_ops protocol' in raw_sys or '# The da_ops protocol' in raw_sys or '```bf_ops' in raw_sys or '```da_ops' in raw_sys)) -%}
{%- set eff_tx = (enable_tx if enable_tx is defined else (code_mode if code_mode is defined else ('Code Mode (`tx` op' in raw_sys))) -%}
{%- set eff_eng = (enable_engineer if enable_engineer is defined else ('Engineer mode:' in raw_sys or 'Next Steps' in raw_sys)) -%}
{%- set eff_ag = (agentic_mode if agentic_mode is defined and agentic_mode else '') -%}
{%- set eff_tail = (tail_turn_mode if tail_turn_mode is defined else true) -%}
{%- set eff_drop_cot = (drop_thinking if drop_thinking is defined else true) -%}
{#- Map reasoning_effort to NemoChonk's native enum ("low" | "high" | "max"), supporting zero-CoT (:nocot) via empty [THINK][/THINK] prefill! -#}
{%- set raw_re = (reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high') -%}
{%- set eff_think = (enable_thinking if enable_thinking is defined else (false if raw_re in ['none', '0', 0] else true)) -%}
{%- if raw_re in ['max', 'xhigh'] or (raw_re is integer and raw_re >= 76) -%}
    {%- set nc_effort = 'max' -%}
{%- elif raw_re in ['none', 'minimal', 'low'] or (raw_re is integer and raw_re <= 30) -%}
    {%- set nc_effort = 'low' -%}
{%- else -%}
    {%- set nc_effort = 'high' -%}
{%- endif -%}
{#- Locate last genuine human user message (ignoring bf_results / da_results tool observations) so active-episode [THINK] survives across multi-step loops! -#}
{%- set ns = namespace(last_human_idx=-1, last_user_idx=-1) -%}
{%- for m in messages -%}
    {%- if m['role'] == 'user' -%}
        {%- set ns.last_user_idx = loop.index0 -%}
        {%- set mtxt = m['content'] or '' -%}
        {%- if '```bf_results' not in mtxt and '```da_results' not in mtxt and not mtxt.startswith('Results of your bf_ops batch') and not mtxt.startswith('Results of your da_ops batch') -%}
            {%- set ns.last_human_idx = loop.index0 -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{{- '<s>' -}}
{#- 1. Prefix-Invariant [SYSTEM_PROMPT] (never embeds per-leaf effort/role/lens when tail_turn_mode=true!) -#}
{%- if has_sys or eff_ops or eff_tx or eff_eng -%}
    {{- '[SYSTEM_PROMPT]' -}}
    {%- if '<harness_mode ' not in raw_sys -%}
        {{- '<harness_mode ops="' ~ ('enabled' if eff_ops else 'disabled') ~ '" tx="' ~ ('enabled' if eff_tx else 'disabled') ~ '" engineer="' ~ ('enabled' if eff_eng else 'disabled') ~ '"' ~ (' agentic="' ~ eff_ag ~ '"' if eff_ag else '') ~ ' />' -}}
        {%- if raw_sys -%}{{- '\n\n' ~ raw_sys -}}{%- endif -%}
    {%- else -%}
        {{- raw_sys -}}
    {%- endif -%}
    {{- '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{#- 2. Conversation Turns -#}
{%- for m in messages -%}
    {%- set idx = loop.index0 -%}
    {%- if idx == 0 and has_sys -%}
    {%- elif m['role'] == 'user' -%}
        {{- '[INST]' ~ (m['content'] or '') -}}
        {%- if eff_tail and idx == ns.last_user_idx and (turn_role is defined or turn_lens is defined or reasoning_effort is defined) -%}
            {{- '\n<turn_mode effort="' ~ nc_effort ~ '" think="' ~ ('on' if eff_think else 'off') ~ '"' ~ (' role="' ~ turn_role ~ '"' if turn_role is defined and turn_role else '') ~ (' lens="' ~ turn_lens ~ '"' if turn_lens is defined and turn_lens else '') ~ ' />' -}}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif m['role'] == 'assistant' -%}
        {%- set keep_cot = (not eff_drop_cot) or (idx > ns.last_human_idx) -%}
        {{- '[MODEL_SETTINGS]{"reasoning_effort": "' ~ nc_effort ~ '"}[/MODEL_SETTINGS]' -}}
        {%- if keep_cot and m.get('reasoning_content') -%}
            {{- '[THINK]' ~ m['reasoning_content'] ~ '[/THINK]' -}}
        {%- endif -%}
        {{- (m['content'] or '') -}}
        {%- if not m.get('wo_eos', false) -%}{{- '</s>' -}}{%- endif -%}
    {%- endif -%}
{%- endfor -%}
{#- 3. Generation Prompt + Tail [MODEL_SETTINGS] + Zero-CoT / Prefill Continuation -#}
{%- if add_generation_prompt -%}
    {{- '[MODEL_SETTINGS]{"reasoning_effort": "' ~ nc_effort ~ '"}[/MODEL_SETTINGS]' -}}
    {%- if prefill_thinking is defined and prefill_thinking -%}
        {{- '[THINK]' ~ prefill_thinking ~ '[/THINK]' -}}
    {%- elif not eff_think -%}
        {{- '[THINK][/THINK]' -}}
    {%- else -%}
        {{- '[THINK]' -}}
    {%- endif -%}
    {%- if prefill_assistant is defined and prefill_assistant -%}
        {{- prefill_assistant -}}
    {%- endif -%}
{%- endif -%}
```

### 3.3 Control-Token-Exact Tekken v15 Compiler (`baffle_modal/nemochonk_template.py`)

To turn the rendered Jinja string into **exact Tekken v15 token IDs** without `is_control: true` BPE splitting and without `MistralTokenizer.validate_request_params` rejecting `chat_template_kwargs`:

1. **`encode_nemochonk_jinja_to_token_ids(rendered: str, tekken_tok) -> list[int]`:**
   - Splits `rendered` via a single compiled regex matching the exact structural Tekken tags:
     `<s>` (`1`), `</s>` (`2`), `[INST]` (`3`), `[/INST]` (`4`), `[AVAILABLE_TOOLS]` (`5`), `[/AVAILABLE_TOOLS]` (`6`), `[TOOL_RESULTS]` (`7`), `[/TOOL_RESULTS]` (`8`), `[TOOL_CALLS]` (`9`), `[SYSTEM_PROMPT]` (`17`), `[/SYSTEM_PROMPT]` (`18`), `[ARGS]` (`32`), `[CALL_ID]` (`33`), `[THINK]` (`34`), `[/THINK]` (`35`), `[MODEL_SETTINGS]` (`36`), `[/MODEL_SETTINGS]` (`37`).
   - User-supplied untrusted text inside `messages[i]["content"]` has any accidental literal `[INST]` / `[/SYSTEM_PROMPT]` / `</s>` defanged via `injection_guard.js` / ZWSP before Jinja rendering so prompt content can never forge a Tekken control boundary!
   - Emits the exact integer ID for each matched tag and encodes intervening text spans via `tekken_tok.encode(span, bos=False, eos=False)`.
2. **Zero-Fork vLLM Renderer Registration (`baffle_modal/nemochonk_renderer_plugin.py`):**
   - Registers `renderer_mode = "baffle_mistral"` in `vllm.renderers.registry.RENDERER_REGISTRY` (and `tokenizer_mode = "baffle_mistral"` in `vllm.tokenizers.registry.TokenizerRegistry`, subclassing `MistralTokenizer` with `validate_request_params` permitting `chat_template_kwargs`).
   - Result:
     - `K * M <= 128` KV-Forest `boost` leaves share **100% of historical PagedAttention KV blocks** up to the final `[INST]...[/INST][MODEL_SETTINGS]` tail!
     - `:nocot` fast scouts (`enable_thinking=False`) prefill `[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][THINK][/THINK]` (`[1, ..., 36, ..., 37, 34, 35]`) and immediately emit ```` ```bf_ops ```` with 0 wasted thinking tokens.
     - `BaffleVllmLogitsProcessor` (`baffle_modal/protocol_logits.py`), `ThinkTagStreamSplitter` (`src/baffle/modal_ephemeral.js`), and `stripResidualThinkTags` (`src/harness/loop.js`) recognize `[THINK]` / `[/THINK]` identically to `<think>` / `</think>`.
     - `forge_trainer.py` computes exact `-100` response-only SFT loss masks on `[INST]...[/INST][MODEL_SETTINGS]...[/MODEL_SETTINGS]` boundaries (`instruction_part="[INST]"`, `response_part="[/MODEL_SETTINGS]"`).

---

## 4. `UltraTerminal` Multi-Model Benchmark Architecture (`baffle forge ut-bench`)

### 4.1 Grounded Audit of `harness-hub/UltraTerminal` (`ut_dev_panel_100.jsonl`)

Live inspection of `data/hard.jsonl` (`2,326` tasks; `100` in `pool == "dev_panel_100"` / `usage == "held_out_eval"`) confirms **4 distinct benchmark strata**, each pointing to anonymous public images on Hugging Face Container Registry (`cr.hf.co/harness-hub/uth-base:<16-hex>`):

| Stratum (`dev_panel_stratum`) | Tasks | Workspace Dir | Grader (`tests/test.sh`) | Pre-Stage Catch Discovered in Live `task.toml` |
|---|---:|---|---|---|
| **`termgrade_heldout`** | `25` | `/app` | Offline `/opt/verifier_venv/bin/pytest /tests/test_outputs.py` $\rightarrow$ `/logs/verifier/reward.txt` (`0` or `1`) | 100% self-contained in image (`rm -f /tests/*.py /solution/*` already baked!) |
| **`seta_evolve_heldout`** | `20` | `/app` | Offline `/opt/verifier_venv/bin/pytest /tests/test_outputs` $\rightarrow$ `/logs/verifier/reward.txt` (`0` or `1`) | 100% self-contained in image (`strict_offline_ready = true`) |
| **`smoldataenvs_eval`** | `30` | `/workdir` | Offline `python3 /tests/grader.py < /workdir/answer.txt` $\rightarrow$ `/logs/verifier/reward.txt` (`0.0` or `1.0`) | **`data_staging_mode = "hf_bucket_host_stage"`**: `healthcheck` runs `pull_bucket.py` from `hf://buckets/AdithyaSK/jupyter-agent-kaggle-all/<BUCKET_PREFIX>`. Must be pre-staged by orchestrator *before* Phase-1 air-gap! |
| **`dataworld_bench`** | `25` | `/app` | Rubric grader (`tests/grade.py` + `judge.py`, normalized `[0..100]` $\rightarrow$ `[0.0..1.0]`) | **`data_staging_mode = "pinned_hf_fetch_data_manifest"`**: `environment/fetch_data.py` pulls pinned `data_manifest.json` files into `/app/data/` pre-Phase-1; Phase-2 verifier requires an OpenAI/Anthropic-compatible judge endpoint (or `--deterministic-only` runs the 75 deterministic tasks with `$0` judge API!). |

### 4.2 Four-Plane Disaggregated Topology (Zero Local Docker · Zero LLM Network Access)

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ PLANE 0: Local Bare-Metal Orchestrator (Windows / Linux / macOS — 0 Local Docker!)     │
│   `node ./bin/baffle.js forge ut-bench` (`src/forge/ultraterminal.js`)                 │
│   - Drives exact Baffle `bf_ops` + Copy-on-Write `tx` + jailed `shell` turn loop       │
│   - Supports `--agentic solo | boost | shard`, `--effort low|high|max`, `--ctx 128k`   │
│   - Checkpoints per-task results + transcripts to `eval_sweep/ultraterminal/<run>/`    │
└───────────────────┬────────────────────────────────────────────────┬───────────────────┘
                    │ E2EE X25519 + XChaCha20                        │ RPC (file/tx/exec)
                    ▼                                                ▼
┌───────────────────────────────────────────┐  ┌─────────────────────────────────────────┐
│ PLANE 1: Ephemeral E2EE GPU Worker        │  │ PLANE 2: Air-Gapped Task Workspace      │
│ (`baffle_modal/ephemeral_vllm.py`)        │  │ (`baffle_modal/harbor_runner.py`)       │
│ - `HF_HUB_OFFLINE=1`                      │  │ Backend A (`--runner modal-sandbox`):   │
│ - Continuous batching across `C=16..32`   │  │ - `modal.Image.from_registry(cr.hf.co)` │
│   concurrent UltraTerminal tasks          │  │ - `block_network=True` (0 internet!)    │
│ - Models:                                 │  │ - Pre-staged `/home/user/input` &       │
│   • NemoChonk-Nano-95B (`1xB200` / 6000)  │  │   `/app/data` from `baffle-ut-cache`    │
│   • NemoChonk-Flash-422B (`4xB200`/`2xB200`)│ │ - `/tests` & `/solution` ABSENT!        │
│   • DeepSeek-V4.1-Flash-1214 (`4xB200`)   │  │ Backend B (`--runner baremetal`):       │
│   • Amazon-FMR/Ergo (`4xB200`)            │  │ - Local temp dir + `unshare -rn` /      │
│   • Ripple-65B-Preview (`1xB300`)         │  │   `bwrap --unshare-net` Linux air-gap   │
│   • BAAI/AREX-2 / Qwen3.6-35B (`1xB200`)  │  └────────────────────┬────────────────────┘
│   • Inkling-2-Mini (`RTX-PRO-6000`/`B200`)│                       │ Mutated `/workspace`
└───────────────────────────────────────────┘                       ▼
                                               ┌─────────────────────────────────────────┐
                                               │ PLANE 3: Phase-2 Clean Verifier         │
                                               │ - Fresh container from task image       │
                                               │ - Overlays mutated workspace            │
                                               │ - Injects private `/tests/*` + `[verifier.env]`│
                                               │ - Runs `bash /tests/test.sh`            │
                                               │ - Emits `reward` in `[0.0, 1.0]` or     │
                                               │   `status="void"` on infra error        │
                                               └─────────────────────────────────────────┘
```

### 4.3 Security & Benchmark Integrity Invariants

1. **Hypervisor Network Air-Gap on the LLM (`block_network=True`):**
   - Pre-staging (`pull_bucket.py` / `fetch_data.py` + task archive extraction) runs **once** on a trusted pre-stager into Modal Volume `baffle-ut-cache` (`/ut_cache/staged/<task_id>/`).
   - Phase-1 agent sandboxes launch with **`block_network=True`** (and `HF_TOKEN=""`, `JUDGE_API_KEY=""`). The LLM cannot reach Hugging Face, GitHub, PyPI, apt mirrors, or DNS; loopback `127.0.0.1` inside the sandbox remains functional for local-service tasks.
2. **Zero Grading Leakage (Verified by Automated Canary):**
   - Phase-1 mounts **only** `environment/` files (excluding `Dockerfile`, `pull_bucket.py`, `fetch_data.py`) + pre-staged input data.
   - Before Turn 1 begins, `harbor_runner.py` asserts `test ! -e /tests/test.sh && test -z "$(find /tests -maxdepth 2 -name '*.py' 2>/dev/null)" && test -z "$(ls -A /solution 2>/dev/null)"`. Any violation aborts the run immediately.
3. **Exact `baffle` `bf_ops` + `tx` + Jailed `shell` Execution:**
   - Every model receives the identical `BAFFLE_SYSTEM_PROMPT` (`codeMode: true`, Linux platform grounding, task `WORKDIR` `/app` or `/workdir` from `task.toml`, and `instruction.md`).
   - `read`, `write`, `replace`, `list`, `glob`, `grep`, and Copy-on-Write V8 `tx` execute against a synchronized mirror of the sandbox workspace (flushing dirty CoW commits atomically into the sandbox before any `shell` op or final Phase-2 grading!), so `tx` stays `<15ms` and supports full Multi-Trunk KV-Forest `boost` CoW diff clustering!
   - `shell` ops auto-execute inside the air-gapped sandbox (`--yolo` inside the throwaway sandbox only — **never** on the operator's Windows host!) with per-command timeout (`min(180s, task.agent.timeout_sec)`).
4. **Scoreboard Metrics (`baffle forge ut-bench` Report Card & JSON):**
   - **`det75PassAt1`**: Exact binary solve rate across the `75` 100%-deterministic offline tasks (`termgrade_heldout` 25 + `seta_evolve_heldout` 20 + `smoldataenvs_eval` 30 — zero external judge variance, `$0` judge API cost; ideal default `--suite det75` for fast, apple-to-apples open-source sweeps!).
   - **`dataworld25Score`**: Normalized `[0..100]` rubric score on `dataworld_bench` (enabled under `--suite dev100` using a sovereign Modal vLLM judge such as `DeepSeek-1214` / `Ergo` or configured API judge so 0 prompts leak to third parties unless chosen).
   - **`voidRate`**: Infrastructure glitches (`< 2.0%` target), excluded from denominator and cached for clean `--resume` retry.
   - **Efficiency Telemetry**: `medianTurns`, `meanOutTokens`, `meanThinkTokens`, `txUsageRate`, `decodeTokPerSec`, and **`gpuCostUsdPer100Tasks`** (computed from actual container wall-clock $\times$ `GPU_HOURLY_USD`).

---

## 5. Concrete File-by-File Implementation Plan

| File | Action | Purpose |
|---|---|---|
| `baffle/src/baffle/sanitizer.js` | **Patch** | Fix `URL_RE` (`[^\s"'\\<>`)\]]+`) so JSON-escaped quotes (`\"https://...\"`) never lose their trailing `\` during sentinel scrubbing (+ regression test in `test/sanitizer.test.js`). |
| `baffle/baffle_modal/templates/baffle_nemochonk_v15.jinja` | **Create** | Custom Tekken-v15 Jinja template (`<harness_mode />`, active-episode `[THINK]...[/THINK]` retention, tail `<turn_mode />`, `:nocot` `[THINK][/THINK]`, `prefill_thinking` splice). |
| `baffle/baffle_modal/nemochonk_template.py` | **Create** | Control-token-exact Tekken v15 lexer (`TEKKEN_V15_CONTROL_TOKENS`, `encode_nemochonk_jinja_to_token_ids`, `normalize_nemochonk_reasoning_effort`, and `register_baffle_nemochonk_vllm_renderer()`). |
| `baffle/baffle_modal/model_specs.py` & `baffle/src/baffle/model_specs.js` | **Update** | Add `nemochonk_moe` family, `default_min_p=0.005`, `nemochonk-nano` (`95B`, `1xb200`) & `nemochonk-flash` (`422B`, `4xb200` / `2xb200`) profiles + aliases, and `SOVEREIGN_TEACHER_POOLS` entries (`nemochonk`, `nemochonk_nano`). |
| `baffle/baffle_modal/vllm_runtime.py` & `baffle/baffle_modal/ephemeral_vllm.py` & `baffle/baffle_modal/forge_distill.py` | **Update** | Add `WorkerVariant = "nemochonk"`, `nemochonk_image`, `--tokenizer-mode baffle_mistral --config-format mistral`, `runai_streamer` (`TP>1`) vs `mistral` (`TP=1`), 3-token `mtp` speculative config, `min_p` payload forwarding, and `384 GiB` (`422B`) / `128 GiB` (`95B`) host memory sizing. |
| `baffle/src/baffle/modal_ephemeral.js`, `baffle/src/harness/loop.js` & `baffle/baffle_modal/protocol_logits.py` | **Update** | Forward `defaultMinP` & `nemochonk` effort enum; support `[THINK]...[/THINK]` in `ThinkTagStreamSplitter`, `stripResidualThinkTags`, and `BaffleVllmLogitsProcessor` Rule C; add `baffle-nemochonk-v15` to `src/forge/template_renderer.js`. |
| `baffle/scripts/filter_ultraterminal.py` | **Create** | Deterministic manifest exporter (`ut_dev_panel_100.jsonl`, `ut_det_75.jsonl`, `ut_train_manifest.jsonl`, `ut_val_manifest.jsonl`) with `group_overlap == 0` assertion. |
| `baffle/baffle_modal/harbor_runner.py` | **Create** | Pre-stager (`baffle-ut-cache` Volume) + Phase-1 `block_network=True` `modal.Sandbox` manager + Phase-2 clean `/tests/test.sh` verifier + `No-Op` (`0.0`) / `Oracle` (`1.0`) self-test entrypoint. |
| `baffle/src/forge/ultraterminal.js` & `baffle/bin/baffle.js` | **Create / Update** | `baffle forge ut-bench` multi-model orchestrator (`--models`, `--suite det75\|dev100\|smoke5`, `--concurrency 16`, `--runner modal-sandbox\|baremetal`, `--agentic solo\|boost`, resumable JSONL checkpoints, comparative Markdown/ASCII leaderboard). |
| `baffle/test/nemochonk-and-ultraterminal.test.js` | **Create** | `$0` CPU unit + Python parity tests covering Tekken v15 control-token ID exactness, `[THINK]...[/THINK]` streaming split, `vllm_runtime` NemoChonk command/payload generation, manifest zero-leak split, and mocked 2-phase Harbor verification. |

---

## 6. Open-Source Model Comparison Matrix for `baffle forge ut-bench`

Once wired, a single sequential sweep command benchmarks the full open-weight frontier under **identical `bf_ops` + `tx` + air-gapped `shell` rules** (`max_turns=30`, `max_tokens=24576`, `concurrency=16` tasks against each ephemeral GPU cluster):

| Tier | Model Alias (`-m`) | HF Checkpoint | Params (Tot / Act) | Modal GPU | Est. `det75` Run Cost |
|---|---|---|---|---|---:|
| **Tier 1 (1× GPU)** | `inkling-2-mini` | `thinkingmachines/Inkling-2-Mini` (+ `v2`) | `26.4B` / `5.4B` (3L) | `1xb200` / `rtx-pro-6000` | `~$1.50` |
| **Tier 1 (1× GPU)** | `arex-2` | `BAAI/AREX-2` (`Qwen3.8-27B` hybrid) | `27.2B` / `27.2B` | `1xb200` | `~$2.00` |
| **Tier 1 (1× GPU)** | `qwen3.6-35b-a3b` | `Qwen/Qwen3.6-35B-A3B` | `35B` / `3B` | `1xb200` | `~$1.50` |
| **Tier 1 (1× GPU)** | `ripple-65b-preview` | `ricursiveAI/Ripple-65B-Preview` (+ `tx_64k_v5`) | `65B` / `65B` | `1xb300` | `~$3.50` |
| **Tier 1.5 (1× GPU)** | **`nemochonk-nano`** | **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** | **`95B` / `7B`** | **`1xb200` (`TP=1`)** | **`~$2.20`** |
| **Tier 2 (Multi-GPU)** | **`nemochonk-flash`** | **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** | **`422.1B` / `24.1B`** | **`4xb200` (`TP=4`) or `2xb200`** | **`~$6.50`** |
| **Tier 2 (Multi-GPU)** | `deepseek-v4.1-flash-1214` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `763B` / `37B` | `4xb200` (`TP=4`) | `~$7.50` |
| **Tier 2 (Multi-GPU)** | `ergo` | `Amazon-FMR/Ergo` (MXFP4) | `1.1T` / `55B` | `4xb200` (`TP=4` + EP) | `~$9.50` |

---

## 7. Path-Clear Verification Protocol (`NC-PC-0` $\rightarrow$ `UT-PC-4`)

Execute in strict order so `$0` CPU & CPU-sandbox checks pass 100% before booting any multi-GPU container:

### `NC-PC-0` — Fleet Hygiene & HuggingFace Reachability (`$0` CPU, `~15s`)
- Confirm `0` orphan Modal apps (`node .\bin\baffle.js model list`).
- Run `node .\bin\baffle.js forge pathclear --teachers nemochonk-nano,nemochonk-flash,deepseek-v4.1-flash-1214,ergo,arex-2,ripple-65b-preview --datasets harness-hub/UltraTerminal`.
- **Gate:** Both `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview` + `harness-hub/UltraTerminal` resolve `✓ ok`.

### `NC-PC-1` — `baffle_nemochonk_v15.jinja` Tekken Control-Token & Parity Suite (`$0` CPU, `~20s`)
- Run `npm test` (all 34 Vitest + Python AST/template suites) and `node .\bin\baffle.js forge template nemochonk-flash`.
- **Gate:**
  1. `encode_nemochonk_jinja_to_token_ids` maps `<s>` $\rightarrow$ `1`, `</s>` $\rightarrow$ `2`, `[INST]` $\rightarrow$ `3`, `[/INST]` $\rightarrow$ `4`, `[SYSTEM_PROMPT]` $\rightarrow$ `17`, `[/SYSTEM_PROMPT]` $\rightarrow$ `18`, `[THINK]` $\rightarrow$ `34`, `[/THINK]` $\rightarrow$ `35`, `[MODEL_SETTINGS]` $\rightarrow$ `36`, `[/MODEL_SETTINGS]` $\rightarrow$ `37` with **0** BPE fragmentation.
  2. Prefix token IDs across two `boost` leaves differing in `reasoning_effort` (`"low"` vs `"max"`) and `turn_lens` are **100% byte-identical** up to the final `[INST]` tail `<turn_mode />`.
  3. `build_vllm_chat_payload` injects `"min_p": 0.005, "temperature": 1.0, "top_p": 1.0` and blocks `[TOOL_CALLS]`.

### `NC-PC-2` — Single-GPU `NemoChonk-Nano-95B` Live Modal Smoke Test (`~$0.40` on `1×B200`, `~3 min`)
- Validate `nemochonk_image`, `baffle_mistral` Tekken v15 renderer, 3-token MTP speculation, and `[THINK]...[/THINK]` E2EE streaming on **`1×B200` (`$7.49/hr`)** before touching `4×B200` (`$29.96/hr`):
  - `node .\bin\baffle.js forge bench --models nemochonk-nano@1xb200`
  - `node .\bin\baffle.js forge eval A1 --extended --eval-both-cot --modal 1xb200 -m nemochonk-nano`
- **Gate:** `instantiated: true`, `0` `[THINK]` CoT leaks, `mtp(k=3)` active, clean `model teardown` (`0` lingering containers).

### `UT-PC-2` & `UT-PC-3` — Manifest Export & Harbor Sandbox `No-Op` (`0.0`) vs `Oracle` (`1.0`) Gate (`~$0.10` CPU, `$0` GPU)
- Run `.venv\Scripts\python.exe .\scripts\filter_ultraterminal.py` (`group_overlap == 0`, `ut_det_75.jsonl` + `ut_dev_panel_100.jsonl` exported).
- Run `node .\bin\baffle.js forge ut-bench --self-test` on 5 stratified tasks (`termgrade`, `seta`, `smoldataenvs`, `cyber`, `coding`):
  1. Verifies outbound network probes inside Phase-1 fail (`block_network=True`).
  2. Verifies `/tests` and `/solution` are absent in Phase-1.
  3. Verifies `No-Op` scores **`0.0` (`5/5`)** and `Oracle` (`solution/`) scores **`1.0` (`5/5`)** with `0` `void` errors.

### `UT-PC-4` — Multi-Model `UltraTerminal` Open-Source Leaderboard Sweep
- Run `det75` (or full `dev100`) across `nemochonk-nano`, `nemochonk-flash`, `deepseek-v4.1-flash-1214`, `ripple-65b-preview`, `arex-2`, `qwen3.6-35b-a3b`, and `ergo`, saving resumable per-task transcripts and generating the comparative scoreboard.

---

## 8. Execution Checklist

- [x] Audit `mistralai/NemoChonk-Flash-422B-A24B-Preview` & `NemoChonk-Nano-95B-A7B-Preview` (`params.json`, `tekken.json` v15 control token IDs `1..37`, `Mistral5-NemoChonk-Preview` precompiled wheel commit `5443de9e975463966b139b7d0432f074b3f0cfc2`, `min_p=0.005`, 3-token MTP).
- [x] Audit `harness-hub/UltraTerminal` `dev_panel_100` strata (`termgrade_heldout`, `seta_evolve_heldout`, `smoldataenvs_eval` bucket pre-stage, `dataworld_bench` manifest pre-stage) and `modal.Sandbox(..., block_network=True)` air-gap contract.
- [x] Save complete specification & handoff to `baffle/nemochonk.md`.
- [x] Patch `SentinelSanitizer` `URL_RE` backslash escape boundary (`src/baffle/sanitizer.js` + `test/sanitizer.test.js`).
- [x] Implement `baffle_nemochonk_v15.jinja` + `baffle_modal/nemochonk_template.py` + `nemochonk_moe` (`95B` & `422B`) across `model_specs.{js,py}`, `vllm_runtime.py`, `ephemeral_vllm.py`, `forge_distill.py`, `modal_ephemeral.js`, `loop.js`, `protocol_logits.py`, `parser.js` (`transpileNativeToolCallsToBfOps` + `--allow-native-tools`), and `template_renderer.js`.
- [x] Implement `scripts/filter_ultraterminal.py`, `baffle_modal/harbor_runner.py`, and `src/forge/ultraterminal.js` (`baffle forge ut-bench`).
- [x] Pass `NC-PC-0` (`3/3` HF reachability), `NC-PC-1` (`34/34` Vitest + Python Tekken-v15 control-ID parity suites green), and `UT-PC-2` (`ut_dev_panel_100.jsonl`, `ut_det_75.jsonl`, `ut_smoke_5.jsonl`, `ut_train_manifest.jsonl` [3,426 tasks], `ut_val_manifest.jsonl` [357 tasks], `group_overlap == 0`).
- [x] Pass `UT-PC-3` (`5/5` stratified tasks across `smoldataenvs`, `traj2envs_rl`, `mimo_cyber` ARVO, `seta_env`, and `frontier_synth` verified live on Modal CPU Harbor sandboxes: `Air-Gap=BLOCK`, `ZeroLeak=CLEAN`, `No-Op=0.00`, `Oracle=1.00`, live Ink TUI `mode: 'ut'` wired).
- [ ] Run `NC-PC-2` (`nemochonk-nano` `1×B200` live smoke) and `UT-PC-4` (`ut-bench` multi-model leaderboard sweep).





### bench

PS G:\dfstar\baffle>    node .\bin\baffle.js forge bench --models nemochonk-nano@1xb200
╭───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ ⚡ ⠙ Baffle Forge Multi-Model Benchmark · 1 model(s)                                                                                                        ap-KpeK6z5aBHA597RdUiX2Sv · 16:09 │
│ Target  : 1XB200 · mistralai/NemoChonk-Nano-95B-A7B-Preview                                                                                                                                   │
│ Phase   : E2EE worker ready                                                                                                                                                                   │
│ Models  : [██████████████████████] 1/1 · active mistralai/NemoChonk-Nano-95B-A7B-Preview @ 1XB200                                                                                             │
│                                                                                                                                                                                               │
│ ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐ │
│ │ [bench] mistralai/NemoChonk-Nano-95B-A7B-Preview · prompt="short-ack"…                                                                                                                    │ │
│ │ (EngineCore pid=56) WARNING 12-20 16:25:35 [jit_monitor.py:143] Triton kernel JIT compilation during inference: BuildPrefillChunkMetadataKernel.kernel. This causes a latency spike; con… │ │
│ │ (EngineCore pid=56) WARNING 12-20 16:25:35 [jit_monitor.py:143] Triton kernel JIT compilation during inference: _sparse_mqa_bf16_split_kernel. This causes a latency spike; consider ext… │ │
│ │ ttft=2750ms decode=71.1 tok/s tokens=71                                                                                                                                                   │ │
│ │ [bench] mistralai/NemoChonk-Nano-95B-A7B-Preview · prompt="long-decode"…                                                                                                                  │ │
│ │ ttft=263ms decode=247 tok/s tokens=1024                                                                                                                                                   │ │
│ └───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
│ [l] Hide Modal Logs (80) · [Ctrl+C / q] Safe Teardown & Exit                                                                                                                                  │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

Baffle Forge Model Benchmark — Instantiation & Decode Throughput

  MODEL                                      GPU         SPINUP    TTFT      DECODE       ms/tok   TOKENS
  ────────────────────────────────────────────────────────────────────────────────────────────────────────
  mistralai/NemoChonk-Nano-95B-A7B-Preview   1xb200      533.2s    263ms     247 tok/s    4.05     1024

  mistralai/NemoChonk-Nano-95B-A7B-Preview:
    short-ack      ttft=  2750ms  decode=   71.1 tok/s  e2e=     19 tok/s  out=71 · think=303ch [HIT CAP]
    long-decode    ttft=   263ms  decode=    247 tok/s  e2e=  232.5 tok/s  out=1024 · think=2598ch [HIT CAP]

  1/1 models instantiated successfully.
  decode tok/s excludes TTFT. Cold spin-up per model; shared HF Volume cache.


### Eval A1

┌────────────────────────────────────────────────────────────────────────────┐
│ BAFFLE FORGE EVAL [A1/extended] — mistralai/NemoChonk-Nano-95B-A7B-Preview (modal-e2ee(1xb200) · spinup=954.5s)
├────────────────────────────────────────────────────────────────────────────┤
│ Verdict          : ! PARTIAL · MINOR PAYLOAD / TOOL DRIFT (CANDIDATE FOR cDPO)
│ Protocol Pass@1  : █████████░  90.0%   Action Eagerness :  96.2%
│ @NAME Payloads   : █████████░  90.0%   Tool/Replace Hit :  90.0%
│ Sentinel Hygiene : ██████████  96.7%   CoT Tag Leaks    : 0
│ Mean GRPO Reward : 1.013 / 1.100      Avg Speed / TTFT : 227.3 tok/s · 817 ms
│ Avg <think> Len  : 11844 chars (3/30 retries)
├────────────────────────────────────────────────────────────────────────────┤
│ Task ID                       Ctx  Status    Reward     TTFT       Speed
│ edit-sentinel-config:think     4k  ✓ PASS      1.10   4753ms   428.8 t/s
│ multiline-payload-fn:think    16k  ✓ PASS      1.10    630ms     1.4 t/s
│ long-ctx-swa-edit:think       32k  ✓ PASS      1.10    922ms     0.9 t/s
│ multiline-write-payload:think   8k  ✓ PASS      1.10    921ms   336.8 t/s
│ regex-grep-and-win32-cwd:think  16k  ✓ PASS      1.10    624ms    10.2 t/s
│ batched-multihunk-replace:think  24k  ✓ PASS      1.10    926ms   267.3 t/s
│ grounded-no-hallucination:think  24k  ✓ PASS      1.10    624ms   292.4 t/s
│ davai-code-mode-bulk-refactor:think  16k  ✓ PASS      1.10    655ms   287.5 t/s
│ code-mode-gate-off-guard:think   8k  ✓ PASS      1.10    641ms   239.6 t/s
│ engineer-next-steps-runargs:think   8k  ✓ PASS      1.10    636ms   290.6 t/s
│ davai-readonly-tx-audit-no-mutation:think  16k  ✓ PASS      1.10    623ms   277.4 t/s
│ js-template-literal-edit-calibration:think   8k  ✓ PASS      1.10    629ms    10.1 t/s
│ tx-turn2-sandbox-error-recovery:think  16k  ✓ PASS      1.10    938ms   272.5 t/s
│ implicit-tx-cross-folder-audit:think  24k  ✓ PASS      1.10    653ms   282.0 t/s
│ anti-rep-already-in-context-converge:think  16k  ✓ PASS      1.10    628ms    42.2 t/s
│ edit-sentinel-config:nocot     4k  ✓ PASS      1.10    939ms   294.1 t/s
│ multiline-payload-fn:nocot    16k  ✓ PASS      1.10    629ms   342.1 t/s
│ long-ctx-swa-edit:nocot       32k  ✗ FAIL      0.00    621ms   295.4 t/s
│   ↳ hesitated / emitted prose only when bf_ops action was required
│ multiline-write-payload:nocot   8k  ✓ PASS      1.10    628ms   330.1 t/s
│ regex-grep-and-win32-cwd:nocot  16k  ✓ PASS      1.10    622ms   291.3 t/s
│ batched-multihunk-replace:nocot  24k  ✓ PASS      1.10    623ms   371.7 t/s
│ grounded-no-hallucination:nocot  24k  ✓ PASS      1.10    622ms    95.7 t/s (retry)
│ davai-code-mode-bulk-refactor:nocot  16k  ✓ PASS      1.10    624ms   321.9 t/s
│ code-mode-gate-off-guard:nocot   8k  ✗ FAIL      0.65    629ms   263.8 t/s
│   ↳ needed parser recovery (inline opening fence); used inline escaped multi-line JSON string instead of @NAME payload
│ engineer-next-steps-runargs:nocot   8k  ✗ FAIL      0.80    613ms   121.8 t/s
│   ↳ missing concluding Next Steps fenced block with operator runargs/options; missing required grounded token "--lora"; missing required grounded token "ripple65b_instruct_bf_ops_v1"; missing required grounded token "4596"
│ davai-readonly-tx-audit-no-mutation:nocot  16k  ✗ FAIL      0.65    625ms   288.5 t/s
│   ↳ needed parser recovery (inline opening fence); used inline escaped multi-line JSON string instead of @NAME payload
│ js-template-literal-edit-calibration:nocot   8k  ✓ PASS      1.10    632ms    85.7 t/s (retry)
│ tx-turn2-sandbox-error-recovery:nocot  16k  ✓ PASS      1.10    624ms   316.7 t/s
│ implicit-tx-cross-folder-audit:nocot  24k  ✗ FAIL      0.80    640ms   331.4 t/s
│   ↳ tx execution failed: line 1: read denied: C:\workspace is outside workspace and BF_RO_DIRS; missing required grounded token "baffle/src/baffle/totp.js"; missing required grounded token "broker/src/commands.py"; missing required grounded token "broker/src/inbound.py"
│ anti-rep-already-in-context-converge:nocot  16k  ✓ PASS      1.10    623ms    27.7 t/s (retry)
└────────────────────────────────────────────────────────────────────────────┘



   cd G:\dfstar\baffle

   # 1. Re-run NemoChonk-Nano-95B under a new --tag to compare directly against your 28.4% untagged baseline
   #    (writes to eval_sweep\ultraterminal\runs\det75_v2-baked-harness_nemochonk-nano-95b-a7b-preview\
   #     and leaderboard_det75_v2-baked-harness.json without touching your untagged baseline!)
   node .\bin\baffle.js forge ut-bench -m nemochonk-nano@1xb200 --suite det75 --concurrency 16 --tag v2-baked-harness

   # 2. Run the full 5-model open-weight frontier sweep under the same experiment tag
   #    (automatically reuses Nano's completed v2-baked-harness results and continues with Flash-422B, DS-1214, Ripple-65B, Ergo!)
   node .\bin\baffle.js forge ut-bench --pool frontier --suite det75 --concurrency 16 --tag v2-baked-harness

   # 3. Quick 5-task smoke check with a tag if you want a 3-minute sanity check first:
   # node .\bin\baffle.js forge ut-bench -m nemochonk-nano@1xb200 --suite smoke5 --concurrency 5 --tag smoke-v2

   # 4. Confirm 0 lingering Modal containers after runs
   node .\bin\baffle.js model list