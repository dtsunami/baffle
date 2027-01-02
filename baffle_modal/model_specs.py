"""Declarative Model-Family & Alias Registry for Modal Inference and Forge Training (`baffle_modal/model_specs.py`).

Eliminates ad-hoc `is_inkling` branches across `ephemeral_vllm.py` and `forge_trainer.py` so adding
sovereign checkpoints like `BAAI/AREX-2` (`Qwen/Qwen3.8-27B` `3:1` Gated DeltaNet + Full Gated Attention
hybrid), `thinkingmachines/Inkling-2-Mini`, `google/gemma-4-31b-it`, or `DeepSeek-V4.1-Flash` requires
a single declarative spec entry with zero base-layer image thrash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from baffle_modal.baffle_templates import (
    BAFFLE_ERGO_TEMPLATE,
    BAFFLE_GEMMA4_TEMPLATE,
    BAFFLE_INKLING2_TEMPLATE,
    BAFFLE_MUSE_GLIMMER_TEMPLATE,
    BAFFLE_SOVEREIGN_CHATML_TEMPLATE,
    ERGO_BAD_WORDS,
    GEMMA4_BAD_WORDS,
    MUSE_GLIMMER_BAD_WORDS,
    normalize_muse_glimmer_reasoning_effort,
)
from baffle_modal.deepseek_v41_template import BAFFLE_DEEPSEEK_V41_TEMPLATE
from baffle_modal.nemochonk_template import BAFFLE_NEMOCHONK_V15_TEMPLATE, NEMOCHONK_BAD_WORDS
from baffle_modal.qwen4_template import BAFFLE_QWEN4_TEMPLATE, QWEN4_BAD_WORDS


SOVEREIGN_CHATML_TEMPLATE = """{%- set has_sys = (messages | length > 0) and (messages[0]['role'] == 'system') -%}
{%- set raw_sys = messages[0]['content'] if has_sys else '' -%}
{%- if enable_ops is defined -%}
    {%- set eff_ops = true if enable_ops else false -%}
{%- elif enable_da_ops is defined -%}
    {%- set eff_ops = true if enable_da_ops else false -%}
{%- elif enable_bf_ops is defined -%}
    {%- set eff_ops = true if enable_bf_ops else false -%}
{%- elif ops_mode is defined -%}
    {%- set eff_ops = false if ops_mode in ['none', 'off', 'false', ''] else true -%}
{%- elif '# The da_ops protocol' in raw_sys or '# The bf_ops protocol' in raw_sys or '```da_ops' in raw_sys or '```bf_ops' in raw_sys -%}
    {%- set eff_ops = true -%}
{%- else -%}
    {%- set eff_ops = false -%}
{%- endif -%}
{%- if enable_tx is defined -%}
    {%- set eff_tx = true if enable_tx else false -%}
{%- elif code_mode is defined -%}
    {%- set eff_tx = true if code_mode else false -%}
{%- elif 'Code Mode (`tx` op' in raw_sys -%}
    {%- set eff_tx = true -%}
{%- else -%}
    {%- set eff_tx = false -%}
{%- endif -%}
{%- if enable_engineer is defined -%}
    {%- set eff_eng = true if enable_engineer else false -%}
{%- elif engineer_mode is defined -%}
    {%- set eff_eng = true if engineer_mode else false -%}
{%- elif enable_next_steps is defined -%}
    {%- set eff_eng = true if enable_next_steps else false -%}
{%- else -%}
    {%- set eff_eng = true if ('Engineer mode:' in raw_sys or 'Next Steps' in raw_sys) else false -%}
{%- endif -%}
{%- set any_kwarg_set = (enable_ops is defined) or (enable_da_ops is defined) or (enable_bf_ops is defined) or (ops_mode is defined) or (enable_tx is defined) or (code_mode is defined) or (enable_engineer is defined) or (engineer_mode is defined) or (enable_next_steps is defined) -%}
{%- set emit_mode_tag = any_kwarg_set or eff_ops or eff_tx or eff_eng -%}
{%- if has_sys or emit_mode_tag -%}
    {{- '<|im_start|>system\\n' -}}
    {%- if emit_mode_tag and '<harness_mode ' not in raw_sys -%}
        {{- '<harness_mode ops="' + ('enabled' if eff_ops else 'disabled') + '" tx="' + ('enabled' if eff_tx else 'disabled') + '" engineer="' + ('enabled' if eff_eng else 'disabled') + '" />' -}}
        {%- if eff_ops and '# The da_ops protocol' not in raw_sys and '# The bf_ops protocol' not in raw_sys and '```da_ops' not in raw_sys and '```bf_ops' not in raw_sys -%}
            {{- '\\nExpress actions as at most ONE ```da_ops (or ```bf_ops alias) fenced block `{"ops": [...]}`. Reference multi-line strings as `"@NAME"` with `--davai:NAME--` ... `--davai:end--` (or `--baffle:NAME--` ... `--baffle:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim.' -}}
        {%- endif -%}
        {%- if eff_tx and 'Code Mode (`tx` op' not in raw_sys -%}
            {{- '\\n## Code Mode (`tx` op — enabled)\\nFor multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` inside ```da_ops (or ```bf_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox (`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` — no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files.' -}}
        {%- endif -%}
        {%- if eff_eng and 'Engineer mode:' not in raw_sys -%}
            {{- '\\nEngineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options.' -}}
        {%- endif -%}
        {%- if raw_sys -%}
            {{- '\\n\\n' + raw_sys -}}
        {%- endif -%}
    {%- else -%}
        {{- raw_sys -}}
    {%- endif -%}
    {{- '<|im_end|>\\n' -}}
{%- endif -%}
{%- for message in messages %}
    {%- set content = message.content or '' %}
    {%- if message.role == 'assistant' and message.reasoning_content and not (clear_thinking | default(true)) and not content.lstrip().startswith('<think>') %}
        {%- set content = '<think>\\n' + message.reasoning_content + '\\n</think>\\n' + content %}
    {%- endif %}
    {%- if (message.role == 'user') or (message.role == 'system' and not loop.first) or (message.role == 'assistant') %}
        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if prefill_thinking is defined and prefill_thinking %}
        {{- '<think>\\n' + prefill_thinking + '\\n</think>\\n' }}
    {%- elif enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- elif enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n' }}
    {%- endif %}
    {%- if prefill_assistant is defined and prefill_assistant %}
        {{- prefill_assistant }}
    {%- endif %}
{%- endif %}"""


@dataclass(frozen=True)
class ModelFamilySpec:
    family: str
    # Training defaults (`forge_trainer.py`)
    default_load_in_4bit: bool = True
    min_vram_gib_for_16bit_lora: float = 90.0
    use_unsloth_auto_lora_modules: bool = True
    lora_target_modules: tuple[str, ...] = ()
    instruction_part: str | None = None
    response_part: str | None = None
    fallback_instruction_parts: tuple[str, ...] = ()
    fallback_response_parts: tuple[str, ...] = ()
    supports_reasoning_effort_kwarg: bool = False
    post_merge_quant: str = "none"  # 'inkling2_nvfp4_mxfp8' | 'none'
    unsloth_4bit_hub_override: str | None = None
    unsloth_16bit_merge_repo: str | None = None
    trust_remote_code: bool = False
    inject_sovereign_chatml: bool = False
    # Attaches `SOVEREIGN_CHATML_TEMPLATE` (`enable_thinking`, `ops_mode`/`enable_da_ops`/`enable_bf_ops`,
    # `enable_tx`/`code_mode`, `enable_next_steps`, zero `<tool_call>` bleed) onto LoRA & merged adapters
    # without resizing vocab or touching `save_embed_and_lm_head` on already-aligned Instruct checkpoints!
    use_sovereign_template_on_lora: bool = False
    save_embed_and_lm_head: bool = False
    # True when the family's canonical Baffle Jinja template consumes `message.reasoning_content`
    # natively (e.g. `deepseek_frontier` `<think>`, `muse_glimmer` `to=self<|message|>...<|eom|>`,
    # `inkling2` `<|content_thinking|>`, `gemma` `<|channel>thought`) rather than expecting
    # `<think>...</think>` stuffed inline into `message.content`.
    uses_native_reasoning_field: bool = False
    # `lora_alpha / r` multiplier (`1.0` for gentle adaptation on RL-calibrated checkpoints like
    # `DeepSeek-V4.1-Flash-1214` and `Muse-Glimmer-1.5-30B`; `2.0` default for standard SFT).
    lora_alpha_ratio: float = 2.0
    # Optional stricter multi-token assistant turn-start delimiter for SFT loss masking when
    # `response_part` can also appear mid-turn (e.g. `<|eot|><|start|>assistant` on `muse_glimmer`,
    # distinguishing turn start from internal `<|eom|><|start|>assistant to=user` channel switches).
    sft_turn_start_response_part: str | None = None
    # Family-specific atomic turn-closing boundary tokens masked (`-100`) if accidentally emitted mid-turn.
    atomic_boundary_tokens: tuple[str, ...] = ()

    # Serving defaults (`ephemeral_vllm.py`)
    use_nightly_vllm: bool = False
    # Route to the official `vllm/vllm-openai:amazon-fmr-ergo` image (vLLM PR #71118). Required for
    # `Amazon-FMR/Ergo`: upstream Ergo support (PR #71117) is NOT merged, so no wheel recognizes it.
    use_ergo_image: bool = False
    # Route to `nemochonk_image` (`mistral/Mistral5-NemoChonk-Preview` precompiled wheel + FlashInfer 0.7.6.post1
    # + Humming/QuACK/TokenSpeed-MLA kernels + `mistral_common >= 2.0.0rc1` Tekken v15 + `[runai]` streamer).
    use_nemochonk_image: bool = False
    # Route to `qwen4_image` (`vllm/vllm-openai:qwen4`, vLLM >= 0.36.0 + CUDA 13.2 + native NVFP4 KV cache
    # + QSA FP8 indexer + built-in 3-token MTP + `baffle_qwen4` segment-exact `tiktoken` renderer).
    use_qwen4_image: bool = False
    # Ergo applies a per-expert output RMSNorm BEFORE the top-k sum, which needs every expert output
    # resident on a single rank. Plain tensor parallelism shards expert outputs across ranks, so
    # vLLM hard-fails with `NotImplementedError` unless `--enable-expert-parallel` is passed at TP>1.
    requires_expert_parallel: bool = False
    # Newer vLLM builds (the Ergo & NemoChonk images included) size an EXTENSIBLE KV cache from memory measured
    # AFTER warmup and CUDA-graph capture, so they need no headroom below 1.0. Passing
    # `--gpu-memory-utilization 0.92` there is actively harmful — vLLM warned it was holding
    # 9.82 GiB out of the KV cache, leaving only 10.8 GiB (123k tokens, 1.88x concurrency) when
    # ~19.67 GiB was available. Omit the flag entirely for these families.
    omit_gpu_memory_utilization: bool = False
    # True when reasoning CoT is unconditionally emitted on every turn and cannot be disabled
    # (e.g. `Amazon-FMR/Ergo`), requiring a higher `max_tokens` floor in batch distillation so
    # `<think>` traces never exhaust a 4096-token budget before `</think>`.
    always_reasoning: bool = False
    direct_reasoning_parser: str | None = None
    reasoning_parser_candidates: tuple[str, ...] = ()
    # Required by `vllm-rs` (`VLLM_USE_RUST_FRONTEND=1`) unified parsers such as `ergo`, which fail
    # `/v1/chat/completions` with HTTP 500 ("unified parsing requires the tool and reasoning selections
    # to resolve to the same parser; resolved tool=none") unless `--enable-auto-tool-choice --tool-call-parser <p>`
    # is passed alongside `--reasoning-parser <p>`.
    unified_tool_call_parser: str | None = None
    default_temperature: float = 0.2
    default_top_p: float | None = None
    default_min_p: float | None = None
    default_top_k: int | None = None
    default_presence_penalty: float | None = None
    default_reasoning_effort: str | None = None
    supports_enable_thinking_kwarg: bool = False
    default_max_tokens: int = 16384
    supports_dspark: bool = False
    speculative_draft_repo: str | None = None
    speculative_method: str | None = None
    speculative_num_tokens: int = 0
    # Minimum cluster VRAM GiB required to co-load `speculative_draft_repo` alongside the target checkpoint.
    # Note: `probe_gpu_cluster` floors `1xB200` (`178.4 GiB`) to `178`, so `180` restricts 65B+DFlash2 to
    # `1xB300` / `2xB200`, while `90` unlocks 30B+DFlash2 (`~61 GiB` combined) on `1xB200` / `1xH200` / `RTX-PRO-6000`!
    speculative_min_vram_gib: int = 180
    disable_multimodal_images: bool = False
    # Explicit JSON `--limit-mm-per-prompt` cap for natively multimodal perception-encoder models
    # (e.g. `Muse-Glimmer-1.5-30B` 1.8B ViT-G/14 supports both `<|patch|>` images & `<|video|>` video inputs).
    multimodal_limits_json: str | None = None
    freeze_vision_tower_in_lora: bool = False
    default_ctx_140g: int = 131072
    default_ctx_75g: int = 65536
    default_ctx_small: int = 32768
    # Pretrain-only SWA + Global NoPE checkpoints (e.g. `Ripple-65B-Base-Preview`) ship
    # `max_position_embeddings: 8192` in `config.json` (`model_max_length: 8192` in `tokenizer_config.json`)
    # even though sliding layers compute dynamic FP32 RoPE over `sliding_window=1024` and global layers
    # use NoPE. Without `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` + `--hf-overrides '{"max_position_embeddings": ...}'`,
    # vLLM's Pydantic `ModelConfig` rejects any `--max-model-len > 8192`.
    allow_long_max_model_len: bool = False
    base_max_position_embeddings: int = 0
    extra_bad_words: tuple[str, ...] = field(default_factory=tuple)


MODEL_ALIASES: dict[str, str] = {
    "inkling-2-mini": "thinkingmachines/Inkling-2-Mini",
    "inkling2-mini": "thinkingmachines/Inkling-2-Mini",
    "inkling-2-varloop": "thinkingmachines/TML-d24-varloop-research",
    "inkling-2-small": "thinkingmachines/Inkling-2-Small",
    "ripple-65b": "ricursiveAI/Ripple-65B-Base-Preview",
    "ripple65b": "ricursiveAI/Ripple-65B-Base-Preview",
    "ripple-65b-base": "ricursiveAI/Ripple-65B-Base-Preview",
    "ripple-65b-base-preview": "ricursiveAI/Ripple-65B-Base-Preview",
    "ripple-65b-preview": "ricursiveAI/Ripple-65B-Preview",
    "ripple-65b-instruct": "ricursiveAI/Ripple-65B-Preview",
    "ripple65b-preview": "ricursiveAI/Ripple-65B-Preview",
    "ripple65b-instruct": "ricursiveAI/Ripple-65B-Preview",
    "ripple-65b-nvfp4": "ricursiveAI/Ripple-65B-Preview-NVFP4",
    "arex-2": "BAAI/AREX-2",
    "arex2": "BAAI/AREX-2",
    "arex-2-27b": "BAAI/AREX-2",
    "baai/arex-2": "BAAI/AREX-2",
    "qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "qwen3.8-flash-next": "Qwen/Qwen3.8-Flash-Next",
    "qwen3.8-flash": "Qwen/Qwen3.8-Flash-Next",
    "qwen3-30b-a3b": "Qwen/Qwen3-30B-A3B",
    "qwen3-32b": "Qwen/Qwen3-32B",
    "gemma-4-31b": "google/gemma-4-31b-it",
    "deepseek-v4.1-flash-1214": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-v4.1-flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-v4.1-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-r1": "deepseek-ai/DeepSeek-R1",
    "deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "kimi-k3.1-pro": "moonshotai/Kimi-K3.1-Pro",
    "kimi-k3.1": "moonshotai/Kimi-K3.1-Pro",
    "kimi-k3": "moonshotai/Kimi-K3",
    "ergo": "Amazon-FMR/Ergo",
    "amazon-ergo": "Amazon-FMR/Ergo",
    "ergo-mxfp4": "Amazon-FMR/Ergo",
    "ergo-mxfp8": "Amazon-FMR/Ergo-mxfp8",
    "ergo-bf16": "Amazon-FMR/Ergo-bf16",
    "qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B",
    "qwen3.6-35b": "Qwen/Qwen3.6-35B-A3B",
    "qwen4-35b-a3b": "Qwen/Qwen4-35B-A3B",
    "qwen4-35b-a3b-bf16": "Qwen/Qwen4-35B-A3B",
    "qwen4-35b": "Qwen/Qwen4-35B-A3B",
    "qwen4-35": "Qwen/Qwen4-35B-A3B",
    "qwen4": "Qwen/Qwen4-35B-A3B",
    "qwen4-35b-a3b-fp8": "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4-35b-fp8": "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4-35-fp8": "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4-fp8": "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4-35b-a3b-nvfp4": "RedHatAI/Qwen4-35B-A3B-NVFP4",
    "qwen4-nvfp4": "RedHatAI/Qwen4-35B-A3B-NVFP4",
    "nemochonk-flash": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "nemochonk-422b": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "nemochonk": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "mistral-5-flash": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "mistral5-flash": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "nemochonk-nano": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "nemochonk-95b": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "mistral-5-nano": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "mistral5-nano": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "muse-glimmer-1.5-30b": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5-30b-bf16": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-30b": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer": "meta-models/Muse-Glimmer-1.5-30B",
    "glimmer-1.5-30b": "meta-models/Muse-Glimmer-1.5-30B",
    "glimmer-1.5": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5-30b-nvfp4": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "muse-glimmer-nvfp4": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "muse-spark": "meta-models/Muse-Spark-Open-816B-A42B",
    "muse-spark-nvfp4": "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
}


FAMILY_SPECS: dict[str, ModelFamilySpec] = {
    "inkling2": ModelFamilySpec(
        family="inkling2",
        default_load_in_4bit=True,
        min_vram_gib_for_16bit_lora=140.0,
        use_unsloth_auto_lora_modules=True,
        instruction_part="<|message_user|>",
        response_part="<|message_model|>",
        supports_reasoning_effort_kwarg=True,
        post_merge_quant="inkling2_nvfp4_mxfp8",
        unsloth_4bit_hub_override="unsloth/Inkling-2-Mini-unsloth-bnb-4bit",
        unsloth_16bit_merge_repo="unsloth/Inkling-2-Mini",
        use_nightly_vllm=True,
        direct_reasoning_parser="inkling",
        reasoning_parser_candidates=("inkling",),
        default_temperature=0.1,
        default_max_tokens=32768,
        supports_dspark=True,
        disable_multimodal_images=True,
        default_ctx_140g=262144,
        default_ctx_75g=131072,
        default_ctx_small=65536,
    ),
    "inkling2_varloop": ModelFamilySpec(
        family="inkling2_varloop",
        default_load_in_4bit=True,
        min_vram_gib_for_16bit_lora=140.0,
        use_unsloth_auto_lora_modules=True,
        instruction_part="<|message_user|>",
        response_part="<|message_model|>",
        supports_reasoning_effort_kwarg=True,
        post_merge_quant="none",
        use_nightly_vllm=True,
        direct_reasoning_parser="inkling",
        reasoning_parser_candidates=("inkling",),
        default_temperature=0.1,
        default_max_tokens=32768,
        supports_dspark=False,
        disable_multimodal_images=True,
        default_ctx_140g=262144,
        default_ctx_75g=131072,
        default_ctx_small=65536,
    ),
    # `Qwen/Qwen3.8-27B` & fine-tunes such as `BAAI/AREX-2`:
    # 64-layer `3:1` Gated DeltaNet (`linear_attention`) + Full Gated Attention hybrid (~54.4 GiB BF16).
    #   - Chat template prefills `<|im_start|>assistant\n<think>\n`, so `direct_reasoning_parser="qwen3"` MUST
    #     be passed directly to `vllm serve` (never skipped via lazy dict lookup) so CoT + `</think>` never
    #     leak into `content` and poison multi-turn context!
    #   - Official Qwen3/Qwen3.8 anti-degeneration sampling: `temperature=0.6`, `top_p=0.95`, `top_k=20`,
    #     `presence_penalty=0.6` prevents repetitive `<think>` loops (greedy `temp=0.15, pp=0` spirals!).
    "qwen3_hybrid_27b": ModelFamilySpec(
        family="qwen3_hybrid_27b",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=88.0,
        use_unsloth_auto_lora_modules=True,
        lora_target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "g_proj",
            "in_proj_qkvz",
            "in_proj_ba",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        fallback_instruction_parts=("<|im_start|>user", "<｜User｜>"),
        fallback_response_parts=("<|im_start|>assistant", "<｜Assistant｜>"),
        supports_reasoning_effort_kwarg=False,
        post_merge_quant="none",
        use_nightly_vllm=True,
        direct_reasoning_parser="qwen3",
        reasoning_parser_candidates=("qwen3", "deepseek_r1"),
        default_temperature=0.6,
        default_top_p=0.95,
        default_top_k=20,
        default_presence_penalty=0.6,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=16384,
        supports_dspark=False,
        disable_multimodal_images=True,  # `BAAI/AREX-2` (`Qwen3_5ForConditionalGeneration`) ships a 27-block ViT; disabling images skips 27.1s ViT warmup + saves 0.16 GiB KV!
        default_ctx_140g=131072,
        default_ctx_75g=65536,
        default_ctx_small=32768,
    ),
    "qwen_dense": ModelFamilySpec(
        family="qwen_dense",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=88.0,
        use_unsloth_auto_lora_modules=True,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        fallback_instruction_parts=("<|im_start|>user",),
        fallback_response_parts=("<|im_start|>assistant",),
        use_nightly_vllm=False,
        direct_reasoning_parser="qwen3",
        reasoning_parser_candidates=("qwen3", "deepseek_r1"),
        default_temperature=0.6,
        default_top_p=0.95,
        default_top_k=20,
        default_presence_penalty=0.6,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=16384,
        default_ctx_140g=131072,
        default_ctx_75g=65536,
        default_ctx_small=32768,
    ),
    "gemma": ModelFamilySpec(
        family="gemma",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=88.0,
        use_unsloth_auto_lora_modules=True,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
        fallback_instruction_parts=("<start_of_turn>user",),
        fallback_response_parts=("<start_of_turn>model",),
        use_nightly_vllm=True,
        reasoning_parser_candidates=("gemma", "deepseek_r1"),
        default_temperature=0.15,
        default_max_tokens=16384,
        disable_multimodal_images=True,
        default_ctx_140g=131072,
        default_ctx_75g=65536,
        default_ctx_small=32768,
    ),
    # `ricursiveAI/Ripple-65B-Base-Preview`:
    # 65B dense thin-and-deep Transformer (80 layers, d_model=5120, SWA + Global NoPE + value residuals + FFN clipping).
    #   - ~130 GiB BF16 weights -> fits natively in 16-bit BF16 on `1xB200` (180 GiB, `min_vram_gib_for_16bit_lora=165.0`),
    #     while auto-selecting 4-bit QLoRA (~36 GiB) on `RTX-PRO-6000` (96 GiB) / `H200` (141 GiB) / `H100` (80 GiB).
    #   - Requires `trust_remote_code=True`, Sovereign ChatML template injection (zero `<tool_call>` attractor!),
    #     and `save_embed_and_lm_head=True` so `<|im_start|>` / `<|im_end|>` embeddings receive sharp gradients on Base.
    "ripple_dense": ModelFamilySpec(
        family="ripple_dense",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=165.0,
        use_unsloth_auto_lora_modules=True,
        lora_target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "g_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        fallback_instruction_parts=("<|im_start|>user",),
        fallback_response_parts=("<|im_start|>assistant",),
        trust_remote_code=True,
        inject_sovereign_chatml=True,
        use_sovereign_template_on_lora=True,
        save_embed_and_lm_head=True,
        use_nightly_vllm=True,
        omit_gpu_memory_utilization=True,
        # Base `Ripple-65B-Base-Preview` lacks `<think>`/`</think>` in `tokenizer_config.json` (crashing
        # vLLM's `deepseek_r1`/`qwen3` token-ID lookup on unmerged checkpoints), and `--cot strip` SFT
        # emits direct `bf_ops` without `<think>`, which `deepseek_r1` misroutes into `reasoning_content`.
        # `ThinkTagStreamSplitter` handles both `--cot strip` and `--cot keep` cleanly in-band.
        direct_reasoning_parser=None,
        reasoning_parser_candidates=(),
        default_temperature=0.2,
        default_top_p=0.95,
        default_presence_penalty=0.15,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=32768,
        default_ctx_140g=65536,
        default_ctx_75g=32768,
        default_ctx_small=16384,
        allow_long_max_model_len=True,
        base_max_position_embeddings=8192,
    ),
    # `ricursiveAI/Ripple-65B-Preview` (Non-Base Instruct/RL checkpoint, 80.52 Terminal-Bench 2.1):
    #   - Already post-trained on 403B tokens (200B midtrain @ 64K + 6.5B @ 2M + 196.5B SFT @ 128K-2M + RL @ 128K).
    #   - `max_position_embeddings: 2097152`, `eos_token_id: [100265, 100257]`, `<think>`/`</think>` trained as
    #     native subwords (`vocab_size: 100352`) -> MUST keep `inject_sovereign_chatml=False` and
    #     `save_embed_and_lm_head=False` so vocab & aligned embeddings are never resized or overwritten,
    #     while `use_sovereign_template_on_lora=True` writes `SOVEREIGN_CHATML_TEMPLATE` into `chat_template.jinja`!
    "ripple_instruct": ModelFamilySpec(
        family="ripple_instruct",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=165.0,
        use_unsloth_auto_lora_modules=True,
        lora_target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "g_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        fallback_instruction_parts=("<|im_start|>user",),
        fallback_response_parts=("<|im_start|>assistant",),
        trust_remote_code=True,
        inject_sovereign_chatml=False,
        use_sovereign_template_on_lora=True,
        save_embed_and_lm_head=False,
        use_nightly_vllm=True,
        omit_gpu_memory_utilization=True,
        direct_reasoning_parser=None,
        reasoning_parser_candidates=(),
        default_temperature=0.3,
        default_top_p=0.95,
        default_presence_penalty=0.15,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=65536,
        speculative_draft_repo="ricursiveAI/Ripple-65B-Preview-DFlash2",
        speculative_method="dflash",
        speculative_num_tokens=16,
        default_ctx_140g=1048576,
        default_ctx_75g=65536,
        default_ctx_small=32768,
        allow_long_max_model_len=True,
        base_max_position_embeddings=2097152,
    ),
    # `Amazon-FMR/Ergo` — 1.1T MoE (256 routed experts/layer, 8 active + 1 shared), 55B active/token.
    # The default HF repo ships MXFP4 (626 GB); `-mxfp8` is 1.17 TB and `-bf16` is 2.22 TB.
    # The card states vLLM and SGLang support it from day one, and the repo ships its own chat
    # template — so do NOT inject Sovereign ChatML here (that is for pretrain-only checkpoints
    # like Ripple-65B which have no template at all).
    # Reasoning is ALWAYS on and cannot be disabled ("Fixed reasoning effort" per the model card),
    # so no `enable_thinking` kwarg and no reasoning-effort control.
    "ergo_moe": ModelFamilySpec(
        family="ergo_moe",
        default_load_in_4bit=True,
        min_vram_gib_for_16bit_lora=1200.0,
        use_unsloth_auto_lora_modules=True,
        use_nightly_vllm=False,
        use_ergo_image=True,
        requires_expert_parallel=True,
        omit_gpu_memory_utilization=True,
        always_reasoning=True,
        # CRITICAL: Ergo delimits CoT with `<ctrl1>...<ctrl2>` (`tokenizer_config.json`), NOT `<think>...</think>`!
        # And under `VLLM_USE_RUST_FRONTEND=1`, `vllm-rs` implements `ergo` as a UNIFIED tool+reasoning parser:
        # passing `--reasoning-parser ergo` alone causes HTTP 500 (`resolved tool=none`) unless
        # `--enable-auto-tool-choice --tool-call-parser ergo` is ALSO passed!
        direct_reasoning_parser="ergo",
        reasoning_parser_candidates=("ergo",),
        unified_tool_call_parser="ergo",
        default_temperature=0.2,
        default_top_p=0.95,
        supports_enable_thinking_kwarg=False,
        default_max_tokens=32768,
        default_ctx_140g=65536,
        default_ctx_75g=32768,
        default_ctx_small=32768,
        extra_bad_words=ERGO_BAD_WORDS,
    ),
    "deepseek_frontier": ModelFamilySpec(
        family="deepseek_frontier",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=600.0,
        use_unsloth_auto_lora_modules=False,
        lora_target_modules=(
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        instruction_part="<｜User｜>",
        response_part="<｜Assistant｜>",
        uses_native_reasoning_field=True,
        lora_alpha_ratio=1.0,
        supports_reasoning_effort_kwarg=True,
        use_nightly_vllm=False,
        reasoning_parser_candidates=("deepseek_v41", "deepseek_v4", "deepseek_v3", "deepseek_r1"),
        # DeepSeek-V4.1-Flash-1214 Jinja template (`encoding/encoding.py`) accepts both
        # `enable_thinking: bool` and `reasoning_effort` (`"none".."max"` or int `1..100`).
        # Interactive/eval defaults use `temperature=0.2, top_p=0.95` (96.7% Pass@1 / 1.057 reward
        # vs 90.0% at untruncated 1.0/1.0 when `<｜DSML｜` is masked); `rollout.js` explicitly
        # overrides `temp=1.0` for `K > 1` V8-verified RFT harvesting.
        default_temperature=0.2,
        default_top_p=0.95,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=32768,
        default_ctx_140g=65536,
        default_ctx_75g=32768,
        default_ctx_small=32768,
    ),
    # Mistral 5 `NemoChonk` (`mistralai/NemoChonk-Nano-95B-A7B-Preview` & `mistralai/NemoChonk-Flash-422B-A24B-Preview`):
    #   - Consolidated safetensors + `params.json` + `tekken.json` (v15) hybrid GDP + DSA Sparse-MQA MoE with built-in 3-token MTP.
    #   - Uses `baffle_nemochonk_v15.jinja` compiled directly into exact Tekken v15 control token IDs (`1..37`) via
    #     `--tokenizer-mode baffle_mistral` (`baffle_modal/nemochonk_template.py`), preserving KV-prefix invariance across Boost leaves.
    #   - Sampling MUST send `temperature=1.0, top_p=1.0, min_p=0.005` (`top_p=0.95` risks endless decode loops) and pure TP (`requires_expert_parallel=False`).
    "nemochonk_moe": ModelFamilySpec(
        family="nemochonk_moe",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=140.0,
        use_unsloth_auto_lora_modules=False,
        instruction_part="[INST]",
        response_part="[/MODEL_SETTINGS]",
        fallback_instruction_parts=("[INST]",),
        fallback_response_parts=("[/INST]",),
        supports_reasoning_effort_kwarg=True,
        use_nightly_vllm=False,
        use_nemochonk_image=True,
        requires_expert_parallel=False,
        omit_gpu_memory_utilization=True,
        direct_reasoning_parser="mistral",
        reasoning_parser_candidates=("mistral",),
        unified_tool_call_parser="mistral",
        default_temperature=1.0,
        default_top_p=1.0,
        default_min_p=0.005,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=32768,
        speculative_method="mtp",
        speculative_num_tokens=3,
        disable_multimodal_images=True,
        default_ctx_140g=262144,
        default_ctx_75g=131072,
        default_ctx_small=65536,
        extra_bad_words=NEMOCHONK_BAD_WORDS,
    ),
    # Meta Superintelligence Labs `Muse-Glimmer-1.5-30B` (BF16 `59.55 GB` + NVFP4 `17.4 GB`, 1M+ ctx):
    #   - 29.6B Dense Causal Transformer (52 layers: 39 SWA-2048 RoPE theta=500k + 13 Global NoPE, 32Q/2KV GQA 16:1 -> 13 KiB/tok global KV!).
    #   - Paired with `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash2DraftModel`, 5.5 GB BF16, k=15 parallel drafting).
    #   - Co-optimized with `baffle_muse_glimmer.jinja` + `skip_special_tokens=False` + Baffle's in-band `MuseChannelStreamSplitter`
    #     (`to=self<|message|>...<|eom|>` -> `thinking`, `to=user<|message|>...<|eot|>` -> `text`). Bypassing vLLM's
    #     `--reasoning-parser muse` eliminates `[vllm.py:2335]` `reasoning_token_ids` warnings, preserves 100% of tokens on
    #     prefilled `:nocot` / `prefill_thinking` `to=user<|message|>` turns, and rescues any `to=<tool>` channel emissions!
    "muse_glimmer": ModelFamilySpec(
        family="muse_glimmer",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=90.0,
        use_unsloth_auto_lora_modules=True,
        lora_target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "output_gate_proj",
            "g_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        instruction_part="<|start|>user<|message|>",
        response_part="<|start|>assistant",
        fallback_instruction_parts=("<|start|>user",),
        fallback_response_parts=("<|start|>assistant to=",),
        uses_native_reasoning_field=True,
        lora_alpha_ratio=1.0,
        sft_turn_start_response_part="<|eot|><|start|>assistant",
        atomic_boundary_tokens=("<|eot|>", "<|end_of_text|>"),
        supports_reasoning_effort_kwarg=True,
        use_nightly_vllm=True,
        omit_gpu_memory_utilization=True,
        direct_reasoning_parser=None,
        reasoning_parser_candidates=(),
        # `det75` live ablation on `1xB200`: `temp=0.3` unlocks `74.6%` DFlash2 (k=15) draft acceptance
        # (`12.2` tok/step, `759 tok/s`, `$1.47`) and raises Pass@1 from `64.0%` (`temp=1.0`) -> `76.0%` (`57/75`)!
        default_temperature=0.3,
        default_top_p=0.95,
        default_top_k=64,
        default_reasoning_effort="xhigh",
        supports_enable_thinking_kwarg=True,
        default_max_tokens=32768,
        speculative_draft_repo="meta-models/Muse-Glimmer-1.5-30B-assistant",
        speculative_method="dflash",
        speculative_num_tokens=15,
        speculative_min_vram_gib=90,
        disable_multimodal_images=False,
        multimodal_limits_json='{"image":8,"video":2}',
        freeze_vision_tower_in_lora=True,
        default_ctx_140g=262144,
        default_ctx_75g=131072,
        default_ctx_small=65536,
        extra_bad_words=MUSE_GLIMMER_BAD_WORDS,
    ),
    # `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` (35B MoE w/ 3B active + 20B PLE N-gram table + 2B MTP, 1M ctx):
    #   - 40-layer `3:1` Gated DeltaNet + Qwen Sparse Attention (`indexer_budget=2048`, 2 KV heads, native NVFP4 KV cache).
    #   - GPU-resident weights: `72.7 GB` (BF16) or `39.7 GB` (FP8); `41 GB` (BF16) / `20.5 GB` (FP8) layer-2 PLE N-gram
    #     table stays in host RAM (`compute_host_memory_mib >= 196608` MiB on single-GPU B200/B300/H200).
    #   - Served via `vllm/vllm-openai:qwen4` (`use_qwen4_image=True`) with `--tokenizer-mode baffle_qwen4` compiling
    #     `baffle_qwen4.jinja` into exact `Qwen4ChatEncoder` segment `tiktoken` IDs (`allow_special=True` on scaffolding,
    #     `allow_special=False` on data), `--language-model-only`, `--kv-cache-dtype nvfp4`,
    #     `--attention-config.indexer_kv_dtype fp8`, `--reasoning-parser qwen4 --tool-call-parser qwen4`, and built-in
    #     3-token MTP (`index_share_for_mtp_iteration=True`).
    "qwen4_moe": ModelFamilySpec(
        family="qwen4_moe",
        default_load_in_4bit=False,
        min_vram_gib_for_16bit_lora=120.0,
        use_unsloth_auto_lora_modules=True,
        lora_target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        fallback_instruction_parts=("<|im_start|>user",),
        fallback_response_parts=("<|im_start|>assistant",),
        supports_reasoning_effort_kwarg=True,
        trust_remote_code=True,
        use_nightly_vllm=False,
        use_qwen4_image=True,
        requires_expert_parallel=False,
        omit_gpu_memory_utilization=True,
        direct_reasoning_parser="qwen4",
        reasoning_parser_candidates=("qwen4", "qwen3"),
        unified_tool_call_parser="qwen4",
        default_temperature=1.0,
        default_top_p=0.95,
        default_top_k=20,
        default_reasoning_effort="high",
        supports_enable_thinking_kwarg=True,
        default_max_tokens=32768,
        speculative_method="mtp",
        speculative_num_tokens=3,
        disable_multimodal_images=True,
        default_ctx_140g=262144,
        default_ctx_75g=131072,
        default_ctx_small=65536,
        extra_bad_words=QWEN4_BAD_WORDS,
    ),
}


def resolve_model_repo(model_arg: str) -> str:
    clean = model_arg.strip()
    return MODEL_ALIASES.get(clean.lower(), clean)


def get_model_family_spec(model_repo: str) -> ModelFamilySpec:
    resolved = resolve_model_repo(model_repo)
    low = resolved.lower()
    if "varloop" in low:
        return FAMILY_SPECS["inkling2_varloop"]
    if "inkling" in low:
        return FAMILY_SPECS["inkling2"]
    if "muse-glimmer" in low or "muse_glimmer" in low or "glimmer-1.5" in low:
        return FAMILY_SPECS["muse_glimmer"]
    if "ripple" in low or "ricursive" in low:
        return FAMILY_SPECS["ripple_dense"] if "base" in low else FAMILY_SPECS["ripple_instruct"]
    if "qwen4" in low or "qwen3.8-flash" in low:
        return FAMILY_SPECS["qwen4_moe"]
    if "arex" in low or "qwen3.8" in low or "qwen3.5" in low or "qwen3-next" in low:
        return FAMILY_SPECS["qwen3_hybrid_27b"]
    if "qwen" in low or "qwq" in low:
        return FAMILY_SPECS["qwen_dense"]
    if "gemma" in low:
        return FAMILY_SPECS["gemma"]
    if "nemochonk" in low or "mistral-5" in low or "mistral5" in low:
        return FAMILY_SPECS["nemochonk_moe"]
    if "ergo" in low:
        return FAMILY_SPECS["ergo_moe"]
    if "deepseek" in low or "kimi" in low:
        return FAMILY_SPECS["deepseek_frontier"]
    # Safe ChatML-first default for open HuggingFace checkpoints
    return FAMILY_SPECS["qwen_dense"]


def detect_response_delimiters(rendered_sample: str, spec: ModelFamilySpec) -> tuple[str, str] | None:
    """Verify exact user/assistant delimiters present in `rendered_sample` before calling
    Unsloth's `train_on_responses_only` so custom fine-tune chat templates never silently mask 100% of tokens!
    """
    candidates: list[tuple[str, str]] = []
    if spec.instruction_part and spec.response_part:
        candidates.append((spec.instruction_part, spec.response_part))
    for u_tag, a_tag in zip(spec.fallback_instruction_parts, spec.fallback_response_parts):
        candidates.append((u_tag, a_tag))
    # Universal fallbacks across ChatML, Muse-Glimmer, Inkling, Ergo, Llama-3, Gemma, DeepSeek, NemoChonk
    candidates.extend(
        [
            ("<|im_start|>user\n", "<|im_start|>assistant\n"),
            ("<|im_start|>user", "<|im_start|>assistant"),
            ("<|start|>user<|message|>", "<|start|>assistant"),
            ("<|message_user|>", "<|message_model|>"),
            ("User<ctrl0>", "Assistant<ctrl0>"),
            ("<|turn>user\n", "<|turn>model\n"),
            ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"),
            ("<start_of_turn>user\n", "<start_of_turn>model\n"),
            ("<｜User｜>", "<｜Assistant｜>"),
            ("[INST]", "[/MODEL_SETTINGS]"),
        ]
    )
    for inst_p, resp_p in candidates:
        if inst_p in rendered_sample and resp_p in rendered_sample:
            return inst_p, resp_p
    return None


HARNESS_TEMPLATE_KWARG_KEYS = (
    "enable_thinking",
    "drop_thinking",
    "preserve_thinking",
    "prefill_thinking",
    "prefill_assistant",
    "enable_ops",
    "enable_tx",
    "enable_engineer",
    "agentic_mode",
    "tail_turn_mode",
    "turn_role",
    "turn_lens",
    "allow_dsml",
    # Compatibility aliases normalized below:
    "enable_da_ops",
    "enable_bf_ops",
    "ops_mode",
    "code_mode",
    "engineer_mode",
    "enable_next_steps",
    "agentic",
)


BAFFLE_CHAT_TEMPLATE_FILENAME_BY_FAMILY: dict[str, str] = {
    "deepseek_frontier": "baffle_deepseek_v41.jinja",
    "nemochonk_moe": "baffle_nemochonk_v15.jinja",
    "muse_glimmer": "baffle_muse_glimmer.jinja",
    "qwen4_moe": "baffle_qwen4.jinja",
    "ergo_moe": "baffle_ergo.jinja",
    "inkling2": "baffle_inkling2.jinja",
    "inkling2_varloop": "baffle_inkling2.jinja",
    "gemma": "baffle_gemma4.jinja",
    "ripple_dense": "baffle_sovereign_chatml.jinja",
    "ripple_instruct": "baffle_sovereign_chatml.jinja",
    "qwen3_hybrid_27b": "baffle_sovereign_chatml.jinja",
    "qwen_dense": "baffle_sovereign_chatml.jinja",
}


def resolve_baffle_chat_template_for_family(family_spec: ModelFamilySpec) -> str | None:
    """Return the canonical custom Baffle Jinja2 chat template string for EVERY supported `family_spec`
    so `vLLM <-> Chat Template <-> Baffle Harness` co-optimization applies across the entire fleet!
    """
    fam = family_spec.family
    if fam == "deepseek_frontier":
        return BAFFLE_DEEPSEEK_V41_TEMPLATE
    if fam == "nemochonk_moe":
        return BAFFLE_NEMOCHONK_V15_TEMPLATE
    if fam == "muse_glimmer":
        return BAFFLE_MUSE_GLIMMER_TEMPLATE
    if fam == "qwen4_moe":
        return BAFFLE_QWEN4_TEMPLATE
    if fam == "ergo_moe":
        return BAFFLE_ERGO_TEMPLATE
    if fam in ("inkling2", "inkling2_varloop"):
        return BAFFLE_INKLING2_TEMPLATE
    if fam == "gemma":
        return BAFFLE_GEMMA4_TEMPLATE
    if (
        fam in ("ripple_dense", "ripple_instruct", "qwen3_hybrid_27b", "qwen_dense")
        or family_spec.inject_sovereign_chatml
        or getattr(family_spec, "use_sovereign_template_on_lora", False)
    ):
        return BAFFLE_SOVEREIGN_CHATML_TEMPLATE
    return BAFFLE_SOVEREIGN_CHATML_TEMPLATE


def normalize_harness_template_kwargs(raw_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Canonicalize template-level boolean switches (`enable_thinking`, `enable_ops`, `enable_tx`, `enable_engineer`),
    agentic KV-forest controls (`agentic_mode`, `tail_turn_mode`, `turn_role`, `turn_lens`),
    and autoregressive stream continuation prefills (`prefill_thinking`, `prefill_assistant`).
    """
    if not isinstance(raw_kwargs, dict) or not raw_kwargs:
        return {}
    out: dict[str, Any] = {}
    if "enable_thinking" in raw_kwargs and raw_kwargs["enable_thinking"] is not None:
        out["enable_thinking"] = bool(raw_kwargs["enable_thinking"])
    if "drop_thinking" in raw_kwargs and raw_kwargs["drop_thinking"] is not None:
        out["drop_thinking"] = bool(raw_kwargs["drop_thinking"])
    if "preserve_thinking" in raw_kwargs and raw_kwargs["preserve_thinking"] is not None:
        out["preserve_thinking"] = bool(raw_kwargs["preserve_thinking"])
    if "tail_turn_mode" in raw_kwargs and raw_kwargs["tail_turn_mode"] is not None:
        out["tail_turn_mode"] = bool(raw_kwargs["tail_turn_mode"])
    if "allow_dsml" in raw_kwargs and raw_kwargs["allow_dsml"] is not None:
        out["allow_dsml"] = bool(raw_kwargs["allow_dsml"])
    if isinstance(raw_kwargs.get("turn_role"), str) and raw_kwargs["turn_role"].strip():
        out["turn_role"] = raw_kwargs["turn_role"].strip()[:32]
    if isinstance(raw_kwargs.get("turn_lens"), str) and raw_kwargs["turn_lens"].strip():
        out["turn_lens"] = raw_kwargs["turn_lens"].strip()[:48]
    raw_ag = raw_kwargs.get("agentic_mode") if raw_kwargs.get("agentic_mode") is not None else raw_kwargs.get("agentic")
    if isinstance(raw_ag, str) and raw_ag.strip().lower() in ("solo", "boost", "shard"):
        out["agentic_mode"] = raw_ag.strip().lower()

    if isinstance(raw_kwargs.get("prefill_thinking"), str) and raw_kwargs["prefill_thinking"].strip():
        out["prefill_thinking"] = raw_kwargs["prefill_thinking"].strip()[:32768]
    if "continue_thinking" in raw_kwargs and raw_kwargs["continue_thinking"] is not None:
        out["continue_thinking"] = bool(raw_kwargs["continue_thinking"])
    if isinstance(raw_kwargs.get("prefill_assistant"), str) and len(raw_kwargs["prefill_assistant"]) > 0:
        # Preserve exact trailing whitespace/newlines on `prefill_assistant` for KV prefix-cache alignment!
        out["prefill_assistant"] = raw_kwargs["prefill_assistant"][:65536]

    if "enable_ops" in raw_kwargs and raw_kwargs["enable_ops"] is not None:
        out["enable_ops"] = bool(raw_kwargs["enable_ops"])
    elif "enable_da_ops" in raw_kwargs and raw_kwargs["enable_da_ops"] is not None:
        out["enable_ops"] = bool(raw_kwargs["enable_da_ops"])
    elif "enable_bf_ops" in raw_kwargs and raw_kwargs["enable_bf_ops"] is not None:
        out["enable_ops"] = bool(raw_kwargs["enable_bf_ops"])
    elif "ops_mode" in raw_kwargs and raw_kwargs["ops_mode"] is not None:
        s = str(raw_kwargs["ops_mode"]).strip().lower()
        out["enable_ops"] = s not in ("none", "off", "false", "")

    if "enable_tx" in raw_kwargs and raw_kwargs["enable_tx"] is not None:
        out["enable_tx"] = bool(raw_kwargs["enable_tx"])
    elif "code_mode" in raw_kwargs and raw_kwargs["code_mode"] is not None:
        out["enable_tx"] = bool(raw_kwargs["code_mode"])

    if "enable_engineer" in raw_kwargs and raw_kwargs["enable_engineer"] is not None:
        out["enable_engineer"] = bool(raw_kwargs["enable_engineer"])
    elif "engineer_mode" in raw_kwargs and raw_kwargs["engineer_mode"] is not None:
        out["enable_engineer"] = bool(raw_kwargs["engineer_mode"])
    elif "enable_next_steps" in raw_kwargs and raw_kwargs["enable_next_steps"] is not None:
        out["enable_engineer"] = bool(raw_kwargs["enable_next_steps"])

    return out


def apply_harness_mode_to_messages(
    messages: list[dict[str, Any]],
    raw_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Mirror `SOVEREIGN_CHATML_TEMPLATE`'s 3-flag `<harness_mode ops="..." tx="..." engineer="..." />`
    synthesis onto `messages` for non-Sovereign-ChatML model families (`inkling2`, `qwen3_hybrid_27b`,
    `gemma`, `deepseek_frontier`) so `chat_template_kwargs` work identically across EVERY model family!
    """
    kw = normalize_harness_template_kwargs(raw_kwargs)
    has_sys = bool(messages and isinstance(messages[0], dict) and messages[0].get("role") == "system")
    raw_sys = str(messages[0].get("content") or "") if has_sys else ""

    if "<harness_mode " in raw_sys:
        return messages

    if "enable_ops" in kw:
        eff_ops = bool(kw["enable_ops"])
    elif any(tag in raw_sys for tag in ("# The da_ops protocol", "# The bf_ops protocol", "```da_ops", "```bf_ops")):
        eff_ops = True
    else:
        eff_ops = False

    if "enable_tx" in kw:
        eff_tx = bool(kw["enable_tx"])
    elif "Code Mode (`tx` op" in raw_sys:
        eff_tx = True
    else:
        eff_tx = False

    if "enable_engineer" in kw:
        eff_eng = bool(kw["enable_engineer"])
    else:
        eff_eng = ("Engineer mode:" in raw_sys) or ("Next Steps" in raw_sys)

    eff_agentic = str(kw.get("agentic_mode") or "").strip()
    any_kwarg = any(k in kw for k in ("enable_ops", "enable_tx", "enable_engineer", "agentic_mode"))
    if not (any_kwarg or eff_ops or eff_tx or eff_eng):
        return messages

    ag_attr = f' agentic="{eff_agentic}"' if eff_agentic else ""
    parts = [
        f'<harness_mode ops="{"enabled" if eff_ops else "disabled"}" tx="{"enabled" if eff_tx else "disabled"}" engineer="{"enabled" if eff_eng else "disabled"}"{ag_attr} />'
    ]
    if eff_ops and not any(t in raw_sys for t in ("# The da_ops protocol", "# The bf_ops protocol", "```da_ops", "```bf_ops")):
        parts.append(
            'Express actions as at most ONE ```da_ops (or ```bf_ops alias) fenced block `{"ops": [...]}`. '
            'Reference multi-line strings as `"@NAME"` with `--davai:NAME--` ... `--davai:end--` (or `--baffle:NAME--` ... `--baffle:end--`) payload blocks, '
            'and preserve `@vault:*` and `@sym:*` sentinels verbatim.'
        )
    if eff_tx and "Code Mode (`tx` op" not in raw_sys:
        parts.append(
            "## Code Mode (`tx` op — enabled)\n"
            'For multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` '
            "inside ```da_ops (or ```bf_ops). "
            "`code` runs synchronously in a sealed Copy-on-Write JS sandbox (`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, "
            "`remove`, `move`, `fileset`, `state`, `preview`, `log` — no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files."
        )
    if eff_eng and "Engineer mode:" not in raw_sys:
        parts.append(
            "Engineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options."
        )

    header = "\n".join(parts)
    merged_sys = f"{header}\n\n{raw_sys}" if raw_sys else header
    if has_sys:
        return [{"role": "system", "content": merged_sys}, *messages[1:]]
    return [{"role": "system", "content": merged_sys}, *messages]