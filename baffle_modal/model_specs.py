"""Declarative Model-Family & Alias Registry for Modal Inference and Forge Training (`baffle_modal/model_specs.py`).

Eliminates ad-hoc `is_inkling` branches across `ephemeral_vllm.py` and `forge_trainer.py` so adding
sovereign checkpoints like `BAAI/AREX-2` (`Qwen/Qwen3.8-27B` `3:1` Gated DeltaNet + Full Gated Attention
hybrid), `thinkingmachines/Inkling-2-Mini`, `google/gemma-4-31b-it`, or `DeepSeek-V4.1-Flash` requires
a single declarative spec entry with zero base-layer image thrash.
"""

from __future__ import annotations

from dataclasses import dataclass, field


SOVEREIGN_CHATML_TEMPLATE = """{%- if messages[0]['role'] == 'system' %}
    {{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}
{%- endif %}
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
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- elif enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n' }}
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
    save_embed_and_lm_head: bool = False

    # Serving defaults (`ephemeral_vllm.py`)
    use_nightly_vllm: bool = False
    # Route to the official `vllm/vllm-openai:amazon-fmr-ergo` image (vLLM PR #71118). Required for
    # `Amazon-FMR/Ergo`: upstream Ergo support (PR #71117) is NOT merged, so no wheel recognizes it.
    use_ergo_image: bool = False
    # Ergo applies a per-expert output RMSNorm BEFORE the top-k sum, which needs every expert output
    # resident on a single rank. Plain tensor parallelism shards expert outputs across ranks, so
    # vLLM hard-fails with `NotImplementedError` unless `--enable-expert-parallel` is passed at TP>1.
    requires_expert_parallel: bool = False
    # Newer vLLM builds (the Ergo image included) size an EXTENSIBLE KV cache from memory measured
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
    default_top_k: int | None = None
    default_presence_penalty: float | None = None
    supports_enable_thinking_kwarg: bool = False
    default_max_tokens: int = 16384
    supports_dspark: bool = False
    disable_multimodal_images: bool = False
    default_ctx_140g: int = 131072
    default_ctx_75g: int = 65536
    default_ctx_small: int = 32768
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
    "deepseek-v4.1-flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-v4.1-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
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
        save_embed_and_lm_head=True,
        use_nightly_vllm=True,
        direct_reasoning_parser="deepseek_r1",
        reasoning_parser_candidates=("deepseek_r1", "qwen3"),
        default_temperature=0.2,
        default_top_p=0.95,
        supports_enable_thinking_kwarg=True,
        default_max_tokens=16384,
        default_ctx_140g=65536,
        default_ctx_75g=32768,
        default_ctx_small=16384,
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
    ),
    "deepseek_frontier": ModelFamilySpec(
        family="deepseek_frontier",
        default_load_in_4bit=True,
        min_vram_gib_for_16bit_lora=600.0,
        use_unsloth_auto_lora_modules=True,
        instruction_part="<｜User｜>",
        response_part="<｜Assistant｜>",
        use_nightly_vllm=False,
        reasoning_parser_candidates=("deepseek_v41", "deepseek_v4", "deepseek_v3", "deepseek_r1"),
        default_temperature=0.2,
        default_max_tokens=16384,
        default_ctx_140g=65536,
        default_ctx_75g=32768,
        default_ctx_small=32768,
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
    if "ripple" in low or "ricursive" in low:
        return FAMILY_SPECS["ripple_dense"]
    if "arex" in low or "qwen3.8" in low or "qwen3.5" in low or "qwen3-next" in low:
        return FAMILY_SPECS["qwen3_hybrid_27b"]
    if "qwen" in low or "qwq" in low:
        return FAMILY_SPECS["qwen_dense"]
    if "gemma" in low:
        return FAMILY_SPECS["gemma"]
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
    # Universal fallbacks across ChatML, Inkling, Llama-3, Gemma, DeepSeek
    candidates.extend(
        [
            ("<|im_start|>user\n", "<|im_start|>assistant\n"),
            ("<|im_start|>user", "<|im_start|>assistant"),
            ("<|message_user|>", "<|message_model|>"),
            ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"),
            ("<start_of_turn>user\n", "<start_of_turn>model\n"),
            ("<｜User｜>", "<｜Assistant｜>"),
        ]
    )
    for inst_p, resp_p in candidates:
        if inst_p in rendered_sample and resp_p in rendered_sample:
            return inst_p, resp_p
    return None