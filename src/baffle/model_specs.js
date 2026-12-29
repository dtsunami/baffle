/**
 * Declarative Sovereign Model Registry & Hardware Sizing Rules (`src/baffle/model_specs.js`).
 *
 * Single source of truth across `modal_ephemeral.js`, `src/forge/index.js`, `src/forge/client.js`,
 * `bin/baffle.js`, and REPL `/model` + `/forge` + `/modal` commands.
 */

export const DEFAULT_INKLING_ADAPTER = 'inkling2_26b_bf_ops_v2';
export const DEFAULT_RIPPLE_INSTRUCT_ADAPTER = 'ripple65b_instruct_tx_64k_v6';
export const DEFAULT_SOVEREIGN_MODAL_MODEL = 'ripple-65b-preview';

export const MODAL_MODEL_ALIASES = {
  'inkling-2-mini': 'thinkingmachines/Inkling-2-Mini',
  'inkling2-mini': 'thinkingmachines/Inkling-2-Mini',
  'inkling-2-varloop': 'thinkingmachines/TML-d24-varloop-research',
  'inkling-2-small': 'thinkingmachines/Inkling-2-Small',
  'ripple-65b': 'ricursiveAI/Ripple-65B-Base-Preview',
  'ripple65b': 'ricursiveAI/Ripple-65B-Base-Preview',
  'ripple-65b-base': 'ricursiveAI/Ripple-65B-Base-Preview',
  'ripple-65b-base-preview': 'ricursiveAI/Ripple-65B-Base-Preview',
  'ripple-65b-preview': 'ricursiveAI/Ripple-65B-Preview',
  'ripple-65b-instruct': 'ricursiveAI/Ripple-65B-Preview',
  'ripple65b-preview': 'ricursiveAI/Ripple-65B-Preview',
  'ripple65b-instruct': 'ricursiveAI/Ripple-65B-Preview',
  'ripple-65b-nvfp4': 'ricursiveAI/Ripple-65B-Preview-NVFP4',
  'arex-2': 'BAAI/AREX-2',
  'arex2': 'BAAI/AREX-2',
  'arex-2-27b': 'BAAI/AREX-2',
  'baai/arex-2': 'BAAI/AREX-2',
  'qwen3.8-27b': 'Qwen/Qwen3.8-27B',
  'qwen3.8-flash-next': 'Qwen/Qwen3.8-Flash-Next',
  'qwen3.8-flash': 'Qwen/Qwen3.8-Flash-Next',
  'qwen3-30b-a3b': 'Qwen/Qwen3-30B-A3B',
  'qwen3-32b': 'Qwen/Qwen3-32B',
  'gemma-4-31b': 'google/gemma-4-31b-it',
  'deepseek-v4.1-flash-1214': 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
  'deepseek-v4.1-flash-1017': 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
  'deepseek-v4.1-flash': 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
  'deepseek-flash': 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
  'deepseek-r1': 'deepseek-ai/DeepSeek-R1',
  'deepseek-v3': 'deepseek-ai/DeepSeek-V3',
  'kimi-k3.1-pro': 'moonshotai/Kimi-K3.1-Pro',
  'kimi-k3.1': 'moonshotai/Kimi-K3.1-Pro',
  'kimi-k3': 'moonshotai/Kimi-K3',
  'ergo': 'Amazon-FMR/Ergo',
  'amazon-ergo': 'Amazon-FMR/Ergo',
  'ergo-mxfp4': 'Amazon-FMR/Ergo',
  'ergo-mxfp8': 'Amazon-FMR/Ergo-mxfp8',
  'ergo-bf16': 'Amazon-FMR/Ergo-bf16',
  'qwen3.6-35b-a3b': 'Qwen/Qwen3.6-35B-A3B',
  'qwen3.6-35b': 'Qwen/Qwen3.6-35B-A3B',
  'qwen4-35b-a3b': 'Qwen/Qwen4-35B-A3B',
  'qwen4-35b-a3b-bf16': 'Qwen/Qwen4-35B-A3B',
  'qwen4-35b': 'Qwen/Qwen4-35B-A3B',
  'qwen4-35': 'Qwen/Qwen4-35B-A3B',
  'qwen4': 'Qwen/Qwen4-35B-A3B',
  'qwen4-35b-a3b-fp8': 'Qwen/Qwen4-35B-A3B-FP8',
  'qwen4-35b-fp8': 'Qwen/Qwen4-35B-A3B-FP8',
  'qwen4-35-fp8': 'Qwen/Qwen4-35B-A3B-FP8',
  'qwen4-fp8': 'Qwen/Qwen4-35B-A3B-FP8',
  'qwen4-35b-a3b-nvfp4': 'RedHatAI/Qwen4-35B-A3B-NVFP4',
  'qwen4-nvfp4': 'RedHatAI/Qwen4-35B-A3B-NVFP4',
  'nemochonk-flash': 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
  'nemochonk-422b': 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
  'nemochonk': 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
  'mistral-5-flash': 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
  'mistral5-flash': 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
  'nemochonk-nano': 'mistralai/NemoChonk-Nano-95B-A7B-Preview',
  'nemochonk-95b': 'mistralai/NemoChonk-Nano-95B-A7B-Preview',
  'mistral-5-nano': 'mistralai/NemoChonk-Nano-95B-A7B-Preview',
  'mistral5-nano': 'mistralai/NemoChonk-Nano-95B-A7B-Preview',
  'muse-glimmer-1.5-30b': 'meta-models/Muse-Glimmer-1.5-30B',
  'muse-glimmer-1.5-30b-bf16': 'meta-models/Muse-Glimmer-1.5-30B',
  'muse-glimmer-1.5': 'meta-models/Muse-Glimmer-1.5-30B',
  'muse-glimmer-30b': 'meta-models/Muse-Glimmer-1.5-30B',
  'muse-glimmer': 'meta-models/Muse-Glimmer-1.5-30B',
  'glimmer-1.5-30b': 'meta-models/Muse-Glimmer-1.5-30B',
  'glimmer-1.5': 'meta-models/Muse-Glimmer-1.5-30B',
  'muse-glimmer-1.5-30b-nvfp4': 'meta-models/Muse-Glimmer-1.5-30B-NVFP4',
  'muse-glimmer-nvfp4': 'meta-models/Muse-Glimmer-1.5-30B-NVFP4',
  'muse-spark': 'meta-models/Muse-Spark-Open-816B-A42B',
  'muse-spark-nvfp4': 'meta-models/Muse-Spark-Open-816B-A42B-NVFP4',
};

/**
 * Sovereign model profiles exposed via `baffle forge profiles` and `/forge profiles`.
 */
export const SOVEREIGN_MODEL_PROFILES = {
  'inkling-2-mini': {
    id: 'thinkingmachines/Inkling-2-Mini',
    family: 'inkling2',
    defaultAdapter: DEFAULT_INKLING_ADAPTER,
    gguf: 'ggml-org/Inkling-2-Mini-GGUF:IQ4_NL',
    license: 'Apache-2.0',
    architecture: 'Looped MoE (24 stored layers = 6 prelude + 12×3 latent loop + 6 final = 48 work layers)',
    totalParams: '26.4B (8 of 128 experts)',
    activeParams: '3.4B (1 pass) / 5.4B (default 3 passes)',
    diskFootprint: '~20 GB single checkpoint (NVFP4 layers 1-20 + MXFP8 layers 21-24)',
    kvCache: '48 caches up to 1M ctx (8 full-attention + 40 × 1,024-token SWA)',
    recommendedGpu: 'rtx-pro-6000 ($3.03/hr 96GB Blackwell) or 1xb200 (or 16GB+ local GPU + DDR5 MoE offload)',
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu: '1xb200',
    defaultTemperature: 0.1,
    supportsReasoningEffort: true,
    strengths: 'DeepSWE 48.2%, SWE-bench Pro Hard 77.9%, BrowseComp 79.0%, <50% thinking token burn at 3 loops',
    watchouts:
      'Less eager to emit tool actions out-of-the-box (AutomationBench 41.8%) & GGUF loop quantization sensitive; run native weights in vLLM/SGLang or pair as Architect w/ Qwen3.8-27B / LoRA-Without-Regret adapter.',
  },
  'inkling-2-varloop': {
    id: 'thinkingmachines/TML-d24-varloop-research',
    family: 'inkling2_varloop',
    license: 'Apache-2.0',
    architecture: 'Variable-pass Looped MoE (1..5 passes configurable at launch)',
    totalParams: '26.4B',
    activeParams: '3.4B (1L) · 4.4B (2L) · 5.4B (3L) · 6.4B (4L) · 7.4B (5L)',
    recommendedGpu: '1xb200 or 1xh100',
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu: '1xb200',
    defaultTemperature: 0.1,
    supportsReasoningEffort: true,
  },
  'arex-2': {
    id: 'BAAI/AREX-2',
    family: 'qwen3_hybrid_27b',
    baseModel: 'Qwen/Qwen3.8-27B',
    license: 'Open Weights (Qwen3.8-27B derivative)',
    architecture: '64-Layer 3:1 Gated DeltaNet (linear_attention) + Full Gated Attention Hybrid',
    totalParams: '27.2B',
    activeParams: '27.2B per token (48 fixed-state DeltaNet + 16 full GQA layers)',
    diskFootprint: '~54.4 GB BF16 safetensors (~27.5 GB FP8)',
    kvCache: '75% fixed-size recurrent DeltaNet state + 16 full GQA caches (~64 KB/tok BF16)',
    recommendedGpu: 'Train: rtx-pro-6000 (96GB BF16 LoRA) or 1xb200 · Serve: 1xb200 / 1xh200 / rtx-pro-6000',
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu: '1xb200',
    defaultTemperature: 0.6,
    defaultTopP: 0.95,
    defaultTopK: 20,
    defaultPresencePenalty: 0.6,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: false,
    strengths: 'BAAI reasoning/agentic fine-tune on Qwen3.8-27B with compact 3:1 Gated DeltaNet long-context memory',
    watchouts:
      '54.4 GiB BF16 weights fit natively in 96GB+ (RTX-PRO-6000 / H200 / B200); chat template prefills <think>, so always keep CoT stripped from multi-turn context.',
  },
  'qwen3.8-27b': {
    id: 'Qwen/Qwen3.8-27B',
    family: 'qwen3_hybrid_27b',
    license: 'Apache-2.0',
    architecture: '27B 3:1 Gated DeltaNet + Full Gated Attention Transformer (64 layers)',
    totalParams: '27.2B',
    activeParams: '27.2B per token',
    diskFootprint: '~54.4 GB BF16 safetensors',
    recommendedGpu: '1xb200, 1xh200, or rtx-pro-6000 (96GB)',
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu: '1xb200',
    defaultTemperature: 0.6,
    defaultTopP: 0.95,
    defaultTopK: 20,
    defaultPresencePenalty: 0.6,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: false,
    strengths: 'Eager tool execution & strict multi-constraint instruction following (AutomationBench 48.2%)',
  },
  'ripple-65b': {
    id: 'ricursiveAI/Ripple-65B-Base-Preview',
    family: 'ripple_dense',
    license: 'Open Weights (Ricursive Intelligence)',
    architecture: '80-Layer Thin-and-Deep Dense Transformer (d_model=5120, SWA + Global NoPE + Value Residuals + FFN Clipping)',
    totalParams: '65B',
    activeParams: '65B per token',
    diskFootprint: '~130 GB BF16 safetensors (~65 GB FP8 · ~32.5 GB NVFP4)',
    kvCache: 'Compact SWA + Global NoPE (up to 1M ctx)',
    recommendedGpu: 'Train: 1xb200 (180GB native BF16 LoRA) or rtx-pro-6000 (--4bit) · Serve: 2xb200 (BF16) or 1xb200 (FP8/NVFP4)',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '2xb200',
    defaultTemperature: 0.2,
    defaultTopP: 0.95,
    defaultPresencePenalty: 0.15,
    defaultMaxTokens: 32768,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: false,
    trustRemoteCode: true,
    strengths: '12T-token English+code base with zero vendor <tool_call> post-train bleed; clean blank-slate Sovereign ChatML + bf_ops alignment',
    watchouts:
      'Pretrain-only checkpoint (@ 8K seq len): requires Sovereign ChatML template injection, embed_tokens/lm_head training, and --trust-remote-code.',
  },
  'ripple-65b-preview': {
    id: 'ricursiveAI/Ripple-65B-Preview',
    family: 'ripple_instruct',
    defaultAdapter: DEFAULT_RIPPLE_INSTRUCT_ADAPTER,
    speculativeDraftModel: 'ricursiveAI/Ripple-65B-Preview-DFlash2',
    license: 'Apache-2.0 (Ricursive Intelligence)',
    architecture: '80-Layer Thin-and-Deep Dense Transformer (d_model=5120, 4:1 SWA 1024 + Global NoPE, 2M ctx)',
    totalParams: '65B',
    activeParams: '65B per token',
    diskFootprint: '~125 GB BF16 safetensors (~33 GB NVFP4 in ricursiveAI/Ripple-65B-Preview-NVFP4)',
    kvCache: 'Compact 4:1 SWA (64 × 1024w) + 16 Global NoPE (trained up to 2M ctx)',
    recommendedGpu: 'Train: 1xb300 / 1xb200 (native BF16 LoRA) · Serve: 1xb300 (BF16 TP=1, 1M ctx) or 1xb200 (NVFP4/FP8)',
    defaultTrainGpu: 'B300',
    defaultServeGpu: '1xb300',
    defaultTemperature: 0.3,
    defaultTopP: 0.95,
    defaultPresencePenalty: 0.15,
    defaultMaxTokens: 65536,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: false,
    trustRemoteCode: true,
    strengths: '80.52 Terminal-Bench 2.1 · 79.1 SWE-bench Pro v2.0 Hard · 98.3 AIME 2025 · 403B post-train tokens @ up to 2M ctx',
    watchouts:
      'Deliberative <think>...</think> RL model (subword <think> tags): train LoRA with --cot keep and DO NOT resize vocab or overwrite embed_tokens/lm_head.',
  },
  'kimi-k3.1-pro': {
    id: 'moonshotai/Kimi-K3.1-Pro',
    family: 'kimi_k3',
    license: 'Open Weights (Moonshot AI)',
    architecture: '~3T-class natively multimodal MoE, 1M-token context',
    totalParams: '~2.8T-3T MoE',
    recommendedGpu: '8xb200 (1.44 TB HBM3e) — will NOT fit smaller clusters at BF16',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '8xb200',
    defaultTemperature: 0.2,
    supportsReasoningEffort: false,
    trustRemoteCode: true,
    strengths: 'Frontier open-weight agentic tool use, long-horizon coding and research',
    watchouts:
      'Weights alone exceed 1 TB at BF16; 8xB200 is the minimum viable serve target and even that assumes a quantized checkpoint. Expect very long cold pulls.',
  },
  'ergo': {
    id: 'Amazon-FMR/Ergo',
    family: 'ergo_moe',
    license: 'Amazon Ergo Open-Weights License (free, commercial use, AUP applies)',
    architecture: 'Mixture-of-experts transformer · 256 routed experts/layer (8 active) + 1 shared',
    totalParams: '1.1T',
    activeParams: '55B per token',
    // The DEFAULT repo is MXFP4 (626 GB). Variant repos differ enormously in footprint:
    //   Amazon-FMR/Ergo        MXFP4  626 GB  -> fits 4xB200 (720 GiB) with ~94 GiB headroom
    //   Amazon-FMR/Ergo-mxfp8  MXFP8  1.17 TB -> needs 8xB200 (1.44 TB)
    //   Amazon-FMR/Ergo-bf16   BF16   2.22 TB -> exceeds 8xB200; not servable on this fleet
    diskFootprint: '626 GB MXFP4 (mxfp8 variant 1.17 TB · bf16 variant 2.22 TB)',
    contextWindow: '1M tokens (128K max output)',
    recommendedGpu: '4xb200 for MXFP4 · 8xb200 for MXFP8 · bf16 exceeds an 8xB200 node',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '4xb200',
    defaultTemperature: 0.2,
    defaultTopP: 0.95,
    defaultMaxTokens: 32768,
    alwaysReasoning: true,
    supportsEnableThinking: false,
    supportsReasoningEffort: false,
    knowledgeCutoff: 'June 2026',
    strengths:
      'DeepSWE 74.2% · Terminal-Bench 4.0 46.2% · FrontierSWE v2 31.5% · prompt-injection resistant, asks before destructive commands',
    watchouts:
      'Text-only (no images). Reasoning is ALWAYS on and cannot be disabled, so simple prompts burn output tokens. ' +
      'Repo ships its own chat template — do NOT inject Sovereign ChatML. 41 downloads at registry time: serving config UNVERIFIED.',
  },
  'qwen3.6-35b-a3b': {
    id: 'Qwen/Qwen3.6-35B-A3B',
    family: 'qwen3_moe',
    license: 'Apache-2.0',
    architecture: '35B total / 3B active MoE',
    totalParams: '35B',
    activeParams: '3B per token',
    recommendedGpu: '1xb200 or 1xh100 (fits comfortably at BF16)',
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu: '1xb200',
    defaultTemperature: 0.6,
    defaultTopP: 0.95,
    supportsEnableThinking: true,
    supportsReasoningEffort: false,
    strengths: 'Strong local agentic browsing loops; MoE offload friendly on 16GB setups via llama.cpp',
  },
  'deepseek-v4.1-flash': {
    id: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
    family: 'deepseek_frontier',
    license: 'MIT',
    architecture: '763B MoE (384 experts/layer, 6 active + 1 shared, ~510 GB FP8 + FP4 experts + MLA, 1M ctx)',
    totalParams: '763B',
    activeParams: '~37B per token',
    diskFootprint: '~510 GB (FP8 + FP4 experts, identical deepseek_v41 config to 1017)',
    recommendedGpu: '4xb200 (native HBM3e) or 4xh100 (non-MoE UVA offload)',
    defaultTrainGpu: '4xb200',
    defaultServeGpu: '4xh100',
    defaultTemperature: 0.2,
    defaultTopP: 0.95,
    defaultMaxTokens: 32768,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: true,
    strengths:
      '61.1 Terminal-Bench 4.1 · 83.3 OSWorld · RL-aligned parallel multi-tool batching (low effort matches 1017 max in <1/3 time; 132.5 tok/s on 4xB200)',
  },
  'nemochonk-nano': {
    id: 'mistralai/NemoChonk-Nano-95B-A7B-Preview',
    family: 'nemochonk_moe',
    license: 'Mistral 5 Ecosystem Open-Weight License',
    architecture: 'Mistral 5 Nano · Hybrid GDP Linear Attention + DSA Sparse-MQA MoE (MXFP8 trunk + MXFP4 routed experts, 3-token MTP, 1M ctx)',
    totalParams: '95B',
    activeParams: '7B per token',
    diskFootprint: '~58 GiB MXFP4 (4 consolidated safetensors + tekken.json v15)',
    contextWindow: '1M tokens (fp8_ds_mla KV cache)',
    recommendedGpu: '1xb200 (TP=1, 256k-1M ctx) or rtx-pro-6000 (96GB) / 1xh200 / 1xh100',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '1xb200',
    defaultTemperature: 1.0,
    defaultTopP: 1.0,
    defaultMinP: 0.005,
    defaultMaxTokens: 32768,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: true,
    strengths: '97.0 GSM8K · 94.2 AIME25 · Single-GPU 95B/A7B agentic MoE with built-in 3-token MTP & 1M context',
    watchouts:
      'Uses Tekken v15 control tokens (`baffle_nemochonk_v15.jinja` + `baffle_mistral` renderer) and requires `temperature=1.0, top_p=1.0, min_p=0.005` (`top_p=0.95` risks endless decode loops).',
  },
  'nemochonk-flash': {
    id: 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
    family: 'nemochonk_moe',
    license: 'Mistral 5 Ecosystem Open-Weight License',
    architecture: 'Mistral 5 Flash · 92-Sublayer Hybrid GDP + DSA Sparse-MQA MoE (512 MXFP4 experts top-10 + 1 shared, 3-token MTP, 1M ctx)',
    totalParams: '422.1B',
    activeParams: '24.1B per token',
    diskFootprint: '258 GB (~241 GiB MXFP4, 13 consolidated safetensors + tekken.json v15)',
    contextWindow: '1M tokens (fp8_ds_mla KV cache)',
    recommendedGpu: '4xb200 (TP=4, 1M ctx + Boost) or 2xb200 / 2xb300 (TP=2) / 4xh200 (TP=4)',
    defaultTrainGpu: '4xb200',
    defaultServeGpu: '4xb200',
    defaultTemperature: 1.0,
    defaultTopP: 1.0,
    defaultMinP: 0.005,
    defaultMaxTokens: 32768,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: true,
    strengths:
      '65.0 AA Cyber Index (#1 open-weight: 82.4 CyberGym-E2E, 67.5 CWE-Bench) · 47.0 Terminal-Bench 4.1 · 71.4 AutomationBench · 93.8 AIME25',
    watchouts:
      'Pure Tensor Parallelism ONLY (`TP=2/4/8`, no `--enable-expert-parallel`); uses `baffle_nemochonk_v15.jinja` Tekken v15 control renderer with `temperature=1.0, top_p=1.0, min_p=0.005`.',
  },
  'muse-glimmer-1.5-30b': {
    id: 'meta-models/Muse-Glimmer-1.5-30B',
    family: 'muse_glimmer',
    speculativeDraftModel: 'meta-models/Muse-Glimmer-1.5-30B-assistant',
    license: 'Apache-2.0 (Meta Superintelligence Labs)',
    architecture: '52-Layer Dense Causal Transformer + ViT-G/14 Perception Encoder (39 × SWA-2048 RoPE + 13 Global NoPE, 32Q/2KV GQA 16:1, 1M+ ctx)',
    totalParams: '29.6B (incl. 1.8B ViT-G/14)',
    activeParams: '27.8B text per token',
    diskFootprint: '59.6 GB BF16 + 5.5 GB DFlash-2 drafter (~17.4 GB + 1.9 GB in Muse-Glimmer-1.5-30B-NVFP4)',
    kvCache: '39 × 2,048-tok SWA + 13 Global NoPE (2 KV heads × 128d BF16 = 13 KiB/tok global -> ~13 GiB @ 1M ctx!)',
    contextWindow: '1M+ tokens',
    recommendedGpu: '1xb200 (BF16 TP=1 + DFlash-2 k=15, 256k-1M ctx) or rtx-pro-6000 / 1xh200 (BF16) / 1xh100 (NVFP4)',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '1xb200',
    defaultTemperature: 0.3,
    defaultTopP: 0.95,
    defaultTopK: 64,
    defaultReasoningEffort: 'xhigh',
    defaultMaxTokens: 32768,
    promptPrefillsThink: false,
    supportsEnableThinking: true,
    supportsReasoningEffort: true,
    supportsImages: true,
    supportsVideo: true,
    inputModalities: ['text', 'image', 'video'],
    knowledgeCutoff: '2026-02-28',
    strengths:
      '76.0% UltraTerminal det75 ($1.47 on 1xB200, 759 tok/s w/ DFlash-2 k=15 @ temp=0.3) · 74.1% DeepSWE v1.1 · 65.0% AutomationBench · 1.3% Siren AgentDojo attack pass@5',
    watchouts:
      'Co-optimized with `baffle_muse_glimmer.jinja` + `skip_special_tokens=false` `MuseChannelStreamSplitter` (`to=self` -> thinking, `to=user` -> content) and `temperature=0.3` (`74.6%` DFlash-2 k=15 acceptance, `12.2` tok/step; use `0.7-1.0` for `K>1` rollouts).',
  },
  'qwen4-35b-a3b': {
    id: 'Qwen/Qwen4-35B-A3B',
    family: 'qwen4_moe',
    license: 'Apache-2.0',
    architecture:
      '40-Layer 3:1 Gated DeltaNet + Qwen Sparse Attention MoE (256 experts top-8 + 1 shared, 10M PLE N-gram table @ layer 2, 1-layer MTP, 1M ctx)',
    totalParams: '35B MoE (+ 20B host-offloaded PLE N-gram embedding + 2B MTP)',
    activeParams: '3B per token',
    diskFootprint: '113.6 GB BF16 (72.7 GB GPU + 41 GB host N-gram) · 60.2 GB in Qwen4-35B-A3B-FP8 (39.7 GB GPU + 20.5 GB host)',
    kvCache: 'Native QAT NVFP4 KV cache (3.6x smaller than BF16, 2 KV heads × 256d) + FP8 QSA indexer (budget 2048 tokens)',
    contextWindow: '1,048,576 tokens natively',
    recommendedGpu: '1xb200 / 1xb300 / 1xh200 (BF16 TP=1 + 3-tok MTP) or rtx-pro-6000 / 1xh100 (Qwen4-35B-A3B-FP8)',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '1xb200',
    defaultTemperature: 1.0,
    defaultTopP: 0.95,
    defaultTopK: 20,
    defaultReasoningEffort: 'high',
    defaultMaxTokens: 32768,
    promptPrefillsThink: true,
    supportsEnableThinking: true,
    supportsReasoningEffort: true,
    trustRemoteCode: true,
    strengths:
      'Single-GPU 3B-active 1M-context agentic MoE with native NVFP4 KV cache, 20B zero-VRAM host N-gram memory, and built-in 3-token MTP',
    watchouts:
      'Co-optimized with `baffle_qwen4.jinja` + `baffle_qwen4` segment-exact `tiktoken` renderer (`allow_special=True` scaffolding, `allow_special=False` data) on `vllm/vllm-openai:qwen4` (`temperature=1.0, top_p=0.95, top_k=20, reasoning_effort="high", preserve_thinking=true`).',
  },
};

export function resolveHfModelId(raw = 'deepseek-v4.1-flash') {
  const s = String(raw || 'deepseek-v4.1-flash').trim();
  return MODAL_MODEL_ALIASES[s.toLowerCase()] || s;
}

const SOVEREIGN_OPEN_WEIGHT_SUBSTR_RE =
  /(?:^|\/)(?:muse-glimmer|muse_glimmer|glimmer-1\.5|muse-spark|inkling-?2|varloop|nemochonk|mistral-?5|qwen4|qwen3(?:\.[568]|-30b|-32b|-next)|ripple-?65b|ricursiveai|arex-?2|ergo(?:-mxfp|-bf16|$)|deepseek-(?:v4|v3|r1|flash)|kimi-k3|gemma-4)(?:\b|[-_])/i;

/**
 * Return true when `modelId` identifies a sovereign open-weight checkpoint or Modal alias
 * that cannot be served by proprietary first-party cloud APIs (`anthropic`, `gemini`, `openai`, `grok`).
 */
export function isSovereignOpenWeightModel(modelId) {
  const raw = String(modelId || '').trim();
  if (!raw) return false;
  const low = raw.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(MODAL_MODEL_ALIASES, low)) return true;
  const resolved = resolveHfModelId(raw).toLowerCase();
  for (const prof of Object.values(SOVEREIGN_MODEL_PROFILES)) {
    if (prof.id.toLowerCase() === resolved) return true;
  }
  return SOVEREIGN_OPEN_WEIGHT_SUBSTR_RE.test(low) || SOVEREIGN_OPEN_WEIGHT_SUBSTR_RE.test(resolved);
}

export function getModelSpec(modelId) {
  const resolved = resolveHfModelId(modelId);
  const low = resolved.toLowerCase();
  for (const prof of Object.values(SOVEREIGN_MODEL_PROFILES)) {
    if (prof.id.toLowerCase() === low) return prof;
  }
  if (low.includes('varloop')) return SOVEREIGN_MODEL_PROFILES['inkling-2-varloop'];
  if (low.includes('inkling')) return SOVEREIGN_MODEL_PROFILES['inkling-2-mini'];
  if (low.includes('ripple') || low.includes('ricursive')) {
    return low.includes('base')
      ? SOVEREIGN_MODEL_PROFILES['ripple-65b']
      : SOVEREIGN_MODEL_PROFILES['ripple-65b-preview'];
  }
  if (low.includes('arex')) return SOVEREIGN_MODEL_PROFILES['arex-2'];
  if (low.includes('qwen4') || low.includes('qwen3.8-flash')) {
    return SOVEREIGN_MODEL_PROFILES['qwen4-35b-a3b'];
  }
  if (low.includes('qwen3.8') || low.includes('qwen3.5') || low.includes('qwen3-next')) {
    return SOVEREIGN_MODEL_PROFILES['qwen3.8-27b'];
  }
  if (low.includes('deepseek-v4')) return SOVEREIGN_MODEL_PROFILES['deepseek-v4.1-flash'];
  if (low.includes('kimi-k3')) return SOVEREIGN_MODEL_PROFILES['kimi-k3.1-pro'];
  if (low.includes('muse-glimmer') || low.includes('muse_glimmer') || low.includes('glimmer-1.5')) {
    return SOVEREIGN_MODEL_PROFILES['muse-glimmer-1.5-30b'];
  }
  if (low.includes('nemochonk') || low.includes('mistral-5') || low.includes('mistral5')) {
    return low.includes('nano') || low.includes('95b')
      ? SOVEREIGN_MODEL_PROFILES['nemochonk-nano']
      : SOVEREIGN_MODEL_PROFILES['nemochonk-flash'];
  }
  if (low.includes('ergo')) return SOVEREIGN_MODEL_PROFILES['ergo'];
  if (low.includes('qwen3.6')) return SOVEREIGN_MODEL_PROFILES['qwen3.6-35b-a3b'];
  return {
    id: resolved,
    family: low.includes('qwen') ? 'qwen_dense' : 'generic',
    defaultAdapter: null,
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu:
      low.includes('30b') || low.includes('27b') || low.includes('32b') || low.includes('31b') || low.includes('14b') || low.includes('8b')
        ? '1xb200'
        : '4xh100',
    defaultTemperature: 0.15,
    supportsReasoningEffort: false,
  };
}

/**
 * Derive a clean default adapter slug when `--adapter` was not explicitly supplied
 * (e.g. `BAAI/AREX-2` -> `arex2_27b_bf_ops_v1`, `Inkling-2-Mini` -> `inkling2_26b_bf_ops_v1`).
 */
export function defaultForgeAdapterName(modelId) {
  const resolved = resolveHfModelId(modelId).toLowerCase();
  if (resolved.includes('inkling')) return 'inkling2_26b_bf_ops_v1';
  if (resolved.includes('muse-glimmer') || resolved.includes('glimmer-1.5')) return 'muse_glimmer_30b_bf_ops_v2';
  if (resolved.includes('ripple')) {
    return resolved.includes('base') ? 'ripple65b_bf_ops_v1' : 'ripple65b_instruct_bf_ops_v1';
  }
  if (resolved.includes('arex-2') || resolved.includes('arex2')) return 'arex2_27b_bf_ops_v1';
  if (resolved.includes('qwen4')) return 'qwen4_35b_bf_ops_v1';
  if (resolved.includes('qwen3.8-27b')) return 'qwen38_27b_bf_ops_v1';
  if (resolved.includes('nemochonk-nano') || resolved.includes('95b-a7b')) return 'nemochonk_nano_95b_bf_ops_v1';
  if (resolved.includes('nemochonk')) return 'nemochonk_flash_422b_bf_ops_v1';
  if (resolved.includes('deepseek-v4.1-flash-1214')) return 'ds1214_agent_sft_v1';
  if (resolved.includes('deepseek-v4')) return 'deepseek_v41_bf_ops_v1';
  const slug = resolved
    .split('/')
    .pop()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 22);
  return `${slug || 'sovereign'}_bf_ops_v1`;
}

/**
 * Select the right default single-GPU vs 4-GPU Modal preset for serving `modelId`.
 */
export function defaultGpuForModel(modelId) {
  const m = String(resolveHfModelId(modelId) || '').toLowerCase();
  // Variant-specific overrides MUST be tested before the profile default, because every Ergo
  // repo maps to the single `ergo` profile whose `defaultServeGpu` is sized for MXFP4. Returning
  // that for the 1.17 TB mxfp8 / 2.22 TB bf16 repos would guarantee an immediate OOM.
  if (m.includes('ergo-bf16') || m.includes('ergo-mxfp8')) return '8xb200';
  if (m.includes('ripple') && m.includes('nvfp4')) return '1xb200';
  const spec = getModelSpec(modelId);
  if (spec.defaultServeGpu) return spec.defaultServeGpu;
  // Ergo MXFP4 (626 GB) fits a 4xB200 node (720 GiB); the mxfp8 (1.17 TB) and bf16 (2.22 TB)
  // variants need 8xB200 or are unservable. Kimi-K3 ~3T needs the full 8-GPU cluster.
  // NOTE: `m` is the lowercased RESOLVED repo id (`amazon-fmr/ergo-mxfp8`), so match on the
  // suffix only after lowercasing — an earlier version tested the alias and silently routed
  // every Ergo variant to 4xB200, which would OOM instantly on the 1.17 TB / 2.22 TB repos.
  if (m.includes('ergo-bf16') || m.includes('ergo-mxfp8')) return '8xb200';
  if (m.includes('ergo')) return '4xb200';
  if (m.includes('kimi-k3')) return '8xb200';
  if (
    m.includes('inkling-2-mini') ||
    m.includes('varloop') ||
    m.includes('arex') ||
    m.includes('qwen3.6-35b') ||
    m.includes('27b') ||
    m.includes('32b') ||
    m.includes('31b')
  ) {
    return '1xb200';
  }
  return '4xh100';
}

/**
 * Compute the optimal default `--max-model-len` for a `(modelId, gpuPreset)` pair.
 */
export function defaultMaxModelLenForConfig(modelId, gpuPreset) {
  const resolved = resolveHfModelId(modelId).toLowerCase();
  const g = String(gpuPreset || '').toLowerCase();
  if (resolved.includes('inkling') || resolved.includes('varloop')) {
    if (g.includes('b300')) return 1048576;
    if (g.includes('b200') || g.includes('h200')) return 262144;
    if (g.includes('6000') || g.includes('h100') || g.includes('80gb')) return 131072;
    return 65536;
  }
  if (resolved.includes('ripple') || resolved.includes('ricursive')) {
    // Ripple-65B KV physics: 64 SWA layers (1024w fixed ring buffer) + 16 Global NoPE layers (8 KV heads × 128d BF16
    // = 64 KiB/token total!).
    //   - 2xB300 (535 GiB) / 4xB200 (712 GiB) / 4xB300: 2,097,152 (2M) full native context (~128 GiB KV)
    //   - 1xB300 (267.7 GiB, ~121 GiB weights -> ~122 GiB usable KV) / 2xB200 (356 GiB): 1,048,576 (1M) native BF16 context (~64 GiB KV)!
    //   - Note: `ripple-65b` Base (`ricursiveAI/Ripple-65B-Base-Preview`) was pretrained at 8k, so keep its default modest
    //     unless overridden with `--ctx`, whereas `Ripple-65B-Preview` Instruct was midtrained/SFT'd up to 2M!
    const isBase = resolved.includes('base');
    if (!isBase) {
      if (g.includes('2xb300') || g.includes('4xb300') || g.includes('8xb300') || g.includes('4xb200') || g.includes('8xb200')) {
        return 2097152;
      }
      if (g.includes('b300') || g.includes('2xb200') || g.includes('2xh200') || g.includes('4xh200')) {
        return 1048576;
      }
      if (resolved.includes('nvfp4') && g.includes('b200')) {
        return 1048576;
      }
    } else if (g.includes('b300') || g.includes('2xb200') || g.includes('4xb200') || g.includes('2xh200') || g.includes('4xh200')) {
      return 131072;
    }
    if (g.includes('b200')) return 65536;
    return 32768;
  }
  // `BAAI/AREX-2` & `Qwen/Qwen3.8-27B` (~54.4 GiB BF16 weights + compact 3:1 Gated DeltaNet KV):
  //   - 1xB300 (288 GiB) / 1xB200 (180 GiB) / 1xH200 (141 GiB): 131,072 native BF16 context with huge headroom
  //   - RTX-PRO-6000 (96 GiB): ~41 GiB KV headroom -> 65,536 native BF16 context
  //   - 1xH100 / A100-80GB (80 GiB): ~25 GiB KV headroom -> 32,768..65,536 context
  if (resolved.includes('arex') || resolved.includes('qwen3.8') || resolved.includes('27b')) {
    if (g.includes('b300') || g.includes('b200') || g.includes('h200')) return 131072;
    if (g.includes('6000')) return 65536;
    if (g.includes('h100') || g.includes('80gb')) return 32768;
    return 32768;
  }
  if (resolved.includes('muse-glimmer') || resolved.includes('glimmer-1.5')) {
    // Muse-Glimmer-1.5-30B KV physics: 39 × SWA-2048 + 13 Global NoPE (2 KV heads × 128d BF16 = 13 KiB/tok!).
    // 59.6 GB BF16 + 5.5 GB DFlash2 drafter leaves >100 GiB HBM3e on 1xB200 (262k-1M ctx) and >200 GiB on 1xB300 (1M ctx).
    if (g.includes('b300')) return 1048576;
    if (g.includes('b200') || g.includes('h200')) return 262144;
    if (g.includes('6000') || g.includes('h100')) return 131072;
    return 65536;
  }
  if (resolved.includes('qwen4') || resolved.includes('qwen3.8-flash')) {
    // Qwen4-35B-A3B KV physics: 30 × Gated DeltaNet fixed recurrent state + 10 × QSA (2 KV heads × 256d NVFP4 KV cache
    // + FP8 indexer) + 41 GB host-offloaded PLE N-gram table -> 72.7 GB BF16 on GPU (~107 GiB free on 1xB200, ~215 GiB on 1xB300).
    if (g.includes('b300')) return 1048576;
    if (g.includes('b200') || g.includes('h200')) return 262144;
    if (g.includes('6000') || g.includes('h100')) return 131072;
    return 65536;
  }
  if (resolved.includes('nemochonk') || resolved.includes('mistral-5')) {
    const isNano = resolved.includes('nano') || resolved.includes('95b');
    if (isNano) {
      if (g.includes('b300') || g.includes('b200')) return 262144;
      if (g.includes('h200') || g.includes('6000')) return 131072;
      return 65536;
    }
    if (g.includes('4xb300') || g.includes('4xb200') || g.includes('8xb200')) return 262144;
    if (g.includes('2xb300') || g.includes('2xb200') || g.includes('4xh200')) return 131072;
    return 65536;
  }
  if (resolved.includes('deepseek-v4') && (g.includes('b300') || g.includes('b200'))) return 131072;
  return 65536;
}

const FALLBACK_MAX_CONTEXT_CHARS = 550_000;
const FALLBACK_WINDOW_TOKENS = Math.round(FALLBACK_MAX_CONTEXT_CHARS / 3.6);

/**
 * Parse `BAFFLE_MAX_MODEL_LEN` / `BAFFLE_CONTEXT_LIMIT` / `DAVAI_CONTEXT_LIMIT` strings
 * (e.g. `"1000000"`, `"1_000_000"`, `"256k"`, `"1m"`, `"2m"`). Returns integer >= 4096 or `null`.
 */
export function parseMaxModelLen(raw) {
  if (raw === undefined || raw === null) return null;
  const s = String(raw)
    .trim()
    .replace(/^["']|["']$/g, '')
    .replace(/_/g, '');
  if (!s) return null;
  const km = s.match(/^(\d+(?:\.\d+)?)([km])?$/i);
  if (!km) return null;
  const mult = !km[2] ? 1 : km[2].toLowerCase() === 'm' ? 1048576 : 1024;
  const val = Math.round(Number(km[1]) * mult);
  if (!Number.isFinite(val) || val < 4096) return null;
  return Math.min(10_485_760, val);
}

/**
 * Default context window (in tokens) for cloud & local routes when `BAFFLE_MAX_MODEL_LEN` is unset.
 */
export function defaultContextWindowTokens(provider = '', modelId = '') {
  const prov = String(provider || '').trim().toLowerCase();
  const m = String(modelId || '').trim().toLowerCase();
  if (prov === 'gemini' || m.includes('gemini')) {
    if (m.includes('1.5-pro')) return 2_000_000;
    return 1_000_000;
  }
  if (m.includes('gpt-4.1')) return 1_000_000;
  if (m.includes('gpt-5')) return 400_000;
  if (prov === 'openai' || m.startsWith('gpt-4o') || /^o[134]\b/.test(m)) return 200_000;
  if (prov === 'anthropic' || m.includes('claude')) return 200_000;
  if (m.includes('grok-4')) return 256_000;
  if (prov === 'grok' || m.includes('grok')) return 131_072;
  if (
    m.includes('deepseek-v4') ||
    m.includes('kimi-k3') ||
    m.includes('ergo') ||
    m.includes('muse-glimmer') ||
    m.includes('qwen4') ||
    m.includes('nemochonk')
  ) {
    return 1_000_000;
  }
  return FALLBACK_WINDOW_TOKENS;
}

/**
 * Resolve the effective context window (in tokens) for a live session across Modal E2EE,
 * explicit `BAFFLE_MAX_MODEL_LEN` / `BAFFLE_CONTEXT_LIMIT` / `DAVAI_CONTEXT_LIMIT`, and provider defaults.
 */
export function resolveContextWindowTokens({ cfg = null, router = null, modalManager = null } = {}) {
  const mgr = modalManager || router?.modalManager || null;
  if (mgr?.isReady?.()) {
    return mgr.maxModelLen || cfg?.maxModelLen || 262144;
  }
  if (Number.isFinite(cfg?.maxModelLen) && cfg.maxModelLen >= 4096) {
    return Math.trunc(cfg.maxModelLen);
  }
  if (Number.isFinite(cfg?.maxContextChars) && cfg.maxContextChars > 0) {
    return Math.round(cfg.maxContextChars / 3.6);
  }
  const prov = router?.primary?.name || router?.name || cfg?.provider || '';
  const mdl = router?.primary?.model || router?.model || cfg?.model || '';
  return defaultContextWindowTokens(prov, mdl);
}

/**
 * Compute the character budget before auto-compaction triggers (~80% of the active context window).
 *
 * Uses a proportional 20% headroom across all window sizes (never capped at 36k on 1M–2M windows!)
 * and honors live provider token calibration (`charsPerToken`, ~2.6–2.9 on dense code/JSON vs ~3.6 on prose)
 * so 1M-context sessions compact cleanly around ~800k tokens instead of running uncompacted into 1,000,000.
 */
/**
 * Determine multimodal input capabilities (`images`, `video`, `nativeYouTubeUrl`) for a
 * `(provider, model)` route so TUI, Web GUI, and wire adapters enforce crisp capability gates.
 */
export function resolveModelModalities({ provider = '', model = '', modalManager = null } = {}) {
  const prov = String(provider || '').trim().toLowerCase();
  const effModel = String(
    (prov.startsWith('modal-e2ee') && modalManager?.model) ? modalManager.model : model || '',
  ).trim();
  const lowModel = effModel.toLowerCase();
  const spec = effModel ? getModelSpec(effModel) : null;

  if (prov === 'gemini' || /^gemini-/i.test(lowModel)) {
    return {
      images: true,
      video: true,
      nativeYouTubeUrl: true,
    };
  }

  if (spec?.supportsVideo || lowModel.includes('muse-glimmer') || lowModel.includes('glimmer-1.5')) {
    return {
      images: true,
      video: true,
      nativeYouTubeUrl: false, // Resolved locally to MP4 frames + screened captions before E2EE upload
    };
  }

  if (
    spec?.supportsImages ||
    prov === 'anthropic' ||
    prov === 'openai' ||
    prov === 'grok' ||
    (prov === 'openrouter' && !isSovereignOpenWeightModel(effModel)) ||
    /claude|gpt-4|gpt-5|o1|o3|o4|grok-(?:2-vision|3|4)|gemma-(?:3|4)|vl\b|vision|pixtral|llava/i.test(lowModel)
  ) {
    return {
      images: true,
      video: false,
      nativeYouTubeUrl: false,
    };
  }

  return {
    images: false,
    video: false,
    nativeYouTubeUrl: false,
  };
}

export function resolveMaxContextChars({
  cfg = null,
  router = null,
  modalManager = null,
  charsPerToken = null,
} = {}) {
  const mgr = modalManager || router?.modalManager || null;
  if (!mgr?.isReady?.() && Number.isFinite(cfg?.maxContextChars) && cfg.maxContextChars > 0) {
    return Math.trunc(cfg.maxContextChars);
  }
  const winToks = resolveContextWindowTokens({ cfg, router, modalManager: mgr });
  if (winToks === FALLBACK_WINDOW_TOKENS && !mgr?.isReady?.() && !cfg?.maxModelLen) {
    return FALLBACK_MAX_CONTEXT_CHARS;
  }
  if (winToks > 0) {
    const triggerTokens = Math.floor(winToks * 0.8);
    const effCpt =
      typeof charsPerToken === 'number' && Number.isFinite(charsPerToken) && charsPerToken >= 1.5 && charsPerToken <= 5.5
        ? charsPerToken
        : 3.2;
    return Math.max(48_000, Math.floor(triggerTokens * effCpt));
  }
  return FALLBACK_MAX_CONTEXT_CHARS;
}