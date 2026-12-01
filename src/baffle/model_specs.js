/**
 * Declarative Sovereign Model Registry & Hardware Sizing Rules (`src/baffle/model_specs.js`).
 *
 * Single source of truth across `modal_ephemeral.js`, `src/forge/index.js`, `src/forge/client.js`,
 * `bin/baffle.js`, and REPL `/model` + `/forge` + `/modal` commands.
 */

export const DEFAULT_INKLING_ADAPTER = 'inkling2_26b_bf_ops_v2';

export const MODAL_MODEL_ALIASES = {
  'inkling-2-mini': 'thinkingmachines/Inkling-2-Mini',
  'inkling2-mini': 'thinkingmachines/Inkling-2-Mini',
  'inkling-2-varloop': 'thinkingmachines/TML-d24-varloop-research',
  'inkling-2-small': 'thinkingmachines/Inkling-2-Small',
  'arex-2': 'BAAI/AREX-2',
  'arex2': 'BAAI/AREX-2',
  'arex-2-27b': 'BAAI/AREX-2',
  'baai/arex-2': 'BAAI/AREX-2',
  'qwen3.8-27b': 'Qwen/Qwen3.8-27B',
  'qwen3-32b': 'Qwen/Qwen3-32B',
  'gemma-4-31b': 'google/gemma-4-31b-it',
  'deepseek-v4.1-flash-1017': 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
  'deepseek-v4.1-flash': 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
  'deepseek-r1': 'deepseek-ai/DeepSeek-R1',
  'deepseek-v3': 'deepseek-ai/DeepSeek-V3',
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
  'deepseek-v4.1-flash': {
    id: 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
    family: 'deepseek_frontier',
    architecture: '475 GiB MXFP4 MoE + MXFP8 MLA + 128-tok SWA upper layers',
    recommendedGpu: '4xb200 (native HBM3e) or 4xh100 (non-MoE UVA offload)',
    defaultTrainGpu: 'B200',
    defaultServeGpu: '4xh100',
    defaultTemperature: 0.2,
    supportsReasoningEffort: false,
    strengths: 'Frontier escalation tier (132.5 tok/s on 4xB200)',
  },
};

export function resolveHfModelId(raw = 'deepseek-v4.1-flash-1017') {
  const s = String(raw || 'deepseek-v4.1-flash-1017').trim();
  return MODAL_MODEL_ALIASES[s.toLowerCase()] || s;
}

export function getModelSpec(modelId) {
  const resolved = resolveHfModelId(modelId);
  const low = resolved.toLowerCase();
  for (const prof of Object.values(SOVEREIGN_MODEL_PROFILES)) {
    if (prof.id.toLowerCase() === low) return prof;
  }
  if (low.includes('varloop')) return SOVEREIGN_MODEL_PROFILES['inkling-2-varloop'];
  if (low.includes('inkling')) return SOVEREIGN_MODEL_PROFILES['inkling-2-mini'];
  if (low.includes('arex')) return SOVEREIGN_MODEL_PROFILES['arex-2'];
  if (low.includes('qwen3.8') || low.includes('qwen3.5') || low.includes('qwen3-next')) {
    return SOVEREIGN_MODEL_PROFILES['qwen3.8-27b'];
  }
  if (low.includes('deepseek-v4')) return SOVEREIGN_MODEL_PROFILES['deepseek-v4.1-flash'];
  return {
    id: resolved,
    family: low.includes('qwen') ? 'qwen_dense' : 'generic',
    defaultAdapter: null,
    defaultTrainGpu: 'RTX-PRO-6000',
    defaultServeGpu:
      low.includes('27b') || low.includes('32b') || low.includes('31b') || low.includes('14b') || low.includes('8b')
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
  if (resolved.includes('arex-2') || resolved.includes('arex2')) return 'arex2_27b_bf_ops_v1';
  if (resolved.includes('qwen3.8-27b')) return 'qwen38_27b_bf_ops_v1';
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
  const spec = getModelSpec(modelId);
  if (spec.defaultServeGpu) return spec.defaultServeGpu;
  const m = String(modelId || '').toLowerCase();
  if (
    m.includes('inkling-2-mini') ||
    m.includes('varloop') ||
    m.includes('arex') ||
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
    if (g.includes('b200') || g.includes('h200')) return 262144;
    if (g.includes('6000') || g.includes('h100') || g.includes('80gb')) return 131072;
    return 65536;
  }
  // `BAAI/AREX-2` & `Qwen/Qwen3.8-27B` (~54.4 GiB BF16 weights + compact 3:1 Gated DeltaNet KV):
  //   - 1xB200 (180 GiB) / 1xH200 (141 GiB): 131,072 native BF16 context with huge headroom
  //   - RTX-PRO-6000 (96 GiB): ~41 GiB KV headroom -> 65,536 native BF16 context
  //   - 1xH100 / A100-80GB (80 GiB): ~25 GiB KV headroom -> 32,768..65,536 context
  if (resolved.includes('arex') || resolved.includes('qwen3.8') || resolved.includes('27b')) {
    if (g.includes('b200') || g.includes('h200')) return 131072;
    if (g.includes('6000')) return 65536;
    if (g.includes('h100') || g.includes('80gb')) return 32768;
    return 32768;
  }
  if (resolved.includes('deepseek-v4') && g.includes('b200')) return 131072;
  return 65536;
}