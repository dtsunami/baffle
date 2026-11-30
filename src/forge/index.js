/**
 * `baffle forge` Public API & Ablation Matrix Specification (`src/forge/index.js`).
 */
export { scoreCompletion, VENDOR_TOOL_BLEED_RE } from './verifier.js';
export {
  buildForgeDataset,
  buildSeedPositiveExamples,
  synthesizeNegativeVariant,
} from './dataset.js';
export {
  HARNESS_SPECS,
  discoverHarnessSessionRoots,
  parseAnyHarnessTranscript,
  inspectMultiHarnessTurn,
  translateOpsFenceDialect,
  packMultiHarnessSyncArchive,
  unpackMultiHarnessSyncArchive,
} from './multi_harvest.js';
export { runForgeEval, BENCHMARK_TASKS } from './eval.js';
export {
  ForgeTrainController,
  pushForgeControl,
  listForgeJobs,
  summarizeForgeTelemetry,
  makeForgeJobId,
} from './client.js';

export const SOVEREIGN_MODEL_PROFILES = {
  'inkling-2-mini': {
    id: 'thinkingmachines/Inkling-2-Mini',
    gguf: 'ggml-org/Inkling-2-Mini-GGUF:IQ4_NL',
    license: 'Apache-2.0',
    architecture: 'Looped MoE (24 stored layers = 6 prelude + 12×3 latent loop + 6 final = 48 work layers)',
    totalParams: '26.4B (8 of 128 experts)',
    activeParams: '3.4B (1 pass) / 5.4B (default 3 passes)',
    diskFootprint: '~20 GB single checkpoint (NVFP4 layers 1-20 + MXFP8 layers 21-24)',
    kvCache: '48 caches up to 1M ctx (8 full-attention + 40 × 1,024-token SWA)',
    recommendedGpu: 'rtx-pro-6000 ($3.03/hr 96GB Blackwell) or 1xb200 (or 16GB+ local GPU + DDR5 MoE offload)',
    strengths: 'DeepSWE 48.2%, SWE-bench Pro Hard 77.9%, BrowseComp 79.0%, <50% thinking token burn at 3 loops',
    watchouts:
      'Less eager to emit tool actions out-of-the-box (AutomationBench 41.8%) & GGUF loop quantization sensitive; run native weights in vLLM/SGLang or pair as Architect w/ Qwen3.8-27B / LoRA-Without-Regret adapter.',
  },
  'inkling-2-varloop': {
    id: 'thinkingmachines/TML-d24-varloop-research',
    license: 'Apache-2.0',
    architecture: 'Variable-pass Looped MoE (1..5 passes configurable at launch)',
    totalParams: '26.4B',
    activeParams: '3.4B (1L) · 4.4B (2L) · 5.4B (3L) · 6.4B (4L) · 7.4B (5L)',
    recommendedGpu: '1xb200 or 1xh100',
  },
  'qwen3.8-27b': {
    id: 'Qwen/Qwen3.8-27B',
    license: 'Apache-2.0',
    architecture: '27B Dense Transformer',
    totalParams: '27.0B',
    activeParams: '27.0B per token',
    recommendedGpu: '1xb200 or 1xh100',
    strengths: 'Eager tool execution & strict multi-constraint instruction following (AutomationBench 48.2%)',
  },
  'deepseek-v4.1-flash': {
    id: 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
    architecture: '475 GiB MXFP4 MoE + MXFP8 MLA + 128-tok SWA upper layers',
    recommendedGpu: '4xb200 (native HBM3e) or 4xh100 (non-MoE UVA offload)',
    strengths: 'Frontier escalation tier (132.5 tok/s on 4xB200)',
  },
};