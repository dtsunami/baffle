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
export { runForgeEval, formatForgeEvalCard, BENCHMARK_TASKS, FULL_BENCHMARK_TASKS } from './eval.js';
export {
  ForgeTrainController,
  parseForgeTrainArgs,
  formatForgeDryRunSummary,
  pushForgeControl,
  listForgeJobs,
  summarizeForgeTelemetry,
  makeForgeJobId,
} from './client.js';
export {
  SOVEREIGN_MODEL_PROFILES,
  MODAL_MODEL_ALIASES,
  resolveHfModelId,
  getModelSpec,
  defaultForgeAdapterName,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
} from '../baffle/model_specs.js';