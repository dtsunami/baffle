/**
 * `baffle forge` Public API & Ablation Matrix Specification (`src/forge/index.js`).
 */
export { scoreCompletion, VENDOR_TOOL_BLEED_RE } from './verifier.js';
export {
  buildForgeDataset,
  buildSeedPositiveExamples,
  synthesizeNegativeVariant,
  hashConversationMessages,
} from './dataset.js';
export {
  DISTILL_DATASET_PRESETS,
  SOVEREIGN_TEACHER_POOLS,
  extractSentinelTokens,
  inferRecordTags,
  isAlreadyStagedSeed,
  selectSeedsFromFileSync,
  perturbSeedPrompt,
  scoreDistillCandidate,
  rankDistillCandidates,
  parseForgeDistillArgs,
  formatForgeDistillDryRun,
  ForgeDistillController,
  validateDatasetRecord,
  validateForgeJsonlFile,
} from './distill.js';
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
  BENCH_PROMPTS,
  measureDecode,
  benchmarkModel,
  resolveBenchTargets,
  ModelBenchSweep,
  formatBenchReport,
  parseBenchArgs,
} from './modelbench.js';
export {
  probeHfRepo,
  collectPathclearTargets,
  runForgePathclear,
  formatPathclearReport,
  parsePathclearArgs,
  forgePathclearCli,
} from './pathclear.js';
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