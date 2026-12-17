/**
 * `baffle forge` Public API & Ablation Matrix Specification (`src/forge/index.js`).
 */
export {
  scoreCompletion,
  extractPriorReadContext,
  hasOperatorNextStepsBlock,
  verifyTxCodePayload,
  VENDOR_TOOL_BLEED_RE,
  MAX_CODE_MODE_UNSLICED_READS,
  MAX_STATIC_UNSLICED_READS,
  MAX_CODE_MODE_READ_BYTES,
  MAX_STATIC_READ_BYTES,
} from './verifier.js';
export {
  buildDavaiForgeSystemPrompt,
  buildOperatorNextStepsFlows,
  buildCodeModeFlows,
  synthesizeCodeModeNegative,
  CODE_MODE_FAILURE_MODES,
} from './flows.js';
export {
  buildForgeDataset,
  buildSeedPositiveExamples,
  canonicalizeMultilinePayloads,
  synthesizeNegativeVariant,
  hashConversationMessages,
  DPO_FAILURE_MODE_WEIGHTS,
  computeDpoPairWeight,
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
export {
  runForgeEval,
  formatForgeEvalCard,
  formatForgeEvalSweepTable,
  resolveEvalSweepTargets,
  RIPPLE65B_LINEAGE_SWEEP,
  BENCHMARK_TASKS,
  FULL_BENCHMARK_TASKS,
  CODE_MODE_BENCHMARK_TASKS,
  CONTEXT_DISCIPLINE_BENCHMARK_TASKS,
  EXTENDED_BENCHMARK_TASKS,
} from './eval.js';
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
  computeOneMillionContextReadiness,
  formatOneMillionReadinessReport,
  parseForgeDflashArgs,
  formatForgeDflashDryRun,
  ForgeDflashController,
} from './dflash.js';
export {
  buildRolloutTasks,
  evaluateRolloutCandidate,
  selectBestRolloutForTask,
  sanitizeReplayAssistantTurn,
  blendOnPolicyWithReplay,
  parseForgeRolloutArgs,
  formatForgeRolloutDryRun,
  ForgeRolloutController,
} from './rollout.js';
export {
  ForgeTrainController,
  parseForgeTrainArgs,
  formatForgeDryRunSummary,
  pushForgeControl,
  listForgeJobs,
  summarizeForgeTelemetry,
  makeForgeJobId,
} from './client.js';
export { transpileDsmlToBfOps } from '../harness/parser.js';
export {
  SOVEREIGN_MODEL_PROFILES,
  MODAL_MODEL_ALIASES,
  resolveHfModelId,
  getModelSpec,
  defaultForgeAdapterName,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
} from '../baffle/model_specs.js';