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
  buildWalkingJournalFlows,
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
  splitLeakedGeminiThought,
  parseAnyHarnessTranscript,
  inspectMultiHarnessTurn,
  translateOpsFenceDialect,
  packMultiHarnessSyncArchive,
  unpackMultiHarnessSyncArchive,
  archiveLocalSiblingSessionsToBaffle,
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
  FRONTIER_BENCHMARK_TASKS,
  ALL_BENCHMARK_TASKS,
} from './eval.js';
export {
  buildCalibratedPlanReasoning,
  compressStaticTrajectoryToTx,
  buildDs1214Stage1SftCorpus,
  auditDs1214SftCorpusPc3,
} from './agentic_synth_data.js';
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
  sanitizeReasoningContent,
  sanitizeReplayAssistantTurn,
  blendOnPolicyWithReplay,
  parseForgeRolloutArgs,
  formatForgeRolloutDryRun,
  ForgeRolloutController,
} from './rollout.js';
export {
  discoverMoonshinerSeedsRoot,
  isSyntheticToolContractSeed,
  parseUnifiedDiffSummary,
  loadCandidateWorkspaceFiles,
  classifyMoonshinerSeed,
  interleaveByCategory,
  harvestMoonshinerTasks,
  toStagedDistillSeed,
  runLocalMoonshinerVerification,
} from './moonshiner_harvest.js';
export {
  SYNTHETIC_CORRECTION_TAG,
  SHARED_COT_DPO_FAILURE_MODE,
  assessSyntheticCorrectionEligibility,
  computeCorrectionDelta,
  validateSyntheticCorrectionDelta,
  buildSyntheticCorrectionPrompt,
  attemptMinimalSyntheticCorrection,
  harvestSyntheticCorrectionForTask,
} from './synthetic_corrections.js';
export {
  ForgeTrainController,
  parseForgeTrainArgs,
  formatForgeDryRunSummary,
  pushForgeControl,
  listForgeJobs,
  summarizeForgeTelemetry,
  makeForgeJobId,
} from './client.js';
export { transpileDsmlToBfOps, transpileNativeToolCallsToBfOps } from '../harness/parser.js';
export {
  UT_GPU_HOURLY_USD,
  UT_BENCH_POOLS,
  UT_BENCH_HELP_TEXT,
  normalizeUtExperimentTag,
  buildUtTaskGrounding,
  parseUtBenchYaml,
  serializeUtBenchConfigYaml,
  parseUtBenchArgs,
  ensureUtManifestsExported,
  HarborRpcBridge,
  evaluateSingleUtTask,
  summarizeUtModelRun,
  formatUtLeaderboard,
  formatUtSelfTestReport,
  UtBenchController,
} from './ultraterminal.js';
export {
  CHAT_TEMPLATE_CATALOG,
  GUIDED_TEMPLATE_SCENARIOS,
  loadBaffleDeepseekV41Jinja,
  loadBaffleNemochonkV15Jinja,
  loadBaffleMuseGlimmerJinja,
  loadBaffleErgoJinja,
  loadBaffleInkling2Jinja,
  loadBaffleGemma4Jinja,
  resolveTemplateIdForModel,
  getTemplateEntry,
  renderChatTemplatePreview,
  formatChatTemplateTerminalGuide,
  exportHuggingFaceTemplateBundle,
} from './template_renderer.js';
export {
  computeForestBudgetFromTelemetry,
  buildKvForestTrunks,
  buildLeafDiversificationSchedule,
  parseStructuredPlanHeader,
  shouldPruneLeafAtPlanCheckpoint,
  verifyAndClusterBoostCandidates,
  formatBoostOptionsCard,
  buildBoostSynthArbiterPrompt,
  runBoostedTurn,
} from '../harness/boost.js';
export {
  SOVEREIGN_MODEL_PROFILES,
  MODAL_MODEL_ALIASES,
  resolveHfModelId,
  getModelSpec,
  defaultForgeAdapterName,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
} from '../baffle/model_specs.js';
export {
  MAX_SCENARIO_BLOB_BYTES,
  buildUnifiedDiff,
  isVerificationShellCommand,
  SessionScenarioRecorder,
  materializeScenarioWorkspace,
} from '../session/scenario_recorder.js';
export {
  buildScenarioPostStateVerifier,
  extractRolloutsAndSftFromRecordedEpisode,
  reconstructLegacyTranscriptScenarios,
  harvestSessionScenarios,
  replayHarvestedEpisodeToDisk,
} from './session_harvest.js';
export {
  SPECULATOR_SLOTS,
  CompletionSpeculator,
  detectTerminalSignals,
  featurizeCompletionState,
  buildDefaultSpeculatorWeights,
  trainCompletionSpeculator,
  harvestCompletionSpeculatorDataset,
} from './completion_speculator.js';
export {
  DEFAULT_MAX_AUTO_CONTINUES,
  STRICT_SPECULATOR_THRESHOLD,
  createCompletionGateStats,
  bumpCompletionGateStat,
  buildAutoContinuePrompt,
  evaluateTurnCompletionGate,
} from '../harness/completion_gate.js';