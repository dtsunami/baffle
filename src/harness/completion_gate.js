/**
 * Harness Solution B — Turn Completion Gate, Auto Re-Prompt & Counter Telemetry
 * (`src/harness/completion_gate.js`).
 *
 * Pairs deterministic terminal-closure verification (`Solution B`) with `CompletionSpeculator`
 * (`Solution A` 6-slot discrete-diffusion completion denoiser):
 *
 *   1. Valid terminal turn endings (NO auto re-prompt when disk is clean & error-free):
 *        - Emitted a valid `bf_ops` / `da_ops` block (`hasOpsBlock`) -> tool loop continues naturally.
 *        - Explicit completion marker (`"work is complete"`, `"all N tests pass"`, `"verified via..."`)
 *          once mutations are verified and errors resolved.
 *        - Engineer deliverable artifacts (`### Next Steps` fenced `powershell`/`bash` runargs block, or
 *          fenced code/diff artifact on generation/Q&A prompts).
 *        - Legitimate destructive/git-commit operator confirmation question (`endsWith('?')`).
 *        - Clean read-only / conversational conclusion when 0 unverified mutations and 0 unresolved errors exist.
 *
 *   2. Auto Re-Prompt (`[AUTO_CONTINUE]`) triggers (bounded by `maxAutoContinues`, default `2` per episode):
 *        - `stall_intent` / `empty_turn` / `unfenced_ops`: existing `detectPrematureStall` hits.
 *        - `unverified_mutation`: files were mutated (`write`/`replace`/`delete`/`move`/`tx`) without a
 *          subsequent verification run AND the prose lacks explicit `"work is complete"` + engineer artifacts.
 *        - `unresolved_op_error`: the preceding `bf_ops` batch or `shell` command failed (`exit != 0` or `FAILED`)
 *          and the model stopped in prose without resolving it or asking a concrete blocker question.
 *        - `deferred_work_handoff`: the model stopped halfway offering an unexecuted read-only/test checklist
 *          (`"Would you like me to run the tests?"`, `"Remaining steps: ..."`).
 *        - `speculator_incomplete`: `CompletionSpeculator` (6-slot parallel denoiser) predicts `VERDICT = CONTINUE`
 *          (`pContinue >= strictSpeculatorThreshold`) on an active action task lacking terminal markers.
 *
 *   3. Counter Stats & Scenario Capture:
 *        - Updates structured counters (`speculatorChecks`, `autoContinues`, `prematureStopsCaught`,
 *          `speculatorContinueHits`, `autoContinueReasons`) on `agent.stats`.
 *        - Feeds `SessionScenarioRecorder.recordAutoContinue(...)` so every live catch becomes a paired
 *          `(rejectedStopText -> recoveredOpsText)` training trajectory in `scenarios/auto_continues.jsonl`.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  CompletionSpeculator,
  detectTerminalSignals,
  ACTION_PROMPT_RE,
} from '../forge/completion_speculator.js';

export const DEFAULT_MAX_AUTO_CONTINUES = 2;
export const STRICT_SPECULATOR_THRESHOLD = 0.62;

export function createCompletionGateStats() {
  return {
    speculatorChecks: 0,
    autoContinues: 0,
    prematureStopsCaught: 0,
    speculatorContinueHits: 0,
    autoContinueReasons: {},
  };
}

export function bumpCompletionGateStat(statsObj, reason, { fromSpeculator = false } = {}) {
  if (!statsObj || typeof statsObj !== 'object') return;
  statsObj.autoContinues = (statsObj.autoContinues || 0) + 1;
  statsObj.prematureStopsCaught = (statsObj.prematureStopsCaught || 0) + 1;
  if (fromSpeculator) {
    statsObj.speculatorContinueHits = (statsObj.speculatorContinueHits || 0) + 1;
  }
  if (!statsObj.autoContinueReasons || typeof statsObj.autoContinueReasons !== 'object') {
    statsObj.autoContinueReasons = {};
  }
  const key = String(reason || 'unknown');
  statsObj.autoContinueReasons[key] = (statsObj.autoContinueReasons[key] || 0) + 1;
}

let cachedDefaultSpeculator = null;
let cachedDefaultWeightsMtime = -1;

export function getDefaultCompletionSpeculator(baffleHome = path.join(os.homedir(), '.baffle')) {
  const weightsPath = path.join(baffleHome, 'forge_data', 'completion_speculator_weights.json');
  try {
    if (fs.existsSync(weightsPath)) {
      const mt = fs.statSync(weightsPath).mtimeMs;
      if (!cachedDefaultSpeculator || mt !== cachedDefaultWeightsMtime) {
        cachedDefaultSpeculator = CompletionSpeculator.loadFromDisk(weightsPath);
        cachedDefaultWeightsMtime = mt;
      }
      return cachedDefaultSpeculator;
    }
  } catch {
    /* ignore stat error */
  }
  if (!cachedDefaultSpeculator) {
    cachedDefaultSpeculator = CompletionSpeculator.loadFromDisk(weightsPath);
  }
  return cachedDefaultSpeculator;
}

/**
 * Build a targeted `[AUTO_CONTINUE]` re-prompt tailored to the exact missing completion condition.
 */
export function buildAutoContinuePrompt({
  reason,
  speculation,
  dirtyFiles = [],
  requireSandboxAction = false,
} = {}) {
  const filesNote =
    Array.isArray(dirtyFiles) && dirtyFiles.length > 0
      ? ` (${dirtyFiles.slice(0, 4).join(', ')}${dirtyFiles.length > 4 ? ', …' : ''})`
      : '';
  const pTag =
    speculation && typeof speculation.pContinue === 'number'
      ? ` [speculator P(continue)=${(speculation.pContinue * 100).toFixed(0)}%]`
      : '';

  switch (reason) {
    case 'unverified_mutation':
      return (
        `[AUTO_CONTINUE]${pTag} You modified workspace file(s)${filesNote} and stopped without verifying them or closing with terminal artifacts. ` +
        `Emit ONE \`\`\`bf_ops block now to verify your changes (run the relevant test/check or inspect the result), ` +
        `or if verification is genuinely finished, state plainly that work is complete (with a \`Next Steps\` block for engineering edits).`
      );
    case 'unresolved_op_error':
      return (
        `[AUTO_CONTINUE]${pTag} Your previous operation/command reported an unresolved failure and the turn ended without a fix. ` +
        `Emit ONE \`\`\`bf_ops block now to diagnose and resolve the failure, or state the exact external blocker if human action is required.`
      );
    case 'deferred_work_handoff':
      return (
        `[AUTO_CONTINUE]${pTag} Your turn stopped halfway by offering follow-up checks/edits instead of executing them. ` +
        `Do not ask permission for safe checks or stop mid-task — emit ONE \`\`\`bf_ops block now to finish the work, ` +
        `then conclude with explicit completion / engineer artifacts.`
      );
    case 'no bf_ops executed in sandbox yet':
    case 'unexecuted_action_request':
      return (
        `[AUTO_CONTINUE]${pTag} No \`\`\`bf_ops actions have been executed in the workspace yet for this task. ` +
        `Emit ONE valid \`\`\`bf_ops block now to inspect/modify the workspace, or state your final answer plainly if zero workspace inspection is needed.`
      );
    default:
      return (
        `[AUTO_CONTINUE]${pTag} Your turn ended without a \`\`\`bf_ops block, engineer artifact, or work-complete closure (${reason}). ` +
        `Emit ONE valid \`\`\`bf_ops block now to continue${requireSandboxAction ? ' in the container workspace' : ''}, ` +
        `or state your final conclusion plainly ("Work is complete." + \`Next Steps\` if applicable) only if all requested work is 100% finished.`
      );
  }
}

/**
 * Evaluate both Harness Solution B (terminal signal contract) and Model Solution A (`CompletionSpeculator`)
 * on a 0-op assistant turn.
 *
 * @param {{
 *   userGoal?: string,
 *   assistantText: string,
 *   thinkingText?: string,
 *   stallReason?: string|null,
 *   stepTurns?: number,
 *   mutatedFileCount?: number,
 *   dirtyFiles?: string[],
 *   dirtySinceVerify?: boolean,
 *   verifiedByShell?: boolean,
 *   unresolvedError?: boolean,
 *   lastShellFailed?: boolean,
 *   readOnlyTurns?: number,
 *   shellRunCount?: number,
 *   forcedSynthesisSent?: boolean,
 *   autoContinuesUsed?: number,
 *   maxAutoContinues?: number,
 *   requireInitialOps?: boolean,
 *   promptAsksVerification?: boolean,
 *   speculator?: CompletionSpeculator|null,
 * }} input
 */
export function evaluateTurnCompletionGate(input = {}) {
  const assistantText = String(input.assistantText || '');
  const userGoal = String(input.userGoal || '');
  const signals = detectTerminalSignals(assistantText);
  const speculator = input.speculator || getDefaultCompletionSpeculator(input.baffleHome);

  const specResult = speculator.speculate({
    userGoal,
    assistantText,
    thinkingText: input.thinkingText || '',
    signals,
    stepTurns: input.stepTurns || 0,
    mutatedFileCount: input.mutatedFileCount || 0,
    dirtySinceVerify: Boolean(input.dirtySinceVerify),
    verifiedByShell: Boolean(input.verifiedByShell),
    unresolvedError: Boolean(input.unresolvedError),
    lastShellFailed: Boolean(input.lastShellFailed),
    readOnlyTurns: input.readOnlyTurns || 0,
    shellRunCount: input.shellRunCount || 0,
  });

  const maxAuto = Number.isInteger(input.maxAutoContinues)
    ? input.maxAutoContinues
    : DEFAULT_MAX_AUTO_CONTINUES;
  const used = Math.max(0, Number(input.autoContinuesUsed || 0));

  // Never auto-continue if we already forced convergence synthesis (`[CONVERGENCE_REQUIRED]`),
  // hit the per-episode auto-continue cap, or if the model legitimately asked confirmation before
  // an unrequested destructive / git-commit action.
  if (input.forcedSynthesisSent || used >= maxAuto || signals.hasDestructiveConfirmationAsk) {
    return {
      shouldContinue: false,
      reason: null,
      fromSpeculator: false,
      signals,
      speculation: specResult,
      repromptText: '',
    };
  }

  // 1. Existing stall detector (`empty turn`, `unfenced bf_ops attempt`, `announced intent without ops`, `pong`)
  if (input.stallReason) {
    return {
      shouldContinue: true,
      reason: input.stallReason,
      fromSpeculator: false,
      signals,
      speculation: specResult,
      repromptText: buildAutoContinuePrompt({
        reason: input.stallReason,
        speculation: specResult,
        dirtyFiles: input.dirtyFiles,
        requireSandboxAction: Boolean(input.requireInitialOps),
      }),
    };
  }

  // 2. Sandbox tasks requiring at least 1 op on Turn 0 (e.g. UltraTerminal benchmark containers)
  if (input.requireInitialOps && (input.stepTurns || 0) === 0) {
    return {
      shouldContinue: true,
      reason: 'no bf_ops executed in sandbox yet',
      fromSpeculator: false,
      signals,
      speculation: specResult,
      repromptText: buildAutoContinuePrompt({
        reason: 'no bf_ops executed in sandbox yet',
        speculation: specResult,
        requireSandboxAction: true,
      }),
    };
  }

  // 3. Deferred work handoff / lazy permission question ("Want me to run the tests?", "Remaining steps: ...")
  if (signals.hasDeferredHandoff) {
    return {
      shouldContinue: true,
      reason: 'deferred_work_handoff',
      fromSpeculator: specResult.verdict === 'CONTINUE',
      signals,
      speculation: specResult,
      repromptText: buildAutoContinuePrompt({
        reason: 'deferred_work_handoff',
        speculation: specResult,
        dirtyFiles: input.dirtyFiles,
      }),
    };
  }

  // 4. Unresolved op/shell error without terminal explanation/question
  if ((input.unresolvedError || input.lastShellFailed) && !signals.endsWithQuestion && !signals.hasExplicitWorkComplete) {
    return {
      shouldContinue: true,
      reason: 'unresolved_op_error',
      fromSpeculator: specResult.verdict === 'CONTINUE',
      signals,
      speculation: specResult,
      repromptText: buildAutoContinuePrompt({
        reason: 'unresolved_op_error',
        speculation: specResult,
        dirtyFiles: input.dirtyFiles,
      }),
    };
  }

  // 5. Harness Solution B + Model Solution A on unverified workspace mutations:
  //    If files were mutated (`dirtySinceVerify`) and the turn did NOT end in explicit `"work is complete"`
  //    OR an engineer deliverable artifact (`Next Steps` / code artifact) — OR if the user explicitly asked
  //    to run/verify tests and `verifiedByShell` is still false — auto re-prompt!
  const asksTestVerify =
    input.promptAsksVerification !== undefined
      ? Boolean(input.promptAsksVerification)
      : /\b(?:run (?:the )?tests?|vitest|pytest|jest|cargo test|go test|verify (?:that )?tests? pass)\b/i.test(
          userGoal,
        );

  if (input.dirtySinceVerify) {
    const missingRequiredTestRun = asksTestVerify && !input.verifiedByShell;
    const lacksTerminalClosure = !signals.hasAnyTerminalMarker;
    if (missingRequiredTestRun || (lacksTerminalClosure && specResult.pContinue >= 0.45)) {
      return {
        shouldContinue: true,
        reason: 'unverified_mutation',
        fromSpeculator: specResult.verdict === 'CONTINUE',
        signals,
        speculation: specResult,
        repromptText: buildAutoContinuePrompt({
          reason: 'unverified_mutation',
          speculation: specResult,
          dirtyFiles: input.dirtyFiles,
        }),
      };
    }
  }

  // 6. Model Solution A (`CompletionSpeculator`): high-confidence incomplete episode prediction
  //    when the turn lacks `"work is complete"` / engineer artifacts / `bf_ops` on an action request.
  const isActionGoal = ACTION_PROMPT_RE.test(userGoal);
  if (
    isActionGoal &&
    !signals.hasAnyTerminalMarker &&
    !signals.endsWithQuestion &&
    specResult.verdict === 'CONTINUE' &&
    specResult.pContinue >= STRICT_SPECULATOR_THRESHOLD &&
    ((input.mutatedFileCount || 0) > 0 || (input.stepTurns || 0) === 0)
  ) {
    return {
      shouldContinue: true,
      reason: `speculator_incomplete:${specResult.dominantDeficit}`,
      fromSpeculator: true,
      signals,
      speculation: specResult,
      repromptText: buildAutoContinuePrompt({
        reason: specResult.dominantDeficit,
        speculation: specResult,
        dirtyFiles: input.dirtyFiles,
      }),
    };
  }

  return {
    shouldContinue: false,
    reason: null,
    fromSpeculator: false,
    signals,
    speculation: specResult,
    repromptText: '',
  };
}