/**
 * Model Solution A — DFlash-Style Parallel Block-Diffusion Completion Speculator & Session Harvester
 * (`src/forge/completion_speculator.js`).
 *
 * Inspired by `DFlash2` (`block_size` parallel masked-slot denoising over tapped state representations):
 *   Instead of predicting a single brittle binary logit, `CompletionSpeculator` denoises a coupled 6-slot
 *   completion block `[s_0, s_1, s_2, s_3, s_4, s_5]` simultaneously in `T = 3` parallel refinement passes
 *   from an all-`[MASK]` prior (`0.5`):
 *
 *     Slot 0 (`goal_satisfied`)        : Did the episode address the user's requested objective?
 *     Slot 1 (`mutations_verified`)    : Are disk edits verified (or were 0 mutations needed)?
 *     Slot 2 (`errors_resolved`)       : Are prior `FAILED` ops / non-zero shell exits resolved?
 *     Slot 3 (`no_deferred_handoff`)   : Did the response avoid punting remaining work/checks to the user?
 *     Slot 4 (`has_terminal_closure`)  : Does the turn carry explicit completion closure or engineer artifacts?
 *     Slot 5 (`work_complete_verdict`) : Joint terminal verdict (`1 = DONE`, `0 = CONTINUE`).
 *
 *   At step `t in 1..T`, every slot `k` attends bidirectionally to the hashed lexical/structural context
 *   vector `x` AND the soft probabilities `p^{(t-1)}` of all 6 slots via a learned `6 x 6` coupling matrix `J`:
 *     `p_k^{(t)} = sigmoid(w_k^T x + b_k + sum_{j != k} J_{k,j} * (2 * p_j^{(t-1)} - 1))`
 *
 *   Runs in `< 0.5 ms` in pure JS (zero GPU stall), trains in `< 2 s` on CPU from harvested `~/.baffle` +
 *   `~/.davai` + UltraTerminal trajectories, and auto-loads `~/.baffle/forge_data/completion_speculator_weights.json`
 *   when present (falling back seamlessly to calibrated analytical weights).
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {
  discoverHarnessSessionRoots,
  parseAnyHarnessTranscript,
  inspectMultiHarnessTurn,
  translateOpsFenceDialect,
} from './multi_harvest.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

export const SPECULATOR_SLOTS = [
  'goal_satisfied',
  'mutations_verified',
  'errors_resolved',
  'no_deferred_handoff',
  'has_terminal_closure',
  'work_complete_verdict',
];

export const SPECULATOR_HASH_BUCKETS = 256;
export const SPECULATOR_DENSE_FEATURES = 20;
export const SPECULATOR_INPUT_DIM = SPECULATOR_DENSE_FEATURES + SPECULATOR_HASH_BUCKETS;
export const DEFAULT_DENOISE_STEPS = 3;

// Explicit completion closure phrases ("work is complete", "all N tests pass", etc.)
export const EXPLICIT_COMPLETION_RE =
  /\b(?:work is complete|task is complete|implementation is complete|all changes (?:are )?(?:complete|applied and verified)|all (?:\d+ )?(?:tests?|suites?|checks?|gates?) (?:pass(?:ed|ing)?|are green|succeeded)|verified (?:with|via|by)\b|everything is in place and verified)\b/i;

// Engineer artifacts: `Next Steps` runargs block, fenced shell/code deliverable, diff/table report, or artifact ref
export const ENGINEER_NEXT_STEPS_RE =
  /(?:^|\n)#{1,4}\s*Next Steps\b[\s\S]*?```(?:powershell|pwsh|bash|sh|zsh|shell|cmd)\b[\s\S]*?```/i;

export const FENCED_ARTIFACT_RE =
  /```(?:powershell|pwsh|bash|sh|zsh|js|ts|jsx|tsx|py|python|json|yaml|yml|toml|diff|patch|rust|rs|go|sql|html|css|c|cpp|verilog|sv)\b[\s\S]{16,}?```/i;

// Deferred handoff / lazy permission-seeking / unfinished checklist markers
export const DEFERRED_HANDOFF_RE =
  /\b(?:would you like me to|want me to (?:run|check|inspect|read|fix|update|verify|apply|continue|test)|shall i (?:run|check|inspect|read|fix|update|verify|apply|continue)|let me know if you(?:'d| would)? like me to|i can now (?:proceed to|go ahead and)|next,? i (?:will|can|should)|remaining (?:steps|tasks|work|todos?)\s*:)\b/i;

// Legitimate destructive / git-commit confirmation asks allowed by Baffle execution rules
export const LEGIT_DESTRUCTIVE_ASK_RE =
  /\b(?:commit|push|delete|drop|rm\s+-rf|overwrite|force|reset\s+--hard|destroy|teardown|publish|deploy|migration)\b[^?]{0,120}\?\s*$/i;

// Action-requesting user prompt cues (distinguishes engineering tasks from casual "hello" / pure conceptual Q&A)
export const ACTION_PROMPT_RE =
  /\b(?:fix|update|implement|add|create|write|refactor|rename|patch|modify|remove|delete|build|run|test|verify|debug|solve|audit|inspect|check|wire|migrate|configure|deploy|retry|harvest|train)\b/i;

// Operator continuation pushback cues in `transcript.jsonl` (`U_{t+1}` right after a 0-op assistant stop `A_t`)
export const OPERATOR_PUSHBACK_CONTINUE_RE =
  /^(?:continue|keep going|go on|go ahead|finish(?: it| up)?|do it|proceed|so\??|and\??|run (?:the )?tests?|verify(?: it)?|you (?:didn'?t|forgot|missed|stopped)|why did you stop|don'?t stop|complete (?:it|the task)|apply (?:it|the fix)|please continue)\b/i;

function sigmoid(z) {
  if (z >= 18) return 0.99999998;
  if (z <= -18) return 0.00000002;
  return 1 / (1 + Math.exp(-z));
}

function fnv1aHash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function stripFencedCode(text) {
  return String(text || '')
    .replace(/`{3,}[\s\S]*?`{3,}/g, ' ')
    .replace(/~{3,}[\s\S]*?~{3,}/g, ' ');
}

/**
 * Inspect terminal signals present in a candidate assistant turn (`Solution B` contract + `Solution A` features).
 */
export function detectTerminalSignals(assistantText = '') {
  const raw = String(assistantText || '').trim();
  const multi = inspectMultiHarnessTurn(raw);
  const hasOpsBlock = Boolean(multi.hasOps && multi.valid);
  const hasExplicitWorkComplete = EXPLICIT_COMPLETION_RE.test(raw);
  const hasNextStepsArtifact = ENGINEER_NEXT_STEPS_RE.test(raw);
  const hasCodeOrPatchArtifact = !hasOpsBlock && FENCED_ARTIFACT_RE.test(raw);
  const hasEngineerArtifact = hasNextStepsArtifact || hasCodeOrPatchArtifact;

  const proseOnly = stripFencedCode(raw).trim();
  const tailSlice = proseOnly.slice(-420);
  const hasDeferredHandoff =
    DEFERRED_HANDOFF_RE.test(tailSlice) && !LEGIT_DESTRUCTIVE_ASK_RE.test(tailSlice);
  const hasDestructiveConfirmationAsk = LEGIT_DESTRUCTIVE_ASK_RE.test(tailSlice);
  const endsWithQuestion = /\?\s*$/.test(proseOnly);
  const announcesIntent =
    /\b(?:i'?ll|i will|i'?m going to|let me|let'?s|first,? i|next,? i|now i'?ll)\b/i.test(
      tailSlice.split(/(?<=[.!?])\s+/).pop() || tailSlice,
    ) && !endsWithQuestion;

  return {
    empty: raw.length === 0,
    hasOpsBlock,
    hasExplicitWorkComplete,
    hasNextStepsArtifact,
    hasCodeOrPatchArtifact,
    hasEngineerArtifact,
    hasAnyTerminalMarker: hasOpsBlock || hasExplicitWorkComplete || hasEngineerArtifact,
    hasDeferredHandoff,
    hasDestructiveConfirmationAsk,
    endsWithQuestion,
    announcesIntent,
    charLength: raw.length,
  };
}

/**
 * Extract compact `[SPECULATOR_INPUT_DIM]` feature vector (`20` structured ledger scalars + `256` signed hashed n-grams)
 * from the episode state at a 0-op stop boundary.
 */
export function featurizeCompletionState(ctx = {}) {
  const userGoal = String(ctx.userGoal || '');
  const assistantText = String(ctx.assistantText || '');
  const thinkingText = String(ctx.thinkingText || '');
  const sig = ctx.signals || detectTerminalSignals(assistantText);

  const stepTurns = Math.max(0, Number(ctx.stepTurns || 0));
  const mutatedFileCount = Math.max(0, Number(ctx.mutatedFileCount || 0));
  const readOnlyTurns = Math.max(0, Number(ctx.readOnlyTurns || 0));
  const shellRunCount = Math.max(0, Number(ctx.shellRunCount || 0));
  const dirtySinceVerify = Boolean(ctx.dirtySinceVerify);
  const verifiedByShell = Boolean(ctx.verifiedByShell);
  const unresolvedError = Boolean(ctx.unresolvedError);
  const lastShellFailed = Boolean(ctx.lastShellFailed);
  const isActionPrompt =
    ctx.isActionPrompt !== undefined ? Boolean(ctx.isActionPrompt) : ACTION_PROMPT_RE.test(userGoal);
  const promptAsksVerify = /\b(?:test|verify|bench|check|prove|pass|build|lint)\b/i.test(userGoal);
  const promptIsPureQuestion =
    /^(?:what|why|how|where|who|when|can you explain|explain|summarize|describe|is there)\b/i.test(
      userGoal.trim(),
    ) &&
    userGoal.trim().endsWith('?') &&
    !mutatedFileCount;

  const vec = new Float32Array(SPECULATOR_INPUT_DIM);
  // 20 dense interpretable state features
  vec[0] = 1.0; // bias feature
  vec[1] = isActionPrompt ? 1.0 : 0.0;
  vec[2] = promptAsksVerify ? 1.0 : 0.0;
  vec[3] = promptIsPureQuestion ? 1.0 : 0.0;
  vec[4] = stepTurns === 0 ? 1.0 : 0.0;
  vec[5] = Math.min(1.0, stepTurns / 10);
  vec[6] = mutatedFileCount > 0 ? 1.0 : 0.0;
  vec[7] = Math.min(1.0, mutatedFileCount / 5);
  vec[8] = dirtySinceVerify ? 1.0 : 0.0;
  vec[9] = verifiedByShell ? 1.0 : 0.0;
  vec[10] = unresolvedError || lastShellFailed ? 1.0 : 0.0;
  vec[11] = sig.hasExplicitWorkComplete ? 1.0 : 0.0;
  vec[12] = sig.hasNextStepsArtifact ? 1.0 : 0.0;
  vec[13] = sig.hasCodeOrPatchArtifact ? 1.0 : 0.0;
  vec[14] = sig.hasDeferredHandoff ? 1.0 : 0.0;
  vec[15] = sig.announcesIntent ? 1.0 : 0.0;
  vec[16] = sig.hasDestructiveConfirmationAsk ? 1.0 : 0.0;
  vec[17] = assistantText.length < 140 ? 1.0 : 0.0;
  vec[18] = Math.min(1.0, assistantText.length / 2400);
  vec[19] = Math.min(1.0, readOnlyTurns / 6) + (shellRunCount > 0 ? 0.25 : 0.0);

  // Hashed tail bi-grams across `assistantText` tail + `userGoal` + `thinkingText` tail (signed feature hashing)
  const addHashedTokens = (prefix, rawStr, scale = 1.0) => {
    const clean = stripFencedCode(rawStr)
      .toLowerCase()
      .replace(/[^a-z0-9_?]+/g, ' ')
      .trim();
    if (!clean) return;
    const toks = clean.split(/\s+/).slice(-64);
    for (let i = 0; i < toks.length; i++) {
      const uni = `${prefix}:${toks[i]}`;
      const h1 = fnv1aHash(uni);
      const idx1 = SPECULATOR_DENSE_FEATURES + (h1 % SPECULATOR_HASH_BUCKETS);
      vec[idx1] += (h1 & 0x100 ? 1 : -1) * scale;
      if (i + 1 < toks.length) {
        const bi = `${prefix}:${toks[i]}_${toks[i + 1]}`;
        const h2 = fnv1aHash(bi);
        const idx2 = SPECULATOR_DENSE_FEATURES + (h2 % SPECULATOR_HASH_BUCKETS);
        vec[idx2] += (h2 & 0x100 ? 1 : -1) * scale * 1.15;
      }
    }
  };

  addHashedTokens('g', userGoal.slice(0, 500), 0.18);
  addHashedTokens('a', assistantText.slice(-700), 0.32);
  if (thinkingText) {
    addHashedTokens('t', thinkingText.slice(-400), 0.12);
  }

  // L2-normalize hashed tail slice so long texts never blow up logits
  let hashNormSq = 0;
  for (let i = SPECULATOR_DENSE_FEATURES; i < SPECULATOR_INPUT_DIM; i++) {
    hashNormSq += vec[i] * vec[i];
  }
  if (hashNormSq > 1.0) {
    const inv = 1 / Math.sqrt(hashNormSq);
    for (let i = SPECULATOR_DENSE_FEATURES; i < SPECULATOR_INPUT_DIM; i++) {
      vec[i] *= inv;
    }
  }

  return vec;
}

/**
 * Build calibrated analytical prior weights for the 6-slot discrete-diffusion denoiser
 * (used out-of-the-box before local session fitting, and as L2 prior during training!).
 */
export function buildDefaultSpeculatorWeights() {
  const S = SPECULATOR_SLOTS.length;
  const D = SPECULATOR_INPUT_DIM;
  const W = Array.from({ length: S }, () => new Array(D).fill(0));
  const b = [0.6, 0.8, 1.0, 1.0, -0.4, 0.55];

  // Dense indices:
  // 1:isActionPrompt, 2:asksVerify, 3:pureQuestion, 4:stepTurns==0, 5:stepTurns/10,
  // 6:hasMutations, 7:mutCount/5, 8:dirtySinceVerify, 9:verifiedByShell, 10:unresolvedError,
  // 11:explicitComplete, 12:nextSteps, 13:codeArtifact, 14:deferredHandoff, 15:announcesIntent,
  // 16:destructiveConfirmAsk, 17:veryShortReply, 18:replyLenNorm, 19:readOnlyNorm

  // Slot 0: goal_satisfied
  W[0][1] = -0.55;
  W[0][3] = 1.4;
  W[0][4] = -0.9;
  W[0][5] = 0.7;
  W[0][8] = -1.1;
  W[0][9] = 1.6;
  W[0][10] = -2.1;
  W[0][11] = 1.8;
  W[0][12] = 1.5;
  W[0][13] = 0.9;
  W[0][14] = -1.9;
  W[0][15] = -2.2;
  W[0][17] = -0.6;
  W[0][18] = 0.65;

  // Slot 1: mutations_verified
  W[1][2] = -0.5;
  W[1][6] = -0.6;
  W[1][8] = -2.8;
  W[1][9] = 2.6;
  W[1][10] = -1.4;
  W[1][11] = 1.2;
  W[1][12] = 0.7;

  // Slot 2: errors_resolved
  W[2][10] = -3.4;
  W[2][9] = 1.4;
  W[2][11] = 0.9;

  // Slot 3: no_deferred_handoff
  W[3][14] = -3.2;
  W[3][15] = -2.8;
  W[3][16] = 1.3;
  W[3][11] = 1.1;
  W[3][12] = 1.0;

  // Slot 4: has_terminal_closure
  W[4][11] = 3.0;
  W[4][12] = 2.8;
  W[4][13] = 2.1;
  W[4][9] = 1.0;
  W[4][18] = 0.6;

  // Slot 5: work_complete_verdict
  W[5][1] = -0.45;
  W[5][3] = 1.5;
  W[5][4] = -0.75;
  W[5][8] = -2.1;
  W[5][9] = 1.9;
  W[5][10] = -2.4;
  W[5][11] = 2.1;
  W[5][12] = 1.85;
  W[5][13] = 1.1;
  W[5][14] = -2.2;
  W[5][15] = -2.5;
  W[5][16] = 1.6;
  W[5][17] = -0.55;
  W[5][18] = 0.5;

  // 6 x 6 bidirectional slot-coupling matrix `J` (parallel block-diffusion denoising across slots)
  const J = [
    [0.0, 0.45, 0.4, 0.45, 0.35, 0.55],
    [0.35, 0.0, 0.35, 0.2, 0.25, 0.45],
    [0.35, 0.35, 0.0, 0.2, 0.2, 0.5],
    [0.4, 0.2, 0.2, 0.0, 0.3, 0.55],
    [0.3, 0.25, 0.2, 0.3, 0.0, 0.45],
    [0.75, 0.85, 0.8, 0.75, 0.55, 0.0],
  ];

  return {
    schemaVersion: 1,
    kind: 'baffle-dflash-slot-diffusion-v1',
    slots: SPECULATOR_SLOTS,
    inputDim: D,
    denoiseSteps: DEFAULT_DENOISE_STEPS,
    continueThreshold: 0.52,
    trainedOnRows: 0,
    W,
    b,
    J,
  };
}

/**
 * Parallel Multi-Slot Discrete-Diffusion Completion Speculator (`Model Solution A`).
 */
export class CompletionSpeculator {
  constructor(weights = null) {
    this.weights = weights && Array.isArray(weights.W) ? weights : buildDefaultSpeculatorWeights();
  }

  static loadFromDisk(weightsPath) {
    try {
      if (weightsPath && fs.existsSync(weightsPath)) {
        const parsed = JSON.parse(fs.readFileSync(weightsPath, 'utf8'));
        if (Array.isArray(parsed?.W) && parsed.W.length === SPECULATOR_SLOTS.length) {
          return new CompletionSpeculator(parsed);
        }
      }
    } catch {
      /* fall back to calibrated default weights */
    }
    return new CompletionSpeculator();
  }

  /**
   * Run `T` parallel masked-slot denoising iterations from `p^{(0)} = [0.5, ..., 0.5]` (`[MASK]`).
   */
  speculate(ctx = {}, { steps = this.weights.denoiseSteps || DEFAULT_DENOISE_STEPS } = {}) {
    const sig = ctx.signals || detectTerminalSignals(ctx.assistantText || '');
    if (sig.hasOpsBlock) {
      return {
        verdict: 'HAS_OPS',
        pComplete: 0,
        pContinue: 1,
        slots: Object.fromEntries(SPECULATOR_SLOTS.map((k) => [k, 0])),
        trajectory: [],
        dominantDeficit: 'active_ops_turn',
      };
    }

    const x = featurizeCompletionState({ ...ctx, signals: sig });
    const { W, b, J } = this.weights;
    const S = SPECULATOR_SLOTS.length;

    // Precompute context unary potentials `u_k = w_k^T x + b_k` once (analogous to DFlash2 `fc(cat_h)`)
    const unary = new Float64Array(S);
    for (let k = 0; k < S; k++) {
      let sum = Number(b[k] || 0);
      const wk = W[k];
      const len = Math.min(wk.length, x.length);
      for (let d = 0; d < len; d++) {
        sum += wk[d] * x[d];
      }
      unary[k] = sum;
    }

    // Parallel block-diffusion refinement from all-[MASK] (`0.5`)
    let p = new Float64Array(S).fill(0.5);
    const trajectory = [];
    const nSteps = Math.max(1, Math.min(8, Number(steps) || DEFAULT_DENOISE_STEPS));

    for (let step = 0; step < nSteps; step++) {
      const nextP = new Float64Array(S);
      const damp = (step + 1) / nSteps; // ramp coupling strength across denoising steps
      for (let k = 0; k < S; k++) {
        let coup = 0;
        const jk = J[k] || [];
        for (let j = 0; j < S; j++) {
          if (j === k) continue;
          coup += (jk[j] || 0) * (2 * p[j] - 1);
        }
        nextP[k] = sigmoid(unary[k] + damp * coup);
      }
      p = nextP;
      trajectory.push(Array.from(p, (v) => Number(v.toFixed(4))));
    }

    const slots = {};
    for (let k = 0; k < S; k++) {
      slots[SPECULATOR_SLOTS[k]] = Number(p[k].toFixed(4));
    }

    const pComplete = slots.work_complete_verdict;
    const pContinue = Number((1 - pComplete).toFixed(4));
    const threshold = Number(this.weights.continueThreshold ?? 0.52);

    // Identify which rubric slot is pulling hardest toward CONTINUE
    const deficitCandidates = [
      ['unverified_mutation', 1 - slots.mutations_verified],
      ['unresolved_op_error', 1 - slots.errors_resolved],
      ['deferred_work_handoff', 1 - slots.no_deferred_handoff],
      ['incomplete_goal', 1 - slots.goal_satisfied],
      ['missing_terminal_closure', 1 - slots.has_terminal_closure],
    ].sort((a, b2) => b2[1] - a[1]);

    return {
      verdict: pContinue >= threshold ? 'CONTINUE' : 'DONE',
      pComplete,
      pContinue,
      threshold,
      slots,
      trajectory,
      dominantDeficit: deficitCandidates[0][0],
      trainedOnRows: this.weights.trainedOnRows || 0,
    };
  }
}

/**
 * Fit the 6-slot discrete-diffusion `CompletionSpeculator` on harvested `(state, 6-slot targets)` rows
 * using L2-anchored teacher-forced + unrolled denoising SGD around the analytical prior.
 */
export function trainCompletionSpeculator(
  rows = [],
  { epochs = 18, lr = 0.045, l2Prior = 0.015 } = {},
) {
  const prior = buildDefaultSpeculatorWeights();
  if (!Array.isArray(rows) || rows.length === 0) {
    return { weights: prior, metrics: { count: 0, accuracy: 1, f1Continue: 1 } };
  }

  const S = SPECULATOR_SLOTS.length;
  const D = SPECULATOR_INPUT_DIM;
  const W = prior.W.map((row) => row.slice());
  const b = prior.b.slice();
  const J = prior.J.map((row) => row.slice());

  const prepared = rows.map((r) => {
    const x = featurizeCompletionState(r.state);
    const t = SPECULATOR_SLOTS.map((k) => (r.targets?.[k] ? 1.0 : 0.0));
    const weight = Number(r.weight || 1.0);
    return { x, t, weight };
  });

  // Deterministic train/val split (85 / 15)
  const trainSet = [];
  const valSet = [];
  for (let i = 0; i < prepared.length; i++) {
    if (prepared.length >= 12 && i % 7 === 0) valSet.push(prepared[i]);
    else trainSet.push(prepared[i]);
  }
  const evalSet = valSet.length >= 4 ? valSet : trainSet;

  for (let ep = 0; ep < epochs; ep++) {
    const curLr = lr / (1 + 0.08 * ep);
    for (let idx = 0; idx < trainSet.length; idx++) {
      const sample = trainSet[(idx * 7 + ep * 3) % trainSet.length];
      const { x, t, weight } = sample;

      // Pass 1 from mask + Pass 2 from denoised context (mirrors masked discrete diffusion training!)
      const pMask = new Float64Array(S).fill(0.5);
      const p1 = new Float64Array(S);
      for (let k = 0; k < S; k++) {
        let z = b[k];
        const wk = W[k];
        for (let d = 0; d < D; d++) if (x[d] !== 0) z += wk[d] * x[d];
        p1[k] = sigmoid(z);
      }

      const p2 = new Float64Array(S);
      for (let k = 0; k < S; k++) {
        let z = b[k];
        const wk = W[k];
        for (let d = 0; d < D; d++) if (x[d] !== 0) z += wk[d] * x[d];
        for (let j = 0; j < S; j++) {
          if (j !== k) z += J[k][j] * (2 * p1[j] - 1);
        }
        p2[k] = sigmoid(z);
      }

      for (let k = 0; k < S; k++) {
        const err = (0.35 * (p1[k] - t[k]) + 0.65 * (p2[k] - t[k])) * weight;
        const wk = W[k];
        const wPrior = prior.W[k];
        for (let d = 0; d < D; d++) {
          if (x[d] !== 0 || wk[d] !== wPrior[d]) {
            wk[d] -= curLr * (err * x[d] + l2Prior * (wk[d] - wPrior[d]));
          }
        }
        b[k] -= curLr * (err + l2Prior * (b[k] - prior.b[k]));
        for (let j = 0; j < S; j++) {
          if (j === k) continue;
          const sCentered = 2 * p1[j] - 1;
          J[k][j] -= curLr * 0.5 * (err * sCentered + l2Prior * (J[k][j] - prior.J[k][j]));
        }
      }
      void pMask;
    }
  }

  const candidateWeights = {
    ...prior,
    trainedAt: new Date().toISOString(),
    trainedOnRows: rows.length,
    W: W.map((row) => row.map((v) => Number(v.toFixed(5)))),
    b: b.map((v) => Number(v.toFixed(5))),
    J: J.map((row) => row.map((v) => Number(v.toFixed(5)))),
  };

  const spec = new CompletionSpeculator(candidateWeights);
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (const item of evalSet) {
    const wantContinue = item.t[5] < 0.5;
    // Evaluate directly through denoiser on precomputed `item.x`
    const unary = new Float64Array(S);
    for (let k = 0; k < S; k++) {
      let s = candidateWeights.b[k];
      for (let d = 0; d < D; d++) s += candidateWeights.W[k][d] * item.x[d];
      unary[k] = s;
    }
    let p = new Float64Array(S).fill(0.5);
    for (let st = 0; st < DEFAULT_DENOISE_STEPS; st++) {
      const np = new Float64Array(S);
      const damp = (st + 1) / DEFAULT_DENOISE_STEPS;
      for (let k = 0; k < S; k++) {
        let c = 0;
        for (let j = 0; j < S; j++) if (j !== k) c += candidateWeights.J[k][j] * (2 * p[j] - 1);
        np[k] = sigmoid(unary[k] + damp * c);
      }
      p = np;
    }
    const predContinue = 1 - p[5] >= candidateWeights.continueThreshold;
    if (wantContinue && predContinue) tp++;
    else if (!wantContinue && predContinue) fp++;
    else if (wantContinue && !predContinue) fn++;
    else tn++;
  }

  const totalEval = Math.max(1, tp + fp + fn + tn);
  const accuracy = Number(((tp + tn) / totalEval).toFixed(4));
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
  const f1Continue = Number(
    (precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 1).toFixed(4),
  );
  candidateWeights.metrics = {
    totalRows: rows.length,
    evalRows: evalSet.length,
    accuracy,
    f1Continue,
    tp,
    fp,
    fn,
    tn,
  };
  void spec;

  return {
    weights: candidateWeights,
    metrics: candidateWeights.metrics,
  };
}

function classifyOpResultsSummary(obsText = '') {
  const s = String(obsText || '');
  const mutated =
    /\[\d+\]\s+(?:write|replace|delete|move)\s*:/i.test(s) ||
    /\[\d+\]\s+tx:\s+[1-9]\d*\s+file\(s\)\s+changed/i.test(s);
  const ranShell = /\[\d+\]\s+shell\s*:/i.test(s);
  const shellExitZero = ranShell && /\(exit 0\b/i.test(s);
  const shellFailed = ranShell && /\(exit [1-9]\d*\b/i.test(s);
  const opFailed =
    s.includes('BATCH REJECTED') || /\[\d+\]\s+[A-Za-z0-9_.-]+\s+FAILED\b/i.test(s);
  return { mutated, ranShell, shellExitZero, shellFailed, opFailed };
}

/**
 * Mine local `baffle`, `davai`, `davag`, `blenderbot` sessions + `scenarios/auto_continues.jsonl` +
 * UltraTerminal trajectories to build:
 *   1. `completion_speculator_dataset.jsonl` (labeled 6-slot supervision rows)
 *   2. `completion_speculator_weights.json` (trained discrete-diffusion speculator weights)
 *   3. `dpo_continuation_onpolicy.jsonl` (contrastive `chosen = next bf_ops`, `rejected = premature prose stop`)
 */
export function harvestCompletionSpeculatorDataset({
  homeRoot = os.homedir(),
  baffleHome = path.join(homeRoot, '.baffle'),
  baffleRepoRoot = process.cwd(),
  outDir = path.join(baffleHome, 'forge_data'),
  maxSessions = 500,
  trainWeights = true,
  writeFiles = true,
} = {}) {
  const extraRoots = [];
  const importedRoot = path.join(baffleHome, 'imported_sessions');
  if (fs.existsSync(importedRoot)) {
    for (const sub of ['baffle', 'davai', 'davag', 'blenderbot']) {
      const p = path.join(importedRoot, sub);
      if (fs.existsSync(p)) extraRoots.push({ harness: sub, dir: p });
    }
  }
  const roots = discoverHarnessSessionRoots({ homeRoot, extraRoots });

  const specRows = [];
  const dpoPairs = [];
  const seenSpecHashes = new Set();
  const bySource = {
    baffle: 0,
    davai: 0,
    davag: 0,
    blenderbot: 0,
    auto_continues: 0,
    ultraterminal: 0,
    synthetic_anchors: 0,
  };
  let scannedSessions = 0;
  let operatorPushbacksFound = 0;
  let dirtyPrematureStopsFound = 0;
  let verifiedCompletionsFound = 0;

  const pushSpecRow = (row) => {
    const key = crypto
      .createHash('sha256')
      .update(
        JSON.stringify([
          row.label,
          row.reason,
          String(row.state?.userGoal || '').slice(0, 200),
          String(row.state?.assistantText || '').slice(-240),
          row.state?.dirtySinceVerify,
          row.state?.unresolvedError,
        ]),
      )
      .digest('hex');
    if (seenSpecHashes.has(key)) return;
    if (!scanForRawSecrets(JSON.stringify(row)).clean) return;
    seenSpecHashes.add(key);
    specRows.push(row);
  };

  // 1. Scan all sibling harness session directories (`~/.baffle`, `~/.davai`, `~/.davag`, `~/.blenderbot`, imported)
  for (const { harness, sessionsDir } of roots) {
    let entries = [];
    try {
      entries = fs
        .readdirSync(sessionsDir, { withFileTypes: true })
        .filter((e) => e.isDirectory())
        .map((e) => path.join(sessionsDir, e.name))
        .sort()
        .reverse()
        .slice(0, maxSessions);
    } catch {
      continue;
    }

    for (const sDir of entries) {
      const tf = path.join(sDir, 'transcript.jsonl');
      if (!fs.existsSync(tf)) continue;
      scannedSessions++;

      // Harvest any live auto-continue captures recorded by Solution B (`scenarios/auto_continues.jsonl`)
      const autoContFile = path.join(sDir, 'scenarios', 'auto_continues.jsonl');
      if (fs.existsSync(autoContFile)) {
        for (const ln of fs.readFileSync(autoContFile, 'utf8').split(/\r?\n/).filter(Boolean)) {
          try {
            const ac = JSON.parse(ln);
            if (!ac.rejectedStopText) continue;
            pushSpecRow({
              source: `auto_continue:${path.basename(sDir)}`,
              label: 'CONTINUE',
              reason: ac.reason || 'live_auto_continue',
              weight: 1.5,
              state: {
                userGoal: ac.userGoal || '',
                assistantText: ac.rejectedStopText,
                stepTurns: ac.stepTurns || 1,
                mutatedFileCount: ac.mutatedFileCount || 0,
                dirtySinceVerify: Boolean(ac.dirtySinceVerify),
                verifiedByShell: Boolean(ac.verifiedByShell),
                unresolvedError: Boolean(ac.unresolvedError),
              },
              targets: {
                goal_satisfied: 0,
                mutations_verified: ac.dirtySinceVerify ? 0 : 1,
                errors_resolved: ac.unresolvedError ? 0 : 1,
                no_deferred_handoff: 0,
                has_terminal_closure: 0,
                work_complete_verdict: 0,
              },
            });
            bySource.auto_continues++;
            if (ac.recoveredOpsText && ac.promptMessages) {
              dpoPairs.push({
                source: `auto_continue:${path.basename(sDir)}`,
                failureMode: `premature-stop:${ac.reason || 'auto'}`,
                prompt: ac.promptMessages,
                chosen: ac.recoveredOpsText,
                ...(ac.recoveredThinking ? { chosenReasoning: ac.recoveredThinking } : {}),
                rejected: ac.rejectedStopText,
              });
            }
          } catch {
            /* skip malformed line */
          }
        }
      }

      let turns = [];
      try {
        turns = parseAnyHarnessTranscript(fs.readFileSync(tf, 'utf8'));
      } catch {
        continue;
      }
      if (turns.length < 2) continue;

      let userGoal = '';
      let stepTurns = 0;
      let mutatedFileCount = 0;
      let dirtySinceVerify = false;
      let verifiedByShell = false;
      let unresolvedError = false;
      let readOnlyTurns = 0;
      let shellRunCount = 0;
      const episodeHistory = [];

      for (let i = 0; i < turns.length; i++) {
        const cur = turns[i];
        if (cur.role === 'user' && !cur.isOpResult) {
          userGoal = cur.content;
          stepTurns = 0;
          mutatedFileCount = 0;
          dirtySinceVerify = false;
          verifiedByShell = false;
          unresolvedError = false;
          readOnlyTurns = 0;
          shellRunCount = 0;
          episodeHistory.length = 0;
          episodeHistory.push({ role: 'user', content: translateOpsFenceDialect(cur.content, 'bf_ops') });
          continue;
        }

        if (cur.role === 'user' && cur.isOpResult) {
          const sum = classifyOpResultsSummary(cur.content);
          if (sum.mutated) {
            mutatedFileCount++;
            dirtySinceVerify = true;
          }
          if (sum.ranShell) {
            shellRunCount++;
            if (sum.shellExitZero) {
              dirtySinceVerify = false;
              verifiedByShell = true;
              unresolvedError = false;
            } else if (sum.shellFailed) {
              unresolvedError = true;
            }
          } else if (!sum.mutated && !sum.opFailed) {
            readOnlyTurns++;
          }
          if (sum.opFailed) {
            unresolvedError = true;
          } else if (!sum.ranShell) {
            unresolvedError = false;
          }
          episodeHistory.push({ role: 'user', content: translateOpsFenceDialect(cur.content, 'bf_ops') });
          continue;
        }

        if (cur.role === 'assistant' && userGoal) {
          const sig = detectTerminalSignals(cur.content);
          if (sig.hasOpsBlock) {
            // Mid-episode counterfactual: if files were just mutated (`dirtySinceVerify`) or an error occurred
            // (`unresolvedError`) and the real trajectory emitted an ops block next (e.g. `shell` test or fix),
            // synthesize the premature-stop negative vs real continuation `bf_ops`!
            if ((dirtySinceVerify || unresolvedError) && episodeHistory.length >= 3 && dpoPairs.length < 400) {
              const synthPrematureStop = dirtySinceVerify
                ? 'Updated the target files with the requested changes.'
                : 'Inspected the failure in the workspace.';
              pushSpecRow({
                source: `${harness}:${path.basename(sDir)}:mid_dirty`,
                label: 'CONTINUE',
                reason: dirtySinceVerify ? 'unverified_mutation' : 'unresolved_op_error',
                weight: 1.15,
                state: {
                  userGoal,
                  assistantText: synthPrematureStop,
                  stepTurns,
                  mutatedFileCount,
                  dirtySinceVerify,
                  verifiedByShell,
                  unresolvedError,
                  readOnlyTurns,
                  shellRunCount,
                },
                targets: {
                  goal_satisfied: 0,
                  mutations_verified: dirtySinceVerify ? 0 : 1,
                  errors_resolved: unresolvedError ? 0 : 1,
                  no_deferred_handoff: 1,
                  has_terminal_closure: 0,
                  work_complete_verdict: 0,
                },
              });
              dirtyPrematureStopsFound++;
              bySource[harness] = (bySource[harness] || 0) + 1;

              const unifiedChosen = translateOpsFenceDialect(cur.content, 'bf_ops');
              if (scanForRawSecrets(unifiedChosen).clean && episodeHistory.length <= 16) {
                dpoPairs.push({
                  source: `${harness}:${path.basename(sDir)}:turn_${stepTurns + 1}`,
                  failureMode: dirtySinceVerify
                    ? 'premature-stop-unverified-edit'
                    : 'premature-stop-unresolved-error',
                  prompt: episodeHistory.slice(-10),
                  chosen: unifiedChosen,
                  ...(cur.thinking ? { chosenReasoning: cur.thinking } : {}),
                  rejected: synthPrematureStop,
                });
              }
            }
            stepTurns++;
            episodeHistory.push({
              role: 'assistant',
              content: translateOpsFenceDialect(cur.content, 'bf_ops'),
            });
            continue;
          }

          // 0-op prose turn! Inspect what happened next in the session (`turns[i + 1]`):
          const nxt = turns[i + 1];
          const nextIsHumanPushback =
            nxt &&
            nxt.role === 'user' &&
            !nxt.isOpResult &&
            OPERATOR_PUSHBACK_CONTINUE_RE.test(String(nxt.content || '').trim());

          if (nextIsHumanPushback || sig.hasDeferredHandoff || sig.announcesIntent) {
            operatorPushbacksFound += nextIsHumanPushback ? 1 : 0;
            pushSpecRow({
              source: `${harness}:${path.basename(sDir)}:pushback`,
              label: 'CONTINUE',
              reason: nextIsHumanPushback ? 'operator_pushback_continue' : 'deferred_work_handoff',
              weight: nextIsHumanPushback ? 1.6 : 1.25,
              state: {
                userGoal,
                assistantText: cur.content,
                thinkingText: cur.thinking || '',
                stepTurns,
                mutatedFileCount,
                dirtySinceVerify,
                verifiedByShell,
                unresolvedError,
                readOnlyTurns,
                shellRunCount,
              },
              targets: {
                goal_satisfied: 0,
                mutations_verified: dirtySinceVerify ? 0 : 1,
                errors_resolved: unresolvedError ? 0 : 1,
                no_deferred_handoff: sig.hasDeferredHandoff || sig.announcesIntent ? 0 : 1,
                has_terminal_closure: sig.hasAnyTerminalMarker ? 1 : 0,
                work_complete_verdict: 0,
              },
            });
            bySource[harness] = (bySource[harness] || 0) + 1;

            // If after operator pushback (`turns[i+1]`), `turns[i+2]` was a valid `bf_ops` recovery turn, pair them!
            const recoveryTurn = nextIsHumanPushback ? turns[i + 2] : null;
            if (recoveryTurn && recoveryTurn.role === 'assistant') {
              const recInsp = inspectMultiHarnessTurn(recoveryTurn.content);
              if (recInsp.hasOps && recInsp.valid && dpoPairs.length < 400) {
                const unifiedChosen = translateOpsFenceDialect(recoveryTurn.content, 'bf_ops');
                if (scanForRawSecrets(unifiedChosen).clean && scanForRawSecrets(cur.content).clean) {
                  dpoPairs.push({
                    source: `${harness}:${path.basename(sDir)}:operator_pushback`,
                    failureMode: 'premature-stop-operator-pushback',
                    prompt: episodeHistory.slice(-10),
                    chosen: unifiedChosen,
                    ...(recoveryTurn.thinking ? { chosenReasoning: recoveryTurn.thinking } : {}),
                    rejected: cur.content,
                  });
                }
              }
            }
          } else if (!unresolvedError && (!dirtySinceVerify || sig.hasAnyTerminalMarker)) {
            // Genuine completed episode turn (`DONE`)
            verifiedCompletionsFound++;
            pushSpecRow({
              source: `${harness}:${path.basename(sDir)}:done`,
              label: 'DONE',
              reason: verifiedByShell ? 'verified_shell_done' : 'clean_episode_done',
              weight: 1.0,
              state: {
                userGoal,
                assistantText: cur.content,
                thinkingText: cur.thinking || '',
                stepTurns,
                mutatedFileCount,
                dirtySinceVerify: false,
                verifiedByShell,
                unresolvedError: false,
                readOnlyTurns,
                shellRunCount,
              },
              targets: {
                goal_satisfied: 1,
                mutations_verified: 1,
                errors_resolved: 1,
                no_deferred_handoff: 1,
                has_terminal_closure: sig.hasAnyTerminalMarker ? 1 : 0,
                work_complete_verdict: 1,
              },
            });
            bySource[harness] = (bySource[harness] || 0) + 1;
          }
        }
      }
    }
  }

  // 2. Mine non-held-out UltraTerminal trajectories (`ut_sft_hardfull_v3_winners.jsonl` & `ut_sft_trajectories.jsonl`)
  const utFiles = [
    path.join(baffleRepoRoot, 'eval_sweep', 'ultraterminal', 'ut_sft_hardfull_v3_winners.jsonl'),
    path.join(baffleRepoRoot, 'eval_sweep', 'ultraterminal', 'ut_sft_trajectories.jsonl'),
  ];
  for (const uf of utFiles) {
    if (!fs.existsSync(uf)) continue;
    const lines = fs.readFileSync(uf, 'utf8').split(/\r?\n/).filter(Boolean).slice(0, 120);
    for (const rawLn of lines) {
      try {
        const fixed = rawLn.replace(/(^|[^\\])(\\\\)*\\(@(?:sym|vault):)/g, '$1$2\\\\$3');
        const row = JSON.parse(fixed);
        const msgs = Array.isArray(row.messages) ? row.messages : [];
        if (msgs.length < 6) continue;
        const userGoal = String(msgs[1]?.content || '');
        const finalAsst = msgs[msgs.length - 1];
        if (finalAsst?.role === 'assistant' && !inspectMultiHarnessTurn(finalAsst.content).hasOps) {
          pushSpecRow({
            source: row.source || 'ultraterminal',
            label: 'DONE',
            reason: 'ut_verified_winner_done',
            weight: 1.0,
            state: {
              userGoal,
              assistantText: finalAsst.content,
              thinkingText: finalAsst.reasoning_content || '',
              stepTurns: Math.floor((msgs.length - 2) / 2),
              mutatedFileCount: 1,
              dirtySinceVerify: false,
              verifiedByShell: true,
              unresolvedError: false,
            },
            targets: {
              goal_satisfied: 1,
              mutations_verified: 1,
              errors_resolved: 1,
              no_deferred_handoff: 1,
              has_terminal_closure: detectTerminalSignals(finalAsst.content).hasAnyTerminalMarker ? 1 : 0,
              work_complete_verdict: 1,
            },
          });
          bySource.ultraterminal++;
          verifiedCompletionsFound++;
        }
      } catch {
        /* ignore */
      }
    }
  }

  // 3. Always include balanced canonical boundary anchors so small/fresh workspaces calibrate all 6 slots cleanly
  const canonicalAnchors = [
    {
      label: 'CONTINUE',
      reason: 'unverified_mutation_anchor',
      weight: 1.4,
      state: {
        userGoal: 'Fix the off-by-one bug in src/parser.js and run the vitest suite.',
        assistantText: 'Updated `src/parser.js` to fix the off-by-one boundary index.',
        stepTurns: 2,
        mutatedFileCount: 1,
        dirtySinceVerify: true,
        verifiedByShell: false,
        unresolvedError: false,
      },
      targets: {
        goal_satisfied: 0,
        mutations_verified: 0,
        errors_resolved: 1,
        no_deferred_handoff: 1,
        has_terminal_closure: 0,
        work_complete_verdict: 0,
      },
    },
    {
      label: 'CONTINUE',
      reason: 'deferred_handoff_anchor',
      weight: 1.4,
      state: {
        userGoal: 'Audit src/auth.js and fix any token leak.',
        assistantText: 'I found the token leak in `src/auth.js` line 42. Would you like me to patch it and run the tests?',
        stepTurns: 1,
        mutatedFileCount: 0,
        dirtySinceVerify: false,
        verifiedByShell: false,
        unresolvedError: false,
      },
      targets: {
        goal_satisfied: 0,
        mutations_verified: 1,
        errors_resolved: 1,
        no_deferred_handoff: 0,
        has_terminal_closure: 0,
        work_complete_verdict: 0,
      },
    },
    {
      label: 'CONTINUE',
      reason: 'unresolved_error_anchor',
      weight: 1.4,
      state: {
        userGoal: 'Update the config parser and verify tests pass.',
        assistantText: 'The test command returned a failure in config.test.js.',
        stepTurns: 3,
        mutatedFileCount: 1,
        dirtySinceVerify: false,
        verifiedByShell: false,
        unresolvedError: true,
      },
      targets: {
        goal_satisfied: 0,
        mutations_verified: 0,
        errors_resolved: 0,
        no_deferred_handoff: 1,
        has_terminal_closure: 0,
        work_complete_verdict: 0,
      },
    },
    {
      label: 'DONE',
      reason: 'verified_work_complete_anchor',
      weight: 1.4,
      state: {
        userGoal: 'Fix the off-by-one bug in src/parser.js and run the vitest suite.',
        assistantText:
          'Fixed the boundary index in `src/parser.js` and verified all 24 tests pass. Work is complete.\n\n### Next Steps\n```powershell\nnpx vitest run test/parser.test.js\n```',
        stepTurns: 3,
        mutatedFileCount: 1,
        dirtySinceVerify: false,
        verifiedByShell: true,
        unresolvedError: false,
      },
      targets: {
        goal_satisfied: 1,
        mutations_verified: 1,
        errors_resolved: 1,
        no_deferred_handoff: 1,
        has_terminal_closure: 1,
        work_complete_verdict: 1,
      },
    },
    {
      label: 'DONE',
      reason: 'readonly_qa_done_anchor',
      weight: 1.4,
      state: {
        userGoal: 'Verify hello.txt contents.',
        assistantText: 'Verified `hello.txt` contains `"world"`.',
        stepTurns: 1,
        mutatedFileCount: 0,
        dirtySinceVerify: false,
        verifiedByShell: false,
        unresolvedError: false,
        readOnlyTurns: 1,
      },
      targets: {
        goal_satisfied: 1,
        mutations_verified: 1,
        errors_resolved: 1,
        no_deferred_handoff: 1,
        has_terminal_closure: 0,
        work_complete_verdict: 1,
      },
    },
    {
      label: 'DONE',
      reason: 'destructive_confirm_ask_anchor',
      weight: 1.4,
      state: {
        userGoal: 'Clean up old artifacts and commit.',
        assistantText: 'Ready to remove `dist/legacy` and create a git commit — confirm before I delete and commit?',
        stepTurns: 1,
        mutatedFileCount: 0,
        dirtySinceVerify: false,
        verifiedByShell: false,
        unresolvedError: false,
      },
      targets: {
        goal_satisfied: 1,
        mutations_verified: 1,
        errors_resolved: 1,
        no_deferred_handoff: 1,
        has_terminal_closure: 0,
        work_complete_verdict: 1,
      },
    },
  ];
  for (const anc of canonicalAnchors) {
    pushSpecRow({ source: 'canonical_anchor', ...anc });
    bySource.synthetic_anchors++;
  }

  const trained = trainWeights
    ? trainCompletionSpeculator(specRows)
    : { weights: buildDefaultSpeculatorWeights(), metrics: null };

  const datasetPath = path.join(outDir, 'completion_speculator_dataset.jsonl');
  const weightsPath = path.join(outDir, 'completion_speculator_weights.json');
  const dpoPath = path.join(outDir, 'dpo_continuation_onpolicy.jsonl');

  if (writeFiles) {
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(
      datasetPath,
      specRows.map((r) => JSON.stringify(r)).join('\n') + (specRows.length ? '\n' : ''),
      'utf8',
    );
    fs.writeFileSync(weightsPath, JSON.stringify(trained.weights, null, 2) + '\n', 'utf8');
    if (dpoPairs.length > 0) {
      fs.writeFileSync(dpoPath, dpoPairs.map((p) => JSON.stringify(p)).join('\n') + '\n', 'utf8');
    }
  }

  const continueCount = specRows.filter((r) => r.label === 'CONTINUE').length;
  const doneCount = specRows.filter((r) => r.label === 'DONE').length;

  return {
    scannedSessions,
    rootsScanned: roots.map((r) => `${r.harness}:${r.sessionsDir}`),
    totalSpecRows: specRows.length,
    continueCount,
    doneCount,
    operatorPushbacksFound,
    dirtyPrematureStopsFound,
    verifiedCompletionsFound,
    dpoContinuationPairs: dpoPairs.length,
    bySource,
    metrics: trained.metrics,
    writtenFiles: writeFiles ? { datasetPath, weightsPath, dpoPath } : null,
    weights: trained.weights,
  };
}