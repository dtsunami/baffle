/**
 * Multi-Trunk KV-Forest Boost, CoW `StagedFS` Sieve & HBM Watermark Governor (`src/harness/boost.js`).
 *
 * Implements `ds1214_agent.md` §2, §3.2, and §5.1 ("KV-Shared Boost & CoW Shard — Zero Subagents"):
 *   1. Maintains `K` (`1..8`) persistent, cache-aligned append-only message trunks (`full-episode`,
 *      `clean-slate`, `cow-beam-{b}`, `epoch-window`), each hitting ~95–100% PagedAttention prefix
 *      cache on its own block chain and fanning out into `M` (`1..16`) diversified leaves at the
 *      live generation tail (`K * M <= 128`).
 *   2. Dynamically governs `(K, M, keepBeams)` from `/e2ee/telemetry` (`kvUsagePct`, `preemptions`)
 *      so HBM stays generously utilized without ever triggering vLLM LIFO recompute preemption.
 *   3. Prunes dead/wrong-plan streams mid-flight (`+48` structured `[plan: ...]` header check) via
 *      per-leaf `/e2ee/abort`, freeing GPU batch slots immediately.
 *   4. Dry-runs every completed candidate in an isolated Copy-on-Write `StagedFS` sandbox (`<15 ms`),
 *      collapses semantically identical `tx` vs `replace` mutations via SHA-256 post-edit tree-diff
 *      hashing, awards a `1.25x` cross-trunk epistemic corroboration bonus, and formats either an
 *      operator `[1/2/3]` option selector or a `role="synth"` arbiter prompt on multi-modal splits.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { extractBfOps } from './parser.js';
import { normalizeBfBatch, simulateReplaceContent } from './planner.js';
import { Sandbox } from './sandbox.js';
import { evaluateBfTx, TOMBSTONE } from './tx.js';
import { hasInlineMultilineJsonStrings, scoreCompletion } from '../forge/verifier.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { getModelSpec } from '../baffle/model_specs.js';

const PLAN_HEADER_RE = /^\s*\[plan:\s*([a-z0-9_-]+)(?:\s*\|\s*scope:\s*([^\]|]+))?(?:\s*\|\s*sentinels:\s*([^\]]+))?\]/i;
const PREMATURE_STALL_INTENT_RE =
  /\b(?:i'?ll|i will|i'?m going to|i am going to|let me|let'?s|first,? i|next,? i|now i'?ll)\b/i;

function detectBoostPrematureStall(prose) {
  const text = String(prose || '').trim();
  if (!text) return 'empty turn';
  if (/(?:^|\s)(?:bf_ops|da_ops)\s*\{\s*"ops"\s*:/s.test(text) || /--(?:baffle|davai):[A-Za-z0-9_-]+--/.test(text)) {
    return 'unfenced bf_ops attempt';
  }
  const paragraphs = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const lastPara = paragraphs[paragraphs.length - 1] || text;
  const sentences = lastPara.split(/(?<=[.!?])\s+/).filter((s) => s.trim());
  const tail = sentences[sentences.length - 1] || lastPara;
  if (PREMATURE_STALL_INTENT_RE.test(tail) && !tail.endsWith('?')) {
    return 'announced intent without ops';
  }
  return null;
}
const PROMPT_MUTATION_INTENT_RE =
  /\b(?:migrate|refactor|rename|replace|update|fix|patch|modify|rewrite|edit|convert|change|create|write|add|remove|delete)\b/i;
const PROMPT_READONLY_GUARD_RE =
  /\b(?:do\s+not\s+(?:modify|edit|change|write|mutate)|without\s+(?:modifying|editing|changing)|read-only|readonly|no\s+file\s+modifications?)\b/i;

export function inferMutationExpectedFromContext(verifyCtx = {}) {
  if (verifyCtx.forbidFileMutations) return false;
  if (Array.isArray(verifyCtx.forbidOps) && verifyCtx.forbidOps.includes('replace') && verifyCtx.forbidOps.includes('write')) {
    return false;
  }
  const msgs = Array.isArray(verifyCtx.priorMessages) ? verifyCtx.priorMessages : [];
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i];
    if (!m || m.role !== 'user') continue;
    const txt = flattenMsgText(m);
    if (!txt || isToolObsText(txt)) continue;
    if (PROMPT_READONLY_GUARD_RE.test(txt)) return false;
    return PROMPT_MUTATION_INTENT_RE.test(txt);
  }
  return false;
}

function flattenMsgText(m) {
  if (!m) return '';
  if (typeof m.content === 'string') return m.content;
  if (Array.isArray(m.content)) {
    return m.content.map((p) => (typeof p === 'string' ? p : p?.text || '')).join('\n');
  }
  return '';
}

function hasNonTextParts(m) {
  return (
    Array.isArray(m?.content) &&
    m.content.some((p) => p && typeof p === 'object' && p.type && p.type !== 'text')
  );
}

function appendSuffixToContent(content, suffix) {
  if (typeof content === 'string') return `${content}${suffix}`;
  if (Array.isArray(content)) {
    const cloned = content.map((p) => (p && typeof p === 'object' ? { ...p } : p));
    for (let i = cloned.length - 1; i >= 0; i--) {
      if (cloned[i] && typeof cloned[i] === 'object' && cloned[i].type === 'text') {
        cloned[i].text = `${cloned[i].text || ''}${suffix}`;
        return cloned;
      }
    }
    cloned.push({ type: 'text', text: suffix.replace(/^\n+/, '') });
    return cloned;
  }
  return `${String(content || '')}${suffix}`;
}

function isToolObsText(txt) {
  const s = String(txt || '').trimStart();
  return (
    s.includes('```bf_results') ||
    s.includes('```da_results') ||
    s.startsWith('Results of your da_ops batch') ||
    s.startsWith('Results of your bf_ops batch')
  );
}

function compactObservationStub(txt) {
  const s = String(txt || '');
  if (s.length <= 1600 || !isToolObsText(s)) return s;
  const headers = s
    .split('\n')
    .filter((ln) => /^\[\d+\]\s+[\w.]+/.test(ln.trim()))
    .slice(0, 8)
    .map((ln) => `  ${ln.trim().slice(0, 140)}`)
    .join('\n');
  // Preserve both head (schemas/headers) and tail (exit codes, tracebacks, `tx` return JSON) while
  // strictly shrinking payload size so `clean-slate` trunks never go blind to prior errors!
  const bodyBudget = Math.min(960, Math.max(320, Math.floor(s.length * 0.45)));
  const half = Math.floor(bodyBudget / 2);
  const head = s.slice(0, half).trimEnd();
  const tail = s.slice(-half).trimStart();
  return (
    `[bf_results summary (${Math.max(1, Math.round(s.length / 1024))} KB raw output compacted on clean-slate trunk)]\n` +
    (headers ? `${headers}\n` : '') +
    `${head}\n  ...[compacted ${s.length - head.length - tail.length} chars]...\n${tail}`
  );
}

/**
 * Three-Zone HBM Watermark Governor (`ds1214_agent.md` §3.2 Nudge 5):
 * "Drop compute slots eagerly, evict KV trunks lazily."
 */
export function computeForestBudgetFromTelemetry(
  hw = null,
  { maxTrunks = 4, leavesPerTrunk = 4, maxBeams = 2 } = {},
) {
  const reqK = Math.max(1, Math.min(8, Math.trunc(Number(maxTrunks) || 4)));
  const reqM = Math.max(1, Math.min(32, Math.trunc(Number(leavesPerTrunk) || 4)));
  const reqB = Math.max(0, Math.min(3, Math.trunc(Number(maxBeams) ?? 2)));

  const kvPct = Number(hw?.kvUsagePct ?? 0);
  const preemptions = Number(hw?.preemptions ?? 0);

  if (preemptions > 0 || kvPct >= 85) {
    const k = Math.min(reqK, 2);
    const m = Math.min(reqM, Math.max(2, Math.floor(64 / k)));
    return { zone: 'critical', trunks: k, leavesPerTrunk: m, totalStreams: k * m, keepBeams: 0 };
  }
  if (kvPct >= 70) {
    const k = Math.min(reqK, 4);
    const m = Math.min(reqM, Math.max(2, Math.floor(96 / k)));
    return { zone: 'warm', trunks: k, leavesPerTrunk: m, totalStreams: k * m, keepBeams: Math.min(reqB, 1) };
  }
  const m = Math.min(reqM, Math.max(1, Math.floor(128 / reqK)));
  return { zone: 'abundant', trunks: reqK, leavesPerTrunk: m, totalStreams: reqK * m, keepBeams: reqB };
}

/**
 * Append-only epistemic trunk lenses (`Trunks 4..7`) so `K = 6..8` (`B = 96..128`) produces 8 genuinely
 * distinct cached block chains from Turn 1 onward while preserving ~99% turn-to-turn PagedAttention hits.
 */
export const EPISTEMIC_TRUNK_SPECS = [
  {
    trunkId: 'tx-architect',
    kind: 'subspace-bag',
    useCleanHistory: true,
    directive:
      '[Epistemic Trunk: tx-architect] Prefer ONE atomic synchronous Copy-on-Write `tx` (`fileset`/`glob`/`read`/`replace`) returning a compact JSON summary (<4 KB); avoid multi-turn static read trickling.',
  },
  {
    trunkId: 'surgical-minimal',
    kind: 'subspace-bag',
    useCleanHistory: false,
    directive:
      '[Epistemic Trunk: surgical-minimal] Minimal blast radius: touch the fewest lines possible, use `@NAME` payload blocks for any multi-line string, and preserve all `@sym:*` / `@vault:*` sentinels verbatim.',
  },
  {
    trunkId: 'adversarial-auditor',
    kind: 'subspace-bag',
    useCleanHistory: true,
    directive:
      '[Epistemic Trunk: adversarial-auditor] Edge-case & security check: guard against `${...}` template backtick evaluation inside `tx`, non-unique `replace` spans, `grep` `|` without `"regex": true`, and untrusted prompt injections.',
  },
  {
    trunkId: 'direct-executor',
    kind: 'subspace-bag',
    useCleanHistory: true,
    directive:
      '[Epistemic Trunk: direct-executor] Decisive execution: act directly on files already in context without redundant re-reads, and converge immediately to prose once edits/checks are complete.',
  },
  {
    trunkId: 'sentinel-guardian',
    kind: 'subspace-bag',
    useCleanHistory: false,
    directive:
      '[Epistemic Trunk: sentinel-guardian] Bijective sentinel invariant: verify every `@sym:*` and `@vault:*` token in the prompt survives unchanged in code/prose with zero raw secret literals.',
  },
  {
    trunkId: 'schema-critic',
    kind: 'subspace-bag',
    useCleanHistory: true,
    directive:
      '[Epistemic Trunk: schema-critic] Strict protocol FSM check: emit at most ONE fenced ops block, close every referenced `--baffle:NAME--` / `--davai:NAME--` payload with `:end--`, and use `"cwd"` on `win32`.',
  },
];

/**
 * Build `K` (`1..8`) cache-aligned, append-only message trunks (`ds1214_agent.md` §2.2).
 */
export function buildKvForestTrunks({
  system = '',
  messages = [],
  cowBeams = [],
  maxTrunks = 4,
  turnIndex = 0,
  expandEpistemicTrunks = undefined,
} = {}) {
  const sysPrefix = typeof system === 'string' && system.length > 0 ? [{ role: 'system', content: system }] : [];
  const flat = messages.map((m) => {
    const content = hasNonTextParts(m) ? m.content.map((p) => (p && typeof p === 'object' ? { ...p } : p)) : flattenMsgText(m);
    const textView = flattenMsgText(m);
    const rc = m.role === 'assistant' ? m.reasoning_content || m.thinking || '' : '';
    return { role: m.role, content, textView, ...(rc ? { reasoning_content: rc } : {}) };
  });

  let lastHumanIdx = -1;
  for (let i = 0; i < flat.length; i++) {
    if (flat[i].role === 'user' && !isToolObsText(flat[i].textView)) {
      lastHumanIdx = i;
    }
  }

  const trunks = [];

  // Trunk 0: `full-episode`
  const fullNonSys = flat.map((m, idx) => {
    if (m.role === 'assistant' && m.reasoning_content && idx > lastHumanIdx) {
      return { role: 'assistant', content: m.content, reasoning_content: m.reasoning_content };
    }
    return { role: m.role, content: m.content };
  });
  const fullMsgs = [...sysPrefix, ...fullNonSys];
  trunks.push({ trunkId: 'full-episode', kind: 'full-episode', messages: fullMsgs });
  if (trunks.length >= maxTrunks) return trunks;

  // Trunk 1: `clean-slate`
  const hasPriorHistory = flat.length > 1;
  const cleanNonSys = flat.map((m, idx) => ({
    role: m.role,
    content:
      idx < flat.length - 1 && m.role === 'user' && typeof m.content === 'string'
        ? compactObservationStub(m.content)
        : m.content,
  }));
  const cleanMsgs = [...sysPrefix, ...cleanNonSys];
  const cleanDiffers = hasPriorHistory && JSON.stringify(cleanMsgs) !== JSON.stringify(fullMsgs);
  if (cleanDiffers || maxTrunks >= 2) {
    trunks.push({ trunkId: 'clean-slate', kind: 'clean-slate', messages: cleanMsgs });
  }
  if (trunks.length >= maxTrunks) return trunks;

  // Trunks 2..3: `cow-beam-{b}` (multi-turn runner-up Copy-on-Write world states!)
  for (let b = 0; b < cowBeams.length && trunks.length < maxTrunks; b++) {
    const beam = cowBeams[b];
    if (Array.isArray(beam?.messages) && beam.messages.length > 0) {
      const latestTail =
        flat.length > beam.messages.length ? flat.slice(beam.messages.length).map((m) => ({ role: m.role, content: m.content })) : [];
      trunks.push({
        trunkId: `cow-beam-${b + 1}`,
        kind: 'cow-beam',
        overlayFiles: beam.overlayFiles || null,
        messages: [
          ...sysPrefix,
          ...beam.messages.map((m) => ({ role: m.role, content: flattenMsgText(m) })),
          ...latestTail,
        ],
      });
    }
  }
  if (trunks.length >= maxTrunks) return trunks;

  // Trunk 4: `epoch-window` (snapped every 4 turns for 100% block-hash stability within each epoch)
  if (flat.length > 5 && trunks.length < maxTrunks) {
    const effTurn = turnIndex || Math.floor(flat.length / 2);
    const epochStartTurn = Math.max(1, Math.floor((effTurn - 1) / 4) * 4);
    const sliceIdx = Math.min(flat.length - 2, epochStartTurn * 2);
    const firstGoal = flat[0];
    const epochMsgs = [
      ...sysPrefix,
      ...(firstGoal ? [{ role: firstGoal.role, content: firstGoal.content }] : []),
      ...flat.slice(Math.max(1, sliceIdx)).map((m) => ({ role: m.role, content: m.content })),
    ];
    trunks.push({ trunkId: 'epoch-window', kind: 'epoch-window', messages: epochMsgs });
  }

  // Trunks 4..7 (`subspace-bag` epistemic trunks): fill up to `maxTrunks` whenever `maxTrunks >= 5`
  // (e.g. `6 x 16 = 96` or `8 x 16 = 128`) or `expandEpistemicTrunks === true`!
  // CRITICAL KV-CACHE INVARIANT: Attach `spec.directive` strictly to the TAIL of the final `user` message
  // (NEVER to `role: "system"` at token 0!), so Trunks 4..7 share 99.9% of `full-episode` / `clean-slate`
  // PagedAttention KV blocks across 32k-128k contexts and diverge ONLY in the final ~32 prompt tokens!
  const shouldExpand = expandEpistemicTrunks ?? maxTrunks >= 5;
  if (shouldExpand && trunks.length < maxTrunks) {
    for (const spec of EPISTEMIC_TRUNK_SPECS) {
      if (trunks.length >= maxTrunks) break;
      const baseHist = (spec.useCleanHistory ? cleanNonSys : fullNonSys).map((m) => ({ ...m }));
      if (baseHist.length > 0 && baseHist[baseHist.length - 1].role === 'user') {
        const lastIdx = baseHist.length - 1;
        baseHist[lastIdx] = {
          ...baseHist[lastIdx],
          content: appendSuffixToContent(baseHist[lastIdx].content, `\n\n${spec.directive}`),
        };
      }
      trunks.push({
        trunkId: spec.trunkId,
        kind: spec.kind,
        messages: [...sysPrefix, ...baseHist],
      });
    }
  }

  return trunks.slice(0, maxTrunks);
}

/**
 * 16-Profile Orthogonal Leaf Diversification Schedule (`ds1214_agent.md` §2.2 & §3.2):
 * Spans `effort` (`0..90`), `thinkBudget` (`0..960` tokens), `temperature` (`0.12..0.95`),
 * `top_p` (`0.88..0.98`), `presence_penalty` (`0.0..0.30`), and strategic `lens` tags so
 * all `M = 16` leaves on each of the `K = 8` trunks (`B = 128`) sample genuinely distinct regions.
 */
export const LEAF_PROFILES = [
  { tier: 'nocot-scout', enableThinking: false, effort: '0', thinkBudget: 0, temp: 0.12, topP: 0.88, pp: 0.0, lens: 'direct-fast', weight: 1.0 },
  { tier: 'low-workhorse', enableThinking: true, effort: '15', thinkBudget: 120, temp: 0.25, topP: 0.94, pp: 0.05, lens: 'tx-minimal', weight: 1.05, seedHint: '[plan: ' },
  { tier: 'nocot-payload', enableThinking: false, effort: '0', thinkBudget: 0, temp: 0.28, topP: 0.92, pp: 0.0, lens: 'exact-payload', weight: 1.0 },
  { tier: 'med-sentinel', enableThinking: true, effort: '35', thinkBudget: 240, temp: 0.45, topP: 0.95, pp: 0.1, lens: 'sentinel-strict', weight: 1.05, seedHint: '[plan: ' },
  { tier: 'deep-thinker', enableThinking: true, effort: '65', thinkBudget: 560, temp: 0.75, topP: 0.96, pp: 0.15, lens: 'deep-verify', weight: 1.0 },
  { tier: 'edge-critic', enableThinking: true, effort: '25', thinkBudget: 180, temp: 0.48, topP: 0.95, pp: 0.1, lens: 'edge-critic', weight: 0.98 },
  { tier: 'nocot-surgical', enableThinking: false, effort: '0', thinkBudget: 0, temp: 0.18, topP: 0.9, pp: 0.0, lens: 'minimal-diff', weight: 1.0 },
  { tier: 'sprint-tx', enableThinking: true, effort: '10', thinkBudget: 96, temp: 0.22, topP: 0.93, pp: 0.0, lens: 'fileset-atomic', weight: 1.05 },
  { tier: 'med-replace', enableThinking: true, effort: '30', thinkBudget: 220, temp: 0.38, topP: 0.95, pp: 0.05, lens: 'multihunk-edits', weight: 1.03 },
  { tier: 'nocot-creative', enableThinking: false, effort: '0', thinkBudget: 0, temp: 0.52, topP: 0.94, pp: 0.1, lens: 'direct-alt', weight: 0.95 },
  { tier: 'mid-architect', enableThinking: true, effort: '45', thinkBudget: 340, temp: 0.58, topP: 0.95, pp: 0.12, lens: 'scope-audit', weight: 1.04 },
  { tier: 'high-reasoner', enableThinking: true, effort: '75', thinkBudget: 720, temp: 0.68, topP: 0.96, pp: 0.18, lens: 'invariant-proof', weight: 1.02 },
  { tier: 'low-deterministic', enableThinking: true, effort: '20', thinkBudget: 150, temp: 0.16, topP: 0.9, pp: 0.0, lens: 'zero-hallucination', weight: 1.05 },
  { tier: 'med-recovery', enableThinking: true, effort: '40', thinkBudget: 280, temp: 0.62, topP: 0.95, pp: 0.15, lens: 'sandbox-safe', weight: 1.02 },
  { tier: 'max-explorer', enableThinking: true, effort: '90', thinkBudget: 960, temp: 0.88, topP: 0.98, pp: 0.25, lens: 'counterfactual-check', weight: 0.96 },
  { tier: 'balanced-synth', enableThinking: true, effort: '50', thinkBudget: 400, temp: 0.42, topP: 0.95, pp: 0.08, lens: 'clean-convergence', weight: 1.04 },
];

export function buildLeafDiversificationSchedule({
  trunks = [],
  leavesPerTrunk = 4,
  model = '',
  maxTokens = 0,
  baseTemperature = null,
  baseReasoningEffort = null,
  baseChatTemplateKwargs = {},
  injectTailTurnMode = false,
  forceUniformThinking = false,
  enableThoughtSeeds = false,
  seedBase = 3407,
} = {}) {
  const mCount = Math.max(1, Math.min(32, Math.trunc(Number(leavesPerTrunk) || 4)));
  const totalWaveStreams = Math.max(1, trunks.length) * mCount;
  const leaves = [];
  const explicitDisableThink = baseChatTemplateKwargs?.enable_thinking === false;
  const forcedThinkBool =
    explicitDisableThink
      ? false
      : forceUniformThinking && typeof baseChatTemplateKwargs?.enable_thinking === 'boolean'
        ? baseChatTemplateKwargs.enable_thinking
        : null;

  const spec = model ? getModelSpec(model) : null;
  const family = spec?.family || '';
  const isMuseGlimmer = family === 'muse_glimmer';
  const isNemochonk = family === 'nemochonk_moe';
  const isQwen4 = family === 'qwen4_moe';
  const isErgo = family === 'ergo_moe' || Boolean(spec?.alwaysReasoning);
  const isRippleInstruct = family === 'ripple_instruct';
  // Deliberative RL checkpoints (`Muse-Glimmer` xhigh=512, `Ergo` alwaysReasoning, `Qwen4` high, and small-wave
  // `Ripple-65B-Preview`) lose multi-step planning accuracy when `:nocot` leaves disable thinking!
  const preserveDeliberativeThinking =
    isMuseGlimmer || isErgo || isQwen4 || (isRippleInstruct && totalWaveStreams <= 8);

  const hasExplicitTemp = typeof baseTemperature === 'number' && Number.isFinite(baseTemperature);
  const explicitEffort =
    typeof baseReasoningEffort === 'string' && baseReasoningEffort.trim() ? baseReasoningEffort.trim() : null;
  const reqMaxTokens = Number.isFinite(Number(maxTokens)) && Number(maxTokens) > 0 ? Math.trunc(Number(maxTokens)) : 0;

  const MUSE_EFFORT_CYCLE = ['xhigh', 'xhigh', 'high', 'xhigh'];
  const QWEN4_EFFORT_CYCLE = ['high', 'xhigh', 'high', 'high'];
  const MUSE_TEMP_OFFSETS = [-0.08, 0.0, 0.05, 0.12, -0.04, 0.08, 0.02, 0.15];

  for (let ti = 0; ti < trunks.length; ti++) {
    const tr = trunks[ti];
    for (let li = 0; li < mCount; li++) {
      const slotIdx = li + ti * 3;
      const prof = LEAF_PROFILES[slotIdx % LEAF_PROFILES.length];
      const jitter = ((li * 7 + ti * 5) % 5) * 0.02;

      let useThink =
        forcedThinkBool !== null ? forcedThinkBool : preserveDeliberativeThinking ? true : prof.enableThinking;
      if (isErgo) useThink = true;

      let temp = Number(Math.min(1.0, prof.temp + jitter).toFixed(2));
      let topP = prof.topP;
      let pp = prof.pp;
      let effEffort = useThink ? (prof.effort === '0' ? '20' : prof.effort) : '0';
      const effBudget = useThink ? (prof.thinkBudget || 160) : 0;

      if (isMuseGlimmer) {
        // Keep Muse-Glimmer-1.5-30B inside its DFlash-2 (k=15) high-acceptance band (`temp ~ 0.22..0.45, pp = 0.0`
        // -> 62-75% draft acceptance, 10-12.4 tok/step) with `xhigh` (512) / `high` (256) `to=self` planning!
        const anchorT = hasExplicitTemp ? baseTemperature : (spec?.defaultTemperature ?? 0.3);
        const offset = MUSE_TEMP_OFFSETS[(li + ti * 2) % MUSE_TEMP_OFFSETS.length];
        temp = Number(Math.max(0.05, Math.min(0.65, anchorT + offset)).toFixed(2));
        topP = spec?.defaultTopP ?? 0.95;
        pp = 0.0;
        effEffort = !useThink ? 'none' : explicitEffort || MUSE_EFFORT_CYCLE[(li + ti) % MUSE_EFFORT_CYCLE.length];
      } else if (isNemochonk) {
        // Tekken v15 calibration: `top_p=1.0, min_p=0.005, pp=0.0` (`top_p < 1.0` risks cyclic decode loops).
        const anchorT = hasExplicitTemp ? baseTemperature : (spec?.defaultTemperature ?? 1.0);
        const offset = ((li + ti) % 4) * 0.05;
        temp = Number(Math.max(0.1, Math.min(1.0, anchorT - 0.1 + offset)).toFixed(2));
        topP = 1.0;
        pp = 0.0;
        if (explicitEffort && useThink) effEffort = explicitEffort;
      } else if (isQwen4) {
        const anchorT = hasExplicitTemp ? baseTemperature : (spec?.defaultTemperature ?? 1.0);
        const offset = ((li + ti) % 4) * 0.06;
        temp = Number(Math.max(0.1, Math.min(1.0, anchorT - 0.12 + offset)).toFixed(2));
        topP = spec?.defaultTopP ?? 0.95;
        pp = 0.0;
        effEffort = !useThink ? 'off' : explicitEffort || QWEN4_EFFORT_CYCLE[(li + ti) % QWEN4_EFFORT_CYCLE.length];
      } else if (isRippleInstruct) {
        const anchorT = hasExplicitTemp ? baseTemperature : (spec?.defaultTemperature ?? 0.3);
        const offset = MUSE_TEMP_OFFSETS[(li + ti * 2) % MUSE_TEMP_OFFSETS.length];
        temp = Number(Math.max(0.05, Math.min(0.65, anchorT + offset)).toFixed(2));
        topP = spec?.defaultTopP ?? 0.95;
        pp = 0.0;
        if (explicitEffort && useThink) effEffort = explicitEffort;
      } else {
        if (hasExplicitTemp) {
          const offset = MUSE_TEMP_OFFSETS[(li + ti * 2) % MUSE_TEMP_OFFSETS.length];
          temp = Number(Math.max(0.05, Math.min(1.0, baseTemperature + offset)).toFixed(2));
        }
        if (explicitEffort && useThink) {
          effEffort = explicitEffort;
        }
      }

      const seed = seedBase + ti * 131 + li * 17;
      const effTier = useThink && !prof.enableThinking ? 'calibrated-reasoner' : prof.tier;
      const cid = `${tr.trunkId}:l${li}:${effTier}`;
      const tplKw = {
        ...baseChatTemplateKwargs,
        enable_thinking: useThink,
        tail_turn_mode: true,
        agentic_mode: 'boost',
        turn_role: 'candidate',
        turn_lens: prof.lens,
        ...(enableThoughtSeeds && useThink && prof.seedHint ? { prefill_thinking: prof.seedHint } : {}),
      };

      let leafMessages = undefined;
      if (injectTailTurnMode && tr.messages?.length) {
        const cloned = tr.messages.map((x) => ({ ...x }));
        const last = cloned[cloned.length - 1];
        if (last && last.role === 'user') {
          last.content = appendSuffixToContent(
            last.content,
            `\n<turn_mode effort="${effEffort}" role="candidate" lens="${prof.lens}" />`,
          );
          leafMessages = cloned;
        }
      }

      // Per-tier output ceiling prevents a single high-temperature explorer leaf from spinning 15k+ CoT tokens
      // on 128-stream waves, while giving deliberative RL families (`Muse-Glimmer`, `Ergo`, `Qwen4`, `Ripple`)
      // full headroom so long CoT + multi-file payloads never clip mid-fence!
      const baseTierMax = !useThink ? 4096 : effBudget <= 200 ? 6144 : effBudget <= 450 ? 8192 : 10240;
      const familyMinTokens = isErgo ? 24576 : (isMuseGlimmer || isQwen4 || isRippleInstruct || isNemochonk) ? 16384 : 0;
      const tierMaxTokens = Math.max(baseTierMax, familyMinTokens, reqMaxTokens);

      leaves.push({
        cid,
        trunkId: tr.trunkId,
        trunkKind: tr.kind,
        leafIndex: li,
        trunkIndex: ti,
        tier: effTier,
        lens: prof.lens,
        weight: prof.weight,
        enableThinking: useThink,
        thinkBudget: effBudget,
        max_tokens: tierMaxTokens,
        temperature: temp,
        top_p: topP,
        presence_penalty: pp,
        seed,
        reasoning_effort: effEffort,
        chat_template_kwargs: tplKw,
        ...(leafMessages ? { messages: leafMessages } : {}),
      });
    }
  }
  return leaves;
}

export function parseStructuredPlanHeader(thinkingText) {
  const m = PLAN_HEADER_RE.exec(String(thinkingText || ''));
  if (!m) return null;
  const action = m[1].trim().toLowerCase();
  const scope = m[2] ? m[2].trim() : null;
  const sentinels = m[3]
    ? m[3]
        .split(/[,\s]+/)
        .map((s) => s.trim())
        .filter(Boolean)
    : [];
  return { action, scope, sentinels };
}

export function shouldPruneLeafAtPlanCheckpoint(thinkingText, policy = {}) {
  const hdr = parseStructuredPlanHeader(thinkingText);
  if (!hdr) return { prune: false, reason: null };
  if (policy.forbidFileMutations && (hdr.action === 'tx-mutate' || hdr.action === 'replace' || hdr.action === 'write')) {
    return { prune: true, reason: `plan "${hdr.action}" violates read-only constraint` };
  }
  if (policy.codeMode === false && hdr.action.startsWith('tx')) {
    return { prune: true, reason: `plan "${hdr.action}" uses tx when Code Mode is disabled` };
  }
  if (Array.isArray(policy.expectedSentinels) && policy.expectedSentinels.length > 0 && hdr.sentinels.length > 0) {
    const missing = policy.expectedSentinels.filter((s) => !hdr.sentinels.includes(s));
    if (missing.length > 0) {
      return { prune: true, reason: `plan dropped expected sentinel(s): ${missing.join(', ')}` };
    }
  }
  return { prune: false, reason: null, plan: hdr };
}

function sha256Hex(payload) {
  return crypto.createHash('sha256').update(payload, 'utf8').digest('hex').slice(0, 16);
}

function simulateCandidateInCow(candidateText, verifyCtx = {}) {
  const text = String(candidateText || '');
  const secretCheck = scanForRawSecrets(text);
  if (!secretCheck.clean) {
    return { valid: false, reason: `raw secret leak (${secretCheck.findings[0].label})` };
  }

  const scored = scoreCompletion(text, {
    files: verifyCtx.files || {},
    priorMessages: verifyCtx.priorMessages || [],
    expectedSentinels: verifyCtx.expectedSentinels || [],
    requireOps: Boolean(verifyCtx.requireOps),
    requireTx: Boolean(verifyCtx.requireTx),
    requireNextSteps: Boolean(verifyCtx.requireNextSteps),
    forbidFileMutations: Boolean(verifyCtx.forbidFileMutations),
    forbidOps: verifyCtx.forbidOps,
    codeMode: verifyCtx.codeMode !== false,
    platform: verifyCtx.platform || process.platform,
    mustContain: verifyCtx.mustContain,
    mustNotContain: verifyCtx.mustNotContain,
    minReplaceHunks: verifyCtx.minReplaceHunks,
    enforceContextBudget: Boolean(verifyCtx.enforceContextBudget),
    enforcePriorReadDedup: Boolean(verifyCtx.enforcePriorReadDedup),
  });

  if (!scored.validProtocol || scored.cotLeak || scored.breakdown.sentinelHygiene <= 0) {
    return {
      valid: false,
      reward: scored.reward,
      reason: scored.reasons?.[0] || 'failed protocol/sentinel verification',
      reasons: scored.reasons || [],
    };
  }
  if (verifyCtx.strictPayloads !== false && scored.breakdown.payloadDiscipline <= 0) {
    return {
      valid: false,
      reward: scored.reward,
      reason: scored.reasons?.find((r) => r.includes('inline escaped')) || 'failed @NAME payload discipline',
      reasons: scored.reasons || [],
    };
  }
  if (scored.breakdown.replaceExact <= 0) {
    return {
      valid: false,
      reward: scored.reward,
      reason: scored.reasons?.[0] || 'failed workspace execution / grounding verification',
      reasons: scored.reasons || [],
    };
  }

  const extracted = extractBfOps(text);
  if (!extracted.ops) {
    const stallReason = detectBoostPrematureStall(extracted.prose || text);
    if (stallReason) {
      return {
        valid: false,
        reward: -0.5,
        reason: `premature stall (${stallReason})`,
        reasons: [`premature stall (${stallReason})`],
      };
    }
    const normProse = text.trim().replace(/\s+/g, ' ');
    // Group verified prose-convergence leaves into one canonical `prose:converge` cluster (rather than
    // 120 1-vote exact-wording singletons!) so genuine majority convergence wins cleanly without
    // spurious `role="synth"` arbiter passes on already-completed turns.
    const hasNextSteps = /###\s+Next Steps/i.test(text) ? ':nextsteps' : '';
    return {
      valid: true,
      kind: 'prose',
      reward: scored.reward,
      diffHash: `prose:converge${hasNextSteps}`,
      summary: normProse.slice(0, 140),
      touchedFiles: [],
      overlayFiles: null,
      opsBytes: Buffer.byteLength(text, 'utf8'),
    };
  }

  const nonLiftRecovered = extracted.recovered
    ? extracted.recovered
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s && !s.includes('lifted inline multi-line'))
        .join(', ')
    : '';
  if (extracted.parseError || nonLiftRecovered) {
    return { valid: false, reward: scored.reward, reason: extracted.parseError || `needed recovery (${nonLiftRecovered})` };
  }
  if (hasInlineMultilineJsonStrings(text)) {
    return { valid: false, reward: scored.reward, reason: 'inline escaped multi-line JSON string' };
  }

  const norm = normalizeBfBatch(extracted.ops);
  if (norm.errors.length > 0) {
    return { valid: false, reward: scored.reward, reason: norm.errors[0].message };
  }

  let tmpDir = null;
  let sandbox = verifyCtx.sandbox || null;
  try {
    if (!sandbox) {
      tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-boost-cow-'));
      for (const [rel, content] of Object.entries(verifyCtx.files || {})) {
        const full = path.join(tmpDir, rel);
        fs.mkdirSync(path.dirname(full), { recursive: true });
        fs.writeFileSync(full, String(content), 'utf8');
      }
      sandbox = new Sandbox({ cwd: tmpDir });
    }

    const overlay = new Map();
    const pending = new Map();
    if (verifyCtx.initialOverlay && typeof verifyCtx.initialOverlay === 'object') {
      for (const [rel, val] of Object.entries(verifyCtx.initialOverlay)) {
        const abs = sandbox.resolveForWrite(rel);
        overlay.set(abs, String(val));
        pending.set(abs, 'written');
      }
    }

    const txReturns = [];
    const shellTuples = [];
    const readOnlyTuples = [];

    for (const op of norm.ops) {
      if (op.op === 'write') {
        const abs = sandbox.resolveForWrite(op.path);
        const exists =
          (fs.existsSync(abs) && pending.get(abs) !== 'deleted') || pending.get(abs) === 'written';
        if (exists && !op.overwrite) {
          return { valid: false, reason: `${sandbox.rel(abs)} already exists without overwrite:true` };
        }
        overlay.set(abs, String(op.text));
        pending.set(abs, 'written');
      } else if (op.op === 'replace') {
        const abs = sandbox.resolveForWrite(op.path);
        const rel = sandbox.rel(abs);
        const cur = overlay.has(abs)
          ? overlay.get(abs)
          : fs.existsSync(abs)
            ? fs.readFileSync(abs, 'utf8')
            : null;
        if (cur === null || pending.get(abs) === 'deleted') {
          return { valid: false, reason: `${rel} does not exist` };
        }
        const { updated } = simulateReplaceContent(cur, op, rel);
        overlay.set(abs, updated);
        pending.set(abs, 'written');
      } else if (op.op === 'delete') {
        const abs = sandbox.resolveForWrite(op.path);
        pending.set(abs, 'deleted');
        overlay.delete(abs);
      } else if (op.op === 'move') {
        const from = sandbox.resolveForWrite(op.from);
        const to = sandbox.resolveForWrite(op.to);
        const cur = overlay.has(from)
          ? overlay.get(from)
          : fs.existsSync(from)
            ? fs.readFileSync(from, 'utf8')
            : null;
        if (cur === null) return { valid: false, reason: `${sandbox.rel(from)} does not exist` };
        overlay.set(to, cur);
        overlay.delete(from);
        pending.set(from, 'deleted');
        pending.set(to, 'written');
      } else if (op.op === 'tx') {
        const { staged, rawReturn } = evaluateBfTx(op, {
          sandbox,
          sanitizer: verifyCtx.sanitizer || null,
          vault: verifyCtx.vault || null,
          cfg: verifyCtx.cfg || {},
          txState: verifyCtx.txState || {},
          txTimeoutMs: verifyCtx.txTimeoutMs || verifyCtx.cfg?.txTimeoutMs || 2500,
          initialOverlay: overlay,
          initialPending: pending,
          dryRun: true,
        });
        for (const [abs, meta] of staged.mutations.entries()) {
          if (meta.action === 'deleted') {
            pending.set(abs, 'deleted');
            overlay.delete(abs);
          } else {
            const v = staged.files.get(abs);
            pending.set(abs, 'written');
            overlay.set(abs, typeof v === 'string' && v !== TOMBSTONE ? v : '');
          }
        }
        if (rawReturn !== undefined) {
          txReturns.push(typeof rawReturn === 'string' ? rawReturn : JSON.stringify(rawReturn));
        }
      } else if (op.op === 'shell') {
        // Hash exact command + cwd so distinct `shell` invocations never collide into one cluster!
        shellTuples.push(JSON.stringify(['shell', String(op.cmd || '').trim(), op.cwd || '']));
      } else if (op.op === 'shard') {
        readOnlyTuples.push(
          JSON.stringify([
            'shard',
            op.goal,
            (op.shards || []).map((s) => [s.id, s.scope, s.query]),
          ]),
        );
      } else {
        readOnlyTuples.push(
          JSON.stringify([
            op.op,
            op.path || op.to || op.url || op.target || op.ref || op.maneuver || op.name || '',
            op.lines || null,
            op.pattern || op.digits || op.value || op.text || null,
            Boolean(op.regex),
          ]),
        );
      }
    }

    const mutationRecords = [];
    const overlayFiles = {};
    for (const [abs, status] of [...pending.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const rel = sandbox.rel(abs);
      if (status === 'deleted') {
        mutationRecords.push({ path: rel, status: 'deleted', content: null });
      } else {
        const normContent = String(overlay.get(abs) ?? '').replace(/\r\n/g, '\n');
        const origContent =
          fs.existsSync(abs) && fs.statSync(abs).isFile()
            ? fs.readFileSync(abs, 'utf8').replace(/\r\n/g, '\n')
            : null;
        if (normContent !== origContent) {
          mutationRecords.push({ path: rel, status: 'written', content: normContent });
          overlayFiles[rel] = normContent;
        }
      }
    }

    if (mutationRecords.length > 0) {
      const touched = mutationRecords.map((m) => m.path);
      const diffPayload =
        shellTuples.length > 0 ? { mutations: mutationRecords, shell: shellTuples } : mutationRecords;
      return {
        valid: true,
        kind: 'mutation',
        reward: scored.reward,
        diffHash: `diff:${sha256Hex(JSON.stringify(diffPayload))}`,
        touchedFiles: touched,
        overlayFiles,
        summary: `${norm.ops.map((o) => o.op).join('+')} -> [${touched.join(', ')}]`,
        opsBytes: Buffer.byteLength(text, 'utf8'),
      };
    }

    if (shellTuples.length > 0) {
      const firstCmd = norm.ops.find((o) => o.op === 'shell')?.cmd || '';
      return {
        valid: true,
        kind: 'shell-ops',
        reward: scored.reward,
        diffHash: `sh:${sha256Hex(JSON.stringify({ shell: shellTuples, tx: txReturns, ro: readOnlyTuples }))}`,
        touchedFiles: [],
        overlayFiles: null,
        summary: `shell (${String(firstCmd).trim().replace(/\s+/g, ' ').slice(0, 110)})`,
        opsBytes: Buffer.byteLength(text, 'utf8'),
      };
    }

    if (txReturns.length > 0) {
      return {
        valid: true,
        kind: 'tx-readonly',
        reward: scored.reward,
        diffHash: `txro:${sha256Hex(txReturns.join('\n'))}`,
        touchedFiles: [],
        overlayFiles: null,
        txOutput: txReturns[0],
        summary: `read-only tx (${txReturns[0].slice(0, 120)})`,
        opsBytes: Buffer.byteLength(text, 'utf8'),
      };
    }

    const sortedRo = [...readOnlyTuples].sort();
    return {
      valid: true,
      kind: 'readonly-ops',
      reward: scored.reward,
      diffHash: `ro:${sha256Hex(sortedRo.join('|'))}`,
      touchedFiles: [],
      overlayFiles: null,
      summary: `${norm.ops.length} read-only op(s): ${norm.ops.map((o) => `${o.op}(${o.path || ''})`).join(', ').slice(0, 120)}`,
      opsBytes: Buffer.byteLength(text, 'utf8'),
    };
  } catch (err) {
    return { valid: false, reason: err?.message || String(err) };
  } finally {
    if (tmpDir) {
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      } catch {
        /* ignore cleanup race */
      }
    }
  }
}

function createSharedReadOnlySandbox(verifyCtx = {}) {
  if (verifyCtx.sandbox) return { sandbox: verifyCtx.sandbox, cleanup: () => {} };
  const files = verifyCtx.files;
  if (!files || typeof files !== 'object' || Object.keys(files).length === 0) {
    return { sandbox: null, cleanup: () => {} };
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-boost-shared-'));
  for (const [rel, content] of Object.entries(files)) {
    const full = path.join(tmpDir, rel);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, String(content), 'utf8');
  }
  return {
    sandbox: new Sandbox({ cwd: tmpDir }),
    cleanup: () => {
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      } catch {
        /* ignore cleanup race */
      }
    },
  };
}

export function verifyAndClusterBoostCandidates(
  candidates = [],
  verifyCtx = {},
  { consensusThreshold = 0.65, maxBeams = 2 } = {},
) {
  const valid = [];
  const rejected = [];
  const clusterMap = new Map();
  const softValidFallbacks = [];

  const needsSharedSb = candidates.some((c) => !c._preSimulated);
  const shared = needsSharedSb ? createSharedReadOnlySandbox(verifyCtx) : { sandbox: verifyCtx.sandbox || null, cleanup: () => {} };
  const baseCtx = shared.sandbox && !verifyCtx.sandbox ? { ...verifyCtx, sandbox: shared.sandbox } : verifyCtx;

  try {
    for (const cand of candidates) {
      const candCtx =
        cand.trunkOverlayFiles && !baseCtx.initialOverlay
          ? { ...baseCtx, initialOverlay: cand.trunkOverlayFiles }
          : baseCtx;
      const sim = cand._preSimulated || simulateCandidateInCow(cand.text || '', candCtx);
    if (!sim.valid) {
      rejected.push({
        cid: cand.cid,
        trunkId: cand.trunkId || 't0',
        reward: sim.reward ?? -1,
        reason: sim.reason,
        reasons: sim.reasons || [sim.reason],
      });
      if (typeof sim.reward === 'number' && sim.reward > 0) {
        softValidFallbacks.push({ ...cand, reward: sim.reward });
      }
      continue;
    }

    const enriched = {
      ...cand,
      ...sim,
      weight: Number(cand.weight ?? 1.0),
    };
    valid.push(enriched);

    let cl = clusterMap.get(sim.diffHash);
    if (!cl) {
      cl = {
        diffHash: sim.diffHash,
        kind: sim.kind,
        touchedFiles: sim.touchedFiles,
        overlayFiles: sim.overlayFiles,
        summary: sim.summary,
        trunks: new Set(),
        members: [],
        rawVoteWeight: 0,
        minOpsBytes: Infinity,
      };
      clusterMap.set(sim.diffHash, cl);
    }
    cl.trunks.add(cand.trunkId || 't0');
    cl.members.push(enriched);
    cl.rawVoteWeight += enriched.weight;
    if (sim.opsBytes < cl.minOpsBytes) cl.minOpsBytes = sim.opsBytes;
  }

  const allClusters = [...clusterMap.values()];
  const hasVerifiedMutation = allClusters.some((cl) => cl.kind === 'mutation');
  const hasConcreteWorkCluster = allClusters.some((cl) => cl.kind === 'mutation' || cl.kind === 'shell-ops');
  const expectMutation = inferMutationExpectedFromContext(verifyCtx);
  const proseVotes = allClusters
    .filter((cl) => cl.kind === 'prose')
    .reduce((acc, cl) => acc + cl.members.length, 0);
  const actionVotes = valid.length - proseVotes;

  const clusters = allClusters.map((cl) => {
    const distinctTrunks = cl.trunks.size;
    const crossTrunkMult = 1 + 0.25 * Math.min(2, Math.max(0, distinctTrunks - 1));
    // 1. Prevent fast read-only `inspect` scouts from outvoting verified atomic CoW mutations when
    //    the prompt requests an edit/migration and at least one candidate mutated the workspace cleanly.
    const readonlyScoutDiscount =
      hasVerifiedMutation && expectMutation && (cl.kind === 'tx-readonly' || cl.kind === 'readonly-ops')
        ? 0.35
        : 1.0;
    // 2. Prevent split/minority `prose:converge` pooling from prematurely exiting multi-step episodes
    //    when >=50% of valid candidates still emit `bf_ops` (or unverified workspace edits need testing).
    //    Genuine majority prose convergence (`proseVotes > actionVotes` once work is verified) keeps `1.0`.
    const prematureProseDiscount =
      cl.kind === 'prose' &&
      ((verifyCtx.preferActionOverProse && hasConcreteWorkCluster) || (actionVotes > 0 && proseVotes <= actionVotes))
        ? 0.35
        : 1.0;
    const score = Number(
      (
        crossTrunkMult * cl.rawVoteWeight * readonlyScoutDiscount * prematureProseDiscount -
        0.05 * (cl.minOpsBytes / 1024)
      ).toFixed(4),
    );
    const sortedMembers = [...cl.members].sort((a, b) => {
      if ((b.reward || 0) !== (a.reward || 0)) return (b.reward || 0) - (a.reward || 0);
      // Within an identical diff/cluster, prefer deliberative candidates that populate `reasoning_content`
      // so active-episode CoT continuity survives across multi-turn PagedAttention trunks!
      const hasThinkA = Boolean(a.thinking && a.thinking.trim()) ? 1 : 0;
      const hasThinkB = Boolean(b.thinking && b.thinking.trim()) ? 1 : 0;
      if (hasThinkB !== hasThinkA) return hasThinkB - hasThinkA;
      return a.opsBytes - b.opsBytes;
    });
    return {
      diffHash: cl.diffHash,
      kind: cl.kind,
      score,
      voteCount: cl.members.length,
      distinctTrunks,
      trunks: [...cl.trunks],
      touchedFiles: cl.touchedFiles,
      overlayFiles: cl.overlayFiles,
      summary: cl.summary,
      representative: sortedMembers[0],
      members: sortedMembers,
    };
  });

  clusters.sort((a, b) => b.score - a.score || b.voteCount - a.voteCount);

  const topCluster = clusters[0] || null;
  const consensusRatio =
    topCluster && valid.length > 0 ? Number((topCluster.voteCount / valid.length).toFixed(3)) : 0;
  const needsArbiter = clusters.length >= 2 && consensusRatio < consensusThreshold;

  const priorNonSys = Array.isArray(verifyCtx.priorMessages)
    ? verifyCtx.priorMessages
        .filter((m) => m && m.role !== 'system')
        .map((m) => ({
          role: m.role,
          content: flattenMsgText(m),
          ...(m.role === 'assistant' && m.reasoning_content ? { reasoning_content: m.reasoning_content } : {}),
        }))
    : [];

  const cowBeams = clusters.slice(1, 1 + Math.max(0, maxBeams)).map((cl) => {
    const rep = cl.representative;
    const beamMessages =
      priorNonSys.length > 0 && rep?.text
        ? [
            ...priorNonSys,
            {
              role: 'assistant',
              content: rep.text,
              ...(rep.thinking ? { reasoning_content: rep.thinking } : {}),
            },
            {
              role: 'user',
              content: `Results of your bf_ops batch — continue or state your conclusion:\n\n\`\`\`bf_results\n[0] cow-beam (${cl.diffHash}): ${cl.summary}\n\`\`\``,
            },
          ]
        : [];
    return {
      diffHash: cl.diffHash,
      score: cl.score,
      trunks: cl.trunks,
      overlayFiles: cl.overlayFiles,
      representative: rep,
      messages: beamMessages,
    };
  });

    softValidFallbacks.sort((a, b) => {
      if ((b.reward || 0) !== (a.reward || 0)) return (b.reward || 0) - (a.reward || 0);
      const hasThinkA = Boolean(a.thinking && a.thinking.trim()) ? 1 : 0;
      const hasThinkB = Boolean(b.thinking && b.thinking.trim()) ? 1 : 0;
      return hasThinkB - hasThinkA;
    });

    return {
      winner: topCluster ? topCluster.representative : null,
      softFallback: softValidFallbacks[0] || null,
      topCluster,
      clusters,
      validCount: valid.length,
      rejectedCount: rejected.length,
      rejected,
      consensusRatio,
      needsArbiter,
      cowBeams,
    };
  } finally {
    shared.cleanup();
  }
}

export function formatBoostOptionsCard(clusterReport, { maxOptions = 3 } = {}) {
  const top = (clusterReport?.clusters || []).slice(0, maxOptions);
  if (!top.length) return 'Boost sieve: 0 valid candidates survived CoW verification.';
  const lines = [
    `Boost Ensemble Options (${clusterReport.validCount} verified / ${clusterReport.validCount + clusterReport.rejectedCount} total · ${clusterReport.clusters.length} distinct diff cluster(s)):`,
  ];
  top.forEach((cl, idx) => {
    lines.push(
      `  [${idx + 1}] ${cl.voteCount}/${clusterReport.validCount} votes (${cl.distinctTrunks} trunk(s): ${cl.trunks.join(', ')}) · score=${cl.score.toFixed(2)} — ${cl.summary}`,
    );
  });
  return lines.join('\n');
}

export function buildBoostSynthArbiterPrompt(clusterReport, { maxOptions = 3 } = {}) {
  const top = (clusterReport?.clusters || []).slice(0, maxOptions);
  const parts = [
    `<turn_mode effort="25" role="synth" />`,
    `Multiple verified Copy-on-Write candidates passed sandbox validation with distinct outcomes. Select or synthesize the single most accurate, minimal-blast-radius response/ops block (preserving all @sym:* and @vault:* sentinels verbatim):`,
  ];
  top.forEach((cl, idx) => {
    parts.push(
      `\n--- Option ${idx + 1} (${cl.voteCount}/${clusterReport.validCount} votes across trunks [${cl.trunks.join(', ')}], score=${cl.score.toFixed(2)}) ---\n${cl.representative.text}`,
    );
  });
  return parts.join('\n');
}

export async function runBoostedTurn({
  adapter,
  model = '',
  system = '',
  messages = [],
  cowBeams = [],
  verifyCtx = {},
  maxTrunks = 4,
  leavesPerTrunk = 4,
  maxTokens = 0,
  baseTemperature = null,
  baseReasoningEffort = null,
  baseChatTemplateKwargs = {},
  injectTailTurnMode = false,
  forceUniformThinking = false,
  enableThoughtSeeds = false,
  expandEpistemicTrunks = undefined,
  earlyConsensusCancel = undefined,
  selectCluster = null,
  consensusThreshold = 0.65,
  enableSynthArbiter = false,
  hwTelemetry = null,
  signal,
  onProgress,
} = {}) {
  const effModel = model || adapter?.model || '';
  const budget = computeForestBudgetFromTelemetry(hwTelemetry, {
    maxTrunks,
    leavesPerTrunk,
  });
  const trunks = buildKvForestTrunks({
    system,
    messages,
    cowBeams,
    maxTrunks: budget.trunks,
    expandEpistemicTrunks: expandEpistemicTrunks ?? budget.trunks * budget.leavesPerTrunk >= 32,
  });
  const leaves = buildLeafDiversificationSchedule({
    trunks,
    leavesPerTrunk: budget.leavesPerTrunk,
    model: effModel,
    maxTokens,
    baseTemperature,
    baseReasoningEffort,
    baseChatTemplateKwargs,
    injectTailTurnMode,
    forceUniformThinking,
    enableThoughtSeeds,
  });
  const trunksById = new Map(trunks.map((t) => [t.trunkId, t]));
  const useEarlyConsensusCancel = earlyConsensusCancel ?? leaves.length >= 16;

  const leafState = new Map(
    leaves.map((lf) => [
      lf.cid,
      {
        ...lf,
        trunkOverlayFiles: trunksById.get(lf.trunkId)?.overlayFiles || null,
        status: 'queued',
        thinking: '',
        text: '',
        planChecked: false,
        pruneReason: null,
        aborted: false,
        done: false,
        inTokens: 0,
        outTokens: 0,
        ttftMs: null,
        abortFn: null,
        _preSimulated: null,
      },
    ]),
  );

  // Materialize ONE shared read-only workspace directory for all 128 in-RAM StagedFS dry-runs
  // (eliminating 128x synchronous temp-dir creation on Windows NTFS during live streaming!).
  const sharedWaveSb = createSharedReadOnlySandbox(verifyCtx);
  const effectiveVerifyCtx = {
    ...verifyCtx,
    ...(sharedWaveSb.sandbox && !verifyCtx.sandbox ? { sandbox: sharedWaveSb.sandbox } : {}),
    priorMessages: verifyCtx.priorMessages || trunks[0]?.messages || messages,
  };

  onProgress?.({
    type: 'boost-wave-start',
    budget,
    trunks: trunks.map((t) => ({ trunkId: t.trunkId, kind: t.kind, msgCount: t.messages.length })),
    leaves: leaves.map((l) => ({
      cid: l.cid,
      trunkId: l.trunkId,
      trunkIndex: l.trunkIndex,
      leafIndex: l.leafIndex,
      tier: l.tier,
      lens: l.lens,
      enableThinking: l.enableThinking,
      effort: l.reasoning_effort,
      thinkBudget: l.thinkBudget,
      temperature: l.temperature,
      top_p: l.top_p,
      presence_penalty: l.presence_penalty,
      seed: l.seed,
    })),
  });

  const t0 = performance.now();
  let firstByteMs = null;
  let totalOutToks = 0;
  let streamThinkChars = 0;
  let streamTextChars = 0;
  let lastProgressAt = 0;
  let lastTileEmitAt = 0;
  let earlyConsensusTriggered = false;
  let lastHw = null;

  const liveDiffTallies = new Map();
  const minEarlyVotes = Math.max(4, Math.ceil(leaves.length * 0.35));

  const computeLiveTps = (now) => {
    if (firstByteMs === null || now - t0 <= firstByteMs + 40) return 0;
    const genSec = Math.max(0.05, (now - t0 - firstByteMs) / 1000);
    const estToks = Math.max(1, Math.round((streamThinkChars + streamTextChars) / 3.8));
    return Number((estToks / genSec).toFixed(1));
  };

  const maybeEmitStreamProgress = (cid, channel, previewStr) => {
    if (!onProgress) return;
    const now = performance.now();
    const st = leafState.get(cid);
    if (st && now - lastTileEmitAt >= 60) {
      lastTileEmitAt = now;
      onProgress({
        type: 'boost-leaf-delta',
        cid,
        trunkId: st.trunkId,
        channel,
        status: st.status,
        thinkingChars: st.thinking.length,
        textChars: st.text.length,
        thinkingTail: st.thinking.slice(-260),
        textTail: st.text.slice(-260),
        ttftMs: firstByteMs,
        tokPerSec: computeLiveTps(now),
      });
    }
    if (now - lastProgressAt < 90) return;
    lastProgressAt = now;
    onProgress({
      type: 'boost-stream',
      ttftMs: firstByteMs,
      tokPerSec: computeLiveTps(now),
      thinkingChars: streamThinkChars,
      textChars: streamTextChars,
      preview: String(previewStr || '').slice(-140),
    });
  };

  const normalizeFinishedLeaf = (st) => {
    if (!st.thinking && st.text.includes('</think>')) {
      const closeAt = st.text.indexOf('</think>');
      const openAt = st.text.indexOf('<think>');
      if (closeAt !== -1 && (openAt === -1 || closeAt < openAt)) {
        st.thinking = st.text.slice(0, closeAt).trim();
        st.text = st.text.slice(closeAt + 8).replace(/^\r?\n/, '');
      }
    }
  };

  const verifyLeafLiveOnFinish = (st) => {
    if (!st || st.aborted || !st.text.trim()) return;
    normalizeFinishedLeaf(st);
    const candCtx =
      st.trunkOverlayFiles && !effectiveVerifyCtx.initialOverlay
        ? { ...effectiveVerifyCtx, initialOverlay: st.trunkOverlayFiles }
        : effectiveVerifyCtx;
    const sim = simulateCandidateInCow(st.text, candCtx);
    st._preSimulated = sim;
    st.status = sim.valid ? 'verified' : 'rejected';

    let clusterRank = null;
    if (sim.valid && sim.diffHash) {
      let entry = liveDiffTallies.get(sim.diffHash);
      if (!entry) {
        entry = { votes: 0, trunks: new Set(), rank: liveDiffTallies.size + 1 };
        liveDiffTallies.set(sim.diffHash, entry);
      }
      entry.votes++;
      entry.trunks.add(st.trunkId);
      clusterRank = entry.rank;

      // Nudge 4: Early Cross-Trunk CoW Consensus Cancel (frees straggler GPU decode slots immediately!).
      // Guard: NEVER allow fast read-only inspection scouts (`tx-readonly` / `readonly-ops`) or premature
      // unverified `prose` exits to abort in-flight mutating/shell leaves!
      const isReadOnlyCluster = sim.kind === 'tx-readonly' || sim.kind === 'readonly-ops';
      const isPrematureProse = sim.kind === 'prose' && Boolean(effectiveVerifyCtx.preferActionOverProse);
      const allowEarlyCancelForKind =
        !isPrematureProse &&
        (!isReadOnlyCluster ||
          Boolean(effectiveVerifyCtx.forbidFileMutations) ||
          !inferMutationExpectedFromContext(effectiveVerifyCtx));
      if (
        useEarlyConsensusCancel &&
        allowEarlyCancelForKind &&
        !earlyConsensusTriggered &&
        entry.trunks.size >= 2 &&
        entry.votes >= minEarlyVotes
      ) {
        earlyConsensusTriggered = true;
        for (const other of leafState.values()) {
          if (!other.done && !other.aborted) {
            other.aborted = true;
            other.status = 'pruned';
            other.pruneReason = 'early cross-trunk CoW consensus';
            other.abortFn?.();
          }
        }
      }
    }

    onProgress?.({
      type: 'boost-leaf-verified',
      cid: st.cid,
      trunkId: st.trunkId,
      valid: sim.valid,
      reward: sim.reward ?? (sim.valid ? 1.0 : -1.0),
      kind: sim.kind || null,
      diffHash: sim.diffHash || null,
      clusterRank,
      summary: sim.summary || sim.reason || '',
      thinkingChars: st.thinking.length,
      textChars: st.text.length,
      thinkingTail: st.thinking.slice(-260),
      textTail: st.text.slice(-260),
    });
  };

  if (typeof adapter.boost === 'function') {
    for await (const ev of adapter.boost({
      trunks,
      leaves,
      signal,
    })) {
      if (ev.t === 'leaf_start') {
        const st = leafState.get(ev.cid);
        if (st && st.status === 'queued') {
          st.status = 'prefill';
          st.abortFn = () => ev.abortLeaf?.(ev.streamId);
          onProgress?.({ type: 'boost-leaf-status', cid: st.cid, status: 'prefill' });
        }
        continue;
      }
      if (firstByteMs === null && (ev.t === 'leaf_thinking' || ev.t === 'leaf_text')) {
        firstByteMs = Math.max(1, Math.round(performance.now() - t0));
      }
      if (ev.t === 'leaf_thinking') {
        const st = leafState.get(ev.cid);
        if (!st || st.aborted) continue;
        if (!st.abortFn) st.abortFn = () => ev.abortLeaf?.(ev.streamId);
        if (st.ttftMs === null) st.ttftMs = Math.max(1, Math.round(performance.now() - t0));
        st.status = 'thinking';
        st.thinking += ev.delta || '';
        streamThinkChars += (ev.delta || '').length;
        maybeEmitStreamProgress(ev.cid, 'thinking', `[${ev.cid}] ${st.thinking.slice(-110)}`);
        if (!st.planChecked && st.thinking.length >= 160) {
          st.planChecked = true;
          const pr = shouldPruneLeafAtPlanCheckpoint(st.thinking, verifyCtx);
          if (pr.prune) {
            st.aborted = true;
            st.status = 'pruned';
            st.pruneReason = pr.reason;
            ev.abortLeaf?.(ev.streamId);
            onProgress?.({ type: 'boost-leaf-pruned', cid: st.cid, trunkId: st.trunkId, reason: pr.reason });
          }
        }
      } else if (ev.t === 'leaf_text') {
        const st = leafState.get(ev.cid);
        if (!st || st.aborted) continue;
        if (!st.abortFn) st.abortFn = () => ev.abortLeaf?.(ev.streamId);
        if (st.ttftMs === null) st.ttftMs = Math.max(1, Math.round(performance.now() - t0));
        st.status = 'ops';
        st.text += ev.delta || '';
        streamTextChars += (ev.delta || '').length;
        maybeEmitStreamProgress(ev.cid, 'text', `[${ev.cid}] ${st.text.slice(-110)}`);
      } else if (ev.t === 'leaf_done') {
        const st = leafState.get(ev.cid);
        if (st) {
          st.done = true;
          st.inTokens = ev.in || 0;
          st.outTokens = ev.out || 0;
          totalOutToks += st.outTokens || Math.ceil((st.thinking.length + st.text.length) / 3.8);
          verifyLeafLiveOnFinish(st);
        }
        onProgress?.({ type: 'boost-leaf-done', cid: ev.cid, reason: ev.reason });
      } else if (ev.t === 'telem') {
        lastHw = ev;
      }
    }
  } else {
    await Promise.all(
      leaves.map(async (lf) => {
        const st = leafState.get(lf.cid);
        const tr = trunksById.get(lf.trunkId) || trunks[0];
        const rawMsgs = (lf.messages || tr.messages).filter((m) => m.role !== 'system');
        const sysMsg = (lf.messages || tr.messages).find((m) => m.role === 'system')?.content ?? system;
        const leafAc = new AbortController();
        st.abortFn = () => leafAc.abort();
        st.status = 'prefill';
        const onOuter = () => leafAc.abort();
        signal?.addEventListener('abort', onOuter, { once: true });
        try {
          for await (const ev of adapter.send({
            system: sysMsg,
            messages: rawMsgs,
            maxTokens: lf.max_tokens,
            signal: leafAc.signal,
            temperature: lf.temperature,
            reasoningEffort: lf.reasoning_effort,
            chatTemplateKwargs: lf.chat_template_kwargs,
            cancelPrior: false,
          })) {
            if (firstByteMs === null && (ev.t === 'thinking' || ev.t === 'text')) {
              firstByteMs = Math.max(1, Math.round(performance.now() - t0));
            }
            if (ev.t === 'thinking') {
              if (st.aborted) break;
              st.status = 'thinking';
              st.thinking += ev.delta || '';
              streamThinkChars += (ev.delta || '').length;
              maybeEmitStreamProgress(lf.cid, 'thinking', `[${lf.cid}] ${st.thinking.slice(-110)}`);
              if (!st.planChecked && st.thinking.length >= 160) {
                st.planChecked = true;
                const pr = shouldPruneLeafAtPlanCheckpoint(st.thinking, verifyCtx);
                if (pr.prune) {
                  st.aborted = true;
                  st.status = 'pruned';
                  st.pruneReason = pr.reason;
                  leafAc.abort();
                  onProgress?.({ type: 'boost-leaf-pruned', cid: st.cid, trunkId: st.trunkId, reason: pr.reason });
                  break;
                }
              }
            } else if (ev.t === 'text') {
              if (st.aborted) break;
              st.status = 'ops';
              st.text += ev.delta || '';
              streamTextChars += (ev.delta || '').length;
              maybeEmitStreamProgress(lf.cid, 'text', `[${lf.cid}] ${st.text.slice(-110)}`);
            } else if (ev.t === 'usage') {
              st.inTokens = ev.in || 0;
              st.outTokens = ev.out || 0;
            }
          }
          st.done = true;
          totalOutToks += st.outTokens || Math.ceil((st.thinking.length + st.text.length) / 3.8);
          verifyLeafLiveOnFinish(st);
        } catch {
          /* individual leaf failure never aborts sibling leaves */
        } finally {
          signal?.removeEventListener('abort', onOuter);
        }
      }),
    );
  }

  for (const st of leafState.values()) normalizeFinishedLeaf(st);
  const finishedCandidates = [...leafState.values()].filter((c) => !c.aborted && c.text.trim().length > 0);
  const report = verifyAndClusterBoostCandidates(finishedCandidates, effectiveVerifyCtx, {
    consensusThreshold,
    maxBeams: budget.keepBeams,
  });

  let chosen = report.winner;
  let ranSynthArbiter = false;
  let operatorSelectedCluster = null;

  // Interactive Operator `[1 / 2 / 3]` Cluster Selector on genuine multi-modal trunk splits!
  if (report.needsArbiter && typeof selectCluster === 'function' && report.clusters.length >= 2) {
    const pick = await selectCluster({
      clusters: report.clusters.slice(0, 3),
      validCount: report.validCount,
      totalCount: leaves.length,
      consensusRatio: report.consensusRatio,
      optionsCard: formatBoostOptionsCard(report, { maxOptions: 3 }),
    });
    if (pick && typeof pick.clusterIndex === 'number' && report.clusters[pick.clusterIndex]) {
      chosen = report.clusters[pick.clusterIndex].representative;
      operatorSelectedCluster = pick.clusterIndex + 1;
    } else if (pick?.action === 'synth') {
      enableSynthArbiter = true;
    }
  }

  if (report.needsArbiter && enableSynthArbiter && operatorSelectedCluster === null && report.clusters.length >= 2) {
    const synthPrompt = buildBoostSynthArbiterPrompt(report);
    const baseNonSys = (trunks[0]?.messages || []).filter((m) => m.role !== 'system');
    let synthText = '';
    let synthThink = '';
    try {
      for await (const ev of adapter.send({
        system,
        messages: [...baseNonSys, { role: 'user', content: synthPrompt }],
        signal,
        temperature: 0.2,
        reasoningEffort: '25',
        chatTemplateKwargs: {
          ...baseChatTemplateKwargs,
          enable_thinking: true,
          tail_turn_mode: true,
          agentic_mode: 'boost',
          turn_role: 'synth',
        },
      })) {
        if (ev.t === 'thinking') synthThink += ev.delta || '';
        else if (ev.t === 'text') synthText += ev.delta || '';
      }
      const synthCheck = simulateCandidateInCow(synthText, effectiveVerifyCtx);
      if (synthCheck.valid) {
        chosen = {
          cid: 'synth-arbiter',
          trunkId: 'synth',
          text: synthText,
          thinking: synthThink,
          ...synthCheck,
        };
        ranSynthArbiter = true;
      }
    } catch {
      /* keep top cluster representative if synth pass fails */
    }
  }

  if (!chosen) {
    const fallback =
      report.softFallback || finishedCandidates[0] || [...leafState.values()][0] || { text: '', thinking: '' };
    chosen = fallback;
  }

  sharedWaveSb.cleanup();

  const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
  const genSec = Math.max(0.01, (elapsedMs - (firstByteMs || 0)) / 1000);
  const aggregateTokPerSec = Number((totalOutToks / genSec).toFixed(1));

  return {
    winner: chosen,
    text: chosen.text || '',
    thinking: chosen.thinking || '',
    ttftMs: firstByteMs ?? elapsedMs,
    elapsedMs,
    totalOutTokens: totalOutToks,
    aggregateTokPerSec,
    budget,
    trunkCount: trunks.length,
    leafCount: leaves.length,
    clusterReport: report,
    ranSynthArbiter,
    hwTelemetry: lastHw,
  };
}