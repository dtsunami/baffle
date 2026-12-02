/**
 * `baffle forge distill` — Sovereign Modal Multi-Teacher Perturbation & Best-of-K Synthesizer (`src/forge/distill.js`).
 *
 * Keeps 100% of prompt seeds and model completions inside sovereign ephemeral Modal containers
 * (`0` third-party SaaS routers, `0` prompt retention) while turning public HF agentic/coding/chat
 * datasets + local JSONL seeds into:
 *   1. `sft_distilled.jsonl` — verified, sentinel-scrubbed, style-diversified ChatML + `bf_ops` SFT rows
 *   2. `dpo_distilled.jsonl` — natural on-distribution `chosen` vs. `rejected` pairs whenever Teacher A
 *      passes verification (`bf_ops` payload discipline, conciseness, constraint adherence) and Teacher B
 *      drifts (inline JSON escaping, vendor `<tool_call>` bleed, waffle/hesitation, or run-on)!
 *
 * Core Pipeline:
 *   1. **Pull + Translate (`baffle_modal/forge_distill.py` CPU stage or local `.jsonl`):**
 *      Streams curated slices from HuggingFace (`Salesforce/xlam-function-calling-60k`,
 *      `voxozi/agentforge-multiturn-toolcall`, `pyromind/agentic-tool-call-dataset-12k`,
 *      `allenai/tulu-3-sft-mixture`, `HuggingFaceTB/smoltalk`, `nvidia/Nemotron-SFT-Agentic-v2`, etc.)
 *      and translates any vendor `<tool_call>` / OpenAI `tool_calls` schemas into clean `bf_ops` tasks
 *      or pure ChatML dialogues!
 *   2. **Deterministic Perturbation (`perturbSeedPrompt`):**
 *      Mutates public prompts BEFORE teacher generation so Ripple-65B learns generalizable structure
 *      rather than memorizing public benchmark phrasings:
 *        - Persona / system-prompt rotation (terse CLI engineer, zero-fluff pair programmer, security-first
 *          sentinel auditor, direct explainer).
 *        - `@sym:*` / `@vault:*` sentinel injection into realistic URLs, emails, and secret placeholders.
 *        - `bf_ops` workspace grounding (wrapping coding/file tasks in a realistic workspace + `bf_ops`
 *          protocol spec so teachers emit real `--baffle:NAME--` payload blocks!).
 *        - Constraint / edge-case twist (e.g. streaming/backpressure, strict error handling, zero external deps,
 *          concise complexity analysis).
 *   3. **Multi-Model Sovereign Modal vLLM Batch Fan-Out (`K` Teachers -> Best-of-`K` + Free `cDPO`):**
 *      Runs sequential or parallel high-throughput `vLLM` offline/async batch sweeps on Modal
 *      (e.g. `deepseek-v4.1-flash`, `arex-2` / `qwen3.8-27b`, `qwen3.8-flash-next`, `inkling-2-mini`)
 *      at `32–128` concurrent sequences per GPU container (`10–30x` cheaper per token than interactive HTTP!),
 *      ranks all `K` teacher completions with `rankDistillCandidates()`, keeps the best as SFT `chosen`,
 *      and pairs lower-scoring runners-up as natural `dpo_distilled.jsonl` negatives!
 */
import crypto from 'node:crypto';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { buildBaffleSystemPrompt } from '../harness/prompt.js';
import { stripResidualThinkTags } from '../harness/loop.js';
import { extractBfOps } from '../harness/parser.js';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { resolveModalRunner, resolveHfModelId, discoverLocalHfToken } from '../baffle/modal_ephemeral.js';
import { defaultGpuForModel } from '../baffle/model_specs.js';
import {
  setModalPythonCmd,
  trackModalChildPid,
  untrackModalChildPid,
  trackModalAppId,
  untrackModalAppId,
} from '../baffle/modal_reaper.js';
import { resolveBaffleHome } from '../session/bootstrap.js';
import { scoreCompletion, VENDOR_TOOL_BLEED_RE } from './verifier.js';
import { canonicalizeMultilinePayloads, hashConversationMessages } from './dataset.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DISTILL_SCRIPT = path.resolve(HERE, '..', '..', 'baffle_modal', 'forge_distill.py');

/**
 * Curated open-source HF dataset presets (`--preset <agentic|general|balanced>` or `--hf <repo[:limit]>`).
 */
export const DISTILL_DATASET_PRESETS = {
  // Fast high-signal mix for teaching ChatML + error recovery + coding + general instruction following
  balanced: [
    { repo: 'HuggingFaceTB/smoltalk', config: 'all', split: 'train', weight: 0.35, kind: 'chat' },
    { repo: 'allenai/tulu-3-sft-mixture', config: null, split: 'train', weight: 0.35, kind: 'general' },
    { repo: 'Salesforce/xlam-function-calling-60k', config: null, split: 'train', weight: 0.15, kind: 'tool' },
    { repo: 'voxozi/agentforge-multiturn-toolcall', config: null, split: 'train', weight: 0.15, kind: 'agentic' },
  ],
  // Heavy agentic + multi-turn error-recovery + coding mix
  agentic: [
    { repo: 'voxozi/agentforge-multiturn-toolcall', config: null, split: 'train', weight: 0.30, kind: 'agentic' },
    { repo: 'pyromind/agentic-tool-call-dataset-12k', config: null, split: 'train', weight: 0.25, kind: 'agentic' },
    { repo: 'Salesforce/xlam-function-calling-60k', config: null, split: 'train', weight: 0.25, kind: 'tool' },
    { repo: 'allenai/tulu-3-sft-mixture', config: null, split: 'train', weight: 0.20, kind: 'general' },
  ],
  // Pure general SFT + reasoning + coding (replaces missing midtraining on a raw Base model)
  general: [
    { repo: 'allenai/tulu-3-sft-mixture', config: null, split: 'train', weight: 0.55, kind: 'general' },
    { repo: 'HuggingFaceTB/smoltalk', config: 'all', split: 'train', weight: 0.45, kind: 'chat' },
  ],
};

/**
 * Sovereign Modal teacher pool presets (`--teachers <fast|diverse|model1,model2>`).
 * Every model runs 100% inside your own ephemeral Modal container (`baffle-hf-cache`).
 */
export const SOVEREIGN_TEACHER_POOLS = {
  // Single-GPU Blackwell speed demons (~$3-6/hr, 64-way continuous batching in vLLM!)
  fast: [
    { model: 'BAAI/AREX-2', gpu: '1xb200' },
    { model: 'thinkingmachines/Inkling-2-Mini', gpu: '1xb200' },
  ],
  // Frontier DeepSeek-V4.1-Flash + Qwen3.8/AREX-2 + Inkling-2-Mini architectural diversity!
  diverse: [
    { model: 'deepseek-ai/DeepSeek-V4.1-Flash-1017', gpu: '4xh100' },
    { model: 'BAAI/AREX-2', gpu: '1xb200' },
    { model: 'thinkingmachines/Inkling-2-Mini', gpu: '1xb200' },
  ],
  // Pure DeepSeek-V4.1-Flash multi-sample (temperature/seed diversity on 1 warm cluster)
  deepseek: [{ model: 'deepseek-ai/DeepSeek-V4.1-Flash-1017', gpu: '4xh100' }],
};

const CHAT_PERSONAS = [
  'You are a concise, senior systems engineer. Skip preamble and filler; give exact, idiomatic solutions and state assumptions in one sentence when needed.',
  'You are a direct, clear technical assistant. Answer accurately using clean Markdown and concrete examples without restating the user prompt.',
  'You are a security-conscious software architect. Preserve any `@vault:*` or `@sym:*` sentinel tokens verbatim and never invent placeholder credentials.',
  'You are a pragmatic pair programmer. Lead with the working code or direct answer, followed by brief trade-off notes only where non-obvious.',
];

const CODE_PERTURB_TWISTS = [
  'Keep zero unnecessary third-party dependencies and handle malformed/empty inputs cleanly.',
  'Include concise inline edge-case handling (timeouts, partial reads, or boundary values) without bloating the code.',
  'Write clean, modular functions with clear types/signatures and a brief complexity note at the end.',
  'Ensure any configuration endpoints or credentials preserve `@sym:*` / `@vault:*` sentinels verbatim if referenced.',
];

const WORKSPACE_TEMPLATES = [
  {
    cwd: '/workspace/service-api',
    files: ['src/router.js', 'src/config.js', 'src/handler.js', 'test/router.test.js'],
  },
  {
    cwd: '/workspace/data-pipeline',
    files: ['pipeline/ingest.py', 'pipeline/transform.py', 'pyproject.toml', 'tests/test_ingest.py'],
  },
  {
    cwd: '/workspace/edge-worker',
    files: ['src/index.ts', 'src/auth.ts', 'package.json', 'test/auth.spec.ts'],
  },
];

function deterministicPick(arr, seedStr, salt = '') {
  const digest = crypto.createHash('sha256').update(`${seedStr}:${salt}`).digest();
  return arr[digest.readUInt32LE(0) % arr.length];
}

function deterministicFloat(seedStr, salt = '') {
  const digest = crypto.createHash('sha256').update(`${seedStr}:${salt}`).digest();
  return digest.readUInt32LE(0) / 0xffffffff;
}

const SLOP_PHRASES_RE =
  /\b(?:certainly!|sure thing!|i'd be happy to|as an ai language model|let's delve into|here is a comprehensive)\b/i;

/**
 * Deterministically perturb a raw seed conversation/prompt so the teacher pool generates fresh,
 * non-memorized trajectories covering both conversational ChatML AND grounded `bf_ops` workspace actions.
 *
 * @param {{ id?: string, messages: {role: string, content: string}[], kind?: string }} seed
 * @param {{ perturbRate?: number, bfOpsWrapRate?: number }} [opts]
 * @returns {{ seedId: string, mode: 'bf_ops'|'chat', perturbation: string, expectedSentinels: string[], messages: {role: string, content: string}[] }}
 */
export function perturbSeedPrompt(seed, { perturbRate = 0.75, bfOpsWrapRate = 0.28 } = {}) {
  const sanitizer = new SentinelSanitizer({ level: 'pii' });
  const rawMsgs = (seed.messages || [])
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant' || m.role === 'system') && String(m.content || '').trim())
    .map((m) => ({ role: m.role, content: sanitizer.scrub(String(m.content || '').trim()) }));

  // Keep prompt prefix ending on the target `user` turn for teacher generation
  let userTurns = rawMsgs.filter((m) => m.role !== 'system');
  while (userTurns.length > 0 && userTurns[userTurns.length - 1].role !== 'user') {
    userTurns = userTurns.slice(0, -1);
  }
  if (userTurns.length === 0) {
    userTurns = [{ role: 'user', content: String(seed.prompt || 'Explain the trade-offs of sliding window attention.') }];
  }

  const seedKey = seed.id || hashConversationMessages(userTurns).slice(0, 16);
  const lastUser = userTurns[userTurns.length - 1].content;
  const looksCodeOrTool =
    seed.kind === 'tool' ||
    seed.kind === 'agentic' ||
    /\b(?:function|class|implement|refactor|bug|file|script|json|sql|python|javascript|typescript|rust|endpoint|api|parse|regex)\b/i.test(
      lastUser,
    );

  const rollWrap = deterministicFloat(seedKey, 'wrap');
  const rollPerturb = deterministicFloat(seedKey, 'perturb');
  const expectedSentinels = [];

  // Branch 1: Grounded `bf_ops` Workspace Conversion (~28% of coding/tool seeds)
  // Teaches Ripple-65B to emit multi-line `--baffle:NAME--` payload blocks and batch reads/edits cleanly!
  if (looksCodeOrTool && rollWrap < bfOpsWrapRate && userTurns.length <= 3) {
    const ws = deterministicPick(WORKSPACE_TEMPLATES, seedKey, 'ws');
    const targetFile = ws.files[0];
    const injectSentinel = deterministicFloat(seedKey, 'sentinel') < 0.45;
    let userBody = lastUser;
    if (injectSentinel) {
      expectedSentinels.push('@sym:URL_01', '@vault:service/api_token');
      userBody +=
        `\n\nWrite the implementation directly to \`${targetFile}\` using \`bf_ops\` (use a \`--baffle:1--\` payload block for multi-line code). ` +
        `Configure its upstream endpoint as \`@sym:URL_01\` and auth credential as \`@vault:service/api_token\` verbatim.`;
    } else {
      userBody += `\n\nImplement this directly in \`${targetFile}\` using a \`bf_ops\` \`write\` operation with a \`--baffle:1--\` payload block.`;
    }

    const sys = buildBaffleSystemPrompt({
      grounding: `# Project Grounding\nWorking directory: ${ws.cwd}\nPlatform: linux (x64)\nFiles:\n  ${ws.files.join('\n  ')}`,
    });
    const outMsgs = [
      { role: 'system', content: sys },
      ...userTurns.slice(0, -1),
      { role: 'user', content: userBody },
    ];
    return {
      seedId: seedKey,
      mode: 'bf_ops',
      perturbation: injectSentinel ? 'bf_ops_workspace+sentinel' : 'bf_ops_workspace',
      expectedSentinels,
      messages: outMsgs,
    };
  }

  // Branch 2: Conversational / Reasoning / Coding ChatML with Persona & Constraint Perturbation
  const sysPersona = deterministicPick(CHAT_PERSONAS, seedKey, 'persona');
  let mutatedLast = lastUser;
  let perturbation = 'persona_only';

  if (rollPerturb < perturbRate) {
    if (looksCodeOrTool && deterministicFloat(seedKey, 'twist') < 0.65) {
      const twist = deterministicPick(CODE_PERTURB_TWISTS, seedKey, 'code_twist');
      if (twist.includes('@sym:*')) {
        expectedSentinels.push('@sym:URL_01');
        mutatedLast = `${lastUser}\n\nConstraint: Route any external HTTP/webhook example to \`@sym:URL_01\` verbatim. ${twist}`;
        perturbation = 'persona+sentinel_constraint';
      } else {
        mutatedLast = `${lastUser}\n\nConstraint: ${twist}`;
        perturbation = 'persona+code_constraint';
      }
    } else if (lastUser.length < 900 && deterministicFloat(seedKey, 'concise') < 0.5) {
      mutatedLast = `${lastUser}\n\nBe direct and structured; avoid filler preamble.`;
      perturbation = 'persona+concise_directive';
    }
  }

  for (const m of userTurns) {
    for (const hit of m.content.match(/@(?:vault|sym):[A-Za-z0-9_./-]+/g) || []) {
      if (!expectedSentinels.includes(hit)) expectedSentinels.push(hit);
    }
  }
  for (const hit of mutatedLast.match(/@(?:vault|sym):[A-Za-z0-9_./-]+/g) || []) {
    if (!expectedSentinels.includes(hit)) expectedSentinels.push(hit);
  }

  return {
    seedId: seedKey,
    mode: 'chat',
    perturbation,
    expectedSentinels,
    messages: [
      { role: 'system', content: sysPersona },
      ...userTurns.slice(0, -1),
      { role: 'user', content: mutatedLast },
    ],
  };
}

/**
 * Normalize & score a single teacher completion (`{ model, text, thinking }`) for either `bf_ops`
 * or general ChatML mode, optionally standardizing `<think>` reasoning traces (`cotMode`).
 *
 * @param {{ model: string, text: string, thinking?: string, finishReason?: string }} cand
 * @param {{ mode: 'bf_ops'|'chat', expectedSentinels?: string[], cotMode?: 'strip'|'keep'|'adaptive' }} ctx
 */
export function scoreDistillCandidate(cand, ctx = { mode: 'chat' }) {
  const { mode = 'chat', expectedSentinels = [], cotMode = 'strip' } = ctx;
  const rawCombined = String(cand?.text || '');
  const stripped = stripResidualThinkTags(rawCombined);
  const extractedThinking = String(cand?.thinking || stripped.extractedThinking || '').trim();
  let cleanBody = stripped.cleanText.trim();

  if (!cleanBody || cleanBody.length < 12) {
    return { valid: false, score: -1.0, reason: 'empty_or_truncated', formatted: '', rawClean: cleanBody };
  }
  if (cand?.finishReason === 'length') {
    return { valid: false, score: -0.6, reason: 'hit_max_tokens_length', formatted: '', rawClean: cleanBody };
  }
  if (!scanForRawSecrets(cleanBody).clean) {
    return { valid: false, score: -1.0, reason: 'raw_secret_leak', formatted: '', rawClean: cleanBody };
  }
  if (VENDOR_TOOL_BLEED_RE.test(cleanBody)) {
    return { valid: false, score: -1.0, reason: 'native-tool-bleed', formatted: cleanBody, rawClean: cleanBody };
  }
  // Reject base-model / role-hallucination run-ons (`<|im_start|>user` inside assistant completion)
  if (/<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<｜User｜>|<\|message_user\|>/.test(cleanBody)) {
    return { valid: false, score: -0.9, reason: 'role_delimiter_bleed', formatted: cleanBody, rawClean: cleanBody };
  }

  // Check sentinel preservation when the prompt explicitly mandated `@sym:*` / `@vault:*`
  const missingSentinels = expectedSentinels.filter((s) => !cleanBody.includes(s));

  if (mode === 'bf_ops') {
    let liftedFromInline = false;
    let proto = scoreCompletion(cleanBody, { expectedSentinels, requireOps: true });
    if (proto.validProtocol && proto.breakdown.payloadDiscipline === 0) {
      const lifted = canonicalizeMultilinePayloads(cleanBody);
      if (lifted) {
        const recheck = scoreCompletion(lifted, { expectedSentinels, requireOps: true });
        if (recheck.validProtocol && recheck.breakdown.payloadDiscipline > 0) {
          cleanBody = lifted;
          proto = recheck;
          liftedFromInline = true;
        }
      }
    }
    if (!proto.emittedOps) {
      return { valid: false, score: 0.05, reason: 'hesitant-prose-no-op', formatted: cleanBody, rawClean: cleanBody };
    }
    if (!proto.validProtocol || proto.cotLeak) {
      return {
        valid: false,
        score: Math.max(-0.5, proto.reward),
        reason: proto.breakdown.payloadDiscipline === 0 ? 'inline-json-escaping' : 'invalid_bf_ops_schema',
        formatted: cleanBody,
        rawClean: String(cand?.text || '').trim(),
      };
    }
    // Slight bonus for crisp prose + clean payload block, slight penalty if we had to auto-lift inline JSON
    const proseLen = (extractBfOps(cleanBody).prose || '').trim().length;
    const concisenessBonus = proseLen <= 280 ? 0.08 : proseLen <= 600 ? 0.03 : -0.04;
    const slopPenalty = SLOP_PHRASES_RE.test(cleanBody) ? 0.08 : 0;
    const liftPenalty = liftedFromInline ? 0.05 : 0;
    const finalScore = Number((proto.reward + concisenessBonus - slopPenalty - liftPenalty).toFixed(4));
    const formatted = formatWithCotPolicy(cleanBody, extractedThinking, cotMode);
    return {
      valid: missingSentinels.length === 0 && finalScore >= 0.95,
      score: finalScore,
      reason: missingSentinels.length ? 'missing_sentinel' : liftedFromInline ? 'ok_lifted_payload' : 'ok',
      formatted,
      rawClean: String(cand?.text || '').trim(),
      liftedFromInline,
    };
  }

  // Conversational / Coding / Reasoning `chat` mode scoring:
  //   - Reject unintended `bf_ops` fences when system prompt didn't ask for `bf_ops`!
  if (/```(?:bf_ops|da_ops|dr_ops|bl_ops)\b/.test(cleanBody)) {
    return { valid: false, score: -0.4, reason: 'unrequested_ops_fence', formatted: cleanBody, rawClean: cleanBody };
  }
  // Check balanced fenced code blocks (odd count of ``` means truncated/broken markdown fence)
  const fenceCount = (cleanBody.match(/```/g) || []).length;
  if (fenceCount % 2 !== 0) {
    return { valid: false, score: -0.3, reason: 'unclosed_markdown_fence', formatted: cleanBody, rawClean: cleanBody };
  }
  if (missingSentinels.length > 0) {
    return { valid: false, score: 0.2, reason: 'missing_sentinel', formatted: cleanBody, rawClean: cleanBody };
  }

  let score = 1.0;
  if (SLOP_PHRASES_RE.test(cleanBody.slice(0, 140))) score -= 0.15;
  if (/^(?:sure|certainly|of course|absolutely)[,!.\s]/i.test(cleanBody)) score -= 0.1;
  // Reward substantive, well-structured responses without multi-page repetition
  if (cleanBody.length >= 60 && cleanBody.length <= 6500) score += 0.08;
  else if (cleanBody.length > 14000) score -= 0.2;
  if (fenceCount >= 2) score += 0.04;

  // Detect degenerate line/paragraph repetition loops
  const nonEmptyLines = cleanBody
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 24);
  if (nonEmptyLines.length >= 6) {
    const uniqRatio = new Set(nonEmptyLines).size / nonEmptyLines.length;
    if (uniqRatio < 0.55) {
      return { valid: false, score: -0.5, reason: 'repetitive_degeneration', formatted: cleanBody, rawClean: cleanBody };
    }
  }

  const formatted = formatWithCotPolicy(cleanBody, extractedThinking, cotMode);
  return {
    valid: score >= 0.75,
    score: Number(score.toFixed(4)),
    reason: 'ok',
    formatted,
    rawClean: cleanBody,
  };
}

function formatWithCotPolicy(cleanBody, thinking, cotMode) {
  if (cotMode === 'strip' || !thinking) return cleanBody;
  if (cotMode === 'keep') return `<think>\n${thinking}\n</think>\n${cleanBody}`;
  // `adaptive`: keep concise `<think>` traces on non-trivial reasoning/code, strip bloated >3500-char CoT spirals
  if (thinking.length >= 24 && thinking.length <= 3500) {
    return `<think>\n${thinking}\n</think>\n${cleanBody}`;
  }
  return cleanBody;
}

/**
 * Rank `K` multi-model completions for a single perturbed seed prompt:
 *   - Picks the highest-scoring valid completion as SFT `chosen`
 *   - Automatically extracts a natural on-distribution `cDPO` pair (`chosen` vs `rejected`) whenever
 *     another teacher produced a lower-scoring or protocol-violating completion with clear margin!
 *
 * @param {{ seedId: string, mode: 'bf_ops'|'chat', perturbation?: string, expectedSentinels?: string[], messages: {role: string, content: string}[] }} item
 * @param {Array<{ model: string, text: string, thinking?: string, finishReason?: string }>} candidates
 * @param {{ cotMode?: 'strip'|'keep'|'adaptive', minDpoScoreGap?: number }} [opts]
 */
export function rankDistillCandidates(item, candidates = [], opts = {}) {
  const { cotMode = 'strip', minDpoScoreGap = 0.12 } = opts;
  const evaluated = candidates.map((c) => ({
    model: c.model || 'unknown',
    ...scoreDistillCandidate(c, {
      mode: item.mode,
      expectedSentinels: item.expectedSentinels || [],
      cotMode,
    }),
  }));

  const valid = evaluated.filter((e) => e.valid).sort((a, b) => b.score - a.score);
  if (valid.length === 0) {
    return { accepted: false, sftRow: null, dpoPair: null, evaluated };
  }

  const winner = valid[0];
  const sftRow = {
    source: `distill:${item.seedId}`,
    harness: 'distilled',
    dialect: item.mode === 'bf_ops' ? 'bf_ops' : 'prose',
    teacher: winner.model,
    perturbation: item.perturbation || 'none',
    score: winner.score,
    messages: [...item.messages, { role: 'assistant', content: winner.formatted }],
  };

  // Build natural multi-teacher contrastive DPO pair if a runner-up failed protocol or trailed by `minDpoScoreGap`!
  let dpoPair = null;
  if (winner.liftedFromInline && winner.rawClean && winner.rawClean !== winner.formatted) {
    dpoPair = {
      source: `distill:${item.seedId}`,
      harness: 'distilled',
      failureMode: 'distill-inline-json',
      teacherChosen: winner.model,
      teacherRejected: winner.model,
      prompt: item.messages,
      chosen: winner.formatted,
      rejected: winner.rawClean,
    };
  } else {
    const losers = evaluated
      .filter(
        (e) =>
          e !== winner &&
          e.rawClean &&
          e.rawClean.length >= 16 &&
          e.reason !== 'raw_secret_leak' &&
          e.reason !== 'empty_or_truncated' &&
          e.formatted !== winner.formatted &&
          winner.score - e.score >= minDpoScoreGap,
      )
      .sort((a, b) => a.score - b.score);

    if (losers.length > 0) {
      // Prefer informative protocol/style misses over near-empty garbage
      const bestNeg =
        losers.find((l) =>
          [
            'inline-json-escaping',
            'hesitant-prose-no-op',
            'native-tool-bleed',
            'invalid_bf_ops_schema',
            'ok',
          ].includes(l.reason),
        ) || losers[0];
      const rejText =
        cotMode === 'strip' ? stripResidualThinkTags(bestNeg.rawClean).cleanText.trim() : bestNeg.formatted || bestNeg.rawClean;
      if (rejText && rejText !== winner.formatted) {
        dpoPair = {
          source: `distill:${item.seedId}`,
          harness: 'distilled',
          failureMode: `distill-${bestNeg.reason}`,
          teacherChosen: winner.model,
          teacherRejected: bestNeg.model,
          scoreGap: Number((winner.score - bestNeg.score).toFixed(4)),
          prompt: item.messages,
          chosen: winner.formatted,
          rejected: rejText,
        };
      }
    }
  }

  return { accepted: true, sftRow, dpoPair, winnerModel: winner.model, evaluated };
}

/**
 * Parse CLI / REPL arguments for `baffle forge distill`.
 */
export function parseForgeDistillArgs(argv = [], { home = resolveBaffleHome() } = {}) {
  const outDir = path.join(home, 'forge_data');
  let preset = 'balanced';
  let hfSpecs = [];
  let seedsFile = '';
  let teachersRaw = 'fast';
  let samplesPerTeacher = 1;
  let count = 500;
  let concurrency = 32;
  let maxTokens = 4096;
  let cotMode = 'strip'; // 'strip' | 'keep' | 'adaptive'
  let perturbRate = 0.75;
  let bfOpsWrapRate = 0.28;
  let append = true;
  let rebuildDataset = true;
  let dryRun = false;
  let outSft = path.join(outDir, 'sft_distilled.jsonl');
  let outDpo = path.join(outDir, 'dpo_distilled.jsonl');

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--preset') preset = String(argv[++i] || preset).toLowerCase();
    else if (a === '--hf' || a === '--dataset') hfSpecs.push(String(argv[++i] || ''));
    else if (a === '--seeds' || a === '--input') seedsFile = argv[++i] || '';
    else if (a === '--teachers' || a === '--models' || a === '-m') teachersRaw = argv[++i] || teachersRaw;
    else if (a === '--samples-per-teacher' || a === '-k') samplesPerTeacher = Math.max(1, Number(argv[++i] || 1));
    else if (a === '--count' || a === '-n' || a === '--limit') count = Math.max(1, Number(argv[++i] || count));
    else if (a === '--concurrency' || a === '--batch') concurrency = Math.max(1, Number(argv[++i] || concurrency));
    else if (a === '--max-tokens') maxTokens = Math.max(256, Number(argv[++i] || maxTokens));
    else if (a === '--cot') cotMode = String(argv[++i] || cotMode).toLowerCase();
    else if (a === '--keep-think' || a === '--think') cotMode = 'adaptive';
    else if (a === '--strip-think' || a === '--no-think') cotMode = 'strip';
    else if (a === '--perturb-rate') perturbRate = Number(argv[++i] ?? perturbRate);
    else if (a === '--bf-ops-rate') bfOpsWrapRate = Number(argv[++i] ?? bfOpsWrapRate);
    else if (a === '--out') outSft = argv[++i] || outSft;
    else if (a === '--out-dpo') outDpo = argv[++i] || outDpo;
    else if (a === '--overwrite') append = false;
    else if (a === '--no-merge-dataset') rebuildDataset = false;
    else if (a === '--dry-run') dryRun = true;
  }

  // Resolve teacher specs (`alias@gpu` or pool name `fast` | `diverse` | `deepseek`)
  let teachers;
  if (SOVEREIGN_TEACHER_POOLS[teachersRaw.toLowerCase()]) {
    teachers = SOVEREIGN_TEACHER_POOLS[teachersRaw.toLowerCase()];
  } else {
    teachers = teachersRaw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((entry) => {
        const [mPart, gPart] = entry.split('@');
        const resolved = resolveHfModelId(mPart);
        return {
          model: resolved,
          gpu: gPart || defaultGpuForModel(resolved),
        };
      });
  }

  // Resolve HF sources
  const sources =
    hfSpecs.length > 0
      ? hfSpecs.filter(Boolean).map((raw) => {
          const [repo, cfg] = raw.split(':');
          return {
            repo,
            config: cfg || null,
            split: 'train',
            weight: 1 / hfSpecs.length,
            kind: /tool|agent|xlam|toucan|nemotron/i.test(repo) ? 'agentic' : 'general',
          };
        })
      : DISTILL_DATASET_PRESETS[preset] || DISTILL_DATASET_PRESETS.balanced;

  return {
    home,
    outDir,
    preset,
    sources,
    seedsFile,
    teachers,
    samplesPerTeacher,
    count,
    concurrency,
    maxTokens,
    cotMode,
    perturbRate,
    bfOpsWrapRate,
    append,
    rebuildDataset,
    dryRun,
    outSft,
    outDpo,
  };
}

export function formatForgeDistillDryRun(cfg) {
  const teacherLines = cfg.teachers
    .map((t) => `${t.model} @ ${t.gpu}${cfg.samplesPerTeacher > 1 ? ` (×${cfg.samplesPerTeacher})` : ''}`)
    .join(', ');
  const srcLines = cfg.seedsFile
    ? `local seeds (${cfg.seedsFile})`
    : cfg.sources.map((s) => `${s.repo} (${Math.round(s.weight * 100)}%)`).join(', ');
  return (
    `Baffle Forge Sovereign Multi-Teacher Distiller [100% Ephemeral Modal — Zero External APIs]\n` +
    `  Target Seeds : ${cfg.count} prompts · Sources: ${srcLines}\n` +
    `  Perturbation : rate=${cfg.perturbRate} · bf_ops workspace wrap=${cfg.bfOpsWrapRate} · CoT=${cfg.cotMode}\n` +
    `  Teachers (K=${cfg.teachers.length * cfg.samplesPerTeacher}) : ${teacherLines} (concurrency=${cfg.concurrency}, maxTokens=${cfg.maxTokens})\n` +
    `  Outputs      : ${cfg.outSft}\n` +
    `                 ${cfg.outDpo} (${cfg.append ? 'append + dedupe' : 'overwrite'})\n`
  );
}

/**
 * Execute full sovereign Modal distillation run:
 *   1. Stage A (Modal CPU or local file): Pulls raw HF dataset rows & normalizes into `{id, kind, messages}`.
 *   2. Host Perturbation + Dedup: Filters out any `seedId` already present in `outSft` (resumable!),
 *      applies `perturbSeedPrompt()` + `SentinelSanitizer`.
 *   3. Stage B (Modal GPU Batch Workers): Runs high-throughput `vLLM` continuous batching across each
 *      teacher in `cfg.teachers`, ranks all `K` candidates via `rankDistillCandidates()`, writes
 *      `sft_distilled.jsonl` + `dpo_distilled.jsonl`, and optionally refreshes `sft_trajectories.jsonl`!
 */
export class ForgeDistillController extends EventEmitter {
  constructor(cfg) {
    super();
    this.cfg = cfg;
    this.modalAppId = null;
  }

  async run() {
    const { cfg } = this;
    fs.mkdirSync(path.dirname(cfg.outSft), { recursive: true });
    fs.mkdirSync(path.dirname(cfg.outDpo), { recursive: true });

    // Load already-distilled seed IDs + content hashes so interrupted runs resume with zero wasted GPU!
    const existingSeedIds = new Set();
    const seenSftHashes = new Set();
    if (cfg.append && fs.existsSync(cfg.outSft)) {
      for (const ln of fs.readFileSync(cfg.outSft, 'utf8').split(/\r?\n/)) {
        if (!ln.trim()) continue;
        try {
          const r = JSON.parse(ln);
          if (typeof r.source === 'string' && r.source.startsWith('distill:')) {
            existingSeedIds.add(r.source.slice('distill:'.length));
          }
          if (Array.isArray(r.messages)) seenSftHashes.add(hashConversationMessages(r.messages));
        } catch {
          /* ignore */
        }
      }
    }

    // Load local seed JSONL if provided (`--seeds <file.jsonl>`)
    let localSeeds = [];
    if (cfg.seedsFile && fs.existsSync(cfg.seedsFile)) {
      for (const ln of fs.readFileSync(cfg.seedsFile, 'utf8').split(/\r?\n/)) {
        if (!ln.trim()) continue;
        try {
          const obj = JSON.parse(ln);
          if (Array.isArray(obj.messages)) localSeeds.push(obj);
          else if (typeof obj.prompt === 'string') {
            localSeeds.push({ messages: [{ role: 'user', content: obj.prompt }], kind: obj.kind || 'general' });
          }
        } catch {
          /* ignore */
        }
      }
    }

    const runner = resolveModalRunner();
    const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? DISTILL_SCRIPT : x));
    if (runner.prefixArgs[0] === '-m') setModalPythonCmd(runner.cmd);
    const hfTok = discoverLocalHfToken({ home: cfg.home });

    // Step 1: If we need public HF seeds, fetch them via `forge_distill.py --fetch-seeds-only` on CPU ($0 GPU!)
    if (!localSeeds.length) {
      this.emit('log', `[distill] Pulling ${cfg.count + existingSeedIds.size} seed prompts from HF (${cfg.preset}) on Modal CPU…`);
      const tmpSeedsOut = path.join(cfg.outDir, '_raw_hf_seeds_cache.jsonl');
      await this.#runModalSubprocess(
        runner.cmd,
        [
          ...(runner.prefixArgs[0] === '-m' ? ['-W', 'ignore'] : []),
          ...modalArgs,
          '--fetch-seeds-only',
          '--sources-json',
          JSON.stringify(cfg.sources),
          '--count',
          String(cfg.count + existingSeedIds.size),
          '--out-file',
          tmpSeedsOut,
        ],
        hfTok,
      );
      if (fs.existsSync(tmpSeedsOut)) {
        for (const ln of fs.readFileSync(tmpSeedsOut, 'utf8').split(/\r?\n/)) {
          if (!ln.trim()) continue;
          try {
            localSeeds.push(JSON.parse(ln));
          } catch {
            /* ignore */
          }
        }
      }
    }

    // Step 2: Perturb & deduplicate prompts locally before sending to Modal GPU teachers
    const perturbedItems = [];
    const batchPromptHashes = new Set();
    for (const rawSeed of localSeeds) {
      if (perturbedItems.length >= cfg.count) break;
      const item = perturbSeedPrompt(rawSeed, {
        perturbRate: cfg.perturbRate,
        bfOpsWrapRate: cfg.bfOpsWrapRate,
      });
      if (existingSeedIds.has(item.seedId)) continue;
      const pHash = hashConversationMessages(item.messages);
      if (batchPromptHashes.has(pHash)) continue;
      batchPromptHashes.add(pHash);
      perturbedItems.push(item);
    }

    if (perturbedItems.length === 0) {
      return {
        acceptedSft: 0,
        emittedDpo: 0,
        totalPrompts: 0,
        skippedExisting: existingSeedIds.size,
        byTeacher: {},
      };
    }

    const promptsTmp = path.join(cfg.outDir, '_perturbed_prompts_batch.jsonl');
    const repliesTmp = path.join(cfg.outDir, '_teacher_replies_batch.jsonl');
    fs.writeFileSync(
      promptsTmp,
      perturbedItems.map((it) => JSON.stringify({ seedId: it.seedId, mode: it.mode, messages: it.messages })).join('\n') + '\n',
      'utf8',
    );

    // Step 3: Run sovereign Modal vLLM batch sweep across all configured teachers!
    this.emit(
      'log',
      `[distill] Dispatching ${perturbedItems.length} perturbed prompts × ${cfg.teachers.length} teacher(s) on Modal…`,
    );
    await this.#runModalSubprocess(
      runner.cmd,
      [
        ...(runner.prefixArgs[0] === '-m' ? ['-W', 'ignore'] : []),
        ...modalArgs,
        '--prompts-file',
        promptsTmp,
        '--out-file',
        repliesTmp,
        '--teachers-json',
        JSON.stringify(cfg.teachers),
        '--samples-per-teacher',
        String(cfg.samplesPerTeacher),
        '--concurrency',
        String(cfg.concurrency),
        '--max-tokens',
        String(cfg.maxTokens),
      ],
      hfTok,
    );

    // Group teacher replies by `seedId`
    const repliesBySeed = new Map();
    if (fs.existsSync(repliesTmp)) {
      for (const ln of fs.readFileSync(repliesTmp, 'utf8').split(/\r?\n/)) {
        if (!ln.trim()) continue;
        try {
          const rec = JSON.parse(ln);
          if (!repliesBySeed.has(rec.seedId)) repliesBySeed.set(rec.seedId, []);
          repliesBySeed.get(rec.seedId).push(...(rec.candidates || []));
        } catch {
          /* ignore */
        }
      }
    }

    // Step 4: Score, rank Best-of-K, deduplicate, and write `sft_distilled.jsonl` + `dpo_distilled.jsonl`
    const sftFlag = cfg.append ? 'a' : 'w';
    const sftFd = fs.openSync(cfg.outSft, sftFlag);
    const dpoFd = fs.openSync(cfg.outDpo, sftFlag);
    let acceptedSft = 0;
    let emittedDpo = 0;
    const byTeacher = {};

    try {
      for (const item of perturbedItems) {
        const cands = repliesBySeed.get(item.seedId) || [];
        const ranked = rankDistillCandidates(item, cands, { cotMode: cfg.cotMode });
        if (!ranked.accepted || !ranked.sftRow) continue;
        const rowHash = hashConversationMessages(ranked.sftRow.messages);
        if (seenSftHashes.has(rowHash)) continue;
        seenSftHashes.add(rowHash);

        fs.writeSync(sftFd, JSON.stringify(ranked.sftRow) + '\n');
        acceptedSft++;
        byTeacher[ranked.winnerModel] = (byTeacher[ranked.winnerModel] || 0) + 1;

        if (ranked.dpoPair) {
          fs.writeSync(dpoFd, JSON.stringify(ranked.dpoPair) + '\n');
          emittedDpo++;
        }
      }
    } finally {
      fs.closeSync(sftFd);
      fs.closeSync(dpoFd);
      for (const f of [promptsTmp, repliesTmp]) {
        try {
          if (fs.existsSync(f)) fs.unlinkSync(f);
        } catch {
          /* ignore */
        }
      }
    }

    return {
      totalPrompts: perturbedItems.length,
      acceptedSft,
      emittedDpo,
      skippedExisting: existingSeedIds.size,
      byTeacher,
      outSft: cfg.outSft,
      outDpo: cfg.outDpo,
    };
  }

  #runModalSubprocess(cmd, args, hfTok) {
    return new Promise((resolve, reject) => {
      const child = spawn(cmd, args, {
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          ...(hfTok ? { BAFFLE_HF_TOKEN: hfTok } : {}),
        },
      });
      if (child.pid) trackModalChildPid(child.pid);

      const onText = (chunk) => {
        for (const raw of String(chunk).split(/[\r\n]+/)) {
          const ln = raw.trim();
          if (!ln) continue;
          const appM = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(ln);
          if (appM && !this.modalAppId) {
            this.modalAppId = appM[1];
            trackModalAppId(this.modalAppId);
          }
          this.emit('log', ln);
        }
      };
      child.stdout.setEncoding('utf8');
      child.stderr.setEncoding('utf8');
      child.stdout.on('data', onText);
      child.stderr.on('data', onText);
      child.on('error', reject);
      child.on('close', (code) => {
        if (child.pid) untrackModalChildPid(child.pid);
        if (this.modalAppId) {
          untrackModalAppId(this.modalAppId);
          this.modalAppId = null;
        }
        if (code === 0) resolve();
        else reject(new Error(`Modal distill worker exited with code ${code}`));
      });
    });
  }
}