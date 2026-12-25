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
import {
  stripResidualThinkTags,
  sanitizeReasoningContent,
  hasUnquotedTagInReasoning,
  LEAKED_PLAINTEXT_COT_RE,
} from '../harness/loop.js';
import { extractBfOps, transpileDsmlToBfOps } from '../harness/parser.js';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { resolveModalRunner, resolveHfModelId, discoverLocalHfToken } from '../baffle/modal_ephemeral.js';
import { defaultGpuForModel, getModelSpec } from '../baffle/model_specs.js';
import {
  setModalPythonCmd,
  trackModalChildPid,
  untrackModalChildPid,
  trackModalAppId,
  untrackModalAppId,
} from '../baffle/modal_reaper.js';
import { resolveBaffleHome } from '../session/bootstrap.js';
import {
  scoreCompletion,
  hasOperatorNextStepsBlock,
  stripPayloadAndCodeSpans,
  VENDOR_TOOL_BLEED_RE,
} from './verifier.js';
import { buildDavaiForgeSystemPrompt } from './flows.js';
import { canonicalizeMultilinePayloads, hashConversationMessages } from './dataset.js';
import { harvestMoonshinerTasks, toStagedDistillSeed } from './moonshiner_harvest.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DISTILL_SCRIPT = path.resolve(HERE, '..', '..', 'baffle_modal', 'forge_distill.py');

/**
 * Synchronous constant-RAM JSONL line reader using 4 MiB byte chunks.
 * Avoids V8's `0x1fffffe8` (~512 MB) max string limit (`ERR_STRING_TOO_LONG`) when reading
 * 500k+ row (`1–4 GB`) seed/SFT/DPO JSONL files!
 *
 * @param {string} filePath
 * @param {(line: string, lineIndex: number) => void | false} onLine
 */
export function forEachJsonlLineSync(filePath, onLine) {
  const CHUNK_BYTES = 4 * 1024 * 1024;
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(CHUNK_BYTES);
  let carry = Buffer.alloc(0);
  let lineIndex = 0;
  try {
    while (true) {
      const bytesRead = fs.readSync(fd, buf, 0, CHUNK_BYTES, null);
      if (bytesRead <= 0) break;
      const slice = bytesRead === CHUNK_BYTES ? buf : buf.subarray(0, bytesRead);
      const combined = carry.length > 0 ? Buffer.concat([carry, slice]) : slice;
      let start = 0;
      while (true) {
        const nl = combined.indexOf(0x0a, start);
        if (nl === -1) break;
        const end = nl > start && combined[nl - 1] === 0x0d ? nl - 1 : nl;
        if (end > start) {
          const res = onLine(combined.toString('utf8', start, end), lineIndex++);
          if (res === false) return;
        }
        start = nl + 1;
      }
      carry = start < combined.length ? Buffer.from(combined.subarray(start)) : Buffer.alloc(0);
    }
    if (carry.length > 0) {
      const s = carry.toString('utf8').replace(/\r$/, '');
      if (s.trim()) onLine(s, lineIndex++);
    }
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * Curated open-source HF dataset presets (`--preset <agentic|general|balanced>` or `--hf <repo[:limit]>`).
 */
// Schema-verified as of 2026-12-02: every repo below was probed with real rows through the actual
// `_normalize_hf_example` (fixtures in `test/fixtures/dataset-schemas/`). Reachability alone is NOT
// sufficient — `Toucan-1.5M` and `ZeroSearch_dataset` were reachable but yielded 0 seeds until the
// normalizer learned their shapes. Re-run `node bin/baffle.js forge pathclear --datasets <repos>`
// plus the schema fixtures before adding anything new here.
//
// NOT included, and why:
//   zenlm/zen-agentic-dataset   repo contains ONLY docs/CI (no parquet/jsonl) — advertised 5.2M
//                               rows are absent from the repo. Unusable.
//   SALT-NLP/SWE-chat           gated=auto and ships 11 relational parquet tables (conversations,
//                               sessions, commits...) with no `train` split. Needs a bespoke join,
//                               not a streaming loader.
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
  // Large-scale agentic mix staged 2026-12-02. Leads with the two million-trajectory corpora
  // (Nemotron multi-step tool use, Toucan real-MCP-server diversity), keeps the high-signal
  // error-recovery and strict-schema sets as seasoning, and adds deep-research search loops.
  // `Toucan-1.5M` needs an explicit config — `Kimi-K2` is the probed/verified one.
  agentic_xl: [
    { repo: 'nvidia/Nemotron-SFT-Agentic-v2', config: 'default', split: 'interactive_agent', weight: 0.26, kind: 'agentic' },
    { repo: 'Agent-Ark/Toucan-1.5M', config: 'Kimi-K2', split: 'train', weight: 0.24, kind: 'agentic' },
    { repo: 'neulab/agent-data-collection', config: 'agenttuning_alfworld', split: 'raw', weight: 0.14, kind: 'agentic' },
    { repo: 'voxozi/agentforge-multiturn-toolcall', config: null, split: 'train', weight: 0.12, kind: 'agentic' },
    { repo: 'NousResearch/hermes-function-calling-v1', config: 'func_calling_singleturn', split: 'train', weight: 0.10, kind: 'tool' },
    { repo: 'Salesforce/xlam-function-calling-60k', config: 'dataset', split: 'train', weight: 0.08, kind: 'tool' },
    { repo: 'Alibaba-NLP/ZeroSearch_dataset', config: 'default', split: 'train', weight: 0.06, kind: 'research' },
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
  // Frontier DeepSeek-V4.1-Flash-1214 + Qwen3.8/AREX-2 + Inkling-2-Mini architectural diversity!
  diverse: [
    { model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xh100' },
    { model: 'BAAI/AREX-2', gpu: '1xb200' },
    { model: 'thinkingmachines/Inkling-2-Mini', gpu: '1xb200' },
  ],
  // Pure DeepSeek-V4.1-Flash-1214 multi-sample (parallel-batching RL teacher @ temp=1.0, top_p=1.0, low effort)
  deepseek: [{ model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xh100' }],
  // Blackwell 4xB200 DeepSeek-V4.1-Flash-1214 high-throughput sweep (~132 tok/s/stream, 64-way batching)
  deepseek_b200: [{ model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xb200' }],
  // Amazon-FMR/Ergo 1.1T MoE (55B active, MXFP4, TP=4 + EP) deep reasoning teacher on 4xB200
  ergo: [{ model: 'Amazon-FMR/Ergo', gpu: '4xb200' }],
  // Mistral 5 NemoChonk Nano (95B/A7B single-GPU TP=1) & Flash (422B/A24B TP=4) sovereign teachers
  nemochonk_nano: [{ model: 'mistralai/NemoChonk-Nano-95B-A7B-Preview', gpu: '1xb200' }],
  nemochonk: [{ model: 'mistralai/NemoChonk-Flash-422B-A24B-Preview', gpu: '4xb200' }],
  // Meta Muse-Glimmer-1.5-30B BF16 single-GPU Blackwell teacher (74.1% DeepSWE v1.1, 65.0% AutomationBench)
  muse_glimmer: [{ model: 'meta-models/Muse-Glimmer-1.5-30B', gpu: '1xb200' }],
  // Qwen4-35B-A3B BF16 single-GPU Blackwell teacher (3B active, 20B host N-gram, NVFP4 KV, 3-tok MTP)
  qwen4: [{ model: 'Qwen/Qwen4-35B-A3B', gpu: '1xb200' }],
  // Dual-frontier Best-of-K + natural cDPO sweep pairing DeepSeek-V4.1-Flash-1214 and Ergo 1.1T on 4xB200
  frontier: [
    { model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xb200' },
    { model: 'Amazon-FMR/Ergo', gpu: '4xb200' },
  ],
  // Tri-frontier Best-of-K + natural cDPO sweep adding NemoChonk-Flash-422B on 4xB200
  tri_frontier: [
    { model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xb200' },
    { model: 'Amazon-FMR/Ergo', gpu: '4xb200' },
    { model: 'mistralai/NemoChonk-Flash-422B-A24B-Preview', gpu: '4xb200' },
  ],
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

// Matches valid `@sym:<CAT>_<NN>` and `@vault:<slug>` tokens WITHOUT absorbing sentence-final `.` or `,`!
export const SENTINEL_TOKEN_RE = /@(?:sym:[A-Za-z0-9_]+|vault:[A-Za-z0-9_]+(?:\/[A-Za-z0-9_.-]*[A-Za-z0-9_])?)/g;

// Foreign RL/agent harness tags (`<tool_call>`, `<tools>`, `<search>`, `<answer>`) — match actual XML tags
// (`<tag>` / `<tag ...>`), NOT TypeScript/prose placeholders like `<answer>` inside `<|im_start|>assistant\n<answer><|im_end|>`
// or generic types unless standalone XML tags! Wait: `<search>`/`<answer>` ARE exact open tags, so exclude `<answer><|im_end|>` template docs!
export const FOREIGN_HARNESS_TAG_RE =
  /<(?:search|information|tool_call|tool_response|tools|function_calls)\b(?![^>]*<\|im_end\|>)|<answer\b(?!><\|im_end\|>)/i;

// Trailing dangling function-calling boilerplate left behind when `<tools>` headers are stripped
const DANGLING_FUNC_DIRECTIVE_RE =
  /(?:\n\s*\n|^)(?:`?(?:Based on (?:this|the above[^.\n]*),?\s*)?(?:please\s+|could you\s+(?:please\s+)?)?(?:call|execute|use|invoke|initiate)\s+the\s+(?:appropriate|relevant|necessary|provided|[a-z0-9_.-]+\s+)?functions?\b[\s\S]*$|(?:Here are|For these tasks,\s*here are)\s+the\s+(?:specific\s+)?(?:details to use for the\s+)?function\s+call\s+arguments[\s\S]*$|To summarize,\s*I request the execution of the following functions[\s\S]*$)/i;

// True software/engineering intent check — never wrap grocery/refund/household-game prompts in `bf_ops`!
export const SOFTWARE_INTENT_RE =
  /\b(?:implement|refactor|write\s+(?:a\s+)?(?:function|class|module|script|helper|parser|handler|middleware|cli|test|query)|debug|fix\s+(?:the\s+)?bug|typescript|javascript|python|rust|golang|c\+\+|c#|java|sql\s+query|bash\s+script|dockerfile|regex|parse(?:r|s|\s+the)?|src\/|\.js\b|\.ts\b|\.py\b|\.rs\b|\.go\b|\.cs\b|debounce|throttle|sliding\s+window|backpressure|unit\s+test|api\s+endpoint|webhook\s+handler|schema)\b/i;

const NON_CODE_ROLEPLAY_RE =
  /\b(?:order\s+#?[A-Z0-9-]+|customer\s+id|bidder\s+id|refund\s+request|pay-per-view|care\s+home|interact\s+with\s+a\s+household|smart\s+(?:thermostat|fridge|bulbs?|door|lock|sprinkler|blinds|plug)|cartons?\s+of\s+milk)\b/i;

export function extractSentinelTokens(text) {
  if (typeof text !== 'string' || !text) return [];
  const out = [];
  for (const m of text.matchAll(SENTINEL_TOKEN_RE)) {
    if (!out.includes(m[0])) out.push(m[0]);
  }
  return out;
}

function stripDanglingFuncDirectives(text) {
  const s = String(text || '').trim();
  const cleaned = s.replace(DANGLING_FUNC_DIRECTIVE_RE, '').trim();
  return cleaned.length >= 16 ? cleaned : s;
}

/**
 * Derive normalized provenance & modality tags for a seed or training row so operators can
 * include/exclude specific slices (`--exclude-tags mcp,alfworld,policy-roleplay`) at train time.
 */
export function inferRecordTags(seed = {}, { mode = '', convo = [] } = {}) {
  const tags = [];
  const add = (raw) => {
    const clean = String(raw || '')
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_:/.-]+/g, '-')
      .replace(/^-+|-+$/g, '');
    if (clean && !tags.includes(clean)) tags.push(clean);
  };

  for (const t of seed.tags || []) add(t);
  const repo = String(seed.repo || seed.source || '');
  if (repo && repo.includes('/')) add(`src:${repo.split('/').pop()}`);
  else if (seed.harness) add(`harness:${seed.harness}`);
  if (seed.kind) add(`kind:${seed.kind}`);
  if (mode) add(`mode:${mode}`);

  const msgs = convo.length ? convo : (seed.messages || []).filter((m) => m && m.role !== 'system');
  const userCount = msgs.filter((m) => m.role === 'user').length;
  if (msgs.length > 0) {
    const idxSingle = tags.indexOf('single-turn');
    const idxMulti = tags.indexOf('multi-turn');
    if (userCount > 1 && idxSingle !== -1) tags.splice(idxSingle, 1);
    if (userCount <= 1 && idxMulti !== -1) tags.splice(idxMulti, 1);
    add(userCount > 1 ? 'multi-turn' : 'single-turn');
  }

  const blob = msgs.map((m) => String(m.content || '')).join('\n');
  if (/toucan/i.test(repo) || /\bmcp\b/i.test(blob)) add('mcp');
  if (/nemotron-sft-agentic/i.test(repo)) add('policy-roleplay');
  if (/THOUGHT:[\s\S]*ACTION:/.test(blob) || /agenttuning_alfworld|agent-data-collection/i.test(repo)) {
    add('alfworld');
    add('react-textgame');
  }
  if (/zerosearch/i.test(repo)) add('search-qa');
  if (/hermes-function-calling|xlam-function-calling|agentforge-multiturn-toolcall/i.test(repo)) {
    add('tool-schema');
  }
  if (SOFTWARE_INTENT_RE.test(blob) && !NON_CODE_ROLEPLAY_RE.test(blob)) add('code');
  if (/@(?:sym|vault):/.test(blob)) add('sentinel');

  return tags;
}

/**
 * Deterministically perturb a raw seed conversation/prompt so the teacher pool generates fresh,
 * non-memorized trajectories covering both conversational ChatML AND grounded `bf_ops` workspace actions.
 *
 * @param {{ id?: string, repo?: string, tags?: string[], messages: {role: string, content: string}[], kind?: string, prompt?: string }} seed
 * @param {{ perturbRate?: number, bfOpsWrapRate?: number }} [opts]
 * @returns {{ seedId: string, mode: 'bf_ops'|'chat', perturbation: string, tags: string[], expectedSentinels: string[], messages: {role: string, content: string}[] }}
 */
/**
 * Detect whether a JSONL record is ALREADY a staged seed emitted by `--stage-only`
 * (`staged_seeds.jsonl` / `staged_agentic_xl.jsonl`) so passing `--seeds <staged.jsonl>`
 * preserves its exact `seedId`, `mode`, `perturbation`, `expectedSentinels`, and `messages`
 * without double-wrapping `bf_ops` system prompts or re-mutating twists!
 */
export function isAlreadyStagedSeed(seed) {
  return Boolean(
    seed &&
      typeof seed === 'object' &&
      typeof seed.seedId === 'string' &&
      seed.seedId.trim() &&
      (seed.mode === 'bf_ops' || seed.mode === 'chat') &&
      typeof seed.perturbation === 'string' &&
      Array.isArray(seed.messages) &&
      seed.messages.length > 0,
  );
}

/**
 * Deterministically select `count` items from a seed JSONL file in constant RAM (`O(count * repos)`).
 *
 * When `shuffle` is enabled (default for multi-source `--seeds` files where `count < file rows`, e.g.
 * `--seeds staged_agentic_xl.jsonl --count 14`), performs per-repo deterministic reservoir sampling
 * followed by round-robin stratification across `repo` so small teacher smoke tests sample evenly
 * across all corpora instead of taking the first `N` rows from line 1 (`Nemotron` only)!
 *
 * @param {string} seedSourceFile
 * @param {{
 *   count: number,
 *   shuffle?: boolean,
 *   seedSalt?: string,
 *   perturbRate?: number,
 *   bfOpsWrapRate?: number,
 *   existingSeedIds?: Set<string>,
 *   defaultRepo?: string,
 * }} opts
 */
export function selectSeedsFromFileSync(
  seedSourceFile,
  {
    count,
    shuffle = true,
    seedSalt = 'baffle-stratified-v1',
    perturbRate = 0.75,
    bfOpsWrapRate = 0.28,
    codeModeWrapRate = 0.4,
    engineerRate = 0.35,
    existingSeedIds = new Set(),
    defaultRepo = 'local',
  } = {},
) {
  if (!seedSourceFile || !fs.existsSync(seedSourceFile) || count <= 0) return [];

  const parseAndPrepare = (ln) => {
    if (!ln.trim()) return null;
    let rawSeed;
    try {
      const obj = JSON.parse(ln);
      if (Array.isArray(obj.messages)) rawSeed = obj;
      else if (typeof obj.prompt === 'string') {
        rawSeed = { messages: [{ role: 'user', content: obj.prompt }], kind: obj.kind || 'general' };
      }
    } catch {
      return null;
    }
    if (!rawSeed) return null;
    const repo = rawSeed.repo || defaultRepo;
    const item = perturbSeedPrompt(rawSeed, {
      perturbRate,
      bfOpsWrapRate,
      codeModeWrapRate,
      engineerRate,
    });
    if (existingSeedIds.has(item.seedId)) return null;
    item.repo = repo;
    return item;
  };

  if (!shuffle) {
    const out = [];
    const seenHashes = new Set();
    forEachJsonlLineSync(seedSourceFile, (ln) => {
      if (out.length >= count) return false;
      const item = parseAndPrepare(ln);
      if (!item) return;
      const pHash = hashConversationMessages(item.messages);
      if (seenHashes.has(pHash)) return;
      seenHashes.add(pHash);
      out.push(item);
    });
    return out;
  }

  // Pass-free constant-RAM per-repo min-heap / reservoir (`k = count` max per repo) keyed by SHA-256!
  // Uses raw JSON line inspection for `repo` + `seedId` BEFORE running `perturbSeedPrompt` on 325k rows,
  // keeping 375 MB `staged_agentic_xl.jsonl` stratified selection well under ~1.2 seconds!
  const repoBuckets = new Map(); // repo -> Array<{ key: number, rawLine: string }>
  let lineIdx = 0;

  forEachJsonlLineSync(seedSourceFile, (ln) => {
    if (!ln.trim()) return;
    const myIdx = lineIdx++;
    // Fast regex extraction of `repo` and `seedId`/`id` avoids JSON.parse + SentinelSanitizer on 99.9% of 325k rows!
    const sidMatch = /"(?:seedId|id)"\s*:\s*"([^"]+)"/.exec(ln);
    const sid = sidMatch ? sidMatch[1] : `ln_${myIdx}`;
    if (existingSeedIds.has(sid)) return;

    const repoMatch = /"repo"\s*:\s*"([^"]+)"/.exec(ln);
    const repo = repoMatch ? repoMatch[1] : defaultRepo;

    const key = crypto.createHash('sha256').update(`${seedSalt}:${sid}:${myIdx}`).digest().readUInt32BE(0);
    let bucket = repoBuckets.get(repo);
    if (!bucket) {
      bucket = [];
      repoBuckets.set(repo, bucket);
    }
    if (bucket.length < count) {
      bucket.push({ key, rawLine: ln });
    } else {
      // Find largest key in small `count`-sized bucket and replace if `key` is smaller
      let maxPos = 0;
      for (let i = 1; i < bucket.length; i++) {
        if (bucket[i].key > bucket[maxPos].key) maxPos = i;
      }
      if (key < bucket[maxPos].key) {
        bucket[maxPos] = { key, rawLine: ln };
      }
    }
  });

  if (repoBuckets.size === 0) return [];

  const sortedRepos = [...repoBuckets.keys()].sort();
  const queues = sortedRepos.map((r) => {
    const arr = repoBuckets.get(r);
    arr.sort((a, b) => a.key - b.key);
    return arr;
  });

  const out = [];
  const seenHashes = new Set();
  const cursors = new Array(queues.length).fill(0);
  while (out.length < count) {
    let progressed = false;
    for (let qi = 0; qi < queues.length && out.length < count; qi++) {
      const q = queues[qi];
      while (cursors[qi] < q.length) {
        const entry = q[cursors[qi]++];
        const item = parseAndPrepare(entry.rawLine);
        if (!item) continue;
        const pHash = hashConversationMessages(item.messages);
        if (seenHashes.has(pHash)) continue;
        seenHashes.add(pHash);
        out.push(item);
        progressed = true;
        break;
      }
    }
    if (!progressed) break;
  }
  return out;
}

export function perturbSeedPrompt(
  seed,
  {
    perturbRate = 0.75,
    bfOpsWrapRate = 0.28,
    codeModeWrapRate = 0.4,
    engineerRate = 0.35,
  } = {},
) {
  if (isAlreadyStagedSeed(seed)) {
    const expectedSentinels = Array.isArray(seed.expectedSentinels)
      ? [...seed.expectedSentinels]
      : extractSentinelTokens(
          seed.messages
            .filter((m) => m && m.role !== 'system')
            .map((m) => m.content || '')
            .join('\n'),
        );
    const convo = seed.messages.filter((m) => m && m.role !== 'system');
    const tags =
      Array.isArray(seed.tags) && seed.tags.length > 0
        ? [...seed.tags]
        : inferRecordTags(seed, { mode: seed.mode, convo });
    return {
      seedId: seed.seedId,
      ...(seed.repo ? { repo: seed.repo } : {}),
      mode: seed.mode,
      perturbation: seed.perturbation,
      tags,
      expectedSentinels,
      ...(seed.chat_template_kwargs ? { chat_template_kwargs: { ...seed.chat_template_kwargs } } : {}),
      messages: seed.messages.map((m) => ({ role: m.role, content: String(m.content || '') })),
    };
  }

  const sanitizer = new SentinelSanitizer({ level: 'pii' });
  const rawMsgs = (seed.messages || [])
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant' || m.role === 'system') && String(m.content || '').trim())
    .map((m) => {
      let txt = String(m.content || '').trim();
      if (m.role === 'user') {
        if (FOREIGN_HARNESS_TAG_RE.test(txt) && txt.includes('Question:')) {
          const qIdx = txt.lastIndexOf('Question:');
          const tail = txt.slice(qIdx + 'Question:'.length).trim();
          const parts = tail.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
          txt = parts.length >= 2 && parts[0] === parts[parts.length - 1] ? parts[0] : tail;
        }
        txt = stripDanglingFuncDirectives(txt);
      }
      return { role: m.role, content: sanitizer.scrub(txt) };
    });

  // Keep prompt prefix ending on the target `user` turn for teacher generation
  let userTurns = rawMsgs.filter((m) => m.role !== 'system');
  while (userTurns.length > 0 && userTurns[userTurns.length - 1].role !== 'user') {
    userTurns = userTurns.slice(0, -1);
  }
  if (userTurns.length === 0) {
    userTurns = [
      {
        role: 'user',
        content: sanitizer.scrub(String(seed.prompt || 'Explain the trade-offs of sliding window attention.')),
      },
    ];
  }

  const seedKey = seed.id || hashConversationMessages(userTurns).slice(0, 16);
  const lastUser = userTurns[userTurns.length - 1].content;
  const convoBlob = userTurns.map((m) => m.content).join('\n');
  const isTextGame = /THOUGHT:[\s\S]*ACTION:/.test(convoBlob) || (seed.tags || []).includes('alfworld');
  // Gate `bf_ops` workspace wrapping and code twists strictly on REAL software/code intent, NOT dataset `kind`!
  const looksSoftwareTask =
    !isTextGame && !NON_CODE_ROLEPLAY_RE.test(convoBlob) && SOFTWARE_INTENT_RE.test(lastUser);

  const rollWrap = deterministicFloat(seedKey, 'wrap');
  const rollPerturb = deterministicFloat(seedKey, 'perturb');
  const expectedSentinels = [];

  const collectSentinels = (msgs) => {
    for (const m of msgs) {
      if (!m || m.role === 'system') continue;
      for (const tok of extractSentinelTokens(m.content)) {
        if (!expectedSentinels.includes(tok)) expectedSentinels.push(tok);
      }
    }
  };

  // Branch 1: Grounded `da_ops` / `bf_ops` Workspace Conversion (~28% of genuine coding/file seeds)
  //   - `codeModeWrapRate` (default 40%): wraps as a multi-file `davai`/`baffle` Code-Mode (`tx` op) task!
  //   - Remaining 60%: wraps as standard declarative `bf_ops` `write`/`replace` with `--baffle:1--` payload!
  if (looksSoftwareTask && rollWrap < bfOpsWrapRate && userTurns.length <= 3) {
    const ws = deterministicPick(WORKSPACE_TEMPLATES, seedKey, 'ws');
    const targetFile = ws.files[0];
    const injectSentinel = deterministicFloat(seedKey, 'sentinel') < 0.45;
    const useCodeMode = deterministicFloat(seedKey, 'code_mode_tx') < codeModeWrapRate;

    if (useCodeMode) {
      const useDavaiDialect = deterministicFloat(seedKey, 'cm_dialect') < 0.7;
      const fenceTag = useDavaiDialect ? 'da_ops' : 'bf_ops';
      const payNs = useDavaiDialect ? 'davai' : 'baffle';
      let userBody = lastUser;
      if (injectSentinel) {
        expectedSentinels.push('@sym:URL_01', '@vault:service/api_token');
        userBody +=
          `\n\nImplement this across the workspace (\`${ws.files.join('`, `')}\`) in ONE transactional \`tx\` operation inside \`\`\`${fenceTag} (with \`--${payNs}:1--\` payload block), ` +
          `configuring upstream endpoint \`@sym:URL_01\` and auth credential \`@vault:service/api_token\` verbatim, and returning a compact summary object.`;
      } else {
        userBody +=
          `\n\nImplement this across the workspace (\`${ws.files.join('`, `')}\`) in ONE transactional \`tx\` operation inside \`\`\`${fenceTag} (with \`--${payNs}:1--\` payload block) ` +
          `using synchronous Copy-on-Write helpers (\`glob\`, \`fileset\`, \`read\`, \`write\`, \`replace\`) and returning a compact summary object.`;
      }

      const grounding = `# Project ${useDavaiDialect ? 'grounding' : 'Grounding'}\nWorking directory: ${ws.cwd}\nPlatform: linux (x64)\nFiles:\n  ${ws.files.join('\n  ')}`;
      const sys = useDavaiDialect
        ? buildDavaiForgeSystemPrompt({ grounding, codeMode: true })
        : buildBaffleSystemPrompt({ grounding, codeMode: true });
      const outMsgs = [
        { role: 'system', content: sys },
        ...userTurns.slice(0, -1),
        { role: 'user', content: userBody },
      ];
      collectSentinels(outMsgs);
      const baseTags = inferRecordTags(seed, { mode: 'bf_ops', convo: outMsgs.slice(1) });
      const tags = [
        ...new Set([
          ...baseTags,
          'code-mode',
          'tx',
          'engineer-mode',
          `dialect:${fenceTag}`,
        ]),
      ];
      return {
        seedId: seedKey,
        mode: 'bf_ops',
        perturbation: injectSentinel ? 'code_mode_tx+sentinel' : 'code_mode_tx',
        tags,
        expectedSentinels,
        chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: true },
        messages: outMsgs,
      };
    }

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
    collectSentinels(outMsgs);
    const tags = inferRecordTags(seed, { mode: 'bf_ops', convo: outMsgs.slice(1) });
    return {
      seedId: seedKey,
      mode: 'bf_ops',
      perturbation: injectSentinel ? 'bf_ops_workspace+sentinel' : 'bf_ops_workspace',
      tags,
      expectedSentinels,
      chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: true },
      messages: outMsgs,
    };
  }

  // Branch 2: Conversational / Reasoning / Coding ChatML with Persona & Constraint Perturbation
  if (isTextGame) {
    collectSentinels(userTurns);
    const tags = inferRecordTags(seed, { mode: 'chat', convo: userTurns });
    return {
      seedId: seedKey,
      mode: 'chat',
      perturbation: 'preserve_env_protocol',
      tags,
      expectedSentinels,
      messages: [...userTurns],
    };
  }

  const useBaffleSysOnChat = !NON_CODE_ROLEPLAY_RE.test(convoBlob) && deterministicFloat(seedKey, 'baffle_chat_sys') < 0.15;
  const wsChat = useBaffleSysOnChat ? deterministicPick(WORKSPACE_TEMPLATES, seedKey, 'ws_chat') : null;
  const sysPersona = useBaffleSysOnChat
    ? buildBaffleSystemPrompt({
        grounding: `# Project Grounding\nWorking directory: ${wsChat.cwd}\nPlatform: linux (x64)\nFiles:\n  ${wsChat.files.join('\n  ')}`,
      })
    : deterministicPick(CHAT_PERSONAS, seedKey, 'persona');
  let mutatedLast = lastUser;
  let perturbation = useBaffleSysOnChat ? 'baffle_sys_chat' : 'persona_only';

  const useEngineerNextSteps = looksSoftwareTask && deterministicFloat(seedKey, 'engineer_next_steps') < engineerRate;

  if (rollPerturb < perturbRate) {
    if (looksSoftwareTask && deterministicFloat(seedKey, 'twist') < 0.65) {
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

  if (useEngineerNextSteps) {
    const shellChoice = deterministicFloat(seedKey, 'eng_shell') < 0.5 ? 'powershell' : 'bash';
    mutatedLast +=
      `\n\nEnd your response with a concise \`### Next Steps\` section containing a fenced \`${shellChoice}\` block ` +
      `with 2–3 copy-pasteable commands showing exact runargs and key flag options (e.g. test/verify vs. live run), grounded strictly in your solution.`;
    perturbation = `${perturbation}+engineer_next_steps`;
  }

  const finalConvo = [...userTurns.slice(0, -1), { role: 'user', content: mutatedLast }];
  collectSentinels(finalConvo);
  const baseChatTags = inferRecordTags(seed, { mode: 'chat', convo: finalConvo });
  const tags = useEngineerNextSteps
    ? [...new Set([...baseChatTags, 'next-steps-runargs', 'engineer-mode'])]
    : baseChatTags;

  return {
    seedId: seedKey,
    mode: 'chat',
    perturbation,
    tags,
    expectedSentinels,
    ...(useEngineerNextSteps || useBaffleSysOnChat
      ? {
          chat_template_kwargs: {
            enable_ops: Boolean(useBaffleSysOnChat),
            enable_tx: false,
            enable_engineer: Boolean(useEngineerNextSteps),
          },
        }
      : {}),
    messages: [{ role: 'system', content: sysPersona }, ...finalConvo],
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
  const {
    mode = 'chat',
    expectedSentinels = [],
    cotMode = 'strip',
    tags = [],
  } = ctx;
  const requireTx = Array.isArray(tags) && tags.includes('code-mode');
  const requireNextSteps = Array.isArray(tags) && tags.includes('next-steps-runargs');
  const targetDialect = Array.isArray(tags) && tags.includes('dialect:da_ops') ? 'da_ops' : 'bf_ops';
  const finishReason = String(cand?.finishReason || '');
  if (finishReason.startsWith('http_') || finishReason.startsWith('err:')) {
    const tag = finishReason.split(':', 1)[0];
    return { valid: false, score: -1.0, reason: tag, formatted: '', rawClean: '' };
  }

  const rawCombined = String(cand?.text || '');
  const stripped = stripResidualThinkTags(rawCombined);
  const extractedThinking = sanitizeReasoningContent(
    String(cand?.thinking || stripped.extractedThink || stripped.extractedThinking || '').trim(),
  );
  let cleanBody = stripped.cleanText.trim();

  // Check `finishReason === 'length'` BEFORE `empty_or_truncated`! Always-reasoning models (e.g. Ergo)
  // that exhaust `max_tokens` inside `<think>` have `cleanBody === ""` — reporting `hit_max_tokens_length`
  // instead of `empty_or_truncated` tells the operator immediately to raise `--max-tokens`!
  if (finishReason === 'length') {
    return { valid: false, score: -0.6, reason: 'hit_max_tokens_length', formatted: '', rawClean: cleanBody };
  }
  if (!cleanBody || cleanBody.length < 12) {
    return { valid: false, score: -1.0, reason: 'empty_or_truncated', formatted: '', rawClean: cleanBody };
  }
  if (!scanForRawSecrets(cleanBody).clean || (extractedThinking && !scanForRawSecrets(extractedThinking).clean)) {
    return { valid: false, score: -1.0, reason: 'raw_secret_leak', formatted: '', rawClean: cleanBody, thinking: '' };
  }
  let transpiledFromDsml = false;
  if (mode === 'bf_ops' && cleanBody.includes('DSML')) {
    const dsmlRes = transpileDsmlToBfOps(cleanBody, { dialect: targetDialect });
    if (dsmlRes.transpiled) {
      cleanBody = dsmlRes.text;
      transpiledFromDsml = true;
    }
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
    let proto = scoreCompletion(cleanBody, { expectedSentinels, requireOps: true, requireTx });
    if (proto.validProtocol && (proto.breakdown.payloadDiscipline === 0 || proto.hasInlineMultiline)) {
      const lifted = canonicalizeMultilinePayloads(cleanBody, { dialect: targetDialect });
      if (lifted) {
        const recheck = scoreCompletion(lifted, { expectedSentinels, requireOps: true, requireTx });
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
    if (requireTx && !proto.emittedTx) {
      return {
        valid: false,
        score: 0.25,
        reason: 'code-mode-missed-tx-opportunity',
        formatted: cleanBody,
        rawClean: String(cand?.text || '').trim(),
      };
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
      reason: missingSentinels.length
        ? 'missing_sentinel'
        : transpiledFromDsml
          ? 'ok_transpiled_dsml'
          : liftedFromInline
            ? 'ok_lifted_payload'
            : 'ok',
      formatted,
      cleanBody,
      thinking: extractedThinking,
      rawClean: String(cand?.text || '').trim(),
      liftedFromInline,
      transpiledFromDsml,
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

  if (requireNextSteps) {
    if (!hasOperatorNextStepsBlock(cleanBody)) {
      return {
        valid: false,
        score: 0.35,
        reason: 'missing-next-steps-runargs',
        formatted: cleanBody,
        rawClean: cleanBody,
      };
    }
    score += 0.06;
  }

  const formatted = formatWithCotPolicy(cleanBody, extractedThinking, cotMode);
  return {
    valid: score >= 0.75,
    score: Number(score.toFixed(4)),
    reason: 'ok',
    formatted,
    cleanBody,
    thinking: extractedThinking,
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
 *   - ALWAYS preserves non-empty `reasoning_content` on the assistant message (even when `cotMode === 'strip'`)
 *     so expensive $25/hr frontier teacher CoT is banked once on disk and can be toggled on/off at train time
 *     via `baffle forge train --cot keep|strip`!
 *   - Automatically extracts a natural on-distribution `cDPO` pair (`chosen` vs `rejected`) whenever
 *     another teacher produced a lower-scoring or protocol-violating completion with clear margin!
 *
 * @param {{ seedId: string, mode: 'bf_ops'|'chat', perturbation?: string, expectedSentinels?: string[], messages: {role: string, content: string}[] }} item
 * @param {Array<{ model: string, text: string, thinking?: string, finishReason?: string }>} candidates
 * @param {{ cotMode?: 'strip'|'keep'|'adaptive', minDpoScoreGap?: number }} [opts]
 */
export function rankDistillCandidates(item, candidates = [], opts = {}) {
  const { cotMode = 'strip', minDpoScoreGap = 0.12 } = opts;
  const itemTags = Array.isArray(item.tags) ? item.tags : [];
  const evaluated = candidates.map((c) => ({
    model: c.model || 'unknown',
    ...(c?.logprobsSidecar ? { logprobsSidecar: c.logprobsSidecar } : {}),
    ...scoreDistillCandidate(c, {
      mode: item.mode,
      expectedSentinels: item.expectedSentinels || [],
      cotMode,
      tags: itemTags,
    }),
  }));

  const valid = evaluated.filter((e) => e.valid).sort((a, b) => b.score - a.score);
  if (valid.length === 0) {
    return { accepted: false, sftRow: null, dpoPair: null, evaluated };
  }

  const winner = valid[0];
  const rowTags = inferRecordTags(item, { mode: item.mode });
  if (winner.thinking && !rowTags.includes('has-cot')) rowTags.push('has-cot');

  const assistantMsg = {
    role: 'assistant',
    content: winner.formatted,
    ...(winner.thinking ? { reasoning_content: winner.thinking } : {}),
  };

  const effDialect =
    item.mode === 'bf_ops'
      ? rowTags.includes('dialect:da_ops')
        ? 'da_ops'
        : 'bf_ops'
      : 'prose';

  const sftRow = {
    source: `distill:${item.seedId}`,
    ...(item.repo ? { repo: item.repo } : {}),
    harness: 'distilled',
    dialect: effDialect,
    tags: rowTags,
    ...(item.chat_template_kwargs ? { chat_template_kwargs: item.chat_template_kwargs } : {}),
    ...(winner.logprobsSidecar ? { logprobs_sidecar: winner.logprobsSidecar } : {}),
    teacher: winner.model,
    perturbation: item.perturbation || 'none',
    score: winner.score,
    messages: [...item.messages, assistantMsg],
  };

  // Build natural multi-teacher contrastive DPO pair if a runner-up failed protocol or trailed by `minDpoScoreGap`!
  let dpoPair = null;
  if (winner.liftedFromInline && winner.rawClean && winner.rawClean !== winner.formatted) {
    dpoPair = {
      source: `distill:${item.seedId}`,
      ...(item.repo ? { repo: item.repo } : {}),
      harness: 'distilled',
      tags: rowTags,
      ...(item.chat_template_kwargs ? { chat_template_kwargs: item.chat_template_kwargs } : {}),
      failureMode: 'distill-inline-json',
      teacherChosen: winner.model,
      teacherRejected: winner.model,
      prompt: item.messages,
      chosen: winner.formatted,
      ...(winner.thinking ? { chosenReasoning: winner.thinking, rejectedReasoning: winner.thinking } : {}),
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
      // Prefer informative protocol/Code-Mode/Engineer misses over near-empty garbage
      const bestNeg =
        losers.find((l) =>
          [
            'code-mode-missed-tx-opportunity',
            'missing-next-steps-runargs',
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
          ...(item.repo ? { repo: item.repo } : {}),
          harness: 'distilled',
          tags: rowTags,
          ...(item.chat_template_kwargs ? { chat_template_kwargs: item.chat_template_kwargs } : {}),
          failureMode: `distill-${bestNeg.reason}`,
          teacherChosen: winner.model,
          teacherRejected: bestNeg.model,
          scoreGap: Number((winner.score - bestNeg.score).toFixed(4)),
          prompt: item.messages,
          chosen: winner.formatted,
          ...(winner.thinking ? { chosenReasoning: winner.thinking } : {}),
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
  let explicitMaxTokens = false;
  let temperature = null;
  let reasoningEffort = 'low';
  let explicitEffort = false;
  let allowDsml = false;
  let requestTimeoutS = 0; // 0 = auto-scaled inside `forge_distill.py` (>= 1800s, scaled by maxTokens & concurrency)
  let shuffle = null; // null = auto (`true` when reading `--seeds <file>` in teacher mode, `false` otherwise)
  let cotMode = 'strip'; // 'strip' | 'keep' | 'adaptive'
  let perturbRate = 0.75;
  let bfOpsWrapRate = 0.28;
  let codeModeWrapRate = 0.4;
  let engineerRate = 0.35;
  let append = true;
  let rebuildDataset = true;
  let noTui = false;
  let dryRun = false;
  let stageOnly = false;
  let validateFile = '';
  let evenWeights = false;
  let dumpNormalized = '';
  let perSourceTimeoutS = 900;
  let moonshinerSlice = ''; // '' | 'all' | 'systems' | 'behavior'
  let moonshinerDir = '';
  let logprobsTopK = 0;
  let logprobsDir = '';
  let outSft = path.join(outDir, 'sft_distilled.jsonl');
  let outDpo = path.join(outDir, 'dpo_distilled.jsonl');
  let outStaged = path.join(outDir, 'staged_seeds.jsonl');

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--preset') preset = String(argv[++i] || preset).toLowerCase();
    else if (a === '--hf' || a === '--dataset') hfSpecs.push(String(argv[++i] || ''));
    else if (a === '--seeds' || a === '--input') seedsFile = argv[++i] || '';
    else if (a === '--moonshiner') {
      const maybeSlice = argv[i + 1] && !argv[i + 1].startsWith('-') ? String(argv[++i]).toLowerCase() : 'all';
      moonshinerSlice = ['all', 'systems', 'behavior'].includes(maybeSlice) ? maybeSlice : 'all';
    } else if (a === '--moonshiner-dir') {
      moonshinerDir = argv[++i] || '';
      if (!moonshinerSlice) moonshinerSlice = 'all';
    } else if (a === '--logprobs-topk' || a === '--logprobs') {
      const rawK = argv[i + 1] && !argv[i + 1].startsWith('-') ? Number(argv[++i]) : 64;
      logprobsTopK = Math.max(1, Math.min(256, Math.trunc(rawK || 64)));
    } else if (a === '--logprobs-dir') {
      logprobsDir = argv[++i] || '';
    }
    else if (a === '--teachers' || a === '--models' || a === '-m') teachersRaw = argv[++i] || teachersRaw;
    else if (a === '--samples-per-teacher' || a === '-k') samplesPerTeacher = Math.max(1, Number(argv[++i] || 1));
    else if (a === '--count' || a === '-n' || a === '--limit') count = Math.max(1, Number(argv[++i] || count));
    else if (a === '--concurrency' || a === '--batch') concurrency = Math.max(1, Number(argv[++i] || concurrency));
    else if (a === '--max-tokens') {
      maxTokens = Math.max(256, Number(argv[++i] || maxTokens));
      explicitMaxTokens = true;
    } else if (a === '--temp' || a === '--temperature') {
      const tVal = Number(argv[++i]);
      if (Number.isFinite(tVal)) temperature = tVal;
    } else if (a === '--effort' || a === '--reasoning-effort') {
      reasoningEffort = String(argv[++i] || reasoningEffort).trim();
      explicitEffort = true;
    } else if (a === '--allow-dsml') {
      allowDsml = true;
    } else if (a === '--request-timeout' || a === '--timeout') {
      requestTimeoutS = Math.max(60, Number(argv[++i] || 1800));
    } else if (a === '--shuffle' || a === '--stratify') shuffle = true;
    else if (a === '--no-shuffle' || a === '--sequential') shuffle = false;
    else if (a === '--cot') cotMode = String(argv[++i] || cotMode).toLowerCase();
    else if (a === '--keep-think' || a === '--think') cotMode = 'adaptive';
    else if (a === '--strip-think' || a === '--no-think') cotMode = 'strip';
    else if (a === '--perturb-rate') perturbRate = Number(argv[++i] ?? perturbRate);
    else if (a === '--bf-ops-rate') bfOpsWrapRate = Number(argv[++i] ?? bfOpsWrapRate);
    else if (a === '--code-mode-rate' || a === '--tx-rate') codeModeWrapRate = Number(argv[++i] ?? codeModeWrapRate);
    else if (a === '--engineer-rate' || a === '--next-steps-rate') engineerRate = Number(argv[++i] ?? engineerRate);
    else if (a === '--out') outSft = argv[++i] || outSft;
    else if (a === '--out-dpo') outDpo = argv[++i] || outDpo;
    else if (a === '--overwrite') append = false;
    else if (a === '--no-merge-dataset') rebuildDataset = false;
    else if (a === '--plain' || a === '--no-tui') noTui = true;
    else if (a === '--dry-run') dryRun = true;
    else if (a === '--stage-only' || a === '--seeds-only') stageOnly = true;
    else if (a === '--validate') {
      const maybePath = argv[i + 1] && !argv[i + 1].startsWith('-') ? argv[++i] : '';
      validateFile = maybePath || path.join(outDir, 'staged_seeds.jsonl');
    }
    // Inspection aid: weights exist to shape a TRAINING mix, which is the wrong sampling for
    // reading a corpus — a 6% source yields 12 rows out of 200. Equalize to compare sources.
    else if (a === '--even-weights' || a === '--uniform') evenWeights = true;
    // Writes the normalizer's output verbatim, before perturbation. This is as close to the raw
    // upstream row as the pipeline can get on the host: `fetch_hf_seed_prompts` normalizes inside
    // the Modal container and returns seeds, never the original dataset rows.
    else if (a === '--dump-normalized') {
      const maybeDump = argv[i + 1] && !argv[i + 1].startsWith('-') ? argv[++i] : '';
      dumpNormalized = maybeDump || path.join(outDir, 'normalized_seeds.jsonl');
    }
    // Bounds time spent on ONE repo so a slow or heavily-rejected corpus cannot starve the
    // sources listed after it.
    else if (a === '--per-source-timeout') perSourceTimeoutS = Math.max(30, Number(argv[++i] || perSourceTimeoutS));
    else if (a === '--out-staged') outStaged = argv[++i] || outStaged;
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

  // Raise default `maxTokens` floor (`>= 24576` on `alwaysReasoning` teachers like `Amazon-FMR/Ergo`,
  // `>= 16384` on `muse_glimmer` / `qwen4_moe`) and honor per-family `defaultReasoningEffort` (`xhigh` / `high`)!
  if (!explicitMaxTokens && teachers.some((t) => getModelSpec(t.model)?.alwaysReasoning)) {
    maxTokens = Math.max(maxTokens, 24576);
  } else if (
    !explicitMaxTokens &&
    teachers.some((t) => ['muse_glimmer', 'qwen4_moe'].includes(getModelSpec(t.model)?.family))
  ) {
    maxTokens = Math.max(maxTokens, 16384);
  }
  if (!explicitEffort && teachers.length > 0) {
    const teacherEfforts = [
      ...new Set(teachers.map((t) => getModelSpec(t.model)?.defaultReasoningEffort).filter(Boolean)),
    ];
    if (teacherEfforts.length === 1 && teachers.every((t) => Boolean(getModelSpec(t.model)?.defaultReasoningEffort))) {
      reasoningEffort = teacherEfforts[0];
    }
  }

  const effectiveShuffle = shuffle !== null ? shuffle : Boolean(seedsFile && !stageOnly);

  // Resolve HF sources
  let sources =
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

  if (evenWeights && sources.length) {
    sources = sources.map((s) => ({ ...s, weight: 1 / sources.length }));
  }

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
    explicitMaxTokens,
    temperature,
    reasoningEffort,
    explicitEffort,
    allowDsml,
    requestTimeoutS,
    shuffle: effectiveShuffle,
    cotMode,
    perturbRate,
    bfOpsWrapRate,
    codeModeWrapRate,
    engineerRate,
    append,
    rebuildDataset,
    noTui,
    dryRun,
    stageOnly,
    validateFile,
    evenWeights,
    dumpNormalized,
    perSourceTimeoutS,
    moonshinerSlice,
    moonshinerDir,
    logprobsTopK,
    logprobsDir: logprobsDir || (logprobsTopK > 0 ? path.join(path.dirname(outSft), 'logprobs') : ''),
    outSft,
    outDpo,
    outStaged,
  };
}

export function formatForgeDistillDryRun(cfg) {
  const teacherLines = cfg.teachers
    .map((t) => `${t.model} @ ${t.gpu}${cfg.samplesPerTeacher > 1 ? ` (×${cfg.samplesPerTeacher})` : ''}`)
    .join(', ');
  let srcLines = cfg.seedsFile
    ? `local seeds (${cfg.seedsFile}${cfg.shuffle ? ', stratified+shuffled' : ''})`
    : cfg.moonshinerSlice
      ? `local moonshiner seeds (slice=${cfg.moonshinerSlice}${cfg.moonshinerDir ? `, dir=${cfg.moonshinerDir}` : ''})`
      : cfg.sources.map((s) => `${s.repo} (${Math.round(s.weight * 100)}%)`).join(', ');
  if (cfg.seedsFile && cfg.dryRun && !cfg.stageOnly && fs.existsSync(cfg.seedsFile)) {
    try {
      const preview = selectSeedsFromFileSync(cfg.seedsFile, {
        count: cfg.count,
        shuffle: cfg.shuffle,
        perturbRate: cfg.perturbRate,
        bfOpsWrapRate: cfg.bfOpsWrapRate,
        codeModeWrapRate: cfg.codeModeWrapRate,
        engineerRate: cfg.engineerRate,
      });
      const byRepo = {};
      let preStaged = 0;
      for (const it of preview) {
        const r = it.repo || 'local';
        byRepo[r] = (byRepo[r] || 0) + 1;
        if (it.perturbation) preStaged++;
      }
      const mix = Object.entries(byRepo)
        .sort((a, b) => b[1] - a[1])
        .map(([r, n]) => `${r.split('/').pop()}=${n}`)
        .join(', ');
      if (mix) srcLines += `\n  Sampled Mix  : ${preview.length} seeds [${mix}] (staged_passthrough=${preStaged})`;
    } catch {
      /* ignore preview read errors */
    }
  }
  return (
    `Baffle Forge Sovereign Multi-Teacher Distiller [100% Ephemeral Modal — Zero External APIs]\n` +
    `  Target Seeds : ${cfg.count} prompts · Sources: ${srcLines}\n` +
    `  Perturbation : rate=${cfg.perturbRate} · bf_ops=${cfg.bfOpsWrapRate} (tx=${cfg.codeModeWrapRate}) · engineer=${cfg.engineerRate} · CoT=${cfg.cotMode}\n` +
    `  Teachers (K=${cfg.teachers.length * cfg.samplesPerTeacher}) : ${teacherLines} (concurrency=${cfg.concurrency}, maxTokens=${cfg.maxTokens}, effort=${cfg.reasoningEffort || 'low'}${cfg.temperature !== null && cfg.temperature !== undefined ? `, temp=${cfg.temperature}` : ''}${cfg.allowDsml ? ', allowDsml=on' : ''}${cfg.logprobsTopK > 0 ? `, logprobsTopK=${cfg.logprobsTopK}` : ''})\n` +
    (cfg.stageOnly
      ? `  Mode         : STAGE ONLY — pull + scrub + perturb seeds, zero teacher GPU spend\n` +
        `  Outputs      : ${cfg.outStaged}\n`
      : `  Outputs      : ${cfg.outSft}\n` +
        `                 ${cfg.outDpo} (${cfg.append ? 'append + dedupe' : 'overwrite'})\n`)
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
    fs.mkdirSync(cfg.outDir, { recursive: true });
    fs.mkdirSync(path.dirname(cfg.outSft), { recursive: true });
    fs.mkdirSync(path.dirname(cfg.outDpo), { recursive: true });

    // Load already-distilled seed IDs + attempted/rejected seed IDs + content hashes so resumed sweeps
    // advance cleanly across `staged_agentic_xl.jsonl` without re-sampling accepted OR rejected prompts!
    const attemptedLedgerPath = `${cfg.outSft}.attempted.jsonl`;
    if (!cfg.append && fs.existsSync(attemptedLedgerPath)) {
      try {
        fs.unlinkSync(attemptedLedgerPath);
      } catch {
        /* ignore */
      }
    }

    const existingSeedIds = new Set();
    const seenSftHashes = new Set();
    let skippedAcceptedSeeds = 0;
    let skippedAttemptedSeeds = 0;
    if (cfg.append && fs.existsSync(cfg.outSft)) {
      forEachJsonlLineSync(cfg.outSft, (ln) => {
        if (!ln.trim()) return;
        try {
          const r = JSON.parse(ln);
          if (typeof r.source === 'string' && r.source.startsWith('distill:')) {
            const sid = r.source.slice('distill:'.length);
            if (!existingSeedIds.has(sid)) {
              existingSeedIds.add(sid);
              skippedAcceptedSeeds++;
            }
          }
          if (Array.isArray(r.messages)) seenSftHashes.add(hashConversationMessages(r.messages));
        } catch {
          /* ignore */
        }
      });
    }
    if (cfg.append && fs.existsSync(attemptedLedgerPath)) {
      forEachJsonlLineSync(attemptedLedgerPath, (ln) => {
        if (!ln.trim()) return;
        try {
          const r = JSON.parse(ln);
          if (typeof r.seedId === 'string' && r.seedId && !existingSeedIds.has(r.seedId)) {
            existingSeedIds.add(r.seedId);
            skippedAttemptedSeeds++;
          }
        } catch {
          /* ignore */
        }
      });
    }

    const runner = cfg.modalRunnerOverride || resolveModalRunner();
    const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? DISTILL_SCRIPT : x));
    if (!cfg.modalRunnerOverride && runner.prefixArgs[0] === '-m') setModalPythonCmd(runner.cmd);
    const hfTok = discoverLocalHfToken({ home: cfg.home });

    // Step 1: Resolve seed source file (`--seeds <file.jsonl>`, local `--moonshiner`, or Modal CPU `--fetch-seeds-only`)
    let seedSourceFile = cfg.seedsFile && fs.existsSync(cfg.seedsFile) ? cfg.seedsFile : '';
    if (!seedSourceFile && cfg.moonshinerSlice) {
      const harvested = harvestMoonshinerTasks({
        seedsRoot: cfg.moonshinerDir || undefined,
        slice: cfg.moonshinerSlice,
        count: cfg.count + existingSeedIds.size,
        dialect: 'bf_ops',
        codeMode: cfg.codeModeWrapRate > 0,
      });
      if (!harvested.ok || harvested.tasks.length === 0) {
        throw new Error(
          `No Moonshiner seeds found for slice='${cfg.moonshinerSlice}' (searched ${harvested.seedsRoot || 'default workspace paths'})`,
        );
      }
      const tmpMsOut = path.join(cfg.outDir, '_raw_moonshiner_seeds_cache.jsonl');
      fs.writeFileSync(
        tmpMsOut,
        harvested.tasks.map((t) => JSON.stringify(toStagedDistillSeed(t))).join('\n') + '\n',
        'utf8',
      );
      this.emit(
        'log',
        `[distill] Harvested ${harvested.tasks.length} local Moonshiner seeds (${JSON.stringify(harvested.bySlice)}) with $0 GPU/CPU cloud spend.`,
      );
      seedSourceFile = tmpMsOut;
    } else if (!seedSourceFile) {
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
          '--per-source-timeout-s',
          String(cfg.perSourceTimeoutS),
          '--out-file',
          tmpSeedsOut,
        ],
        hfTok,
      );
      if (fs.existsSync(tmpSeedsOut)) seedSourceFile = tmpSeedsOut;
    }

    // Step 2: Stream, perturb, validate & deduplicate in constant RAM (supports 500k+ rows / multi-GB JSONL!)
    const batchPromptHashes = new Set();
    const profileAccum = new Map();
    const dropped = { alreadyDistilled: {}, duplicate: {}, overCount: {} };
    const bump = (bucket, repo) => {
      bucket[repo] = (bucket[repo] || 0) + 1;
    };
    const ensureProfile = (repo) => {
      if (!profileAccum.has(repo)) {
        profileAccum.set(repo, {
          normalized: 0,
          userTurnCounts: [],
          charLens: [],
          withToolEvidence: 0,
          endsOnUser: 0,
        });
      }
      return profileAccum.get(repo);
    };

    let rawSeedsCount = 0;

    // Step 2b (`--stage-only`): stream directly to `outStaged` (and optional `dumpNormalized`) with zero array/string blowup!
    if (cfg.stageOnly) {
      fs.mkdirSync(path.dirname(cfg.outStaged), { recursive: true });
      const stagedFd = fs.openSync(cfg.outStaged, 'w');
      let dumpFd = null;
      if (cfg.dumpNormalized) {
        fs.mkdirSync(path.dirname(cfg.dumpNormalized), { recursive: true });
        dumpFd = fs.openSync(cfg.dumpNormalized, 'w');
      }

      const bySource = {};
      const byMode = { bf_ops: 0, chat: 0 };
      const byTag = {};
      const multiTurnBySource = {};
      let sentinelSeeds = 0;
      let injectedSentinelSeeds = 0;
      let multiTurnSeeds = 0;
      let totalPrompts = 0;
      let validRows = 0;
      let invalidRows = 0;
      const valIssues = [];

      try {
        if (seedSourceFile && fs.existsSync(seedSourceFile)) {
          forEachJsonlLineSync(seedSourceFile, (ln) => {
            if (!ln.trim()) return;
            let rawSeed;
            try {
              const obj = JSON.parse(ln);
              if (Array.isArray(obj.messages)) rawSeed = obj;
              else if (typeof obj.prompt === 'string') {
                rawSeed = { messages: [{ role: 'user', content: obj.prompt }], kind: obj.kind || 'general' };
              }
            } catch {
              return;
            }
            if (!rawSeed) return;
            rawSeedsCount++;

            const repo = rawSeed.repo || (cfg.seedsFile ? 'local' : 'unknown');
            const prof = ensureProfile(repo);
            prof.normalized++;
            const normMsgs = Array.isArray(rawSeed.messages) ? rawSeed.messages : [];
            const normConvo = normMsgs.filter((m) => m.role !== 'system');
            prof.userTurnCounts.push(normConvo.filter((m) => m.role === 'user').length);
            prof.charLens.push(normConvo.reduce((a, m) => a + String(m.content || '').length, 0));
            if (normConvo.length && normConvo[normConvo.length - 1].role === 'user') prof.endsOnUser++;
            if (/\[tool_call|\[tool_result|<tool_call>|"tool_calls"/.test(normConvo.map((m) => m.content).join('\n'))) {
              prof.withToolEvidence++;
            }

            if (dumpFd !== null) {
              fs.writeSync(dumpFd, JSON.stringify({ ...rawSeed, tags: inferRecordTags(rawSeed) }) + '\n');
            }

            if (totalPrompts >= cfg.count) {
              bump(dropped.overCount, repo);
              return;
            }
            const item = perturbSeedPrompt(rawSeed, {
              perturbRate: cfg.perturbRate,
              bfOpsWrapRate: cfg.bfOpsWrapRate,
              codeModeWrapRate: cfg.codeModeWrapRate,
              engineerRate: cfg.engineerRate,
            });
            if (existingSeedIds.has(item.seedId)) {
              bump(dropped.alreadyDistilled, repo);
              return;
            }
            const pHash = hashConversationMessages(item.messages);
            if (batchPromptHashes.has(pHash)) {
              bump(dropped.duplicate, repo);
              return;
            }
            batchPromptHashes.add(pHash);

            bySource[repo] = (bySource[repo] || 0) + 1;
            byMode[item.mode] = (byMode[item.mode] || 0) + 1;
            for (const t of item.tags || []) byTag[t] = (byTag[t] || 0) + 1;

            const convo = item.messages.filter((m) => m.role !== 'system');
            if (convo.length > 1) {
              multiTurnSeeds++;
              multiTurnBySource[repo] = (multiTurnBySource[repo] || 0) + 1;
            }

            const convoBlob = convo.map((m) => m.content).join('\n');
            if (/@sym:|@vault:/.test(convoBlob)) {
              sentinelSeeds++;
              if (
                String(item.perturbation || '').includes('sentinel') &&
                item.expectedSentinels.some((s) => s === '@vault:service/api_token' || s === '@sym:URL_01')
              ) {
                injectedSentinelSeeds++;
              }
            }

            const stagedRec = {
              seedId: item.seedId,
              repo,
              mode: item.mode,
              turns: convo.length,
              tags: item.tags || [],
              perturbation: item.perturbation,
              expectedSentinels: item.expectedSentinels,
              ...(item.chat_template_kwargs ? { chat_template_kwargs: item.chat_template_kwargs } : {}),
              messages: item.messages,
            };
            const vRes = validateDatasetRecord(stagedRec, { kind: 'staged', index: totalPrompts });
            if (vRes.ok) validRows++;
            else {
              invalidRows++;
              for (const iss of vRes.issues) {
                if (valIssues.length < 25) valIssues.push(iss);
              }
            }

            fs.writeSync(stagedFd, JSON.stringify(stagedRec) + '\n');
            totalPrompts++;
          });
        }
      } finally {
        fs.closeSync(stagedFd);
        if (dumpFd !== null) fs.closeSync(dumpFd);
      }

      const med = (arr) => {
        if (!arr.length) return 0;
        const s = [...arr].sort((a, b) => a - b);
        return s[Math.floor((s.length - 1) / 2)];
      };
      const maxOf = (arr) => {
        let m = 0;
        for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
        return m;
      };
      const corpusProfile = {};
      for (const [repo, p] of profileAccum) {
        corpusProfile[repo] = {
          normalized: p.normalized,
          staged: bySource[repo] || 0,
          maxUserTurns: maxOf(p.userTurnCounts),
          medUserTurns: med(p.userTurnCounts),
          multiUserTurnRows: p.userTurnCounts.filter((n) => n > 1).length,
          medChars: med(p.charLens),
          maxChars: maxOf(p.charLens),
          endsOnUser: p.endsOnUser,
          withToolEvidence: p.withToolEvidence,
          droppedDuplicate: dropped.duplicate[repo] || 0,
          droppedAlreadyDistilled: dropped.alreadyDistilled[repo] || 0,
          droppedOverCount: dropped.overCount[repo] || 0,
        };
      }

      const emptySources = (cfg.sources || [])
        .map((s) => s.repo)
        .filter((repo) => !bySource[repo]);

      const validation = {
        ok: invalidRows === 0 && totalPrompts > 0,
        filePath: cfg.outStaged,
        totalRows: totalPrompts,
        validRows,
        invalidRows,
        untaggedRows: 0,
        byTag,
        bySource,
        issues: valIssues,
      };

      return {
        staged: true,
        corpusProfile,
        dumpNormalized: cfg.dumpNormalized || null,
        multiTurnSeeds,
        multiTurnBySource,
        injectedSentinelSeeds,
        organicSentinelSeeds: Math.max(0, sentinelSeeds - injectedSentinelSeeds),
        totalPrompts,
        requested: cfg.count,
        rawSeeds: rawSeedsCount,
        skippedExisting: existingSeedIds.size,
        bySource,
        byMode,
        byTag,
        emptySources,
        sentinelSeeds,
        validation,
        outStaged: cfg.outStaged,
        acceptedSft: 0,
        emittedDpo: 0,
        byTeacher: {},
      };
    }

    // Teacher batch mode: select (optionally stratified across repos) & stream perturbed prompts to `promptsTmp`
    const perturbedItems = selectSeedsFromFileSync(seedSourceFile, {
      count: cfg.count,
      shuffle: Boolean(cfg.shuffle),
      perturbRate: cfg.perturbRate,
      bfOpsWrapRate: cfg.bfOpsWrapRate,
      codeModeWrapRate: cfg.codeModeWrapRate,
      engineerRate: cfg.engineerRate,
      existingSeedIds,
      defaultRepo: cfg.seedsFile ? 'local' : 'unknown',
    });

    const promptsTmp = path.join(cfg.outDir, '_perturbed_prompts_batch.jsonl');
    const repliesTmp = path.join(cfg.outDir, '_teacher_replies_batch.jsonl');
    const sampledBySource = {};
    const promptsFd = fs.openSync(promptsTmp, 'w');
    try {
      for (const item of perturbedItems) {
        const r = item.repo || (cfg.seedsFile ? 'local' : 'unknown');
        sampledBySource[r] = (sampledBySource[r] || 0) + 1;
        fs.writeSync(
          promptsFd,
          JSON.stringify({
            seedId: item.seedId,
            mode: item.mode,
            ...(cfg.temperature !== null && cfg.temperature !== undefined ? { temperature: cfg.temperature } : {}),
            ...(cfg.reasoningEffort ? { reasoning_effort: cfg.reasoningEffort } : {}),
            ...(cfg.allowDsml ? { allow_dsml: true } : {}),
            ...(item.chat_template_kwargs ? { chat_template_kwargs: item.chat_template_kwargs } : {}),
            messages: item.messages,
          }) + '\n',
        );
      }
    } finally {
      fs.closeSync(promptsFd);
    }

    if (perturbedItems.length === 0) {
      try {
        if (fs.existsSync(promptsTmp)) fs.unlinkSync(promptsTmp);
      } catch {
        /* ignore */
      }
      return {
        acceptedSft: 0,
        emittedDpo: 0,
        totalPrompts: 0,
        skippedExisting: existingSeedIds.size,
        sampledBySource: {},
        byTeacher: {},
        rejectedByReason: {},
        teacherStats: {},
      };
    }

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
        ...(cfg.explicitMaxTokens ? ['--explicit-max-tokens'] : []),
        ...(cfg.requestTimeoutS > 0 ? ['--request-timeout-s', String(cfg.requestTimeoutS)] : []),
        ...(cfg.logprobsTopK > 0
          ? ['--logprobs-top-k', String(cfg.logprobsTopK), '--logprobs-dir', String(cfg.logprobsDir)]
          : []),
        ...(!cfg.append ? ['--no-reply-cache'] : []),
      ],
      hfTok,
    );

    // Group teacher replies by `seedId`
    const repliesBySeed = new Map();
    if (fs.existsSync(repliesTmp)) {
      forEachJsonlLineSync(repliesTmp, (ln) => {
        if (!ln.trim()) return;
        try {
          const rec = JSON.parse(ln);
          if (!repliesBySeed.has(rec.seedId)) repliesBySeed.set(rec.seedId, []);
          repliesBySeed.get(rec.seedId).push(...(rec.candidates || []));
        } catch {
          /* ignore */
        }
      });
    }

    // Step 4: Score, rank Best-of-K, accumulate per-teacher & rejection telemetry, and write SFT + DPO!
    const sftFlag = cfg.append ? 'a' : 'w';
    const sftFd = fs.openSync(cfg.outSft, sftFlag);
    const dpoFd = fs.openSync(cfg.outDpo, sftFlag);
    const attemptedFd = fs.openSync(attemptedLedgerPath, sftFlag);
    let acceptedSft = 0;
    let emittedDpo = 0;
    let savedReasoningRows = 0;
    const byTeacher = {};
    const rejectedByReason = {};
    const teacherAccum = new Map();

    const ensureTeacherStat = (rawModel) => {
      const baseModel = String(rawModel || 'unknown').split('#', 1)[0];
      if (!teacherAccum.has(baseModel)) {
        teacherAccum.set(baseModel, {
          candidates: 0,
          valid: 0,
          accepted: 0,
          httpErrors: 0,
          hitLengthCap: 0,
          totalThinkChars: 0,
          totalTextChars: 0,
          reasons: {},
        });
      }
      return teacherAccum.get(baseModel);
    };

    try {
      for (const item of perturbedItems) {
        const cands = repliesBySeed.get(item.seedId) || [];
        if (cands.length === 0) {
          rejectedByReason.no_candidates_returned = (rejectedByReason.no_candidates_returned || 0) + 1;
          continue;
        }
        const ranked = rankDistillCandidates(item, cands, { cotMode: cfg.cotMode });
        let hadTransientTransportError = false;
        for (let ci = 0; ci < cands.length; ci++) {
          const rawC = cands[ci];
          const ev = ranked.evaluated[ci];
          const st = ensureTeacherStat(rawC.model);
          st.candidates++;
          const stripped = stripResidualThinkTags(String(rawC.text || ''));
          const thinkLen = String(rawC.thinking || stripped.extractedThink || stripped.extractedThinking || '').trim().length;
          const textLen = stripped.cleanText.trim().length;
          st.totalThinkChars += thinkLen;
          st.totalTextChars += textLen;
          const fin = String(rawC.finishReason || '');
          if (fin.startsWith('http_') || fin.startsWith('err:')) {
            st.httpErrors++;
            hadTransientTransportError = true;
          }
          if (fin === 'length' || ev?.reason === 'hit_max_tokens_length') st.hitLengthCap++;
          if (ev?.valid) {
            st.valid++;
          } else if (ev?.reason) {
            st.reasons[ev.reason] = (st.reasons[ev.reason] || 0) + 1;
            rejectedByReason[ev.reason] = (rejectedByReason[ev.reason] || 0) + 1;
          }
        }

        // Record non-transiently evaluated seeds (`accepted` OR verifier-rejected, NEVER `http_500`/`err:*`!)
        // so `--append` resumes smoothly across 325k rows without re-paying GPU tokens on rejected seeds!
        if (!hadTransientTransportError) {
          const rejTag = !ranked.accepted ? ranked.evaluated[0]?.reason || 'rejected' : 'accepted';
          fs.writeSync(
            attemptedFd,
            JSON.stringify({ seedId: item.seedId, status: rejTag }) + '\n',
          );
        }

        if (!ranked.accepted || !ranked.sftRow) continue;
        const rowHash = hashConversationMessages(ranked.sftRow.messages);
        if (seenSftHashes.has(rowHash)) {
          rejectedByReason.duplicate_sft_hash = (rejectedByReason.duplicate_sft_hash || 0) + 1;
          continue;
        }
        seenSftHashes.add(rowHash);

        fs.writeSync(sftFd, JSON.stringify(ranked.sftRow) + '\n');
        acceptedSft++;
        const lastMsg = ranked.sftRow.messages[ranked.sftRow.messages.length - 1];
        if (lastMsg?.reasoning_content) savedReasoningRows++;
        byTeacher[ranked.winnerModel] = (byTeacher[ranked.winnerModel] || 0) + 1;
        ensureTeacherStat(ranked.winnerModel).accepted++;

        if (ranked.dpoPair) {
          fs.writeSync(dpoFd, JSON.stringify(ranked.dpoPair) + '\n');
          emittedDpo++;
        }
      }
    } finally {
      fs.closeSync(sftFd);
      fs.closeSync(dpoFd);
      fs.closeSync(attemptedFd);
      for (const f of [promptsTmp, repliesTmp]) {
        try {
          if (fs.existsSync(f)) fs.unlinkSync(f);
        } catch {
          /* ignore */
        }
      }
    }

    const teacherStats = {};
    for (const [m, st] of teacherAccum) {
      const denom = Math.max(1, st.candidates);
      teacherStats[m] = {
        candidates: st.candidates,
        valid: st.valid,
        accepted: st.accepted,
        httpErrors: st.httpErrors,
        hitLengthCap: st.hitLengthCap,
        avgThinkChars: Math.round(st.totalThinkChars / denom),
        avgTextChars: Math.round(st.totalTextChars / denom),
        rejectedReasons: st.reasons,
      };
    }

    return {
      totalPrompts: perturbedItems.length,
      acceptedSft,
      savedReasoningRows,
      emittedDpo,
      skippedExisting: existingSeedIds.size,
      skippedAcceptedSeeds,
      skippedAttemptedSeeds,
      sampledBySource,
      byTeacher,
      rejectedByReason,
      teacherStats,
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

const VALID_SENTINEL_EXACT_RE = /^@(?:sym:[A-Za-z0-9_]+|vault:[A-Za-z0-9_]+(?:\/[A-Za-z0-9_.-]*[A-Za-z0-9_])?)$/;

/**
 * Validate a single staged seed, SFT trajectory, or DPO pair record for:
 *   1. Valid message/prompt array, strict `user`/`assistant` alternation, and expected ending role
 *   2. Zero un-redacted live cloud secrets (`scanForRawSecrets`) or raw PII emails/URLs
 *   3. Exact `@sym:*` / `@vault:*` sentinel formatting (no trailing `.` or `,` corruption!)
 *   4. Zero foreign RL/vendor harness tags (`<tool_call>`, `<tools>`, `<search>`, `<answer>`, `<information>`)
 *   5. `bf_ops` prompt coherence (never wrapping non-code roleplay or text games in `bf_ops`!)
 *   6. Valid `tags` array for downstream train-time `--include-tags` / `--exclude-tags` filtering
 */
export function validateDatasetRecord(row, { kind = 'auto', index = 0 } = {}) {
  const issues = [];
  if (!row || typeof row !== 'object') {
    return { ok: false, kind: 'unknown', issues: [`row[${index}]: not a JSON object`], tags: [] };
  }

  const isDpo = kind === 'dpo' || (kind === 'auto' && Array.isArray(row.prompt) && 'chosen' in row && 'rejected' in row);
  const isStaged = kind === 'staged' || (kind === 'auto' && !isDpo && ('seedId' in row || 'expectedSentinels' in row));
  const effKind = isDpo ? 'dpo' : isStaged ? 'staged' : 'sft';

  if (row.tags !== undefined && (!Array.isArray(row.tags) || row.tags.some((t) => typeof t !== 'string' || !t.trim()))) {
    issues.push(`row[${index}]: invalid \`tags\` array`);
  }

  const msgs = isDpo ? row.prompt : row.messages;
  if (!Array.isArray(msgs) || msgs.length === 0) {
    issues.push(`row[${index}]: missing non-empty \`${isDpo ? 'prompt' : 'messages'}\` array`);
    return { ok: false, kind: effKind, issues, tags: Array.isArray(row.tags) ? row.tags : [] };
  }

  const nonSys = [];
  for (let mi = 0; mi < msgs.length; mi++) {
    const m = msgs[mi];
    if (!m || !['system', 'user', 'assistant'].includes(m.role) || typeof m.content !== 'string' || !m.content.trim()) {
      issues.push(`row[${index}].messages[${mi}]: invalid role or empty content`);
      continue;
    }
    if (m.role !== 'system') nonSys.push(m);
  }

  if (nonSys.length === 0) {
    issues.push(`row[${index}]: zero non-system turns`);
  } else {
    // Check strict user/assistant alternation
    for (let i = 1; i < nonSys.length; i++) {
      if (nonSys[i].role === nonSys[i - 1].role) {
        issues.push(`row[${index}]: consecutive \`${nonSys[i].role}\` turns without alternation`);
        break;
      }
    }
    const lastRole = nonSys[nonSys.length - 1].role;
    if ((effKind === 'staged' || effKind === 'dpo') && lastRole !== 'user') {
      issues.push(`row[${index}]: ${effKind} prompt must end on \`user\`, got \`${lastRole}\``);
    } else if (effKind === 'sft' && lastRole !== 'assistant') {
      issues.push(`row[${index}]: sft trajectory must end on \`assistant\`, got \`${lastRole}\``);
    }
    if (effKind === 'sft' || effKind === 'dpo') {
      for (const m of nonSys) {
        if (m.role === 'assistant' && m.content.trim() === '[…earlier turns omitted for context window…]') {
          issues.push(`row[${index}]: synthetic context-omission placeholder in \`assistant\` turn (would be supervised by SFT)`);
          break;
        }
      }
      if (effKind === 'sft' && nonSys[nonSys.length - 1]?.content?.includes('[…large ops payload omitted for context budget…]')) {
        issues.push(`row[${index}]: truncated ops-omission stub in final target \`assistant\` turn`);
      }
    }
  }

  const textParts = nonSys.map((m) => m.content);
  if (isDpo) {
    if (typeof row.chosen !== 'string' || !row.chosen.trim()) issues.push(`row[${index}]: empty DPO \`chosen\``);
    else textParts.push(row.chosen);
    if (typeof row.rejected !== 'string' || !row.rejected.trim()) issues.push(`row[${index}]: empty DPO \`rejected\``);
    if (row.chosen && row.rejected && row.chosen.trim() === row.rejected.trim()) {
      issues.push(`row[${index}]: identical DPO \`chosen\` and \`rejected\``);
    }
    if (row.weight !== undefined && (typeof row.weight !== 'number' || !Number.isFinite(row.weight) || row.weight <= 0)) {
      issues.push(`row[${index}]: invalid DPO \`weight\` (expected positive finite number)`);
    }
  }

  const reasoningParts = nonSys
    .map((m) => (typeof m.reasoning_content === 'string' ? m.reasoning_content : ''))
    .filter(Boolean);
  if (isDpo && typeof row.chosenReasoning === 'string' && row.chosenReasoning) {
    reasoningParts.push(row.chosenReasoning);
  }
  if (isDpo && typeof row.rejectedReasoning === 'string' && row.rejectedReasoning) {
    reasoningParts.push(row.rejectedReasoning);
  }
  const convoBlob = nonSys.map((m) => m.content).join('\n');
  const fullCheckBlob = [...textParts, ...reasoningParts].join('\n');

  // 1. Live secret check across prompt + chosen target + banked `reasoning_content`
  const secretScan = scanForRawSecrets(fullCheckBlob);
  if (!secretScan.clean) {
    issues.push(`row[${index}]: leaked raw secret (${secretScan.findings[0].label})`);
  }
  if (isDpo && typeof row.rejected === 'string' && !scanForRawSecrets(row.rejected).clean) {
    issues.push(`row[${index}]: leaked raw secret in DPO rejected`);
  }

  // 2. Foreign harness protocol bleed check outside literal code/payload spans AND closed `<think>...</think>` blocks
  //    (so teacher reasoning noting "no <tool_call> schema is present" never causes false-positive bleed rejections!)
  const unquotedCheckBlob = textParts
    .map((p) => stripPayloadAndCodeSpans(String(p || '').replace(/<think>[\s\S]*?<\/think>\s*/gi, '')))
    .join('\n');
  if (FOREIGN_HARNESS_TAG_RE.test(unquotedCheckBlob) || VENDOR_TOOL_BLEED_RE.test(unquotedCheckBlob)) {
    issues.push(`row[${index}]: foreign tool/RL harness tag bleed (<tool_call>/<search>/<answer>/<tools>)`);
  }

  // 2b. Guard against plain-text CoT preambles ("Thinking Process:") in visible assistant turns
  //     and unquoted `</think>` / `<da_ops` leaks inside banked `reasoning_content` / `chosenReasoning`.
  if (effKind === 'sft' || effKind === 'dpo') {
    const asstContents =
      effKind === 'dpo'
        ? [...nonSys.filter((m) => m.role === 'assistant').map((m) => m.content), String(row.chosen || '')]
        : nonSys.filter((m) => m.role === 'assistant').map((m) => m.content);
    if (asstContents.some((c) => LEAKED_PLAINTEXT_COT_RE.test(c))) {
      issues.push(`row[${index}]: leaked plain-text CoT preamble ("Thinking Process:") in assistant content`);
    }
    if (reasoningParts.some((rc) => hasUnquotedTagInReasoning(rc))) {
      issues.push(`row[${index}]: unquoted <think>/</think> or ops tag bleed inside reasoning_content`);
    }
  }

  // 3. Expected sentinel token integrity (`@sym:EMAIL_01.` trailing punctuation bug!)
  if (Array.isArray(row.expectedSentinels)) {
    for (const s of row.expectedSentinels) {
      if (typeof s !== 'string' || !VALID_SENTINEL_EXACT_RE.test(s)) {
        issues.push(`row[${index}]: malformed expectedSentinel "${s}"`);
      } else if (!convoBlob.includes(s)) {
        issues.push(`row[${index}]: expectedSentinel "${s}" absent from prompt messages`);
      }
    }
  }

  // 4. `bf_ops` mode coherence check on synthetically wrapped HF staged seeds
  //    (exempts real materialized workspace seeds like `moonshiner/*` executable CLI/SQLite worlds)
  const isMaterializedWorkspaceSeed =
    String(row.repo || '').startsWith('moonshiner/') ||
    String(row.perturbation || '').startsWith('moonshiner_');
  if (effKind === 'staged' && row.mode === 'bf_ops' && !isMaterializedWorkspaceSeed) {
    const lastUser = nonSys[nonSys.length - 1]?.content || '';
    const preWrapUser = lastUser.replace(/\n\n(?:Write the implementation|Implement this)\b[\s\S]*$/, '');
    if (NON_CODE_ROLEPLAY_RE.test(convoBlob) || !SOFTWARE_INTENT_RE.test(preWrapUser)) {
      issues.push(`row[${index}]: non-software prompt wrapped in \`bf_ops\` mode`);
    }
  }

  return {
    ok: issues.length === 0,
    kind: effKind,
    issues,
    tags: Array.isArray(row.tags) ? row.tags : inferRecordTags(row, { mode: row.mode || '' }),
  };
}

/**
 * Validate an entire JSONL dataset file (`staged_seeds.jsonl`, `sft_trajectories.jsonl`, `dpo_pairs.jsonl`)
 * and return a structured health + tag breakdown report.
 */
export function validateForgeJsonlFile(filePath, { kind = 'auto', maxIssues = 25 } = {}) {
  if (!filePath || !fs.existsSync(filePath)) {
    return {
      ok: false,
      filePath,
      totalRows: 0,
      validRows: 0,
      invalidRows: 0,
      untaggedRows: 0,
      byTag: {},
      bySource: {},
      issues: [`file not found: ${filePath}`],
    };
  }

  let totalRows = 0;
  let validRows = 0;
  let invalidRows = 0;
  let untaggedRows = 0;
  const byTag = {};
  const bySource = {};
  const issues = [];

  forEachJsonlLineSync(filePath, (line) => {
    if (!line.trim()) return;
    const idx = totalRows++;
    let row;
    try {
      row = JSON.parse(line);
    } catch (err) {
      invalidRows++;
      if (issues.length < maxIssues) issues.push(`line ${idx + 1}: invalid JSON (${err.message})`);
      return;
    }

    const src = row.repo || row.harness || row.source || 'unknown';
    bySource[src] = (bySource[src] || 0) + 1;
    if (!Array.isArray(row.tags) || row.tags.length === 0) untaggedRows++;

    const res = validateDatasetRecord(row, { kind, index: idx });
    for (const t of res.tags) byTag[t] = (byTag[t] || 0) + 1;

    if (res.ok) {
      validRows++;
    } else {
      invalidRows++;
      for (const iss of res.issues) {
        if (issues.length < maxIssues) issues.push(iss);
      }
    }
  });

  return {
    ok: invalidRows === 0 && totalRows > 0,
    filePath,
    totalRows,
    validRows,
    invalidRows,
    untaggedRows,
    byTag,
    bySource,
    issues,
  };
}