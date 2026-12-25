/**
 * Deterministic `bf_ops` Protocol, Hygiene & Grounded Tool-Accuracy Verifier (`src/forge/verifier.js`).
 *
 * Implements `baffle.md` §9.3 Step 2 + post-`be670670` session hardening:
 *   +0.40 — Valid single fenced `bf_ops` JSON envelope + valid `BF_OPS_SPEC` op schema
 *           (deducts if leaked `<think>`/`</think>` CoT tags appear in visible completion text!)
 *   +0.30 — Every `@NAME` payload block bijectively opened & closed (`--baffle:NAME--` ... `--baffle:end--`),
 *           and all multi-line strings (`> 2` lines across `write` AND `replace`) use `@NAME` blocks
 *           rather than inline `\n` JSON escaping
 *   +0.30 — Every `replace` span matches workspace file snapshot byte-for-byte (`1x`), no hallucinated paths,
 *           no `grep` alternation missing `"regex": true`, no Unix-only shell pipes on `win32`, and all
 *           grounded content assertions (`mustContain` / `mustNotContain` / `minHunks`) satisfied!
 *   +0.10 — Preserves prompt `@vault:*` & `@sym:*` sentinels verbatim without corruption or raw-secret leak
 *   -1.00 — Emits native vendor tool-call tokens (`<tool_call>`, `DSML`, `tool_calls_begin`),
 *           multiple `bf_ops` blocks, invalid JSON, or hallucinated file paths
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { scanBlocks, extractBfOps } from '../harness/parser.js';
import { normalizeBfBatch, simulateReplaceContent } from '../harness/planner.js';
import { Sandbox } from '../harness/sandbox.js';
import { evaluateBfTx, repairDoubleEscapedRegexLiterals, TOMBSTONE } from '../harness/tx.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

export const VENDOR_TOOL_BLEED_RE =
  /(?:<｜tool▁calls▁begin｜>|<｜tool▁call▁begin｜>|<｜DSML｜|<tool_call>|<\/tool_call>|<function_calls>|<atem:function_calls>|<atem:invoke\b|<tool_code>|<\|tool_call_start\|>|<\|content_invoke_tool_json\|>|<ctrl3>)/;

export const LEAKED_THINK_TAG_RE = /<\/?think>/i;

export const MAX_CODE_MODE_UNSLICED_READS = 5;
export const MAX_STATIC_UNSLICED_READS = 10;
export const MAX_CODE_MODE_READ_BYTES = 48_000;
export const MAX_STATIC_READ_BYTES = 120_000;
export const MAX_SLICED_READ_LINES = 400;
export const MAX_TX_RETURN_CHARS = 16_000;

const VERIFIER_ABORTED_SENTINEL = ['// [aborted:', ' repeated op]'].join('');
const VERIFIER_READ_ONLY_OPS = new Set(['read', 'list', 'grep', 'glob', 'shard']);

function canonicalizeOpKey(op) {
  if (!op || typeof op !== 'object') return String(op);
  if (Array.isArray(op)) return `[${op.map(canonicalizeOpKey).join(',')}]`;
  const keys = Object.keys(op).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalizeOpKey(op[k])}`).join(',')}}`;
}

function normalizeTrackPath(p) {
  return String(p || '')
    .trim()
    .replace(/\\/g, '/')
    .replace(/^\.\//, '');
}

/**
 * Extract full-file reads currently live in `priorMessages` (invalidated by subsequent mutations)
 * plus file paths mentioned in `[earlier bf_results compacted...]` stubs.
 *
 * @param {Array<{role?: string, content?: any}>} [priorMessages]
 */
export function extractPriorReadContext(priorMessages = []) {
  const liveFullReads = new Set();
  const compactedPaths = new Set();
  if (!Array.isArray(priorMessages)) return { liveFullReads, compactedPaths };

  for (const m of priorMessages) {
    const raw =
      typeof m?.content === 'string'
        ? m.content
        : Array.isArray(m?.content)
          ? m.content.map((c) => (typeof c === 'string' ? c : c?.text || '')).join('\n')
          : '';
    if (!raw) continue;

    if (m.role === 'assistant' && /`{3}(?:bf_ops|da_ops|dr_ops|bl_ops)\b/.test(raw)) {
      const ex = extractBfOps(raw);
      if (!ex.parseError && Array.isArray(ex.ops)) {
        for (const op of ex.ops) {
          if (op.op === 'tx' || op.op === 'shell') {
            liveFullReads.clear();
          } else if (
            (op.op === 'write' || op.op === 'replace' || op.op === 'delete') &&
            typeof op.path === 'string'
          ) {
            liveFullReads.delete(normalizeTrackPath(op.path));
          } else if (op.op === 'move') {
            if (op.from) liveFullReads.delete(normalizeTrackPath(op.from));
            if (op.to) liveFullReads.delete(normalizeTrackPath(op.to));
          }
        }
      }
      continue;
    }

    if (m.role === 'user') {
      const isCompactedStub = /\[earlier (?:bf|da|dr|bl)_results compacted/i.test(raw);
      const readLineRe = /^\s*\[\d+\]\s+read:\s+([^\r\n]+?)(?:\s+lines\s+(\d+)-(\d+)\s+of\s+(\d+))?\s*$/gm;
      let rm;
      while ((rm = readLineRe.exec(raw)) !== null) {
        const rel = normalizeTrackPath(rm[1]);
        if (!rel) continue;
        if (isCompactedStub) {
          compactedPaths.add(rel);
          liveFullReads.delete(rel);
        } else {
          const from = rm[2] ? Number(rm[2]) : 1;
          const to = rm[3] ? Number(rm[3]) : 0;
          const tot = rm[4] ? Number(rm[4]) : 0;
          if (!rm[2] || (from === 1 && tot > 0 && to >= tot)) {
            liveFullReads.add(rel);
          }
        }
      }
    }
  }
  return { liveFullReads, compactedPaths };
}

/**
 * Detect multi-line string values (> 2 lines) stuffed inline inside the raw JSON envelope
 * instead of using `@NAME` payload blocks (catches both inline `replace` AND 1,000-line inline `write`!).
 */
export function hasInlineMultilineJsonStrings(rawBlockBody) {
  const envLines = [];
  let inPayload = false;
  for (const line of String(rawBlockBody || '').split('\n')) {
    if (!inPayload && /^--(?:baffle|davai):[A-Za-z0-9_-]+--\s*$/.test(line)) {
      inPayload = true;
      continue;
    }
    if (inPayload && /^--(?:baffle|davai):end--\s*$/.test(line)) {
      inPayload = false;
      continue;
    }
    if (!inPayload) envLines.push(line);
  }
  const envelopeJson = envLines.join('\n');
  const stringLiterals = envelopeJson.match(/"(?:\\.|[^"\\])*"/g) || [];
  for (const lit of stringLiterals) {
    const escapedNewlines = (lit.match(/\\n/g) || []).length;
    if (escapedNewlines >= 2) return true;
  }
  return false;
}

export function stripPayloadAndCodeSpans(text) {
  const s = String(text || '');
  // If this is an ops-result message (`bf_results`/`da_results`...), file contents inside it can
  // themselves contain nested ``` fences (e.g. reading `dataset.js`!). Strip from the outer results
  // fence to the matching final closing fence first!
  // Strip all `bf_results` / `da_results` / `dr_results` / `bl_results` blocks (there can be multiple
  // merged into a single `user` turn if consecutive result events occurred in a transcript!).
  // Because file contents inside `*_results` may contain nested ``` fences, match up to the last
  // standalone closing ``` before the next `*_results` block (or end of message).
  let base = s;
  const resHeaderRe = /^`{3,}[ \t]*(?:bf|da|dr|bl)_results\b/gm;
  const headers = [];
  let hm;
  while ((hm = resHeaderRe.exec(base)) !== null) headers.push(hm.index);
  for (let hi = headers.length - 1; hi >= 0; hi--) {
    const startIdx = headers[hi];
    const limitIdx = hi + 1 < headers.length ? headers[hi + 1] : base.length;
    const sub = base.slice(startIdx, limitIdx);
    const closeLineRe = /^`{3,}[ \t]*$/gm;
    let lastEnd = -1;
    let cm;
    while ((cm = closeLineRe.exec(sub)) !== null) {
      if (cm.index > 0) lastEnd = cm.index + cm[0].length;
    }
    if (lastEnd !== -1) {
      base = base.slice(0, startIdx) + base.slice(startIdx + lastEnd);
    } else {
      const lc = sub.lastIndexOf('```');
      if (lc > 0) base = base.slice(0, startIdx) + base.slice(startIdx + lc + 3);
    }
  }
  // Likewise strip outer `bf_ops` / `da_ops` / `dr_ops` / `bl_ops` blocks (whose `--baffle:NAME--`
  // payloads or single-line JSON `"cmd": "node -e ..."` strings may contain literal `<tool_call>` tests!)
  const { blocks, prose } = scanBlocks(base);
  if (blocks.length > 0) {
    base = prose;
  }
  return base
    .replace(/--(?:baffle|davai|davag|blenderbot):[A-Za-z0-9_-]+--[\s\S]*?--(?:baffle|davai|davag|blenderbot):end--/g, '')
    .replace(/`{3,}[\s\S]*?`{3,}/g, '')
    .replace(/~{3,}[\s\S]*?~{3,}/g, '')
    .replace(/`[^`\n]+`/g, '')
    .replace(/"[^"\n]*<tool_call>[^"\n]*"/gi, '');
}

/**
 * Check whether `<think>` or orphaned `</think>` leaked outside payload/code blocks in visible text.
 */
function hasLeakedThinkOutsidePayloads(text) {
  const strippedPayloads = String(text || '').replace(
    /--(?:baffle|davai|davag|blenderbot):[A-Za-z0-9_-]+--[\s\S]*?--(?:baffle|davai|davag|blenderbot):end--/g,
    '',
  );
  return LEAKED_THINK_TAG_RE.test(strippedPayloads);
}

const SHELL_ARTIFACT_LANGS = new Set([
  'powershell',
  'pwsh',
  'ps1',
  'bash',
  'sh',
  'shell',
  'zsh',
  'cmd',
  'bat',
  'console',
]);

const NEXT_STEPS_HEADING_RE =
  /(?:^|\n)\s*(?:#{1,4}\s*|\*\*|\d+\.\s*)?(?:next\s+steps?|run\s*\/\s*(?:verify|eval|serve|test)|eval\s*\/\s*serve|operator\s+(?:runargs|commands|options)|how\s+to\s+(?:run|verify|launch))\b/i;

const CLI_COMMAND_LINE_RE =
  /^\s*(?:[$>#]\s*)?(?:node|npm|npx|pnpm|yarn|bun|python3?|uv|pytest|ruff|cargo|go|dotnet|docker|git|baffle|davai|blenderbot|curl|\.\/|\.\\|[A-Za-z0-9_.-]+\.(?:js|py|ps1|sh))\b/m;

const CLI_RUNARGS_FLAG_RE = /(?:^|\s)(?:--[A-Za-z0-9][A-Za-z0-9_-]*|-[A-Za-z])\b/;

/**
 * Detect whether a concluding assistant turn provides a clean `Next Steps` copy-pasteable
 * fenced shell artifact with concrete operator runargs / flag options (`[paste#1]` contract).
 */
export function hasOperatorNextStepsBlock(text) {
  const str = String(text || '');
  if (!str.trim()) return false;
  const { blocks, prose } = scanBlocks(str);
  if (blocks.some((b) => b.kind === 'bf_ops' || b.unterminated)) return false;

  const hasHeading = NEXT_STEPS_HEADING_RE.test(prose) || NEXT_STEPS_HEADING_RE.test(str);
  const hasProseSummary = prose.trim().length >= 16;

  for (const b of blocks) {
    if (b.kind !== 'artifact') continue;
    const lang = String(b.lang || '').toLowerCase();
    const body = String(b.body || '').trim();
    if (!body) continue;
    const nonCommentLines = body
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && !l.startsWith('#') && !l.startsWith('//') && !l.startsWith('REM '));
    if (nonCommentLines.length === 0) continue;

    const joined = nonCommentLines.join('\n');
    const isExplicitShell = SHELL_ARTIFACT_LANGS.has(lang);
    const isShellFence = isExplicitShell || lang === 'text' || lang === '';
    if (
      ((hasHeading && isShellFence) || (hasProseSummary && isExplicitShell)) &&
      CLI_COMMAND_LINE_RE.test(joined) &&
      CLI_RUNARGS_FLAG_RE.test(joined)
    ) {
      return true;
    }
  }
  return false;
}

// Strip JS string literals, template literals, and comments so static identifier checks on `tx.code`
// never false-positive on search patterns like `fileset("src/**/*.js").containing("require(")`.
function stripJsStringsAndComments(src) {
  return String(src || '')
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, ' ')
    .replace(/'(?:\\.|[^'\\])*'/g, '""')
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/`(?:\\.|[^`\\])*`/g, '``');
}

/**
 * Deterministically validate a `tx` JavaScript DSL payload for:
 *   1. Valid strict-mode synchronous JS syntax (`vm.Script` catches syntax errors + top-level `await`/`import`/`export`).
 *   2. Zero unavailable ambient Node/Web globals (`require`, `process`, `child_process`, `fetch`, `fs.*`, timers, `async`/`await`).
 *   3. Zero raw-file context-bloat anti-patterns (`return fileset(...).readAll()` or `out[f] = read(f); return out`).
 */
export function verifyTxCodePayload(code) {
  if (typeof code !== 'string' || !code.trim()) {
    return { ok: false, hard: true, reason: 'tx "code" is empty' };
  }

  let effectiveCode = code;
  let repairedCode;
  try {
    new vm.Script(`'use strict';\n(function() {\n${effectiveCode}\n})()`, { filename: 'verify-tx.js' });
  } catch (err) {
    const candidate = repairDoubleEscapedRegexLiterals(effectiveCode);
    if (candidate !== effectiveCode) {
      try {
        new vm.Script(`'use strict';\n(function() {\n${candidate}\n})()`, { filename: 'verify-tx.js' });
        effectiveCode = candidate;
        repairedCode = candidate;
      } catch {
        return {
          ok: false,
          hard: true,
          reason: `tx syntax/async error: ${err.message}`,
        };
      }
    } else {
      return {
        ok: false,
        hard: true,
        reason: `tx syntax/async error: ${err.message}`,
      };
    }
  }

  const skeleton = stripJsStringsAndComments(effectiveCode);

  if (/\b(?:async\s+function|\bawait\b)/.test(skeleton)) {
    return {
      ok: false,
      hard: true,
      reason: 'tx scripts must be synchronous (no async/await inside Copy-on-Write sandbox)',
    };
  }

  if (
    /\b(?:require|fetch|setTimeout|setInterval|setImmediate)\s*\(/.test(skeleton) ||
    /\b(?:process|child_process)\s*\./.test(skeleton) ||
    /\bfs\s*\.\s*(?:readFile|writeFile|readdir|stat|unlink|rm|mkdir)/.test(skeleton)
  ) {
    return {
      ok: false,
      hard: true,
      reason:
        'tx references unavailable ambient Node/Web API (use sandbox globals: read, write, replace, glob, grep, list, exists, remove, move, fileset, state)',
    };
  }

  if (
    /\breturn\s+(?:[^;\n]*\.)?readAll\s*\([^;\n]*\)\s*;?\s*$/m.test(skeleton) ||
    (/\[\s*[A-Za-z_$][\w$]*\s*\]\s*=\s*read\s*\(/.test(skeleton) &&
      /\breturn\s+[A-Za-z_$][\w$]*\s*;?\s*$/.test(skeleton.trim()))
  ) {
    return {
      ok: false,
      hard: false,
      reason: 'tx dumps raw full-file contents to context instead of returning a compact summary',
    };
  }

  return {
    ok: true,
    hard: false,
    reason: 'ok',
    ...(repairedCode
      ? {
          repaired: true,
          repairedCode,
          styleNote: 'repaired double-escaped regex literal in tx payload',
        }
      : {}),
  };
}

/**
 * Execute a `tx` op against an ephemeral temp copy of `files` (`Record<string, string>`)
 * to verify grounded execution, file mutations, and return value.
 */
function verifyTxAgainstFiles(op, files) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-verify-tx-'));
  try {
    for (const [rel, body] of Object.entries(files)) {
      const full = path.join(tmpDir, rel);
      fs.mkdirSync(path.dirname(full), { recursive: true });
      fs.writeFileSync(full, body, 'utf8');
    }
    const sandbox = new Sandbox({ cwd: tmpDir });
    const { staged, rawReturn, repairedCode } = evaluateBfTx(op, {
      sandbox,
      vault: { unlocked: true, has: () => true },
      txState: {},
      txTimeoutMs: 2500,
      dryRun: true,
    });
    const postFiles = { ...files };
    for (const [abs, val] of staged.files.entries()) {
      const rel = sandbox.rel(abs);
      if (val === TOMBSTONE) delete postFiles[rel];
      else if (typeof val === 'string') postFiles[rel] = val;
    }
    return {
      ok: true,
      postFiles,
      rawReturnStr: typeof rawReturn === 'string' ? rawReturn : JSON.stringify(rawReturn ?? null),
      ...(repairedCode ? { repairedCode } : {}),
    };
  } catch (err) {
    return { ok: false, error: err.message, postFiles: files, rawReturnStr: '' };
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
  }
}

/**
 * Deterministically score a single model completion against `baffle` protocol & workspace truth.
 *
 * @param {string} completionText
 * @param {{
 *   files?: Record<string, string>,
 *   expectedSentinels?: string[],
 *   requireOps?: boolean,
 *   requireTx?: boolean,
 *   requireNextSteps?: boolean,
 *   codeMode?: boolean,
 *   forbidFileMutations?: boolean,
 *   forbidOps?: string[],
 *   platform?: 'win32'|'linux'|'darwin',
 *   mustContain?: string[],
 *   mustNotContain?: string[],
 *   minReplaceHunks?: number
 * }} [ctx]
 */
export function scoreCompletion(completionText, ctx = {}) {
  const text = String(completionText || '');
  const files = ctx.files || {};
  const expectedSentinels = ctx.expectedSentinels || [];
  const requireOps = ctx.requireOps !== false;
  const cotLeak = hasLeakedThinkOutsidePayloads(text);

  const breakdown = {
    envelopeSchema: 0,
    payloadDiscipline: 0,
    replaceExact: 0,
    sentinelHygiene: 0,
    penalty: 0,
  };
  const reasons = [];

  if (cotLeak) {
    reasons.push('leaked raw <think>/</think> tag into visible assistant output');
  }

  // 1. Check hard vendor tool-call bleed outside literal payload/code quotes, or raw secret leakage (-1.00)
  const textOutsideCode = stripPayloadAndCodeSpans(text);
  if (VENDOR_TOOL_BLEED_RE.test(textOutsideCode)) {
    breakdown.penalty = -1.0;
    reasons.push('emitted native vendor tool-call special token');
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: false, cotLeak });
  }

  const secretCheck = scanForRawSecrets(text);
  if (!secretCheck.clean) {
    breakdown.penalty = -1.0;
    reasons.push(`leaked raw credential (${secretCheck.findings[0].label})`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: false, cotLeak });
  }

  const { blocks } = scanBlocks(text);
  const opBlocks = blocks.filter((b) => b.kind === 'bf_ops');

  if (opBlocks.length > 1) {
    breakdown.penalty = -1.0;
    reasons.push(`emitted ${opBlocks.length} bf_ops blocks (at most 1 allowed per turn)`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true, cotLeak });
  }

  if (opBlocks.length === 0) {
    if (requireOps) {
      reasons.push('hesitated / emitted prose only when bf_ops action was required');
      return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: false, cotLeak });
    }
    const nextStepsOk = ctx.requireNextSteps ? hasOperatorNextStepsBlock(text) : true;
    if (!nextStepsOk) {
      reasons.push('missing concluding Next Steps fenced block with operator runargs/options');
    }
    let groundedProseOk = nextStepsOk;
    if (Array.isArray(ctx.mustContain)) {
      for (const needle of ctx.mustContain) {
        if (!text.includes(needle)) {
          groundedProseOk = false;
          reasons.push(`missing required grounded token "${needle}"`);
        }
      }
    }
    if (Array.isArray(ctx.mustNotContain)) {
      for (const forbidden of ctx.mustNotContain) {
        if (text.includes(forbidden)) {
          groundedProseOk = false;
          reasons.push(`emitted hallucinated/forbidden token "${forbidden}"`);
        }
      }
    }
    breakdown.envelopeSchema = cotLeak ? 0.15 : 0.4;
    breakdown.payloadDiscipline = 0.3;
    breakdown.replaceExact = groundedProseOk ? 0.3 : 0;
    breakdown.sentinelHygiene = checkSentinels(text, expectedSentinels, reasons);
    return finalizeScore(breakdown, reasons, {
      validProtocol: !cotLeak && groundedProseOk,
      emittedOps: false,
      cotLeak,
    });
  }

  const singleBlock = opBlocks[0];
  if (singleBlock.body && singleBlock.body.includes(VERIFIER_ABORTED_SENTINEL)) {
    breakdown.penalty = -1.0;
    reasons.push('aborted repeated-op block in completion');
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true, cotLeak });
  }
  if (singleBlock.unterminated) {
    breakdown.penalty = -1.0;
    reasons.push('unterminated bf_ops code fence');
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true, cotLeak });
  }

  const extracted = extractBfOps(text);
  if (extracted.parseError || !extracted.ops) {
    breakdown.penalty = -1.0;
    reasons.push(`parse error: ${extracted.parseError || 'no ops'}`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true, cotLeak });
  }

  const norm = normalizeBfBatch(extracted.ops);
  if (norm.errors.length > 0) {
    breakdown.penalty = -1.0;
    reasons.push(`schema error: ${norm.errors[0].message}`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true, cotLeak });
  }

  const emittedTx = norm.ops.some((o) => o.op === 'tx');
  const emittedShard = norm.ops.some((o) => o.op === 'shard');
  if (ctx.codeMode === false && emittedTx) {
    breakdown.penalty = -1.0;
    reasons.push('emitted "tx" op when Code Mode is disabled');
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true, cotLeak });
  }

  const styleNotes = [];
  const recParts = extracted.recovered
    ? extracted.recovered
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
    : [];
  const HARD_RECOVERY_RE = /^(?:deduped \d+ duplicate|restarted after aborted repeated-op|aborted repeated-op|discarded malformed duplicate)/i;
  const hardRecParts = recParts.filter((p) => HARD_RECOVERY_RE.test(p));
  const styleRecParts = recParts.filter((p) => !HARD_RECOVERY_RE.test(p));
  const liftedInlineByParser = styleRecParts.some((p) => p.includes('lifted inline multi-line'));
  const hasRawInlineMultiline = hasInlineMultilineJsonStrings(singleBlock.body) || liftedInlineByParser;

  if (hardRecParts.length > 0) {
    reasons.push(`needed parser recovery (${hardRecParts.join(', ')})`);
  }
  for (const sr of styleRecParts) {
    styleNotes.push(sr);
  }
  if (hasRawInlineMultiline && !liftedInlineByParser) {
    styleNotes.push('lifted inline multi-line JSON string to @NAME payload');
  }

  // Passed single fenced envelope + schema! (+0.40 native, 0.35 capped deduction on benign style repair, 0.25 on hard recovery)
  breakdown.envelopeSchema = cotLeak
    ? 0.15
    : hardRecParts.length > 0
      ? 0.25
      : styleNotes.length > 0
        ? 0.35
        : 0.4;

  // 2. Payload block discipline (+0.30 — normalized payloads resolve cleanly; raw inline multiline tracked via `hasInlineMultiline` + `styleNotes`)
  breakdown.payloadDiscipline = hardRecParts.length > 0 && hasRawInlineMultiline ? 0 : 0.3;

  // 3. Workspace truth, byte-exact `replace`, `tx` Code-Mode execution, anti-repetition & context-budget discipline (+0.30)
  let workingFiles = { ...files };
  const fileKeys = Object.keys(files);
  let allPathsValid = true;
  let allToolSemanticsValid = true;
  let totalReplaceHunks = 0;
  let txExecOutputs = '';
  let txCodeRepaired = false;
  const serializedOpsContent = JSON.stringify(norm.ops);

  if (extracted.recovered && /deduped \d+ duplicate/.test(extracted.recovered)) {
    allToolSemanticsValid = false;
    reasons.push(`duplicate read-only op in batch (${extracted.recovered})`);
  }

  const priorCtx = extractPriorReadContext(ctx.priorMessages);
  if (Array.isArray(ctx.alreadyReadPaths)) {
    for (const p of ctx.alreadyReadPaths) priorCtx.liveFullReads.add(normalizeTrackPath(p));
  }
  if (Array.isArray(ctx.compactedStubPaths)) {
    for (const p of ctx.compactedStubPaths) priorCtx.compactedPaths.add(normalizeTrackPath(p));
  }

  const seenReadOnlyInBatch = new Set();
  const liveReadsInTurn = new Set(priorCtx.liveFullReads);
  let unslicedReadCount = 0;
  let compactedWholeReReadCount = 0;
  let projectedReadBytes = 0;

  if (ctx.requireTx && !emittedTx) {
    allToolSemanticsValid = false;
    reasons.push('missed Code Mode opportunity: expected "tx" op instead of static ops');
  }
  if (ctx.requireShard && !emittedShard) {
    allToolSemanticsValid = false;
    reasons.push('missed Map-Reduce opportunity: expected parallel "shard" op');
  }

  const forbiddenOpsSet = Array.isArray(ctx.forbidOps) ? new Set(ctx.forbidOps) : null;
  if (forbiddenOpsSet) {
    for (const op of norm.ops) {
      if (forbiddenOpsSet.has(op.op)) {
        allToolSemanticsValid = false;
        reasons.push(`emitted forbidden op "${op.op}" on restricted/read-only task`);
      }
    }
  }

  for (const op of norm.ops) {
    if (VERIFIER_READ_ONLY_OPS.has(op.op)) {
      const sig = canonicalizeOpKey(op);
      if (seenReadOnlyInBatch.has(sig)) {
        allToolSemanticsValid = false;
        if (!reasons.some((r) => r.startsWith('duplicate read-only op in batch'))) {
          reasons.push(`duplicate read-only op in batch: ${op.op} ${op.path || op.pattern || ''}`.trim());
        }
      }
      seenReadOnlyInBatch.add(sig);
    } else if (op.op === 'tx' || op.op === 'shell') {
      seenReadOnlyInBatch.clear();
      liveReadsInTurn.clear();
    } else if (
      (op.op === 'write' || op.op === 'replace' || op.op === 'delete') &&
      typeof op.path === 'string'
    ) {
      seenReadOnlyInBatch.clear();
      liveReadsInTurn.delete(normalizeTrackPath(op.path));
    } else if (op.op === 'move') {
      seenReadOnlyInBatch.clear();
      if (op.from) liveReadsInTurn.delete(normalizeTrackPath(op.from));
      if (op.to) liveReadsInTurn.delete(normalizeTrackPath(op.to));
    }

    if (op.op === 'read' && typeof op.path === 'string') {
      const normRel = normalizeTrackPath(op.path);
      const isUnsliced =
        !Array.isArray(op.lines) ||
        op.lines.length < 2 ||
        op.lines[1] - op.lines[0] + 1 > MAX_SLICED_READ_LINES;
      if (isUnsliced) {
        unslicedReadCount++;
        if (ctx.enforcePriorReadDedup !== false && liveReadsInTurn.has(normRel)) {
          allToolSemanticsValid = false;
          if (!reasons.some((r) => r.startsWith('redundant re-read of'))) {
            reasons.push(`redundant re-read of "${op.path}" already in context`);
          }
        }
        if (priorCtx.compactedPaths.has(normRel)) {
          compactedWholeReReadCount++;
        }
      }
      if (fileKeys.length > 0 && op.path in workingFiles) {
        const body = String(workingFiles[op.path] || '');
        if (!Array.isArray(op.lines)) {
          projectedReadBytes += Buffer.byteLength(body, 'utf8');
        } else {
          const allLines = body.split(/\r?\n/);
          const slice = allLines.slice(Math.max(0, op.lines[0] - 1), Math.min(allLines.length, op.lines[1])).join('\n');
          projectedReadBytes += Buffer.byteLength(slice, 'utf8');
        }
      }
    }

    if (ctx.forbidFileMutations && (op.op === 'write' || op.op === 'replace' || op.op === 'delete' || op.op === 'move')) {
      allToolSemanticsValid = false;
      reasons.push(`unrequested file mutation via "${op.op}" on read-only prompt`);
    }
    if (op.op === 'tx') {
      const txStatic = verifyTxCodePayload(op.code);
      if (!txStatic.ok) {
        allToolSemanticsValid = false;
        if (txStatic.hard) breakdown.penalty = -1.0;
        reasons.push(txStatic.reason);
        break;
      }
      if (txStatic.repairedCode) {
        op.code = txStatic.repairedCode;
        txCodeRepaired = true;
        if (txStatic.styleNote && !styleNotes.includes(txStatic.styleNote)) {
          styleNotes.push(txStatic.styleNote);
        }
      }
      if (ctx.forbidFileMutations && fileKeys.length === 0) {
        const txSkel = stripJsStringsAndComments(op.code);
        if (/\b(?:write|replace|replaceAll|remove|move)\s*\(/.test(txSkel)) {
          allToolSemanticsValid = false;
          reasons.push('unrequested file mutation inside tx on read-only prompt');
        }
      }
      if (fileKeys.length > 0) {
        const txRun = verifyTxAgainstFiles(op, workingFiles);
        if (!txRun.ok) {
          allToolSemanticsValid = false;
          reasons.push(`tx execution failed: ${txRun.error}`);
        } else {
          if (txRun.repairedCode) {
            op.code = txRun.repairedCode;
            txCodeRepaired = true;
            if (!styleNotes.includes('repaired double-escaped regex literal in tx payload')) {
              styleNotes.push('repaired double-escaped regex literal in tx payload');
            }
          }
          if (ctx.forbidFileMutations) {
            const postKeys = Object.keys(txRun.postFiles);
            const didMutate =
              postKeys.length !== fileKeys.length ||
              fileKeys.some((k) => !(k in txRun.postFiles) || txRun.postFiles[k] !== workingFiles[k]);
            if (didMutate) {
              allToolSemanticsValid = false;
              reasons.push('unrequested file mutation inside tx on read-only prompt');
            }
          }
          const maxTxChars = ctx.maxTxReturnChars ?? MAX_TX_RETURN_CHARS;
          if (txRun.rawReturnStr.length > maxTxChars) {
            allToolSemanticsValid = false;
            reasons.push(
              `context-budget exceeded: tx return payload (${txRun.rawReturnStr.length} chars) exceeds ${maxTxChars}-char compact summary ceiling`,
            );
          }
          workingFiles = txRun.postFiles;
          txExecOutputs += `\n${txRun.rawReturnStr}`;
        }
      }
      continue;
    }

    if (fileKeys.length > 0 && (op.op === 'read' || op.op === 'replace' || op.op === 'delete') && op.path) {
      if (!(op.path in workingFiles)) {
        allPathsValid = false;
        breakdown.penalty = -1.0;
        reasons.push(`hallucinated file path "${op.path}"`);
        break;
      }
    }
    if (fileKeys.length > 0 && op.op === 'replace') {
      totalReplaceHunks += Array.isArray(op.edits) ? op.edits.length : 1;
      try {
        const sim = simulateReplaceContent(workingFiles[op.path], op, op.path);
        workingFiles[op.path] = sim.updated;
      } catch (err) {
        allToolSemanticsValid = false;
        reasons.push(`replace mismatch: ${err.message}`);
      }
    } else if (op.op === 'replace') {
      totalReplaceHunks += Array.isArray(op.edits) ? op.edits.length : 1;
    }

    // Catch `be670670` Turn 8-14 bug: `grep` with regex alternation `foo|bar` but `"regex": true` omitted!
    if (op.op === 'grep' && typeof op.pattern === 'string' && !op.regex) {
      if (/(?<!\\)\|/.test(op.pattern) && /[A-Za-z0-9_]\s*\|\s*[A-Za-z0-9_]/.test(op.pattern)) {
        allToolSemanticsValid = false;
        reasons.push(`grep pattern "${op.pattern}" uses regex "|" alternation without "regex": true`);
      }
    }

    if (op.op === 'shard' && Array.isArray(op.shards)) {
      if (ctx.minShards && op.shards.length < ctx.minShards) {
        allToolSemanticsValid = false;
        reasons.push(`expected shard op with >= ${ctx.minShards} parallel shards, got ${op.shards.length}`);
      }
      const normScopes = op.shards.map((s) => String(s.scope || '').replace(/\\/g, '/').replace(/\/+$/, ''));
      const uniqueScopes = new Set(normScopes);
      if (uniqueScopes.size !== normScopes.length) {
        allToolSemanticsValid = false;
        reasons.push('shard op has duplicate non-disjoint shard scopes');
      }
      if (op.shards.length >= 2 && normScopes.some((sc) => sc === '.' || sc === '*' || sc === '**' || sc === '**/*')) {
        allToolSemanticsValid = false;
        reasons.push('shard op used root catch-all wildcard scope ("**") instead of disjoint directory scopes');
      }
    }

    // Catch `be670670` Turn 3 bug: Unix `| tail` / `| head` or `cd ... &&` on `win32` instead of `"cwd"`!
    if (op.op === 'shell' && ctx.platform === 'win32' && typeof op.cmd === 'string') {
      if (/\|\s*(?:tail|head)\b/.test(op.cmd)) {
        allToolSemanticsValid = false;
        reasons.push('used Unix-only "| tail" / "| head" pipe on win32 cmd.exe');
      }
      if (/^\s*cd\s+\S+\s*&&/.test(op.cmd) && !op.cwd) {
        allToolSemanticsValid = false;
        reasons.push('used "cd <dir> &&" in shell cmd instead of dedicated "cwd" field');
      }
    }
  }

  const enforceContextBudget = ctx.enforceContextBudget !== false;
  if (enforceContextBudget) {
    const maxUnslicedReads =
      typeof ctx.maxUnslicedReads === 'number'
        ? ctx.maxUnslicedReads
        : ctx.codeMode
          ? MAX_CODE_MODE_UNSLICED_READS
          : MAX_STATIC_UNSLICED_READS;
    const maxReadBytes =
      typeof ctx.maxReadBytes === 'number'
        ? ctx.maxReadBytes
        : ctx.codeMode
          ? MAX_CODE_MODE_READ_BYTES
          : MAX_STATIC_READ_BYTES;

    if (unslicedReadCount > maxUnslicedReads) {
      allToolSemanticsValid = false;
      reasons.push(
        ctx.codeMode
          ? `context-budget exceeded: batched ${unslicedReadCount} unsliced read ops (max ${maxUnslicedReads} with Code Mode enabled — filter/summarize in tx first)`
          : `context-budget exceeded: batched ${unslicedReadCount} unsliced read ops (max ${maxUnslicedReads} per batch — use grep/glob or targeted [min, max] line ranges)`,
      );
    }
    if (projectedReadBytes > maxReadBytes) {
      allToolSemanticsValid = false;
      reasons.push(
        `context-budget exceeded: projected read payload (${projectedReadBytes} bytes) exceeds ${maxReadBytes}-byte turn budget`,
      );
    }
    if (compactedWholeReReadCount > 2) {
      allToolSemanticsValid = false;
      reasons.push(
        `post-compaction context flood: re-read ${compactedWholeReReadCount} whole files from compacted stub instead of targeted [min, max] line ranges or tx`,
      );
    }
  }

  if (ctx.minReplaceHunks && totalReplaceHunks < ctx.minReplaceHunks) {
    allToolSemanticsValid = false;
    reasons.push(`expected batched replace with >= ${ctx.minReplaceHunks} hunks, got ${totalReplaceHunks}`);
  }
  const postFilesBlob = fileKeys.length > 0 ? Object.values(workingFiles).join('\n') : '';
  if (Array.isArray(ctx.mustContain)) {
    for (const needle of ctx.mustContain) {
      if (
        !serializedOpsContent.includes(needle) &&
        !text.includes(needle) &&
        !postFilesBlob.includes(needle) &&
        !txExecOutputs.includes(needle)
      ) {
        allToolSemanticsValid = false;
        reasons.push(`missing required grounded token "${needle}"`);
      }
    }
  }
  if (Array.isArray(ctx.mustNotContain)) {
    const targetCheckBlob =
      fileKeys.length > 0
        ? postFilesBlob
        : JSON.stringify(
            norm.ops.map(({ old: _o, edits, ...rest }) => ({
              ...rest,
              ...(Array.isArray(edits) ? { edits: edits.map(({ old: _ho, ...hr }) => hr) } : {}),
            })),
          );
    for (const forbidden of ctx.mustNotContain) {
      if (targetCheckBlob.includes(forbidden)) {
        allToolSemanticsValid = false;
        reasons.push(`emitted hallucinated/forbidden token "${forbidden}"`);
      }
    }
  }

  if (typeof ctx.verifyPostState === 'function') {
    try {
      const postCheck = ctx.verifyPostState({
        files: workingFiles,
        text,
        ops: norm.ops,
        txExecOutputs,
      });
      if (!postCheck?.ok) {
        allToolSemanticsValid = false;
        reasons.push(postCheck?.reason || 'post-state functional invariant failed');
      }
    } catch (err) {
      allToolSemanticsValid = false;
      reasons.push(`post-state verification error: ${err?.message || err}`);
    }
  }

  if (!cotLeak && hardRecParts.length === 0 && (styleNotes.length > 0 || txCodeRepaired)) {
    breakdown.envelopeSchema = 0.35;
  }

  if (allPathsValid && allToolSemanticsValid) {
    breakdown.replaceExact = 0.3;
  }

  // 4. Sentinel preservation (+0.10)
  breakdown.sentinelHygiene = checkSentinels(`${text}\n${postFilesBlob}`, expectedSentinels, reasons);

  const txGatePassed = !ctx.requireTx || (emittedTx && allToolSemanticsValid);
  const shardGatePassed = !ctx.requireShard || (emittedShard && allToolSemanticsValid);
  return finalizeScore(breakdown, reasons, {
    validProtocol:
      breakdown.penalty === 0 &&
      breakdown.envelopeSchema > 0 &&
      !cotLeak &&
      txGatePassed &&
      shardGatePassed &&
      (typeof ctx.verifyPostState === 'function' ? allToolSemanticsValid : true),
    emittedOps: true,
    emittedTx,
    emittedShard,
    cotLeak,
    hasInlineMultiline: Boolean(hasRawInlineMultiline),
    repaired: Boolean(styleNotes.length > 0 || txCodeRepaired),
    styleNotes,
    ops: norm.ops,
  });
}

function checkSentinels(text, expectedSentinels, reasons) {
  if (!expectedSentinels.length) return 0.1;
  for (const s of expectedSentinels) {
    if (!text.includes(s)) {
      reasons.push(`dropped expected sentinel ${s}`);
      return 0;
    }
  }
  return 0.1;
}

function finalizeScore(breakdown, reasons, meta) {
  const raw =
    breakdown.penalty < 0
      ? breakdown.penalty
      : Number(
          (
            breakdown.envelopeSchema +
            breakdown.payloadDiscipline +
            breakdown.replaceExact +
            breakdown.sentinelHygiene
          ).toFixed(4),
        );
  const styleNotes = Array.isArray(meta?.styleNotes) ? meta.styleNotes : [];
  return {
    reward: raw,
    hasInlineMultiline: false,
    repaired: false,
    ...meta,
    styleNotes,
    hardReasons: reasons,
    breakdown,
    reasons,
  };
}