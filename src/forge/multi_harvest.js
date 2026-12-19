/**
 * Multi-Harness Session Harvester & Portable Archive Packager (`src/forge/multi_harvest.js`).
 *
 * Harvests, normalizes, and sentinel-scrubs sessions across ALL four sibling harnesses:
 *   - `baffle`     (`~/.baffle/sessions`     — `bf_ops` + `--baffle:ID--`)
 *   - `davai`      (`~/.davai/sessions`      — `da_ops` + `--davai:ID--`)
 *   - `davag`      (`~/.davag/sessions`      — `dr_ops` / `da_ops` + `--davag:ID--`)
 *   - `blenderbot` (`~/.blenderbot/sessions` — `bl_ops` + `--blenderbot:ID--`, nested `ev.data` JSONL!)
 *
 * Why all four harnesses are high-value training data for `baffle forge`:
 *   Every harness in the stack shares the exact same structural DNA:
 *     1. Zero native vendor `<tool_call>` XML/JSON — strictly ONE in-band fenced JSON envelope
 *        (`{"ops": [...]}`) per turn.
 *     2. Out-of-band `@NAME` verbatim payload blocks (`--<ns>:NAME-- ... --<ns>:end--`) for
 *        multi-line code, `bpy.tx` Python scripts, and markdown instead of `\n\"` JSON escaping.
 *     3. Read-before-replace / inspect-before-mutate causal batch discipline and error recovery.
 *     4. Decisive action-taking instead of hesitant prose-only responses (`Inkling-2-Mini` cure!).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

export const HARNESS_SPECS = {
  baffle: {
    name: 'baffle',
    defaultSubdir: '.baffle',
    fenceTag: 'bf_ops',
    payloadPrefix: 'baffle',
  },
  davai: {
    name: 'davai',
    defaultSubdir: '.davai',
    fenceTag: 'da_ops',
    payloadPrefix: 'davai',
  },
  davag: {
    name: 'davag',
    defaultSubdir: '.davag',
    fenceTag: 'dr_ops',
    payloadPrefix: 'davag',
  },
  blenderbot: {
    name: 'blenderbot',
    defaultSubdir: '.blenderbot',
    fenceTag: 'bl_ops',
    payloadPrefix: 'blenderbot',
  },
};

/**
 * Discover existing harness `sessions/` directories across `os.homedir()` and optional workspace roots.
 *
 * @param {{homeRoot?: string, extraRoots?: Array<{harness?: string, dir: string}>}} [opts]
 * @returns {Array<{harness: 'baffle'|'davai'|'davag'|'blenderbot', sessionsDir: string}>}
 */
export function discoverHarnessSessionRoots(opts = {}) {
  const homeRoot = opts.homeRoot || os.homedir();
  const found = [];
  const seen = new Set();

  const addIfPresent = (harness, candidateDir) => {
    const abs = path.resolve(candidateDir);
    const key = process.platform === 'win32' ? abs.toLowerCase() : abs;
    if (seen.has(key) || !fs.existsSync(abs)) return;
    try {
      if (!fs.statSync(abs).isDirectory()) return;
      seen.add(key);
      found.push({ harness, sessionsDir: abs });
    } catch {
      /* ignore inaccessible */
    }
  };

  for (const [harness, spec] of Object.entries(HARNESS_SPECS)) {
    addIfPresent(harness, path.join(homeRoot, spec.defaultSubdir, 'sessions'));
  }

  for (const extra of opts.extraRoots || []) {
    if (!extra?.dir) continue;
    const guessed = extra.harness || inferHarnessFromPath(extra.dir);
    const base = path.resolve(extra.dir);
    if (path.basename(base).toLowerCase() === 'sessions') {
      addIfPresent(guessed, base);
    } else {
      addIfPresent(guessed, path.join(base, 'sessions'));
      addIfPresent(guessed, base);
    }
  }

  return found;
}

export function inferHarnessFromPath(p) {
  const s = String(p || '').toLowerCase();
  if (s.includes('blenderbot')) return 'blenderbot';
  if (s.includes('davag')) return 'davag';
  if (s.includes('davai')) return 'davai';
  return 'baffle';
}

/**
 * Parse a single `transcript.jsonl` from ANY of the four harnesses (`baffle`, `davai`, `davag`,
 * `blenderbot`) into normalized `{ role: 'user' | 'assistant', content: string, isOpResult?: boolean }[]`
 * conversation turns.
 *
 * Handles both:
 *   - Flat JS schema (`baffle` / `davai` / `davag`):
 *       `{"type":"user","text":"..."}` · `{"type":"assistant","text":"..."}` · `{"type":"ops-result","text":"..."}`
 *   - Nested Python schema (`blenderbot/src/blenderbot/session/log.py`):
 *       `{"t": 173..., "type": "user", "data": {"text": "..."}}`
 *       `{"t": 173..., "type": "assistant", "data": {"text": "..."}}`
 *       `{"t": 173..., "type": "ops-result" | "op_result" | "results", "data": {"text": "..."}}`
 */
function formatStructuredOpsResultEvent(payload, ev) {
  const results = Array.isArray(payload.results) ? payload.results : [];
  const errors = Array.isArray(payload.errors) ? payload.errors : [];
  const status = String(payload.status || ev.status || 'ok');
  if (!results.length && !errors.length) return null;

  // Infer fence dialect from nested Python (`t` + `data`) vs Baffle JS (`ts`)
  const fence = ev.data && typeof ev.data === 'object' ? 'bl_results' : 'bf_results';
  if (status === 'plan-failed') {
    const lines = ['BATCH REJECTED — nothing was applied. Fix and resubmit the whole batch.'];
    for (const e of errors) lines.push(`  [${e.index ?? '?'}] ${e.op || 'op'}: ${e.message || e.error || 'failed'}`);
    return `\`\`\`${fence}\n${lines.join('\n')}\n\`\`\``;
  }

  const lines = [];
  for (const r of results) {
    const idx = r.index ?? 0;
    const opName = r.op || 'op';
    if (r.ok === false) {
      lines.push(`[${idx}] ${opName} FAILED: ${r.error || r.message || 'failed'}`);
    } else if (opName === 'read' && r.result && typeof r.result.content === 'string') {
      const l0 = r.result.lines?.[0] ?? 1;
      const l1 = r.result.lines?.[1] ?? '';
      const tot = r.result.totalLines ?? '';
      lines.push(`[${idx}] read: ${r.result.path} lines ${l0}-${l1} of ${tot}\n${r.result.content}`);
    } else if (opName === 'tx' && r.result && typeof r.result === 'object') {
      const changes = Array.isArray(r.result.changes) ? r.result.changes : [];
      const txLines = [
        `[${idx}] tx: ${changes.length} file(s) changed (${r.result.opsCount ?? 0} fs ops)${r.result.note ? ` [${r.result.note}]` : ''}`,
      ];
      for (const c of changes) {
        txLines.push(`  ${c.path} ${c.action} (${c.delta >= 0 ? '+' : ''}${c.delta} lines)`);
      }
      if (r.result.logs?.length) txLines.push(`logs:\n${r.result.logs.join('\n')}`);
      if (r.result.output !== undefined) txLines.push(`return:\n${r.result.output}`);
      lines.push(txLines.join('\n'));
    } else {
      lines.push(`[${idx}] ${opName}: ${JSON.stringify(r.result ?? { ok: true })}`);
    }
  }
  for (const e of errors) {
    lines.push(`[${e.index ?? '?'}] ${e.op || 'op'} ERROR: ${e.message || e.error || 'error'}`);
  }
  return lines.length ? `\`\`\`${fence}\n${lines.join('\n')}\n\`\`\`` : null;
}

function hasPeriodicHarvestCycle(text) {
  if (!text || text.length < 2048) return false;
  const tail = text.slice(-2048);
  const probe = tail.slice(-64);
  const at = tail.lastIndexOf(probe, tail.length - 65);
  if (at < 0) return false;
  const period = tail.length - 64 - at;
  if (period < 2 || period > 512 || tail.length / period < 4) return false;
  return tail.slice(period) === tail.slice(0, -period);
}

const LEAKED_GEMINI_THOUGHT_HEADER_RE =
  /^[ \t]*(?:<ctrl94>|düşünceler|sthought|생각하는 과정(?:\.{3}|:)?|思考过程[:：]?)[ \t]*\r?\n/;

const GEMINI_CODE_RECEIVERS = new Set([
  'self', 'this', 'cls', 'super', 'ctx', 'cfg', 'req', 'res', 'err', 'op', 'ops',
  'el', 'ev', 'fn', 'db', 'fs', 'os', 'io', 'np', 'pd', 'nn', 'tf', 'pkg', 'mod',
  'std', 'sys', 'win', 'doc', 'app', 'ui', 'bus', 'log', 'tx', 're', 'ast', 'url',
  'uri', 'path', 'http', 'https', 'zlib', 'util', 'crypto', 'stream', 'events',
  'process', 'console', 'window', 'document', 'global', 'Math', 'JSON', 'Object',
  'Array', 'String', 'Number', 'Boolean', 'Promise', 'Error', 'Buffer', 'Symbol',
  'Reflect', 'Proxy', 'Intl', 'React', 'Modal', 'modal', 'torch', 'Journal',
  'Sandbox', 'Ledger',
]);

function hasUnclosedInlineBackticks(linePrefix) {
  let inSpan = 0;
  for (let i = 0; i < linePrefix.length; i++) {
    if (linePrefix[i] !== '`') continue;
    let k = 1;
    while (i + k < linePrefix.length && linePrefix[i + k] === '`') k++;
    if (inSpan === 0) inSpan = k;
    else if (inSpan === k) inSpan = 0;
    i += k - 1;
  }
  return inSpan !== 0;
}

function stripGeminiEndrawTail(text) {
  if (!text || !text.includes('endraw')) return text;
  const lines = String(text).split('\n');
  const out = [];
  let inOps = false;
  let inPayload = false;
  let skippingEndraw = false;

  for (const line of lines) {
    if (skippingEndraw) {
      if (/^[ \t]*`{3,}[ \t]*(?:da_ops|bf_ops|dr_ops|bl_ops)[ \t]*$/i.test(line)) {
        skippingEndraw = false;
        inOps = true;
        out.push(line);
      }
      continue;
    }
    if (!inOps) {
      if (/(?:^|\S)[ \t]*`{3,}[ \t]*(?:da_ops|bf_ops|dr_ops|bl_ops)[ \t]*$/i.test(line) && !line.includes('````')) {
        inOps = true;
        out.push(line);
        continue;
      }
      if (/^[ \t]*\{%[ \t]*endraw[ \t]*%\}[ \t]*\r?$/.test(line)) {
        skippingEndraw = true;
        continue;
      }
      if (/^[ \t]*\[superseded (?:da_ops|bf_ops) (?:payload|batch) omitted — .*\][ \t]*\r?$/.test(line)) {
        continue;
      }
      out.push(line);
      continue;
    }
    if (!inPayload && /^--(?:davai|baffle|davag|blenderbot):[A-Za-z0-9_-]+--[ \t]*\r?$/.test(line)) {
      inPayload = true;
      out.push(line);
      continue;
    }
    if (inPayload && /^--(?:davai|baffle|davag|blenderbot):end--[ \t]*\r?$/.test(line)) {
      inPayload = false;
      out.push(line);
      continue;
    }
    if (!inPayload) {
      const closeEndraw = line.match(/^([ \t]*`{3,})[ \t]*\{%[ \t]*endraw[ \t]*%\}[ \t]*\r?$/);
      if (closeEndraw) {
        out.push(closeEndraw[1]);
        inOps = false;
        skippingEndraw = true;
        continue;
      }
      if (/^[ \t]*`{3,}[ \t]*\r?$/.test(line)) {
        inOps = false;
        out.push(line);
        continue;
      }
    }
    out.push(line);
  }
  return out.join('\n');
}

function findOpsFenceSeamInLeakedThought(s) {
  const re = /(?:^|\n)([^\n]*?)([ \t]*`{3,}[ \t]*(?:da_ops|bf_ops|dr_ops|bl_ops)[ \t]*)(?=\r?\n|$)/gi;
  let m;
  while ((m = re.exec(s)) !== null) {
    if (hasUnclosedInlineBackticks(m[1])) continue;
    const lineStart = m.index + (s[m.index] === '\n' ? 1 : 0);
    const fenceStart = lineStart + m[1].length;
    return {
      thought: s.slice(0, fenceStart).trim(),
      text: s.slice(fenceStart).replace(/^[ \t]+/, ''),
    };
  }
  return null;
}

function findGeminiProseGlueSeam(s) {
  let fenceLen = 0;
  let inlineTickLen = 0;
  for (let i = 0; i < s.length; i++) {
    if (inlineTickLen === 0 && (i === 0 || s[i - 1] === '\n')) {
      let ws = i;
      while (ws < s.length && (s[ws] === ' ' || s[ws] === '\t')) ws++;
      if (s.startsWith('```', ws)) {
        let k = 3;
        while (ws + k < s.length && s[ws + k] === '`') k++;
        if (fenceLen === 0) fenceLen = k;
        else if (k >= fenceLen) fenceLen = 0;
        i = ws + k - 1;
        continue;
      }
    }
    if (fenceLen > 0) continue;
    if (s[i] === '\n' && s[i + 1] === '\n') {
      inlineTickLen = 0;
      continue;
    }
    if (s[i] === '`') {
      let k = 1;
      while (i + k < s.length && s[i + k] === '`') k++;
      if (inlineTickLen === 0) inlineTickLen = k;
      else if (k === inlineTickLen) inlineTickLen = 0;
      i += k - 1;
      continue;
    }
    if (inlineTickLen > 0) continue;

    const ch = s[i];
    if (ch === '.' || ch === '!' || ch === '?') {
      if (s[i + 1] === '.' || s[i - 1] === '.') continue;
      const prev = s[i - 1] || '';
      if (!/[a-zA-Z)`*"]/.test(prev)) continue;
      if (ch === '.' && /[A-Z]/.test(prev) && !/[a-z)`*"]/.test(prev)) continue;

      const rest = s.slice(i + 1, i + 20);
      if (
        !/^(?:[A-Z][a-z —–-]|I |\*\*[A-Z0-9`]|#{1,6} [A-Z0-9`*"]|[1-9]\. (?:\*\*|[A-Z`])|- (?:\*\*|[A-Z][a-z]))/.test(
          rest,
        )
      ) {
        continue;
      }
      if (ch === '.' && /^[A-Z][a-z]/.test(rest)) {
        const afterWord = s.slice(i + 1, i + 40).match(/^[A-Za-z0-9_]+/)?.[0] || '';
        const nextCh = s[i + 1 + afterWord.length] || '';
        if (/[a-z0-9][A-Z]|[0-9_]/.test(afterWord) || /[([./\\]/.test(nextCh)) continue;
        const beforeToken = s.slice(Math.max(0, i - 40), i).match(/[A-Za-z0-9_.$]+$/)?.[0] || '';
        if (/[_.$0-9]|[a-z][A-Z]/.test(beforeToken) || GEMINI_CODE_RECEIVERS.has(beforeToken)) continue;
      }
      return i + 1;
    }
  }
  return -1;
}

/**
 * Clean historical `davai` Gemini 4 turns where `<ctrl94>...<ctrl95>` or localized thought headers
 * (`sthought\n`, `düşünceler\n`, `생각하는 과정:\n`, `思考过程：\n`) or `{% endraw %}` tails leaked into `ev.text`.
 */
export function splitLeakedGeminiThought(raw) {
  if (!raw) return { leaked: false, unsplitLeak: false, thinking: '', text: '' };
  let cleaned = stripGeminiEndrawTail(String(raw)).replace(/^[ \t]*\{%[ \t]*endraw[ \t]*%\}[ \t]*\r?\n?/gm, '');

  // Explicit `<ctrl94>...<ctrl95>` control-token wrapper outside code blocks
  if (/^[ \t]*<ctrl94>/i.test(cleaned) && cleaned.includes('<ctrl95>')) {
    const openEnd = cleaned.indexOf('<ctrl94>') + 8;
    const closeIdx = cleaned.indexOf('<ctrl95>', openEnd);
    if (closeIdx !== -1) {
      return {
        leaked: true,
        unsplitLeak: false,
        thinking: cleaned.slice(openEnd, closeIdx).trim(),
        text: cleaned.slice(closeIdx + 8).replace(/^\r?\n/, ''),
      };
    }
  }

  const m = LEAKED_GEMINI_THOUGHT_HEADER_RE.exec(cleaned);
  if (!m) return { leaked: cleaned !== raw, unsplitLeak: false, thinking: '', text: cleaned };

  let body = cleaned.slice(m[0].length);
  if (body.includes('<ctrl95>')) {
    const c95 = body.indexOf('<ctrl95>');
    return {
      leaked: true,
      unsplitLeak: false,
      thinking: body.slice(0, c95).trim(),
      text: body.slice(c95 + 8).replace(/^\r?\n/, ''),
    };
  }

  const trimmed = body.replace(/^[ \t\r\n]+/, '');
  if (/^`{3,}[ \t]*(?:da_ops|bf_ops|dr_ops|bl_ops)\b/i.test(trimmed)) {
    return { leaked: true, unsplitLeak: false, thinking: '', text: trimmed };
  }

  const fenceSeam = findOpsFenceSeamInLeakedThought(body);
  if (fenceSeam) {
    return { leaked: true, unsplitLeak: false, thinking: fenceSeam.thought, text: fenceSeam.text };
  }

  const pg = findGeminiProseGlueSeam(body);
  if (pg > 0) {
    return {
      leaked: true,
      unsplitLeak: false,
      thinking: body.slice(0, pg).trim(),
      text: body.slice(pg),
    };
  }

  return { leaked: true, unsplitLeak: true, thinking: '', text: body };
}

export function parseAnyHarnessTranscript(rawJsonl, opts = {}) {
  const resolveResumeTranscript =
    typeof opts.resolveResumeTranscript === 'function' ? opts.resolveResumeTranscript : null;
  const visitedResumeIds = opts._visitedResumeIds || new Set();
  const turns = [];
  const lines = String(rawJsonl || '').split(/\r?\n/);
  const isResultType = (t) =>
    t === 'ops-result' ||
    t === 'op-result' ||
    t === 'op_result' ||
    t === 'operator-tx' ||
    t === 'results' ||
    t === 'bf_results' ||
    t === 'da_results' ||
    t === 'dr_results' ||
    t === 'bl_results';

  for (const line of lines) {
    if (!line.trim()) continue;
    let ev;
    try {
      ev = JSON.parse(line);
    } catch {
      continue;
    }
    if (!ev || typeof ev !== 'object') continue;

    const type = String(ev.type || '').toLowerCase();
    const payload = ev.data && typeof ev.data === 'object' ? ev.data : ev;

    if (type === 'resume' && resolveResumeTranscript) {
      const parentId = String(payload.id || ev.id || '').trim();
      if (parentId && !visitedResumeIds.has(parentId) && visitedResumeIds.size < 16) {
        visitedResumeIds.add(parentId);
        const parentRaw = resolveResumeTranscript(parentId);
        if (parentRaw) {
          const parentTurns = parseAnyHarnessTranscript(parentRaw, {
            ...opts,
            _visitedResumeIds: visitedResumeIds,
          });
          turns.push(...parentTurns);
        }
      }
      continue;
    }

    if (type === 'context-clear') {
      turns.length = 0;
      continue;
    }

    if (type === 'native-calls') {
      const blk = typeof payload.block === 'string' ? payload.block : typeof ev.block === 'string' ? ev.block : '';
      if (blk.trim()) {
        const last = turns[turns.length - 1];
        if (last && last.role === 'assistant') {
          last.content = `${last.content}\n\n${blk}`;
        } else {
          turns.push({ role: 'assistant', content: blk, isOpResult: false });
        }
      }
      continue;
    }

    if (type === 'ops-rejected') {
      const errs = Array.isArray(payload.errors) ? payload.errors : [];
      const summary = errs.map((e) => `${e?.op || 'op'}: ${e?.message || e?.error || 'rejected'}`).join('; ') || 'validation failed';
      turns.push({
        role: 'user',
        content: `Batch not applied (${summary}). Disk was unchanged.`,
        isOpResult: true,
      });
      continue;
    }

    if (type === 'parse-error') {
      const errMsg = String(payload.error || ev.error || 'parse error').split(/\r?\n/)[0];
      turns.push({
        role: 'user',
        content: `Malformed ops block (${errMsg}). Nothing was executed.`,
        isOpResult: true,
      });
      continue;
    }

    if (type === 'operator-shell') {
      const cmd = String(payload.cmd || ev.cmd || '').trim();
      if (cmd) {
        const notRun = payload.notRun || ev.notRun;
        const shTxt = notRun
          ? `The operator tried to run a shell command, but it was not run:\n$ ${cmd}\n${notRun}`
          : `The operator ran a shell command:\n$ ${cmd}\nexit ${payload.exitCode ?? ev.exitCode ?? 0}`;
        turns.push({ role: 'user', content: shTxt, isOpResult: true });
      }
      continue;
    }

    let text =
      typeof payload.text === 'string'
        ? payload.text
        : typeof payload.content === 'string'
          ? payload.content
          : typeof ev.text === 'string'
            ? ev.text
            : null;

    if ((!text || !text.trim()) && isResultType(type)) {
      text = formatStructuredOpsResultEvent(payload, ev);
    }

    if (!text || !text.trim()) continue;

    if (type === 'paste') {
      turns.push({ role: 'user', content: text, isOpResult: false, isPaste: true });
    } else if (type === 'user' || type === 'steer' || type === 'steered') {
      const prev = turns[turns.length - 1];
      if (prev && prev.role === 'user' && !prev.isOpResult && !prev.isPaste && text.startsWith(prev.content)) {
        prev.content = text;
      } else {
        turns.push({ role: 'user', content: text, isOpResult: false });
      }
    } else if (type === 'assistant') {
      let rawThinking =
        typeof payload.thinking === 'string'
          ? payload.thinking
          : typeof payload.reasoning_content === 'string'
            ? payload.reasoning_content
            : typeof ev.thinking === 'string'
              ? ev.thinking
              : '';
      let cleanText = text;
      let unsplitThoughtLeak = false;
      if (!rawThinking || cleanText.includes('endraw') || LEAKED_GEMINI_THOUGHT_HEADER_RE.test(cleanText)) {
        const gemSplit = splitLeakedGeminiThought(cleanText);
        if (gemSplit.leaked) {
          cleanText = gemSplit.text;
          unsplitThoughtLeak = Boolean(gemSplit.unsplitLeak);
          if (!rawThinking && gemSplit.thinking) rawThinking = gemSplit.thinking;
        }
      }
      if (!cleanText || !cleanText.trim()) continue;
      const stopReason = payload.stop || ev.stop || null;
      const trimmedThinking = rawThinking.trim();
      const keepThinking =
        stopReason !== 'max_tokens' &&
        trimmedThinking.length >= 16 &&
        trimmedThinking.length <= 32_000 &&
        !hasPeriodicHarvestCycle(trimmedThinking);
      turns.push({
        role: 'assistant',
        content: cleanText,
        isOpResult: false,
        ...(unsplitThoughtLeak ? { unsplitThoughtLeak: true } : {}),
        ...(keepThinking ? { thinking: trimmedThinking } : {}),
      });
    } else if (isResultType(type)) {
      turns.push({ role: 'user', content: text, isOpResult: true });
    }
  }

  return turns;
}

const ANY_OPS_FENCE_RE = /^([ \t]*`{3,}|~{3,})[ \t]*(da_ops|dr_ops|bl_ops|bf_ops)\b/gim;
const ANY_RESULTS_FENCE_RE = /^([ \t]*`{3,}|~{3,})[ \t]*(da_results|dr_results|bl_results|bf_results)\b/gim;
const ANY_PAYLOAD_OPEN_RE = /^--(?:davai|davag|blenderbot|baffle):([A-Za-z0-9_-]+)--([ \t]*)$/gm;
const ANY_PAYLOAD_CLOSE_RE = /^--(?:davai|davag|blenderbot|baffle):end--([ \t]*)$/gm;

/**
 * Optionally translate dialect tags (`da_ops` / `dr_ops` / `bl_ops` -> `bf_ops` and
 * `--davai:ID--` / `--davag:ID--` / `--blenderbot:ID--` -> `--baffle:ID--`) when unifying
 * file/shell/search turns into pure `bf_ops` SFT/DPO format, OR preserve native tags (`bl_ops`)
 * for multi-dialect structural training!
 */
export function translateOpsFenceDialect(text, target = 'bf_ops') {
  if (!text || target === 'preserve') return text;
  const resTag = target === 'bf_ops' ? 'bf_results' : `${target.replace(/_ops$/, '')}_results`;
  const payPrefix =
    target === 'bf_ops'
      ? 'baffle'
      : target === 'da_ops'
        ? 'davai'
        : target === 'dr_ops'
          ? 'davag'
          : 'blenderbot';

  return String(text)
    .replace(ANY_OPS_FENCE_RE, `$1${target}`)
    .replace(ANY_RESULTS_FENCE_RE, `$1${resTag}`)
    .replace(ANY_PAYLOAD_OPEN_RE, `--${payPrefix}:$1--$2`)
    .replace(ANY_PAYLOAD_CLOSE_RE, `--${payPrefix}:end--$1`);
}

const CORE_FILE_SHELL_OPS = new Set([
  'read',
  'list',
  'grep',
  'glob',
  'write',
  'replace',
  'delete',
  'move',
  'tx',
  'shell',
]);

/**
 * Check whether an assistant turn contains a valid single in-band fenced ops block across ANY
 * of the 4 sibling dialects (`bf_ops`, `da_ops`, `dr_ops`, `bl_ops`) with balanced `@NAME` payloads.
 */
export function inspectMultiHarnessTurn(text) {
  const str = String(text || '');
  const fenceMatches = [...str.matchAll(/^[ \t]*(?:`{3,}|~{3,})[ \t]*(bf_ops|da_ops|dr_ops|bl_ops)[ \t]*$/gim)];
  if (fenceMatches.length === 0) {
    return { hasOps: false, valid: true, dialect: null, ops: [], allCoreOps: false };
  }
  if (fenceMatches.length > 1) {
    return { hasOps: true, valid: false, reason: 'multiple ops blocks', dialect: null, ops: [], allCoreOps: false };
  }

  const dialect = fenceMatches[0][1].toLowerCase();
  const blockRe = new RegExp(
    `^[ \\t]*(\`{3,}|~{3,})[ \\t]*${dialect}[ \\t]*\\r?\\n([\\s\\S]*?)\\r?\\n[ \\t]*\\1[ \\t]*$`,
    'im',
  );
  const m = blockRe.exec(str);
  if (!m) {
    return { hasOps: true, valid: false, reason: 'unterminated ops fence', dialect, ops: [], allCoreOps: false };
  }

  const body = m[2];
  const lines = body.split(/\r?\n/);
  const envLines = [];
  const payloads = new Map();
  let i = 0;

  while (i < lines.length) {
    const open = /^--(?:baffle|davai|davag|blenderbot):([A-Za-z0-9_-]+)--[ \t]*$/.exec(lines[i]);
    if (!open) {
      envLines.push(lines[i]);
      i++;
      continue;
    }
    const id = open[1];
    if (payloads.has(id)) {
      return { hasOps: true, valid: false, reason: `duplicate payload ${id}`, dialect, ops: [], allCoreOps: false };
    }
    i++;
    const pLines = [];
    let closed = false;
    while (i < lines.length) {
      if (/^--(?:baffle|davai|davag|blenderbot):end--[ \t]*$/.test(lines[i])) {
        closed = true;
        i++;
        break;
      }
      pLines.push(lines[i]);
      i++;
    }
    if (!closed) {
      return { hasOps: true, valid: false, reason: `unclosed payload ${id}`, dialect, ops: [], allCoreOps: false };
    }
    payloads.set(id, pLines.join('\n'));
  }

  let parsed;
  try {
    parsed = JSON.parse(envLines.join('\n'));
  } catch {
    return { hasOps: true, valid: false, reason: 'invalid envelope JSON', dialect, ops: [], allCoreOps: false };
  }

  if (!parsed || !Array.isArray(parsed.ops) || parsed.ops.length === 0) {
    return { hasOps: true, valid: false, reason: 'empty or non-array ops', dialect, ops: [], allCoreOps: false };
  }

  // Verify bijective `@NAME` payload references (ignoring `@vault:*` and `@sym:*` sentinels!)
  const usedPayloads = new Set();
  const checkRefs = (val) => {
    if (typeof val === 'string') {
      if (val.startsWith('@') && !val.startsWith('@vault:') && !val.startsWith('@sym:')) {
        const ref = val.slice(1);
        if (/^[A-Za-z0-9_-]+$/.test(ref)) {
          if (!payloads.has(ref)) throw new Error(`missing payload @${ref}`);
          usedPayloads.add(ref);
        }
      }
      return;
    }
    if (Array.isArray(val)) {
      for (const item of val) checkRefs(item);
      return;
    }
    if (val && typeof val === 'object') {
      for (const v of Object.values(val)) checkRefs(v);
    }
  };

  try {
    checkRefs(parsed.ops);
  } catch (err) {
    return { hasOps: true, valid: false, reason: err.message, dialect, ops: [], allCoreOps: false };
  }

  if (usedPayloads.size !== payloads.size) {
    return { hasOps: true, valid: false, reason: 'orphan unreferenced payload block', dialect, ops: [], allCoreOps: false };
  }

  const allCoreOps = parsed.ops.every((o) => o && typeof o.op === 'string' && CORE_FILE_SHELL_OPS.has(o.op));
  const hasTx = parsed.ops.some((o) => o && o.op === 'tx');
  return {
    hasOps: true,
    valid: true,
    dialect,
    ops: parsed.ops,
    payloadCount: payloads.size,
    allCoreOps,
    hasTx,
  };
}

/**
 * Package sentinel-scrubbed sessions across multiple harnesses (`baffle`, `davai`, `davag`,
 * `blenderbot`) into a single compressed, AEAD-encrypted binary `Uint8Array` (`BAFFLE_FLEET_V1`
 * magic `0xBF, 0x5A`) for effortless cross-machine transfer via the iPhone Pocket Acoustic Coupler!
 *
 * Key privacy guarantee:
 *   Raw `.davai`, `.davag`, and `.blenderbot` transcripts are passed through `SentinelSanitizer`
 *   (`pii` + live secret/URL scrubbing) BEFORE leaving the source machine unless `scrub === false`,
 *   so sensitive paths, emails, URLs, and API keys are scrubbed into `@sym:*` sentinels automatically!
 *
 * @param {{
 *   roots?: Array<{harness: string, sessionsDir: string}>,
 *   homeRoot?: string,
 *   harnesses?: string[],
 *   maxSessionsPerHarness?: number,
 *   maxBytesPerSession?: number,
 *   scrub?: boolean,
 *   vault?: import('../vault/secretbox.js').Vault|null,
 *   encryptKey: Buffer|Uint8Array
 * }} opts
 */
export function packMultiHarnessSyncArchive(opts) {
  if (!opts?.encryptKey || opts.encryptKey.length !== 32) {
    throw new Error('packMultiHarnessSyncArchive requires a 32-byte symmetric encryptKey');
  }

  const allowedHarnesses = opts.harnesses?.length ? new Set(opts.harnesses) : null;
  const roots = (opts.roots || discoverHarnessSessionRoots({ homeRoot: opts.homeRoot })).filter(
    (r) => !allowedHarnesses || allowedHarnesses.has(r.harness),
  );

  const maxPerHarness = opts.maxSessionsPerHarness ?? 250;
  const maxBytesPerSession = opts.maxBytesPerSession ?? 8_000_000;
  const sanitizer = opts.scrub !== false ? new SentinelSanitizer({ level: 'pii', vault: opts.vault || null }) : null;

  const sessions = [];
  const countsByHarness = {};

  for (const { harness, sessionsDir } of roots) {
    if (!fs.existsSync(sessionsDir)) continue;
    const entries = fs
      .readdirSync(sessionsDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort()
      .reverse()
      .slice(0, maxPerHarness);

    for (const dirName of entries) {
      const fullDir = path.join(sessionsDir, dirName);
      const tf = path.join(fullDir, 'transcript.jsonl');
      if (!fs.existsSync(tf)) continue;
      const stat = fs.statSync(tf);
      if (stat.size === 0 || stat.size > maxBytesPerSession) continue;

      let meta = { id: dirName.split('-').pop() || dirName };
      const mf = path.join(fullDir, 'meta.json');
      if (fs.existsSync(mf)) {
        try {
          meta = JSON.parse(fs.readFileSync(mf, 'utf8'));
        } catch {
          /* keep fallback meta */
        }
      }

      const rawTranscript = fs.readFileSync(tf, 'utf8');
      const safeTranscript = sanitizer ? sanitizer.scrub(rawTranscript) : rawTranscript;
      const safeMeta = sanitizer ? sanitizer.scrubValue(meta) : meta;

      // double-check zero raw credentials remain after scrubbing
      if (sanitizer && !scanForRawSecrets(safeTranscript).clean) {
        continue;
      }

      sessions.push({
        harness,
        dirName,
        sessionId: String(safeMeta.id || dirName),
        meta: safeMeta,
        transcriptJsonl: safeTranscript,
      });
      countsByHarness[harness] = (countsByHarness[harness] || 0) + 1;
    }
  }

  const archiveObj = {
    magic: 'BAFFLE_FLEET_V1',
    exportedAt: new Date().toISOString(),
    sourceHost: os.hostname(),
    sourcePlatform: process.platform,
    scrubbed: Boolean(sanitizer),
    countsByHarness,
    keymap: sanitizer ? sanitizer.exportMap() : {},
    sessions,
  };

  const plainBuf = Buffer.from(JSON.stringify(archiveObj), 'utf8');
  const compressed = zlib.deflateRawSync(plainBuf, { level: 6 });

  // Encrypt with standard WebCrypto-compatible AES-256-GCM (`12B` IV + ciphertext + `16B` auth tag)
  // so BOTH Node CLI AND the offline iPhone Safari PWA (`crypto.subtle`) can inspect/verify if needed!
  const iv = crypto.randomBytes(12);
  const aad = Buffer.from('BAFFLE_FLEET_V1', 'utf8');
  const cipher = crypto.createCipheriv('aes-256-gcm', Buffer.from(opts.encryptKey), iv);
  cipher.setAAD(aad);
  const enc = Buffer.concat([cipher.update(compressed), cipher.final()]);
  const tag = cipher.getAuthTag();

  // Wire format: [0xBF, 0x5A, 0x02 (AES-256-GCM), iv (12B), ciphertext + tag (16B)]
  const wire = Buffer.concat([Buffer.from([0xbf, 0x5a, 0x02]), iv, enc, tag]);

  return {
    encryptedBytes: new Uint8Array(wire),
    plainBytes: plainBuf.length,
    compressedBytes: compressed.length,
    summary: {
      totalSessions: sessions.length,
      countsByHarness,
      scrubbedSymbols: sanitizer ? sanitizer.symbolCount : 0,
      encryptedBytes: wire.length,
    },
  };
}

/**
 * Decrypt and unpack a `BAFFLE_FLEET_V1` (`0xBF5A`) multi-harness archive onto the target machine!
 *
 * Imports sessions cleanly into `<baffleHome>/imported_sessions/<harness>/<dirName>/` (never
 * clobbering existing local session folders) so `baffle forge dataset` automatically harvests
 * BOTH local and imported cross-machine sessions!
 *
 * @param {Uint8Array|Buffer} encryptedBytes
 * @param {{
 *   decryptKey: Buffer|Uint8Array,
 *   destRootDir?: string|null,
 *   sanitizer?: SentinelSanitizer|null
 * }} opts
 */
export function unpackMultiHarnessSyncArchive(encryptedBytes, opts) {
  const buf = Buffer.from(encryptedBytes);
  if (buf.length < 3 + 12 + 16 || buf[0] !== 0xbf || buf[1] !== 0x5a || buf[2] !== 0x02) {
    throw new Error('Invalid 0xBF5A Multi-Harness Fleet Archive header');
  }
  if (!opts?.decryptKey || opts.decryptKey.length !== 32) {
    throw new Error('unpackMultiHarnessSyncArchive requires the 32-byte symmetric decryptKey');
  }

  const iv = buf.subarray(3, 15);
  const tag = buf.subarray(buf.length - 16);
  const ct = buf.subarray(15, buf.length - 16);

  const decipher = crypto.createDecipheriv('aes-256-gcm', Buffer.from(opts.decryptKey), iv);
  decipher.setAAD(Buffer.from('BAFFLE_FLEET_V1', 'utf8'));
  decipher.setAuthTag(tag);

  let compressed;
  try {
    compressed = Buffer.concat([decipher.update(ct), decipher.final()]);
  } catch {
    throw new Error('Fleet Archive authentication failed (wrong acoustic key or corrupted drop)');
  }

  const archive = JSON.parse(zlib.inflateRawSync(compressed).toString('utf8'));
  if (archive.magic !== 'BAFFLE_FLEET_V1') {
    throw new Error('Decrypted Fleet Archive magic mismatch');
  }

  if (opts.sanitizer && archive.keymap) {
    opts.sanitizer.loadMap(archive.keymap);
  }

  let writtenSessions = 0;
  let skippedExisting = 0;
  const writtenByHarness = {};

  if (opts.destRootDir) {
    for (const s of archive.sessions || []) {
      const safeHarness = String(s.harness || 'baffle').replace(/[^a-z0-9_-]/gi, '');
      const safeDirName = path.basename(String(s.dirName || s.sessionId || 'session'));
      const targetDir = path.join(opts.destRootDir, safeHarness, safeDirName);
      if (fs.existsSync(path.join(targetDir, 'transcript.jsonl'))) {
        skippedExisting++;
        continue;
      }
      fs.mkdirSync(targetDir, { recursive: true });
      fs.writeFileSync(
        path.join(targetDir, 'meta.json'),
        JSON.stringify({ ...s.meta, importedFromHost: archive.sourceHost, harness: safeHarness }, null, 2) + '\n',
      );
      fs.writeFileSync(path.join(targetDir, 'transcript.jsonl'), s.transcriptJsonl);
      writtenSessions++;
      writtenByHarness[safeHarness] = (writtenByHarness[safeHarness] || 0) + 1;
    }
  }

  return {
    archive,
    writtenSessions,
    skippedExisting,
    writtenByHarness,
    importedSymbols: Object.keys(archive.keymap || {}).length,
  };
}

/**
 * Permanently archive local sibling harness transcripts (`~/.davai/sessions`, `~/.davag/sessions`,
 * `~/.blenderbot/sessions`) into `<baffleHome>/imported_sessions/<harness>/<dirName>/` with full
 * `SentinelSanitizer` PII/secret scrubbing!
 *
 * Why this matters when transitioning from `davai` to `baffle` as daily driver:
 *   `davai` runs `pruneSessions(home, { days: 30, keep: 100 })` on startup, evicting sessions older
 *   than 30 days or beyond 100 directories. Archiving them into `~/.baffle/imported_sessions/davai/`
 *   preserves every historical engineering trajectory permanently (with zero pruning and automatic
 *   `dedupeKey` deduplication against live `~/.davai/sessions/` inside `buildForgeDataset`).
 *
 * @param {{
 *   homeRoot?: string,
 *   destRootDir: string,
 *   harnesses?: Array<'davai'|'davag'|'blenderbot'>,
 *   maxBytesPerSession?: number,
 *   scrub?: boolean,
 *   vault?: import('../vault/secretbox.js').Vault|null,
 * }} opts
 */
export function archiveLocalSiblingSessionsToBaffle(opts) {
  if (!opts?.destRootDir) {
    throw new Error('archiveLocalSiblingSessionsToBaffle requires destRootDir');
  }
  const targetHarnesses = new Set(opts.harnesses || ['davai', 'davag', 'blenderbot']);
  const roots = discoverHarnessSessionRoots({ homeRoot: opts.homeRoot }).filter((r) =>
    targetHarnesses.has(r.harness),
  );
  const maxBytes = opts.maxBytesPerSession ?? 12_000_000;
  const sanitizer =
    opts.scrub !== false ? new SentinelSanitizer({ level: 'pii', vault: opts.vault || null }) : null;

  let archivedCount = 0;
  let skippedExisting = 0;
  let skippedRawSecrets = 0;
  const archivedByHarness = {};

  for (const { harness, sessionsDir } of roots) {
    if (!fs.existsSync(sessionsDir)) continue;
    const entries = fs
      .readdirSync(sessionsDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();

    for (const dirName of entries) {
      const srcDir = path.join(sessionsDir, dirName);
      const tf = path.join(srcDir, 'transcript.jsonl');
      if (!fs.existsSync(tf)) continue;

      const dstDir = path.join(opts.destRootDir, harness, dirName);
      if (fs.existsSync(path.join(dstDir, 'transcript.jsonl'))) {
        skippedExisting++;
        continue;
      }

      let stat;
      try {
        stat = fs.statSync(tf);
      } catch {
        continue;
      }
      if (stat.size === 0 || (maxBytes > 0 && stat.size > maxBytes)) continue;

      const rawTranscript = fs.readFileSync(tf, 'utf8');
      if (!rawTranscript.trim()) continue;
      const safeTranscript = sanitizer ? sanitizer.scrub(rawTranscript) : rawTranscript;
      if (sanitizer && !scanForRawSecrets(safeTranscript).clean) {
        skippedRawSecrets++;
        continue;
      }

      let meta = { id: dirName.split('-').pop() || dirName };
      const mf = path.join(srcDir, 'meta.json');
      if (fs.existsSync(mf)) {
        try {
          meta = JSON.parse(fs.readFileSync(mf, 'utf8'));
        } catch {
          /* keep fallback meta */
        }
      }
      const safeMeta = sanitizer ? sanitizer.scrubValue(meta) : meta;

      fs.mkdirSync(dstDir, { recursive: true });
      fs.writeFileSync(
        path.join(dstDir, 'meta.json'),
        JSON.stringify(
          {
            ...safeMeta,
            archivedFromLocal: true,
            sourceHost: os.hostname(),
            harness,
          },
          null,
          2,
        ) + '\n',
      );
      fs.writeFileSync(path.join(dstDir, 'transcript.jsonl'), safeTranscript);
      archivedCount++;
      archivedByHarness[harness] = (archivedByHarness[harness] || 0) + 1;
    }
  }

  return {
    destRootDir: path.resolve(opts.destRootDir),
    archivedCount,
    skippedExisting,
    skippedRawSecrets,
    archivedByHarness,
    scrubbedSymbols: sanitizer ? sanitizer.symbolCount : 0,
  };
}