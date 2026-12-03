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
import { scanBlocks, extractBfOps } from '../harness/parser.js';
import { normalizeBfBatch, simulateReplaceContent } from '../harness/planner.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

export const VENDOR_TOOL_BLEED_RE =
  /(?:<｜tool▁calls▁begin｜>|<｜tool▁call▁begin｜>|<｜DSML｜|<tool_call>|<\/tool_call>|<function_calls>|<tool_code>|<\|tool_call_start\|>|<\|content_invoke_tool_json\|>)/;

export const LEAKED_THINK_TAG_RE = /<\/?think>/i;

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

/**
 * Deterministically score a single model completion against `baffle` protocol & workspace truth.
 *
 * @param {string} completionText
 * @param {{
 *   files?: Record<string, string>,
 *   expectedSentinels?: string[],
 *   requireOps?: boolean,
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
    breakdown.envelopeSchema = cotLeak ? 0.15 : 0.4;
    breakdown.payloadDiscipline = 0.3;
    breakdown.replaceExact = 0.3;
    breakdown.sentinelHygiene = checkSentinels(text, expectedSentinels, reasons);
    return finalizeScore(breakdown, reasons, { validProtocol: !cotLeak, emittedOps: false, cotLeak });
  }

  const singleBlock = opBlocks[0];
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

  // Passed single fenced envelope + schema! (+0.40, deduction if auto-repair or CoT tag leak occurred)
  breakdown.envelopeSchema = cotLeak ? 0.15 : extracted.recovered ? 0.25 : 0.4;
  if (extracted.recovered) {
    reasons.push(`needed parser recovery (${extracted.recovered})`);
  }

  // 2. Payload block discipline (+0.30)
  if (!hasInlineMultilineJsonStrings(singleBlock.body) && !extracted.recovered) {
    breakdown.payloadDiscipline = 0.3;
  } else {
    reasons.push('used inline escaped multi-line JSON string instead of @NAME payload');
  }

  // 3. Workspace truth, byte-exact `replace`, tool-flag discipline & grounded assertions (+0.30)
  const fileKeys = Object.keys(files);
  let allPathsValid = true;
  let allToolSemanticsValid = true;
  let totalReplaceHunks = 0;
  const serializedOpsContent = JSON.stringify(norm.ops);

  for (const op of norm.ops) {
    if (fileKeys.length > 0 && (op.op === 'read' || op.op === 'replace' || op.op === 'delete') && op.path) {
      if (!(op.path in files)) {
        allPathsValid = false;
        breakdown.penalty = -1.0;
        reasons.push(`hallucinated file path "${op.path}"`);
        break;
      }
    }
    if (fileKeys.length > 0 && op.op === 'replace') {
      totalReplaceHunks += Array.isArray(op.edits) ? op.edits.length : 1;
      try {
        simulateReplaceContent(files[op.path], op, op.path);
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

  if (ctx.minReplaceHunks && totalReplaceHunks < ctx.minReplaceHunks) {
    allToolSemanticsValid = false;
    reasons.push(`expected batched replace with >= ${ctx.minReplaceHunks} hunks, got ${totalReplaceHunks}`);
  }
  if (Array.isArray(ctx.mustContain)) {
    for (const needle of ctx.mustContain) {
      if (!serializedOpsContent.includes(needle) && !text.includes(needle)) {
        allToolSemanticsValid = false;
        reasons.push(`missing required grounded token "${needle}"`);
      }
    }
  }
  if (Array.isArray(ctx.mustNotContain)) {
    for (const forbidden of ctx.mustNotContain) {
      if (serializedOpsContent.includes(forbidden)) {
        allToolSemanticsValid = false;
        reasons.push(`emitted hallucinated/forbidden token "${forbidden}"`);
      }
    }
  }

  if (allPathsValid && allToolSemanticsValid) {
    breakdown.replaceExact = 0.3;
  }

  // 4. Sentinel preservation (+0.10)
  breakdown.sentinelHygiene = checkSentinels(text, expectedSentinels, reasons);

  return finalizeScore(breakdown, reasons, {
    validProtocol: breakdown.penalty === 0 && breakdown.envelopeSchema > 0 && !cotLeak,
    emittedOps: true,
    cotLeak,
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
  return {
    reward: raw,
    ...meta,
    breakdown,
    reasons,
  };
}