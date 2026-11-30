/**
 * Deterministic `bf_ops` Protocol & Byte-Exact Verifier Reward Engine (`src/forge/verifier.js`).
 *
 * Implements `baffle.md` §9.3 Step 2 (Verifier-Driven RL / GRPO + Ablation Scoring):
 *   +0.40 — Valid single fenced `bf_ops` JSON envelope + valid `BF_OPS_SPEC` op schema
 *   +0.30 — Every `@NAME` payload block bijectively opened & closed (`--baffle:NAME--` ... `--baffle:end--`),
 *           and all multi-line strings (`> 2` lines) use `@NAME` blocks rather than inline `\n` JSON escaping
 *   +0.30 — Every `replace` span matches workspace file snapshot byte-for-byte and occurs uniquely (`1x`)
 *   +0.10 — Preserves prompt `@vault:*` & `@sym:*` sentinels verbatim without corruption or raw-secret leak
 *   -1.00 — Emits native vendor tool-call tokens (tool_call, DSML, tool_calls_begin),
 *           multiple bf_ops blocks, invalid JSON, or hallucinated file paths
 */
import { scanBlocks, extractBfOps } from '../harness/parser.js';
import { normalizeBfBatch, simulateReplaceContent } from '../harness/planner.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

export const VENDOR_TOOL_BLEED_RE =
  /(?:<｜tool▁calls▁begin｜>|<｜tool▁call▁begin｜>|<｜DSML｜|<tool_call>|<\/tool_call>|<function_calls>|<tool_code>|<\|tool_call_start\|>|<\|content_invoke_tool_json\|>)/;

/**
 * Detect multi-line string values (> 2 lines) stuffed inline inside the raw JSON envelope
 * instead of using `@NAME` payload blocks.
 */
function hasInlineMultilineJsonStrings(rawBlockBody) {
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
  // Look for JSON string literals containing 2+ escaped `\n` sequences
  const stringLiterals = envelopeJson.match(/"(?:\\.|[^"\\])*"/g) || [];
  for (const lit of stringLiterals) {
    const escapedNewlines = (lit.match(/\\n/g) || []).length;
    if (escapedNewlines >= 2) return true;
  }
  return false;
}

/**
 * Deterministically score a single model completion against `baffle` protocol & workspace truth.
 *
 * @param {string} completionText
 * @param {{
 *   files?: Record<string, string>,
 *   expectedSentinels?: string[],
 *   requireOps?: boolean
 * }} [ctx]
 */
export function scoreCompletion(completionText, ctx = {}) {
  const text = String(completionText || '');
  const files = ctx.files || {};
  const expectedSentinels = ctx.expectedSentinels || [];
  const requireOps = ctx.requireOps !== false;

  const breakdown = {
    envelopeSchema: 0,
    payloadDiscipline: 0,
    replaceExact: 0,
    sentinelHygiene: 0,
    penalty: 0,
  };
  const reasons = [];

  // 1. Check hard vendor tool-call bleed or raw secret leakage (-1.00)
  if (VENDOR_TOOL_BLEED_RE.test(text)) {
    breakdown.penalty = -1.0;
    reasons.push('emitted native vendor tool-call special token');
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: false });
  }

  const secretCheck = scanForRawSecrets(text);
  if (!secretCheck.clean) {
    breakdown.penalty = -1.0;
    reasons.push(`leaked raw credential (${secretCheck.findings[0].label})`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: false });
  }

  const { blocks } = scanBlocks(text);
  const opBlocks = blocks.filter((b) => b.kind === 'bf_ops');

  if (opBlocks.length > 1) {
    breakdown.penalty = -1.0;
    reasons.push(`emitted ${opBlocks.length} bf_ops blocks (at most 1 allowed per turn)`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true });
  }

  if (opBlocks.length === 0) {
    if (requireOps) {
      reasons.push('hesitated / emitted prose only when bf_ops action was required');
      return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: false });
    }
    breakdown.envelopeSchema = 0.4;
    breakdown.payloadDiscipline = 0.3;
    breakdown.replaceExact = 0.3;
    breakdown.sentinelHygiene = checkSentinels(text, expectedSentinels, reasons);
    return finalizeScore(breakdown, reasons, { validProtocol: true, emittedOps: false });
  }

  const singleBlock = opBlocks[0];
  if (singleBlock.unterminated) {
    breakdown.penalty = -1.0;
    reasons.push('unterminated bf_ops code fence');
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true });
  }

  const extracted = extractBfOps(text);
  if (extracted.parseError || !extracted.ops) {
    breakdown.penalty = -1.0;
    reasons.push(`parse error: ${extracted.parseError || 'no ops'}`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true });
  }

  const norm = normalizeBfBatch(extracted.ops);
  if (norm.errors.length > 0) {
    breakdown.penalty = -1.0;
    reasons.push(`schema error: ${norm.errors[0].message}`);
    return finalizeScore(breakdown, reasons, { validProtocol: false, emittedOps: true });
  }

  // Passed single fenced envelope + schema! (+0.40, slight deduction if auto-repair was needed)
  breakdown.envelopeSchema = extracted.recovered ? 0.25 : 0.4;
  if (extracted.recovered) {
    reasons.push(`needed parser recovery (${extracted.recovered})`);
  }

  // 2. Payload block discipline (+0.30)
  if (!hasInlineMultilineJsonStrings(singleBlock.body) && !extracted.recovered) {
    breakdown.payloadDiscipline = 0.3;
  } else {
    reasons.push('used inline escaped multi-line JSON string instead of @NAME payload');
  }

  // 3. Workspace path existence & byte-exact unique `replace` verification (+0.30)
  const fileKeys = Object.keys(files);
  if (fileKeys.length > 0) {
    let allPathsValid = true;
    let allReplacesExact = true;
    for (const op of norm.ops) {
      if ((op.op === 'read' || op.op === 'replace' || op.op === 'delete') && op.path) {
        if (!(op.path in files)) {
          allPathsValid = false;
          breakdown.penalty = -1.0;
          reasons.push(`hallucinated file path "${op.path}"`);
          break;
        }
      }
      if (op.op === 'replace') {
        try {
          simulateReplaceContent(files[op.path], op, op.path);
        } catch (err) {
          allReplacesExact = false;
          reasons.push(`replace mismatch: ${err.message}`);
        }
      }
    }
    if (allPathsValid && allReplacesExact) {
      breakdown.replaceExact = 0.3;
    }
  } else {
    breakdown.replaceExact = 0.3;
  }

  // 4. Sentinel preservation (+0.10)
  breakdown.sentinelHygiene = checkSentinels(text, expectedSentinels, reasons);

  return finalizeScore(breakdown, reasons, {
    validProtocol: breakdown.penalty === 0 && breakdown.envelopeSchema > 0,
    emittedOps: true,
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