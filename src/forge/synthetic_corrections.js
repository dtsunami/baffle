/**
 * Shared-CoT Minimal Synthetic Corrections Queue (`src/forge/synthetic_corrections.js`).
 *
 * Adapts Moonshiner's `src/synthetic_corrections.py` invariants to `baffle` (`bf_ops` / `da_ops`):
 *   1. Eligibility Gate (`assessSyntheticCorrectionEligibility`):
 *      - Only never-accepted / failed candidate traces whose `<think>` (`reasoning_content`) is
 *        already clean, non-empty, and tag-bleed-free, and whose only failure is a narrow protocol
 *        or mechanical edit defect (inline `\n` JSON strings, missing `--baffle:end--` / closing fence,
 *        `grep` alternation missing `"regex": true`, DSML/vendor transpilation, or CRLF/whitespace
 *        `replace` context normalization).
 *   2. Exact Reasoning-Freeze & Minimality Gate (`validateSyntheticCorrectionDelta`):
 *      - `reasoning_content` MUST remain byte-for-byte identical (`reasoningUnchanged === true`).
 *      - `changedMessages <= maxChangedMessages` (default `1` on single-turn, `3` on multi-turn)
 *        and `changedFiles <= maxChangedFiles` (default `2`), with bounded edit-distance ratio so
 *        rewritten solutions are rejected outright.
 *      - Repaired turn must pass full `scoreCompletion` (`>= 1.05`, `0` reasons, V8 `tx` sandbox &
 *        protected test-file hashes intact) + `validateDatasetRecord`.
 *   3. Isolated Companion Output + Shared-CoT Surgical `cDPO` (`harvestSyntheticCorrections`):
 *      - Accepted SFT repairs are NEVER mixed into primary `sft_onpolicy_rft.jsonl`; they route strictly
 *        to an isolated companion file (`sft_synthetic_corrections.jsonl`).
 *      - Emits a high-precision `shared-cot-minimal-repair` `cDPO` pair where `chosen` and `rejected`
 *        share the EXACT same `<think>` prefix (`chosenReasoning === rejectedReasoning`), cancelling
 *        DPO log-ratios to `0.0` across reasoning tokens and concentrating 100% of gradient weight
 *        onto the faulty `bf_ops` span with zero CoT-length drift (`FORGE_HANDOFF.md` §3.1 cure!).
 */
import { extractBfOps, scanBlocks, transpileDsmlToBfOps } from '../harness/parser.js';
import { hasUnquotedTagInReasoning, sanitizeReasoningContent, stripResidualThinkTags } from '../harness/loop.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { canonicalizeMultilinePayloads } from './dataset.js';
import { scoreCompletion } from './verifier.js';
import { validateDatasetRecord } from './distill.js';

export const SYNTHETIC_CORRECTION_TAG = 'synthetic-correction';
export const SHARED_COT_DPO_FAILURE_MODE = 'shared-cot-minimal-repair';

const ELIGIBLE_NARROW_DEFECT_PATTERNS = [
  /inline escaped multi-line/i,
  /inline-json-escaping/i,
  /needed parser recovery/i,
  /unterminated bf_ops code fence/i,
  /unclosed-payload/i,
  /parse error:/i,
  /uses regex "\|" alternation without "regex": true/i,
  /replace mismatch:/i,
  /emitted native vendor tool-call/i,
  /native-tool-bleed/i,
];

function extractReasoningSignature(messages = []) {
  return messages
    .filter((m) => m && m.role === 'assistant')
    .map((m) => JSON.stringify(String(m.reasoning_content || '')))
    .join('\n');
}

function countChangedFilesInOps(ops = []) {
  const touched = new Set();
  for (const op of ops) {
    if (!op || typeof op !== 'object') continue;
    if ((op.op === 'write' || op.op === 'replace' || op.op === 'delete') && typeof op.path === 'string') {
      touched.add(op.path.replace(/\\/g, '/'));
    } else if (op.op === 'move') {
      if (op.from) touched.add(String(op.from).replace(/\\/g, '/'));
      if (op.to) touched.add(String(op.to).replace(/\\/g, '/'));
    }
  }
  return touched.size;
}

function computeLineEditRatio(a, b) {
  const aLines = String(a || '').split(/\r?\n/);
  const bLines = String(b || '').split(/\r?\n/);
  const maxLen = Math.max(aLines.length, bLines.length, 1);
  const aSet = new Map();
  for (const ln of aLines) aSet.set(ln, (aSet.get(ln) || 0) + 1);
  let shared = 0;
  for (const ln of bLines) {
    const c = aSet.get(ln) || 0;
    if (c > 0) {
      shared++;
      aSet.set(ln, c - 1);
    }
  }
  return Number((1 - shared / maxLen).toFixed(4));
}

/**
 * Check whether a failed rollout candidate is eligible for a narrow reasoning-frozen synthetic correction.
 */
export function assessSyntheticCorrectionEligibility(task, candidate, evaluated = null) {
  const rawText = String(candidate?.text || '');
  const stripped = stripResidualThinkTags(rawText);
  const reasoning = sanitizeReasoningContent(
    String(candidate?.thinking || evaluated?.thinking || stripped.extractedThink || '').trim(),
  );
  const cleanBody = String(evaluated?.cleanBody || stripped.cleanText || '').trim();

  if (!reasoning || reasoning.length < 32) {
    return { eligible: false, reason: 'missing_or_trivial_reasoning' };
  }
  if (hasUnquotedTagInReasoning(reasoning) || !scanForRawSecrets(reasoning).clean) {
    return { eligible: false, reason: 'contaminated_reasoning' };
  }
  if (!cleanBody || cleanBody.length < 16 || !scanForRawSecrets(cleanBody).clean) {
    return { eligible: false, reason: 'empty_or_secret_body' };
  }

  const reasons = Array.isArray(evaluated?.reasons)
    ? evaluated.reasons
    : evaluated?.reason
      ? [evaluated.reason]
      : [];
  const joinedReasons = reasons.join(' | ');
  const hasNarrowDefect =
    ELIGIBLE_NARROW_DEFECT_PATTERNS.some((re) => re.test(joinedReasons)) ||
    cleanBody.includes('DSML') ||
    (/```(?:bf_ops|da_ops)\b/.test(cleanBody) && !cleanBody.trim().endsWith('```'));

  if (!hasNarrowDefect) {
    return { eligible: false, reason: 'not_narrow_mechanical_defect' };
  }

  return {
    eligible: true,
    reason: 'ok',
    reasoning,
    cleanBody,
    defectSummary: joinedReasons || 'mechanical_protocol_defect',
  };
}

function repairMissingClosers(body, dialect = 'bf_ops') {
  const payNs = dialect === 'da_ops' ? 'davai' : 'baffle';
  const openRe = new RegExp(`^--${payNs}:([A-Za-z0-9_.-]+)--\\s*$`);
  const closeStr = `--${payNs}:end--`;
  const lines = String(body || '').split(/\r?\n/);

  let inFence = false;
  let openPayload = false;
  const out = [];

  for (const ln of lines) {
    if (!inFence && /^```(?:bf_ops|da_ops)\b/.test(ln.trim())) {
      inFence = true;
      out.push(ln);
      continue;
    }
    if (inFence && ln.trim() === '```') {
      if (openPayload) {
        out.push(closeStr);
        openPayload = false;
      }
      inFence = false;
      out.push(ln);
      continue;
    }
    if (inFence) {
      if (openRe.test(ln)) {
        if (openPayload) out.push(closeStr);
        openPayload = true;
      } else if (ln.trim() === closeStr) {
        openPayload = false;
      }
    }
    out.push(ln);
  }

  if (openPayload) out.push(closeStr);
  if (inFence) out.push('```');
  return out.join('\n');
}

function repairGrepRegexFlag(body) {
  return String(body || '').replace(
    /("op"\s*:\s*"grep"\s*,\s*(?:"path"\s*:\s*"[^"]*"\s*,\s*)?"pattern"\s*:\s*"(?:\\.|[^"\\])*\|(?:\\.|[^"\\])*")(?![^}]*"regex"\s*:)/g,
    '$1, "regex": true',
  );
}

function repairReplaceWhitespaceAgainstWorkspace(body, files = {}, dialect = 'bf_ops') {
  if (!files || Object.keys(files).length === 0) return body;
  const ex = extractBfOps(body);
  if (ex.parseError || !Array.isArray(ex.ops) || ex.ops.length === 0) return body;

  let changed = false;
  const tryMatchSpan = (fileText, oldSpan) => {
    if (typeof fileText !== 'string' || typeof oldSpan !== 'string' || !oldSpan) return null;
    if (fileText.includes(oldSpan)) return null; // already matches
    const normFile = fileText.replace(/\r\n/g, '\n');
    const normOld = oldSpan.replace(/\r\n/g, '\n').replace(/^\n+|\n+$/g, '');
    if (normOld && normFile.includes(normOld)) {
      const first = normFile.indexOf(normOld);
      if (normFile.indexOf(normOld, first + 1) === -1) {
        return normOld;
      }
    }
    // Try matching trimmed line-by-line against a unique contiguous window in `normFile`
    const oldLines = normOld.split('\n').map((l) => l.trimEnd());
    const fileLines = normFile.split('\n');
    if (oldLines.length < 1 || oldLines.length > fileLines.length) return null;
    const hits = [];
    for (let i = 0; i <= fileLines.length - oldLines.length; i++) {
      let ok = true;
      for (let j = 0; j < oldLines.length; j++) {
        if (fileLines[i + j].trimEnd() !== oldLines[j] && fileLines[i + j].trim() !== oldLines[j].trim()) {
          ok = false;
          break;
        }
      }
      if (ok) hits.push(fileLines.slice(i, i + oldLines.length).join('\n'));
    }
    return hits.length === 1 ? hits[0] : null;
  };

  const payNs = dialect === 'da_ops' ? 'davai' : 'baffle';
  const fenceTag = dialect === 'da_ops' ? 'da_ops' : 'bf_ops';
  const payloads = [];
  let pIdx = 1;
  const toPayloadIfMultiline = (val) => {
    if (typeof val !== 'string' || !val.includes('\n')) return val;
    const id = `p${pIdx++}`;
    payloads.push({ id, body: val });
    return `@${id}`;
  };

  const nextOps = ex.ops.map((op) => {
    if (op?.op !== 'replace' || typeof op.path !== 'string' || !(op.path in files)) {
      const copy = { ...op };
      for (const k of ['text', 'old', 'new', 'code']) {
        if (typeof copy[k] === 'string') copy[k] = toPayloadIfMultiline(copy[k]);
      }
      return copy;
    }
    const fText = files[op.path];
    const copy = { ...op };
    if (typeof copy.old === 'string') {
      const fixed = tryMatchSpan(fText, copy.old);
      if (fixed) {
        copy.old = fixed;
        changed = true;
      }
      copy.old = toPayloadIfMultiline(copy.old);
    }
    if (typeof copy.new === 'string') {
      copy.new = toPayloadIfMultiline(copy.new);
    }
    if (Array.isArray(copy.edits)) {
      copy.edits = copy.edits.map((h) => {
        const hc = { ...h };
        if (typeof hc.old === 'string') {
          const fixed = tryMatchSpan(fText, hc.old);
          if (fixed) {
            hc.old = fixed;
            changed = true;
          }
          hc.old = toPayloadIfMultiline(hc.old);
        }
        if (typeof hc.new === 'string') hc.new = toPayloadIfMultiline(hc.new);
        return hc;
      });
    }
    return copy;
  });

  if (!changed) return body;
  const prose = String(ex.prose || '').trim();
  const blockLines = [
    `\`\`\`${fenceTag}`,
    JSON.stringify({ ops: nextOps }, null, 2),
    ...payloads.flatMap((p) => [`--${payNs}:${p.id}--`, p.body.replace(/\n$/, ''), `--${payNs}:end--`]),
    '```',
  ];
  return prose ? `${prose}\n\n${blockLines.join('\n')}` : blockLines.join('\n');
}

/**
 * Compute Moonshiner-style structural delta between `sourceMessages` and `correctedMessages`.
 */
export function computeCorrectionDelta(sourceMessages = [], correctedMessages = []) {
  const reasoningUnchanged =
    extractReasoningSignature(sourceMessages) === extractReasoningSignature(correctedMessages);

  const maxLen = Math.max(sourceMessages.length, correctedMessages.length);
  let changedMessages = 0;
  let maxBodyEditRatio = 0;
  let changedFiles = 0;

  for (let i = 0; i < maxLen; i++) {
    const s = sourceMessages[i];
    const c = correctedMessages[i];
    if (!s || !c || s.role !== c.role || s.content !== c.content || s.reasoning_content !== c.reasoning_content) {
      changedMessages++;
      if (s?.role === 'assistant' && c?.role === 'assistant') {
        maxBodyEditRatio = Math.max(maxBodyEditRatio, computeLineEditRatio(s.content, c.content));
        const ex = extractBfOps(c.content || '');
        if (!ex.parseError && Array.isArray(ex.ops)) {
          changedFiles = Math.max(changedFiles, countChangedFilesInOps(ex.ops));
        }
      }
    }
  }

  return {
    reasoningUnchanged,
    changedMessages,
    changedFiles,
    maxBodyEditRatio,
    sourceMessages: sourceMessages.length,
    correctedMessages: correctedMessages.length,
  };
}

/**
 * Validate that a candidate synthetic correction strictly preserves `reasoning_content` and makes
 * only a minimal surgical edit (`synthetic_corrections.py:validate_correction_delta`).
 */
export function validateSyntheticCorrectionDelta(
  delta,
  { maxChangedMessages = 3, maxChangedFiles = 2, maxBodyEditRatio = 0.85 } = {},
) {
  if (!delta || !delta.reasoningUnchanged) {
    return { ok: false, reason: 'assistant_reasoning_changed' };
  }
  if (delta.changedMessages < 1) {
    return { ok: false, reason: 'no_correction_applied' };
  }
  if (delta.changedMessages > maxChangedMessages) {
    return { ok: false, reason: 'trace_correction_not_minimal_messages' };
  }
  if (delta.changedFiles > maxChangedFiles) {
    return { ok: false, reason: 'workspace_correction_not_minimal_files' };
  }
  if (delta.maxBodyEditRatio > maxBodyEditRatio) {
    return { ok: false, reason: 'assistant_body_rewritten_beyond_minimal_threshold' };
  }
  return { ok: true, reason: 'ok' };
}

/**
 * Build a minimal-repair prompt for an optional external repair model (`max_attempts <= 2`),
 * instructing it to output ONLY the corrected visible assistant turn while freezing `<think>`.
 */
export function buildSyntheticCorrectionPrompt(task, failedBody, frozenReasoning, failureReasons = []) {
  return [
    'You are performing a narrow synthetic correction on a failed `bf_ops`/`da_ops` assistant turn.',
    'The assistant reasoning is already correct and FROZEN — do NOT output `<think>` tags or rewrite the plan.',
    'Make ONLY the smallest mechanical protocol/edit repair needed to resolve the verifier error below.',
    `VERIFIER FAILURE: ${(failureReasons || []).join('; ') || 'protocol violation'}`,
    `FROZEN REASONING (read-only context):\n${frozenReasoning}`,
    `FAILED ASSISTANT TURN:\n${failedBody}`,
    'Return ONLY the minimally repaired assistant turn text.',
  ].join('\n\n');
}

/**
 * Attempt a zero-GPU deterministic minimal repair on an eligible failed candidate while keeping
 * `reasoning_content` byte-for-byte frozen, then verify against `scoreCompletion` + delta bounds.
 */
export function attemptMinimalSyntheticCorrection(task, candidate, evaluated = null, opts = {}) {
  const elig = assessSyntheticCorrectionEligibility(task, candidate, evaluated);
  if (!elig.eligible) {
    return { repaired: false, reason: elig.reason };
  }

  const dialect = task.dialect === 'da_ops' ? 'da_ops' : 'bf_ops';
  let cur = elig.cleanBody;
  const appliedRepairs = [];

  // 1. DSML transpilation if unrequested DSML tags slipped through
  if (cur.includes('DSML')) {
    const dsml = transpileDsmlToBfOps(cur, { dialect });
    if (dsml.transpiled && dsml.text !== cur) {
      cur = dsml.text;
      appliedRepairs.push('transpile_dsml');
    }
  }

  // 2. Repair unclosed `--baffle:end--` / `--davai:end--` or missing closing ``` fence
  const closed = repairMissingClosers(cur, dialect);
  if (closed !== cur) {
    cur = closed;
    appliedRepairs.push('close_unterminated_fence_or_payload');
  }

  // 3. Inject missing `"regex": true` on `grep` pipe alternation
  const grepFixed = repairGrepRegexFlag(cur);
  if (grepFixed !== cur) {
    cur = grepFixed;
    appliedRepairs.push('inject_grep_regex_flag');
  }

  // 4. Lift inline `\n` JSON strings (`minNewlines: 1` for RFT strictness) into `@p1`..`@pN` payload blocks
  const lifted = canonicalizeMultilinePayloads(cur, { dialect, minNewlines: 1 });
  if (lifted && lifted !== cur) {
    cur = lifted;
    appliedRepairs.push('lift_inline_multiline_payloads');
  }

  // 5. Normalize `replace` whitespace/CRLF spans against `task.files`
  const wsFixed = repairReplaceWhitespaceAgainstWorkspace(cur, task.files, dialect);
  if (wsFixed !== cur) {
    cur = wsFixed;
    appliedRepairs.push('align_replace_span_whitespace');
  }

  // Optional caller-supplied external minimal repair text (still subject to frozen-CoT + delta + verifier gates!)
  if (cur === elig.cleanBody && typeof opts.externalRepairedBody === 'string' && opts.externalRepairedBody.trim()) {
    const extStripped = stripResidualThinkTags(opts.externalRepairedBody).cleanText.trim();
    if (extStripped && extStripped !== elig.cleanBody) {
      cur = extStripped;
      appliedRepairs.push('external_minimal_repair');
    }
  }

  if (cur === elig.cleanBody) {
    return { repaired: false, reason: 'no_deterministic_repair_applicable' };
  }

  // Re-verify repaired body against full workspace truth (`scoreCompletion`)
  const scored = scoreCompletion(cur, {
    files: task.files,
    priorMessages: task.messages,
    alreadyReadPaths: task.alreadyReadPaths,
    compactedStubPaths: task.compactedStubPaths,
    maxUnslicedReads: task.maxUnslicedReads,
    maxReadBytes: task.maxReadBytes,
    maxTxReturnChars: task.maxTxReturnChars,
    expectedSentinels: task.expectedSentinels,
    requireOps: task.requireOps,
    requireTx: task.requireTx,
    requireNextSteps: task.requireNextSteps,
    forbidFileMutations: task.forbidFileMutations,
    forbidOps: task.forbidOps,
    codeMode: task.codeMode,
    platform: task.platform,
    mustContain: task.mustContain,
    mustNotContain: task.mustNotContain,
    minReplaceHunks: task.minReplaceHunks,
    verifyPostState: task.verifyPostState,
  });

  // Also ensure zero 2-line inline `\n` strings remain on `write`/`replace`
  const opBlk = scanBlocks(cur).blocks.find((b) => b.kind === 'bf_ops');
  if (!scored.validProtocol || scored.cotLeak || scored.reward < 1.05 || scored.reasons.length > 0 || !opBlk) {
    return {
      repaired: false,
      reason: `post_repair_verifier_rejected:${scored.reasons[0] || scored.reward}`,
    };
  }

  const sourceMessages = [
    ...task.messages,
    { role: 'assistant', content: elig.cleanBody, reasoning_content: elig.reasoning },
  ];
  const correctedMessages = [
    ...task.messages,
    { role: 'assistant', content: cur, reasoning_content: elig.reasoning },
  ];

  const delta = computeCorrectionDelta(sourceMessages, correctedMessages);
  const deltaCheck = validateSyntheticCorrectionDelta(delta, {
    maxChangedMessages: opts.maxChangedMessages ?? 1,
    maxChangedFiles: opts.maxChangedFiles ?? 2,
    maxBodyEditRatio: opts.maxBodyEditRatio ?? 0.9,
  });
  if (!deltaCheck.ok) {
    return { repaired: false, reason: deltaCheck.reason, delta };
  }

  const outTags = [
    ...new Set([
      ...(task.tags || []),
      'sovereign',
      'has-cot',
      SYNTHETIC_CORRECTION_TAG,
      ...appliedRepairs.map((r) => `repair:${r}`),
    ]),
  ];

  const companionSftRow = {
    source: `synthetic_correction:${task.id}`,
    harness: task.harness || (dialect === 'da_ops' ? 'davai' : 'baffle'),
    dialect,
    tags: outTags,
    chat_template_kwargs: task.chat_template_kwargs,
    synthetic_correction: {
      delta,
      appliedRepairs,
      originalDefect: elig.defectSummary,
    },
    messages: correctedMessages,
  };

  const sharedCotDpoPair = {
    source: `synthetic_correction:${task.id}`,
    harness: companionSftRow.harness,
    tags: outTags,
    chat_template_kwargs: task.chat_template_kwargs,
    failureMode: SHARED_COT_DPO_FAILURE_MODE,
    weight: 1.0,
    prompt: task.messages,
    chosen: cur,
    chosenReasoning: elig.reasoning,
    rejected: elig.cleanBody,
    rejectedReasoning: elig.reasoning,
  };

  const sftValid = validateDatasetRecord(companionSftRow, { kind: 'sft' });
  const dpoValid = validateDatasetRecord(sharedCotDpoPair, { kind: 'dpo' });
  if (!sftValid.ok || !dpoValid.ok) {
    return {
      repaired: false,
      reason: `dataset_record_validation_failed:${[...sftValid.issues, ...dpoValid.issues][0] || 'invalid'}`,
    };
  }

  return {
    repaired: true,
    reason: 'ok',
    appliedRepairs,
    delta,
    companionSftRow,
    sharedCotDpoPair,
  };
}

/**
 * Process up to `maxFailuresPerTask` (default `3`, matching Moonshiner) failed candidates on a
 * never-accepted task and emit at most ONE companion SFT trajectory + ONE shared-CoT `cDPO` pair.
 */
export function harvestSyntheticCorrectionForTask(task, candidates = [], evaluatedList = [], opts = {}) {
  const maxExamine = Math.max(1, Math.min(3, Number(opts.maxFailuresPerTask || 3)));
  const candidatesSlice = candidates.slice(-maxExamine).reverse();
  const evalSlice = evaluatedList.slice(-maxExamine).reverse();

  let bestAttempt = null;
  for (let i = 0; i < candidatesSlice.length; i++) {
    const res = attemptMinimalSyntheticCorrection(task, candidatesSlice[i], evalSlice[i] || null, opts);
    if (res.repaired) {
      if (
        !bestAttempt ||
        res.delta.maxBodyEditRatio < bestAttempt.delta.maxBodyEditRatio
      ) {
        bestAttempt = res;
      }
    }
  }

  return bestAttempt || { repaired: false, reason: 'no_eligible_failure_repaired' };
}