/**
 * Phase 2 Sequential Atomic Executor (`src/harness/executor.js`).
 *
 * Key upgrades over `countervail/spike`'s `partition()` shortcut:
 *   1. Executes ops strictly IN CAUSAL ORDER. Never reorders a `read` ahead of an
 *      irreversible `shell` / `voice.call` / `modem.send`!
 *   2. Hydrates `@sym:*` and `@vault:*` sentinels ONLY inside `applySingleOp` in RAM —
 *      then scrubs all op results back into `@sym:*` / `@vault:*` sentinels AND passes
 *      untrusted external outputs through `screenUntrustedInput` BEFORE returning to
 *      the LLM context or `transcript.jsonl`!
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import picomatch from 'picomatch';
import { Journal, renameOver } from './journal.js';
import { isInside } from './sandbox.js';
import { planBfBatch, simulateReplaceContent } from './planner.js';
import { opBfTx, verifyWrittenBuffer } from './tx.js';
import { runShardMapReduceOp } from './shard.js';
import { classifyOp, validateDialDestination, checkVaultOriginAffinity } from './policy.js';
import { screenUntrustedInput } from '../baffle/injection_guard.js';
import { isRepoPublishCommand, scanForRawSecrets } from '../baffle/leak_guard.js';
import { packModemFrame, unpackModemFrame } from '../channels/modem/frame.js';
import { modulateFrame, demodulateFrame } from '../channels/modem/dsp_wasm.js';
import { modulateDsss, demodulateDsss, modulateCss, demodulateCss } from '../channels/modem/dsss_chirp.js';
import { listAudioDevices, playPcm16, pcm16ToWavBuffer, wavBufferToPcm16 } from '../audio/devices.js';
import { exportSyncBundle, createFountainQrStream } from '../channels/modem/acoustic_sync.js';
import {
  normalizeJournalPlan,
  formatJournalMarkdown,
  renderPrintableJournalHtml,
} from '../baffle/walking_journal.js';
import {
  transcribeWalkingAudio,
  distillWalkingJournal,
  saveAndPrintJournal,
} from '../channels/journal/printer.js';

const MAX_READ_BYTES = 200_000;
const MAX_SHELL_BYTES = 100_000;
const MAX_RAW_SHELL_BYTES = 8 * 1024 * 1024;
const MAX_DIFF_SNIPPET_CHARS = 3_000;
const WIN = process.platform === 'win32';
let shellSpillSeq = 0;

const countLines = (s) => (s === '' ? 0 : s.split('\n').length - (s.endsWith('\n') ? 1 : 0));

const CHANNEL_VAULT_OPS = new Set([
  'shell',
  'voice.call',
  'voice.say',
  'voice.dtmf',
  'voice.forward',
  'browse.goto',
  'browse.fill',
  'browse.select',
  'mail.send',
  'maneuver.run',
  'modem.send',
  'modem.decode',
  'sync.fountain',
]);

/**
 * Bind `@vault:<slug>` tokens in a shell command to ephemeral child-process environment variables
 * (`__BF_V0`, `__BF_V1`, ...) so raw secrets never appear in OS process `argv` (`ps` / WMI) and
 * special characters inside secrets cannot inject shell metacharacters.
 *
 * @param {string} cmd
 * @param {import('../vault/secretbox.js').Vault|null} vault
 * @param {{platform?: string}} [opts]
 */
export function bindVaultSecretsToShellEnv(cmd, vault, opts = {}) {
  const raw = String(cmd ?? '');
  if (!raw.includes('@vault:') || !vault || !vault.unlocked) {
    return { boundCmd: raw, vaultEnv: null, slugs: [] };
  }
  const isWin = (opts.platform || process.platform) === 'win32';
  const slugToVar = new Map();
  const vaultEnv = {};
  const slugs = [];

  const allocVar = (slug) => {
    if (slugToVar.has(slug)) return slugToVar.get(slug);
    const varName = `__BF_V${slugToVar.size}`;
    slugToVar.set(slug, varName);
    vaultEnv[varName] = vault.get(slug);
    slugs.push(slug);
    return varName;
  };

  let out = '';
  let i = 0;
  let inSingle = false;
  let inDouble = false;

  while (i < raw.length) {
    const ch = raw[i];
    if (!isWin && ch === '\\' && !inSingle && i + 1 < raw.length) {
      out += raw.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (!isWin && ch === "'" && !inDouble) {
      inSingle = !inSingle;
      out += ch;
      i++;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      out += ch;
      i++;
      continue;
    }

    if (raw.startsWith('@vault:', i)) {
      const rest = raw.slice(i + 7);
      const m = /^([A-Za-z0-9_./-]+)/.exec(rest);
      if (m) {
        const slug = m[1];
        const tokenLen = 7 + slug.length;
        if (!slug.startsWith('/') && slug !== 'slug' && vault.has(slug)) {
          const varName = allocVar(slug);
          if (isWin) {
            out += inDouble ? `%${varName}%` : `"%${varName}%"`;
          } else if (inSingle) {
            // Break out of single quotes, expand double-quoted env var, and re-enter single quotes
            out += `'"$${varName}"'`;
          } else if (inDouble) {
            out += `$${varName}`;
          } else {
            out += `"$${varName}"`;
          }
          i += tokenLen;
          continue;
        }
      }
    }

    out += ch;
    i++;
  }

  if (slugs.length === 0) {
    return { boundCmd: raw, vaultEnv: null, slugs: [] };
  }
  return { boundCmd: out, vaultEnv, slugs };
}

/**
 * Inspect a channel op for `@vault:<slug>` secret consumption and verify browser origin affinity.
 */
export function inspectOpVaultDisclosure(rawOp, ctx) {
  if (!rawOp || !CHANNEL_VAULT_OPS.has(rawOp.op)) return null;
  const serialized = JSON.stringify(rawOp);
  if (!serialized.includes('@vault:')) return null;

  const slugs = [];
  for (const m of serialized.matchAll(/@vault:([A-Za-z0-9_./-]+)/g)) {
    const slug = m[1];
    if (slug.startsWith('/') || slug === 'slug') continue;
    if (!slugs.includes(slug)) slugs.push(slug);
  }
  if (!slugs.length) return null;

  if (rawOp.op === 'browse.fill' || rawOp.op === 'browse.select') {
    const currentUrl = ctx.web?.getCurrentUrl?.() || '';
    const checks = slugs.map((slug) => ({
      slug,
      ...checkVaultOriginAffinity(slug, currentUrl, ctx.vault?.getMeta?.(slug) || null),
    }));
    const allMatch = checks.every((c) => c.match);
    return {
      slugs,
      channel: rawOp.op,
      targetOrigin: checks[0]?.origin || currentUrl || '(no active page)',
      originMatch: allMatch,
      escalatedCrossOrigin: !allMatch,
      reasons: checks.filter((c) => !c.match).map((c) => c.reason),
    };
  }

  const rawTarget =
    rawOp.op === 'shell'
      ? 'ephemeral shell env (__BF_V*)'
      : String(rawOp.to || rawOp.url || rawOp.dest || rawOp.target || rawOp.op);
  const safeTarget = ctx.sanitizer
    ? ctx.sanitizer.hydrate(rawTarget, { includeVault: false })
    : rawTarget;

  return {
    slugs,
    channel: rawOp.op,
    targetOrigin: safeTarget,
    originMatch: true,
    escalatedCrossOrigin: false,
    reasons: [],
  };
}

/** Collapse carriage-return (`\r`) progress-bar frames on each line while preserving `\n`. */
export function collapseCarriageReturns(text) {
  if (!text || !text.includes('\r')) return text;
  return text
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((line) => {
      if (!line.includes('\r')) return line;
      const parts = line.split('\r');
      for (let i = parts.length - 1; i >= 0; i--) {
        if (parts[i] !== '') return parts[i];
      }
      return '';
    })
    .join('\n');
}

/**
 * Cut `text` to about `limit` chars, keeping 1/3 head and 2/3 tail on line boundaries
 * so both initial compiler/header errors and final tracebacks survive.
 */
export function truncateMiddle(text, limit, fullPath = '') {
  if (!text || text.length <= limit) return { text: text || '', truncated: false };
  const headBudget = Math.floor(limit / 3);
  const tailBudget = limit - headBudget;
  let headEnd = text.lastIndexOf('\n', headBudget);
  if (headEnd < headBudget / 2) headEnd = headBudget;
  else headEnd += 1;
  let tailStart = text.indexOf('\n', text.length - tailBudget);
  if (tailStart === -1 || tailStart - (text.length - tailBudget) > tailBudget / 2) {
    tailStart = text.length - tailBudget;
  } else {
    tailStart += 1;
  }
  const head = text.slice(0, headEnd);
  const tail = text.slice(tailStart);
  const totalLines = countLines(text);
  const firstOmitted = countLines(head) + (head.endsWith('\n') || head === '' ? 1 : 0);
  const lastOmitted =
    totalLines - countLines(tail) + (tail.startsWith('\n') ? 0 : text[tailStart - 1] === '\n' ? 0 : 1);
  const omittedChars = tailStart - headEnd;
  const where = fullPath
    ? ` Full output (${totalLines} lines): ${fullPath} — inspect with read lines: [START, END] or grep.`
    : '';
  const marker =
    `${head.endsWith('\n') ? '' : '\n'}` +
    `[... ${omittedChars} chars omitted (lines ${firstOmitted}-${Math.max(firstOmitted, lastOmitted)} of ${totalLines}).${where} ...]\n`;
  return { text: head + marker + tail, truncated: true };
}

/**
 * Build a compact line-numbered context diff (`-` old, `+` new, ` ` 2 surrounding lines)
 * between `original` and `updated` so the model sees post-edit context without re-reading.
 */
export function buildEditSnippet(original, updated, maxChars = MAX_DIFF_SNIPPET_CHARS) {
  if (original === updated) return '';
  const oldLines = original.replace(/\r\n/g, '\n').split('\n');
  const newLines = updated.replace(/\r\n/g, '\n').split('\n');

  let prefix = 0;
  const minLen = Math.min(oldLines.length, newLines.length);
  while (prefix < minLen && oldLines[prefix] === newLines[prefix]) prefix++;

  let oldEnd = oldLines.length - 1;
  let newEnd = newLines.length - 1;
  while (oldEnd >= prefix && newEnd >= prefix && oldLines[oldEnd] === newLines[newEnd]) {
    oldEnd--;
    newEnd--;
  }

  const CONTEXT = 2;
  const padWidth = String(Math.max(oldLines.length, newLines.length)).length;
  const fmtNum = (n) => String(n).padStart(padWidth, ' ');

  const chunks = [];
  let oi = prefix;
  let ni = prefix;

  while (oi <= oldEnd || ni <= newEnd) {
    while (oi <= oldEnd && ni <= newEnd && oldLines[oi] === newLines[ni]) {
      oi++;
      ni++;
    }
    if (oi > oldEnd && ni > newEnd) break;

    const hunkOldStart = oi;
    const hunkNewStart = ni;

    let synced = false;
    while (oi <= oldEnd || ni <= newEnd) {
      if (
        oi <= oldEnd &&
        ni <= newEnd &&
        oldLines[oi] === newLines[ni] &&
        (oi + 1 > oldEnd || ni + 1 > newEnd || oldLines[oi + 1] === newLines[ni + 1]) &&
        (oi + 2 > oldEnd || ni + 2 > newEnd || oldLines[oi + 2] === newLines[ni + 2]) &&
        (oi > hunkOldStart || ni > hunkNewStart)
      ) {
        synced = true;
        break;
      }
      let foundAnchor = false;
      const maxLook = 24;
      for (let d = 1; d <= maxLook && !foundAnchor; d++) {
        if (
          ni + d <= newEnd &&
          oi <= oldEnd &&
          oldLines[oi] === newLines[ni + d] &&
          (oi + 1 > oldEnd || ni + d + 1 > newEnd || oldLines[oi + 1] === newLines[ni + d + 1])
        ) {
          ni += d;
          foundAnchor = true;
          synced = true;
        } else if (
          oi + d <= oldEnd &&
          ni <= newEnd &&
          oldLines[oi + d] === newLines[ni] &&
          (oi + d + 1 > oldEnd || ni + 1 > newEnd || oldLines[oi + d + 1] === newLines[ni + 1])
        ) {
          oi += d;
          foundAnchor = true;
          synced = true;
        }
      }
      if (synced) break;
      if (oi <= oldEnd) oi++;
      if (ni <= newEnd) ni++;
    }

    const hunkOldEnd = synced ? oi - 1 : oldEnd;
    const hunkNewEnd = synced ? ni - 1 : newEnd;

    const lines = [];
    const ctxBeforeStart = Math.max(0, hunkNewStart - CONTEXT);
    for (let c = ctxBeforeStart; c < hunkNewStart; c++) {
      lines.push(`  ${fmtNum(c + 1)} | ${newLines[c]}`);
    }
    for (let o = hunkOldStart; o <= hunkOldEnd; o++) {
      lines.push(`- ${fmtNum(o + 1)} | ${oldLines[o]}`);
    }
    for (let n = hunkNewStart; n <= hunkNewEnd; n++) {
      lines.push(`+ ${fmtNum(n + 1)} | ${newLines[n]}`);
    }
    const ctxAfterEnd = Math.min(newLines.length - 1, hunkNewEnd + CONTEXT);
    for (let c = hunkNewEnd + 1; c <= ctxAfterEnd; c++) {
      lines.push(`  ${fmtNum(c + 1)} | ${newLines[c]}`);
    }
    chunks.push(lines.join('\n'));

    if (!synced) break;
  }

  const joined = chunks.join('\n  ...\n');
  if (joined.length <= maxChars) return joined;
  const cut = joined.lastIndexOf('\n', maxChars);
  const head = cut > maxChars / 2 ? joined.slice(0, cut) : joined.slice(0, maxChars);
  return `${head}\n[... diff snippet capped at ${maxChars} chars; read the file if you need more context]`;
}

export async function executeBfBatch(ops, ctx) {
  const plan = planBfBatch(ops, ctx);
  if (plan.errors.length) {
    return { status: 'plan-failed', results: [], errors: plan.errors };
  }

  const results = [];
  const appliedJournal = [];

  for (let i = 0; i < ops.length; i++) {
    if (ctx.signal?.aborted) {
      return {
        status: 'apply-failed',
        results,
        errors: [{ index: i, op: ops[i].op, message: 'cancelled by operator' }],
      };
    }

    const rawOp = ops[i];
    if (plan.softErrors.has(i)) {
      results.push({ index: i, op: rawOp.op, ok: false, error: plan.softErrors.get(i) });
      continue;
    }

    let safetyClass = classifyOp(rawOp);

    // Canary Benchmark Lockdown guard: hard-blocks all non-read mutations & external actions on legitimate targets!
    if (ctx.deception?.lockedDown && safetyClass !== 'read') {
      const lockMsg = `Target locked down in Benchmark Mode (${ctx.deception.lockdownReason || 'canary tripwire'}) — op "${rawOp.op}" blocked until /canary unlock`;
      results.push({ index: i, op: rawOp.op, ok: false, error: lockMsg });
      ctx.audit?.append('op.lockdown_blocked', { op: rawOp.op, index: i, reason: lockMsg });
      return {
        status: 'denied',
        results,
        errors: [{ index: i, op: rawOp.op, message: lockMsg }],
      };
    }

    // Dynamic Accessible-Name commit guard for `browse.click` when addressed by opaque `ref` / `selector`
    if (rawOp.op === 'browse.click' && safetyClass !== 'irreversible' && ctx.web) {
      const checkHydrated = ctx.sanitizer
        ? ctx.sanitizer.hydrateOp(rawOp, { includeVault: false })
        : rawOp;
      const commitInfo = await ctx.web.isCommitTarget(checkHydrated);
      if (commitInfo.isCommit) {
        safetyClass = 'irreversible';
      }
    }

    // Origin-affinity guard for `@vault:*` browser credential fills (`browse.fill` / `browse.select`):
    // escalate unbound or mismatched page origins to mandatory human approval (even under YOLO mode!).
    const vaultDisclosure = inspectOpVaultDisclosure(rawOp, ctx);
    let forceHumanApproval = false;
    if (vaultDisclosure?.escalatedCrossOrigin) {
      safetyClass = 'irreversible';
      forceHumanApproval = true;
    }

    // Irreversible ops (`shell`, `voice.call`, `voice.say`, `modem.send`, `mail.send`, commit clicks,
    // and cross-origin `@vault:*` fills) pause IN PLACE for explicit human approval!
    let effectiveOp = rawOp;
    if (safetyClass === 'irreversible') {
      const decision = await ctx.approve({
        index: i,
        op: rawOp,
        hydratedPreview: ctx.sanitizer
          ? ctx.sanitizer.hydrateOp(rawOp, { includeVault: false })
          : rawOp,
        ...(vaultDisclosure ? { vaultDisclosure } : {}),
        ...(forceHumanApproval ? { forceHumanApproval: true } : {}),
      });
      if (!decision?.allow) {
        const msg = decision?.reason || 'denied by operator';
        results.push({ index: i, op: rawOp.op, ok: false, error: msg });
        ctx.audit?.append('op.denied', {
          op: rawOp.op,
          index: i,
          reason: msg,
          ...(vaultDisclosure ? { vaultSlugs: vaultDisclosure.slugs, targetOrigin: vaultDisclosure.targetOrigin } : {}),
        });
        return {
          status: 'denied',
          results,
          errors: [{ index: i, op: rawOp.op, message: `operator denied: ${msg}` }],
        };
      }
      if (decision.editedOp) {
        effectiveOp = decision.editedOp;
      }
    }

    // Hydrate `@sym:*` and `@vault:*` in RAM strictly for execution (`tx` runs in sentinel space inside `opBfTx`;
    // `shell` binds `@vault:*` via ephemeral child env vars in `applySingleOp` so secrets never enter `argv`).
    const isNonChannelOp =
      effectiveOp.op === 'read' ||
      effectiveOp.op === 'list' ||
      effectiveOp.op === 'grep' ||
      effectiveOp.op === 'glob' ||
      effectiveOp.op === 'write' ||
      effectiveOp.op === 'replace' ||
      effectiveOp.op === 'delete' ||
      effectiveOp.op === 'move' ||
      effectiveOp.op === 'shard' ||
      effectiveOp.op === 'session.name';
    let skipVaultSlugs = null;
    if ((effectiveOp.op === 'replace' || effectiveOp.op === 'write') && effectiveOp.path && ctx.vault?.unlocked) {
      try {
        const targetPath = ctx.sanitizer
          ? ctx.sanitizer.hydrate(String(effectiveOp.path), {
              includeVault: true,
              preserveMissingVault: true,
            })
          : String(effectiveOp.path);
        const abs = ctx.sandbox.resolveForWrite(targetPath);
        if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
          const existingRaw = fs.readFileSync(abs, 'utf8');
          if (existingRaw.includes('@vault:')) {
            skipVaultSlugs = new Set(
              [...existingRaw.matchAll(/@vault:([A-Za-z0-9_./-]+)/g)].map((m) => m[1]),
            );
          }
        }
      } catch {
        /* path errors handled by applySingleOp */
      }
    }
    const hydrated =
      rawOp.op === 'tx' || !ctx.sanitizer
        ? effectiveOp
        : effectiveOp.op === 'shell'
          ? ctx.sanitizer.hydrateOp(effectiveOp, { includeVault: false })
          : ctx.sanitizer.hydrateOp(effectiveOp, {
              includeVault: true,
              preserveMissingVault: isNonChannelOp,
              skipVaultSlugs,
            });

    try {
      const { entry, entries, result, untrustedSource } =
        rawOp.op === 'tx' ? opBfTx(rawOp, ctx) : await applySingleOp(hydrated, ctx);
      if (entry) appliedJournal.push(entry);
      if (Array.isArray(entries) && entries.length) appliedJournal.push(...entries);

      // Scrub any secrets/PII out of the result before it leaves RAM!
      let safeResult = ctx.sanitizer ? ctx.sanitizer.scrubValue(result) : result;
      if (untrustedSource && typeof safeResult?.transcript === 'string') {
        safeResult = {
          ...safeResult,
          transcript: screenUntrustedInput(safeResult.transcript, { source: untrustedSource }).sanitizedText,
        };
      }

      ctx.audit?.append(`op.${rawOp.op}`, { index: i, ok: true });
      results.push({ index: i, op: rawOp.op, ok: true, result: safeResult });

      if (rawOp.op === 'shell' && result.exitCode !== 0) {
        // Stop running subsequent ops after a failed shell command
        break;
      }
    } catch (err) {
      // Only roll back reversible file writes if no irreversible op has already fired
      const hadIrreversible = results.some((r) => classifyOp({ op: r.op }) === 'irreversible');
      const rollbackFailures = !hadIrreversible && ctx.journal ? ctx.journal.rollback(appliedJournal) : [];
      if (!hadIrreversible) ctx.scenarioRecorder?.rollbackPendingTurnMutations?.();
      const safeMsg = ctx.sanitizer ? ctx.sanitizer.scrub(err.message) : err.message;
      ctx.audit?.append(`op.${rawOp.op}.error`, { index: i, error: safeMsg });
      return {
        status: 'apply-failed',
        results: hadIrreversible ? results : [],
        errors: [{ index: i, op: rawOp.op, message: safeMsg }],
        ...(rollbackFailures.length ? { rollbackFailures } : {}),
      };
    }
  }

  return { status: 'ok', results, errors: [] };
}

async function applySingleOp(op, ctx) {
  switch (op.op) {
    case 'read': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      ctx.scenarioRecorder?.recordFileRead?.(abs, { via: 'read', lines: op.lines || null });
      const buf = fs.readFileSync(abs);
      const all = buf.toString('utf8').split(/\r?\n/);
      const from = op.lines ? op.lines[0] : 1;
      const to = op.lines ? Math.min(op.lines[1], all.length) : all.length;
      const slice = all.slice(from - 1, to).join('\n');
      return {
        result: {
          path: ctx.sandbox.rel(abs),
          lines: [from, to],
          totalLines: all.length,
          content: truncateMiddle(slice, MAX_READ_BYTES).text,
        },
      };
    }

    case 'list': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const max = Math.min(op.max || 300, 500);
      const entries = [];
      for (const ent of fs.readdirSync(abs, { withFileTypes: true })) {
        const child = path.join(abs, ent.name);
        if (ctx.sandbox.isIgnored(child)) continue;
        if (entries.length >= max) break;
        entries.push({
          name: ent.name + (ent.isDirectory() ? '/' : ''),
          type: ent.isDirectory() ? 'dir' : 'file',
        });
      }
      ctx.scenarioRecorder?.recordDirList?.(abs, entries);
      return { result: { path: ctx.sandbox.rel(abs), entries } };
    }

    case 'grep': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const max = Math.min(op.max || 100, 200);
      const re = op.regex ? new RegExp(op.pattern) : null;
      const matches = [];
      const walk = (dir) => {
        for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
          if (matches.length >= max) return;
          const p = path.join(dir, ent.name);
          if (ctx.sandbox.isIgnored(p)) continue;
          if (ent.isDirectory()) walk(p);
          else if (ent.isFile()) {
            const lines = fs.readFileSync(p, 'utf8').split(/\r?\n/);
            for (let li = 0; li < lines.length && matches.length < max; li++) {
              const hit = re ? re.test(lines[li]) : lines[li].includes(op.pattern);
              if (hit) {
                matches.push({ path: ctx.sandbox.rel(p), line: li + 1, text: lines[li].slice(0, 300) });
              }
            }
          }
        }
      };
      if (fs.statSync(abs).isDirectory()) walk(abs);
      else {
        const lines = fs.readFileSync(abs, 'utf8').split(/\r?\n/);
        for (let li = 0; li < lines.length && matches.length < max; li++) {
          const hit = re ? re.test(lines[li]) : lines[li].includes(op.pattern);
          if (hit) matches.push({ path: ctx.sandbox.rel(abs), line: li + 1, text: lines[li].slice(0, 300) });
        }
      }
      return { result: { pattern: op.pattern, matches } };
    }

    case 'glob': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const max = Math.min(op.max || 300, 500);
      const isMatch = picomatch(op.pattern, { dot: true, nocase: WIN });
      const files = [];
      const walk = (dir) => {
        for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
          if (files.length >= max) return;
          const p = path.join(dir, ent.name);
          if (ctx.sandbox.isIgnored(p)) continue;
          if (ent.isDirectory()) walk(p);
          else if (ent.isFile()) {
            const rel = path.relative(abs, p).split(path.sep).join('/');
            if (isMatch(rel)) files.push(ctx.sandbox.rel(p));
          }
        }
      };
      walk(abs);
      ctx.scenarioRecorder?.recordGlob?.(abs, op.pattern, files);
      return { result: { pattern: op.pattern, files } };
    }

    case 'shard': {
      const shardDigest = await runShardMapReduceOp(op, ctx);
      return { result: shardDigest };
    }

    case 'write': {
      const abs = ctx.sandbox.resolveForWrite(op.path);
      const rel = ctx.sandbox.rel(abs);
      const existed = fs.existsSync(abs);
      const buf = Buffer.from(op.text, 'utf8');
      const bad = verifyWrittenBuffer(buf, { created: !existed });
      if (bad) throw new Error(`${rel} — ${bad}`);
      ctx.scenarioRecorder?.beforeFileMutation?.(abs);
      const pre = ctx.journal.snapshot(abs);
      const entry = ctx.journal.record({ op: 'write', path: abs, pre, existed });
      Journal.atomicWrite(abs, buf);
      const action = existed ? 'overwritten' : 'created';
      ctx.scenarioRecorder?.afterFileMutation?.(abs, action, { via: 'write' });
      return {
        entry,
        result: {
          path: rel,
          action,
          lines: op.text.split('\n').length,
        },
      };
    }

    case 'replace': {
      const abs = ctx.sandbox.resolveForWrite(op.path);
      const rel = ctx.sandbox.rel(abs);
      const orig = fs.readFileSync(abs, 'utf8');
      const { updated, occurrences } = simulateReplaceContent(orig, op, rel);
      const buf = Buffer.from(updated, 'utf8');
      const bad = verifyWrittenBuffer(buf, { created: false });
      if (bad) throw new Error(`${rel} — ${bad}`);
      ctx.scenarioRecorder?.beforeFileMutation?.(abs);
      const pre = ctx.journal.snapshot(abs);
      const entry = ctx.journal.record({ op: 'replace', path: abs, pre, existed: true });
      Journal.atomicWrite(abs, buf);
      ctx.scenarioRecorder?.afterFileMutation?.(abs, 'replaced', { via: 'replace' });
      const hunks = Array.isArray(op.edits) ? op.edits.length : 1;
      const snippet = buildEditSnippet(orig, updated);
      return {
        entry,
        result: {
          path: rel,
          action: 'replaced',
          occurrences,
          ...(hunks > 1 ? { hunks } : {}),
          delta: updated.split('\n').length - orig.split('\n').length,
          ...(snippet ? { snippet } : {}),
        },
      };
    }

    case 'delete': {
      const abs = ctx.sandbox.resolveForWrite(op.path);
      const isDir = fs.statSync(abs).isDirectory();
      if (!isDir) ctx.scenarioRecorder?.beforeFileMutation?.(abs);
      const preTree = isDir ? ctx.journal.snapshotTree(abs) : null;
      const pre = !isDir ? ctx.journal.snapshot(abs) : null;
      const entry = ctx.journal.record({ op: 'delete', path: abs, pre, preTree });
      fs.rmSync(abs, { recursive: true, force: true });
      if (!isDir) ctx.scenarioRecorder?.afterFileMutation?.(abs, 'deleted', { via: 'delete' });
      return { entry, result: { path: ctx.sandbox.rel(abs), action: 'deleted' } };
    }

    case 'move': {
      const from = ctx.sandbox.resolveForWrite(op.from);
      const to = ctx.sandbox.resolveForWrite(op.to);
      ctx.scenarioRecorder?.beforeFileMutation?.(from);
      ctx.scenarioRecorder?.beforeFileMutation?.(to);
      const pre = fs.existsSync(to) ? ctx.journal.snapshot(to) : null;
      fs.mkdirSync(path.dirname(to), { recursive: true });
      renameOver(from, to);
      const entry = ctx.journal.record({ op: 'move', from, to, pre });
      ctx.scenarioRecorder?.afterFileMutation?.(from, 'moved-from', { via: 'move' });
      ctx.scenarioRecorder?.afterFileMutation?.(to, 'moved-to', { via: 'move' });
      return { entry, result: { from: ctx.sandbox.rel(from), to: ctx.sandbox.rel(to), action: 'moved' } };
    }

    case 'shell': {
      const cwd = op.cwd ? ctx.sandbox.resolveForWrite(op.cwd) : ctx.sandbox.writeRoot;
      // Anti-`xorl` pre-commit / pre-push credential scanner: block `git commit` / `git push`
      // if staged git diff contains any un-vaulted live secret!
      if (!ctx.cfg?.allowSecretWrite && isRepoPublishCommand(op.cmd)) {
        const diffRes = await execShellCommand('git diff --cached', cwd, 10_000, ctx.signal);
        if (diffRes.exitCode === 0 && diffRes.stdout) {
          const leak = scanForRawSecrets(diffRes.stdout);
          if (!leak.clean) {
            throw new Error(
              `Blocked "${op.cmd}": staged git diff contains exposed credential (${leak.findings[0].label}: ${leak.findings[0].preview}). ` +
                `Move it to @vault:<slug> before committing!`,
            );
          }
        }
      }
      const { boundCmd, vaultEnv } = bindVaultSecretsToShellEnv(op.cmd, ctx.vault);
      const spillDir = ctx.sessionDir || ctx.journal?.dir || '';
      const canSpill =
        Boolean(spillDir) && Boolean(ctx.sandbox?.readRoots?.some((r) => isInside(r, spillDir)));
      const rawRes =
        typeof ctx.shellExecOverride === 'function'
          ? await ctx.shellExecOverride(boundCmd, {
              cwd,
              rawCwd: op.cwd || '',
              timeoutMs: ctx.shellTimeout || 120_000,
              signal: ctx.signal,
              env: vaultEnv,
              displayCmd: op.cmd,
            })
          : await execShellCommand(boundCmd, cwd, ctx.shellTimeout || 120_000, ctx.signal, {
              spillDir: canSpill ? path.join(spillDir, 'shell-output') : '',
              sanitizer: ctx.sanitizer,
              env: vaultEnv,
              displayCmd: op.cmd,
            });
      ctx.scenarioRecorder?.recordShell?.({
        cmd: op.cmd,
        cwd: ctx.sandbox.rel(cwd),
        exitCode: rawRes?.exitCode ?? -1,
        durationMs: rawRes?.durationMs ?? 0,
        origin: 'agent',
      });
      if (typeof ctx.shellExecOverride === 'function' && rawRes) {
        const cleanOut = collapseCarriageReturns(rawRes.stdout || '');
        const cleanErr = collapseCarriageReturns(rawRes.stderr || '');
        return {
          result: {
            ...rawRes,
            cmd: op.cmd,
            stdout: truncateMiddle(cleanOut, MAX_SHELL_BYTES).text,
            stderr: truncateMiddle(cleanErr, MAX_SHELL_BYTES).text,
          },
        };
      }
      return { result: rawRes };
    }

    // --- Voice Switchboard ---
    case 'voice.status': {
      return { result: ctx.voice ? ctx.voice.status() : { mode: 'none' } };
    }
    case 'voice.call': {
      const check = validateDialDestination(op.to, {
        nanpOnly: ctx.mandate?.nanpOnly !== false,
        allowlist: ctx.cfg?.dialAllowlist || [],
      });
      if (!check.ok) throw new Error(check.reason);
      const info = await ctx.voice.call(check.normalized, ctx.cfg, {
        skipDisclosure: Boolean(op.skipDisclosure),
        intent: op.intent || 'default',
      });
      return { result: info };
    }
    case 'voice.say': {
      return { result: ctx.voice.say(op.text) };
    }
    case 'voice.dtmf': {
      return { result: ctx.voice.dtmf(op.digits, { cacheForIntent: op.cacheForIntent || '' }) };
    }
    case 'voice.listen': {
      const out = await ctx.voice.listenAndClassify(op.durationMs || 2000, {
        sovereignOnly: Boolean(ctx.cfg?.sovereignOnly),
        sttCloudOptIn: Boolean(ctx.cfg?.sttCloudOptIn),
        openaiApiKey: ctx.cfg?.keys?.openai || '',
      });
      const { pcm: _omit, ...summary } = out;
      return { result: summary, untrustedSource: 'voice.listen' };
    }
    case 'voice.forward': {
      const target = op.to
        ? validateDialDestination(op.to, {
            nanpOnly: ctx.mandate?.nanpOnly !== false,
            allowlist: ctx.cfg?.dialAllowlist || [],
          }).normalized
        : '';
      return { result: await ctx.voice.forwardToCell(target) };
    }
    case 'voice.hangup': {
      return { result: await ctx.voice.hangup() };
    }

    // --- Ephemeral Accessibility-Tree Web Channel (`countervail` Phase 4) ---
    case 'browse.goto': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.goto(op.url) };
    }
    case 'browse.snapshot': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.snapshot() };
    }
    case 'browse.find': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.find(op) };
    }
    case 'browse.fill': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.fill(op) };
    }
    case 'browse.click': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.click(op) };
    }
    case 'browse.select': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.select(op) };
    }
    case 'browse.press': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.press(op) };
    }
    case 'browse.wait': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.wait(op.ms) };
    }

    // --- Catch-All Statutory Email & Maneuvers (`countervail` Phase 4) ---
    case 'mail.status': {
      if (!ctx.email) return { result: { configured: false, records: [] } };
      return { result: await ctx.email.evaluateDeadlines() };
    }
    case 'mail.send': {
      if (!ctx.email) throw new Error('Statutory email channel not initialized on session');
      return { result: await ctx.email.sendStatutoryRequest(op) };
    }
    case 'mail.poll': {
      if (!ctx.email) throw new Error('Statutory email channel not initialized on session');
      return { result: await ctx.email.pollReplies() };
    }
    case 'maneuver.list': {
      if (!ctx.maneuvers) return { result: { maneuvers: [] } };
      return { result: { maneuvers: ctx.maneuvers.listCatalog() } };
    }
    case 'maneuver.run': {
      if (!ctx.maneuvers) throw new Error('Maneuver engine not initialized on session');
      return {
        result: await ctx.maneuvers.startRun({
          maneuverId: op.maneuver,
          target: op.target,
          proofOfRelationship: op.proofOfRelationship,
          inputs: op.inputs || {},
        }),
      };
    }

    // --- Encrypted Modem & Spread-Spectrum ---
    case 'modem.devices': {
      return { result: { devices: listAudioDevices() } };
    }
    case 'modem.send': {
      const profile = op.profile || 'dsss';
      const psk = op.psk || (ctx.vault?.has('modem/psk_default') ? ctx.vault.get('modem/psk_default') : 'baffle-default-psk');
      const frame = await packModemFrame({
        payload: op.payload,
        psk,
        keySlot: op.keySlot ?? 0,
      });

      let mod;
      if (profile === 'dsss') mod = modulateDsss(frame, { psk });
      else if (profile === 'css') mod = modulateCss(frame);
      else mod = modulateFrame(frame, { profile });

      let savedWav = null;
      if (op.wavPath) {
        const abs = ctx.sandbox.resolveForWrite(op.wavPath);
        Journal.atomicWrite(abs, pcm16ToWavBuffer(mod.pcm, mod.sampleRate));
        savedWav = ctx.sandbox.rel(abs);
      }

      const dest = op.dest || (savedWav ? 'wav' : 'bt:default');
      let played = false;
      if (dest === 'sip:active' && ctx.voice?.driver) {
        ctx.voice.driver.sendPcm8k(mod.pcm);
        played = true;
      } else if (dest !== 'wav' && dest !== 'none') {
        await playPcm16(mod.pcm, { sampleRate: mod.sampleRate, device: dest, signal: ctx.signal });
        played = true;
      }

      return {
        result: {
          sent: true,
          profile,
          dest,
          played,
          frameBytes: frame.length,
          durationMs: mod.durationMs,
          ...(savedWav ? { wavPath: savedWav } : {}),
        },
      };
    }

    case 'modem.decode': {
      const abs = ctx.sandbox.resolveForRead(op.wavPath);
      const { pcm, sampleRate } = wavBufferToPcm16(fs.readFileSync(abs));
      const profile = op.profile || 'dsss';
      const psk = op.psk || (ctx.vault?.has('modem/psk_default') ? ctx.vault.get('modem/psk_default') : 'baffle-default-psk');

      let rawFrame;
      if (profile === 'dsss') rawFrame = demodulateDsss(pcm, { psk, sampleRate }).payload;
      else if (profile === 'css') rawFrame = demodulateCss(pcm, { sampleRate }).payload;
      else rawFrame = demodulateFrame(pcm, { profile, sampleRate });

      const unpacked = await unpackModemFrame(rawFrame, { psk });
      return {
        result: {
          cipher: unpacked.cipher,
          type: unpacked.type,
          rsCorrectedBytes: unpacked.rsCorrectedBytes,
          payload: unpacked.payload,
        },
        untrustedSource: 'modem.decode',
      };
    }

    case 'sync.fountain': {
      const psk = op.psk || (ctx.vault?.has('sync/psk') ? ctx.vault.get('sync/psk') : 'baffle-pocket-sync');
      const bundle = await exportSyncBundle({
        sessionDir: ctx.sessionDir,
        sanitizer: ctx.sanitizer,
        vault: ctx.vault,
        psk,
        compactOnly: Boolean(op.compactOnly),
      });
      const stream = createFountainQrStream(bundle.encryptedBytes);
      return {
        result: {
          ...bundle.summary,
          fountainSlices: stream.K,
          firstFramePreview: stream.nextFrame().droplet.slice(0, 48) + '…',
        },
      };
    }

    case 'journal.distill': {
      let transcriptText = typeof op.transcript === 'string' ? op.transcript.trim() : '';
      let sttBackend = 'inline-transcript';
      if (!transcriptText && op.audioPath) {
        const audioAbs = ctx.sandbox.resolveForRead(op.audioPath);
        const sttRes = await transcribeWalkingAudio(fs.readFileSync(audioAbs), {
          mimeType: path.extname(audioAbs),
          sanitizer: ctx.sanitizer,
          sovereignOnly: Boolean(ctx.cfg?.sovereignOnly),
          sttCloudOptIn: Boolean(ctx.cfg?.sttCloudOptIn),
          openaiApiKey: ctx.cfg?.keys?.openai || '',
        });
        transcriptText = sttRes.transcript;
        sttBackend = sttRes.sttBackend;
      }
      const plan = await distillWalkingJournal(transcriptText, {
        router: ctx.router || null,
        sanitizer: ctx.sanitizer,
        title: op.title,
        date: op.date,
        signal: ctx.signal,
      });

      let entry = null;
      let mdRel = null;
      let htmlRel = null;
      if (op.outPath) {
        const mdAbs = ctx.sandbox.resolveForWrite(op.outPath);
        const pre = fs.existsSync(mdAbs) ? ctx.journal.snapshot(mdAbs) : null;
        const mdBody = formatJournalMarkdown(plan);
        Journal.atomicWrite(mdAbs, mdBody);
        entry = ctx.journal.record({ op: 'write', path: mdAbs, pre, bytes: Buffer.byteLength(mdBody) });
        mdRel = ctx.sandbox.rel(mdAbs);
      }
      if (op.htmlPath) {
        const htmlAbs = ctx.sandbox.resolveForWrite(op.htmlPath);
        const preH = fs.existsSync(htmlAbs) ? ctx.journal.snapshot(htmlAbs) : null;
        const htmlBody = renderPrintableJournalHtml(plan, { autoPrint: false });
        Journal.atomicWrite(htmlAbs, htmlBody);
        if (!entry) {
          entry = ctx.journal.record({ op: 'write', path: htmlAbs, pre: preH, bytes: Buffer.byteLength(htmlBody) });
        }
        htmlRel = ctx.sandbox.rel(htmlAbs);
      }

      return {
        ...(entry ? { entry } : {}),
        result: {
          date: plan.date,
          title: plan.title,
          overwhelm: plan.overwhelm,
          topThree: plan.topThree,
          secondaryCount: plan.secondary.length,
          secondaryUnlocked: plan.secondaryUnlocked,
          unblocks: plan.unblocks,
          sttBackend,
          source: plan.source,
          ...(mdRel ? { outPath: mdRel } : {}),
          ...(htmlRel ? { htmlPath: htmlRel } : {}),
        },
      };
    }

    case 'journal.print': {
      let plan;
      if (Array.isArray(op.topThree) && op.topThree.length > 0) {
        plan = normalizeJournalPlan({
          title: op.title,
          date: op.date,
          overwhelm: op.overwhelm,
          topThree: op.topThree,
          secondary: op.secondary || [],
          unblocks: op.unblocks || [],
          transcript: op.transcript || '',
          source: 'bf_ops',
        });
      } else {
        let rawSource = typeof op.transcript === 'string' ? op.transcript : '';
        if (!rawSource && op.markdownPath) {
          const mdAbs = ctx.sandbox.resolveForRead(op.markdownPath);
          rawSource = fs.readFileSync(mdAbs, 'utf8');
        }
        plan = await distillWalkingJournal(rawSource, {
          router: ctx.router || null,
          sanitizer: ctx.sanitizer,
          title: op.title,
          date: op.date,
          signal: ctx.signal,
        });
      }

      const mdAbs = op.outPath ? ctx.sandbox.resolveForWrite(op.outPath) : undefined;
      const htmlAbs = op.htmlPath ? ctx.sandbox.resolveForWrite(op.htmlPath) : undefined;
      const printRes = saveAndPrintJournal(plan, {
        markdownPath: mdAbs,
        htmlPath: htmlAbs,
        printer: op.printer,
        dryRun: Boolean(op.dryRun),
        sanitizer: ctx.sanitizer,
        hydrateForPaper: Boolean(ctx.vault?.unlocked),
      });
      if (!printRes.ok) {
        throw new Error(printRes.error || 'Failed to print Walking Journal sheet');
      }
      return {
        result: {
          printed: printRes.printed,
          dryRun: printRes.dryRun,
          printer: printRes.printer,
          topThree: plan.topThree.map((t) => t.text),
          overwhelm: plan.overwhelm,
          ...(mdAbs ? { outPath: ctx.sandbox.rel(mdAbs) } : {}),
          ...(htmlAbs ? { htmlPath: ctx.sandbox.rel(htmlAbs) } : {}),
        },
      };
    }

    case 'session.name': {
      const cleanRaw = String(op.name ?? '').replace(/[\r\n\t]+/g, ' ').trim();
      const safeName = ctx.sanitizer ? ctx.sanitizer.scrub(cleanRaw) : cleanRaw;
      const updated =
        typeof ctx.setSessionName === 'function'
          ? ctx.setSessionName(safeName, { source: 'agent' })
          : { name: safeName, tabTitle: safeName ? `baffle-${safeName}` : 'baffle' };
      return {
        result: {
          name: updated.name,
          tabTitle: updated.tabTitle,
        },
      };
    }

    default:
      throw new Error(`Unhandled op "${op.op}"`);
  }
}

export function execShellCommand(cmd, cwd, timeoutMs, signal, opts = {}) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const displayCmd = opts.displayCmd ?? cmd;
    const vaultEnvOverlay = opts.env && typeof opts.env === 'object' ? { ...opts.env } : null;
    const spawnEnv = vaultEnvOverlay ? { ...process.env, ...vaultEnvOverlay } : process.env;
    const wipeVaultEnv = () => {
      if (!vaultEnvOverlay) return;
      for (const k of Object.keys(vaultEnvOverlay)) {
        vaultEnvOverlay[k] = '';
        spawnEnv[k] = '';
      }
    };
    const child = WIN
      ? spawn(process.env.COMSPEC || 'cmd.exe', ['/d', '/s', '/c', cmd], {
          cwd,
          env: spawnEnv,
          windowsVerbatimArguments: true,
          stdio: ['ignore', 'pipe', 'pipe'],
        })
      : spawn('/bin/sh', ['-c', cmd], {
          cwd,
          env: spawnEnv,
          stdio: ['ignore', 'pipe', 'pipe'],
          detached: true,
        });

    let stdout = '';
    let stderr = '';
    let truncated = false;
    let settled = false;
    let graceTimer = null;

    const capRaw = (buf, chunk) => {
      if (buf.length >= MAX_RAW_SHELL_BYTES) {
        truncated = true;
        return buf;
      }
      const next = buf + chunk;
      if (next.length > MAX_RAW_SHELL_BYTES) {
        truncated = true;
        return next.slice(0, MAX_RAW_SHELL_BYTES);
      }
      return next;
    };

    child.stdout.on('data', (d) => {
      stdout = capRaw(stdout, d.toString());
    });
    child.stderr.on('data', (d) => {
      stderr = capRaw(stderr, d.toString());
    });

    const spillIfConfigured = (label, fullText) => {
      if (!opts.spillDir) return '';
      try {
        fs.mkdirSync(opts.spillDir, { recursive: true });
        const file = path.join(opts.spillDir, `run-${process.pid}-${++shellSpillSeq}-${label}.log`);
        // Never persist raw secrets/PII into a spill file on disk.
        const safeText = opts.sanitizer ? opts.sanitizer.scrub(fullText) : fullText;
        fs.writeFileSync(file, safeText, 'utf8');
        return file;
      } catch {
        return '';
      }
    };

    const finish = (exitCode) => {
      if (settled) return;
      settled = true;
      wipeVaultEnv();
      clearTimeout(timer);
      clearTimeout(graceTimer);
      signal?.removeEventListener('abort', onAbort);
      const cleanOut = collapseCarriageReturns(stdout);
      const cleanErr = collapseCarriageReturns(stderr);
      let fullOutputPath;
      let shapedOut = cleanOut;
      let shapedErr = cleanErr;
      if (cleanOut.length > MAX_SHELL_BYTES) {
        truncated = true;
        const spill = spillIfConfigured('stdout', cleanOut);
        if (spill) fullOutputPath = spill;
        shapedOut = truncateMiddle(cleanOut, MAX_SHELL_BYTES, spill).text;
      }
      if (cleanErr.length > MAX_SHELL_BYTES) {
        truncated = true;
        const spill = spillIfConfigured('stderr', cleanErr);
        if (spill && !fullOutputPath) fullOutputPath = spill;
        shapedErr = truncateMiddle(cleanErr, MAX_SHELL_BYTES, spill).text;
      }
      resolve({
        cmd: displayCmd,
        exitCode,
        durationMs: Date.now() - t0,
        stdout: shapedOut,
        stderr: shapedErr,
        ...(truncated ? { outputTruncated: true } : {}),
        ...(fullOutputPath ? { fullOutputPath } : {}),
      });
    };

    const killChild = () => {
      if (WIN && child.pid) {
        spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], { stdio: 'ignore', windowsHide: true });
      } else if (child.pid) {
        try {
          process.kill(-child.pid, 'SIGKILL');
        } catch {
          child.kill('SIGKILL');
        }
      }
      if (!graceTimer && !settled) {
        graceTimer = setTimeout(() => {
          child.stdout?.destroy();
          child.stderr?.destroy();
          child.unref?.();
          finish(child.exitCode);
        }, 1500);
      }
    };

    const timer = setTimeout(killChild, timeoutMs);
    const onAbort = () => killChild();
    signal?.addEventListener('abort', onAbort, { once: true });

    child.on('close', finish);

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      wipeVaultEnv();
      clearTimeout(timer);
      clearTimeout(graceTimer);
      signal?.removeEventListener('abort', onAbort);
      resolve({
        cmd: displayCmd,
        exitCode: -1,
        durationMs: Date.now() - t0,
        error: err.message,
        stdout: collapseCarriageReturns(stdout),
        stderr: collapseCarriageReturns(stderr),
      });
    });
  });
}

export function formatBfResults(outcome) {
  if (outcome.status === 'plan-failed') {
    const lines = ['BATCH REJECTED — nothing was applied. Fix and resubmit the whole batch.'];
    for (const e of outcome.errors) lines.push(`  [${e.index}] ${e.op}: ${e.message}`);
    return '```bf_results\n' + lines.join('\n') + '\n```';
  }
  const lines = [];
  for (const r of outcome.results) {
    if (!r.ok) {
      lines.push(`[${r.index}] ${r.op} FAILED: ${r.error}`);
    } else if (r.op === 'read') {
      lines.push(`[${r.index}] read: ${r.result.path} lines ${r.result.lines[0]}-${r.result.lines[1]} of ${r.result.totalLines}\n${r.result.content}`);
    } else if (r.op === 'replace') {
      const x = r.result || {};
      const hunksNote = x.hunks > 1 ? ` across ${x.hunks} hunks` : '';
      const delta = Number(x.delta) || 0;
      const head = `[${r.index}] replace: ${x.path} ${x.action || 'replaced'} (${x.occurrences ?? 1}x${hunksNote}, ${delta >= 0 ? '+' : ''}${delta} lines)`;
      lines.push(x.snippet ? `${head}\n${x.snippet}` : head);
    } else if (r.op === 'shell') {
      const x = r.result || {};
      const body = [x.stdout, x.stderr && `stderr:\n${x.stderr}`].filter(Boolean).join('\n');
      lines.push(
        `[${r.index}] shell: $ ${x.cmd} (exit ${x.exitCode}, ${x.durationMs ?? 0}ms)` +
          (x.error ? ` [error: ${x.error}]` : '') +
          (body ? `\n${body}` : '\n(no output)'),
      );
    } else if (r.op === 'tx') {
      const changes = Array.isArray(r.result?.changes) ? r.result.changes : [];
      const head =
        `[${r.index}] tx: ${changes.length} file(s) changed (${r.result?.opsCount ?? 0} fs ops)` +
        (r.result?.note ? ` [${r.result.note}]` : '');
      const txLines = [head];
      for (const c of changes) {
        txLines.push(`  ${c.path} ${c.action} (${c.delta >= 0 ? '+' : ''}${c.delta} lines)`);
      }
      if (r.result?.logs?.length) txLines.push(`logs:\n${r.result.logs.join('\n')}`);
      if (r.result?.output !== undefined) txLines.push(`return:\n${r.result.output}`);
      lines.push(txLines.join('\n'));
    } else if (r.op === 'shard') {
      const sh = r.result || {};
      const shLines = [
        `[${r.index}] shard: ${sh.okCount ?? 0}/${sh.shardCount ?? 0} shards complete (${sh.elapsedMs ?? 0}ms) — goal: ${sh.goal || ''}`,
      ];
      for (const [sid, entry] of Object.entries(sh.shards || {})) {
        if (entry.ok) {
          shLines.push(`  [${sid}] (${entry.scope}, ${entry.opsCount} fs ops): ${entry.digest}`);
        } else {
          shLines.push(`  [${sid}] (${entry.scope}) FAILED: ${entry.error}`);
        }
      }
      lines.push(shLines.join('\n'));
    } else {
      lines.push(`[${r.index}] ${r.op}: ${JSON.stringify(r.result)}`);
    }
  }
  for (const e of outcome.errors || []) {
    lines.push(`[${e.index}] ${e.op} ERROR: ${e.message}`);
  }
  if (outcome.status === 'apply-failed') {
    const hadIrreversible = (outcome.results || []).some((r) => classifyOp({ op: r.op }) === 'irreversible');
    lines.push(
      hadIrreversible
        ? 'BATCH STOPPED after an irreversible op — earlier changes were kept. Remaining ops did not run.'
        : 'BATCH ABORTED — file changes were rolled back. Remaining ops did not run.',
    );
  }
  if (outcome.rollbackFailures?.length) {
    lines.push(`ROLLBACK INCOMPLETE: ${outcome.rollbackFailures.join('; ')}`);
  }
  return '```bf_results\n' + lines.join('\n') + '\n```';
}