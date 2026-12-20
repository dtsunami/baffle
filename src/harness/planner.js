/**
 * Phase 1 Two-Phase Atomic Planner & Schema Validator (`src/harness/planner.js`).
 *
 * Covers ALL `bf_ops` across:
 *   - Filesystem & Shell (`read`, `list`, `grep`, `glob`, `write`, `replace`, `delete`, `move`, `shell`)
 *   - Voice Switchboard (`voice.status`, `voice.call`, `voice.say`, `voice.dtmf`, `voice.listen`, `voice.hangup`)
 *   - Encrypted Modem, Spread-Spectrum & Sync (`modem.devices`, `modem.send`, `modem.decode`, `sync.fountain`)
 *
 * Enforces `baffle.md` §1.1 / §6 rules BEFORE touching disk, network, or PSTN:
 *   - NANP / premium-rate toll-fraud guard on `voice.call` (`validateDialDestination`).
 *   - Sequential splitting at the FIRST irreversible op (no out-of-order `partition()`!).
 */
import fs from 'node:fs';
import { classifyOp, validateDialDestination } from './policy.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { evaluateBfTx, TOMBSTONE } from './tx.js';
import { validateShardOpSchema } from './shard.js';

function scanWriteForExposedCredentials(text) {
  const res = scanForRawSecrets(text);
  if (res.clean) return null;
  const f = res.findings[0];
  return (
    `Blocked raw credential write (${f.label}: ${f.preview}) — ` +
    `store secrets in \`/vault set <slug> <secret>\` and reference \`@vault:<slug>\` so coding agents never commit credentials (Together AI xorl guard).`
  );
}

export const BF_OPS_SPEC = {
  read: { required: ['path'], optional: ['lines'] },
  list: { required: ['path'], optional: ['max'] },
  grep: { required: ['path', 'pattern'], optional: ['regex', 'max', 'out'] },
  glob: { required: ['path', 'pattern'], optional: ['max'] },
  write: { required: ['path', 'text'], optional: ['overwrite'] },
  replace: { required: ['path'], optional: ['old', 'new', 'all', 'regex', 'edits'] },
  delete: { required: ['path'], optional: ['recursive'] },
  move: { required: ['from', 'to'], optional: ['overwrite'] },
  tx: { required: ['code'], optional: ['description'], codeModeOnly: true },
  shard: { required: ['goal', 'shards'], optional: ['think'] },
  shell: { required: ['cmd'], optional: ['cwd'] },

  // Voice switchboard ops
  'voice.status': { required: [], optional: [] },
  'voice.call': { required: ['to'], optional: ['mandate', 'skipDisclosure', 'intent'] },
  'voice.say': { required: ['text'], optional: [] },
  'voice.dtmf': { required: ['digits'], optional: ['cacheForIntent'] },
  'voice.listen': { required: [], optional: ['durationMs'] },
  'voice.forward': { required: [], optional: ['to'] },
  'voice.hangup': { required: [], optional: [] },

  // Ephemeral Accessibility-Tree Web ops (`countervail` Phase 4)
  'browse.goto': { required: ['url'], optional: [] },
  'browse.snapshot': { required: [], optional: [] },
  'browse.find': { required: [], optional: ['target', 'text', 'role', 'name', 'ref', 'selector'] },
  'browse.fill': { required: ['value'], optional: ['target', 'text', 'role', 'name', 'ref', 'selector'] },
  'browse.click': { required: [], optional: ['target', 'text', 'role', 'name', 'ref', 'selector'] },
  'browse.select': { required: ['value'], optional: ['target', 'text', 'role', 'name', 'ref', 'selector'] },
  'browse.press': { required: [], optional: ['key', 'target', 'text', 'role', 'name', 'ref', 'selector'] },
  'browse.wait': { required: [], optional: ['ms'] },

  // Catch-all Statutory Email & Maneuver ops (`countervail` Phase 4)
  'mail.status': { required: [], optional: [] },
  'mail.send': {
    required: ['to', 'proofOfRelationship'],
    optional: [
      'vendorName',
      'statute',
      'principalName',
      'principalEmail',
      'accountIdentifier',
      'customParagraph',
      'domain',
      'baseMailbox',
    ],
  },
  'mail.poll': { required: [], optional: [] },
  'maneuver.list': { required: [], optional: [] },
  'maneuver.run': { required: ['maneuver', 'target', 'proofOfRelationship'], optional: ['inputs'] },

  // Encrypted Modem, Spread-Spectrum & Sync ops
  'modem.devices': { required: [], optional: [] },
  'modem.send': { required: ['payload'], optional: ['dest', 'profile', 'psk', 'keySlot', 'wavPath'] },
  'modem.decode': { required: ['wavPath'], optional: ['profile', 'psk'] },
  'sync.fountain': { required: [], optional: ['psk', 'compactOnly'] },

  // Session organization
  'session.name': { required: ['name'], optional: [] },
};

const FIELD_ALIASES = {
  text: 'pattern',
  command: 'cmd',
  src: 'from',
  destination: 'to',
  title: 'name',
};

export function normalizeBfBatch(rawOps) {
  const ops = [];
  const errors = [];

  rawOps.forEach((raw, i) => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      errors.push({ index: i, op: 'unknown', message: 'each op must be a JSON object' });
      return;
    }
    const opName = raw.op;
    if (!opName || !BF_OPS_SPEC[opName]) {
      errors.push({
        index: i,
        op: String(opName || 'missing'),
        message: `unknown op "${opName}". Allowed: ${Object.keys(BF_OPS_SPEC).join(', ')}`,
      });
      return;
    }

    const spec = BF_OPS_SPEC[opName];
    const allowed = new Set([...spec.required, ...spec.optional]);
    const norm = { op: opName };

    for (const [k, v] of Object.entries(raw)) {
      if (k === 'op') continue;
      const key = allowed.has(k)
        ? k
        : FIELD_ALIASES[k] && allowed.has(FIELD_ALIASES[k])
          ? FIELD_ALIASES[k]
          : k;
      if (!allowed.has(key)) {
        errors.push({
          index: i,
          op: opName,
          message: `op "${opName}" has unknown field "${k}". Allowed: ${[...allowed].join(', ')}`,
        });
        return;
      }
      norm[key] = v;
    }

    for (const req of spec.required) {
      if (norm[req] === undefined || norm[req] === null || norm[req] === '') {
        errors.push({ index: i, op: opName, message: `op "${opName}" requires "${req}"` });
        return;
      }
    }

    if (opName === 'shard') {
      const shardErr = validateShardOpSchema(norm);
      if (shardErr) {
        errors.push({ index: i, op: 'shard', message: shardErr });
        return;
      }
    }

    if (opName === 'replace') {
      const hasEdits = Array.isArray(norm.edits) && norm.edits.length > 0;
      const hasPair = typeof norm.old === 'string' && norm.old.length > 0 && typeof norm.new === 'string';
      if (!hasEdits && !hasPair) {
        errors.push({
          index: i,
          op: 'replace',
          message: 'replace requires non-empty "old" & "new" strings, or non-empty "edits" array',
        });
        return;
      }
      if (hasEdits) {
        const badHunkIdx = norm.edits.findIndex(
          (h) => !h || typeof h !== 'object' || typeof h.old !== 'string' || h.old.length === 0 || typeof h.new !== 'string',
        );
        if (badHunkIdx !== -1) {
          errors.push({
            index: i,
            op: 'replace',
            message: `replace edits[${badHunkIdx}] requires a non-empty "old" string and a "new" string`,
          });
          return;
        }
      }
    }

    ops.push(norm);
  });

  return { ops, errors };
}

export function alignNewlines(haystack, needle) {
  if (!needle || !needle.includes('\n')) return needle;
  if (haystack.includes(needle)) return needle;
  const crlf = needle.replace(/\r?\n/g, '\r\n');
  if (haystack.includes(crlf)) return crlf;
  const lf = needle.replace(/\r\n/g, '\n');
  if (haystack.includes(lf)) return lf;
  return needle;
}

export function simulateReplaceContent(content, op, relPath) {
  const hunks = Array.isArray(op.edits)
    ? op.edits.map((h) => ({ old: h.old, new: h.new, all: Boolean(h.all ?? op.all), regex: Boolean(h.regex ?? op.regex) }))
    : [{ old: op.old, new: op.new, all: Boolean(op.all), regex: Boolean(op.regex) }];

  let cur = content;
  let total = 0;
  for (let i = 0; i < hunks.length; i++) {
    const h = hunks[i];
    if (!h || typeof h.old !== 'string' || h.old.length === 0 || typeof h.new !== 'string') {
      throw new Error(`replace hunk[${i}] in ${relPath} requires a non-empty "old" string and a "new" string`);
    }
    if (h.regex) {
      const reG = new RegExp(h.old, 'gm');
      const matches = [...cur.matchAll(reG)];
      if (matches.length === 0) throw new Error(`regex pattern not found in ${relPath}`);
      if (matches.length > 1 && !h.all) {
        throw new Error(`regex matches ${matches.length} times in ${relPath} — set "all": true or narrow it`);
      }
      cur = h.all ? cur.replace(reG, h.new) : cur.replace(new RegExp(h.old, 'm'), h.new);
      total += h.all ? matches.length : 1;
    } else {
      const alignedOld = alignNewlines(cur, h.old);
      const addedCr = alignedOld !== h.old && alignedOld.includes('\r\n');
      const rep = addedCr ? String(h.new).replace(/\r?\n/g, '\r\n') : String(h.new);
      let count = 0;
      let idx = 0;
      const stepLen = Math.max(1, alignedOld.length);
      for (;;) {
        const at = cur.indexOf(alignedOld, idx);
        if (at === -1) break;
        count++;
        idx = at + stepLen;
      }
      if (count === 0) {
        throw new Error(`"old" text not found in ${relPath}. Read the file first and match exact lines.`);
      }
      if (count > 1 && !h.all) {
        throw new Error(`"old" text occurs ${count} times in ${relPath} — include surrounding context or set "all": true`);
      }
      cur = h.all ? cur.split(alignedOld).join(rep) : cur.replace(alignedOld, () => rep);
      total += h.all ? count : 1;
    }
  }
  return { updated: cur, occurrences: total };
}

/**
 * Validate a normalized batch in memory before touching disk or channels.
 * Hydrates `@sym:*` (and checks `@vault:*` existence without exposing secrets) when
 * checking paths or phone numbers!
 */
export function planBfBatch(ops, ctx) {
  const errors = [];
  const softErrors = new Map();
  const hasMutating = ops.some((o) => classifyOp(o) !== 'read');
  const canSoftFailReads = !hasMutating && ops.length > 1;

  const pending = new Map();
  const overlay = new Map();

  const hydrateForPlan = (val) =>
    ctx.sanitizer ? ctx.sanitizer.hydrate(String(val || ''), { includeVault: Boolean(ctx.vault?.unlocked) }) : String(val || '');

  const fail = (i, op, msg) => errors.push({ index: i, op: op.op, message: msg });
  const failReader = (i, op, msg) => (canSoftFailReads ? softErrors.set(i, msg) : fail(i, op, msg));

  const readVirtual = (abs) => {
    if (overlay.has(abs)) return overlay.get(abs);
    const t = fs.readFileSync(abs, 'utf8');
    overlay.set(abs, t);
    return t;
  };

  ops.forEach((op, i) => {
    try {
      // Check that any referenced `@vault:slug` is actually unlocked & present!
      const rawJson = JSON.stringify(op);
      const vaultMatches = rawJson.matchAll(/@vault:([A-Za-z0-9_./-]+)/g);
      for (const m of vaultMatches) {
        const slug = m[1];
        if (!ctx.vault || !ctx.vault.unlocked) {
          return fail(i, op, `Vault is locked (op requires @vault:${slug}) — unlock with \`/vault unlock\``);
        }
        if (!ctx.vault.has(slug)) {
          return fail(i, op, `Vault entry "@vault:${slug}" does not exist — set it with \`/vault set ${slug} <secret>\``);
        }
      }

      switch (op.op) {
        case 'read':
        case 'list':
        case 'grep':
        case 'glob': {
          const abs = ctx.sandbox.resolveForRead(hydrateForPlan(op.path));
          if (pending.get(abs) === 'deleted' || pending.get(abs) === 'moved-away') {
            return fail(i, op, `${ctx.sandbox.rel(abs)} is deleted earlier in this batch`);
          }
          const created = pending.get(abs) === 'written';
          if (!created && !fs.existsSync(abs)) {
            return failReader(i, op, `${ctx.sandbox.rel(abs)} does not exist`);
          }
          const isDir = !created && fs.statSync(abs).isDirectory();
          if (op.op === 'read' && isDir) return failReader(i, op, `${ctx.sandbox.rel(abs)} is a directory — use "list"`);
          if ((op.op === 'list' || op.op === 'glob') && !isDir) {
            return failReader(i, op, `${ctx.sandbox.rel(abs)} is not a directory`);
          }
          return;
        }

        case 'write': {
          const abs = ctx.sandbox.resolveForWrite(hydrateForPlan(op.path));
          const exists =
            (fs.existsSync(abs) && pending.get(abs) !== 'deleted' && pending.get(abs) !== 'moved-away') ||
            pending.get(abs) === 'written';
          if (exists && !op.overwrite) {
            return fail(i, op, `${ctx.sandbox.rel(abs)} already exists — set "overwrite": true`);
          }
          // Anti-`xorl` guard: block un-vaulted live credentials (`AKIA...`, `hf_...`, `ghp_...`, `sk-...`)
          // from being hardcoded into source files unless explicitly permitted (`ctx.cfg.allowSecretWrite`).
          if (!ctx.cfg?.allowSecretWrite) {
            const rawWriteCheck = scanWriteForExposedCredentials(op.text);
            if (rawWriteCheck) {
              return fail(i, op, rawWriteCheck);
            }
          }
          pending.set(abs, 'written');
          overlay.set(abs, hydrateForPlan(op.text));
          return;
        }

        case 'replace': {
          const abs = ctx.sandbox.resolveForWrite(hydrateForPlan(op.path));
          const rel = ctx.sandbox.rel(abs);
          if (pending.get(abs) === 'deleted' || pending.get(abs) === 'moved-away') {
            return fail(i, op, `${rel} is removed earlier in this batch`);
          }
          const created = pending.get(abs) === 'written';
          if (!created && !fs.existsSync(abs)) return fail(i, op, `${rel} does not exist`);
          if (!ctx.cfg?.allowSecretWrite) {
            const candidateNew = Array.isArray(op.edits)
              ? op.edits.map((e) => e.new || '').join('\n')
              : op.new || '';
            const rawRepCheck = scanWriteForExposedCredentials(candidateNew);
            if (rawRepCheck) {
              return fail(i, op, rawRepCheck);
            }
          }
          const content = readVirtual(abs);
          const hydratedOp = ctx.sanitizer ? ctx.sanitizer.hydrateOp(op, { includeVault: true }) : op;
          const { updated } = simulateReplaceContent(content, hydratedOp, rel);
          overlay.set(abs, updated);
          pending.set(abs, 'written');
          return;
        }

        case 'delete': {
          const abs = ctx.sandbox.resolveForWrite(hydrateForPlan(op.path));
          if (abs === ctx.sandbox.writeRoot) return fail(i, op, 'refusing to delete working directory');
          if (pending.get(abs) === 'deleted' || pending.get(abs) === 'moved-away') {
            return fail(i, op, `${ctx.sandbox.rel(abs)} is already removed in this batch`);
          }
          if (!fs.existsSync(abs) && pending.get(abs) !== 'written') {
            return fail(i, op, `${ctx.sandbox.rel(abs)} does not exist`);
          }
          if (fs.existsSync(abs) && fs.statSync(abs).isDirectory() && !op.recursive) {
            return fail(i, op, `${ctx.sandbox.rel(abs)} is a directory — set "recursive": true`);
          }
          pending.set(abs, 'deleted');
          overlay.delete(abs);
          return;
        }

        case 'move': {
          const from = ctx.sandbox.resolveForWrite(hydrateForPlan(op.from));
          const to = ctx.sandbox.resolveForWrite(hydrateForPlan(op.to));
          if (pending.get(from) === 'deleted' || pending.get(from) === 'moved-away') {
            return fail(i, op, `${ctx.sandbox.rel(from)} is removed earlier in this batch`);
          }
          const fromCreated = pending.get(from) === 'written';
          if (!fromCreated && !fs.existsSync(from)) {
            return fail(i, op, `${ctx.sandbox.rel(from)} does not exist`);
          }
          const destOnDisk = fs.existsSync(to) && pending.get(to) !== 'deleted' && pending.get(to) !== 'moved-away';
          if ((destOnDisk || pending.get(to) === 'written') && !op.overwrite) {
            return fail(i, op, `${ctx.sandbox.rel(to)} already exists — set "overwrite": true`);
          }
          if (fromCreated) {
            overlay.set(to, overlay.get(from) ?? '');
          } else if (fs.existsSync(from) && fs.statSync(from).isFile()) {
            overlay.set(to, readVirtual(from));
          }
          overlay.delete(from);
          pending.set(from, 'moved-away');
          pending.set(to, 'written');
          return;
        }

        case 'tx': {
          const codeModeEnabled = Boolean(ctx.codeMode ?? ctx.cfg?.codeMode);
          if (!codeModeEnabled) {
            return fail(
              i,
              op,
              'op "tx" requires Code Mode (set BAFFLE_CODE_MODE=true, launch with --code-mode, or run `/tx on`) — use declarative bf_ops instead',
            );
          }
          if (typeof op.code !== 'string' || !op.code.trim()) {
            return fail(i, op, 'op "tx" requires a non-empty "code" string');
          }
          const { staged } = evaluateBfTx(op, {
            sandbox: ctx.sandbox,
            sanitizer: ctx.sanitizer,
            vault: ctx.vault,
            cfg: ctx.cfg,
            txState: ctx.txState,
            txTimeoutMs: ctx.txTimeoutMs || ctx.cfg?.txTimeoutMs,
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
              overlay.set(abs, typeof v === 'string' && v !== TOMBSTONE ? hydrateForPlan(v) : '');
            }
          }
          return;
        }

        case 'shard': {
          const shardErr = validateShardOpSchema(op);
          if (shardErr) return fail(i, op, shardErr);
          return;
        }

        case 'shell': {
          if (op.cwd) ctx.sandbox.resolveForWrite(hydrateForPlan(op.cwd));
          if (!String(op.cmd).trim()) return fail(i, op, 'empty shell command');
          return;
        }

        case 'voice.call': {
          const hydratedDest = hydrateForPlan(op.to);
          const check = validateDialDestination(hydratedDest, {
            nanpOnly: ctx.mandate?.nanpOnly !== false,
            allowlist: ctx.cfg?.dialAllowlist || [],
          });
          if (!check.ok) {
            return fail(i, op, `Policy blocked dial destination: ${check.reason}`);
          }
          return;
        }

        case 'voice.forward': {
          if (op.to) {
            const hydratedDest = hydrateForPlan(op.to);
            const check = validateDialDestination(hydratedDest, {
              nanpOnly: ctx.mandate?.nanpOnly !== false,
              allowlist: ctx.cfg?.dialAllowlist || [],
            });
            if (!check.ok) {
              return fail(i, op, `Policy blocked forward destination: ${check.reason}`);
            }
          }
          return;
        }

        case 'browse.goto': {
          const hydratedUrl = hydrateForPlan(op.url);
          if (!/^https?:\/\//i.test(hydratedUrl)) {
            return fail(i, op, `browse.goto requires an http:// or https:// URL (got "${hydratedUrl}")`);
          }
          return;
        }

        case 'mail.send': {
          const hydratedTo = hydrateForPlan(op.to);
          if (!hydratedTo.includes('@')) {
            return fail(i, op, `mail.send requires a valid recipient email address (got "${hydratedTo}")`);
          }
          return;
        }

        case 'modem.send': {
          if (op.wavPath) ctx.sandbox.resolveForWrite(hydrateForPlan(op.wavPath));
          return;
        }

        case 'modem.decode': {
          const abs = ctx.sandbox.resolveForRead(hydrateForPlan(op.wavPath));
          if (!fs.existsSync(abs)) return fail(i, op, `${ctx.sandbox.rel(abs)} does not exist`);
          return;
        }

        default:
          return;
      }
    } catch (err) {
      if (canSoftFailReads && err?.name === 'SandboxError') failReader(i, op, err.message);
      else fail(i, op, err.message);
    }
  });

  return { errors, softErrors };
}