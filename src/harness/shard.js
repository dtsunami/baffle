/**
 * KV-Shared Map-Reduce `shard` Op Executor (`src/harness/shard.js`).
 *
 * Implements `ds1214_agent.md` §5.2 (`agentic="shard"` — Zero Subagents, 99% Shared KV Prefix):
 *   1. Validates declarative `{"op": "shard", "goal": "...", "shards": [{"id", "scope", "query"}]}` batches.
 *   2. Dispatches all `M` (`1..32`) shard workers in ONE parallel `/e2ee/chat/boost` vLLM batch sharing
 *      a single immutable system + workspace-grounding KV trunk (`t_shard_root`) with tail
 *      `<｜latest_reminder｜><turn_mode effort="..." role="shard_worker" lens="<shard.id>" />`.
 *   3. Executes each shard worker's `tx` (or read-only `read`/`grep`/`glob`/`list` ops) inside a
 *      scope-jailed, strictly read-only Copy-on-Write `StagedFS` sandbox, sentinel-scrubs the output,
 *      and caps each shard digest to `2,048` bytes so Turn 2 synthesizes the atomic repo-wide edit
 *      with `<10%` of sequential exploration KV growth!
 */
import fs from 'node:fs';
import path from 'node:path';
import picomatch from 'picomatch';
import { extractBfOps } from './parser.js';
import { normalizeBfBatch } from './planner.js';
import { evaluateBfTx } from './tx.js';

export const MAX_SHARDS = 32;
export const MAX_SHARD_RETURN_BYTES = 2048;
const WIN = process.platform === 'win32';

export class ShardScopeError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ShardScopeError';
  }
}

/**
 * Validate a `shard` op object at normalize/plan time.
 * @param {any} op
 * @returns {string | null} error message, or `null` when valid
 */
export function validateShardOpSchema(op) {
  if (!op || typeof op !== 'object') return 'shard op must be an object';
  if (typeof op.goal !== 'string' || !op.goal.trim()) {
    return 'op "shard" requires a non-empty string "goal"';
  }
  if (!Array.isArray(op.shards) || op.shards.length === 0) {
    return 'op "shard" requires a non-empty "shards" array ([{id, scope, query}, ...])';
  }
  if (op.shards.length > MAX_SHARDS) {
    return `op "shard" supports at most ${MAX_SHARDS} parallel shards (got ${op.shards.length})`;
  }
  const seenIds = new Set();
  for (let i = 0; i < op.shards.length; i++) {
    const s = op.shards[i];
    if (!s || typeof s !== 'object' || Array.isArray(s)) {
      return `shard.shards[${i}] must be an object {id, scope, query}`;
    }
    const id = typeof s.id === 'string' ? s.id.trim() : '';
    const scope = typeof s.scope === 'string' ? s.scope.trim() : '';
    const query = typeof s.query === 'string' ? s.query.trim() : '';
    if (!id) return `shard.shards[${i}] requires a non-empty string "id"`;
    if (!/^[A-Za-z0-9_.-]{1,40}$/.test(id)) {
      return `shard.shards[${i}].id "${id}" must match /^[A-Za-z0-9_.-]{1,40}$/`;
    }
    if (seenIds.has(id)) return `shard.shards has duplicate shard id "${id}"`;
    seenIds.add(id);
    if (!scope) return `shard "${id}" requires a non-empty glob/path "scope"`;
    const normScope = scope.replace(/\\/g, '/');
    if (normScope.startsWith('/') || /^[A-Za-z]:\//.test(normScope) || normScope.split('/').includes('..')) {
      return `shard "${id}" scope "${scope}" must be a workspace-relative path or glob without ".."`;
    }
    if (!query) return `shard "${id}" requires a non-empty string "query"`;
  }
  return null;
}

// Wrap `baseSandbox` in a strictly read-only, scope-fenced view for a single `shard_worker`.
// Allows reading files matching `scopePattern` AND traversing ancestor directories of `scopePattern`
// while hard-blocking out-of-scope file reads and ANY write/delete/move calls.
export function createScopeJailedSandbox(baseSandbox, scopePattern) {
  const cleanScope =
    String(scopePattern || '**')
      .replace(/\\/g, '/')
      .replace(/^\.\/+/, '')
      .replace(/\/+$/, '') || '**';

  const isWildcardAll = cleanScope === '.' || cleanScope === '*' || cleanScope === '**' || cleanScope === '**/*';
  const patterns = [cleanScope, `${cleanScope}/**`];
  const matchers = patterns.map((p) => picomatch(p, { dot: true, nocase: WIN }));

  const rawSegs = cleanScope.split('/').filter(Boolean);
  const prefixSegs = [];
  for (const seg of rawSegs) {
    if (/[*?[\]{}!]/.test(seg)) break;
    prefixSegs.push(WIN ? seg.toLowerCase() : seg);
  }

  const isAllowedRel = (relPath, absPath) => {
    if (isWildcardAll) return true;
    const normRel = String(relPath || '.')
      .replace(/\\/g, '/')
      .replace(/^\.\/+/, '')
      .replace(/\/+$/, '');
    if (!normRel || normRel === '.') {
      try {
        return fs.existsSync(absPath) && fs.statSync(absPath).isDirectory();
      } catch {
        return true;
      }
    }
    if (matchers.some((fn) => fn(normRel))) return true;

    try {
      if (fs.existsSync(absPath) && fs.statSync(absPath).isDirectory()) {
        const relSegs = normRel
          .split('/')
          .filter(Boolean)
          .map((s) => (WIN ? s.toLowerCase() : s));
        if (relSegs.length <= prefixSegs.length) {
          return relSegs.every((seg, idx) => seg === prefixSegs[idx]);
        }
      }
    } catch {
      /* ignore stat race */
    }
    return false;
  };

  return {
    writeRoot: baseSandbox.writeRoot,
    readRoots: baseSandbox.readRoots,
    rel: (abs) => baseSandbox.rel(abs),
    isIgnored: (abs) => baseSandbox.isIgnored(abs),
    resolveForRead(targetPath) {
      const abs = baseSandbox.resolveForRead(targetPath);
      const rel = baseSandbox.rel(abs);
      if (rel.startsWith('..')) {
        throw new ShardScopeError(`shard scope "${cleanScope}" forbids reading outside workspace ("${rel}")`);
      }
      if (!isAllowedRel(rel, abs)) {
        throw new ShardScopeError(`path "${rel}" is outside shard scope "${cleanScope}"`);
      }
      return abs;
    },
    resolveForWrite(targetPath) {
      throw new ShardScopeError(
        `shard_worker is strictly read-only (attempted write to "${targetPath}" inside scope "${cleanScope}")`,
      );
    },
  };
}

function clampBytesUtf8(str, maxBytes = MAX_SHARD_RETURN_BYTES) {
  const s = String(str ?? '');
  if (Buffer.byteLength(s, 'utf8') <= maxBytes) return { text: s, truncated: false };
  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (Buffer.byteLength(s.slice(0, mid), 'utf8') <= maxBytes - 24) lo = mid;
    else hi = mid - 1;
  }
  return { text: `${s.slice(0, lo)}…[capped@2KB]`, truncated: true };
}

/**
 * Execute a `shard_worker`'s response (either a read-only `tx` / `read` / `grep` / `glob` / `list`
 * `bf_ops` batch OR direct structured JSON/prose) against its scope-jailed CoW sandbox.
 */
export function executeShardWorkerOutput(workerText, shardSpec, ctx = {}) {
  const scopedSandbox = createScopeJailedSandbox(ctx.sandbox, shardSpec.scope);
  const text = String(workerText || '').trim();
  if (!text) {
    return { ok: false, opsCount: 0, error: 'empty shard_worker output' };
  }

  const extracted = extractBfOps(text);
  if (!extracted.ops) {
    const scrubbed = ctx.sanitizer ? ctx.sanitizer.scrub(text) : text;
    const clamped = clampBytesUtf8(scrubbed, MAX_SHARD_RETURN_BYTES);
    return { ok: true, opsCount: 0, summary: clamped.text, truncated: clamped.truncated };
  }

  if (extracted.parseError) {
    return { ok: false, opsCount: 0, error: `shard bf_ops parse error: ${extracted.parseError}` };
  }

  const norm = normalizeBfBatch(extracted.ops);
  if (norm.errors.length > 0) {
    return { ok: false, opsCount: 0, error: `shard schema error: ${norm.errors[0].message}` };
  }

  const pieces = [];
  let totalFsOps = 0;

  for (const op of norm.ops) {
    if (op.op === 'tx') {
      const { staged, rawReturn, logs } = evaluateBfTx(op, {
        sandbox: scopedSandbox,
        sanitizer: ctx.sanitizer || null,
        vault: ctx.vault || null,
        cfg: ctx.cfg || {},
        txState: {},
        txTimeoutMs: ctx.txTimeoutMs || ctx.cfg?.txTimeoutMs || 3000,
        dryRun: true,
      });
      if (staged.mutations.size > 0) {
        throw new ShardScopeError(`shard "${shardSpec.id}" tx attempted ${staged.mutations.size} file mutation(s)`);
      }
      totalFsOps += staged.opsCount;
      const val =
        rawReturn !== undefined
          ? typeof rawReturn === 'string'
            ? rawReturn
            : JSON.stringify(rawReturn)
          : logs.join('\n');
      if (val) pieces.push(val);
    } else if (op.op === 'read') {
      const abs = scopedSandbox.resolveForRead(op.path);
      const all = fs.readFileSync(abs, 'utf8').split(/\r?\n/);
      const from = op.lines ? op.lines[0] : 1;
      const to = op.lines ? Math.min(op.lines[1], all.length) : Math.min(120, all.length);
      totalFsOps++;
      pieces.push(`${scopedSandbox.rel(abs)}:${from}-${to}\n${all.slice(from - 1, to).join('\n')}`);
    } else if (op.op === 'list') {
      const abs = scopedSandbox.resolveForRead(op.path);
      const entries = fs
        .readdirSync(abs, { withFileTypes: true })
        .filter((e) => !scopedSandbox.isIgnored(path.join(abs, e.name)))
        .slice(0, op.max || 80)
        .map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
      totalFsOps++;
      pieces.push(JSON.stringify({ path: scopedSandbox.rel(abs), entries }));
    } else if (op.op === 'glob') {
      const abs = scopedSandbox.resolveForRead(op.path);
      const isMatch = picomatch(op.pattern, { dot: true, nocase: WIN });
      const files = [];
      const walk = (dir) => {
        for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
          if (files.length >= (op.max || 120)) return;
          const p = path.join(dir, ent.name);
          if (scopedSandbox.isIgnored(p)) continue;
          if (ent.isDirectory()) walk(p);
          else if (ent.isFile()) {
            const relToRoot = path.relative(abs, p).split(path.sep).join('/');
            if (isMatch(relToRoot)) {
              try {
                scopedSandbox.resolveForRead(p);
                files.push(scopedSandbox.rel(p));
              } catch {
                /* out of shard scope */
              }
            }
          }
        }
      };
      walk(abs);
      totalFsOps++;
      pieces.push(JSON.stringify(files));
    } else if (op.op === 'grep') {
      const abs = scopedSandbox.resolveForRead(op.path);
      const re = op.regex ? new RegExp(op.pattern) : null;
      const hits = [];
      const max = Math.min(op.max || 40, 80);
      const scanFile = (fileAbs) => {
        try {
          scopedSandbox.resolveForRead(fileAbs);
        } catch {
          return;
        }
        const lines = fs.readFileSync(fileAbs, 'utf8').split(/\r?\n/);
        for (let li = 0; li < lines.length && hits.length < max; li++) {
          if (re ? re.test(lines[li]) : lines[li].includes(op.pattern)) {
            hits.push(`${scopedSandbox.rel(fileAbs)}:${li + 1}: ${lines[li].trim().slice(0, 140)}`);
          }
        }
      };
      const walk = (dir) => {
        for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
          if (hits.length >= max) return;
          const p = path.join(dir, ent.name);
          if (scopedSandbox.isIgnored(p)) continue;
          if (ent.isDirectory()) walk(p);
          else if (ent.isFile()) scanFile(p);
        }
      };
      if (fs.statSync(abs).isDirectory()) walk(abs);
      else scanFile(abs);
      totalFsOps++;
      pieces.push(hits.join('\n'));
    } else {
      throw new ShardScopeError(`shard_worker forbids op "${op.op}" (only read-only tx/read/grep/glob/list allowed)`);
    }
  }

  const combined = pieces.join('\n').trim() || '{}';
  const scrubbed = ctx.sanitizer ? ctx.sanitizer.scrub(combined) : combined;
  const clamped = clampBytesUtf8(scrubbed, MAX_SHARD_RETURN_BYTES);
  return {
    ok: true,
    opsCount: totalFsOps,
    summary: clamped.text,
    truncated: clamped.truncated,
  };
}

/**
 * Dispatch all `op.shards` in ONE parallel KV-shared vLLM wave (`role="shard_worker"`), execute each
 * worker's read-only `tx` inside its scope-fenced `StagedFS`, and return a compact `<= 2 KB/shard` map.
 */
export async function runShardMapReduceOp(op, ctx = {}) {
  const schemaErr = validateShardOpSchema(op);
  if (schemaErr) throw new Error(schemaErr);

  const t0 = performance.now();
  const adapter =
    ctx.adapter ||
    (typeof ctx.router?.pickAdapter === 'function' ? ctx.router.pickAdapter({ isFollowUpStep: true }) : null);

  if (!adapter) {
    throw new Error('op "shard" requires an active LLM router/adapter in execution context');
  }

  const useThinking = Boolean(op.think);
  const baseSystem =
    ctx.systemPrompt ||
    'You are baffle, an ephemeral sentinel-safe engineering harness.\n# The bf_ops protocol\n## Code Mode (`tx` op — enabled)';

  const sharedBrief =
    `[SHARD MAP-REDUCE WORKER BRIEF]\n` +
    `Global Goal: ${op.goal}\n` +
    `Rules: You are a read-only shard_worker. Emit ONE \`\`\`bf_ops block with a single synchronous read-only \`tx\` op ` +
    `(using \`fileset(scope)\`, \`glob\`, \`grep\`, \`read\`) that inspects ONLY your assigned scope and returns a ` +
    `compact JSON summary (< 2,048 bytes). Never mutate files and preserve all @sym:* / @vault:* sentinels verbatim.`;

  const trunkMessages = [
    { role: 'system', content: baseSystem },
    { role: 'user', content: sharedBrief },
  ];

  const leaves = op.shards.map((sh) => {
    const leafQuery =
      `Assigned Shard "${sh.id}"\n` +
      `Scope: ${sh.scope}\n` +
      `Query: ${sh.query}\n` +
      `Emit ONE read-only \`tx\` inside \`\`\`bf_ops returning compact JSON findings for "${sh.id}" only.`;
    return {
      cid: sh.id,
      trunkId: 't_shard_root',
      shard: sh,
      temperature: 0.15,
      max_tokens: useThinking ? 2048 : 1024,
      reasoning_effort: useThinking ? '15' : '0',
      chat_template_kwargs: {
        enable_ops: true,
        enable_tx: true,
        enable_engineer: false,
        enable_thinking: useThinking,
        tail_turn_mode: true,
        agentic_mode: 'shard',
        turn_role: 'shard_worker',
        turn_lens: sh.id,
      },
      messages: [trunkMessages[0], { role: 'user', content: `${sharedBrief}\n\n${leafQuery}` }],
    };
  });

  const rawOutputs = new Map(op.shards.map((s) => [s.id, '']));

  if (typeof adapter.boost === 'function') {
    for await (const ev of adapter.boost({
      trunks: [{ trunkId: 't_shard_root', messages: trunkMessages }],
      leaves: leaves.map(({ shard: _s, ...wireLeaf }) => wireLeaf),
      signal: ctx.signal,
    })) {
      if (ev.t === 'leaf_text' && rawOutputs.has(ev.cid)) {
        rawOutputs.set(ev.cid, rawOutputs.get(ev.cid) + (ev.delta || ''));
      }
    }
  } else {
    await Promise.all(
      leaves.map(async (lf) => {
        let txt = '';
        for await (const ev of adapter.send({
          system: baseSystem,
          messages: [{ role: 'user', content: lf.messages[1].content }],
          signal: ctx.signal,
          maxTokens: lf.max_tokens,
          temperature: lf.temperature,
          reasoningEffort: lf.reasoning_effort,
          chatTemplateKwargs: lf.chat_template_kwargs,
        })) {
          if (ev.t === 'text') txt += ev.delta || '';
        }
        rawOutputs.set(lf.cid, txt);
      }),
    );
  }

  const shardResults = {};
  let okCount = 0;

  for (const sh of op.shards) {
    const workerOut = rawOutputs.get(sh.id) || '';
    try {
      const execRes = executeShardWorkerOutput(workerOut, sh, ctx);
      if (execRes.ok) okCount++;
      shardResults[sh.id] = {
        scope: sh.scope,
        ok: execRes.ok,
        opsCount: execRes.opsCount,
        ...(execRes.ok ? { digest: execRes.summary } : { error: execRes.error }),
      };
    } catch (err) {
      const msg = ctx.sanitizer ? ctx.sanitizer.scrub(err.message || String(err)) : err.message || String(err);
      shardResults[sh.id] = {
        scope: sh.scope,
        ok: false,
        opsCount: 0,
        error: msg,
      };
    }
  }

  return {
    goal: op.goal,
    shardCount: op.shards.length,
    okCount,
    elapsedMs: Math.max(1, Math.round(performance.now() - t0)),
    shards: shardResults,
  };
}