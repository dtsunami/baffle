/**
 * Transactional Embedded JavaScript DSL (`tx` op) — Sentinel-Safe Copy-on-Write Code Mode (`src/harness/tx.js`).
 *
 * 100% API-compatible with `davai/src/agent/ops/tx.js` (`read`, `exists`, `list`, `glob`, `grep`,
 * `write`, `replace`, `remove`, `move`, `fileset`, `preview`, `state`, `log`, `console`) so models
 * post-trained via `baffle forge` execute identically in both `davai --code-mode` and `baffle --code-mode`:
 *   1. Runs synchronously inside a sealed `node:vm` context with zero ambient authority
 *      (no `require`, `import`, `process`, `fs`, `fetch`, or timers).
 *   2. Operates on an in-memory Copy-on-Write `StagedFS` backed by `Sandbox` (`.bfignore` / `.daignore`).
 *   3. Preserves `@sym:*` & `@vault:*` bijective sentinels transparently (reads are sentinel-scrubbed
 *      into the VM; staged writes are scanned by the anti-`xorl` raw-credential guard and hydrated
 *      only in RAM when flushing to `Journal`).
 *   4. Disk is untouched until the script returns cleanly; any exception, uniqueness mismatch, or
 *      budget overrun aborts with zero partial writes.
 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import picomatch from 'picomatch';
import { Journal } from './journal.js';
import { simulateReplaceContent } from './planner.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

const DEFAULT_TIMEOUT_MS = 5000;
const MAX_FS_OPS = 2000;
const MAX_STAGED_BYTES = 32 * 1024 * 1024;
const MAX_RETURN_BYTES = 64_000;
const MAX_LOG_LINES = 200;
const MAX_TX_STATE_BYTES = 4 * 1024 * 1024;
const CONFLICT_MARKER_RE = /^(?:<{7}|>{7})(?:[ \t]|$)/m;

export const TX_STATE_FILE = 'tx-state.json';
export const TOMBSTONE = Symbol('TOMBSTONE');

/**
 * Pure post-edit buffer verification shared by `StagedFS` and `executor.js`.
 * Rejects NUL bytes on any text write and git conflict markers on pre-existing files.
 */
export function verifyWrittenBuffer(content, { created = false } = {}) {
  if (content.includes(0)) {
    return 'the result contains NUL bytes, so it is no longer a text file';
  }
  if (!created) {
    const m = CONFLICT_MARKER_RE.exec(content.toString('utf8'));
    if (m) return `the result contains a git conflict marker (${JSON.stringify(m[0])})`;
  }
  return null;
}

/**
 * Sanitize a `node:vm`-mutated `txState` object into a plain JSON-safe tree
 * (handling VM cross-realm `Map`/`Set`/`Date`/`RegExp`, `BigInt`, functions, and cycles).
 */
export function sanitizeTxStateValue(value, seen = new WeakSet()) {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') {
    return value;
  }
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'bigint') return value.toString();
  if (value === undefined || typeof value === 'function' || typeof value === 'symbol') {
    return undefined;
  }
  if (typeof value !== 'object') return undefined;
  if (seen.has(value)) return '[Circular]';
  seen.add(value);
  try {
    if (value instanceof Date) return value.toISOString();
    if (value instanceof RegExp) return value.toString();
    if (Array.isArray(value)) {
      return value.map((item) => {
        const v = sanitizeTxStateValue(item, seen);
        return v === undefined ? null : v;
      });
    }
    const tag = Object.prototype.toString.call(value);
    if (tag === '[object Date]') return new Date(Number(value)).toISOString();
    if (tag === '[object RegExp]') return String(value);
    if (tag === '[object Set]') {
      return [...value].map((item) => {
        const v = sanitizeTxStateValue(item, seen);
        return v === undefined ? null : v;
      });
    }
    if (tag === '[object Map]') {
      const obj = {};
      for (const [k, v] of value.entries()) {
        const clean = sanitizeTxStateValue(v, seen);
        if (clean !== undefined) obj[String(k)] = clean;
      }
      return obj;
    }
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      const clean = sanitizeTxStateValue(v, seen);
      if (clean !== undefined) out[k] = clean;
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

function isProbablyBinary(buf) {
  const n = Math.min(buf.length, 8000);
  for (let i = 0; i < n; i++) if (buf[i] === 0) return true;
  return false;
}

function formatValue(v) {
  if (typeof v === 'string') return v;
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

function sliceCodePoints(s, max) {
  if (max <= 0) return '';
  if (s.length <= max) return s;
  const code = s.charCodeAt(max - 1);
  const end = code >= 0xd800 && code <= 0xdbff ? max - 1 : max;
  return s.slice(0, Math.max(0, end));
}

function absWithSep(p) {
  return p.endsWith(path.sep) ? p : p + path.sep;
}

export class StagedFS {
  constructor({
    sandbox,
    sanitizer = null,
    vault = null,
    allowSecretWrite = false,
    initialOverlay = null,
    initialPending = null,
    maxOps = MAX_FS_OPS,
    maxBytes = MAX_STAGED_BYTES,
  }) {
    this.sandbox = sandbox;
    this.sanitizer = sanitizer;
    this.vault = vault;
    this.allowSecretWrite = Boolean(allowSecretWrite);
    this.maxOps = maxOps;
    this.maxBytes = maxBytes;
    this.opsCount = 0;
    this.stagedBytes = 0;
    /** @type {Map<string, string | symbol>} */
    this.files = new Map();
    /** @type {Map<string, {action: 'created'|'overwritten'|'replaced'|'deleted', beforeLines: number}>} */
    this.mutations = new Map();
    /** @type {Set<string>} */
    this.readAbsPaths = new Set();

    if (initialPending) {
      for (const [abs, state] of initialPending.entries()) {
        if (state === 'deleted' || state === 'moved-away') {
          this.files.set(abs, TOMBSTONE);
        } else if (state === 'written' && initialOverlay?.has(abs)) {
          const text = initialOverlay.get(abs);
          if (typeof text === 'string') {
            this.files.set(abs, this.sanitizer ? this.sanitizer.scrub(text) : text);
          }
        }
      }
    }
  }

  #hydratePath(p) {
    const s = String(p);
    return this.sanitizer
      ? this.sanitizer.hydrate(s, { includeVault: Boolean(this.vault?.unlocked), preserveMissingVault: true })
      : s;
  }

  #scrubRel(relPath) {
    return this.sanitizer ? this.sanitizer.scrub(relPath) : relPath;
  }

  #chargeOp() {
    if (++this.opsCount > this.maxOps) {
      throw new Error(`tx exceeded filesystem operation cap (${this.maxOps} ops)`);
    }
  }

  #chargeBytes(delta) {
    this.stagedBytes += delta;
    if (this.stagedBytes > this.maxBytes) {
      throw new Error(
        `tx exceeded staged write budget (${Math.round(this.maxBytes / 1024 / 1024)}MB)`,
      );
    }
  }

  #existsRead(abs) {
    if (this.files.has(abs)) return this.files.get(abs) !== TOMBSTONE;
    return fs.existsSync(abs);
  }

  #isDirOnDisk(abs) {
    if (this.files.has(abs)) return false;
    try {
      return fs.statSync(abs).isDirectory();
    } catch {
      return false;
    }
  }

  #readTextAt(abs) {
    if (this.files.has(abs)) {
      const v = this.files.get(abs);
      if (v === TOMBSTONE) throw new Error(`${this.#scrubRel(this.sandbox.rel(abs))} does not exist`);
      return /** @type {string} */ (v);
    }
    if (!fs.existsSync(abs)) {
      throw new Error(`${this.#scrubRel(this.sandbox.rel(abs))} does not exist`);
    }
    const stat = fs.statSync(abs);
    if (stat.isDirectory()) {
      throw new Error(`${this.#scrubRel(this.sandbox.rel(abs))} is a directory — use list()`);
    }
    const buf = fs.readFileSync(abs);
    if (isProbablyBinary(buf)) {
      throw new Error(`${this.#scrubRel(this.sandbox.rel(abs))} is a binary file (${stat.size} bytes)`);
    }
    const raw = buf.toString('utf8');
    return this.sanitizer ? this.sanitizer.scrub(raw) : raw;
  }

  #recordWrite(abs, nextText, kind) {
    const rel = this.#scrubRel(this.sandbox.rel(abs));
    if (!this.allowSecretWrite) {
      const leak = scanForRawSecrets(nextText);
      if (!leak.clean) {
        const f = leak.findings[0];
        throw new Error(
          `Blocked raw credential write in tx (${f.label}: ${f.preview}) — reference @vault:<slug> instead.`,
        );
      }
    }

    const prevStaged = this.files.get(abs);
    const prevBytes = typeof prevStaged === 'string' ? Buffer.byteLength(prevStaged, 'utf8') : 0;
    const nextBytes = Buffer.byteLength(nextText, 'utf8');
    this.#chargeBytes(nextBytes - prevBytes);

    const existingMeta = this.mutations.get(abs);
    let existedOriginally;
    let beforeLines = 0;
    if (existingMeta) {
      existedOriginally = existingMeta.action !== 'created';
      beforeLines = existingMeta.beforeLines;
    } else if (prevStaged === TOMBSTONE) {
      existedOriginally = false;
    } else if (typeof prevStaged === 'string') {
      existedOriginally = true;
      beforeLines = prevStaged.split('\n').length;
    } else if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      existedOriginally = true;
      try {
        beforeLines = fs.readFileSync(abs, 'utf8').split('\n').length;
      } catch {
        beforeLines = 0;
      }
    } else {
      existedOriginally = false;
    }

    const bad = verifyWrittenBuffer(Buffer.from(nextText, 'utf8'), { created: !existedOriginally });
    if (bad) {
      throw new Error(`${rel} — ${bad}`);
    }

    this.files.set(abs, nextText);
    const action = !existedOriginally
      ? 'created'
      : kind === 'replace' && (!existingMeta || existingMeta.action === 'replaced')
        ? 'replaced'
        : 'overwritten';
    this.mutations.set(abs, { action, beforeLines });
  }

  exists(p) {
    this.#chargeOp();
    const abs = this.sandbox.resolveForRead(this.#hydratePath(p));
    return this.#existsRead(abs);
  }

  read(p, lines) {
    this.#chargeOp();
    const abs = this.sandbox.resolveForRead(this.#hydratePath(p));
    const content = this.#readTextAt(abs);
    this.readAbsPaths.add(abs);
    if (!lines) return content;
    if (
      !Array.isArray(lines) ||
      lines.length !== 2 ||
      !lines.every((n) => Number.isInteger(n) && n > 0) ||
      lines[0] > lines[1]
    ) {
      throw new Error('read(path, lines): lines must be [min, max], 1-indexed with min <= max');
    }
    const all = content.split(/\r?\n/);
    if (lines[0] > all.length) return '';
    return all.slice(lines[0] - 1, Math.min(lines[1], all.length)).join('\n');
  }

  list(p = '.') {
    this.#chargeOp();
    const abs = this.sandbox.resolveForRead(this.#hydratePath(p));
    if (!this.#isDirOnDisk(abs)) {
      const stagedChild = [...this.files.entries()].some(
        ([k, v]) => v !== TOMBSTONE && k.startsWith(absWithSep(abs)),
      );
      if (!stagedChild) {
        throw new Error(`${this.#scrubRel(this.sandbox.rel(abs))} is not a directory`);
      }
    }
    const names = new Map();
    if (fs.existsSync(abs) && fs.statSync(abs).isDirectory()) {
      for (const ent of fs.readdirSync(abs, { withFileTypes: true })) {
        const child = path.join(abs, ent.name);
        if (this.sandbox.isIgnored(child)) continue;
        if (this.files.get(child) === TOMBSTONE) continue;
        names.set(ent.name, ent.isDirectory() ? `${ent.name}/` : ent.name);
      }
    }
    const prefix = absWithSep(abs);
    for (const [k, v] of this.files.entries()) {
      if (v === TOMBSTONE || !k.startsWith(prefix)) continue;
      const rel = k.slice(prefix.length);
      const seg = rel.split(path.sep)[0];
      if (!seg) continue;
      if (rel.includes(path.sep)) names.set(seg, `${seg}/`);
      else if (!names.has(seg)) names.set(seg, seg);
    }
    return [...names.values()].map((x) => this.#scrubRel(x)).sort();
  }

  *#walkFiles(rootAbs) {
    const yielded = new Set();
    if (fs.existsSync(rootAbs) && fs.statSync(rootAbs).isDirectory()) {
      const stack = [rootAbs];
      let budget = 20_000;
      while (stack.length && budget > 0) {
        const dir = stack.pop();
        let ents;
        try {
          ents = fs.readdirSync(dir, { withFileTypes: true });
        } catch {
          continue;
        }
        for (const ent of ents) {
          if (--budget <= 0) break;
          const child = path.join(dir, ent.name);
          if (this.sandbox.isIgnored(child)) continue;
          if (ent.isDirectory()) {
            stack.push(child);
          } else if (ent.isFile()) {
            if (this.files.get(child) === TOMBSTONE) continue;
            yielded.add(child);
            yield child;
          }
        }
      }
    } else if (this.#existsRead(rootAbs) && !this.#isDirOnDisk(rootAbs)) {
      yielded.add(rootAbs);
      yield rootAbs;
    }

    const prefix = absWithSep(rootAbs);
    for (const [abs, v] of this.files.entries()) {
      if (v === TOMBSTONE || yielded.has(abs)) continue;
      if (abs === rootAbs || abs.startsWith(prefix)) {
        yielded.add(abs);
        yield abs;
      }
    }
  }

  glob(pattern, root = '.') {
    this.#chargeOp();
    const abs = this.sandbox.resolveForRead(this.#hydratePath(root));
    const fixed = String(pattern).replace(/\*\*(?=[^/*])/g, '**/*');
    const isMatch = picomatch(fixed, { dot: true, nocase: process.platform === 'win32' });
    const out = [];
    for (const file of this.#walkFiles(abs)) {
      const rel = path.relative(abs, file).split(path.sep).join('/');
      if (isMatch(rel)) out.push(this.#scrubRel(this.sandbox.rel(file)));
    }
    return out.sort();
  }

  grep(pattern, opts = {}) {
    this.#chargeOp();
    const rootPath = typeof opts === 'string' ? opts : (opts?.path ?? '.');
    const regex = Boolean(opts?.regex);
    const outMode = opts?.out || 'lines';
    const max = Math.min(opts?.max || 500, 2000);
    const abs = this.sandbox.resolveForRead(this.#hydratePath(rootPath));

    const isRe =
      pattern instanceof RegExp ||
      Boolean(
        pattern &&
          typeof pattern === 'object' &&
          typeof pattern.source === 'string' &&
          typeof pattern.flags === 'string',
      );
    let test;
    if (isRe) {
      const flags = pattern.flags.includes('g') ? pattern.flags : `${pattern.flags}g`;
      const re = new RegExp(pattern.source, flags);
      test = (line) => {
        re.lastIndex = 0;
        return re.test(line);
      };
    } else if (regex) {
      const re = new RegExp(String(pattern), 'g');
      test = (line) => {
        re.lastIndex = 0;
        return re.test(line);
      };
    } else {
      const needle = String(pattern);
      test = (line) => line.includes(needle);
    }

    const matches = [];
    const matchedFiles = [];
    let count = 0;

    for (const file of this.#walkFiles(abs)) {
      let text;
      if (this.files.has(file)) {
        const v = this.files.get(file);
        if (typeof v !== 'string') continue;
        text = v;
      } else {
        let buf;
        try {
          buf = fs.readFileSync(file);
        } catch {
          continue;
        }
        if (isProbablyBinary(buf)) continue;
        const raw = buf.toString('utf8');
        text = this.sanitizer ? this.sanitizer.scrub(raw) : raw;
      }

      const lines = text.split(/\r?\n/);
      let hit = false;
      const rel = this.#scrubRel(this.sandbox.rel(file));
      for (let i = 0; i < lines.length; i++) {
        if (test(lines[i])) {
          hit = true;
          count++;
          if (outMode === 'files') break;
          if (outMode === 'lines' && matches.length < max) {
            matches.push({
              path: rel,
              line: i + 1,
              text: lines[i].length > 400 ? lines[i].slice(0, 400) + '…' : lines[i],
            });
          }
        }
      }
      if (hit) matchedFiles.push(rel);
      if (outMode === 'files' && matchedFiles.length >= max) break;
      if (outMode === 'lines' && matches.length >= max) break;
    }

    if (outMode === 'files') return matchedFiles.sort();
    if (outMode === 'count') return { count, files: matchedFiles.length };
    return matches;
  }

  write(p, text, opts = {}) {
    this.#chargeOp();
    if (typeof text !== 'string') {
      throw new Error(`write(${p}): text must be a string`);
    }
    const overwrite = opts === true ? true : Boolean(opts?.overwrite ?? true);
    const abs = this.sandbox.resolveForWrite(this.#hydratePath(p));
    const rel = this.#scrubRel(this.sandbox.rel(abs));
    if (this.#isDirOnDisk(abs)) {
      throw new Error(`${rel} is a directory`);
    }
    if (!overwrite && this.#existsRead(abs)) {
      throw new Error(
        `${rel} already exists — pass { overwrite: true } or omit overwrite: false`,
      );
    }
    this.#recordWrite(abs, text, 'write');
    return rel;
  }

  replace(p, oldOrEdits, replacement, opts = {}) {
    this.#chargeOp();
    const abs = this.sandbox.resolveForWrite(this.#hydratePath(p));
    const rel = this.#scrubRel(this.sandbox.rel(abs));
    const content = this.#readTextAt(abs);

    const isRegExpLike =
      oldOrEdits instanceof RegExp ||
      Boolean(
        oldOrEdits &&
          typeof oldOrEdits === 'object' &&
          typeof oldOrEdits.source === 'string' &&
          typeof oldOrEdits.flags === 'string',
      );

    let opShape;
    if (Array.isArray(oldOrEdits)) {
      const extra = replacement && typeof replacement === 'object' ? replacement : {};
      opShape = { edits: oldOrEdits, all: Boolean(extra.all), regex: Boolean(extra.regex) };
    } else if (isRegExpLike) {
      if (typeof replacement !== 'string') {
        throw new Error(`replace(${rel}): replacement must be a string`);
      }
      opShape = {
        old: oldOrEdits.source,
        new: replacement,
        regex: true,
        all: oldOrEdits.flags.includes('g') || Boolean(opts?.all),
      };
    } else {
      if (typeof oldOrEdits !== 'string' || oldOrEdits === '') {
        throw new Error(`replace(${rel}): "old" must be a non-empty string, RegExp, or edits array`);
      }
      if (typeof replacement !== 'string') {
        throw new Error(`replace(${rel}): "new" must be a string`);
      }
      opShape = {
        old: oldOrEdits,
        new: replacement,
        all: Boolean(opts?.all),
        regex: Boolean(opts?.regex),
      };
    }

    const { updated, occurrences } = simulateReplaceContent(content, opShape, rel);
    this.#recordWrite(abs, updated, 'replace');
    return occurrences;
  }

  remove(p) {
    this.#chargeOp();
    const abs = this.sandbox.resolveForWrite(this.#hydratePath(p));
    const rel = this.#scrubRel(this.sandbox.rel(abs));
    if (abs === this.sandbox.writeRoot) {
      throw new Error('refusing to delete the working directory itself');
    }
    if (this.#isDirOnDisk(abs)) {
      throw new Error(
        `${rel} is a directory — remove individual files or use the delete op with "recursive": true`,
      );
    }
    if (!this.#existsRead(abs)) {
      throw new Error(`${rel} does not exist`);
    }

    const prevMeta = this.mutations.get(abs);
    const prevStaged = this.files.get(abs);
    if (typeof prevStaged === 'string') {
      this.#chargeBytes(-Buffer.byteLength(prevStaged, 'utf8'));
    }

    if (prevMeta?.action === 'created') {
      this.files.set(abs, TOMBSTONE);
      this.mutations.delete(abs);
    } else {
      let beforeLines = prevMeta?.beforeLines ?? 0;
      if (!prevMeta && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
        try {
          beforeLines = fs.readFileSync(abs, 'utf8').split('\n').length;
        } catch {
          beforeLines = 0;
        }
      }
      this.files.set(abs, TOMBSTONE);
      this.mutations.set(abs, { action: 'deleted', beforeLines });
    }
    return rel;
  }

  move(from, to, opts = {}) {
    this.#chargeOp();
    const fromAbs = this.sandbox.resolveForWrite(this.#hydratePath(from));
    const toAbs = this.sandbox.resolveForWrite(this.#hydratePath(to));
    if (fromAbs === toAbs) throw new Error('move: "from" and "to" are the same path');
    if (fromAbs === this.sandbox.writeRoot) {
      throw new Error('refusing to move the working directory itself');
    }
    const overwrite = Boolean(opts?.overwrite);
    if (this.#existsRead(toAbs) && !overwrite) {
      throw new Error(
        `${this.#scrubRel(this.sandbox.rel(toAbs))} already exists — pass { overwrite: true } to replace it`,
      );
    }
    const content = this.#readTextAt(fromAbs);
    this.remove(from);
    this.#recordWrite(toAbs, content, 'write');
    return this.#scrubRel(this.sandbox.rel(toAbs));
  }

  fileset(patternOrPaths, root = '.') {
    const initial = Array.isArray(patternOrPaths)
      ? patternOrPaths.map((p) => this.#scrubRel(this.sandbox.rel(this.sandbox.resolveForRead(this.#hydratePath(p)))))
      : this.glob(patternOrPaths, root);

    const isRe = (x) =>
      x instanceof RegExp ||
      Boolean(x && typeof x === 'object' && typeof x.source === 'string' && typeof x.flags === 'string');

    const wrap = (paths) => ({
      paths: () => [...paths],
      get length() {
        return paths.length;
      },
      filter: (fn) => wrap(paths.filter((p) => fn(p, this.read(p)))),
      containing: (needle, opts = {}) => {
        if (isRe(needle)) {
          const flags = needle.flags.replace('g', '');
          const re = new RegExp(needle.source, flags);
          return wrap(paths.filter((p) => re.test(this.read(p))));
        }
        if (opts?.regex) {
          const re = new RegExp(String(needle));
          return wrap(paths.filter((p) => re.test(this.read(p))));
        }
        const s = String(needle);
        return wrap(paths.filter((p) => this.read(p).includes(s)));
      },
      map: (fn) => paths.map((p) => fn(p, this.read(p))),
      readAll: () => paths.map((p) => ({ path: p, content: this.read(p) })),
      replace: (oldOrEdits, replacement, opts = {}) => {
        return runReplace(paths, oldOrEdits, replacement, opts, false);
      },
      replaceAll: (oldOrPattern, replacement, opts = {}) => {
        return runReplace(paths, oldOrPattern, replacement, opts, true);
      },
    });

    const attachFluent = (out, scopePaths, touchedSet, totalOccurrences) => {
      const define = (name, fn) =>
        Object.defineProperty(out, name, { value: fn, enumerable: false, configurable: true });
      define('paths', () => [...touchedSet]);
      define('containing', (needle, opts) => wrap(scopePaths).containing(needle, opts));
      define('filter', (fn) => wrap(scopePaths).filter(fn));
      define('map', (fn) => wrap(scopePaths).map(fn));
      define('readAll', () => wrap(scopePaths).readAll());
      define('replace', (old2, new2, opts2 = {}) =>
        runReplace(scopePaths, old2, new2, opts2, false, touchedSet, totalOccurrences),
      );
      define('replaceAll', (old2, new2, opts2 = {}) =>
        runReplace(scopePaths, old2, new2, opts2, true, touchedSet, totalOccurrences),
      );
      return out;
    };

    const runReplace = (
      scopePaths,
      oldOrPattern,
      replacement,
      opts = {},
      isAll = false,
      priorTouched = null,
      priorOccurrences = 0,
    ) => {
      const touchedSet = new Set(priorTouched || []);
      let stepFiles = 0;
      let occurrences = priorOccurrences;
      for (const p of scopePaths) {
        if (isAll) {
          const text = this.read(p);
          const matches = isRe(oldOrPattern)
            ? new RegExp(oldOrPattern.source, oldOrPattern.flags.replace('g', '')).test(text)
            : opts?.regex
              ? new RegExp(String(oldOrPattern)).test(text)
              : text.includes(String(oldOrPattern));
          if (!matches) continue;
          occurrences += this.replace(p, oldOrPattern, replacement, { ...opts, all: true });
          stepFiles++;
          touchedSet.add(p);
        } else {
          const n = this.replace(p, oldOrPattern, replacement, opts);
          occurrences += n;
          if (n > 0) touchedSet.add(p);
        }
      }
      const filesCount = priorTouched ? touchedSet.size : isAll ? stepFiles : scopePaths.length;
      const out = { files: filesCount, occurrences };
      return attachFluent(out, scopePaths, touchedSet, occurrences);
    };

    return wrap(initial);
  }

  readAll(patternOrPaths = '**/*', root = '.') {
    if (Array.isArray(patternOrPaths)) {
      return this.fileset(patternOrPaths, root).readAll();
    }
    const pat = String(patternOrPaths ?? '**/*').trim() || '**/*';
    if (pat === '.' || pat === './') {
      return this.fileset('**/*', root).readAll();
    }
    if (!/[*?[\]{}]/.test(pat)) {
      const abs = this.sandbox.resolveForRead(this.#hydratePath(pat));
      if (this.#isDirOnDisk(abs)) {
        return this.fileset('**/*', pat).readAll();
      }
      if (this.#existsRead(abs)) {
        return this.fileset([pat], root).readAll();
      }
      return this.fileset('**/*', pat).readAll();
    }
    return this.fileset(pat, root).readAll();
  }
}

function cleanVmError(err, code = '') {
  const msg = err?.message || String(err);
  const stack = String(err?.stack || '');
  const m = stack.match(/baffle-tx\.js:(\d+)/);
  const line = m ? Math.max(1, Number(m[1]) - 2) : null;
  const srcLine = line && code ? String(code).split(/\r?\n/)[line - 1] || '' : String(code || '');
  const hint =
    /\.(?:filter|map|forEach|find|some|every|reduce)\s+is not a function/.test(msg) && /\bread\s*\(/.test(srcLine || msg)
      ? ' (hint: read(path) returns a single string — use read(path).split(/\\r?\\n/) or readLines(path) for an array of lines)'
      : '';
  if (line !== null) {
    return `line ${line}: ${msg}${hint}`;
  }
  return `${msg}${hint}`;
}

export function evaluateBfTx(op, ctx) {
  const staged = new StagedFS({
    sandbox: ctx.sandbox,
    sanitizer: ctx.sanitizer || null,
    vault: ctx.vault || null,
    allowSecretWrite: Boolean(ctx.cfg?.allowSecretWrite),
    initialOverlay: ctx.initialOverlay,
    initialPending: ctx.initialPending,
  });

  const logs = [];
  const logFn = (...args) => {
    if (logs.length < MAX_LOG_LINES) {
      logs.push(args.map(formatValue).join(' '));
    }
  };

  let stateObj = ctx.txState || {};
  if (ctx.dryRun) {
    try {
      stateObj = structuredClone(stateObj);
    } catch {
      stateObj = { ...stateObj };
    }
  }

  const sandboxGlobals = {
    read: (p, lines) => staged.read(p, lines),
    readLines: (p, lines) => staged.read(p, lines).split(/\r?\n/),
    readAll: (patternOrPaths, root) => staged.readAll(patternOrPaths, root),
    exists: (p) => staged.exists(p),
    list: (p) => staged.list(p),
    glob: (pattern, root) => staged.glob(pattern, root),
    grep: (pattern, opts) => staged.grep(pattern, opts),
    write: (p, text, opts) => staged.write(p, text, opts),
    replace: (p, oldOrEdits, replacement, opts) =>
      staged.replace(p, oldOrEdits, replacement, opts),
    remove: (p) => staged.remove(p),
    move: (from, to, opts) => staged.move(from, to, opts),
    fileset: (patternOrPaths, root) => staged.fileset(patternOrPaths, root),
    preview: (val, maxChars = 1000) => {
      const s = formatValue(val);
      return s.length <= maxChars
        ? s
        : `${sliceCodePoints(s, maxChars)}… (${s.length} chars total)`;
    },
    state: stateObj,
    log: logFn,
    console: Object.freeze({
      log: logFn,
      info: logFn,
      warn: logFn,
      error: logFn,
    }),
  };

  const vmContext = vm.createContext(sandboxGlobals, {
    codeGeneration: { strings: false, wasm: false },
  });

  let body = String(op.code ?? '');
  if (op.allowImplicitReturn && !/\breturn\b/.test(body) && !body.includes('\n')) {
    const trimmed = body.trim().replace(/;+\s*$/, '');
    if (trimmed) {
      try {
        new vm.Script(`'use strict';\n(\n${trimmed}\n)`, { filename: 'baffle-tx-expr.js' });
        body = `return (${trimmed});`;
      } catch {
        /* statement rather than expression */
      }
    }
  }

  const makeWrapped = (src) => `'use strict';\n(function() {\n${src}\n})()`;
  let script;
  let repairedCode;
  try {
    script = new vm.Script(makeWrapped(body), { filename: 'baffle-tx.js' });
  } catch (err) {
    const candidate = repairDoubleEscapedRegexLiterals(body);
    if (candidate !== body) {
      try {
        script = new vm.Script(makeWrapped(candidate), { filename: 'baffle-tx.js' });
        body = candidate;
        repairedCode = candidate;
      } catch {
        throw new Error(`tx syntax error: ${err.message}`, { cause: err });
      }
    } else {
      throw new Error(`tx syntax error: ${err.message}`, { cause: err });
    }
  }

  const timeout = ctx.txTimeoutMs || ctx.cfg?.txTimeoutMs || DEFAULT_TIMEOUT_MS;
  let rawReturn;
  try {
    rawReturn = script.runInContext(vmContext, { timeout });
  } catch (err) {
    throw new Error(cleanVmError(err, body), { cause: err });
  }

  if (rawReturn && typeof rawReturn.then === 'function') {
    throw new Error(
      'tx scripts are synchronous: all helpers (read, glob, grep, write, replace, fileset) return directly without await',
    );
  }

  return { staged, rawReturn, logs, ...(repairedCode ? { repairedCode } : {}) };
}

const REGEX_PREFIX_KEYWORDS = new Set([
  'return',
  'throw',
  'case',
  'typeof',
  'void',
  'delete',
  'in',
  'of',
  'instanceof',
  'new',
  'yield',
  'await',
  'else',
  'do',
]);

function tryScanStandardRegex(src, startIdx) {
  const n = src.length;
  let i = startIdx + 1;
  let inClass = false;
  while (i < n) {
    const ch = src[i];
    if (ch === '\n' || ch === '\r') return null;
    if (ch === '\\') {
      if (i + 1 >= n || src[i + 1] === '\n' || src[i + 1] === '\r') return null;
      i += 2;
      continue;
    }
    if (ch === '[') {
      inClass = true;
      i++;
      continue;
    }
    if (ch === ']' && inClass) {
      inClass = false;
      i++;
      continue;
    }
    if (ch === '/' && !inClass) {
      const pattern = src.slice(startIdx + 1, i);
      let fEnd = i + 1;
      while (fEnd < n && /[A-Za-z]/.test(src[fEnd])) fEnd++;
      const flags = src.slice(i + 1, fEnd);
      const nextCh = fEnd < n ? src[fEnd] : '';
      // If a stray `\` or identifier/slash immediately follows `/flags`, `\\/` prematurely terminated the literal!
      if (nextCh === '\\' || nextCh === '/' || /[A-Za-z0-9_$]/.test(nextCh)) {
        return null;
      }
      try {
        new RegExp(pattern, flags);
        return { endIdx: fEnd, raw: src.slice(startIdx, fEnd) };
      } catch {
        return null;
      }
    }
    i++;
  }
  return null;
}

function tryScanDoubleEscapedRegex(src, startIdx) {
  const n = src.length;
  let i = startIdx + 1;
  let inClass = false;
  let sawDoubleEscape = false;
  let pat = '';

  while (i < n) {
    const ch = src[i];
    if (ch === '\n' || ch === '\r') return null;
    if (ch === '\\') {
      if (i + 1 < n && src[i + 1] === '\\') {
        sawDoubleEscape = true;
        const escapedNext = i + 2 < n ? src[i + 2] : '';
        if (escapedNext && escapedNext !== '\n' && escapedNext !== '\r') {
          // `\\/` or `\\(` or `\\[`: unescape one level AND treat `escapedNext` as escaped inside the regex!
          if (escapedNext === '\\' && i + 3 < n && src[i + 3] === '\\') {
            // 4 backslashes `\\\\` -> literal escaped backslash `\\`
            pat += '\\\\';
            i += 4;
            continue;
          }
          pat += '\\' + escapedNext;
          i += 3;
          continue;
        }
      }
      if (i + 1 >= n || src[i + 1] === '\n' || src[i + 1] === '\r') return null;
      pat += src.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (ch === '[') {
      inClass = true;
      pat += ch;
      i++;
      continue;
    }
    if (ch === ']' && inClass) {
      inClass = false;
      pat += ch;
      i++;
      continue;
    }
    if (ch === '/' && !inClass) {
      if (!sawDoubleEscape || !pat) return null;
      let fEnd = i + 1;
      while (fEnd < n && /[dgimsuvy]/.test(src[fEnd])) fEnd++;
      const flags = src.slice(i + 1, fEnd);
      const nextCh = fEnd < n ? src[fEnd] : '';
      if (/[A-Za-z0-9_$\\]/.test(nextCh)) return null;
      try {
        new RegExp(pat, flags);
        return { endIdx: fEnd, replacement: `/${pat}/${flags}` };
      } catch {
        return null;
      }
    }
    pat += ch;
    i++;
  }
  return null;
}

/**
 * Compile-gated repair for JSON-style double-escaped regex literals inside raw `--baffle:ID--` `tx` payloads
 * (e.g. `/http:\\/\\/127\\.0\\.0\\.1:8010/g` or `/pool\\.query\\s*\\(/g`).
 *
 * Never modifies strings, comments, template literals, or regexes that already compile cleanly.
 */
export function repairDoubleEscapedRegexLiterals(code) {
  const src = String(code ?? '');
  if (!src.includes('\\\\')) return src;

  const n = src.length;
  let out = '';
  let i = 0;
  let canStartRegex = true;

  while (i < n) {
    const ch = src[i];
    const next = i + 1 < n ? src[i + 1] : '';

    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      out += ch;
      i++;
      continue;
    }

    // Line comment
    if (ch === '/' && next === '/') {
      const nl = src.indexOf('\n', i + 2);
      if (nl === -1) {
        out += src.slice(i);
        break;
      }
      out += src.slice(i, nl + 1);
      i = nl + 1;
      continue;
    }

    // Block comment
    if (ch === '/' && next === '*') {
      const end = src.indexOf('*/', i + 2);
      if (end === -1) {
        out += src.slice(i);
        break;
      }
      out += src.slice(i, end + 2);
      i = end + 2;
      continue;
    }

    // Single or double quoted string
    if (ch === "'" || ch === '"') {
      const quote = ch;
      let j = i + 1;
      while (j < n) {
        if (src[j] === '\\') {
          j += 2;
          continue;
        }
        if (src[j] === quote) {
          j++;
          break;
        }
        j++;
      }
      out += src.slice(i, j);
      i = j;
      canStartRegex = false;
      continue;
    }

    // Template literal (skip untouched)
    if (ch === '`') {
      let j = i + 1;
      let depth = 0;
      while (j < n) {
        if (src[j] === '\\') {
          j += 2;
          continue;
        }
        if (src[j] === '$' && src[j + 1] === '{') {
          depth++;
          j += 2;
          continue;
        }
        if (src[j] === '}' && depth > 0) {
          depth--;
          j++;
          continue;
        }
        if (src[j] === '`' && depth === 0) {
          j++;
          break;
        }
        j++;
      }
      out += src.slice(i, j);
      i = j;
      canStartRegex = false;
      continue;
    }

    // Potential regex literal
    if (ch === '/' && canStartRegex) {
      const std = tryScanStandardRegex(src, i);
      if (std) {
        out += std.raw;
        i = std.endIdx;
        canStartRegex = false;
        continue;
      }
      const repaired = tryScanDoubleEscapedRegex(src, i);
      if (repaired) {
        out += repaired.replacement;
        i = repaired.endIdx;
        canStartRegex = false;
        continue;
      }
    }

    // Identifier or keyword
    if (/[A-Za-z_$]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_$]/.test(src[j])) j++;
      const word = src.slice(i, j);
      out += word;
      i = j;
      canStartRegex = REGEX_PREFIX_KEYWORDS.has(word);
      continue;
    }

    // Number literal
    if (/[0-9]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[0-9A-Za-z_.]/.test(src[j])) j++;
      out += src.slice(i, j);
      i = j;
      canStartRegex = false;
      continue;
    }

    // `++` / `--`
    if ((ch === '+' && next === '+') || (ch === '-' && next === '-')) {
      out += ch + next;
      i += 2;
      canStartRegex = false;
      continue;
    }

    out += ch;
    i++;
    canStartRegex = ch !== ')' && ch !== ']';
  }

  return out;
}

export function opBfTx(op, ctx) {
  const { staged, rawReturn, logs } = evaluateBfTx(op, ctx);
  const entries = [];
  const changes = [];

  const hydrateContent = (txt, skipVaultSlugs = null) =>
    ctx.sanitizer
      ? ctx.sanitizer.hydrate(txt, {
          includeVault: Boolean(ctx.vault?.unlocked),
          preserveMissingVault: true,
          skipVaultSlugs,
        })
      : txt;

  for (const rAbs of staged.readAbsPaths) {
    ctx.scenarioRecorder?.recordFileRead?.(rAbs, { via: 'tx' });
  }

  try {
    for (const [abs, meta] of staged.mutations.entries()) {
      const rel = ctx.sandbox.rel(abs);
      ctx.scenarioRecorder?.beforeFileMutation?.(abs);
      if (meta.action === 'deleted') {
        const pre = ctx.journal.snapshot(abs);
        entries.push(ctx.journal.record({ op: 'delete', path: abs, pre }));
        fs.rmSync(abs, { force: true });
        ctx.scenarioRecorder?.afterFileMutation?.(abs, 'deleted', { via: 'tx' });
        changes.push({ path: rel, action: 'deleted', delta: -meta.beforeLines });
      } else {
        const existed = meta.action !== 'created';
        let preExistingVaultSlugs = null;
        if (existed && ctx.vault?.unlocked && fs.existsSync(abs)) {
          try {
            const existingRaw = fs.readFileSync(abs, 'utf8');
            if (existingRaw.includes('@vault:')) {
              preExistingVaultSlugs = new Set(
                [...existingRaw.matchAll(/@vault:([A-Za-z0-9_./-]+)/g)].map((m) => m[1]),
              );
            }
          } catch {
            /* ignore */
          }
        }
        const stagedText = /** @type {string} */ (staged.files.get(abs));
        const diskText = hydrateContent(stagedText, preExistingVaultSlugs);
        const pre = ctx.journal.snapshot(abs);
        entries.push(
          ctx.journal.record({
            op: meta.action === 'replaced' ? 'replace' : 'write',
            path: abs,
            pre,
            existed,
          }),
        );
        Journal.atomicWrite(abs, Buffer.from(diskText, 'utf8'));
        ctx.scenarioRecorder?.afterFileMutation?.(abs, meta.action, { via: 'tx' });
        const afterLines = diskText.split('\n').length;
        changes.push({
          path: rel,
          action: meta.action,
          delta: existed ? afterLines - meta.beforeLines : afterLines,
        });
      }
    }
  } catch (err) {
    ctx.journal.rollback(entries);
    ctx.scenarioRecorder?.rollbackPendingTurnMutations?.();
    throw err;
  }

  let output = undefined;
  let note;
  if (rawReturn !== undefined) {
    const serialized =
      typeof rawReturn === 'string' ? rawReturn : JSON.stringify(rawReturn, null, 2);
    if (serialized && serialized.length > MAX_RETURN_BYTES) {
      output = sliceCodePoints(serialized, MAX_RETURN_BYTES);
      note = `return value truncated at ${MAX_RETURN_BYTES} chars (${serialized.length} total)`;
    } else {
      output = serialized;
    }
  }

  return {
    entries,
    result: {
      opsCount: staged.opsCount,
      changes,
      ...(logs.length ? { logs } : {}),
      ...(output !== undefined ? { output } : {}),
      ...(note ? { note } : {}),
    },
  };
}

/**
 * Atomically persist sentinel-scrubbed `txState` to `<sessionDir>/tx-state.json`
 * so `baffle --resume` restores `state` keys without ever leaking raw secrets/PII to disk.
 * Removes `tx-state.json` when `state` is empty so `/tx --clear-state` stays cleared.
 */
export function saveBaffleTxState(sessionDir, state, sanitizer = null) {
  if (!sessionDir) return { saved: false, reason: 'no-session-dir' };
  const target = path.join(sessionDir, TX_STATE_FILE);
  try {
    const clean =
      state && typeof state === 'object' && !Array.isArray(state)
        ? sanitizeTxStateValue(state)
        : {};
    const keys = clean && typeof clean === 'object' ? Object.keys(clean) : [];
    if (!keys.length) {
      fs.rmSync(target, { force: true });
      return { saved: true, keys: 0 };
    }
    const scrubbed = sanitizer ? sanitizer.scrubValue(clean) : clean;
    const json = JSON.stringify(scrubbed, null, 2) + '\n';
    const bytes = Buffer.byteLength(json, 'utf8');
    if (bytes > MAX_TX_STATE_BYTES) {
      return { saved: false, reason: 'too-large', bytes, maxBytes: MAX_TX_STATE_BYTES };
    }
    Journal.atomicWrite(target, Buffer.from(json, 'utf8'));
    return { saved: true, keys: keys.length, bytes };
  } catch {
    return { saved: false, reason: 'write-error' };
  }
}

/**
 * Restore sentinel-scrubbed `txState` and `txHistory` from a prior session directory
 * (`tx-state.json` + `operator-tx` / `agent-tx` events in `transcript.jsonl`).
 */
export function restoreBaffleTxSession(sessionDir) {
  let state = {};
  if (!sessionDir) return { state, history: [] };
  try {
    const raw = fs.readFileSync(path.join(sessionDir, TX_STATE_FILE), 'utf8');
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      state = parsed;
    }
  } catch {
    /* session predates tx-state.json or had empty state */
  }

  const history = [];
  let seq = 1;
  try {
    const tf = path.join(sessionDir, 'transcript.jsonl');
    if (fs.existsSync(tf)) {
      for (const line of fs.readFileSync(tf, 'utf8').split(/\r?\n/).filter(Boolean)) {
        let ev;
        try {
          ev = JSON.parse(line);
        } catch {
          continue;
        }
        if (ev.type === 'operator-tx') {
          history.push({
            seq: seq++,
            ts: ev.ts ? Date.parse(ev.ts) || Date.now() : Date.now(),
            origin: 'operator',
            code: ev.code || '',
            description: ev.description || null,
            ok: ev.ok !== false,
            ...(ev.durationMs != null ? { durationMs: ev.durationMs } : {}),
            ...(ev.opsCount != null ? { opsCount: ev.opsCount } : {}),
            ...(ev.changes ? { changes: ev.changes } : {}),
            ...(ev.logs ? { logs: ev.logs } : {}),
            ...(ev.output !== undefined ? { output: ev.output } : {}),
            ...(ev.note ? { note: ev.note } : {}),
            ...(ev.error ? { error: ev.error } : {}),
          });
        } else if (ev.type === 'agent-tx') {
          history.push({
            seq: seq++,
            ts: ev.ts ? Date.parse(ev.ts) || Date.now() : Date.now(),
            origin: 'agent',
            ...(ev.turn != null ? { turn: ev.turn } : {}),
            code: ev.code || '',
            description: ev.description || null,
            ok: ev.ok !== false,
            ...(ev.opsCount != null ? { opsCount: ev.opsCount } : {}),
            ...(ev.changes ? { changes: ev.changes } : {}),
            ...(ev.logs ? { logs: ev.logs } : {}),
            ...(ev.output !== undefined ? { output: ev.output } : {}),
            ...(ev.note ? { note: ev.note } : {}),
            ...(ev.error ? { error: ev.error } : {}),
          });
        }
      }
    }
  } catch {
    /* ignore unreadable transcript */
  }

  return { state, history: history.slice(-500) };
}