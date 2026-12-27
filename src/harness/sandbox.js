/**
 * Realpath-Verified Path Jail & `.bfignore` Filter (`src/harness/sandbox.js`).
 */
import fs from 'node:fs';
import path from 'node:path';
import picomatch from 'picomatch';

const WIN = process.platform === 'win32';

export const DEFAULT_IGNORE_PATTERNS = [
  'node_modules',
  '.git',
  '.baffle',
  '.davai',
  '.env',
  '.env.*',
  'vault.enc',
  'keymap.enc',
  'dist',
  'build',
  'coverage',
  '.venv',
  '__pycache__',
  '*.pyc',
  'package-lock.json',
  '.DS_Store',
];

export class SandboxError extends Error {
  constructor(message, code = 'EJAIL') {
    super(message);
    this.name = 'SandboxError';
    this.code = code;
  }
}

function canonical(p) {
  let out = path.resolve(p);
  if (WIN) {
    out = out.replace(/^\\\\\?\\(UNC\\)?/, (_, unc) => (unc ? '\\\\' : ''));
    out = out.toLowerCase();
  }
  return out;
}

export function isInside(parent, child) {
  const p = canonical(parent);
  const c = canonical(child);
  if (c === p) return true;
  const withSep = p.endsWith(path.sep) ? p : p + path.sep;
  return c.startsWith(withSep);
}

function realpathAllowingMissing(target) {
  let current = path.resolve(target);
  const tail = [];
  for (let i = 0; i < 4096; i++) {
    try {
      const real = fs.realpathSync(current);
      return tail.length ? path.join(real, ...tail.reverse()) : real;
    } catch (err) {
      if (err.code !== 'ENOENT') throw err;
      const parent = path.dirname(current);
      if (parent === current) return path.resolve(target);
      tail.push(path.basename(current));
      current = parent;
    }
  }
  return path.resolve(target);
}

function buildMatcher(patterns) {
  if (!patterns.length) return () => false;
  const globs = [];
  for (const raw of patterns) {
    let p = raw.replace(/\\/g, '/').replace(/\/+$/, '');
    if (!p) continue;
    if (p.startsWith('/')) {
      p = p.slice(1);
      globs.push(p, `${p}/**`);
    } else if (p.includes('/')) {
      globs.push(p, `${p}/**`);
    } else {
      globs.push(p, `**/${p}`, `**/${p}/**`, `${p}/**`);
    }
  }
  const isMatch = picomatch(globs, { dot: true, nocase: WIN });
  return (candidate) => isMatch(candidate);
}

export class BfIgnore {
  constructor({ root, patterns = [], useDefaults = true }) {
    this.root = root;
    const all = [...(useDefaults ? DEFAULT_IGNORE_PATTERNS : []), ...patterns];
    const positive = [];
    const negations = [];
    for (const raw of all) {
      const p = raw.trim();
      if (!p || p.startsWith('#')) continue;
      if (p.startsWith('!')) negations.push(p.slice(1));
      else positive.push(p);
    }
    this.matcher = buildMatcher(positive);
    this.unmatcher = negations.length ? buildMatcher(negations) : null;
  }

  static fromDir(root) {
    const patterns = [];
    for (const name of ['.bfignore', '.daignore']) {
      try {
        patterns.push(...fs.readFileSync(path.join(root, name), 'utf8').split(/\r?\n/));
      } catch {
        /* optional */
      }
    }
    return new BfIgnore({ root, patterns });
  }

  isIgnored(rel) {
    if (!rel || rel === '.') return false;
    const norm = rel.replace(/\\/g, '/').replace(/^\.\//, '');
    if (this.unmatcher && this.unmatcher(norm)) return false;
    return this.matcher(norm);
  }
}

export class Sandbox {
  constructor({ cwd, extraWriteDirs = [], roDirs = [], ignore = null, virtualPosixRoots = null }) {
    this.writeRoot = fs.existsSync(cwd) ? fs.realpathSync(path.resolve(cwd)) : path.resolve(cwd);
    const seenWrite = new Set([canonical(this.writeRoot)]);
    this.extraWriteRoots = [];
    const addExtraWrite = (d) => {
      if (typeof d !== 'string' || !d.trim() || !fs.existsSync(d)) return;
      const resolved = fs.realpathSync(path.resolve(d));
      const key = canonical(resolved);
      if (!seenWrite.has(key)) {
        seenWrite.add(key);
        this.extraWriteRoots.push(resolved);
      }
    };
    for (const d of extraWriteDirs || []) addExtraWrite(d);

    this.roDirs = roDirs.map((d) => (fs.existsSync(d) ? fs.realpathSync(path.resolve(d)) : path.resolve(d)));

    // Optional container POSIX path virtualization (used by `baffle forge ut-bench` when mirroring a Linux
    // container's `/workdir`, `/app`, `/home/user/input`, `/data`, or `/etc` onto a Windows/macOS/Linux host temp dir):
    this.virtualPosixMounts = [];
    if (virtualPosixRoots && typeof virtualPosixRoots === 'object') {
      const entries = Array.isArray(virtualPosixRoots) ? virtualPosixRoots : Object.entries(virtualPosixRoots);
      for (const [rawPosix, rawHost, opts] of entries) {
        if (typeof rawPosix !== 'string' || !rawPosix.startsWith('/') || typeof rawHost !== 'string' || !rawHost) {
          continue;
        }
        const posixPrefix = rawPosix.length > 1 ? rawPosix.replace(/\/+$/, '') : '/';
        const hostRoot = fs.existsSync(rawHost) ? fs.realpathSync(path.resolve(rawHost)) : path.resolve(rawHost);
        const readOnly = Boolean(opts?.readOnly);
        this.virtualPosixMounts.push({ posixPrefix, hostRoot, readOnly });
        if (readOnly) {
          this.roDirs.push(hostRoot);
        } else {
          addExtraWrite(hostRoot);
        }
      }
      // Longest POSIX prefix matches first (e.g. `/app/data` before `/app` before `/`)
      this.virtualPosixMounts.sort((a, b) => b.posixPrefix.length - a.posixPrefix.length);
    }

    this.ignore = ignore || BfIgnore.fromDir(this.writeRoot);
  }

  #translateVirtualPath(p) {
    if (!this.virtualPosixMounts.length || typeof p !== 'string') return p;
    const trimmed = p.trim();
    if (!trimmed) return p;
    let posixTarget = trimmed.replace(/\\/g, '/');
    if (!posixTarget.startsWith('/')) {
      const cwdMount = this.virtualPosixMounts.find((m) => m.hostRoot === this.writeRoot && m.posixPrefix !== '/');
      if (!cwdMount) return p;
      posixTarget = path.posix.join(cwdMount.posixPrefix, posixTarget);
    }
    const normPosix = path.posix.normalize(posixTarget);
    for (const m of this.virtualPosixMounts) {
      if (m.posixPrefix === '/') {
        const sub = normPosix.replace(/^\/+/, '');
        return sub ? path.join(m.hostRoot, ...sub.split('/')) : m.hostRoot;
      }
      if (normPosix === m.posixPrefix) return m.hostRoot;
      if (normPosix.startsWith(m.posixPrefix + '/')) {
        const sub = normPosix.slice(m.posixPrefix.length + 1);
        return sub ? path.join(m.hostRoot, ...sub.split('/')) : m.hostRoot;
      }
    }
    return p;
  }

  get writeRoots() {
    return [this.writeRoot, ...this.extraWriteRoots];
  }

  get readRoots() {
    return [...this.writeRoots, ...this.roDirs];
  }

  rel(p) {
    const abs = realpathAllowingMissing(path.resolve(p));
    if (isInside(this.writeRoot, abs)) {
      const r = path.relative(this.writeRoot, abs);
      return r === '' ? '.' : r.split(path.sep).join('/');
    }
    for (const m of this.virtualPosixMounts) {
      if (isInside(m.hostRoot, abs)) {
        const r = path.relative(m.hostRoot, abs).split(path.sep).join('/');
        if (!r) return m.posixPrefix;
        return m.posixPrefix === '/' ? `/${r}` : `${m.posixPrefix}/${r}`;
      }
    }
    return abs;
  }

  resolveForRead(p, { allowIgnored = false } = {}) {
    if (typeof p !== 'string' || !p.trim()) {
      throw new SandboxError('path must be a non-empty string', 'EPATH');
    }
    const translated = this.#translateVirtualPath(p);
    const abs = realpathAllowingMissing(path.resolve(this.writeRoot, translated));
    if (!this.readRoots.some((root) => isInside(root, abs))) {
      throw new SandboxError(`read denied: ${this.rel(abs)} is outside workspace and BF_RO_DIRS`);
    }
    if (!allowIgnored && this.isIgnored(abs)) {
      throw new SandboxError(`read denied: ${this.rel(abs)} is excluded by .bfignore`, 'EIGNORED');
    }
    return abs;
  }

  resolveForWrite(p) {
    if (typeof p !== 'string' || !p.trim()) {
      throw new SandboxError('path must be a non-empty string', 'EPATH');
    }
    const translated = this.#translateVirtualPath(p);
    const abs = realpathAllowingMissing(path.resolve(this.writeRoot, translated));
    if (!this.writeRoots.some((root) => isInside(root, abs))) {
      throw new SandboxError(`write denied: ${this.rel(abs)} — writes confined to working directory`);
    }
    if (this.isIgnored(abs)) {
      throw new SandboxError(`write denied: ${this.rel(abs)} is excluded by .bfignore`, 'EIGNORED');
    }
    return abs;
  }

  isIgnored(abs) {
    if (!this.ignore || !isInside(this.writeRoot, abs)) return false;
    const rel = path.relative(this.writeRoot, abs).split(path.sep).join('/');
    if (!rel || rel.startsWith('..')) return false;
    return this.ignore.isIgnored(rel);
  }
}