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
  constructor({ cwd, roDirs = [], ignore = null }) {
    this.writeRoot = fs.existsSync(cwd) ? fs.realpathSync(path.resolve(cwd)) : path.resolve(cwd);
    this.roDirs = roDirs.map((d) => path.resolve(d));
    this.ignore = ignore || BfIgnore.fromDir(this.writeRoot);
  }

  get readRoots() {
    return [this.writeRoot, ...this.roDirs];
  }

  rel(p) {
    const abs = path.resolve(p);
    if (isInside(this.writeRoot, abs)) {
      const r = path.relative(this.writeRoot, abs);
      return r === '' ? '.' : r.split(path.sep).join('/');
    }
    return abs;
  }

  resolveForRead(p, { allowIgnored = false } = {}) {
    if (typeof p !== 'string' || !p.trim()) {
      throw new SandboxError('path must be a non-empty string', 'EPATH');
    }
    const abs = realpathAllowingMissing(path.resolve(this.writeRoot, p));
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
    const abs = realpathAllowingMissing(path.resolve(this.writeRoot, p));
    if (!isInside(this.writeRoot, abs)) {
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