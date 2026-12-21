/**
 * Sandbox, policy, planner and journal (`src/harness/{sandbox,policy,planner,journal}.js`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { Sandbox, BfIgnore, isInside } from '../src/harness/sandbox.js';
import { classifyOp, validateDialDestination, DEFAULT_MANDATE } from '../src/harness/policy.js';
import { planBfBatch, normalizeBfBatch } from '../src/harness/planner.js';
import {
  executeBfBatch,
  formatBfResults,
  collapseCarriageReturns,
  truncateMiddle,
  buildEditSnippet,
} from '../src/harness/executor.js';
import { Journal } from '../src/harness/journal.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { isolatedHome } from './helpers/tmp.js';

const AWS_KEY = ['AKIA', 'ABCDEFGHIJKLMNOP'].join('');
const NANP = ['800', '555', '1234'].join('');

describe('sandbox: realpath jail', () => {
  it('permits writes inside the workspace and rejects escapes', () => {
    const iso = isolatedHome();
    try {
      const sb = new Sandbox({ cwd: iso.work });
      expect(sb.resolveForWrite('nested/a.txt')).toBeTruthy();
      expect(() => sb.resolveForWrite(path.join('..', 'escape.txt'))).toThrow(/writes confined/);
    } finally {
      iso.dispose();
    }
  });

  it('rejects reads outside the workspace', () => {
    const iso = isolatedHome();
    try {
      expect(() => new Sandbox({ cwd: iso.work }).resolveForRead(path.join('..', 'outside.txt'))).toThrow(
        /read denied/,
      );
    } finally {
      iso.dispose();
    }
  });

  it('honours .bfignore-style patterns', () => {
    const iso = isolatedHome();
    try {
      const root = fs.realpathSync(iso.work);
      const sb = new Sandbox({
        cwd: iso.work,
        ignore: new BfIgnore({ root, patterns: ['secret.txt'] }),
      });
      expect(sb.isIgnored(path.join(root, 'secret.txt'))).toBe(true);
      expect(sb.isIgnored(path.join(root, 'public.txt'))).toBe(false);
      expect(() => sb.resolveForWrite('secret.txt')).toThrow(/bfignore/);
    } finally {
      iso.dispose();
    }
  });

  it('computes containment correctly', () => {
    const iso = isolatedHome();
    try {
      expect(isInside(iso.work, path.join(iso.work, 'a', 'b.txt'))).toBe(true);
      expect(isInside(iso.work, iso.work)).toBe(true);
      expect(isInside(iso.work, path.dirname(iso.work))).toBe(false);
    } finally {
      iso.dispose();
    }
  });
});

describe('policy: op classification', () => {
  it('classifies read / write / irreversible ops', () => {
    for (const op of ['read', 'list', 'grep', 'glob', 'voice.status', 'modem.devices']) {
      expect(classifyOp({ op })).toBe('read');
    }
    for (const op of ['write', 'replace', 'delete', 'move', 'voice.dtmf']) {
      expect(classifyOp({ op })).toBe('write');
    }
    for (const op of ['shell', 'voice.call', 'voice.say', 'modem.send']) {
      expect(classifyOp({ op })).toBe('irreversible');
    }
    expect(classifyOp({ op: 'something.unknown' })).toBe('write');
  });

  it('treats a commit-pattern click as irreversible', () => {
    expect(classifyOp({ op: 'browse.click', target: 'Confirm cancellation' })).toBe('irreversible');
    expect(classifyOp({ op: 'browse.click', target: 'Next page' })).toBe('write');
  });
});

describe('policy: NANP toll-fraud guard', () => {
  it('accepts valid NANP spellings', () => {
    for (const n of [`+1${NANP}`, `1${NANP}`, NANP, '+1 800 555 1234']) {
      const res = validateDialDestination(n);
      expect(res.ok).toBe(true);
      expect(res.normalized).toBe(`1${NANP}`);
    }
  });

  it('blocks international, premium-rate and malformed destinations', () => {
    const intl = validateDialDestination('+442079460958');
    expect(intl.ok).toBe(false);
    expect(intl.reason).toMatch(/NANP-only/);
    expect(validateDialDestination('9005551234').reason).toMatch(/premium-rate/);
    expect(validateDialDestination('1234').ok).toBe(false);
    expect(validateDialDestination('').ok).toBe(false);
  });

  it('allows the echo test and loopback SIP URIs only', () => {
    expect(validateDialDestination('4443').ok).toBe(true);
    expect(validateDialDestination('*43').ok).toBe(true);
    expect(validateDialDestination('sip:echo@127.0.0.1:5060').ok).toBe(true);
    expect(validateDialDestination('sip:agent@evil.example.com').ok).toBe(false);
  });

  it('carries a zero-spend, decline-all default mandate', () => {
    expect(DEFAULT_MANDATE.spendAuthorityUsd).toBe(0);
    expect(DEFAULT_MANDATE.retentionOffers).toBe('decline_all');
    expect(DEFAULT_MANDATE.nanpOnly).toBe(true);
    expect(DEFAULT_MANDATE.requireDisclosure).toBe(true);
  });
});

describe('planner: pre-flight validation', () => {
  const ctx = (sandbox) => ({
    sandbox,
    sanitizer: new SentinelSanitizer({ level: 'pii' }),
    vault: null,
    cfg: {},
  });

  it('accepts a valid read-only batch', () => {
    const iso = isolatedHome();
    try {
      fs.writeFileSync(path.join(iso.work, 'a.js'), 'export const a = 1;\n');
      const plan = planBfBatch([{ op: 'read', path: 'a.js' }], ctx(new Sandbox({ cwd: iso.work })));
      expect(plan.errors).toHaveLength(0);
    } finally {
      iso.dispose();
    }
  });

  it('rejects unknown ops and missing required fields at normalize time', () => {
    const unknown = normalizeBfBatch([{ op: 'teleport' }]);
    expect(unknown.errors).toHaveLength(1);
    expect(unknown.errors[0].message).toMatch(/unknown op/);

    const missing = normalizeBfBatch([{ op: 'write', path: 'x.txt' }]);
    expect(missing.errors).toHaveLength(1);
    expect(missing.errors[0].message).toMatch(/requires "text"/);

    const extra = normalizeBfBatch([{ op: 'read', path: 'a.js', bogus: 1 }]);
    expect(extra.errors[0].message).toMatch(/unknown field "bogus"/);

    expect(normalizeBfBatch([{ op: 'replace', path: 'a.js', old: 'x' }]).errors[0].message).toMatch(
      /requires non-empty "old" & "new"/,
    );
  });

  it('rejects writes that escape the workspace', () => {
    const iso = isolatedHome();
    try {
      const sb = new Sandbox({ cwd: iso.work });
      const plan = planBfBatch(
        [{ op: 'write', path: path.join('..', 'outside.txt'), text: 'x' }],
        ctx(sb),
      );
      expect(plan.errors).toHaveLength(1);
    } finally {
      iso.dispose();
    }
  });

  it('blocks raw credentials written to disk (xorl guard)', () => {
    const iso = isolatedHome();
    try {
      const plan = planBfBatch(
        [{ op: 'write', path: 'cfg.txt', text: `AWS=${AWS_KEY}` }],
        ctx(new Sandbox({ cwd: iso.work })),
      );
      expect(plan.errors).toHaveLength(1);
      expect(plan.errors[0].message).toMatch(/Blocked raw credential write/);
    } finally {
      iso.dispose();
    }
  });
});

describe('journal: snapshot and atomic write', () => {
  it('snapshots a file before mutation', () => {
    const iso = isolatedHome();
    try {
      const file = path.join(iso.work, 'a.txt');
      fs.writeFileSync(file, 'original');
      const snap = new Journal({ dir: iso.work }).snapshot(file);
      expect(fs.readFileSync(snap, 'utf8')).toBe('original');
      fs.writeFileSync(file, 'mutated');
      expect(fs.readFileSync(snap, 'utf8')).toBe('original');
    } finally {
      iso.dispose();
    }
  });

  it('writes atomically and records relative metadata only', () => {
    const iso = isolatedHome();
    try {
      const file = path.join(iso.work, 'out', 'b.txt');
      Journal.atomicWrite(file, 'payload');
      expect(fs.readFileSync(file, 'utf8')).toBe('payload');

      const journal = new Journal({ dir: iso.work });
      const entry = journal.record({ op: 'write', path: 'out/b.txt', bytes: 7 });
      expect(entry.op).toBe('write');
      expect(entry.ts).toMatch(/^\d{4}-\d{2}-\d{2}T/);

      const logged = fs.readFileSync(path.join(iso.work, 'journal.jsonl'), 'utf8');
      expect(logged).toContain('out/b.txt');
      expect(logged).not.toContain('payload');
    } finally {
      iso.dispose();
    }
  });
});

describe('oppi-inspired harness ergonomics: aliases, CR collapse, middle truncation, and replace diff snippets', () => {
  it('normalizes cross-harness op and field aliases in normalizeBfBatch', () => {
    const norm = normalizeBfBatch([
      { op: 'read_file', file_path: 'src/a.js', offset: 10, limit: 20 },
      { op: 'write_file', filePath: 'src/b.js', content: 'export const x = 1;\n', overwrite: true },
      {
        op: 'edit',
        file_path: 'src/a.js',
        edits: [{ oldText: 'foo', newText: 'bar', replaceAll: true }],
      },
      { op: 'bash', script: 'echo ok', workdir: 'src' },
    ]);
    expect(norm.errors).toEqual([]);
    expect(norm.ops).toEqual([
      { op: 'read', path: 'src/a.js', lines: [10, 29] },
      { op: 'write', path: 'src/b.js', text: 'export const x = 1;\n', overwrite: true },
      { op: 'replace', path: 'src/a.js', edits: [{ old: 'foo', new: 'bar', all: true }] },
      { op: 'shell', cmd: 'echo ok', cwd: 'src' },
    ]);
  });

  it('collapses CR progress bars and middle-truncates keeping 1/3 head + 2/3 tail', () => {
    expect(collapseCarriageReturns('\r10%\r50%\r100%\ndone')).toBe('100%\ndone');
    const long = [
      'HEAD_MARKER: compiler error 1',
      ...Array.from({ length: 300 }, (_, i) => `filler line ${i}`),
      'TAIL_MARKER: test summary failed',
    ].join('\n');
    const t = truncateMiddle(long, 500, '/tmp/full.log');
    expect(t.truncated).toBe(true);
    expect(t.text).toContain('HEAD_MARKER: compiler error 1');
    expect(t.text).toContain('TAIL_MARKER: test summary failed');
    expect(t.text).toContain('/tmp/full.log');
  });

  it('emits a line-numbered context diff snippet for replace and readable shell output in formatBfResults', async () => {
    const iso = isolatedHome();
    try {
      const target = path.join(iso.work, 'calc.js');
      fs.writeFileSync(target, 'function add(a, b) {\n  return a - b;\n}\n');
      const sb = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: path.join(iso.home, 'sess') });
      const sanitizer = new SentinelSanitizer({ level: 'pii' });

      const { ops } = normalizeBfBatch([
        { op: 'edit', file_path: 'calc.js', old_string: '  return a - b;', new_string: '  return a + b;' },
      ]);
      const outcome = await executeBfBatch(ops, {
        sandbox: sb,
        journal,
        sanitizer,
        cfg: {},
        approve: async () => ({ allow: true }),
      });

      expect(outcome.status).toBe('ok');
      expect(outcome.results[0].result.snippet).toContain('- 2 |   return a - b;');
      expect(outcome.results[0].result.snippet).toContain('+ 2 |   return a + b;');

      const formatted = formatBfResults(outcome);
      expect(formatted).toContain('[0] replace: calc.js replaced (1x, +0 lines)');
      expect(formatted).toContain('- 2 |   return a - b;');
      expect(formatted).toContain('+ 2 |   return a + b;');

      expect(buildEditSnippet('a\nb\n', 'a\nb\n')).toBe('');
    } finally {
      iso.dispose();
    }
  });
});