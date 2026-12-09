/**
 * `baffle doctor --fix` approval gate + probe hardening (`src/doctor.js`).
 *
 * The security property under test is that a fix command NEVER executes without an explicit
 * `y`: not when stdin is a pipe, not when the prompt is closed early, not by default.
 */
import { describe, it, expect } from 'vitest';
import { Writable, Readable } from 'node:stream';
import path from 'node:path';
import { runDoctor, formatDoctorReport, applyFixes } from '../src/doctor.js';
import { runDoctorCli } from '../bin/baffle.js';
import { isolatedHome } from './helpers/tmp.js';

function capture() {
  const chunks = [];
  const stream = new Writable({
    write(chunk, _enc, cb) {
      chunks.push(chunk.toString());
      cb();
    },
  });
  stream.text = () => chunks.join('');
  return stream;
}

const fakeFix = (id, command = 'node', args = ['-e', 'process.exit(0)']) => ({
  id,
  fix: { label: `test fix for ${id}`, command, args },
});

describe('doctor: probe hardening', () => {
  it('reports an inconclusive probe as warn, never as a blocking failure', async () => {
    const iso = isolatedHome();
    try {
      const rep = await runDoctor({
        cwd: iso.work,
        home: iso.home,
        skipModal: true,
        // Simulate an instrumentation failure: every binary probe explodes.
        binProbe: () => {
          throw new Error('probe exploded');
        },
      });
      const audio = rep.checks.find((c) => c.id === 'audio');
      expect(audio.status).toBe('warn');
      expect(audio.detail).toMatch(/probe could not complete/);
      // The whole report must not be poisoned by our own instrumentation.
      expect(rep.ok).toBe(true);
    } finally {
      iso.dispose();
    }
  });

  it('reports which playback backend will actually be used', async () => {
    const iso = isolatedHome();
    try {
      const rep = await runDoctor({
        cwd: iso.work,
        home: iso.home,
        skipModal: true,
        binProbe: (bin) => bin === 'ffplay' || bin === 'ffmpeg',
      });
      const audio = rep.checks.find((c) => c.id === 'audio');
      expect(audio.status).toBe('ok');
      expect(audio.detail).toContain('playback backend=ffplay');
      expect(audio.fix).toBeUndefined();
    } finally {
      iso.dispose();
    }
  });

  it('attaches a fix descriptor only when audio is unhealthy and advertises --fix even when ok=true', async () => {
    const iso = isolatedHome();
    try {
      const rep = await runDoctor({
        cwd: iso.work,
        home: iso.home,
        skipModal: true,
        binProbe: () => false,
      });
      const audio = rep.checks.find((c) => c.id === 'audio');
      expect(audio.status).toBe('warn');
      expect(audio.fix).toBeTruthy();
      expect(audio.fix.command).toBeTruthy();
      expect(Array.isArray(audio.fix.args)).toBe(true);
      const rendered = formatDoctorReport(rep);
      expect(rendered).toContain('re-run with `baffle doctor --fix`');

      const cryptoCheck = rep.checks.find((c) => c.id === 'crypto');
      expect(cryptoCheck.detail).not.toContain('·  (');
    } finally {
      iso.dispose();
    }
  });

  it(
    'exits non-zero on `doctor --fix` when blocking failures remain after skipping fixes',
    async () => {
      const iso = isolatedHome();
      try {
        const out = capture();
        const missingDir = path.join(iso.root, 'missing-cwd');
        const code = await runDoctorCli(['--fix', '-C', missingDir], {
          stdout: out,
          stdin: Readable.from([]),
        });
        expect(code).toBe(1);
      } finally {
        iso.dispose();
      }
    },
    15_000,
  );
});

describe('doctor --fix: approval gate', () => {
  it('never runs a command when stdin is not a TTY', async () => {
    const out = capture();
    const results = await applyFixes([fakeFix('x')], {
      stdout: out,
      stdin: Readable.from(['y\n']),
      interactive: false,
    });
    expect(results).toHaveLength(1);
    expect(results[0].ran).toBe(false);
    expect(results[0].skippedReason).toMatch(/non-interactive/);
    expect(out.text()).toContain('skipped: not a TTY');
  });

  it('skips when the operator answers anything other than y', async () => {
    for (const answer of ['n\n', '\n', 'yes\n', 'Y E S\n', 'no\n']) {
      const out = capture();
      const results = await applyFixes([fakeFix('x')], {
        stdout: out,
        stdin: Readable.from([answer]),
        interactive: true,
      });
      expect(results[0].ran).toBe(false);
      expect(results[0].skippedReason).toBe('declined');
    }
  });

  it('skips when the prompt stream ends without an answer', async () => {
    const out = capture();
    const results = await applyFixes([fakeFix('x')], {
      stdout: out,
      stdin: Readable.from([]),
      interactive: true,
    });
    expect(results[0].ran).toBe(false);
  });

  it('runs only on a literal y and reports the exit code', async () => {
    const out = capture();
    const results = await applyFixes([fakeFix('x')], {
      stdout: out,
      stdin: Readable.from(['y\n']),
      interactive: true,
    });
    expect(results[0].ran).toBe(true);
    expect(results[0].exitCode).toBe(0);
  });

  it('surfaces a non-zero exit code instead of pretending success', async () => {
    const out = capture();
    const results = await applyFixes(
      [{ id: 'x', fix: { label: 'fails', command: 'node', args: ['-e', 'process.exit(3)'] } }],
      { stdout: out, stdin: Readable.from(['y\n']), interactive: true },
    );
    expect(results[0].ran).toBe(true);
    expect(results[0].exitCode).toBe(3);
  });

  it('runs without prompting only when assumeYes is explicitly set', async () => {
    const out = capture();
    const results = await applyFixes([fakeFix('x')], {
      stdout: out,
      stdin: Readable.from([]),
      interactive: false,
      assumeYes: true,
    });
    expect(results[0].ran).toBe(true);
    expect(out.text()).toContain('-y supplied');
  });

  it('prints the verbatim command before executing it', async () => {
    const out = capture();
    const spec = fakeFix('x', 'node', ['-e', 'process.exit(0)']);
    await applyFixes([spec], {
      stdout: out,
      stdin: Readable.from(['y\n']),
      interactive: true,
    });
    expect(out.text()).toContain(`$ node -e process.exit(0)`);
  });

  it('reports a spawn error rather than throwing or claiming success', async () => {
    const out = capture();
    const results = await applyFixes(
      [{ id: 'x', fix: { label: 'ghost', command: 'definitely-not-a-real-binary-xyz', args: [] } }],
      { stdout: out, stdin: Readable.from(['y\n']), interactive: true },
    );
    expect(results[0].ran).toBe(true);
    expect(results[0].exitCode).toBe(-1);
    expect(out.text()).toMatch(/spawn error/);
  });
});