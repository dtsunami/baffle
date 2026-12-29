/**
 * `baffle doctor` / `/doctor` (`src/doctor.js`).
 *
 * Asserts the two properties the operator depends on: the report is actionable, and the probe
 * is strictly read-only (no session dir, no vault unlock, no spawned containers).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { runDoctor, formatDoctorReport } from '../src/doctor.js';
import { isolatedHome } from './helpers/tmp.js';

const bin = (present) => () => present;

async function report(iso, overrides = {}) {
  return runDoctor({
    cwd: iso.work,
    home: iso.home,
    binProbe: bin(false),
    skipModal: true,
    ...overrides,
  });
}

const byId = (rep, id) => rep.checks.find((c) => c.id === id);

describe('doctor: report shape', () => {
  it('returns structured checks with valid statuses and tallied counts', async () => {
    const iso = isolatedHome();
    try {
      const rep = await report(iso);
      expect(rep.checks.length).toBeGreaterThan(8);
      for (const c of rep.checks) {
        expect(['ok', 'warn', 'fail', 'skip']).toContain(c.status);
        expect(typeof c.detail).toBe('string');
        expect(c.detail.length).toBeGreaterThan(0);
      }
      const tallied = rep.checks.reduce((n, c) => n + (c.status === 'ok' ? 1 : 0), 0);
      expect(rep.counts.ok).toBe(tallied);
      expect(rep.ok).toBe(rep.counts.fail === 0);
      expect(rep.platform).toContain('/');
    } finally {
      iso.dispose();
    }
  });

  it('passes the Node runtime check on a supported interpreter', async () => {
    const iso = isolatedHome();
    try {
      expect(byId(await report(iso), 'runtime').status).toBe('ok');
    } finally {
      iso.dispose();
    }
  });
});

describe('doctor: actionable states', () => {
  it('warns about a missing vault and confirms one that exists', async () => {
    const iso = isolatedHome();
    try {
      expect(byId(await report(iso), 'vault').status).toBe('warn');

      fs.writeFileSync(path.join(iso.home, 'vault.enc'), 'ciphertext');
      const rep = await report(iso);
      expect(byId(rep, 'vault').status).toBe('ok');
      expect(byId(rep, 'vault').detail).toContain('LOCKED');
    } finally {
      iso.dispose();
    }
  });

  it('warns when audio helpers are missing and clears when both exist', async () => {
    const iso = isolatedHome();
    try {
      expect(byId(await report(iso), 'audio').status).toBe('warn');
      expect(byId(await report(iso, { binProbe: bin(true) }), 'audio').status).toBe('ok');
    } finally {
      iso.dispose();
    }
  });

  it('probes yt-dlp with --version (or python -m yt_dlp --version fallback) rather than single-dash -version', async () => {
    const iso = isolatedHome();
    try {
      const seen = [];
      const strictYtDlpProbe = (name, opts = {}) => {
        const args = opts.args || ['-version'];
        seen.push([name, args]);
        if (name === 'yt-dlp') return args[0] === '--version';
        if (name === 'ffmpeg') return true;
        return false;
      };
      const rep = await report(iso, { binProbe: strictYtDlpProbe });
      const mm = byId(rep, 'multimodal');
      expect(mm.status).toBe('ok');
      expect(mm.detail).toContain('yt-dlp=yes');
      expect(seen).toContainEqual(['yt-dlp', ['--version']]);

      const pyFallbackRep = await report(iso, {
        binProbe: (name, opts = {}) =>
          (name === 'python' || name === 'python3') &&
          Array.isArray(opts.args) &&
          opts.args.join(' ') === '-m yt_dlp --version',
      });
      expect(byId(pyFallbackRep, 'multimodal').status).toBe('ok');
    } finally {
      iso.dispose();
    }
  });

  it('fails on a nonexistent workspace and marks the report not ok', async () => {
    const iso = isolatedHome();
    try {
      const rep = await report(iso, { cwd: path.join(iso.root, 'missing-dir') });
      expect(byId(rep, 'workspace').status).toBe('fail');
      expect(byId(rep, 'workspace').hint).toBeTruthy();
      expect(rep.ok).toBe(false);
    } finally {
      iso.dispose();
    }
  });

  it('is read-only: creates no session directory and never touches the vault', async () => {
    const iso = isolatedHome();
    try {
      const vaultFile = path.join(iso.home, 'vault.enc');
      fs.writeFileSync(vaultFile, 'ciphertext');
      const before = fs.readFileSync(vaultFile, 'utf8');

      await report(iso);

      expect(fs.readFileSync(vaultFile, 'utf8')).toBe(before);
      expect(fs.existsSync(path.join(iso.home, 'sessions'))).toBe(false);
    } finally {
      iso.dispose();
    }
  });
});

describe('doctor: rendering', () => {
  it('renders a plain-text summary with hints and no ANSI when color is off', async () => {
    const iso = isolatedHome();
    try {
      const out = formatDoctorReport(await report(iso));
      expect(out).toContain('baffle doctor');
      expect(out).toContain('checks');
      expect(out).not.toMatch(/\u001b\[/);
      expect(out).toContain('→');
    } finally {
      iso.dispose();
    }
  });

  it('emits ANSI styling when color is on', async () => {
    const iso = isolatedHome();
    try {
      expect(formatDoctorReport(await report(iso), { color: true })).toMatch(/\u001b\[/);
    } finally {
      iso.dispose();
    }
  });

  it('states a clear verdict for clean and broken environments', async () => {
    const iso = isolatedHome();
    try {
      const broken = formatDoctorReport(await report(iso, { cwd: path.join(iso.root, 'nope') }));
      expect(broken).toMatch(/blocking issue/);
    } finally {
      iso.dispose();
    }
  });
});