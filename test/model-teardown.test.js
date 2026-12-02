/**
 * `baffle model teardown` / `baffle modal teardown` CLI & reaper unit tests.
 */
import { describe, it, expect } from 'vitest';
import { Writable } from 'node:stream';
import fs from 'node:fs';
import path from 'node:path';
import { runModelCli, UsageError } from '../bin/baffle.js';
import { teardownModalApps, isBaffleModalApp } from '../src/baffle/modal_reaper.js';
import { makeTmpDir } from './helpers/tmp.js';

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

function makeFakeModalCli(tmp, { apps = [], failStopIds = [], requireYes = false } = {}) {
  const stoppedLog = path.join(tmp, 'stopped.log');
  const script = path.join(tmp, 'fake_modal.mjs');
  fs.writeFileSync(
    script,
    `import fs from 'node:fs';
const args = process.argv.slice(2);
if (args.includes('list') && args.includes('--json')) {
  process.stdout.write(JSON.stringify(${JSON.stringify(apps)}));
  process.exit(0);
}
if (args.includes('stop')) {
  const id = args[args.length - 1];
  const failSet = new Set(${JSON.stringify(failStopIds)});
  if (${JSON.stringify(requireYes)} && !args.includes('-y')) {
    process.stdout.write("Are you sure you want to stop App '" + id + "'? [y/N]: \\nAborted!\\n");
    process.exit(1);
  }
  if (failSet.has(id)) {
    process.stderr.write('remote stop error for ' + id + '\\n');
    process.exit(2);
  }
  fs.appendFileSync(${JSON.stringify(stoppedLog)}, id + '\\n');
  process.exit(0);
}
process.stderr.write('unexpected args: ' + args.join(' ') + '\\n');
process.exit(1);
`,
  );
  return {
    modalCli: { cmd: process.execPath, prefixArgs: [script] },
    readStopped: () =>
      fs.existsSync(stoppedLog) ? fs.readFileSync(stoppedLog, 'utf8').trim().split(/\r?\n/).filter(Boolean) : [],
  };
}

describe('baffle model teardown', () => {
  it('identifies all Baffle Modal app variants and ignores unrelated apps', () => {
    expect(isBaffleModalApp({ description: 'baffle-ephemeral-e2ee' })).toBe(true);
    expect(isBaffleModalApp({ description: 'baffle-forge-ephemeral' })).toBe(true);
    expect(isBaffleModalApp({ description: 'baffle-inkling-quant' })).toBe(true);
    expect(isBaffleModalApp({ description: 'baffle_modal/ephemeral_vllm.py' })).toBe(true);
    expect(isBaffleModalApp({ description: 'blenderbot-splat' })).toBe(false);
    expect(isBaffleModalApp({ description: '' })).toBe(false);
  });

  it('destroys only active Baffle app instances by default, leaving stopped and non-Baffle apps untouched', async () => {
    const tmp = makeTmpDir();
    try {
      const { modalCli, readStopped } = makeFakeModalCli(tmp, {
        apps: [
          { app_id: 'ap-e2eeRunning0001', description: 'baffle-ephemeral-e2ee', state: 'ephemeral' },
          { app_id: 'ap-forgeRunning002', description: 'baffle-forge-ephemeral', state: 'ephemeral' },
          { app_id: 'ap-quantRunning003', description: 'baffle-inkling-quant', state: 'ephemeral' },
          { app_id: 'ap-oldStopped00004', description: 'baffle-ephemeral-e2ee', state: 'stopped' },
          { app_id: 'ap-blenderSplat005', description: 'blenderbot-splat', state: 'deployed' },
        ],
      });
      const out = capture();
      const err = capture();

      const code = await runModelCli(['teardown'], { stdout: out, stderr: err, modalCli });
      expect(code).toBe(0);
      expect(err.text()).toBe('');
      expect(readStopped()).toEqual(['ap-e2eeRunning0001', 'ap-forgeRunning002', 'ap-quantRunning003']);
      expect(out.text()).toContain('Destroyed Modal app ap-e2eeRunning0001');
      expect(out.text()).toContain('3 app instance(s) destroyed');
      expect(out.text()).toContain('1 non-Baffle app(s) left untouched');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  // REGRESSION: the real `modal app stop <id>` prompts `[y/N]` and, with no TTY, prints `Aborted!`
  // and exits 1. `stopOne` used to try the bare form first and only retry with `-y` when stderr
  // matched /confirm|--yes|-y/ — which `Aborted!` does not — so EVERY teardown failed, including
  // the emergency `--all` path. The fake CLI previously accepted `stop` without `-y`, hiding this.
  it('passes -y so a confirmation-prompting Modal CLI cannot abort the teardown', async () => {
    const tmp = makeTmpDir();
    try {
      const { modalCli, readStopped } = makeFakeModalCli(tmp, {
        requireYes: true,
        apps: [
          { app_id: 'ap-e2eeRunning0001', description: 'baffle-ephemeral-e2ee', state: 'ephemeral' },
          { app_id: 'ap-forgeRunning002', description: 'baffle-forge-ephemeral', state: 'ephemeral' },
        ],
      });
      const out = capture();
      const err = capture();
      const code = await runModelCli(['teardown'], { stdout: out, stderr: err, modalCli });
      expect(code).toBe(0);
      expect(err.text()).toBe('');
      expect(readStopped()).toEqual(['ap-e2eeRunning0001', 'ap-forgeRunning002']);
      expect(out.text()).toContain('2 app instance(s) destroyed');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('destroys all non-stopped workspace apps when --all is passed', async () => {
    const tmp = makeTmpDir();
    try {
      const { modalCli, readStopped } = makeFakeModalCli(tmp, {
        apps: [
          { app_id: 'ap-e2eeRunning0001', description: 'baffle-ephemeral-e2ee', state: 'ephemeral' },
          { app_id: 'ap-blenderSplat005', description: 'blenderbot-splat', state: 'deployed' },
          { app_id: 'ap-oldStopped00004', description: 'baffle-ephemeral-e2ee', state: 'stopped' },
        ],
      });
      const out = capture();
      const code = await runModelCli(['teardown', '--all'], { stdout: out, stderr: capture(), modalCli });
      expect(code).toBe(0);
      expect(readStopped()).toEqual(['ap-e2eeRunning0001', 'ap-blenderSplat005']);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('supports --dry-run, --json, list subcommand, and explicit ap-... IDs', async () => {
    const tmp = makeTmpDir();
    try {
      const { modalCli, readStopped } = makeFakeModalCli(tmp, {
        apps: [
          { app_id: 'ap-e2eeRunning0001', description: 'baffle-ephemeral-e2ee', state: 'ephemeral' },
          { app_id: 'ap-blenderSplat005', description: 'blenderbot-splat', state: 'deployed' },
        ],
      });

      // 1. --dry-run does not stop anything
      const dryOut = capture();
      const dryCode = await runModelCli(['teardown', '--dry-run'], {
        stdout: dryOut,
        stderr: capture(),
        modalCli,
      });
      expect(dryCode).toBe(0);
      expect(readStopped()).toEqual([]);
      expect(dryOut.text()).toContain('would destroy 1 Modal app instance(s)');
      expect(dryOut.text()).toContain('ap-e2eeRunning0001');

      // 2. list --json returns structured active Baffle apps
      const listOut = capture();
      const listCode = await runModelCli(['list', '--json'], {
        stdout: listOut,
        stderr: capture(),
        modalCli,
      });
      expect(listCode).toBe(0);
      const parsedList = JSON.parse(listOut.text());
      expect(parsedList.ok).toBe(true);
      expect(parsedList.count).toBe(1);
      expect(parsedList.apps[0].app_id).toBe('ap-e2eeRunning0001');

      // 3. Explicit ap-... ID stops that exact instance (even if non-Baffle) and emits JSON
      const explicitOut = capture();
      const explicitCode = await runModelCli(['teardown', '--json', 'ap-blenderSplat005'], {
        stdout: explicitOut,
        stderr: capture(),
        modalCli,
      });
      expect(explicitCode).toBe(0);
      const parsedExplicit = JSON.parse(explicitOut.text());
      expect(parsedExplicit.stopped.map((r) => r.app_id)).toEqual(['ap-blenderSplat005']);
      expect(readStopped()).toEqual(['ap-blenderSplat005']);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('surfaces non-zero exit codes when stopping an app fails or unknown flags are passed', async () => {
    const tmp = makeTmpDir();
    try {
      const { modalCli } = makeFakeModalCli(tmp, {
        apps: [{ app_id: 'ap-stuckInstance99', description: 'baffle-ephemeral-e2ee', state: 'ephemeral' }],
        failStopIds: ['ap-stuckInstance99'],
      });
      const out = capture();
      const err = capture();
      const code = await runModelCli(['teardown'], { stdout: out, stderr: err, modalCli });
      expect(code).toBe(1);
      expect(err.text()).toContain('ap-stuckInstance99');

      await expect(runModelCli(['bogus-sub'], { stdout: out, stderr: err, modalCli })).rejects.toThrow(UsageError);
      await expect(runModelCli(['teardown', '--bogus'], { stdout: out, stderr: err, modalCli })).rejects.toThrow(
        UsageError,
      );
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('handles missing Modal binary gracefully without throwing', () => {
    const res = teardownModalApps({
      cmd: 'nonexistent-modal-binary-xyz-999',
      prefixArgs: [],
    });
    expect(res.ok).toBe(false);
    expect(res.error).toContain('Failed to execute');
  });
});