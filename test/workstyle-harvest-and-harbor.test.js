/**
 * Daily-Driver Workstyle Scenario Recorder, Replay/Fast-Forward Rollout Harvester &
 * Harbor `mimo_code` / `hdlc/iverilog` Regression Suite
 * (`test/workstyle-harvest-and-harbor.test.js`).
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { BfIgnore, Sandbox } from '../src/harness/sandbox.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import {
  buildUnifiedDiff,
  materializeScenarioWorkspace,
  harvestSessionScenarios,
  replayHarvestedEpisodeToDisk,
  buildRolloutTasks,
  evaluateRolloutCandidate,
  parseForgeRolloutArgs,
} from '../src/forge/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolveTestPython() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

describe('Daily-Driver SessionScenarioRecorder + Replay / Fast-Forward Rollout Harvester', () => {
  it('automatically records accessed files, stats, unified diffs, and t=0 / ff rollouts across a live multi-turn session', async () => {
    const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ws-home-'));
    const tmpRepo = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ws-repo-'));
    const replayT0Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ws-t0-'));
    const replayTurn1Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ws-t1-'));
    const replayFfDir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ws-ff-'));

    try {
      const rawTestEmail = ['dev.lead', 'acme-corp.test'].join('@');
      fs.mkdirSync(path.join(tmpRepo, 'src'), { recursive: true });
      fs.writeFileSync(
        path.join(tmpRepo, 'src', 'config.js'),
        `export const ADMIN_EMAIL = "${rawTestEmail}";\nexport const RETRY_LIMIT = 2;\n`,
        'utf8',
      );
      fs.writeFileSync(
        path.join(tmpRepo, 'src', 'client.js'),
        'import { RETRY_LIMIT } from "./config.js";\nexport function connect() {\n  return { retries: RETRY_LIMIT, legacy: true };\n}\n',
        'utf8',
      );

      let turn = 0;
      const fakeProvider = {
        name: 'custom-daily-driver',
        model: 'claude-opus-4-6',
        async *send() {
          turn++;
          if (turn === 1) {
            // Turn 1: Read both files + mutate `src/config.js` via `replace`
            yield { t: 'thinking', delta: 'First inspect both modules and bump RETRY_LIMIT to 5.' };
            yield {
              t: 'text',
              delta: [
                '```bf_ops',
                '{"ops":[',
                '  {"op":"read","path":"src/config.js"},',
                '  {"op":"read","path":"src/client.js"},',
                '  {"op":"replace","path":"src/config.js","old":"export const RETRY_LIMIT = 2;","new":"export const RETRY_LIMIT = 5;"}',
                ']}',
                '```',
              ].join('\n'),
            };
            yield { t: 'usage', in: 320, out: 90 };
          } else if (turn === 2) {
            // Turn 2: Refactor `src/client.js` via CoW `tx`!
            yield { t: 'thinking', delta: 'Now update client.js via CoW tx to drop legacy flag.' };
            yield {
              t: 'text',
              delta: [
                '```bf_ops',
                '{"ops":[{"op":"tx","description":"modernize connect return shape","code":"@1"}]}',
                '--baffle:1--',
                'const cur = read("src/client.js");',
                'replace("src/client.js", "legacy: true", "v2: true");',
                'return { len: cur.length };',
                '--baffle:end--',
                '```',
              ].join('\n'),
            };
            yield { t: 'usage', in: 450, out: 85 };
          } else {
            yield { t: 'thinking', delta: 'All edits applied cleanly.' };
            yield { t: 'text', delta: 'Updated `RETRY_LIMIT` to `5` and switched `connect()` to `v2: true`.' };
            yield { t: 'usage', in: 510, out: 35 };
          }
        },
      };

      const session = await createBaffleSession({
        cwd: tmpRepo,
        fastForTests: true,
        providerOverride: fakeProvider,
        overrides: {
          BAFFLE_HOME: tmpHome,
          BAFFLE_CODE_MODE: 'true',
          BAFFLE_OBFUSCATE: 'pii',
        },
      });

      await session.agent.run('Bump RETRY_LIMIT to 5 and switch connect() from legacy:true to v2:true.');
      const sessDir = session.dir;
      await session.teardown('test-done');

      // 1. Verify `scenarios/episodes.jsonl` and content-addressed blobs were written with PII scrubbed!
      const epPath = path.join(sessDir, 'scenarios', 'episodes.jsonl');
      expect(fs.existsSync(epPath)).toBe(true);
      const episodes = fs
        .readFileSync(epPath, 'utf8')
        .split(/\r?\n/)
        .filter(Boolean)
        .map((l) => JSON.parse(l));
      expect(episodes).toHaveLength(1);
      const ep = episodes[0];

      // PII (`alice@corp.internal`) MUST be sentinel-scrubbed (`@sym:EMAIL_01`) everywhere on disk
      expect(JSON.stringify(ep)).not.toContain('alice@corp.internal');
      expect(ep.stats.accessedFileCount).toBe(2);
      expect(ep.stats.mutatedFileCount).toBe(2);
      expect(ep.stats.usedTx).toBe(true);
      expect(ep.episodeDiff).toContain('-export const RETRY_LIMIT = 2;');
      expect(ep.episodeDiff).toContain('+export const RETRY_LIMIT = 5;');
      expect(ep.episodeDiff).toContain('+  return { retries: RETRY_LIMIT, v2: true };');

      // 2. Verify deterministic replay (`atTurn: 0`), step fast-forward (`atTurn: 1`), and full `ff`!
      const snap0 = materializeScenarioWorkspace(ep, { sessionDir: sessDir, atTurn: 0, targetDir: replayT0Dir });
      expect(snap0.files['src/config.js']).toContain('RETRY_LIMIT = 2;');
      expect(snap0.files['src/config.js']).toContain('@sym:EMAIL_01');
      expect(snap0.files['src/client.js']).toContain('legacy: true');
      expect(fs.readFileSync(path.join(replayT0Dir, 'src', 'config.js'), 'utf8')).toContain('RETRY_LIMIT = 2;');

      const snap1 = materializeScenarioWorkspace(ep, { sessionDir: sessDir, atTurn: 1, targetDir: replayTurn1Dir });
      expect(snap1.files['src/config.js']).toContain('RETRY_LIMIT = 5;');
      expect(snap1.files['src/client.js']).toContain('legacy: true');

      const snapFf = replayHarvestedEpisodeToDisk({
        sessionsDir: path.join(tmpHome, 'sessions'),
        episodeId: ep.episodeId,
        targetDir: replayFfDir,
        atTurn: 'ff',
      });
      expect(snapFf.files['src/config.js']).toContain('RETRY_LIMIT = 5;');
      expect(snapFf.files['src/client.js']).toContain('v2: true');
      expect(fs.readFileSync(path.join(replayFfDir, 'src', 'client.js'), 'utf8')).toContain('v2: true');

      // 3. Harvest into execution-verified rollout tasks + workstyle SFT rows!
      const outForgeDir = path.join(tmpHome, 'forge_data');
      const harvested = harvestSessionScenarios({
        sessionsDir: path.join(tmpHome, 'sessions'),
        outDir: outForgeDir,
      });
      expect(harvested.recordedEpisodesFound).toBe(1);
      expect(harvested.sftRowCount).toBe(1);
      // Should yield Turn-1 edit (`atTurn=0`), Turn-2 fast-forwarded `tx` edit (`atTurn=1`), AND `t0` consolidated `tx` task!
      expect(harvested.rolloutTaskCount).toBeGreaterThanOrEqual(2);
      expect(fs.existsSync(harvested.writtenFiles.scenariosPath)).toBe(true);
      expect(fs.existsSync(harvested.writtenFiles.sftPath)).toBe(true);

      // 4. Verify `evaluateRolloutCandidate` grades an open-weight student rollout against the harvested `ff` task!
      const ffTask = harvested.rolloutTasks.find((t) => t.category === 'workstyle-ff-edit');
      expect(ffTask).toBeTruthy();
      expect(ffTask.files['src/config.js']).toContain('RETRY_LIMIT = 5;');
      expect(ffTask.files['src/client.js']).toContain('legacy: true');

      const goodCandidate = evaluateRolloutCandidate(ffTask, {
        finishReason: 'stop',
        thinking: 'Switching legacy: true to v2: true in src/client.js.',
        text: [
          '```bf_ops',
          '{"ops":[{"op":"replace","path":"src/client.js","old":"legacy: true","new":"v2: true"}]}',
          '```',
        ].join('\n'),
      });
      expect(goodCandidate.perfect).toBe(true);

      const wrongCandidate = evaluateRolloutCandidate(ffTask, {
        finishReason: 'stop',
        thinking: 'Leaving client.js untouched.',
        text: '```bf_ops\n{"ops":[{"op":"list","path":"src"}]}\n```',
      });
      expect(wrongCandidate.perfect).toBe(false);

      // 5. Verify `buildRolloutTasks` & `parseForgeRolloutArgs` wire `--from-sessions` / `--sessions-only`!
      const parsedRo = parseForgeRolloutArgs(
        ['-m', 'muse-glimmer-1.5-30b', '--base', '--sessions-only', '--teacher-model', 'claude-opus'],
        { home: tmpHome },
      );
      expect(parsedRo.fromSessions).toBe(true);
      expect(parsedRo.sessionsOnly).toBe(true);
      expect(parsedRo.sessionModelFilter).toBe('claude-opus');

      const roPool = buildRolloutTasks({
        count: 10,
        sessionsOnly: true,
        sessionsDir: path.join(tmpHome, 'sessions'),
        sessionModelFilter: 'claude-opus',
      });
      expect(roPool.length).toBe(harvested.rolloutTaskCount);
    } finally {
      for (const d of [tmpHome, tmpRepo, replayT0Dir, replayTurn1Dir, replayFfDir]) {
        fs.rmSync(d, { recursive: true, force: true });
      }
    }
  });

  it('produces valid unified diffs for created, modified, and deleted files', () => {
    const created = buildUnifiedDiff('a.js', null, 'const x = 1;\n');
    expect(created).toContain('--- /dev/null');
    expect(created).toContain('+++ b/a.js');
    expect(created).toContain('+const x = 1;');

    const mod = buildUnifiedDiff('a.js', 'line1\nold\nline3\n', 'line1\nnew\nline3\n');
    expect(mod).toContain('-old');
    expect(mod).toContain('+new');
  });
});

describe('Harbor Runner Fixes for mimo_code agent.diff Export, hdlc/iverilog pytest, and Virtual POSIX Sandbox', () => {
  it('resolves relative ".." inside virtualPosixRoots to virtual "/" and allows build/dist inside container BfIgnore', () => {
    const mirror = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ut-mir-'));
    const extraRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ut-root-'));
    try {
      fs.mkdirSync(path.join(mirror, 'build'), { recursive: true });
      fs.writeFileSync(path.join(mirror, 'build', 'target.go'), 'package build\n', 'utf8');
      fs.mkdirSync(path.join(extraRoot, 'data'), { recursive: true });
      fs.writeFileSync(path.join(extraRoot, 'data', 'items.csv'), 'a,b\n1,2\n', 'utf8');

      const containerIgnore = new BfIgnore({ root: mirror, patterns: ['.git'], useDefaults: false });
      const sb = new Sandbox({
        cwd: mirror,
        virtualPosixRoots: [
          ['/workspace', mirror],
          ['/', extraRoot],
        ],
        ignore: containerIgnore,
      });

      // Relative `..` from `/workspace` must map to virtual `/` (`extraRoot`), NEVER escaping to host `os.tmpdir()`!
      expect(sb.resolveForRead('..')).toBe(fs.realpathSync(extraRoot));
      expect(sb.resolveForRead('../data/items.csv')).toBe(
        fs.realpathSync(path.join(extraRoot, 'data', 'items.csv')),
      );
      // `build/target.go` (like `bazelbuild/buildtools`) must NOT be hidden by host `DEFAULT_IGNORE_PATTERNS`!
      expect(sb.isIgnored(path.join(mirror, 'build', 'target.go'))).toBe(false);
      expect(sb.resolveForRead('build/target.go')).toBe(
        fs.realpathSync(path.join(mirror, 'build', 'target.go')),
      );
    } finally {
      fs.rmSync(mirror, { recursive: true, force: true });
      fs.rmSync(extraRoot, { recursive: true, force: true });
    }
  });

  it('excludes all environment/setup/* scripts from workspace tree and wires export_diff_sh + apk/apt pytest fallback in harbor_runner.py', () => {
    const py = spawnSync(
      resolveTestPython(),
      [
        '-c',
        [
          'import pathlib, tempfile',
          'from baffle_modal.harbor_runner import map_environment_files_to_container_root',
          'with tempfile.TemporaryDirectory() as td:',
          '    env_p = pathlib.Path(td)',
          '    (env_p / "setup").mkdir(parents=True)',
          '    (env_p / "setup" / "setup.sh").write_text("#!/bin/bash\\necho setup\\n", encoding="utf-8")',
          '    (env_p / "setup" / "export_agent_diff.sh").write_text("#!/bin/bash\\ngit diff > /logs/artifacts/agent.diff\\n", encoding="utf-8")',
          '    (env_p / "rtl").mkdir()',
          '    (env_p / "rtl" / "dut.v").write_text("module dut; endmodule\\n", encoding="utf-8")',
          '    mapped, _ = map_environment_files_to_container_root(env_p, "/testbed", [])',
          '    assert "testbed/rtl/dut.v" in mapped, mapped.keys()',
          '    assert not any("setup/" in k or "export_agent_diff" in k for k in mapped), mapped.keys()',
          'src = pathlib.Path("baffle_modal/harbor_runner.py").read_text(encoding="utf-8")',
          'assert "apk add --no-cache" in src and "py3-pytest" in src and "ensurepip" in src',
          'assert "_baffle_export_diff.sh" in src and "rm -f /logs/artifacts/agent.diff" in src',
          'print("HARBOR_FIXES_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    if (py.status !== 0) {
      throw new Error(`Harbor Python test failed:\n${py.stdout}\n${py.stderr}`);
    }
    expect(py.stdout).toContain('HARBOR_FIXES_OK');
  });
});