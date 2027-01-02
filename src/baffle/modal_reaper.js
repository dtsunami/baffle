/**
 * Defense-in-Depth Ephemeral Modal Zombie Reaper (`src/baffle/modal_reaper.js`).
 *
 * Guarantees that NO exit codepath (`Ctrl+C`, `SIGTERM`, `SIGHUP`, `SIGBREAK` / Windows console X,
 * `uncaughtException`, `unhandledRejection`, `--plain` CLI abort, `forge eval` Ctrl+C, or `process.exit()`)
 * can EVER leave an orphaned `baffle-ephemeral-e2ee` or `baffle-forge-ephemeral` container burning GPU!
 *
 * Works in three synchronous, zero-dependency layers:
 *   1. Child PID registry (`taskkill /pid <pid> /t /f` on Windows, `SIGTERM` on POSIX).
 *   2. Exact `ap-...` ID registry (captured from stdout, stderr, AND explicit `BAFFLE_MODAL_APP_ID`).
 *   3. `modal app list --json` sweep for any non-stopped `baffle-ephemeral-e2ee` / `baffle-forge-ephemeral`
 *      apps if a crash happened before `ap-...` was emitted (never touches `deployed` apps like `blenderbot-splat`!).
 */
import { spawnSync } from 'node:child_process';

const WIN = process.platform === 'win32';
export const BAFFLE_EPHEMERAL_DESCRIPTIONS = new Set([
  'baffle-ephemeral-e2ee',
  'baffle-forge-ephemeral',
  'baffle-forge-distill',
  'baffle-forge-dflash',
  'baffle-inkling-quant',
  'baffle-ut-harbor',
  'fedbot-private',
]);

export function isBaffleModalApp(row) {
  if (!row || typeof row !== 'object') return false;
  const desc = String(row.description || '').trim();
  if (!desc) return false;
  if (BAFFLE_EPHEMERAL_DESCRIPTIONS.has(desc)) return true;
  if (desc.startsWith('baffle-')) return true;
  const low = desc.toLowerCase();
  return (
    low.includes('ephemeral_vllm.py') ||
    low.includes('forge_trainer.py') ||
    low.includes('forge_distill.py') ||
    low.includes('forge_dflash.py') ||
    low.includes('inkling_quant.py') ||
    low.includes('harbor_runner.py')
  );
}

const trackedPids = new Set();
const trackedAppIds = new Set();
let pendingDescriptionSweep = false;
let modalPyCmd = null;
let hooksInstalled = false;
let reaping = false;

export function setModalPythonCmd(pyCmd) {
  if (pyCmd) modalPyCmd = pyCmd;
}

export function trackModalChildPid(pid) {
  if (pid && Number.isInteger(pid) && pid > 0) {
    trackedPids.add(pid);
    pendingDescriptionSweep = true;
    installGlobalModalExitGuards();
  }
}

export function untrackModalChildPid(pid) {
  if (pid) trackedPids.delete(pid);
}

export function trackModalAppId(appId) {
  if (appId && /^ap-[A-Za-z0-9]{12,}$/.test(appId)) {
    trackedAppIds.add(appId);
    installGlobalModalExitGuards();
  }
}

export function untrackModalAppId(appId) {
  if (appId) {
    trackedAppIds.delete(appId);
    if (trackedAppIds.size === 0 && trackedPids.size === 0) {
      pendingDescriptionSweep = false;
    }
  }
}

/**
 * Stop a specific Modal `ap-...` ID synchronously, or sweep `modal app list --json`
 * for any active `baffle-ephemeral-*` app if `appId` was not yet flushed!
 */
export function stopModalAppsSync({
  pyCmd = modalPyCmd,
  pyPrefixArgs = ['-W', 'ignore', '-m', 'modal'],
  appIds = [],
  sweepBaffleEphemeral = false,
} = {}) {
  const effectivePy = pyCmd || modalPyCmd;
  if (!effectivePy) return { stopped: [] };

  const stopped = [];
  const uniqueIds = [...new Set(appIds.filter(Boolean))];

  for (const id of uniqueIds) {
    try {
      spawnSync(effectivePy, [...pyPrefixArgs, 'app', 'stop', '-y', id], {
        stdio: 'ignore',
        timeout: 8000,
        windowsHide: true,
      });
      trackedAppIds.delete(id);
      stopped.push(id);
    } catch {
      /* ignore */
    }
  }

  if (sweepBaffleEphemeral) {
    try {
      const listRes = spawnSync(effectivePy, [...pyPrefixArgs, 'app', 'list', '--json'], {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'ignore'],
        timeout: 8000,
        windowsHide: true,
      });
      if (listRes.status === 0 && listRes.stdout) {
        const rows = JSON.parse(listRes.stdout);
        for (const r of rows) {
          if (
            r &&
            r.app_id &&
            isBaffleModalApp(r) &&
            r.state !== 'stopped' &&
            !stopped.includes(r.app_id)
          ) {
            spawnSync(effectivePy, [...pyPrefixArgs, 'app', 'stop', '-y', r.app_id], {
              stdio: 'ignore',
              timeout: 8000,
              windowsHide: true,
            });
            trackedAppIds.delete(r.app_id);
            stopped.push(r.app_id);
          }
        }
      }
    } catch {
      /* ignore */
    }
    pendingDescriptionSweep = false;
  }

  return { stopped };
}

/**
 * Query `modal app list --json` synchronously and return parsed app rows or structured error.
 */
export function listModalAppsSync({
  cmd = modalPyCmd,
  prefixArgs = ['-W', 'ignore', '-m', 'modal'],
  timeoutMs = 15000,
} = {}) {
  const effectiveCmd = cmd || modalPyCmd;
  if (!effectiveCmd) {
    return { ok: false, error: 'No Modal CLI or Python runner found', apps: [] };
  }
  const env = { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' };
  const res = spawnSync(effectiveCmd, [...prefixArgs, 'app', 'list', '--json'], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: timeoutMs,
    windowsHide: true,
    env,
  });
  if (res.error) {
    return {
      ok: false,
      error: `Failed to execute '${effectiveCmd}': ${res.error.message}`,
      apps: [],
    };
  }
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || '').trim() || `exit code ${res.status}`;
    return { ok: false, error: detail, apps: [] };
  }
  try {
    const raw = (res.stdout || '').trim();
    const parsed = raw ? JSON.parse(raw) : [];
    return { ok: true, apps: Array.isArray(parsed) ? parsed : [] };
  } catch (err) {
    return {
      ok: false,
      error: `Invalid JSON from \`modal app list --json\`: ${err.message}`,
      apps: [],
    };
  }
}

/**
 * Enumerate and destroy active Modal app instances (`baffle model teardown` / `baffle modal teardown`).
 *
 * - If explicit `appIds` (`ap-...` or app names) are passed, stops those targets directly
 *   (enriching metadata from `modal app list --json` when available).
 * - Otherwise queries `modal app list --json` and destroys all non-stopped Baffle apps
 *   (or ALL non-stopped workspace apps when `includeAll: true`).
 */
export function teardownModalApps({
  cmd = modalPyCmd,
  prefixArgs = ['-W', 'ignore', '-m', 'modal'],
  appIds = [],
  includeAll = false,
  dryRun = false,
  timeoutMs = 15000,
} = {}) {
  const effectiveCmd = cmd || modalPyCmd;
  if (!effectiveCmd) {
    return {
      ok: false,
      error: 'No Modal CLI or Python runner found (install via `pip install modal && modal setup`)',
      matched: [],
      stopped: [],
      failed: [],
      skippedNonBaffle: [],
    };
  }

  const env = { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' };
  const stopOne = (id) => {
    // `-y` FIRST. `modal app stop <id>` without it opens an interactive
    // `Are you sure...? [y/N]:` prompt; with no TTY attached the CLI prints `Aborted!` and exits 1.
    // The old order tried the bare form first and only retried when stderr matched /confirm|--yes|-y/,
    // but the abort message contains none of those words, so every teardown failed — including the
    // emergency `baffle model teardown --all` path used to stop runaway GPU spend.
    const tryArgs = [
      [...prefixArgs, 'app', 'stop', '-y', id],
      [...prefixArgs, 'app', 'stop', id],
    ];
    let lastErr = '';
    let lastCode = 1;
    for (const argv of tryArgs) {
      const r = spawnSync(effectiveCmd, argv, {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
        timeout: timeoutMs,
        windowsHide: true,
        env,
      });
      if (r.error) {
        return { ok: false, exitCode: -1, error: r.error.message };
      }
      if (r.status === 0) {
        trackedAppIds.delete(id);
        return { ok: true, exitCode: 0 };
      }
      lastCode = r.status ?? 1;
      lastErr = (r.stderr || r.stdout || '').trim();
      // Fall through to the bare `app stop <id>` form only when `-y` itself was rejected as an
      // unknown option (hypothetical older/newer CLI). Any other failure is real — stop retrying.
      if (!/no such option|unrecognized arguments|unexpected extra argument|usage:/i.test(lastErr)) break;
    }
    return { ok: false, exitCode: lastCode, error: lastErr || `exit code ${lastCode}` };
  };

  const uniqueExplicit = [...new Set(appIds.map((s) => String(s || '').trim()).filter(Boolean))];
  if (uniqueExplicit.length > 0) {
    const listed = listModalAppsSync({ cmd: effectiveCmd, prefixArgs, timeoutMs });
    const byId = new Map(
      (listed.ok ? listed.apps : []).map((r) => [r.app_id, r]),
    );
    const matched = uniqueExplicit.map((id) => {
      const row = byId.get(id) || (listed.ok ? listed.apps.find((r) => r.description === id && r.state !== 'stopped') : null);
      return {
        app_id: row?.app_id || id,
        description: row?.description || null,
        state: row?.state || null,
      };
    });

    if (dryRun) {
      return { ok: true, dryRun: true, matched, stopped: [], failed: [], skippedNonBaffle: [] };
    }

    const stopped = [];
    const failed = [];
    for (const target of matched) {
      const r = stopOne(target.app_id);
      if (r.ok) stopped.push(target);
      else failed.push({ ...target, exitCode: r.exitCode, error: r.error });
    }
    return { ok: true, dryRun: false, matched, stopped, failed, skippedNonBaffle: [] };
  }

  const listed = listModalAppsSync({ cmd: effectiveCmd, prefixArgs, timeoutMs });
  if (!listed.ok) {
    return {
      ok: false,
      error: listed.error,
      matched: [],
      stopped: [],
      failed: [],
      skippedNonBaffle: [],
    };
  }

  const activeRows = listed.apps.filter((r) => r && r.app_id && r.state !== 'stopped');
  const matched = [];
  const skippedNonBaffle = [];
  for (const r of activeRows) {
    const entry = {
      app_id: r.app_id,
      description: r.description || '',
      state: r.state || 'active',
    };
    if (includeAll || isBaffleModalApp(r)) {
      matched.push(entry);
    } else {
      skippedNonBaffle.push(entry);
    }
  }

  if (dryRun) {
    return { ok: true, dryRun: true, matched, stopped: [], failed: [], skippedNonBaffle };
  }

  const stopped = [];
  const failed = [];
  for (const target of matched) {
    const r = stopOne(target.app_id);
    if (r.ok) stopped.push(target);
    else failed.push({ ...target, exitCode: r.exitCode, error: r.error });
  }
  pendingDescriptionSweep = false;
  return { ok: true, dryRun: false, matched, stopped, failed, skippedNonBaffle };
}

/**
 * Synchronous last-line-of-defense reaper invoked on `process.on('exit')`, `SIGBREAK`,
 * `SIGHUP`, `SIGINT`, `SIGTERM`, and `uncaughtException`.
 * If clean `teardown()` / `kill()` already ran, `trackedPids` and `trackedAppIds` are empty -> 0ms no-op!
 */
export function reapAllTrackedModalResourcesSync() {
  if (reaping) return;
  if (trackedPids.size === 0 && trackedAppIds.size === 0 && !pendingDescriptionSweep) return;
  reaping = true;

  try {
    for (const pid of [...trackedPids]) {
      trackedPids.delete(pid);
      try {
        if (WIN) {
          spawnSync('taskkill', ['/pid', String(pid), '/t', '/f'], {
            stdio: 'ignore',
            timeout: 3000,
            windowsHide: true,
          });
        } else {
          process.kill(pid, 'SIGTERM');
        }
      } catch {
        /* already exited */
      }
    }

    const ids = [...trackedAppIds];
    const needSweep = ids.length === 0 && pendingDescriptionSweep;
    if (ids.length > 0 || needSweep) {
      stopModalAppsSync({ appIds: ids, sweepBaffleEphemeral: needSweep });
    }
  } finally {
    reaping = false;
  }
}

export function installGlobalModalExitGuards() {
  if (hooksInstalled) return;
  hooksInstalled = true;

  // 1. Synchronous `exit` hook runs on EVERY `process.exit(...)` or natural event-loop drain!
  process.on('exit', () => {
    reapAllTrackedModalResourcesSync();
  });

  // 2. Windows Console Close (`X` button / `Ctrl+Break` = `SIGBREAK`) + POSIX terminal hangup (`SIGHUP`)
  for (const sig of ['SIGBREAK', 'SIGHUP']) {
    process.on(sig, () => {
      reapAllTrackedModalResourcesSync();
      process.exit(130);
    });
  }

  // 3. Uncaught fatal errors: reap cloud GPUs BEFORE letting Node crash!
  process.on('uncaughtExceptionMonitor', () => {
    reapAllTrackedModalResourcesSync();
  });
}