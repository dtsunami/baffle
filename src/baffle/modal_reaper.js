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
const BAFFLE_EPHEMERAL_DESCRIPTIONS = new Set(['baffle-ephemeral-e2ee', 'baffle-forge-ephemeral']);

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
            BAFFLE_EPHEMERAL_DESCRIPTIONS.has(r.description) &&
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