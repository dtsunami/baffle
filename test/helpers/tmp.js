/**
 * Shared test fixtures for the `baffle` vitest suites (`test/helpers/`).
 *
 * Every suite gets an isolated temp workspace + `BAFFLE_HOME` so tests never touch the
 * operator's real `~/.baffle` vault, sessions, or receipt chain.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/** Create a fresh temp directory (caller owns cleanup). */
export function makeTmpDir(prefix = 'baffle-test-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

/** Best-effort recursive delete; never throws (Windows file locks). */
export function cleanup(dir) {
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    /* ignore */
  }
}

/**
 * Set env vars for the duration of a test and return a restore function.
 * @param {Record<string, string|undefined>} vars
 */
export function withEnv(vars) {
  const saved = new Map();
  for (const [k, v] of Object.entries(vars)) {
    saved.set(k, process.env[k]);
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  return () => {
    for (const [k, v] of saved) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  };
}

/**
 * Create `{root, home, work}` with `BAFFLE_HOME` pointed at `home`.
 * @returns {{root: string, home: string, work: string, restore: () => void, dispose: () => void}}
 */
export function isolatedHome() {
  const root = makeTmpDir();
  const home = path.join(root, 'home');
  const work = path.join(root, 'work');
  fs.mkdirSync(home, { recursive: true });
  fs.mkdirSync(work, { recursive: true });
  const restore = withEnv({ BAFFLE_HOME: home });
  return {
    root,
    home,
    work,
    restore,
    dispose: () => {
      restore();
      cleanup(root);
    },
  };
}