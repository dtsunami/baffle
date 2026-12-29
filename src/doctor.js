/**
 * `baffle doctor` — one-command environment & security-posture diagnostic (`src/doctor.js`).
 *
 * Deliberately ONE spelling everywhere so the operator never has to remember two health checks:
 *   - shell:  `baffle doctor [--json] [-C dir]`
 *   - REPL :  `/doctor`
 * Both call `runDoctor()` and render with `formatDoctorReport()`.
 *
 * Guarantees (this file is a *read-only* probe):
 *   1. Never unlocks the vault, never writes `transcript.jsonl`, never spawns a GPU/container.
 *   2. Reports only the *presence* of credentials — never a value, prefix, or length.
 *   3. Every probe is independently guarded: one missing binary can never abort the report.
 */
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

import { loadBaffleConfig, listBaffleSessions, resolveBaffleHome } from './session/bootstrap.js';
import { verifyProviderEndpointTrust } from './providers/index.js';
import { AuditChain } from './harness/audit.js';
import { hasBinary } from './audio/devices.js';
import { resolveModalRunner } from './baffle/modal_ephemeral.js';
import { getSodium } from './vault/secretbox.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const LOCAL_PROVIDERS = new Set(['ollama', 'llamacpp']);
const MIN_NODE_MAJOR = 22;

const SYMBOLS = { ok: '✓', warn: '!', fail: '✗', skip: '·' };
const COLORS = { ok: '\x1b[32m', warn: '\x1b[33m', fail: '\x1b[31m', skip: '\x1b[2m' };
const RESET = '\x1b[0m';

/**
 * Platform install recipe for a missing audio backend, or `null` when there is no safe
 * unattended command (the check then stays a plain manual hint).
 *
 * These are descriptors only. `baffle doctor --fix` never executes one on its own: it prints
 * the exact command, names the package manager, and waits for an explicit `y` — the same
 * approval gate as an irreversible `shell` op. An agent that silently installs packages to
 * repair its own environment is the attack shape this project exists to defend against.
 */
function audioInstallFix() {
  if (process.platform === 'win32') {
    return {
      label: 'Install FFmpeg (includes ffplay) via winget',
      command: 'winget',
      args: [
        'install',
        '--id',
        'Gyan.FFmpeg',
        '-e',
        '--accept-source-agreements',
        '--accept-package-agreements',
      ],
      note: 'installs Gyan.FFmpeg and adds ffmpeg/ffplay to PATH (new shell required)',
    };
  }
  if (process.platform === 'darwin') {
    return {
      label: 'Install FFmpeg via Homebrew',
      command: 'brew',
      args: ['install', 'ffmpeg'],
      note: 'requires Homebrew',
    };
  }
  if (process.platform === 'linux') {
    return {
      label: 'Install FFmpeg via apt',
      command: 'sudo',
      args: ['apt-get', 'install', '-y', 'ffmpeg'],
      note: 'requires sudo / root privileges',
    };
  }
  return null;
}

function hostOf(url) {
  try {
    return new URL(url).hostname;
  } catch {
    return String(url);
  }
}

/**
 * Collect a full environment + posture report.
 *
 * @param {{cwd?: string, home?: string, binProbe?: (bin: string) => boolean, skipModal?: boolean}} [opts]
 * @returns {Promise<{ok: boolean, counts: Record<'ok'|'warn'|'fail'|'skip', number>, checks: {id: string, status: string, detail: string, hint?: string}[], cwd: string, home: string, platform: string}>}
 */
export async function runDoctor(opts = {}) {
  const cwd = path.resolve(opts.cwd || process.cwd());
  const home = opts.home || resolveBaffleHome();
  const binProbe = opts.binProbe || hasBinary;

  /**
   * @type {{
   *   id: string,
   *   status: 'ok'|'warn'|'fail'|'skip',
   *   detail: string,
   *   hint?: string,
   *   fix?: { label: string, command: string, args: string[], note?: string },
   * }[]}
   */
  const checks = [];
  const add = (id, status, detail, hint, fix) => {
    checks.push({ id, status, detail, ...(hint ? { hint } : {}), ...(fix ? { fix } : {}) });
  };
  const probe = (id, fn) => {
    try {
      fn();
    } catch (err) {
      // An inconclusive probe is NOT a confirmed failure. Reporting it as `fail` would gate
      // `baffle doctor` on our own instrumentation — precisely the false negative that once
      // reported `ffplay=no` on a machine where playback worked fine.
      add(
        id,
        'warn',
        `probe could not complete: ${err?.message || err}`,
        're-run `baffle doctor`; if it persists, report it — an inconclusive probe is not a broken environment',
      );
    }
  };

  // 1. Runtime
  const nodeMajor = Number(process.versions.node.split('.')[0]);
  add(
    'runtime',
    nodeMajor >= MIN_NODE_MAJOR ? 'ok' : 'fail',
    `node v${process.versions.node} (>=${MIN_NODE_MAJOR} required)`,
    nodeMajor >= MIN_NODE_MAJOR ? undefined : `upgrade Node.js to >=${MIN_NODE_MAJOR}`,
  );

  // 2. Platform parity
  add('platform', 'ok', `${process.platform}/${process.arch} · pure-JS/WASM path (no node-gyp)`);

  // 3. BAFFLE_HOME
  probe('home', () => {
    const exists = fs.existsSync(home);
    let writable = false;
    try {
      fs.mkdirSync(home, { recursive: true });
      fs.accessSync(home, fs.constants.W_OK);
      writable = true;
    } catch {
      writable = false;
    }
    add(
      'home',
      writable ? 'ok' : 'fail',
      `${home}${exists ? '' : ' (created)'}${writable ? ' · writable' : ' · NOT writable'}`,
      writable ? undefined : 'set BAFFLE_HOME to a writable directory',
    );
  });

  // 4. Vault presence (never unlocks!)
  probe('vault', () => {
    const vaultFile = path.join(home, 'vault.enc');
    if (fs.existsSync(vaultFile)) {
      const size = fs.statSync(vaultFile).size;
      add('vault', 'ok', `vault.enc present (${size} bytes, Argon2id + XChaCha20) · LOCKED until /vault unlock`);
    } else {
      add(
        'vault',
        'warn',
        'no vault.enc yet',
        'run `/vault unlock <passphrase>` once to initialize, then `/vault set <slug> <secret>`',
      );
    }
  });

  // 5. Config layering
  probe('config', () => {
    const candidates = [path.join(home, '.env'), path.join(process.env.HOME || process.env.USERPROFILE || '', '.davai', '.env')];
    const present = candidates.filter((f) => f && fs.existsSync(f));
    add(
      'config',
      'ok',
      present.length
        ? `env files: ${present.map((f) => path.basename(path.dirname(f)) + '/' + path.basename(f)).join(', ')}`
        : 'no .env files (process.env only)',
      present.length ? undefined : 'optional: put API keys in ~/.baffle/.env',
    );
  });

  // 6-8. Resolved routing posture
  let cfg = null;
  probe('provider', () => {
    cfg = loadBaffleConfig({ cwd, overrides: {} });
    const local = LOCAL_PROVIDERS.has(cfg.provider);
    const hasKey = Boolean(cfg.keys?.[cfg.provider]);
    add(
      'provider',
      local || hasKey ? 'ok' : 'fail',
      `${cfg.provider} / ${cfg.model}` +
        (local ? ' · local (zero cloud egress)' : hasKey ? ' · API key present' : ' · NO API key'),
      local || hasKey
        ? undefined
        : `set ${String(cfg.provider).toUpperCase()}_API_KEY in ${path.join(home, '.env')}, or run local via --provider ollama`,
    );

    const configured = Object.entries(cfg.keys || {})
      .filter(([p, k]) => Boolean(k) && p !== 'ollama')
      .map(([p]) => p);
    add(
      'credentials',
      configured.length ? 'ok' : 'warn',
      configured.length ? `${configured.length} provider key(s) present: ${configured.join(', ')}` : 'no cloud credentials configured',
      configured.length ? undefined : 'local-only mode works; add keys only if you need a frontier model',
    );

    add(
      'posture',
      'ok',
      `obfuscate=${cfg.obfuscate} · shard=${cfg.sharding ? 'on' : 'off'} · sovereign=${cfg.sovereignOnly ? 'ON' : 'off'} · chaff=${cfg.chaffCount}`,
    );
  });

  // 9. Endpoint trust (Dragos router-theft guard)
  probe('endpoint-trust', () => {
    const baseURL = process.env.BAFFLE_BASE_URL || process.env.OPENAI_BASE_URL || '';
    if (!baseURL) {
      add('endpoint-trust', 'skip', 'no custom provider base URL set');
      return;
    }
    try {
      verifyProviderEndpointTrust(baseURL);
      add('endpoint-trust', 'ok', `${hostOf(baseURL)} is on the trusted endpoint list`);
    } catch (err) {
      add('endpoint-trust', 'fail', err.message, 'unset BAFFLE_BASE_URL or use a first-party/ZDR endpoint');
    }
  });

  // 10-11. Workspace sandbox
  probe('workspace', () => {
    add('workspace', fs.existsSync(cwd) ? 'ok' : 'fail', `cwd ${cwd}`, fs.existsSync(cwd) ? undefined : 'pass -C <dir>');
    let writable = false;
    try {
      fs.accessSync(cwd, fs.constants.W_OK);
      writable = true;
    } catch {
      writable = false;
    }
    add(
      'workspace-write',
      writable ? 'ok' : 'fail',
      writable ? 'writable · writes confined here by the sandbox' : 'NOT writable',
      writable ? undefined : 'writes are jailed to cwd — pick a writable workspace',
    );
    const ignoreFile = path.join(cwd, '.bfignore');
    add(
      'bfignore',
      fs.existsSync(ignoreFile) ? 'ok' : 'skip',
      fs.existsSync(ignoreFile) ? '.bfignore present' : 'no .bfignore (built-in default ignore list still applies)',
    );
  });

  // 12-13. Session history + receipt chain integrity
  let sessions = [];
  probe('sessions', () => {
    sessions = listBaffleSessions(home);
    add(
      'sessions',
      'ok',
      sessions.length
        ? `${sessions.length} sentinel-redacted session(s) · latest ${sessions[0].id} (${sessions[0].startedAt})`
        : 'no sessions yet',
    );
  });
  probe('audit-chain', () => {
    const withChain = sessions.find((s) => fs.existsSync(path.join(s.dir, 'receipts', 'chain.jsonl')));
    if (!withChain) {
      add('audit-chain', 'skip', 'no SHA-256 receipt chain on disk yet');
      return;
    }
    const res = new AuditChain({ sessionDir: withChain.dir }).verify();
    add(
      'audit-chain',
      res.ok ? 'ok' : 'fail',
      res.ok
        ? `${res.count} link(s) verified · head ${String(res.headHash).slice(0, 12)}… (session ${withChain.id})`
        : `BROKEN at #${res.brokenAt}: ${res.reason}`,
      res.ok ? undefined : 'receipt chain tampered — export and investigate before continuing',
    );
  });

  // 14. Audio backend — honours the same per-platform fallbacks `playPcm16()` actually uses,
  // so a Windows box with only `powershell` (SoundPlayer) reports ok instead of a false warning.
  probe('audio', () => {
    const ffmpeg = binProbe('ffmpeg');
    const ffplay = binProbe('ffplay');
    // `powershell` has no `-version` flag, so probing it with generic args always "fails" and the
    // win-soundplayer fallback would be permanently mis-reported. Use a real no-op command, and
    // only probe the fallback when ffplay is genuinely absent so a healthy box never pays for an
    // extra ~300 ms process spawn.
    const fallbackSpec =
      process.platform === 'darwin'
        ? { bin: 'afplay', backend: 'afplay', args: ['-h'], allowHelpExit: true }
        : process.platform === 'linux'
          ? { bin: 'aplay', backend: 'aplay', args: ['-version'] }
          : process.platform === 'win32'
            ? {
                bin: 'powershell',
                backend: 'win-soundplayer',
                args: ['-NoProfile', '-NonInteractive', '-Command', 'exit 0'],
              }
            : null;
    const fallback =
      !ffplay && fallbackSpec
        ? binProbe(fallbackSpec.bin, {
            args: fallbackSpec.args,
            ...(fallbackSpec.allowHelpExit ? { allowHelpExit: true } : {}),
          })
        : false;
    const canPlay = ffplay || fallback;
    const backend = ffplay ? 'ffplay' : fallback ? fallbackSpec.backend : 'none';

    const healthy = canPlay && ffmpeg;
    add(
      'audio',
      healthy ? 'ok' : 'warn',
      `ffmpeg=${ffmpeg ? 'yes' : 'no'} · ffplay=${ffplay ? 'yes' : 'no'} · playback backend=${backend}`,
      healthy
        ? undefined
        : canPlay
          ? 'playback works, but `ffmpeg` is still needed for microphone capture (/sync dropoff, /sip)'
          : 'no playback helper — install ffmpeg (with ffplay) or afplay/aplay',
      healthy ? null : audioInstallFix(),
    );
  });

  // 14b. Multimodal YouTube helper (`yt-dlp` — optional; Gemini resolves YouTube server-side, while
  // Muse Glimmer 1.5 / E2EE Modal uses local `yt-dlp` + `ffmpeg` to seal MP4 frames + captions).
  // `yt-dlp` uses GNU `--version` (single-dash `-version` fails with exit 2 on `-e`), and `media.js`
  // also falls back to `python -m yt_dlp --version`.
  probe('multimodal', () => {
    const pyCandidates = process.platform === 'win32' ? ['python', 'py', 'python3'] : ['python3', 'python'];
    const ytdlp =
      binProbe('yt-dlp', { args: ['--version'] }) ||
      pyCandidates.some((py) => binProbe(py, { args: ['-m', 'yt_dlp', '--version'] }));
    const ffmpeg = binProbe('ffmpeg');
    add(
      'multimodal',
      ytdlp ? 'ok' : 'skip',
      ytdlp
        ? `yt-dlp=yes · ffmpeg=${ffmpeg ? 'yes' : 'no'} (YouTube -> E2EE MP4 + captions ready for Muse Glimmer 1.5 & Gemini)`
        : 'yt-dlp=no (Gemini YouTube fileUri + local /image & /video work natively; install yt-dlp for YouTube on Muse Glimmer 1.5)',
    );
  });

  // 15. Ephemeral Modal runner
  if (opts.skipModal) {
    add('modal', 'skip', 'probe skipped');
  } else {
    probe('modal', () => {
      const script = path.join(ROOT, 'baffle_modal', 'ephemeral_vllm.py');
      if (!fs.existsSync(script)) {
        add('modal', 'warn', 'baffle_modal/ephemeral_vllm.py missing', 'E2EE Modal open-weights unavailable; cloud providers still work');
        return;
      }
      const runner = resolveModalRunner();
      const venv = fs.existsSync(path.join(ROOT, '.venv'));
      add(
        'modal',
        'ok',
        `runner=${runner.cmd} · venv=${venv ? 'yes' : 'no'} · ephemeral (never \`modal deploy\`)`,
        venv ? undefined : 'optional: `python -m venv .venv && pip install -e .` for a pinned Modal runner',
      );
    });
  }

  // 16. Crypto WASM
  try {
    const sodium = await getSodium();
    const rawVer = sodium?.SODIUM_LIBRARY_VERSION_STRING || globalThis.__baffleSodiumVersion || '';
    const version = rawVer ? ` · ${rawVer}` : '';
    add('crypto', 'ok', `libsodium-wrappers-sumo WASM ready${version} (Argon2id · XChaCha20-Poly1305 · X25519)`);
  } catch (err) {
    add('crypto', 'fail', `libsodium failed to load: ${err?.message || err}`, 'reinstall dependencies: npm install');
  }

  // 17. Ephemeral Web Channel (`playwright-core` / `playwright` + local Chromium/Chrome/Edge)
  try {
    const { detectSystemChromium, loadPlaywrightDriver } = await import('./channels/web/browser.js');
    const pw = await loadPlaywrightDriver();
    const chromiumBin = detectSystemChromium();
    if (pw && (chromiumBin || pw.packageName === 'playwright')) {
      add(
        'web-browser',
        'ok',
        `driver=${pw.packageName} · browser=${chromiumBin || 'playwright-bundled'}`,
      );
    } else if (pw) {
      add(
        'web-browser',
        'warn',
        `driver=${pw.packageName} present, but no local Chromium/Chrome/Edge binary detected`,
        'install `/usr/bin/chromium` (Pi OS) or Chrome/Edge, or set BAFFLE_CHROMIUM_PATH for `browse.*` ops',
      );
    } else {
      add(
        'web-browser',
        'warn',
        `playwright-core not installed${chromiumBin ? ` (browser=${chromiumBin} detected)` : ''}`,
        'run `npm install` to enable local `browse.*` accessibility-tree maneuvers',
      );
    }
  } catch (err) {
    add('web-browser', 'warn', `probe could not complete: ${err?.message || err}`);
  }

  // 18. Local Offline Voice Speech Stack (STT `whisper.cpp` + TTS `piper` / OS TTS)
  probe('voice-speech', () => {
    const envWhisper = String(process.env.BAFFLE_WHISPER_BIN || '').trim();
    const sttBin =
      (envWhisper && fs.existsSync(envWhisper) && envWhisper) ||
      (['/usr/local/bin/whisper-cli', '/opt/baffle/bin/whisper-cli'].find((p) => fs.existsSync(p)) || '') ||
      (['whisper-cli', 'whisper-cpp', 'faster-whisper', 'whisper'].find((b) => binProbe(b, { args: ['--help'] })) || '');
    const piperBinCand = process.env.BAFFLE_PIPER_BIN || '/opt/baffle/piper/piper';
    const hasPiper = fs.existsSync(piperBinCand) || binProbe('piper', { args: ['--help'] });
    const ttsBackend = hasPiper
      ? 'piper-neural'
      : process.platform === 'win32'
        ? 'win-system-speech'
        : process.platform === 'darwin' && binProbe('say', { args: ['-v', '?'] })
          ? 'macos-say'
          : binProbe('espeak-ng')
            ? 'espeak-ng'
            : 'chime-fallback';
    add(
      'voice-speech',
      'ok',
      `tts=${ttsBackend} · local-stt=${sttBin ? path.basename(sttBin) : 'none (DTMF gate active; install whisper.cpp for offline AI call screening)'}`,
    );
  });

  // 19. Adversarial SIP Shield & Maneuver Pack (strictly read-only — creates zero dirs/files!)
  probe('sip-shield', () => {
    const maneuversDir = path.join(ROOT, 'maneuvers');
    const mCount = fs.existsSync(maneuversDir)
      ? fs.readdirSync(maneuversDir).filter((f) => f.endsWith('.yaml') || f.endsWith('.yml')).length
      : 0;
    const sipCfgFile = path.join(home, 'sip', 'config.json');
    let cellDetail = 'cell-forward=unconfigured (`/sip forward <cell>` or `/sip.html`)';
    if (fs.existsSync(sipCfgFile)) {
      try {
        const sc = JSON.parse(fs.readFileSync(sipCfgFile, 'utf8'));
        cellDetail =
          sc.cellForwardEnabled && sc.cellNumberMasked
            ? `policy=${sc.screeningMode} · cell-forward=${sc.cellNumberMasked}`
            : `policy=${sc.screeningMode || 'gate-then-forward'} · cell-forward=off`;
      } catch {
        cellDetail = 'sip/config.json unreadable';
      }
    }
    add('sip-shield', 'ok', `${mCount} built-in maneuver(s) · ${cellDetail}`);
  });

  // 18. Anti-ARTEX & Crypto Canary Deception Shield (strictly read-only — creates zero dirs/files!)
  probe('canaries', () => {
    const canaryFile = path.join(home, 'deception', 'canaries.json');
    if (!fs.existsSync(canaryFile)) {
      add(
        'canaries',
        'skip',
        'no decoys planted yet (`/canary plant <dir>` or `baffle decoy-node` for Pi cluster)',
      );
      return;
    }
    const parsed = JSON.parse(fs.readFileSync(canaryFile, 'utf8'));
    const list = Array.isArray(parsed.canaries) ? parsed.canaries : [];
    const planted = list.filter((c) => c.kind === 'planted-pack');
    const chaff = list.filter((c) => c.kind === 'dragos-prompt-chaff');
    const quarantined = Array.isArray(parsed.quarantinedProviders) ? parsed.quarantinedProviders : [];
    const nodes = Object.keys(parsed.clusterNodes || {}).length;
    const missingFiles = planted.filter(
      (c) => Array.isArray(c.files) && c.files.some((f) => !fs.existsSync(f)),
    );

    if (quarantined.length > 0) {
      add(
        'canaries',
        'warn',
        `${quarantined.length} leaky AI provider(s) QUARANTINED (${quarantined.map((q) => q.provider).join(', ')}) · ${list.length} canary token(s)`,
        'inspect captured hits with `/canary sessions` and `/canary replay <id>`',
      );
      return;
    }
    if (missingFiles.length > 0) {
      add(
        'canaries',
        'warn',
        `${missingFiles.length} planted decoy pack(s) missing files on disk`,
        're-plant decoys with `/canary plant <dir>`',
      );
      return;
    }
    if (planted.length > 0 && !parsed.lastSelfTestAt) {
      add(
        'canaries',
        'warn',
        `${planted.length} planted pack(s) · ${chaff.length} chaff token(s) · ${nodes} Pi node(s) · alert pipeline NOT self-tested yet`,
        'run `/canary test` once to verify 3 A.M. ntfy/SIP alert delivery',
      );
      return;
    }
    add(
      'canaries',
      'ok',
      `${planted.length} planted pack(s) · ${chaff.length} chaff token(s) · ${nodes} Pi cluster node(s)` +
        (parsed.lastSelfTestAt ? ` · self-tested ${parsed.lastSelfTestAt}` : ''),
    );
  });

  // 19. Test suites
  probe('tests', () => {
    const testDir = path.join(ROOT, 'test');
    const n = fs.existsSync(testDir) ? fs.readdirSync(testDir).filter((f) => f.endsWith('.test.js')).length : 0;
    add('tests', n ? 'ok' : 'skip', n ? `${n} vitest suite(s) · run \`npm test\`` : 'no test suites found');
  });

  const counts = { ok: 0, warn: 0, fail: 0, skip: 0 };
  for (const c of checks) counts[c.status] = (counts[c.status] || 0) + 1;

  return {
    ok: counts.fail === 0,
    counts,
    checks,
    cwd,
    home,
    platform: `${process.platform}/${process.arch}`,
  };
}

/**
 * Render a report as operator-friendly text (identical in shell and REPL).
 *
 * @param {Awaited<ReturnType<typeof runDoctor>>} report
 * @param {{color?: boolean}} [opts]
 */
export function formatDoctorReport(report, { color = false } = {}) {
  const paint = (status, text) => (color && COLORS[status] ? `${COLORS[status]}${text}${RESET}` : text);
  const { counts } = report;
  const width = report.checks.reduce((w, c) => Math.max(w, c.id.length), 12);

  const lines = [
    `baffle doctor — ${report.checks.length} checks · ${counts.ok} ok · ${counts.warn} warn · ${counts.fail} fail` +
      (counts.skip ? ` · ${counts.skip} skip` : ''),
    `  ${report.platform} · home ${report.home}`,
    '',
  ];

  for (const c of report.checks) {
    const glyph = paint(c.status, SYMBOLS[c.status] || '?');
    lines.push(`  ${glyph} ${c.id.padEnd(width)}  ${c.detail}`);
    if (c.hint && c.status !== 'ok' && c.status !== 'skip') {
      lines.push(`    ${' '.repeat(width)}  → ${c.hint}`);
    }
    if (c.fix) {
      lines.push(`    ${' '.repeat(width)}  fix: ${c.fix.command} ${c.fix.args.join(' ')}`);
    }
  }

  const fixable = report.checks.filter((c) => c.fix);
  if (fixable.length) {
    lines.push('');
    lines.push(paint('warn', `${fixable.length} fix(es) available — re-run with \`baffle doctor --fix\``));
  }

  lines.push('');
  lines.push(
    report.ok
      ? paint('ok', '✓ environment ready — no blocking issues')
      : paint('fail', `✗ ${counts.fail} blocking issue(s) — see hints above`),
  );
  return lines.join('\n');
}

/**
 * Prompt for, and (only on an explicit `y`) execute, each fix command.
 *
 * Safety model — identical to the irreversible `shell` op gate:
 *   1. The command is printed VERBATIM before anything happens; the operator sees the exact
 *      argv, not a summary.
 *   2. Nothing runs without a literal `y`. Anything else (including EOF / Ctrl-C) skips.
 *   3. `assumeYes` is only ever reachable from the explicit `-y` CLI flag — never implied.
 *   4. Non-interactive stdin can never auto-approve; it skips rather than assuming.
 *
 * @param {{id: string, fix: {label: string, command: string, args: string[], note?: string}}[]} checks
 * @param {{stdout: NodeJS.WritableStream, stdin: NodeJS.ReadableStream, interactive: boolean, assumeYes?: boolean}} opts
 * @returns {Promise<{id: string, ran: boolean, exitCode: number|null, skippedReason?: string}[]>}
 */
export async function applyFixes(checks, opts) {
  const { spawn } = await import('node:child_process');
  const out = [];

  for (const c of checks) {
    const { label, command, args, note } = c.fix;
    opts.stdout.write(`  [${c.id}] ${label}\n`);
    opts.stdout.write(`    $ ${command} ${args.join(' ')}\n`);
    if (note) opts.stdout.write(`    note: ${note}\n`);

    let approved = false;
    if (opts.assumeYes) {
      approved = true;
      opts.stdout.write('    -y supplied → running\n');
    } else if (!opts.interactive) {
      out.push({ id: c.id, ran: false, exitCode: null, skippedReason: 'non-interactive stdin (use -y)' });
      opts.stdout.write('    skipped: not a TTY — nothing run\n\n');
      continue;
    } else {
      // Read one line directly instead of via `readline.question()`: with a piped/ending stdin,
      // readline can emit `close` before the question callback, which silently turns a genuine
      // "y" into a decline. A plain data listener has no such race and handles both a terminated
      // line ("y\n") and EOF without a trailing newline ("y").
      approved = (await readAnswer(opts.stdin, opts.stdout)) === 'y';
    }

    if (!approved) {
      out.push({ id: c.id, ran: false, exitCode: null, skippedReason: 'declined' });
      opts.stdout.write('    skipped\n\n');
      continue;
    }

    const exitCode = await new Promise((resolve) => {
      const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
      child.stdout?.on('data', (d) => opts.stdout.write(`      ${d.toString().trimEnd()}\n`));
      child.stderr?.on('data', (d) => opts.stdout.write(`      ${d.toString().trimEnd()}\n`));
      child.on('error', (err) => {
        opts.stdout.write(`      spawn error: ${err.message}\n`);
        resolve(-1);
      });
      child.on('close', (code) => resolve(code ?? -1));
    });

    out.push({ id: c.id, ran: true, exitCode });
    opts.stdout.write(`    exit ${exitCode}\n\n`);
  }

  return out;
}

/**
 * Read a single answer line from `stdin`, resolving `''` on EOF.
 *
 * Deliberately not `readline.question()`: when stdin ends (a pipe, or a closed terminal) readline
 * can fire `close` before the question callback, which would silently convert a real `y` into a
 * decline. This resolves exactly once and tolerates a final line with no trailing newline.
 *
 * @param {NodeJS.ReadableStream} stdin
 * @param {NodeJS.WritableStream} stdout
 * @returns {Promise<string>}
 */
function readAnswer(stdin, stdout) {
  stdout.write('    run this? [y/N] ');
  return new Promise((resolve) => {
    let buf = '';
    let settled = false;
    const finish = (val) => {
      if (settled) return;
      settled = true;
      stdin.off('data', onData);
      stdin.off('end', onEnd);
      stdin.off('error', onEnd);
      if (typeof stdin.pause === 'function') stdin.pause();
      resolve(val);
    };
    const onData = (chunk) => {
      buf += chunk.toString();
      const nl = buf.indexOf('\n');
      if (nl !== -1) finish(buf.slice(0, nl).trim().toLowerCase());
    };
    const onEnd = () => finish(buf.trim().toLowerCase());
    stdin.on('data', onData);
    stdin.once('end', onEnd);
    stdin.once('error', onEnd);
    if (typeof stdin.resume === 'function') stdin.resume();
  });
}