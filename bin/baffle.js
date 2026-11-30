#!/usr/bin/env node
/**
 * `baffle` Cross-Platform CLI & Interactive REPL Entry Point (`bin/baffle.js`).
 *
 * Works identically on Windows (`win32`), macOS (`darwin`), and Linux / Raspberry Pi (`arm64`)!
 */
import process from 'node:process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(fs.readFileSync(path.join(HERE, '..', 'package.json'), 'utf8'));

export const HELP_TEXT = `baffle ${pkg.version} — ephemeral sentinel REPL, spread-spectrum modem & SIP switchboard

USAGE
  baffle                           launch interactive Ink TUI REPL
  baffle "audit this repo"         start REPL with initial prompt
  baffle -p "summarize README.md"  one-shot headless print mode (wipes keys on exit)
  baffle --pocket                  serve Baffle Pocket iOS PWA + print terminal QR to install offline!
  baffle --resume [id]             resume sentinel-redacted session (hydrates w/ vault unlock)
  baffle doctor [--json]           check environment, keys, vault, sandbox, audit chain & audio (also /doctor)
      --fix [-y]                   print a fix command for each failing check and run it only on explicit "y"
  baffle forge <profiles|dataset|train|eval>  Section 9 Inkling-2-Mini / Qwen3.8-27B tuning & ablation CLI

OPTIONS
  -p, --print              headless stdout mode (no TUI)
      --json               newline-delimited JSON event stream
  -y, --yes                auto-approve irreversible ops in headless mode
      --yolo               auto-approve irreversible ops in REPL too
  -m, --model <id>         override model id (e.g. inkling-2-mini | deepseek-v4.1-flash-1017)
      --provider <name>    anthropic | openrouter | gemini | openai | grok | ollama | llamacpp
      --modal [gpu]        spawn ephemeral E2EE Modal cluster (1xb200 | 4xh100 | 4xb200) on launch!
      --sovereign          block all 3rd-party cloud APIs (allow ONLY local or E2EE Modal)
      --obfuscate <level>  off | pii | full-ast (default: pii)
      --shard              rotate turns across uncorrelated ZDR providers
      --chaff <0..4>       dispatch k synthetic decoy queries per turn
      --pocket             start ephemeral LAN server + QR for offline iPhone PWA install
      --sessions           list local sentinel-redacted sessions
      --resume [id]        reopen prior session
  -C, --cwd <dir>          set workspace directory
  -h, --help               show help
  -v, --version            show version
`;

export class UsageError extends Error {}

/**
 * `baffle doctor [--json] [-C <dir>]` — same report as the REPL `/doctor` command.
 * Read-only: never unlocks the vault, never writes a session, never spawns a GPU.
 */
export async function runDoctorCli(argv = [], { stdout = process.stdout, stdin = process.stdin } = {}) {
  const { runDoctor, formatDoctorReport, applyFixes } = await import('../src/doctor.js');
  let json = false;
  let fix = false;
  let yes = false;
  let cwd = process.cwd();
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--json') json = true;
    else if (a === '--fix') fix = true;
    else if (a === '-y' || a === '--yes') yes = true;
    else if (a === '-C' || a === '--cwd') cwd = argv[++i] || cwd;
    else if (a.startsWith('-')) throw new UsageError(`Unknown flag for \`baffle doctor\`: ${a}`);
  }
  // `--json` promises machine-readable stdout, so an interactive prompt would corrupt it.
  if (json && (fix || yes)) {
    throw new UsageError('`--json` cannot be combined with `--fix`/`--yes` (prompts corrupt the JSON stream)');
  }
  let report;
  try {
    report = await runDoctor({ cwd });
  } catch (err) {
    if (!json) throw err;
    stdout.write(JSON.stringify({ ok: false, error: String(err?.message || err) }) + '\n');
    return 1;
  }
  if (json) {
    stdout.write(JSON.stringify(report, null, 2) + '\n');
    return report.ok ? 0 : 1;
  }
  stdout.write(formatDoctorReport(report, { color: Boolean(stdout.isTTY) }) + '\n');

  if (!fix) return report.ok ? 0 : 1;

  const fixable = report.checks.filter((c) => c.fix);
  if (!fixable.length) {
    stdout.write('\nNothing to fix — no check offered an install command.\n');
    return report.ok ? 0 : 1;
  }

  stdout.write(`\n${fixable.length} fix(es) available. Nothing runs without an explicit "y".\n\n`);
  const results = await applyFixes(fixable, {
    stdout,
    stdin,
    interactive: Boolean(stdin.isTTY && stdout.isTTY),
    assumeYes: yes,
  });

  const ran = results.filter((r) => r.ran);
  const skipped = results.filter((r) => !r.ran);
  const failed = ran.filter((r) => r.exitCode !== 0);
  stdout.write(
    `\nfixed-proposal summary: ${ran.length} run · ${skipped.length} skipped · ${failed.length} failed\n`,
  );
  if (failed.length) return 1;
  // Re-evaluate health if any fix ran; otherwise preserve the initial blocking-failure verdict
  // so declining/skipping a warning fix on a broken workspace still exits non-zero.
  if (ran.length) {
    const after = await runDoctor({ cwd });
    return after.ok ? 0 : 1;
  }
  return report.ok ? 0 : 1;
}

export function parseBaffleArgs(argv) {
  const out = { overrides: {}, words: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i];
    switch (a) {
      case '-h':
      case '--help':
        out.help = true;
        break;
      case '-v':
      case '--version':
        out.version = true;
        break;
      case '-p':
      case '--print':
        out.print = true;
        break;
      case '--json':
        out.json = true;
        out.print = true;
        break;
      case '-y':
      case '--yes':
        out.yes = true;
        break;
      case '--yolo':
        out.yes = true;
        out.overrides.BAFFLE_YOLO = 'true';
        break;
      case '-m':
      case '--model': {
        const m = next();
        out.overrides.BAFFLE_MODEL = m;
        out.overrides.BAFFLE_MODAL_MODEL = m;
        break;
      }
      case '--provider':
        out.overrides.BAFFLE_PROVIDER = next();
        break;
      case '--modal': {
        const maybeGpu = argv[i + 1] && !argv[i + 1].startsWith('-') ? next() : '4xh100';
        out.modalGpu = maybeGpu;
        out.overrides.BAFFLE_MODAL_GPU = maybeGpu;
        break;
      }
      case '--obfuscate':
        out.overrides.BAFFLE_OBFUSCATE = next();
        break;
      case '--shard':
        out.overrides.BAFFLE_SHARD = 'true';
        break;
      case '--sovereign':
        out.overrides.BAFFLE_SOVEREIGN_ONLY = 'true';
        break;
      case '--chaff':
        out.overrides.BAFFLE_CHAFF = next();
        break;
      case '--pocket':
        out.pocket = true;
        break;
      case '--sessions':
        out.sessions = true;
        break;
      case '--doctor':
        out.doctor = true;
        break;
      case '--resume':
        out.resume = argv[i + 1] && !argv[i + 1].startsWith('-') ? next() : true;
        break;
      case '-C':
      case '--cwd':
        out.cwd = next();
        break;
      default:
        if (a.startsWith('-')) throw new UsageError(`Unknown flag: ${a}\n\n${HELP_TEXT}`);
        out.words.push(a);
    }
  }
  out.input = out.words.join(' ').trim();
  return out;
}

async function main() {
  const rawArgv = process.argv.slice(2);
  if (rawArgv[0] === 'doctor') {
    return runDoctorCli(rawArgv.slice(1));
  }
  if (rawArgv[0] === 'forge') {
    const sub = (rawArgv[1] || 'profiles').toLowerCase();
    const { SOVEREIGN_MODEL_PROFILES, buildForgeDataset, runForgeEval } = await import('../src/forge/index.js');
    const { resolveBaffleHome, createBaffleSession } = await import('../src/session/bootstrap.js');
    if (sub === 'profiles') {
      for (const [k, p] of Object.entries(SOVEREIGN_MODEL_PROFILES)) {
        process.stdout.write(`${k.padEnd(20)} ${p.id} [${p.license || 'open'}] — ${p.architecture}\n`);
        process.stdout.write(`  GPU/Local: ${p.recommendedGpu} · Active: ${p.activeParams || '-'}\n`);
      }
      return 0;
    }
    if (sub === 'dataset') {
      const home = resolveBaffleHome();
      const positional = rawArgv.slice(2).filter((a) => !a.startsWith('-'));
      const outDir = positional[0] || path.join(home, 'forge_data');
      const baffleOnly = rawArgv.includes('--baffle-only');
      const ds = buildForgeDataset({
        sessionsDir: path.join(home, 'sessions'),
        importedRootDir: path.join(home, 'imported_sessions'),
        includeSiblingHarnesses: !baffleOnly,
        outDir,
        returnRows: false,
      });
      const byH = Object.entries(ds.byHarness || {})
        .map(([h, n]) => `${h}=${n}`)
        .join(', ');
      const mbSft = (ds.sftBytes / (1024 * 1024)).toFixed(2);
      const mbDpo = (ds.dpoBytes / (1024 * 1024)).toFixed(2);
      process.stdout.write(
        `✓ Baffle Forge dataset written to ${outDir}\n` +
          `  Sessions scanned : ${ds.scannedSessions} (deduped across local + imported; ${ds.skippedRawSecretTurns} raw-secret turns skipped)\n` +
          `  SFT trajectories : ${ds.sftCount} (${mbSft} MB) -> sft_trajectories.jsonl [${byH || 'seeds'}]\n` +
          `  5-way DPO pairs  : ${ds.dpoCount} (${mbDpo} MB) -> dpo_pairs.jsonl\n`,
      );
      return 0;
    }
    if (sub === 'train') {
      const { spawn } = await import('node:child_process');
      const { resolveModalRunner, resolveHfModelId } = await import('../src/baffle/modal_ephemeral.js');
      const home = resolveBaffleHome();
      const dataDir = path.join(home, 'forge_data');
      let sftFile = path.join(dataDir, 'sft_trajectories.jsonl');
      let dpoFile = path.join(dataDir, 'dpo_pairs.jsonl');
      let baseModel = 'thinkingmachines/Inkling-2-Mini';
      let adapterName = 'inkling2_26b_bf_ops_v1';
      let gpu = 'B200';
      let loraRank = '32';
      let dryRun = false;

      const restArgs = rawArgv.slice(2);
      for (let i = 0; i < restArgs.length; i++) {
        const a = restArgs[i];
        if (a === '--model' || a === '-m') baseModel = resolveHfModelId(restArgs[++i] || baseModel);
        else if (a === '--adapter') adapterName = restArgs[++i] || adapterName;
        else if (a === '--gpu') gpu = restArgs[++i] || gpu;
        else if (a === '--rank') loraRank = restArgs[++i] || loraRank;
        else if (a === '--sft-file') sftFile = restArgs[++i] || sftFile;
        else if (a === '--dpo-file') dpoFile = restArgs[++i] || dpoFile;
        else if (a === '--no-dpo') dpoFile = '';
        else if (a === '--dry-run') dryRun = true;
      }

      if (!fs.existsSync(sftFile)) {
        process.stderr.write(`Missing ${sftFile} — run \`baffle forge dataset\` first.\n`);
        return 1;
      }

      const trainerScript = path.join(HERE, '..', 'baffle_modal', 'forge_trainer.py');
      const runner = resolveModalRunner();
      // Swap `ephemeral_vllm.py` in `runner.prefixArgs` for `forge_trainer.py`
      const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? trainerScript : x));
      const fullArgs = [
        ...modalArgs,
        '--base-model',
        baseModel,
        '--sft-file',
        sftFile,
        ...(dpoFile && fs.existsSync(dpoFile) ? ['--dpo-file', dpoFile] : []),
        '--adapter-name',
        adapterName,
        '--gpu',
        gpu,
        '--lora-rank',
        String(loraRank),
      ];

      process.stdout.write(
        `Baffle Forge LoRA SFT + DPO Trainer\n` +
          `  Base Model : ${baseModel}\n` +
          `  Adapter    : /cache/loras/${adapterName} (rank=${loraRank}, Attention + MLP/MoE)\n` +
          `  GPU        : ${gpu}\n` +
          `  SFT Data   : ${sftFile} (${(fs.statSync(sftFile).size / (1024 * 1024)).toFixed(2)} MB)\n` +
          `  DPO Data   : ${dpoFile && fs.existsSync(dpoFile) ? `${dpoFile} (${(fs.statSync(dpoFile).size / (1024 * 1024)).toFixed(2)} MB)` : 'none'}\n` +
          `  Command    : ${runner.cmd} ${fullArgs.join(' ')}\n`,
      );
      if (dryRun) return 0;

      const exitCode = await new Promise((resolve, reject) => {
        const child = spawn(runner.cmd, fullArgs, {
          stdio: 'inherit',
          env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
        });
        child.on('error', reject);
        child.on('close', (code) => resolve(code ?? 1));
      });
      return exitCode;
    }
    if (sub === 'eval') {
      const arm = (rawArgv[2] || 'A1').toUpperCase() === 'A0' ? 'A0' : 'A1';
      const s = await createBaffleSession({ overrides: parseBaffleArgs(rawArgv.slice(3)).overrides });
      try {
        const rep = await runForgeEval({ adapter: s.router, arm });
        process.stdout.write(JSON.stringify(rep, null, 2) + '\n');
      } finally {
        await s.teardown('forge-eval');
      }
      return 0;
    }
    process.stderr.write('Usage: baffle forge <profiles | dataset [outDir] | train [--dry-run] | eval [A0|A1]>\n');
    return 2;
  }

  const args = parseBaffleArgs(rawArgv);
  if (args.help) {
    process.stdout.write(HELP_TEXT);
    return 0;
  }
  if (args.version) {
    process.stdout.write(`${pkg.version}\n`);
    return 0;
  }

  if (args.doctor) {
    return runDoctorCli(rawArgv.filter((a) => a !== '--doctor'));
  }

  if (args.sessions) {
    const { listBaffleSessions } = await import('../src/session/bootstrap.js');
    const rows = listBaffleSessions();
    if (!rows.length) {
      process.stdout.write('No baffle sessions yet.\n');
      return 0;
    }
    for (const s of rows) {
      process.stdout.write(
        `${s.id}  ${s.startedAt}  ${s.provider}/${s.model}  obf=${s.obfuscate}(${s.symbolCount ?? 0} @sym)  ${s.cwd}\n`,
      );
    }
    return 0;
  }

  if (args.pocket) {
    const { startPocketServer } = await import('../src/server/pocket_server.js');
    const {
      encodeQrMatrix,
      renderQrUnicodeHalfBlocks,
      renderDualQrPair,
    } = await import('../src/channels/modem/fountain_qr.js');
    const { exportSyncBundle, createFountainQrStream } = await import('../src/channels/modem/acoustic_sync.js');
    const { listBaffleSessions } = await import('../src/session/bootstrap.js');

    const srv = await startPocketServer();
    const appUrl = `${srv.httpsUrl}/?mode=fountain`;
    const dual = renderDualQrPair(
      { title: '[1] Open Baffle Pocket (HTTPS)', subtitle: appUrl, data: appUrl },
      { title: '[2] Optional iOS Root CA (.crt)', subtitle: srv.caUrl, data: srv.caUrl },
      { quiet: 3, ansiHighContrast: true, columns: process.stdout.columns || 100 },
    );

    const latest = listBaffleSessions()[0] || null;
    const bundle = await exportSyncBundle({
      sessionDir: latest?.dir || null,
      sessionId: latest?.id || 'pocket-cli',
      maxTranscriptTurns: 24,
      psk: 'baffle-pocket-sync',
    });
    const stream = createFountainQrStream(bundle.encryptedBytes, { sliceBytes: 54 });

    process.stdout.write(
      `\n  Baffle Pocket iPhone Onboarding + Auto-Fountain Sync (HTTPS + HTTP single-port mux)\n` +
        `  · Scan [1] to open Pocket now (Chrome: Advanced -> Proceed · Safari: Show Details -> Visit Website)\n` +
        `  · Note on iOS Root CA [2]: Chrome cannot install iOS profiles! Open ${srv.caUrl} in SAFARI,\n` +
        `    install under Settings -> Profile Downloaded, THEN enable Settings -> General -> About ->\n` +
        `    Certificate Trust Settings -> "${srv.caCommonName || 'Baffle Pocket Root CA'}" (both steps required by Apple!).\n` +
        `  · PC Loopback: http://127.0.0.1:${srv.port}  (Press Ctrl+C to stop)\n\n` +
        dual +
        '\n\n  Waiting for phone connection (Fountain-QR stream starts automatically on connect)…\n',
    );

    let animTimer = null;
    let drawnLines = 0;

    const stopAnim = () => {
      if (animTimer) {
        clearInterval(animTimer);
        animTimer = null;
      }
      process.stdout.write('\x1b[?25h'); // restore cursor
    };

    srv.onClientReady?.((info) => {
      if (animTimer) return;
      process.stdout.write(
        `\n  ✓ Phone connected (${info.secure ? 'HTTPS' : 'HTTP'})! Tap "Start Camera Scan" on phone (${stream.totalBytes} B = ${stream.K} slices):\n\n` +
          '\x1b[?25l',
      );
      const drawNext = () => {
        const f = stream.nextFrame();
        const hiQr = renderQrUnicodeHalfBlocks(encodeQrMatrix(f.droplet), {
          quiet: 4,
          ansiHighContrast: true,
        });
        const qrRows = hiQr.split('\n');
        // Keep header < 54 chars with \x1b[K so it NEVER wraps and shifts cursor-up count!
        const header = `  Frame #${String(f.seq).padEnd(4)} · ${stream.K} slices · QR ${f.qrSize}x${f.qrSize}\x1b[K`;
        const allRows = [header, ...qrRows];
        if (drawnLines > 0) {
          process.stdout.write(`\x1b[${drawnLines}A\r`);
        }
        process.stdout.write(allRows.join('\n') + '\n');
        drawnLines = allRows.length;
      };
      drawNext();
      animTimer = setInterval(drawNext, 240);
    });

    await new Promise((resolve) => {
      srv.onFountainComplete?.((done) => {
        stopAnim();
        process.stdout.write(
          `\n  ✓ Fountain-QR Sync 100% COMPLETE on Phone (${done.bytes} B stored in Pocket)! Closing server.\n`,
        );
        resolve();
      });
      process.once('SIGINT', resolve);
      process.once('SIGTERM', resolve);
    });
    stopAnim();
    await srv.close();
    return 0;
  }

  const interactive = !args.print && process.stdout.isTTY && process.stdin.isTTY;
  if (!interactive) {
    if (!args.input) {
      process.stderr.write('Pass a prompt or run interactively in a terminal.\n');
      return 2;
    }
    const { runBaffleHeadless } = await import('../src/headless.js');
    return runBaffleHeadless(args.input, {
      json: args.json,
      yes: args.yes,
      cwd: args.cwd,
      overrides: args.overrides,
      resume: args.resume,
      modalGpu: args.modalGpu,
    });
  }

  const { startBaffleTui } = await import('../src/ui/start.js');
  return startBaffleTui({
    input: args.input,
    cwd: args.cwd,
    overrides: args.overrides,
    resume: args.resume,
    modalGpu: args.modalGpu,
  });
}

function normExecPath(p) {
  const resolved = path.resolve(p);
  let real = resolved;
  try {
    real = fs.realpathSync(resolved);
  } catch {
    /* keep resolved */
  }
  return process.platform === 'win32' ? real.toLowerCase() : real;
}

const isMain =
  Boolean(process.argv[1]) &&
  normExecPath(process.argv[1]) === normExecPath(fileURLToPath(import.meta.url));

if (isMain) {
  main()
    .then((code) => process.exit(code ?? 0))
    .catch((err) => {
      process.stderr.write(`${err?.message || err}\n`);
      process.exit(err instanceof UsageError ? 2 : 1);
    });
}