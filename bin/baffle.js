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
  baffle appliance [--port 8080] [--host 0.0.0.0]  run 24/7 Pi 4 / Pi 5 home SIP shield & 1-click Web UI (/app.html)
  baffle decoy-node [--persona <id>] [--hub <url>] [--secret <hex>]  run Pi cluster Anti-ARTEX / crypto wallet mimic node
  baffle serve [-m <model>] [--modal [gpu]] [--lora <id>] [--port 8090]  serve E2EE Modal worker as local OpenAI /v1 API (for davai --baffle!)
  baffle doctor [--json]           check environment, keys, vault, sandbox, audit chain & audio (also /doctor)
      --fix [-y]                   print a fix command for each failing check and run it only on explicit "y"
  baffle model teardown [--all|--dry-run|--json|<ap-...>]  destroy active Modal app instances (also baffle modal ...)
  baffle forge <profiles|template|pathclear|dflash|ut-bench|harvest|dataset|validate|distill|rollout|cache|inspect|train|resume|merge|quantize|eval|jobs|diag>  Sovereign LoRA SFT/RFT/cDPO & UltraTerminal CLI

OPTIONS
  -p, --print              headless stdout mode (no TUI)
      --json               newline-delimited JSON event stream
  -y, --yes                auto-approve irreversible ops in headless mode
      --yolo               auto-approve irreversible ops in REPL too
      --code-mode          enable transactional Copy-on-Write JS DSL (\`tx\` op; also BAFFLE_CODE_MODE=true)
  -m, --model <id>         override model id (e.g. inkling-2-mini | deepseek-v4.1-flash-1017)
      --provider <name>    anthropic | openrouter | gemini | openai | grok | ollama | llamacpp
      --modal [gpu]        spawn ephemeral E2EE Modal cluster (1xb200 | 4xh100 | 4xb200) on launch!
      --gpu-snapshot       enable Modal TP=1 GPU memory snapshot + post-restore X25519 key minting (~25-40s warm boot)
      --ctx <tokens>       override Modal vLLM --max-model-len (Inkling-2-Mini default: 262144 on B200, up to 1048576 / 1M!)
      --sovereign          block all 3rd-party cloud APIs (allow ONLY local or E2EE Modal)
      --obfuscate <level>  off | pii | full-ast (default: pii)
      --shard              rotate turns across uncorrelated ZDR providers
      --chaff <0..4>       dispatch k synthetic decoy queries per turn
      --web [port]         launch live Agent Web Workbench (/agent.html) alongside TUI (default port: 45960)
      --web-key <token>    set explicit Web GUI access key (default: random 256-bit ephemeral key per boot; or BAFFLE_WEB_KEY)
      --no-web-auth        disable Web GUI access key on loopback 127.0.0.1 (refused on non-loopback hosts)
      --open               auto-open Agent Web Workbench in default browser (implies --web)
      --copy-url           copy Agent Web Workbench URL (with ?key=...) to clipboard on launch (implies --web)
      --port <port>        serve Baffle Agent GUI, Studio & Telemetry Monitor (/agent.html, /serve.html, /monitor.html, /lab.html, /forge.html)
      --host <addr>        bind address for --web / --port server (default: 127.0.0.1)
      --pocket             start ephemeral LAN server + QR for offline iPhone PWA install
      --name <name>        name session & terminal/browser tab as baffle-<name> (also /name <name>)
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
      case '--code-mode':
        out.codeMode = true;
        out.overrides.BAFFLE_CODE_MODE = 'true';
        break;
      case '--overwhelm':
        out.overwhelm = true;
        out.overrides.BAFFLE_OVERWHELM = 'true';
        break;
      case '--extended':
      case '--all':
        out.extended = true;
        break;
      case '--frontier':
        out.frontier = true;
        break;
      case '--eval-both-cot':
        out.evalBothCot = true;
        break;
      case '--core':
        out.core = true;
        break;
      case '--verbose':
      case '-V':
        out.verbose = true;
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
      case '--modal':
      case '--gpu': {
        const explicitGpu = argv[i + 1] && !argv[i + 1].startsWith('-') ? next() : null;
        out.modalGpu = explicitGpu || 'auto';
        if (explicitGpu) out.overrides.BAFFLE_MODAL_GPU = explicitGpu;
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
      case '--name': {
        const nm = next();
        if (!nm || nm.startsWith('--')) {
          throw new UsageError('--name requires a session name');
        }
        out.name = nm;
        out.overrides.BAFFLE_SESSION_NAME = nm;
        break;
      }
      case '--resume':
        out.resume = argv[i + 1] && !argv[i + 1].startsWith('-') ? next() : true;
        break;
      case '--lora':
        out.lora = next();
        break;
      case '--loras':
        out.loras = next() || '';
        break;
      case '--sweep':
        out.sweep = argv[i + 1] && !argv[i + 1].startsWith('-') ? next() : 'all';
        break;
      case '--out-dir':
      case '--save-dir':
        out.outDir = next() || '';
        break;
      case '--plain':
      case '--no-tui':
        out.noTui = true;
        break;
      case '--think-budget': {
        const rawTb = next();
        out.thinkBudget = rawTb;
        out.overrides.BAFFLE_THINK_BUDGET = String(rawTb || '');
        break;
      }
      case '--effort':
      case '--reasoning-effort': {
        const rawEff = next();
        out.reasoningEffort = rawEff;
        out.overrides.BAFFLE_REASONING_EFFORT = String(rawEff || '');
        break;
      }
      case '--temp':
      case '--temperature': {
        const rawTmp = next();
        out.temperature = Number(rawTmp);
        out.overrides.BAFFLE_TEMPERATURE = String(rawTmp || '');
        break;
      }
      case '--keep-episode-cot':
        out.keepEpisodeCot = true;
        out.overrides.BAFFLE_KEEP_EPISODE_COT = 'true';
        break;
      case '--agentic': {
        const rawAg = String(next() || 'boost').trim().toLowerCase();
        if (!['solo', 'boost', 'shard'].includes(rawAg)) {
          throw new UsageError(`Invalid --agentic mode: ${rawAg} (expected solo | boost | shard)`);
        }
        out.agentic = rawAg;
        out.overrides.BAFFLE_AGENTIC_MODE = rawAg;
        break;
      }
      case '--boost-n': {
        const rawBn = Math.max(2, Math.min(128, Math.trunc(Number(next()) || 16)));
        out.agentic = out.agentic || 'boost';
        const autoTrunks = rawBn > 96 ? 8 : rawBn > 64 ? 6 : Math.min(4, rawBn);
        out.boostTrunks = out.boostTrunks || autoTrunks;
        out.boostLeaves = Math.max(1, Math.ceil(rawBn / out.boostTrunks));
        out.overrides.BAFFLE_AGENTIC_MODE = out.agentic;
        out.overrides.BAFFLE_BOOST_TRUNKS = String(out.boostTrunks);
        out.overrides.BAFFLE_BOOST_LEAVES = String(out.boostLeaves);
        break;
      }
      case '--boost-select':
        out.agentic = out.agentic || 'boost';
        out.boostSelect = 'tui';
        out.overrides.BAFFLE_AGENTIC_MODE = out.agentic;
        out.overrides.BAFFLE_BOOST_SELECT = 'tui';
        break;
      case '--boost-trunks': {
        out.agentic = out.agentic || 'boost';
        out.boostTrunks = Math.max(1, Math.min(8, Math.trunc(Number(next()) || 4)));
        out.overrides.BAFFLE_AGENTIC_MODE = out.agentic;
        out.overrides.BAFFLE_BOOST_TRUNKS = String(out.boostTrunks);
        break;
      }
      case '--boost-leaves': {
        out.agentic = out.agentic || 'boost';
        out.boostLeaves = Math.max(1, Math.min(32, Math.trunc(Number(next()) || 4)));
        out.overrides.BAFFLE_AGENTIC_MODE = out.agentic;
        out.overrides.BAFFLE_BOOST_LEAVES = String(out.boostLeaves);
        break;
      }
      case '--boost-synth':
        out.agentic = out.agentic || 'boost';
        out.boostSynth = true;
        out.overrides.BAFFLE_AGENTIC_MODE = out.agentic;
        out.overrides.BAFFLE_BOOST_SYNTH = 'true';
        break;
      case '--ctx':
      case '--max-model-len': {
        const rawCtx = next();
        const parsedCtx = /^\d+[km]$/i.test(rawCtx)
          ? Number(rawCtx.slice(0, -1)) * (rawCtx.toLowerCase().endsWith('m') ? 1048576 : 1024)
          : Number(rawCtx);
        if (!Number.isInteger(parsedCtx) || parsedCtx < 4096 || parsedCtx > 2097152) {
          throw new UsageError(`Invalid --ctx value: ${rawCtx} (expected 4096..2097152 or e.g. 256k / 1m / 2m)`);
        }
        out.maxModelLen = parsedCtx;
        out.overrides.BAFFLE_MAX_MODEL_LEN = String(parsedCtx);
        break;
      }
      case '--pad-context':
        out.padContext = true;
        break;
      case '--no-spec':
      case '--no-speculative':
        out.noSpec = true;
        out.overrides.BAFFLE_DISABLE_SPECULATIVE = '1';
        process.env.BAFFLE_DISABLE_SPECULATIVE = '1';
        break;
      case '--gpu-snapshot':
        out.gpuSnapshot = true;
        out.overrides.BAFFLE_MODAL_GPU_SNAPSHOT = '1';
        break;
      case '--no-gpu-snapshot':
        out.gpuSnapshot = false;
        out.overrides.BAFFLE_MODAL_GPU_SNAPSHOT = '0';
        break;
      case '--port': {
        const rawPort = next();
        const p = Number(rawPort);
        if (!Number.isInteger(p) || p < 0 || p > 65535) {
          throw new UsageError(`Invalid --port value: ${rawPort}`);
        }
        out.port = p;
        break;
      }
      case '--web': {
        if (argv[i + 1] && /^\d+$/.test(argv[i + 1])) {
          out.port = Number(next());
        } else if (out.port === undefined) {
          out.port = 45960;
        }
        break;
      }
      case '--open':
        out.webOpen = true;
        if (out.port === undefined) out.port = 45960;
        break;
      case '--copy-url':
        out.copyWebUrl = true;
        if (out.port === undefined) out.port = 45960;
        break;
      case '--web-key': {
        const k = next();
        if (!k || k.startsWith('--')) {
          throw new UsageError('--web-key requires a non-empty token value');
        }
        out.webKey = k;
        if (out.port === undefined) out.port = 45960;
        break;
      }
      case '--no-web-auth':
        out.webKey = false;
        break;
      case '--host':
        out.host = next() || '127.0.0.1';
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

/**
 * `baffle model <teardown|list>` (also `baffle modal <teardown|list|kill|down|stop>`) —
 * enumerate and destroy active Modal app instances (`modal app list --json` + `modal app stop -y <id>`).
 *
 * Defaults to destroying active Baffle ephemeral apps (`baffle-*` / `ephemeral_vllm.py` /
 * `forge_trainer.py` / `inkling_quant.py`) without touching unrelated deployed apps (e.g.
 * `blenderbot-splat`), unless `--all` or explicit `ap-...` IDs are supplied.
 */
export async function runModelCli(
  argv = [],
  { stdout = process.stdout, stderr = process.stderr, modalCli } = {},
) {
  const { resolveModalCli } = await import('../src/baffle/modal_ephemeral.js');
  const { teardownModalApps, listModalAppsSync, isBaffleModalApp } = await import('../src/baffle/modal_reaper.js');

  let sub = 'teardown';
  let startIdx = 0;
  if (argv[0] && !argv[0].startsWith('-')) {
    const candidate = argv[0].toLowerCase();
    if (['teardown', 'kill', 'down', 'stop', 'destroy', 'list', 'status', 'ps', 'help'].includes(candidate)) {
      sub = candidate;
      startIdx = 1;
    } else if (!/^ap-[A-Za-z0-9]+$/.test(argv[0])) {
      throw new UsageError(
        `Unknown subcommand for \`baffle model\`: ${argv[0]}\n` +
          `Usage: baffle model <teardown | list> [--all] [--dry-run] [--json] [ap-...]`,
      );
    }
  }

  if (sub === 'help') {
    stdout.write(
      `Usage: baffle model <teardown | list> [options] [ap-...]\n\n` +
        `Subcommands:\n` +
        `  teardown (aliases: kill, down, stop)  destroy active Modal app instances\n` +
        `  list     (aliases: status, ps)        list Modal app instances\n\n` +
        `Options:\n` +
        `  --all       include all non-stopped Modal apps in workspace (incl. deployed apps)\n` +
        `  --dry-run   list matching active app instances without stopping them\n` +
        `  --json      emit machine-readable JSON summary\n`,
    );
    return 0;
  }

  let includeAll = false;
  let dryRun = false;
  let json = false;
  const appIds = [];

  for (let i = startIdx; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--all' || a === '-a') includeAll = true;
    else if (a === '--dry-run' || a === '-n') dryRun = true;
    else if (a === '--json') json = true;
    else if (a === '-h' || a === '--help') {
      return runModelCli(['help'], { stdout, stderr, modalCli });
    } else if (a.startsWith('-')) {
      throw new UsageError(`Unknown flag for \`baffle model ${sub}\`: ${a}`);
    } else {
      appIds.push(a);
    }
  }

  const cli = modalCli || resolveModalCli();

  if (sub === 'list' || sub === 'status' || sub === 'ps') {
    const listed = listModalAppsSync({ cmd: cli.cmd, prefixArgs: cli.prefixArgs });
    if (!listed.ok) {
      if (json) stdout.write(JSON.stringify({ ok: false, error: listed.error, apps: [] }, null, 2) + '\n');
      else stderr.write(`✗ Failed to query Modal apps: ${listed.error}\n`);
      return 1;
    }
    const active = listed.apps.filter((r) => r && r.app_id && r.state !== 'stopped');
    const filtered = includeAll ? active : active.filter((r) => isBaffleModalApp(r));
    if (json) {
      stdout.write(JSON.stringify({ ok: true, count: filtered.length, apps: filtered }, null, 2) + '\n');
      return 0;
    }
    if (!filtered.length) {
      stdout.write(
        includeAll
          ? 'No active Modal app instances in workspace.\n'
          : 'No active Baffle Modal app instances (pass `--all` to inspect all workspace apps).\n',
      );
      return 0;
    }
    for (const r of filtered) {
      stdout.write(
        `${String(r.app_id).padEnd(28)} ${String(r.state || '?').padEnd(12)} ${r.description || '-'}\n`,
      );
    }
    return 0;
  }

  const res = teardownModalApps({
    cmd: cli.cmd,
    prefixArgs: cli.prefixArgs,
    appIds,
    includeAll,
    dryRun,
  });

  if (!res.ok) {
    if (json) {
      stdout.write(JSON.stringify(res, null, 2) + '\n');
    } else {
      stderr.write(`✗ Modal teardown failed: ${res.error}\n`);
    }
    return 1;
  }

  if (json) {
    stdout.write(JSON.stringify(res, null, 2) + '\n');
    return res.failed.length ? 1 : 0;
  }

  if (dryRun) {
    if (!res.matched.length) {
      stdout.write(
        includeAll || appIds.length
          ? 'Dry run: 0 matching active Modal app instances.\n'
          : 'Dry run: 0 active Baffle Modal app instances (use `--all` to match non-Baffle apps).\n',
      );
      return 0;
    }
    stdout.write(`Dry run — would destroy ${res.matched.length} Modal app instance(s):\n`);
    for (const r of res.matched) {
      stdout.write(`  ${r.app_id}  [${r.state || 'active'}]  ${r.description || '-'}\n`);
    }
    return 0;
  }

  if (!res.stopped.length && !res.failed.length) {
    const skippedNote =
      !includeAll && !appIds.length && res.skippedNonBaffle.length
        ? ` (${res.skippedNonBaffle.length} non-Baffle app(s) untouched; pass \`--all\` to destroy those too)`
        : '';
    stdout.write(`✓ No active Modal app instances to tear down${skippedNote}.\n`);
    return 0;
  }

  for (const r of res.stopped) {
    stdout.write(`✓ Destroyed Modal app ${r.app_id}${r.description ? ` (${r.description})` : ''}${r.state ? ` [${r.state}]` : ''}\n`);
  }
  for (const f of res.failed) {
    stderr.write(`✗ Failed to stop ${f.app_id}: ${f.error || `exit ${f.exitCode}`}\n`);
  }
  if (!includeAll && !appIds.length && res.skippedNonBaffle.length) {
    stdout.write(
      `  (${res.skippedNonBaffle.length} non-Baffle app(s) left untouched; pass \`--all\` to include all workspace apps)\n`,
    );
  }
  if (res.failed.length) return 1;
  stdout.write(`✓ Modal teardown complete: ${res.stopped.length} app instance(s) destroyed.\n`);
  return 0;
}

export async function runServeCli(argv = [], { stdout = process.stdout, stderr = process.stderr } = {}) {
  let model = process.env.BAFFLE_MODAL_MODEL || 'ripple-65b-preview';
  let gpu = null;
  let lora = undefined;
  let maxModelLen = undefined;
  let host = '127.0.0.1';
  let port = 8090;
  let apiKey = process.env.BAFFLE_BRIDGE_API_KEY || undefined;
  let idleKillSec = 900;
  let attachDavai = undefined; // default: auto-attach Ink davai REPL when interactive TTY & sibling ../davai exists!
  let codeMode = true;
  let yolo = false;
  let noSpec = false;
  let gpuSnapshot = undefined;
  let noTui = false;
  let resume = undefined;
  let sessionName = undefined;
  let davaiCwd = process.cwd();
  let agenticMode = 'solo';
  let boostTrunks = 4;
  let boostLeaves = 4;
  let boostSynth = false;
  const promptWords = [];

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '-h' || a === '--help') {
      stdout.write(
        `Usage: baffle serve [options] [initial davai prompt]\n\n` +
          `Spawns an ephemeral E2EE open-weights model on Modal, binds a local OpenAI-compatible\n` +
          `bridge (http://127.0.0.1:8090/v1), and launches the linked \`davai\` Ink TUI directly\n` +
          `in the SAME terminal (with live E2EE GPU telemetry in StatusBar + \`/bridge\` / \`ctrl+b\`)!\n\n` +
          `Options:\n` +
          `  -m, --model <id>       model alias or HF repo (default: ripple-65b-preview + v4; e.g. inkling-2-mini, arex-2, deepseek-v4.1-flash-1017)\n` +
          `      --modal [gpu]      GPU preset (default: auto for model; e.g. 1xb300, 1xb200, rtx-pro-6000, 4xh100, 4xb200)\n` +
          `      --gpu <gpu>        alias for --modal <gpu>\n` +
          `      --lora <name>      LoRA adapter on baffle-hf-cache (or "none" for base weights)\n` +
          `      --ctx <tokens>     override vLLM --max-model-len (e.g. 65536, 256k, 1m, 2m)\n` +
          `      --port <port>      local HTTP bridge port (default: 8090)\n` +
          `      --host <addr>      bind address (default: 127.0.0.1)\n` +
          `      --api-key <token>  require Bearer token (required when --host is non-loopback)\n` +
          `      --idle-kill <sec>  Modal worker dead-man idle timeout (default: 900)\n` +
          `      --davai            explicitly launch combined single-terminal Ink davai TUI (default on TTY)\n` +
          `      --headless         bridge-only server mode (do not mount Ink davai TUI; alias --no-davai / --bridge-only)\n` +
          `      --code-mode        enable davai transactional JS \`tx\` mode (default: on)\n` +
          `      --no-code-mode     disable davai \`tx\` mode\n` +
          `      --agentic <mode>   agentic execution mode: solo | boost | shard (default: solo)\n` +
          `      --boost-n <2..128> total Multi-Trunk KV-Forest streams when --agentic boost is active\n` +
          `      --boost-trunks <k> persistent KV trunks (default: 4)\n` +
          `      --boost-leaves <m> diversified leaves per trunk (default: 4)\n` +
          `      --boost-synth      run role="synth" arbiter on multi-modal CoW cluster splits\n` +
          `      --yolo             auto-approve shell commands in linked davai session\n` +
          `      --name <name>      name linked davai session & tab as davai-<name>\n` +
          `      --resume [id]      resume a prior davai session in the combined TUI\n` +
          `  -C, --cwd <dir>        working directory for the linked davai session (default: cwd)\n`,
      );
      return 0;
    } else if (a === '-m' || a === '--model') {
      model = next() || model;
    } else if (a === '--modal') {
      if (argv[i + 1] && !argv[i + 1].startsWith('-')) gpu = next();
    } else if (a === '--gpu') {
      gpu = next() || gpu;
    } else if (a === '--lora') {
      lora = next();
    } else if (a === '--ctx' || a === '--max-model-len') {
      const rawCtx = next() || '';
      const parsed = /^\d+[km]$/i.test(rawCtx)
        ? Number(rawCtx.slice(0, -1)) * (rawCtx.toLowerCase().endsWith('m') ? 1048576 : 1024)
        : Number(rawCtx);
      if (!Number.isInteger(parsed) || parsed < 4096 || parsed > 2097152) {
        throw new UsageError(`Invalid --ctx value: ${rawCtx} (expected 4096..2097152 or e.g. 256k / 1m / 2m)`);
      }
      maxModelLen = parsed;
    } else if (a === '--port') {
      const p = Number(next());
      if (!Number.isInteger(p) || p < 0 || p > 65535) throw new UsageError(`Invalid --port`);
      port = p;
    } else if (a === '--host') {
      host = next() || '127.0.0.1';
    } else if (a === '--api-key') {
      apiKey = next();
    } else if (a === '--idle-kill') {
      idleKillSec = Math.max(60, Number(next()) || 900);
    } else if (a === '--davai' || a === '--tui') {
      attachDavai = true;
    } else if (a === '--no-davai' || a === '--headless' || a === '--bridge-only') {
      attachDavai = false;
    } else if (a === '--code-mode') {
      codeMode = true;
    } else if (a === '--no-code-mode') {
      codeMode = false;
    } else if (a === '--no-spec' || a === '--no-speculative') {
      noSpec = true;
      process.env.BAFFLE_DISABLE_SPECULATIVE = '1';
    } else if (a === '--gpu-snapshot') {
      gpuSnapshot = true;
    } else if (a === '--no-gpu-snapshot') {
      gpuSnapshot = false;
    } else if (a === '--plain' || a === '--no-tui') {
      noTui = true;
    } else if (a === '--op-repeat-inject') {
      process.env.BAFFLE_OP_REPEAT_INJECT = next() || '1';
    } else if (a === '--no-op-repeat-inject') {
      process.env.BAFFLE_OP_REPEAT_INJECT = '0';
    } else if (a === '--agentic') {
      const m = String(next() || 'boost').trim().toLowerCase();
      if (!['solo', 'boost', 'shard'].includes(m)) {
        throw new UsageError(`Invalid --agentic mode: ${m} (expected solo | boost | shard)`);
      }
      agenticMode = m;
    } else if (a === '--boost-n') {
      const rawBn = Math.max(2, Math.min(128, Math.trunc(Number(next()) || 16)));
      if (agenticMode === 'solo') agenticMode = 'boost';
      boostTrunks = rawBn > 96 ? 8 : rawBn > 64 ? 6 : Math.min(4, rawBn);
      boostLeaves = Math.max(1, Math.ceil(rawBn / boostTrunks));
    } else if (a === '--boost-trunks') {
      if (agenticMode === 'solo') agenticMode = 'boost';
      boostTrunks = Math.max(1, Math.min(8, Math.trunc(Number(next()) || 4)));
    } else if (a === '--boost-leaves') {
      if (agenticMode === 'solo') agenticMode = 'boost';
      boostLeaves = Math.max(1, Math.min(32, Math.trunc(Number(next()) || 4)));
    } else if (a === '--boost-synth') {
      if (agenticMode === 'solo') agenticMode = 'boost';
      boostSynth = true;
    } else if (a === '--yolo') {
      yolo = true;
    } else if (a === '--name') {
      const nm = next();
      if (!nm || nm.startsWith('--')) {
        throw new UsageError('--name requires a session name');
      }
      sessionName = nm;
    } else if (a === '--resume') {
      resume = argv[i + 1] && !argv[i + 1].startsWith('-') ? next() : true;
    } else if (a === '-C' || a === '--cwd') {
      davaiCwd = path.resolve(next() || davaiCwd);
    } else if (!a.startsWith('-')) {
      promptWords.push(a);
    } else {
      throw new UsageError(`Unknown flag for \`baffle serve\`: ${a}`);
    }
  }

  const { ModalEphemeralManager, defaultGpuForModel, resolveHfModelId } = await import(
    '../src/baffle/modal_ephemeral.js'
  );
  const { startOpenAiBridge, writeActiveBridgeFile, removeActiveBridgeFile } = await import(
    '../src/server/openai_bridge.js'
  );
  const { resolveBaffleHome } = await import('../src/session/bootstrap.js');
  const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');

  const hfModel = resolveHfModelId(model);
  const chosenGpu = gpu || defaultGpuForModel(hfModel);
  const baffleHome = resolveBaffleHome();

  const manager = new ModalEphemeralManager({
    defaultModel: hfModel,
    defaultGpu: chosenGpu,
    idleKillSec,
  });
  if (noSpec) manager.disableSpeculative = true;

  let bridge = null;
  let cleanedUp = false;
  const cleanup = async ({ quiet = false } = {}) => {
    if (cleanedUp) return;
    cleanedUp = true;
    removeActiveBridgeFile(baffleHome);
    try {
      await bridge?.close();
    } catch {
      /* ignore */
    }
    if (!quiet) stderr.write('\n  [baffle serve] Tearing down ephemeral Modal GPU cluster…\n');
    await manager.kill();
    if (!quiet) stderr.write('  [baffle serve] ✓ Cleanly stopped.\n');
  };

  const davaiStartPath = path.resolve(HERE, '..', '..', 'davai', 'src', 'ui', 'start.js');
  const davaiBaffleCfgPath = path.resolve(HERE, '..', '..', 'davai', 'src', 'config', 'baffle.js');
  const hasSiblingDavai = fs.existsSync(davaiStartPath) && fs.existsSync(davaiBaffleCfgPath);
  const interactiveTty = Boolean(stdout === process.stdout && process.stdout.isTTY && process.stdin.isTTY);
  const useCombinedInk = attachDavai !== undefined ? attachDavai : interactiveTty && hasSiblingDavai;
  const useServeTui = shouldUseModalTui({ stdout, noTui });

  const ringLogs = [];
  const bridgeListeners = new Set();
  const bridgeLink = {
    modelAlias: model,
    baseURL: '',
    logs: ringLogs,
    lastHw: null,
    status: () => manager.status(),
    control: (payload) => manager.control(payload),
    sampleTelemetry: () => manager.sampleHardwareTelemetry(),
    subscribe(fn) {
      bridgeListeners.add(fn);
      return () => bridgeListeners.delete(fn);
    },
  };
  const notifyBridgeUi = () => {
    for (const fn of bridgeListeners) {
      try {
        fn();
      } catch {
        /* ignore */
      }
    }
  };
  const recordWorkerLog = (line) => {
    const clean = String(line || '').replace(/\x1b\[[0-9;]*[A-Za-z]/g, '').trim();
    if (clean) {
      ringLogs.push(clean);
      if (ringLogs.length > 80) ringLogs.splice(0, ringLogs.length - 80);
      notifyBridgeUi();
    }
  };

  if (useServeTui) {
    try {
      return await withModalFlowTui(
        {
          mode: 'job',
          title: 'Baffle E2EE Modal Bridge',
          gpu: chosenGpu,
          model: hfModel,
          lora: lora || '',
          ctxLen: maxModelLen || null,
          specLabel: noSpec ? 'off' : '',
        },
        async (store, { unmountNow }) => {
          manager.onTelemetry((ev) => {
            if (ev.event === 'turn_complete' && ev.hw) {
              bridgeLink.lastHw = ev.hw;
              store.patch({ hw: ev.hw });
              notifyBridgeUi();
            } else if (ev.event === 'hw_telemetry') {
              bridgeLink.lastHw = ev;
              store.patch({ hw: ev });
              notifyBridgeUi();
            }
          });

          const st = await manager.spawn({
            model: hfModel,
            gpu: chosenGpu,
            lora,
            maxModelLen,
            disableSpeculative: noSpec,
            gpuSnapshot,
            onLog: (line) => {
              recordWorkerLog(line);
              store.pushLog(line);
            },
          });

          const { reduceBoostGridState } = await import('../src/ui/BoostTilesPane.js');
          bridge = await startOpenAiBridge({
            modalManager: manager,
            host,
            port,
            apiKey,
            modelAlias: model,
            agenticMode,
            boostTrunks,
            boostLeaves,
            boostSynth,
            workspaceCwd: davaiCwd,
            onBoostProgress: (bev) => {
              store.patch((prev) => ({
                boostGrid: reduceBoostGridState(prev.boostGrid, bev),
              }));
            },
          });
          bridgeLink.baseURL = bridge.baseURL;

          const bridgeMeta = {
            baseURL: bridge.baseURL,
            apiKey: bridge.apiKey,
            model,
            hfModel: st.model,
            lora: st.lora || null,
            gpu: st.gpu,
            maxModelLen: st.maxModelLen,
            workerUrl: st.workerUrl,
            pubkeyBase64: st.workerPubKeyBase64,
            pid: process.pid,
            startedAt: new Date().toISOString(),
          };
          writeActiveBridgeFile(baffleHome, bridgeMeta);

          if (useCombinedInk && hasSiblingDavai) {
            const { pathToFileURL } = await import('node:url');
            const [{ startTui }, { resolveBaffleOverrides }] = await Promise.all([
              import(pathToFileURL(davaiStartPath).href),
              import(pathToFileURL(davaiBaffleCfgPath).href),
            ]);
            const existingOverrides = {
              ...(codeMode ? { DAVAI_CODE_MODE: 'true' } : {}),
              ...(yolo ? { DAVAI_YOLO: 'true' } : {}),
              ...(sessionName ? { DAVAI_SESSION_NAME: sessionName } : {}),
            };
            const overrides = await resolveBaffleOverrides({
              baffleArg: bridge.baseURL,
              existingOverrides,
              baffleHome,
            });
            // Hand terminal over cleanly from Modal spin-up pane to linked davai Ink REPL!
            unmountNow();
            stdout.write(
              `\n  ✓ Baffle E2EE Bridge READY in ${((st.timings.spinupTotalMs || 0) / 1000).toFixed(1)}s — attaching linked davai Ink REPL…\n`,
            );
            return await startTui({
              input: promptWords.join(' ').trim(),
              cwd: davaiCwd,
              name: sessionName,
              overrides,
              resume,
              bridgeLink,
            });
          }

          store.patch({
            status: 'ready',
            phase: `serving E2EE OpenAI /v1 (${((st.timings.spinupTotalMs || 0) / 1000).toFixed(1)}s boot)`,
            lora: st.lora || '',
            ctxLen: st.maxModelLen,
            specLabel: st.speculative || 'off',
            bridgeUrl: bridge.baseURL,
          });

          await new Promise((resolve) => {
            process.once('SIGINT', resolve);
            process.once('SIGTERM', resolve);
            if (process.platform === 'win32') process.once('SIGBREAK', resolve);
          });
          return 0;
        },
        { onAbort: () => cleanup({ quiet: true }) },
      );
    } finally {
      await cleanup();
    }
  }

  manager.onTelemetry((ev) => {
    if (ev.event === 'turn_complete' && ev.hw) {
      bridgeLink.lastHw = ev.hw;
      notifyBridgeUi();
    } else if (ev.event === 'hw_telemetry') {
      bridgeLink.lastHw = ev;
      notifyBridgeUi();
    }
  });

  stderr.write(
    `\n  [baffle serve] Spawning E2EE Modal ${chosenGpu.toUpperCase()} worker for ${model} (${hfModel})` +
      `${lora ? ` [lora=${lora}]` : ''}…\n`,
  );

  let inkMounted = false;
  const serveT0 = Date.now();
  let lastServeLogAt = Date.now();
  const fmtServeClock = () => {
    const sec = Math.max(0, Math.floor((Date.now() - serveT0) / 1000));
    return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`;
  };
  const spinFrames = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
  let spinIdx = 0;
  const serveTick = setInterval(() => {
    if (!inkMounted && Date.now() - lastServeLogAt >= 4000 && stderr === process.stderr && process.stderr.isTTY) {
      const f = spinFrames[spinIdx++ % spinFrames.length];
      const lastLn = ringLogs[ringLogs.length - 1] || 'warming GPU kernels…';
      stderr.write(`\r    ${f} [${fmtServeClock()}] ${lastLn.slice(0, 96)}   `);
    }
  }, 1000);
  serveTick.unref?.();
  try {
    const st = await manager.spawn({
      model: hfModel,
      gpu: chosenGpu,
      lora,
      maxModelLen,
      disableSpeculative: noSpec,
      gpuSnapshot,
      onLog: (line) => {
        lastServeLogAt = Date.now();
        recordWorkerLog(line);
        if (!inkMounted) {
          if (stderr === process.stderr && process.stderr.isTTY) stderr.write('\r\x1b[K');
          stderr.write(`    [${fmtServeClock()}] ${line}\n`);
        }
      },
    });
    clearInterval(serveTick);

    bridge = await startOpenAiBridge({
      modalManager: manager,
      host,
      port,
      apiKey,
      modelAlias: model,
      agenticMode,
      boostTrunks,
      boostLeaves,
      boostSynth,
      workspaceCwd: davaiCwd,
    });
    bridgeLink.baseURL = bridge.baseURL;

    const bridgeMeta = {
      baseURL: bridge.baseURL,
      apiKey: bridge.apiKey,
      model,
      hfModel: st.model,
      lora: st.lora || null,
      gpu: st.gpu,
      maxModelLen: st.maxModelLen,
      workerUrl: st.workerUrl,
      pubkeyBase64: st.workerPubKeyBase64,
      pid: process.pid,
      startedAt: new Date().toISOString(),
    };
    const metaPath = writeActiveBridgeFile(baffleHome, bridgeMeta);

    if (useCombinedInk && hasSiblingDavai) {
      const { pathToFileURL } = await import('node:url');
      const [{ startTui }, { resolveBaffleOverrides }] = await Promise.all([
        import(pathToFileURL(davaiStartPath).href),
        import(pathToFileURL(davaiBaffleCfgPath).href),
      ]);
      const existingOverrides = {
        ...(codeMode ? { DAVAI_CODE_MODE: 'true' } : {}),
        ...(yolo ? { DAVAI_YOLO: 'true' } : {}),
        ...(sessionName ? { DAVAI_SESSION_NAME: sessionName } : {}),
      };
      const overrides = await resolveBaffleOverrides({
        baffleArg: bridge.baseURL,
        existingOverrides,
        baffleHome,
      });
      stdout.write(
        `\n  ✓ Baffle E2EE Bridge READY in ${((st.timings.spinupTotalMs || 0) / 1000).toFixed(1)}s — attaching linked davai Ink REPL in this terminal…\n`,
      );
      inkMounted = true;
      return await startTui({
        input: promptWords.join(' ').trim(),
        cwd: davaiCwd,
        name: sessionName,
        overrides,
        resume,
        bridgeLink,
      });
    }

    stdout.write(
      `\n  ✓ Baffle E2EE OpenAI Bridge READY (${((st.timings.spinupTotalMs || 0) / 1000).toFixed(1)}s GPU spin-up)\n` +
        `    model       -> ${model} (${st.model}${st.lora ? ` + lora:${st.lora}` : ''})\n` +
        `    gpu / ctx   -> ${st.gpuLabel} · ${st.maxModelLen.toLocaleString()} ctx · E2EE X25519+XChaCha20\n` +
        `    local API   -> ${bridge.baseURL}\n` +
        `    bridge file -> ${metaPath}\n\n` +
        `  Connect davai (local Windows — add --code-mode to unlock transactional \`tx\` DSL):\n` +
        `    davai --baffle --code-mode\n\n` +
        `  Connect davai (Modal Linux session — direct E2EE inside Modal):\n` +
        `    davai --modal restart -d --baffle --code-mode\n\n` +
        `  Press Ctrl+C to tear down the Modal GPU worker.\n\n`,
    );

    await new Promise((resolve) => {
      process.once('SIGINT', resolve);
      process.once('SIGTERM', resolve);
      if (process.platform === 'win32') process.once('SIGBREAK', resolve);
    });
  } finally {
    clearInterval(serveTick);
    await cleanup();
  }
  return 0;
}

export async function runApplianceCli(argv = [], { stdout = process.stdout, stderr = process.stderr } = {}) {
  if (argv[0] === 'update' || argv[0] === 'upgrade') {
    const { spawnSync } = await import('node:child_process');
    const updaterScript = path.resolve(HERE, '..', 'scripts', 'update-pi-appliance.sh');
    let srcDir = path.resolve(HERE, '..');
    let dryRun = false;
    for (let i = 1; i < argv.length; i++) {
      const a = argv[i];
      if (a === '--dry-run' || a === '-n') dryRun = true;
      else if (a === '--src') srcDir = path.resolve(argv[++i] || srcDir);
      else if (a === '-h' || a === '--help') {
        stdout.write(`Usage: baffle appliance update [--src <dir>] [--dry-run]\n`);
        return 0;
      } else throw new UsageError(`Unknown flag for \`baffle appliance update\`: ${a}`);
    }
    if (dryRun || process.platform !== 'linux') {
      stdout.write(
        `Baffle Pi Appliance Atomic Rollback-Safe Update Plan\n` +
          `  Script : ${updaterScript}\n` +
          `  Source : ${srcDir} -> /opt/baffle.next -> /opt/baffle (rollback: /opt/baffle.prev)\n` +
          `  Run on Pi 4 / Pi 5: sudo bash ${updaterScript} --src ${srcDir}\n`,
      );
      return 0;
    }
    const res = spawnSync('bash', [updaterScript, '--src', srcDir], { stdio: 'inherit' });
    return res.status ?? 1;
  }

  let host = process.env.BAFFLE_APPLIANCE_HOST || '0.0.0.0';
  let port = Number(process.env.BAFFLE_APPLIANCE_PORT || 8080);
  let cwd = process.cwd();

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') {
      stdout.write(
        `Usage: baffle appliance [--port 8080] [--host 0.0.0.0] [-C <dir>]\n` +
          `       baffle appliance update [--src <dir>] [--dry-run]\n\n` +
          `Starts Baffle in persistent 24/7 Home Appliance mode (Pi 4 / Pi 5 / Home Server):\n` +
          `  - Serves the VS Code + Jupyter + Pi-hole style Home App at / (and /app.html)\n` +
          `  - Enforces first-boot 1-click passphrase claim & HttpOnly LAN session cookies\n` +
          `  - Keeps pure-JS SIP Call Shield + 2-Leg Cell Whisper Forwarding online 24/7\n`,
      );
      return 0;
    } else if (a === '--port') {
      port = Number(argv[++i] || 8080);
    } else if (a === '--host' || a === '--bind') {
      host = argv[++i] || '0.0.0.0';
    } else if (a === '-C' || a === '--cwd') {
      cwd = path.resolve(argv[++i] || cwd);
    } else if (a.startsWith('-')) {
      throw new UsageError(`Unknown flag for \`baffle appliance\`: ${a}`);
    }
  }

  const { createBaffleSession, resolveBaffleHome } = await import('../src/session/bootstrap.js');
  const { startMonitorServer } = await import('../src/server/monitor_server.js');
  const { detectApplianceHardware, detectLanIpv4 } = await import('../src/appliance/hardware.js');

  const home = resolveBaffleHome();
  const hw = detectApplianceHardware();
  const sess = await createBaffleSession({ cwd });
  const srv = await startMonitorServer({
    host,
    port,
    home,
    session: sess,
    applianceMode: true,
  });

  const lanIp = detectLanIpv4();
  const claimed = srv.applianceAuth.isClaimed();

  // If the box rebooted after power loss and `vault.enc` exists (locked) + unencrypted ntfy fallback is configured,
  // send a quiet reboot notification so the owner knows to tap & unlock RAM vault!
  if (claimed && !sess.vault.unlocked && sess.switchboard?.config.ntfyEnabled) {
    void sess.switchboard
      .notifyAndForward(null, {
        event: 'appliance-rebooted',
        title: '🍓 Baffle Pi Rebooted — Tap to Unlock Vault',
        message: `Open http://${lanIp}:${srv.port}/ to unlock your Argon2id vault in RAM after power cycle.`,
        skipCellForward: true,
      })
      .catch(() => {});
  }

  stderr.write(
    `\n  ╭────────────────────────────────────────────────────────────────────╮\n` +
      `  │  🍓 Baffle Home Appliance Running — ${hw.profile.badge.padEnd(28)} │\n` +
      `  │  Web UI (LAN) : http://${lanIp}:${srv.port}/${' '.repeat(Math.max(1, 35 - `${lanIp}:${srv.port}`.length))}│\n` +
      `  │  Status       : ${(claimed ? 'Claimed (Sign in to unlock Vault)' : 'First-Boot Ready (1-Click Setup!)').padEnd(48)} │\n` +
      `  ╰────────────────────────────────────────────────────────────────────╯\n\n`,
  );

  await new Promise((resolve) => {
    process.once('SIGINT', resolve);
    process.once('SIGTERM', resolve);
  });

  await srv.close();
  await sess.teardown('appliance-stop');
  return 0;
}

async function main() {
  const rawArgv = process.argv.slice(2);
  if (rawArgv[0] === 'appliance') {
    return runApplianceCli(rawArgv.slice(1));
  }
  if (rawArgv[0] === 'decoy-node' || rawArgv[0] === 'decoy') {
    const { runDecoyNodeCli } = await import('../src/ui/commands/canary_deception.js');
    return runDecoyNodeCli(rawArgv.slice(1));
  }
  if (rawArgv[0] === 'serve') {
    return runServeCli(rawArgv.slice(1));
  }
  if (rawArgv[0] === 'doctor') {
    return runDoctorCli(rawArgv.slice(1));
  }
  if (rawArgv[0] === 'model' || rawArgv[0] === 'modal') {
    return runModelCli(rawArgv.slice(1));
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
    if (sub === 'bench' || sub === 'benchmark') {
      const { resolveBenchTargets, ModelBenchSweep, formatBenchReport, parseBenchArgs, BENCH_PROMPTS } =
        await import('../src/forge/index.js');
      const { reapAllTrackedModalResourcesSync } = await import('../src/baffle/modal_reaper.js');
      const opts = parseBenchArgs(rawArgv.slice(2));
      let targets;
      try {
        targets = resolveBenchTargets(opts);
      } catch (err) {
        process.stderr.write(`${err.message}\n`);
        return 2;
      }
      const longMaxTok = opts.maxTokens || BENCH_PROMPTS.long.maxTokens;
      const benchPrompts = opts.shortOnly
        ? [{ ...BENCH_PROMPTS.short, ...(opts.maxTokens ? { maxTokens: opts.maxTokens } : {}) }]
        : opts.maxTokens
          ? [BENCH_PROMPTS.short, { ...BENCH_PROMPTS.long, maxTokens: opts.maxTokens }]
          : null;
      const sweep = new ModelBenchSweep({
        targets,
        cooldownMs: opts.cooldownMs,
        prompts: benchPrompts,
      });
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      if (shouldUseModalTui({ json: opts.json, noTui: opts.noTui })) {
        const rows = await withModalFlowTui(
          {
            mode: 'bench',
            title: 'Baffle Forge Multi-Model Benchmark',
            subtitle: `${targets.length} model(s)`,
            benchTotal: targets.length,
          },
          async (store) => {
            sweep.on('target-start', (info) => {
              store.patch({
                benchIndex: info.index,
                model: info.model,
                gpu: info.gpu,
                phase: 'allocating Modal container',
              });
            });
            sweep.on('log', (l) => store.pushLog(l));
            sweep.on('row', (row) => {
              store.patch((prev) => ({ benchRows: [...prev.benchRows, row] }));
            });
            const outRows = await sweep.run();
            store.patch({ status: 'done', phase: 'benchmark sweep complete' });
            return outRows;
          },
          {
            onAbort: () => {
              sweep.aborted = true;
              reapAllTrackedModalResourcesSync();
            },
          },
        );
        process.stdout.write(formatBenchReport(rows));
        return rows.every((r) => r.instantiated) ? 0 : 1;
      }

      process.stdout.write(
        `Baffle Forge Model Benchmark — ${targets.length} model(s), sequential ephemeral Modal spawns\n` +
          targets.map((t) => `  ${t.model} @ ${t.gpu}`).join('\n') +
          `\n  Prompts: ${opts.shortOnly ? `short-ack only (${opts.maxTokens || BENCH_PROMPTS.short.maxTokens} max tokens)` : `short-ack + long-decode (${longMaxTok} max tokens)`}\n`,
      );
      const benchSig = () => {
        sweep.aborted = true;
        reapAllTrackedModalResourcesSync();
        process.exit(130);
      };
      process.once('SIGINT', benchSig);
      process.once('SIGTERM', benchSig);
      sweep.on('log', (l) => process.stderr.write(`${l}\n`));
      try {
        const rows = await sweep.run();
        if (opts.json) process.stdout.write(JSON.stringify(rows, null, 2) + '\n');
        else process.stdout.write(formatBenchReport(rows));
        return rows.every((r) => r.instantiated) ? 0 : 1;
      } finally {
        process.off('SIGINT', benchSig);
        process.off('SIGTERM', benchSig);
      }
    }
    if (sub === 'template' || sub === 'templates' || sub === 'chat-template') {
      const {
        getTemplateEntry,
        GUIDED_TEMPLATE_SCENARIOS,
        renderChatTemplatePreview,
        formatChatTemplateTerminalGuide,
        exportHuggingFaceTemplateBundle,
      } = await import('../src/forge/index.js');
      const tail = rawArgv.slice(2);
      let modelOrTpl = 'deepseek-v4.1-flash-1214';
      let scenarioArg = '';
      let exportDir = '';
      const rawOnly = tail.includes('--raw') || tail.includes('--jinja');
      const showSource = tail.includes('--source');
      const asJson = tail.includes('--json');
      for (let ti = 0; ti < tail.length; ti++) {
        const a = tail[ti];
        if ((a === '-m' || a === '--model' || a === '--template') && tail[ti + 1]) {
          modelOrTpl = tail[++ti];
        } else if ((a === '--scenario' || a === '-s') && tail[ti + 1]) {
          scenarioArg = tail[++ti];
        } else if ((a === '--export' || a === '--out-dir') && tail[ti + 1]) {
          exportDir = path.resolve(tail[++ti]);
        } else if (!a.startsWith('-') && modelOrTpl === 'deepseek-v4.1-flash-1214') {
          modelOrTpl = a;
        }
      }
      if (exportDir) {
        const exp = exportHuggingFaceTemplateBundle(exportDir, modelOrTpl);
        if (asJson) process.stdout.write(JSON.stringify(exp, null, 2) + '\n');
        else {
          process.stdout.write(
            `✓ Exported Hugging Face chat template bundle (${exp.templateId}, ${exp.bytes} B):\n` +
              `  ├─ ${exp.jinjaPath}\n` +
              `  └─ ${exp.tokenizerConfigPath}\n`,
          );
        }
        return 0;
      }
      const entry = getTemplateEntry(modelOrTpl);
      if (rawOnly) {
        process.stdout.write(entry.source.endsWith('\n') ? entry.source : `${entry.source}\n`);
        return 0;
      }
      let scen = GUIDED_TEMPLATE_SCENARIOS.find((s) => s.templateId === entry.id) || GUIDED_TEMPLATE_SCENARIOS[0];
      if (scenarioArg) {
        const idxNum = /^\d+$/.test(scenarioArg) ? Number(scenarioArg) - 1 : -1;
        scen =
          (idxNum >= 0 && GUIDED_TEMPLATE_SCENARIOS[idxNum]) ||
          GUIDED_TEMPLATE_SCENARIOS.find((s) => s.id.toLowerCase().includes(scenarioArg.toLowerCase())) ||
          scen;
      }
      if (asJson) {
        const preview = renderChatTemplatePreview({
          templateId: entry.id,
          messages: scen.messages,
          kwargs: scen.kwargs,
          addGenerationPrompt: scen.addGenerationPrompt,
        });
        process.stdout.write(JSON.stringify({ template: entry, scenario: scen, preview }, null, 2) + '\n');
        return 0;
      }
      process.stdout.write(
        formatChatTemplateTerminalGuide({
          modelOrTemplate: entry.id,
          scenarioId: scen.id,
          showSource,
          color: Boolean(process.stdout.isTTY && !tail.includes('--plain')),
        }),
      );
      return 0;
    }
    if (sub === 'pathclear' || sub === 'path-clear') {
      const { forgePathclearCli } = await import('../src/forge/index.js');
      return await forgePathclearCli(rawArgv.slice(2), { home: resolveBaffleHome() });
    }
    if (sub === 'harvest' || sub === 'scenarios' || sub === 'workstyle') {
      const { harvestSessionScenarios, replayHarvestedEpisodeToDisk } = await import('../src/forge/index.js');
      const home = resolveBaffleHome();
      const tail = rawArgv.slice(2);
      if (tail.includes('-h') || tail.includes('--help')) {
        process.stdout.write(
          `Usage:\n` +
            `  baffle forge harvest [--out-dir <dir>] [--model <substr>] [--verified-only] [--no-ff] [--no-t0] [--limit <n>] [--json]\n` +
            `  baffle forge harvest --replay <episodeId> --to <targetDir> [--at-turn <0|k|ff>] [--json]\n\n` +
            `Extracts sentinel-scrubbed engineering scenarios (accessed files, file stats, unified diffs,\n` +
            `t=0 replay + fast-forward rollout tasks, and workstyle SFT trajectories) recorded automatically\n` +
            `across your daily-driver Baffle sessions!\n`,
        );
        return 0;
      }
      let sessionsDir = path.join(home, 'sessions');
      let outDir = path.join(home, 'forge_data');
      let modelFilter = '';
      let verifiedOnly = false;
      let includeFastForward = true;
      let includeReplayT0 = true;
      let maxTasks = 0;
      let replayId = '';
      let replayTargetDir = '';
      let atTurn = 0;
      let asJson = false;
      for (let i = 0; i < tail.length; i++) {
        const a = tail[i];
        if (a === '--sessions-dir' && tail[i + 1]) sessionsDir = path.resolve(tail[++i]);
        else if ((a === '--out-dir' || a === '-o') && tail[i + 1]) outDir = path.resolve(tail[++i]);
        else if ((a === '--model' || a === '-m') && tail[i + 1]) modelFilter = tail[++i];
        else if (a === '--verified-only') verifiedOnly = true;
        else if (a === '--no-ff') includeFastForward = false;
        else if (a === '--no-t0') includeReplayT0 = false;
        else if ((a === '--limit' || a === '-n') && tail[i + 1]) maxTasks = Math.max(0, Number(tail[++i]) || 0);
        else if (a === '--replay' && tail[i + 1]) replayId = tail[++i];
        else if ((a === '--to' || a === '--target') && tail[i + 1]) replayTargetDir = path.resolve(tail[++i]);
        else if ((a === '--at-turn' || a === '--turn') && tail[i + 1]) {
          const rawT = tail[++i];
          atTurn = rawT === 'ff' || rawT === 'post' ? 'ff' : Math.max(0, Number(rawT) || 0);
        } else if (a === '--ff') atTurn = 'ff';
        else if (a === '--json') asJson = true;
      }

      if (replayId) {
        if (!replayTargetDir) {
          process.stderr.write('`baffle forge harvest --replay <episodeId>` requires `--to <targetDir>`.\n');
          return 2;
        }
        const rep = replayHarvestedEpisodeToDisk({
          sessionsDir,
          episodeId: replayId,
          targetDir: replayTargetDir,
          atTurn,
        });
        if (asJson) {
          process.stdout.write(
            JSON.stringify(
              {
                episodeId: rep.episodeId,
                atTurn: rep.atTurn,
                targetDir: replayTargetDir,
                fileCount: Object.keys(rep.files).length,
                files: Object.keys(rep.files),
                stats: rep.stats,
              },
              null,
              2,
            ) + '\n',
          );
        } else {
          process.stdout.write(
            `✓ Materialized scenario ${rep.episodeId} (atTurn=${rep.atTurn}) -> ${replayTargetDir}\n` +
              `  Files restored (${Object.keys(rep.files).length}): ${Object.keys(rep.files).slice(0, 12).join(', ')}\n`,
          );
        }
        return 0;
      }

      const res = harvestSessionScenarios({
        sessionsDir,
        extraSessionsDirs: [path.join(home, 'imported_sessions', 'baffle')],
        modelFilter,
        verifiedOnly,
        includeFastForward,
        includeReplayT0,
        maxTasks,
        outDir,
      });
      if (asJson) {
        const { rolloutTasks: _rt, sftRows: _sr, ...summary } = res;
        process.stdout.write(JSON.stringify(summary, null, 2) + '\n');
      } else {
        process.stdout.write(
          `✓ Harvested daily-driver engineering scenarios from ${res.scannedSessions} session(s)\n` +
            `  Recorded episodes   : ${res.recordedEpisodesFound} (+ ${res.legacyEpisodesReconstructed} reconstructed from legacy transcripts)\n` +
            `  Rollout tasks (t0+ff): ${res.rolloutTaskCount} -> ${res.writtenFiles?.scenariosPath}\n` +
            `  Workstyle SFT rows  : ${res.sftRowCount} -> ${res.writtenFiles?.sftPath}\n` +
            (res.episodes.length
              ? `  Latest scenarios    :\n` +
                res.episodes
                  .slice(0, 8)
                  .map(
                    (e) =>
                      `    • ${e.episodeId} [${e.model || 'unknown'}] files=${e.accessedFiles}->${e.mutatedFiles} turns=${e.turns}${e.verifiedByShell ? ' ✓test' : ''} :: ${e.promptPreview}`,
                  )
                  .join('\n') +
                '\n'
              : ''),
        );
      }
      return 0;
    }
    if (sub === 'dataset') {
      const { archiveLocalSiblingSessionsToBaffle } = await import('../src/forge/index.js');
      const home = resolveBaffleHome();
      const tail = rawArgv.slice(2);
      const positional = tail.filter((a) => !a.startsWith('-'));
      const outDir = positional[0] || path.join(home, 'forge_data');
      const baffleOnly = tail.includes('--baffle-only');
      const keepDavaiDialect = tail.includes('--keep-davai-dialect');
      const shouldArchiveSiblings =
        tail.includes('--archive-davai') || tail.includes('--archive-siblings') || tail.includes('--import-davai');

      if (shouldArchiveSiblings) {
        const arch = archiveLocalSiblingSessionsToBaffle({
          destRootDir: path.join(home, 'imported_sessions'),
        });
        const archBreak = Object.entries(arch.archivedByHarness)
          .map(([h, n]) => `${h}=${n}`)
          .join(', ');
        process.stdout.write(
          `✓ Archived sentinel-scrubbed sibling sessions -> ${arch.destRootDir} ` +
            `(${arch.archivedCount} newly archived [${archBreak || '0 new'}], ${arch.skippedExisting} already archived)\n`,
        );
      }

      const ds = buildForgeDataset({
        sessionsDir: path.join(home, 'sessions'),
        importedRootDir: path.join(home, 'imported_sessions'),
        includeSiblingHarnesses: !baffleOnly,
        unifyDavaiTxToBaffle: !keepDavaiDialect,
        outDir,
        returnRows: false,
      });
      const byH = Object.entries(ds.byHarness || {})
        .map(([h, n]) => `${h}=${n}`)
        .join(', ');
      const mbSft = (ds.sftBytes / (1024 * 1024)).toFixed(2);
      const mbDpo = (ds.dpoBytes / (1024 * 1024)).toFixed(2);
      const mbInst = ((ds.instructSftBytes || 0) / (1024 * 1024)).toFixed(2);
      const mbTx64 = ((ds.tx64SftBytes || 0) / (1024 * 1024)).toFixed(2);
      process.stdout.write(
        `✓ Baffle Forge dataset written to ${outDir}\n` +
          `  Sessions scanned : ${ds.scannedSessions} (${ds.dedupedPrefixTurns} prefix sub-turns + ${ds.dedupedDuplicateRows} duplicate rows deduped; ${ds.skippedRawSecretTurns} raw-secret turns skipped)\n` +
          `  SFT trajectories : ${ds.sftCount} (${mbSft} MB) -> sft_trajectories.jsonl [${byH || 'seeds'}] (baffle-grounded chat=${ds.baffleGroundedChatCount || 0})\n` +
          (ds.instructSftCount > 0
            ? `  Instruct SFT mix : ${ds.instructSftCount} (${mbInst} MB) -> sft_instruct.jsonl [curated for Ripple-65B-Preview / AREX-2]\n`
            : '') +
          (ds.tx64SftCount > 0
            ? `  Long-Ctx 64k SFT : ${ds.tx64SftCount} (${mbTx64} MB, ${ds.tx64LongCount || 0} >=16k tok) -> sft_tx_64ctx.jsonl [native davai da_ops + tx + 64k multi-turn]\n`
            : '') +
          `  Contrastive DPO  : ${ds.dpoCount} (${mbDpo} MB) -> dpo_pairs.jsonl\n`,
      );
      return 0;
    }
    if (sub === 'ds1214-sft' || sub === 'agentic-sft') {
      const { buildDs1214Stage1SftCorpus, auditDs1214SftCorpusPc3 } = await import('../src/forge/index.js');
      const tail = rawArgv.slice(2);
      let count = 4000;
      let outPath = path.resolve(process.cwd(), 'eval_sweep', 'ds1214_agent_sft_v1.jsonl');
      let auditOnlyFile = '';
      const asJson = tail.includes('--json');
      for (let ti = 0; ti < tail.length; ti++) {
        const a = tail[ti];
        if ((a === '--count' || a === '-n') && tail[ti + 1]) count = Number(tail[++ti]) || 4000;
        else if ((a === '--out' || a === '-o') && tail[ti + 1]) outPath = path.resolve(tail[++ti]);
        else if (a === '--audit-only' && tail[ti + 1]) auditOnlyFile = path.resolve(tail[++ti]);
      }
      if (auditOnlyFile) {
        const rep = auditDs1214SftCorpusPc3(auditOnlyFile);
        if (asJson) process.stdout.write(JSON.stringify(rep, null, 2) + '\n');
        else {
          process.stdout.write(
            `${rep.ok ? '✓' : '✗'} PC-3 SFT Corpus Audit (${auditOnlyFile}): ${rep.totalRows} rows · ` +
              `doubleThink=${rep.doubleThinkCount} · emptyLabels=${rep.emptySupervisedCount} · secrets=${rep.secretLeakCount} · ` +
              `recoveryRows=${rep.recoveryRows} · nocotRows=${rep.nocotRows} · effortR²=${rep.effortCalibrationR2}\n`,
          );
          for (const iss of rep.issues) process.stdout.write(`  ! ${iss}\n`);
        }
        return rep.ok ? 0 : 1;
      }

      const defaultHarvest = [
        path.resolve(process.cwd(), 'eval_sweep', 'rft_1214_direct.jsonl'),
        path.resolve(process.cwd(), 'eval_sweep', 'rft_1214_dsml.jsonl'),
        path.resolve(process.cwd(), 'eval_sweep', 'rft_1214_direct_blend.jsonl'),
      ].filter((p) => fs.existsSync(p));

      const built = buildDs1214Stage1SftCorpus({
        totalRows: count,
        harvestFiles: defaultHarvest,
        outFile: outPath,
      });
      const pc3 = auditDs1214SftCorpusPc3(built.rows);
      if (asJson) {
        process.stdout.write(JSON.stringify({ built: { ...built, rows: undefined }, pc3 }, null, 2) + '\n');
      } else {
        process.stdout.write(
          `✓ Synthesized Stage-1 DeepSeek-1214 Agentic SFT Corpus -> ${built.outFile}\n` +
            `  Total Verified Rows : ${built.totalRows} (0 DPO — SFT 1st!)\n` +
            `  Slice 1 (35% tx/ops): ${built.slices.slice1_tx_and_harvest} (${built.slices.harvested_real_1214} harvested + compressed real 1214 trajectories)\n` +
            `  Slice 2 (25% synth) : ${built.slices.slice2_plan_synth_shard} ([plan: ...] + role="synth" + op="shard")\n` +
            `  Slice 3 (20% CoW)   : ${built.slices.slice3_episode_and_recovery} (episode CoT + Turn-2 -100 sandbox recovery)\n` +
            `  Slice 4 (20% twins) : ${built.slices.slice4_matched_twins_effort} (tx/engineer twins + effort 0..75 calibration)\n` +
            `  PC-3 Audit Gate     : ${pc3.ok ? '✓ PASS' : '✗ FAIL'} (doubleThink=${pc3.doubleThinkCount}, secrets=${pc3.secretLeakCount}, effortR²=${pc3.effortCalibrationR2})\n`,
        );
        for (const iss of pc3.issues) process.stdout.write(`  ! ${iss}\n`);
      }
      return pc3.ok ? 0 : 1;
    }
    if (sub === 'validate') {
      const { validateForgeJsonlFile } = await import('../src/forge/index.js');
      const home = resolveBaffleHome();
      const dataDir = path.join(home, 'forge_data');
      const jsonOut = rawArgv.includes('--json');
      const targets = rawArgv.slice(2).filter((a) => !a.startsWith('-'));
      const files =
        targets.length > 0
          ? targets
          : [
              'staged_seeds.jsonl',
              'sft_trajectories.jsonl',
              'sft_instruct.jsonl',
              'sft_tx_64ctx.jsonl',
              'sft_onpolicy_rft.jsonl',
              'sft_distilled.jsonl',
              'sft_onpolicy_rft_v3.jsonl',
              'sft_onpolicy_rft_v4.jsonl',
              'sft_onpolicy_rft_v5.jsonl',
              'sft_onpolicy_rft_v6.jsonl',
              'sft_synthetic_corrections.jsonl',
              'dpo_pairs.jsonl',
              'dpo_onpolicy.jsonl',
            ]
              .map((fn) => path.join(dataDir, fn))
              .filter((fp) => fs.existsSync(fp));
      if (!files.length) {
        process.stderr.write(`No dataset files found in ${dataDir} — pass explicit file path(s) to validate.\n`);
        return 1;
      }
      const reports = files.map((fp) => validateForgeJsonlFile(fp));
      if (jsonOut) {
        process.stdout.write(JSON.stringify(reports, null, 2) + '\n');
      } else {
        for (const r of reports) {
          const topTags = Object.entries(r.byTag)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 12)
            .map(([t, n]) => `${t}=${n}`)
            .join(', ');
          process.stdout.write(
            `${r.ok ? '✓' : '✗'} ${r.filePath}: ${r.validRows}/${r.totalRows} valid` +
              ` (${r.invalidRows} invalid, ${r.untaggedRows} untagged)\n` +
              (topTags ? `    tags: ${topTags}\n` : '') +
              (r.issues.length ? r.issues.map((x) => `    ! ${x}\n`).join('') : ''),
          );
        }
      }
      return reports.every((r) => r.ok) ? 0 : 1;
    }
    if (sub === 'distill') {
      const {
        parseForgeDistillArgs,
        formatForgeDistillDryRun,
        ForgeDistillController,
        validateForgeJsonlFile,
      } = await import('../src/forge/index.js');
      const { reapAllTrackedModalResourcesSync } = await import('../src/baffle/modal_reaper.js');
      const home = resolveBaffleHome();
      const cfg = parseForgeDistillArgs(rawArgv.slice(2), { home });
      if (cfg.validateFile) {
        const rep = validateForgeJsonlFile(cfg.validateFile);
        const topTags = Object.entries(rep.byTag)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 14)
          .map(([t, n]) => `${t}=${n}`)
          .join(', ');
        process.stdout.write(
          `${rep.ok ? '✓' : '✗'} Validated ${rep.filePath}: ${rep.validRows}/${rep.totalRows} valid (${rep.invalidRows} invalid, ${rep.untaggedRows} untagged)\n` +
            (topTags ? `  Tags : ${topTags}\n` : '') +
            (rep.issues.length ? rep.issues.map((x) => `  ! ${x}\n`).join('') : ''),
        );
        return rep.ok ? 0 : 1;
      }
      if (cfg.dryRun) {
        process.stdout.write(formatForgeDistillDryRun(cfg));
        return 0;
      }
      process.stdout.write(formatForgeDistillDryRun(cfg));
      const ctl = new ForgeDistillController(cfg);
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      const useDistillTui = shouldUseModalTui({ dryRun: cfg.dryRun, noTui: cfg.noTui });
      const distSig = () => {
        reapAllTrackedModalResourcesSync();
        process.exit(130);
      };
      if (!useDistillTui) {
        process.once('SIGINT', distSig);
        process.once('SIGTERM', distSig);
        ctl.on('log', (line) => process.stderr.write(`  [modal] ${line}\n`));
      }
      try {
        const res = useDistillTui
          ? await withModalFlowTui(
              {
                mode: 'job',
                title: cfg.stageOnly
                  ? 'Baffle Forge HF Seed Stager ($0 CPU)'
                  : 'Baffle Forge Sovereign Multi-Teacher Distiller',
                subtitle: `${cfg.count} prompts`,
                model: cfg.stageOnly ? `${cfg.sources.length} HF corpora` : cfg.teachers.map((t) => t.model.split('/').pop()).join(','),
                gpu: cfg.stageOnly ? 'cpu' : cfg.teachers.map((t) => t.gpu).join(','),
              },
              async (store) => {
                ctl.on('log', (line) => store.pushLog(line));
                const outRes = await ctl.run();
                store.patch({ status: 'done', phase: 'distillation complete' });
                return outRes;
              },
              { onAbort: () => reapAllTrackedModalResourcesSync() },
            )
          : await ctl.run();
        if (res.staged) {
          const mixLines = Object.entries(res.bySource)
            .sort((a, b) => b[1] - a[1])
            .map(([repo, n]) => {
              const mt = res.multiTurnBySource[repo] || 0;
              const flag = mt === 0 ? '  ← all single-turn' : '';
              return (
                `    ${String(n).padStart(5)}  ${((n / Math.max(1, res.totalPrompts)) * 100).toFixed(1).padStart(5)}%  ` +
                `${repo.padEnd(42)} ${String(mt).padStart(4)} multi-turn${flag}`
              );
            })
            .join('\n');

          const tagSummary = Object.entries(res.byTag || {})
            .filter(([t]) => !t.startsWith('src:') && !t.startsWith('mode:') && !t.startsWith('kind:'))
            .sort((a, b) => b[1] - a[1])
            .map(([t, n]) => `${t}=${n}`)
            .join(', ');

          // Properties of the upstream corpus itself — these are what an include/exclude decision
          // should rest on, as opposed to the realized mixture which reflects our own weights.
          const profLines = Object.entries(res.corpusProfile || {})
            .sort((a, b) => b[1].normalized - a[1].normalized)
            .map(([repo, p]) => {
              const dropNote =
                p.droppedDuplicate || p.droppedAlreadyDistilled || p.droppedOverCount
                  ? ` dropped(dup=${p.droppedDuplicate} seen=${p.droppedAlreadyDistilled} cap=${p.droppedOverCount})`
                  : '';
              return (
                `    ${repo}\n` +
                `      normalized=${p.normalized} staged=${p.staged}${dropNote}\n` +
                `      user turns/row: med=${p.medUserTurns} max=${p.maxUserTurns} ` +
                `(${p.multiUserTurnRows}/${p.normalized} rows have >1)\n` +
                `      chars/row: med=${p.medChars} max=${p.maxChars} · ` +
                `ends-on-user=${p.endsOnUser}/${p.normalized} · tool-text-surviving=${p.withToolEvidence}`
              );
            })
            .join('\n');
          const valLine = res.validation
            ? `  Validation        : ${res.validation.ok ? 'PASS' : 'FAIL'} (${res.validation.validRows}/${res.validation.totalRows} valid)\n`
            : '';
          process.stdout.write(
            `✓ Staged ${res.totalPrompts}/${res.requested} seeds (no GPU spend) -> ${res.outStaged}\n` +
              `  Raw rows pulled   : ${res.rawSeeds} (${res.skippedExisting} already-distilled seeds skipped)\n` +
              `  Realized mixture  :\n${mixLines || '    (empty)'}\n` +
              `  Multi-turn seeds  : ${res.multiTurnSeeds}/${res.totalPrompts} ` +
              `(${((res.multiTurnSeeds / Math.max(1, res.totalPrompts)) * 100).toFixed(1)}%)\n` +
              `  Perturbation mode : bf_ops=${res.byMode.bf_ops || 0} · chat=${res.byMode.chat || 0}\n` +
              (tagSummary ? `  Slice tags        : ${tagSummary}\n` : '') +
              `  Sentinel-bearing  : ${res.sentinelSeeds} seeds in conversation turns ` +
              `(${res.injectedSentinelSeeds} injected by bf_ops/sentinel wrap, ${res.organicSentinelSeeds} organic from scrubbed data)\n` +
              valLine +
              `  Corpus profile (upstream properties, independent of preset weights):\n${profLines || '    (empty)'}\n` +
              (res.dumpNormalized ? `  Pre-perturbation seeds -> ${res.dumpNormalized}\n` : ''),
          );
          if (res.validation && !res.validation.ok) {
            process.stderr.write(
              `! Staged batch failed validation (${res.validation.invalidRows} invalid rows):\n` +
                res.validation.issues.slice(0, 10).map((x) => `    ${x}\n`).join(''),
            );
            return 1;
          }
          if (res.emptySources.length) {
            process.stderr.write(
              `! ${res.emptySources.length} configured source(s) yielded ZERO seeds — their quota was absorbed by the rest:\n` +
                res.emptySources.map((r) => `    ${r}\n`).join('') +
                `  Check the [modal] log above for \`Warning: skipped '<repo>'\`.\n`,
            );
            return 1;
          }
          return 0;
        }
        const byT = Object.entries(res.byTeacher || {})
          .map(([t, n]) => `${t}=${n}`)
          .join(', ');
        const srcMix = Object.entries(res.sampledBySource || {})
          .sort((a, b) => b[1] - a[1])
          .map(([r, n]) => `${r.split('/').pop()}=${n}`)
          .join(', ');
        const rejSummary = Object.entries(res.rejectedByReason || {})
          .sort((a, b) => b[1] - a[1])
          .map(([k, n]) => `${k}=${n}`)
          .join(', ');
        const tStatLines = Object.entries(res.teacherStats || {})
          .map(
            ([m, st]) =>
              `    ${m}: valid=${st.valid}/${st.candidates} · won=${st.accepted} · avgThink=${st.avgThinkChars}ch · avgText=${st.avgTextChars}ch` +
              (st.hitLengthCap ? ` · hitCap=${st.hitLengthCap}` : '') +
              (st.httpErrors ? ` · httpErr=${st.httpErrors}` : ''),
          )
          .join('\n');
        const cotNote =
          res.savedReasoningRows > 0
            ? ` (reasoning_content banked on ${res.savedReasoningRows}/${res.acceptedSft} rows)`
            : '';
        process.stdout.write(
          `✓ Sovereign Modal distillation complete!\n` +
            `  Prompts processed : ${res.totalPrompts} (${res.skippedExisting} prior seeds skipped)` +
            (srcMix ? ` [${srcMix}]` : '') +
            `\n` +
            `  Accepted SFT      : ${res.acceptedSft} -> ${res.outSft} [${byT || 'none'}]${cotNote}\n` +
            `  Natural cDPO pairs: ${res.emittedDpo} -> ${res.outDpo}\n` +
            (tStatLines ? `  Teacher telemetry :\n${tStatLines}\n` : '') +
            (rejSummary ? `  Rejected reasons  : ${rejSummary}\n` : ''),
        );
        if (cfg.rebuildDataset && res.acceptedSft > 0) {
          const ds = buildForgeDataset({
            sessionsDir: path.join(home, 'sessions'),
            importedRootDir: path.join(home, 'imported_sessions'),
            includeSiblingHarnesses: true,
            outDir: cfg.outDir,
            returnRows: false,
          });
          process.stdout.write(
            `✓ Merged into ${cfg.outDir}: ${ds.sftCount} total SFT trajectories · ${ds.dpoCount} total DPO pairs\n`,
          );
        }
        return 0;
      } finally {
        process.off('SIGINT', distSig);
        process.off('SIGTERM', distSig);
      }
    }
    if (sub === 'jobs' || sub === 'list') {
      const { listForgeJobs } = await import('../src/forge/index.js');
      const jobs = listForgeJobs(resolveBaffleHome());
      if (!jobs.length) {
        process.stdout.write('No local Forge jobs yet.\n');
        return 0;
      }
      for (const j of jobs) {
        process.stdout.write(
          `${(j.jobId || '?').padEnd(34)} adapter=${j.adapterName || '-'}  sft=${j.sftSteps ?? '-'} steps (loss=${j.sftLoss?.toFixed?.(4) ?? '-'})  $${j.costUsd ?? '-'}\n`,
        );
      }
      return 0;
    }
    if (sub === 'logs') {
      const { spawn } = await import('node:child_process');
      const { resolveModalCli } = await import('../src/baffle/modal_ephemeral.js');
      const { listModalAppsSync, isBaffleModalApp } = await import('../src/baffle/modal_reaper.js');
      const { listForgeJobs } = await import('../src/forge/index.js');
      const cli = resolveModalCli();
      let targetAppId = rawArgv[2] && /^ap-[A-Za-z0-9]+$/.test(rawArgv[2]) ? rawArgv[2] : '';

      if (!targetAppId && rawArgv[2] && !rawArgv[2].startsWith('-')) {
        const jobs = listForgeJobs(resolveBaffleHome());
        const match = jobs.find((j) => (j.jobId || '').includes(rawArgv[2]));
        const idFile = match ? path.join(match.dir, 'modal_app_id.txt') : '';
        if (idFile && fs.existsSync(idFile)) {
          targetAppId = fs.readFileSync(idFile, 'utf8').trim();
        }
      }

      if (!targetAppId) {
        const listed = listModalAppsSync({ cmd: cli.cmd, prefixArgs: cli.prefixArgs });
        if (listed.ok) {
          const active = listed.apps.filter((r) => r && r.app_id && r.state !== 'stopped' && isBaffleModalApp(r));
          if (active.length > 0) targetAppId = active[0].app_id;
        }
      }

      if (!targetAppId) {
        // Fallback: print latest local `console.log` + `telemetry.jsonl` if container already exited
        const jobs = listForgeJobs(resolveBaffleHome());
        const latest = jobs[0];
        if (latest) {
          process.stdout.write(`No active remote Modal container — showing latest local job (${latest.jobId}):\n`);
          const cLog = path.join(latest.dir, 'console.log');
          const tLog = path.join(latest.dir, 'telemetry.jsonl');
          if (fs.existsSync(cLog)) process.stdout.write(fs.readFileSync(cLog, 'utf8'));
          else if (fs.existsSync(tLog)) process.stdout.write(fs.readFileSync(tLog, 'utf8'));
          return 0;
        }
        process.stderr.write('No active Baffle Modal container or local Forge job found.\n');
        return 1;
      }

      process.stderr.write(`[forge logs] Streaming live Modal container logs for ${targetAppId} (Ctrl+C detaches without stopping job)…\n`);
      return await new Promise((resolve, reject) => {
        const child = spawn(cli.cmd, [...cli.prefixArgs, 'app', 'logs', targetAppId], {
          stdio: 'inherit',
          windowsHide: true,
          env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
        });
        child.on('error', reject);
        child.on('close', (c) => resolve(c ?? 0));
      });
    }
    if (sub === 'diag') {
      const { listForgeJobs, summarizeForgeTelemetry } = await import('../src/forge/index.js');
      const jobs = listForgeJobs(resolveBaffleHome());
      const target = rawArgv[2] ? jobs.find((j) => (j.jobId || '').includes(rawArgv[2])) : jobs[0];
      if (!target) {
        process.stderr.write('No matching Forge job telemetry found.\n');
        return 1;
      }
      process.stdout.write(JSON.stringify(summarizeForgeTelemetry(target.dir), null, 2) + '\n');
      return 0;
    }
    if (['train', 'resume', 'merge', 'inspect', 'cache', 'push', 'opd'].includes(sub)) {
      const {
        ForgeTrainController,
        parseForgeTrainArgs,
        formatForgeDryRunSummary,
      } = await import('../src/forge/index.js');
      const home = resolveBaffleHome();
      const parsed = parseForgeTrainArgs(rawArgv.slice(2), { sub, home });
      const ctl = new ForgeTrainController(parsed);

      if (parsed.dryRun) {
        process.stdout.write(formatForgeDryRunSummary(ctl));
        return 0;
      }

      if (parsed.pushOnly && !parsed.pushToHub) {
        process.stderr.write(
          'Usage: baffle forge push -m <model> --adapter <checkpoint> --push-to-hub <hf-user>/<repo> [--lora-only|--merged-only] [--public]\n',
        );
        return 2;
      }

      if (!parsed.mergeOnly && !parsed.dpoOnly && !parsed.inspectOnly && !parsed.cacheOnly && !parsed.pushOnly && !fs.existsSync(parsed.sftFile)) {
        process.stderr.write(`Missing ${parsed.sftFile} — run \`baffle forge dataset\` first.\n`);
        return 1;
      }
      if (parsed.dpoOnly && !parsed.inspectOnly && !parsed.cacheOnly && !parsed.pushOnly && (!parsed.dpoFile || !fs.existsSync(parsed.dpoFile))) {
        process.stderr.write(`Missing ${parsed.dpoFile} — run \`baffle forge dataset\` first.\n`);
        return 1;
      }

      const useInteractivePane =
        process.stdout.isTTY && process.stdin.isTTY && !parsed.noTui && !parsed.inspectOnly && !parsed.cacheOnly && !parsed.pushOnly;
      if (useInteractivePane) {
        const [{ default: React }, { render }, { ForgeTrainPane }] = await Promise.all([
          import('react'),
          import('ink'),
          import('../src/ui/ForgeTrainPane.js'),
        ]);
        let appInst;
        const closeUi = () => appInst?.unmount();
        appInst = render(React.createElement(ForgeTrainPane, { controller: ctl, onClose: closeUi }), {
          exitOnCtrlC: false,
        });
        const sigHandler = () => {
          ctl.hardKill().finally(() => {
            closeUi();
            process.exit(130);
          });
        };
        process.once('SIGINT', sigHandler);
        process.once('SIGTERM', sigHandler);
        try {
          await ctl.start();
          await appInst.waitUntilExit();
          return 0;
        } catch (err) {
          process.stderr.write(`\n✗ Forge train failed: ${err.message}\n`);
          closeUi();
          return 1;
        } finally {
          process.off('SIGINT', sigHandler);
          process.off('SIGTERM', sigHandler);
        }
      }

      // Utility Modal operations (`cache` | `inspect` | `push`): clean Ink TUI on interactive TTYs!
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      if (shouldUseModalTui({ noTui: parsed.noTui })) {
        const opTitle = parsed.pushOnly
          ? `Baffle Forge Hub Uploader (${parsed.pushToHub})`
          : parsed.cacheOnly
            ? 'Baffle Forge Volume Weight Pre-Cacher ($0 CPU)'
            : 'Baffle Forge Architecture & Linear Module Inspector';
        await withModalFlowTui(
          {
            mode: 'job',
            title: opTitle,
            model: parsed.baseModel,
            lora: parsed.cacheOnly ? (parsed.fromAdapter || '') : (parsed.adapterName || ''),
            gpu: parsed.pushOnly || parsed.cacheOnly ? 'cpu' : parsed.gpu,
          },
          async (store) => {
            ctl.on('log', (line) => store.pushLog(line));
            ctl.on('event', (ev) => {
              if (ev.event === 'stage' && ev.stage) store.patch({ phase: ev.stage.replace(/_/g, ' ') });
            });
            await ctl.start();
            store.patch({ status: 'done', phase: 'complete' });
          },
          { onAbort: () => ctl.hardKill() },
        );
        process.stdout.write(`BAFFLE_FORGE_DONE ${JSON.stringify(ctl.doneMeta)}\n`);
        return 0;
      }

      // Non-TTY / `--plain` live-streaming fallback
      const plainSig = () => {
        ctl.hardKill().finally(() => process.exit(130));
      };
      process.once('SIGINT', plainSig);
      process.once('SIGTERM', plainSig);
      ctl.on('log', (line) => {
        process.stderr.write(`  [modal] ${line}\n`);
      });
      ctl.on('event', (ev) => {
        if (ev.event === 'stage') {
          process.stdout.write(`[forge:${ev.stage}] ${JSON.stringify(ev)}\n`);
        } else if (ev.event === 'telemetry') {
          process.stdout.write(
            `[${ev.phase.toUpperCase()} ${ev.step}/${ev.total_steps}] loss=${ev.loss} (ema=${ev.loss_ema}) ` +
              `‖∇‖=${ev.grad_norm} ${ev.step_ms}ms/it vram=${ev.vram_gib}GiB $${ev.cost_usd}\n`,
          );
        }
      });
      try {
        await ctl.start();
        process.stdout.write(`BAFFLE_FORGE_DONE ${JSON.stringify(ctl.doneMeta)}\n`);
        return 0;
      } finally {
        process.off('SIGINT', plainSig);
        process.off('SIGTERM', plainSig);
      }
    }
    if (sub === 'quantize') {
      const { spawn } = await import('node:child_process');
      const { resolveModalRunner } = await import('../src/baffle/modal_ephemeral.js');
      const {
        setModalPythonCmd,
        trackModalChildPid,
        untrackModalChildPid,
        trackModalAppId,
        untrackModalAppId,
        reapAllTrackedModalResourcesSync,
      } = await import('../src/baffle/modal_reaper.js');
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      let adapterName = 'inkling2_26b_bf_ops_v1';
      let gpu = 'RTX-PRO-6000';
      let force = false;
      let noTui = false;
      const qArgs = rawArgv.slice(2);
      for (let i = 0; i < qArgs.length; i++) {
        const a = qArgs[i];
        if (a === '--adapter') adapterName = qArgs[++i] || adapterName;
        else if (a === '--gpu') gpu = qArgs[++i] || gpu;
        else if (a === '--force') force = true;
        else if (a === '--plain' || a === '--no-tui') noTui = true;
        else if (!a.startsWith('-')) adapterName = a;
      }
      const quantScript = path.join(HERE, '..', 'baffle_modal', 'inkling_quant.py');
      const runner = resolveModalRunner();
      if (runner.prefixArgs[0] === '-m') setModalPythonCmd(runner.cmd);
      const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? quantScript : x));
      const fullArgs = [
        ...(runner.prefixArgs[0] === '-m' ? ['-W', 'ignore'] : []),
        ...modalArgs,
        '--adapter-name',
        adapterName,
        '--gpu',
        gpu,
        ...(force ? ['--force'] : []),
      ];

      if (shouldUseModalTui({ noTui })) {
        const code = await withModalFlowTui(
          {
            mode: 'job',
            title: 'Baffle Forge Inkling2 NVFP4 + MXFP8 Quantizer',
            gpu,
            model: 'thinkingmachines/Inkling-2-Mini',
            lora: adapterName,
          },
          async (store) => {
            let appId = null;
            return await new Promise((resolve, reject) => {
              const child = spawn(runner.cmd, fullArgs, {
                stdio: ['ignore', 'pipe', 'pipe'],
                windowsHide: true,
                env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
              });
              if (child.pid) trackModalChildPid(child.pid);
              const onChunk = (buf) => {
                for (const ln of String(buf).split(/[\r\n]+/)) {
                  const clean = ln.trim();
                  if (!clean) continue;
                  const m = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(clean);
                  if (m && !appId) {
                    appId = m[1];
                    trackModalAppId(appId);
                  }
                  store.pushLog(clean);
                }
              };
              child.stdout.on('data', onChunk);
              child.stderr.on('data', onChunk);
              child.on('error', reject);
              child.on('close', (c) => {
                if (child.pid) untrackModalChildPid(child.pid);
                if (appId) untrackModalAppId(appId);
                store.patch({
                  status: (c ?? 0) === 0 ? 'done' : 'error',
                  phase: (c ?? 0) === 0 ? 'quantization complete' : `exited with code ${c}`,
                });
                resolve(c ?? 0);
              });
            });
          },
          { onAbort: () => reapAllTrackedModalResourcesSync() },
        );
        if (code === 0) {
          process.stdout.write(`✓ Quantized /cache/merged/${adapterName} -> NVFP4+MXFP8 on Modal ${gpu}\n`);
        }
        return code;
      }

      process.stdout.write(`[forge quantize] Converting /cache/merged/${adapterName} -> Inkling2 NVFP4+MXFP8 on Modal ${gpu}…\n`);
      const quantSig = () => {
        reapAllTrackedModalResourcesSync();
        process.exit(130);
      };
      process.once('SIGINT', quantSig);
      process.once('SIGTERM', quantSig);
      try {
        const code = await new Promise((resolve, reject) => {
          const child = spawn(runner.cmd, fullArgs, {
            stdio: 'inherit',
            windowsHide: true,
            env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
          });
          if (child.pid) trackModalChildPid(child.pid);
          child.on('error', reject);
          child.on('close', (c) => {
            if (child.pid) untrackModalChildPid(child.pid);
            resolve(c ?? 0);
          });
        });
        return code;
      } finally {
        process.off('SIGINT', quantSig);
        process.off('SIGTERM', quantSig);
      }
    }
    if (sub === 'eval') {
      const {
        formatForgeEvalCard,
        formatForgeEvalSweepTable,
        resolveEvalSweepTargets,
      } = await import('../src/forge/index.js');
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      const { reduceBoostGridState } = await import('../src/ui/BoostTilesPane.js');
      const { reapAllTrackedModalResourcesSync } = await import('../src/baffle/modal_reaper.js');

      const hasArmWord = rawArgv[2] && !rawArgv[2].startsWith('-');
      const arm = hasArmWord && rawArgv[2].toUpperCase() === 'A0' ? 'A0' : 'A1';
      const rawTail = rawArgv.slice(hasArmWord ? 3 : 2);
      const parsedEvalArgs = parseBaffleArgs(rawTail);
      const hasFrontier = rawTail.includes('--frontier');
      const hasExtended = rawTail.includes('--extended') || rawTail.includes('--all');
      const suite =
        hasFrontier && hasExtended
          ? 'mega'
          : hasFrontier
            ? 'frontier'
            : hasExtended
              ? 'extended'
              : rawTail.includes('--code-mode')
                ? 'code-mode'
                : rawTail.includes('--core')
                  ? 'core'
                  : 'full';
      const baseModelArg = parsedEvalArgs.overrides.BAFFLE_MODEL || 'ripple-65b-preview';
      const targets = resolveEvalSweepTargets({
        model: baseModelArg,
        lora: parsedEvalArgs.lora ?? null,
        loras: parsedEvalArgs.loras || '',
        sweep: parsedEvalArgs.sweep || '',
      });
      const outDir = parsedEvalArgs.outDir ? path.resolve(parsedEvalArgs.outDir) : null;
      if (outDir) fs.mkdirSync(outDir, { recursive: true });

      const useEvalTui = shouldUseModalTui({
        json: Boolean(parsedEvalArgs.json),
        noTui: Boolean(parsedEvalArgs.noTui),
      });

      let activeSession = null;
      const evaluateAllTargets = async (store = null) => {
        const completed = [];
        for (let ti = 0; ti < targets.length; ti++) {
          const target = targets[ti];
          const cachedReportFile = outDir ? path.join(outDir, `${target.label}.json`) : null;
          if (cachedReportFile && fs.existsSync(cachedReportFile)) {
            try {
              const cachedRep = JSON.parse(fs.readFileSync(cachedReportFile, 'utf8'));
              const entry = {
                label: target.label,
                model: target.model,
                lora: target.lora || 'base',
                spinupSec: cachedRep.spinupSec ?? null,
                rep: cachedRep,
                resumedFromDisk: true,
              };
              completed.push(entry);
              store?.patch({
                targetIndex: ti + 1,
                completedTargets: [...completed],
                phase: `loaded cached ${target.label}.json`,
              });
              continue;
            } catch {
              /* re-run corrupt JSON */
            }
          }

          if (ti > 0 && parsedEvalArgs.modalGpu) {
            store?.patch({ phase: 'cooldown 4s while Modal releases previous GPU…' });
            await new Promise((r) => setTimeout(r, 4000));
          }

          const targetOverrides = {
            ...parsedEvalArgs.overrides,
            ...(target.model ? { BAFFLE_MODEL: target.model, BAFFLE_MODAL_MODEL: target.model } : {}),
          };
          const s = await createBaffleSession({ overrides: targetOverrides });
          activeSession = s;

          const effEvalGpu =
            parsedEvalArgs.modalGpu === 'auto'
              ? s.modalManager.gpuConfig.gpu
              : parsedEvalArgs.modalGpu || s.router.name;

          store?.patch({
            targetIndex: ti + 1,
            model: target.model,
            lora: target.lora || s.modalManager?.activeLora || '',
            gpu: effEvalGpu,
            ctxLen: parsedEvalArgs.maxModelLen || s.modalManager?.maxModelLen || null,
            specLabel: parsedEvalArgs.noSpec ? 'off' : '',
            phase: parsedEvalArgs.modalGpu ? 'allocating Modal container' : 'running evaluation suite',
            taskDone: 0,
            taskRows: [],
            activeTask: null,
            appId: null,
          });

          try {
            let spinupSec = null;
            if (parsedEvalArgs.modalGpu) {
              const spawnGpu = parsedEvalArgs.modalGpu === 'auto' ? undefined : parsedEvalArgs.modalGpu;
              if (!store) {
                process.stderr.write(
                  `[forge eval] Spawning ephemeral Modal ${(spawnGpu || s.modalManager.gpuConfig.gpu).toUpperCase()} for ${target.model}${target.lora ? ` (lora=${target.lora})` : ''}…\n`,
                );
              }
              const st = await s.modalManager.spawn({
                gpu: spawnGpu,
                model: target.model,
                lora: target.lora,
                maxModelLen: parsedEvalArgs.maxModelLen,
                disableSpeculative: Boolean(parsedEvalArgs.noSpec),
                onLog: (l) => {
                  if (store) store.pushLog(l);
                  else process.stderr.write(`  [modal] ${l}\n`);
                },
              });
              spinupSec = (st.timings.spinupTotalMs || 0) / 1000;
              if (store) {
                store.patch({
                  phase: `E2EE worker ready (${spinupSec.toFixed(1)}s) — running [${arm}/${suite}]`,
                  lora: st.lora || (target.lora === 'base' ? 'base' : ''),
                  ctxLen: st.maxModelLen,
                  specLabel: st.speculative || 'off',
                });
              } else {
                process.stderr.write(
                  `[forge eval] ✓ E2EE worker ready in ${spinupSec.toFixed(1)}s — running [${arm}] benchmark…\n`,
                );
              }
            }

            const rep = await runForgeEval({
              adapter: s.router,
              arm,
              suite,
              padContext: Boolean(parsedEvalArgs.padContext),
              evalBothCot: Boolean(parsedEvalArgs.evalBothCot),
              keepEpisodeCot: Boolean(parsedEvalArgs.keepEpisodeCot),
              agentic: parsedEvalArgs.agentic || 'solo',
              boostTrunks: parsedEvalArgs.boostTrunks || 4,
              boostLeaves: parsedEvalArgs.boostLeaves || 4,
              boostSynth: Boolean(parsedEvalArgs.boostSynth),
              onProgress: store
                ? (ev) => {
                    if (ev.type === 'suite-start') {
                      store.patch({ taskTotal: ev.totalTasks, taskDone: 0, taskRows: [] });
                    } else if (ev.type === 'task-start') {
                      store.patch({
                        phase: `evaluating ${ev.id}`,
                        activeTask: {
                          id: ev.id,
                          index: ev.index,
                          total: ev.total,
                          bucketTokens: ev.bucketTokens,
                          thinkingChars: 0,
                          textChars: 0,
                          preview: '',
                          ttftMs: null,
                          tokPerSec: 0,
                        },
                      });
                    } else if (ev.type === 'task-stream') {
                      store.patch((prev) => ({
                        activeTask: prev.activeTask
                          ? {
                              ...prev.activeTask,
                              ttftMs: ev.ttftMs,
                              tokPerSec: ev.tokPerSec,
                              thinkingChars: ev.thinkingChars,
                              textChars: ev.textChars,
                              preview: ev.preview,
                            }
                          : null,
                      }));
                    } else if (ev.type === 'task-boost-grid') {
                      store.patch((prev) => ({
                        boostGrid: reduceBoostGridState(prev.boostGrid, ev.boostEvent),
                      }));
                    } else if (ev.type === 'task-done') {
                      store.patch((prev) => ({
                        taskDone: ev.index,
                        activeTask: null,
                        boostGrid: null,
                        taskRows: [...prev.taskRows, ev.row],
                      }));
                    }
                  }
                : undefined,
            });

            const resolvedLora = s.modalManager?.activeLora || (target.lora === 'base' ? 'base' : target.lora) || null;
            const enrichedRep = { ...rep, spinupSec, lora: resolvedLora, snapshotLabel: target.label };
            if (cachedReportFile) {
              fs.writeFileSync(cachedReportFile, JSON.stringify(enrichedRep, null, 2) + '\n', 'utf8');
            }
            completed.push({
              label: target.label,
              model: target.model,
              lora: resolvedLora,
              spinupSec,
              rep: enrichedRep,
            });
            store?.patch({
              completedTargets: [...completed],
              phase: `completed ${target.label} (tearing down GPU…)`,
            });
          } finally {
            await s.teardown('forge-eval');
            activeSession = null;
          }
        }
        return completed;
      };

      let completedEntries = [];
      if (useEvalTui) {
        completedEntries = await withModalFlowTui(
          {
            mode: 'eval',
            title:
              targets.length > 1
                ? `Baffle Forge Lineage Sweep [${arm}/${suite}]`
                : `Baffle Forge Eval [${arm}/${suite}]`,
            subtitle: targets.length > 1 ? `${targets.length} snapshots` : '',
            arm,
            suite,
            targetTotal: targets.length,
            verbose: Boolean(parsedEvalArgs.verbose),
          },
          async (store) => {
            const out = await evaluateAllTargets(store);
            store.patch({ status: 'done', phase: 'evaluation complete' });
            return out;
          },
          {
            onAbort: async () => {
              if (activeSession) await activeSession.teardown('eval-abort');
              reapAllTrackedModalResourcesSync();
            },
          },
        );
      } else {
        const evalSig = async (sig) => {
          if (activeSession) await activeSession.teardown(`eval-signal:${sig}`);
          reapAllTrackedModalResourcesSync();
          process.exit(130);
        };
        process.once('SIGINT', evalSig);
        process.once('SIGTERM', evalSig);
        try {
          completedEntries = await evaluateAllTargets(null);
        } finally {
          process.off('SIGINT', evalSig);
          process.off('SIGTERM', evalSig);
        }
      }

      if (outDir && completedEntries.length > 1) {
        fs.writeFileSync(
          path.join(outDir, 'sweep_summary.json'),
          JSON.stringify({ arm, suite, count: completedEntries.length, snapshots: completedEntries }, null, 2) + '\n',
          'utf8',
        );
      }

      if (parsedEvalArgs.json) {
        const payload =
          completedEntries.length === 1
            ? completedEntries[0].rep
            : { arm, suite, count: completedEntries.length, snapshots: completedEntries };
        process.stdout.write(JSON.stringify(payload, null, 2) + '\n');
      } else {
        for (const entry of completedEntries) {
          process.stdout.write(
            '\n' +
              formatForgeEvalCard(entry.rep, {
                spinupSec: entry.spinupSec,
                lora: entry.lora,
                color: Boolean(process.stdout.isTTY),
                verbose: Boolean(parsedEvalArgs.verbose),
              }) +
              '\n',
          );
        }
        if (completedEntries.length > 1) {
          process.stdout.write(
            '\n' +
              formatForgeEvalSweepTable(completedEntries, {
                color: Boolean(process.stdout.isTTY),
              }) +
              '\n',
          );
        }
      }
      return 0;
    }
    if (sub === 'rollout' || sub === 'rft') {
      const {
        parseForgeRolloutArgs,
        formatForgeRolloutDryRun,
        ForgeRolloutController,
        validateForgeJsonlFile,
      } = await import('../src/forge/index.js');
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      const { reapAllTrackedModalResourcesSync } = await import('../src/baffle/modal_reaper.js');
      const home = resolveBaffleHome();
      const cfg = parseForgeRolloutArgs(rawArgv.slice(2), { home });
      process.stdout.write(formatForgeRolloutDryRun(cfg) + '\n');
      if (cfg.dryRun) return 0;

      const ctl = new ForgeRolloutController(cfg);
      const useRolloutTui = shouldUseModalTui({ dryRun: cfg.dryRun, noTui: cfg.noTui });
      const rollSig = () => {
        ctl.abort();
        reapAllTrackedModalResourcesSync();
        process.exit(130);
      };
      if (!useRolloutTui) {
        process.once('SIGINT', rollSig);
        process.once('SIGTERM', rollSig);
        ctl.on('log', (line) => process.stderr.write(`  [modal] ${line}\n`));
      }
      try {
        const res = useRolloutTui
          ? await withModalFlowTui(
              {
                mode: 'job',
                title: 'Baffle Forge On-Policy Execution-Verified Rollouts (Phase 3 RFT)',
                subtitle: `${cfg.count} tasks × K=${cfg.samples}`,
                gpu: cfg.gpu,
                model: cfg.model,
                lora: cfg.lora || 'base',
              },
              async (store) => {
                ctl.on('log', (line) => store.pushLog(line));
                const outRes = await ctl.run();
                store.patch({ status: 'done', phase: 'rollout verification complete' });
                return outRes;
              },
              {
                onAbort: () => {
                  ctl.abort();
                  reapAllTrackedModalResourcesSync();
                },
              },
            )
          : await ctl.run();
        const val = fs.existsSync(res.outBlended) && res.blendedV3Total > 0 ? validateForgeJsonlFile(res.outBlended) : null;
        const failStr = Object.entries(res.failureReasons || {})
          .sort((a, b) => b[1] - a[1])
          .slice(0, 6)
          .map(([k, n]) => `${k}=${n}`)
          .join(', ');
        process.stdout.write(
          `\n✓ Phase 3 On-Policy Execution-Verified Rollouts Complete!\n` +
            `  Pass 1 Solved    : ${res.pass1Solved}/${res.totalTasks} (${res.passAtK}% Pass@${res.samplesPerTask})\n` +
            `  Turn-2 Recovered : ${res.turn2Recovered}/${res.liveRecoveryAttempted} live CoW sandbox errors fixed (Turn 1 loss-masked to -100)\n` +
            `  RFT Winners      : ${res.rftWinnersWritten} -> ${res.outRft}\n` +
            `  Ready v3 SFT Mix : ${res.blendedV3Total} rows (${res.replayAdded} 64k replay rows blended) -> ${res.outBlended}${val ? ` [${val.ok ? 'VALID' : 'ISSUES'}]` : ''}\n` +
            `  On-Policy cDPO   : ${res.onPolicyDpoPairs} pairs -> ${res.outDpo}\n` +
            (res.syntheticCorrectionsWritten > 0
              ? `  Companion Repairs: ${res.syntheticCorrectionsWritten} reasoning-frozen repairs -> ${res.outCorrections} (${res.sharedCotDpoPairs || 0} shared-CoT cDPO pairs)\n`
              : '') +
            (failStr ? `  Unsolved reasons : ${failStr}\n` : ''),
        );
        return val && !val.ok ? 1 : 0;
      } finally {
        process.off('SIGINT', rollSig);
        process.off('SIGTERM', rollSig);
      }
    }
    if (sub === 'dflash' || sub === 'dflash2') {
      const {
        parseForgeDflashArgs,
        formatForgeDflashDryRun,
        computeOneMillionContextReadiness,
        ForgeDflashController,
      } = await import('../src/forge/index.js');
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      const { reapAllTrackedModalResourcesSync } = await import('../src/baffle/modal_reaper.js');
      const home = resolveBaffleHome();
      const cfg = parseForgeDflashArgs(rawArgv.slice(2), { home });
      if (!cfg.json) {
        process.stdout.write(formatForgeDflashDryRun(cfg));
      }
      if (cfg.dryRun) {
        if (cfg.json) process.stdout.write(JSON.stringify(cfg, null, 2) + '\n');
        return 0;
      }
      if (cfg.mode === 'train' && (!cfg.sftFile || !fs.existsSync(cfg.sftFile))) {
        process.stderr.write(`Missing SFT file ${cfg.sftFile} — run \`baffle forge dataset\` or \`baffle forge rollout\` first.\n`);
        return 1;
      }
      const ctl = new ForgeDflashController(cfg);
      const useDflashTui = shouldUseModalTui({
        dryRun: cfg.dryRun,
        json: cfg.json,
        noTui: cfg.noTui,
      });
      const dfSig = () => {
        reapAllTrackedModalResourcesSync();
        process.exit(130);
      };
      if (!useDflashTui) {
        process.once('SIGINT', dfSig);
        process.once('SIGTERM', dfSig);
        ctl.on('log', (line) => process.stderr.write(`  [modal] ${line}\n`));
        ctl.on('event', (ev) => {
          if (ev.event === 'telemetry') {
            process.stdout.write(
              `  [DFLASH ${ev.step}/${ev.total_steps}] loss=${ev.loss} (ema=${ev.loss_ema}) ‖∇‖=${ev.grad_norm} ${ev.step_ms}ms/it vram=${ev.vram_gib}GiB\n`,
            );
          } else if (ev.event === 'stage') {
            process.stdout.write(`  [dflash:${ev.stage}] ${JSON.stringify(ev)}\n`);
          }
        });
      }
      try {
        const res = useDflashTui
          ? await withModalFlowTui(
              {
                mode: 'dflash',
                title:
                  cfg.mode === 'train'
                    ? `Baffle Forge DFlash2 (k=16) Alignment -> /cache/dflash/${cfg.outName}`
                    : cfg.gpuProbe
                      ? 'Baffle Forge 1M + DFlash2 Live GPU Probe'
                      : 'Baffle Forge 1M + DFlash2 Volume Preflight',
                gpu: cfg.mode === 'train' || cfg.gpuProbe ? cfg.gpu : 'cpu',
                model: cfg.model,
                lora: cfg.lora || 'base',
                ctxLen: cfg.ctxLen,
                specLabel: 'dflash(k=16)',
                dflashReadiness: computeOneMillionContextReadiness({
                  model: cfg.model,
                  gpu: cfg.gpu,
                  ctxLen: cfg.ctxLen,
                  lora: cfg.lora,
                }),
              },
              async (store) => {
                ctl.on('log', (line) => store.pushLog(line));
                ctl.on('event', (ev) => {
                  if (ev.event === 'telemetry') {
                    store.patch((prev) => ({
                      phase: `training step ${ev.step}/${ev.total_steps}`,
                      dflashTicks: [...prev.dflashTicks, ev],
                    }));
                  } else if (ev.event === 'stage' && ev.stage) {
                    store.patch({ phase: ev.stage.replace(/_/g, ' ') });
                  }
                });
                const outRes = await ctl.run();
                if (outRes?.gpuProbe?.regimes) {
                  store.patch({ dflashRegimes: outRes.gpuProbe.regimes });
                }
                store.patch({ status: 'done', phase: 'complete' });
                return outRes;
              },
              { onAbort: () => reapAllTrackedModalResourcesSync() },
            )
          : await ctl.run();
        if (cfg.json) {
          process.stdout.write(JSON.stringify(res, null, 2) + '\n');
        } else if (cfg.mode === 'train') {
          process.stdout.write(
            `\n✓ DFlash2 (k=16) aligned drafter saved to ${res.outDir} (loss_ema=${res.finalLossEma}, max_pos=${res.maxPositionEmbeddings}, ${res.elapsedSec}s)\n`,
          );
        } else {
          process.stdout.write(`\n✓ DFlash2 + 1M Modal Volume check complete: ${JSON.stringify(res, null, 2)}\n`);
        }
        return res?.ok === false ? 1 : 0;
      } finally {
        process.off('SIGINT', dfSig);
        process.off('SIGTERM', dfSig);
      }
    }
    if (sub === 'ut-bench' || sub === 'ultraterminal' || sub === 'ut') {
      const {
        UT_BENCH_HELP_TEXT,
        parseUtBenchArgs,
        serializeUtBenchConfigYaml,
        ensureUtManifestsExported,
        formatUtLeaderboard,
        formatUtSelfTestReport,
        UtBenchController,
      } = await import('../src/forge/index.js');
      const { shouldUseModalTui, withModalFlowTui } = await import('../src/ui/ModalFlowPane.js');
      const { reapAllTrackedModalResourcesSync } = await import('../src/baffle/modal_reaper.js');
      const cfg = parseUtBenchArgs(rawArgv.slice(2), { cwd: process.cwd() });
      if (cfg.help) {
        process.stdout.write(UT_BENCH_HELP_TEXT);
        return 0;
      }
      if (cfg.dumpYamlFile) {
        const yamlText = serializeUtBenchConfigYaml(cfg, { cwd: process.cwd() });
        if (cfg.dumpYamlFile === '-') {
          process.stdout.write(yamlText);
        } else {
          fs.mkdirSync(path.dirname(cfg.dumpYamlFile), { recursive: true });
          fs.writeFileSync(cfg.dumpYamlFile, yamlText, 'utf8');
          const relOut = path.relative(process.cwd(), cfg.dumpYamlFile) || cfg.dumpYamlFile;
          process.stdout.write(
            `✓ Wrote UltraTerminal YAML config -> ${cfg.dumpYamlFile}\n` +
              `  Run it   : node ./bin/baffle.js forge ut-bench --config ${relOut}\n` +
              `  Override : node ./bin/baffle.js forge ut-bench --config ${relOut} --tag <new-tag> [any CLI flags...]\n`,
          );
        }
        return 0;
      }
      if (cfg.exportManifestsOnly) {
        const sum = ensureUtManifestsExported(cfg.outDir);
        process.stdout.write(JSON.stringify(sum, null, 2) + '\n');
        return 0;
      }
      if (cfg.dryRun) {
        process.stdout.write(JSON.stringify(cfg, null, 2) + '\n');
        return 0;
      }

      const ctl = new UtBenchController(cfg);
      const useUtTui = shouldUseModalTui({ json: cfg.json, noTui: cfg.noTui });

      let utMonSrv = null;
      if (cfg.port > 0 && !cfg.selfTest) {
        const { startMonitorServer } = await import('../src/server/monitor_server.js');
        utMonSrv = await startMonitorServer({
          host: cfg.host || '127.0.0.1',
          port: cfg.port,
          home: resolveBaffleHome(),
        });
        process.stderr.write(
          `[ut-bench] 📡 Live Modal Telemetry GUI -> ${utMonSrv.monitorAuthUrl || utMonSrv.monitorUrl}\n`,
        );
      }

      try {
      if (cfg.selfTest) {
        const lim = cfg.limit > 0 ? cfg.limit : 5;
        let rep;
        if (useUtTui) {
          rep = await withModalFlowTui(
            {
              mode: 'ut',
              utSelfTest: true,
              utTotal: lim,
              title: 'Baffle Forge × UltraTerminal Harbor Self-Test (UT-PC-3)',
              subtitle: `${lim} task(s) · $0 GPU · block_network=True`,
              gpu: 'cpu-sandbox',
              phase: 'initializing Modal Harbor sandbox pool…',
            },
            async (store) => {
              ctl.on('log', (l) => store.pushLog(l));
              ctl.on('ut-event', (ev) => {
                if (ev.event === 'app_ready') {
                  store.patch({ appId: ev.appId });
                } else if (ev.event === 'phase') {
                  store.patch({ phase: ev.phase });
                } else if (ev.event === 'task_start') {
                  store.patch({
                    utTotal: ev.total,
                    phase: `[${ev.index}/${ev.total}] calibrating ${ev.taskId}`,
                    utActive: {
                      index: ev.index,
                      total: ev.total,
                      taskId: ev.taskId,
                      stratum: ev.stratum,
                      step: ev.step,
                    },
                  });
                } else if (ev.event === 'task_step') {
                  store.patch((prev) => ({
                    utActive: prev.utActive ? { ...prev.utActive, step: ev.step } : null,
                  }));
                } else if (ev.event === 'task_done') {
                  store.patch((prev) => ({
                    utDone: ev.index,
                    utActive: null,
                    utRows: [...prev.utRows, ev.row],
                  }));
                }
              });
              const outRep = await ctl.runHarborSelfTest();
              store.patch({ status: outRep.ok ? 'done' : 'error', phase: outRep.ok ? 'all Harbor gates passed' : 'Harbor gate failure' });
              return outRep;
            },
            {
              onAbort: () => {
                ctl.abort();
                reapAllTrackedModalResourcesSync();
              },
            },
          );
        } else {
          const stSig = () => {
            ctl.abort();
            reapAllTrackedModalResourcesSync();
            process.exit(130);
          };
          process.once('SIGINT', stSig);
          process.once('SIGTERM', stSig);
          ctl.on('log', (l) => process.stderr.write(`  [harbor] ${l}\n`));
          ctl.on('ut-event', (ev) => {
            if (ev.event === 'phase') process.stderr.write(`[ut-pc-3] ${ev.phase}\n`);
            else if (ev.event === 'task_start') process.stderr.write(`[ut-pc-3] [${ev.index}/${ev.total}] ${ev.taskId} (${ev.stratum}) — ${ev.step}\n`);
            else if (ev.event === 'task_step') process.stderr.write(`  ↳ ${ev.taskId}: ${ev.step}\n`);
            else if (ev.event === 'task_done') {
              const r = ev.row;
              process.stderr.write(
                `  [${r.ok ? '✓ PASS' : '✗ FAIL'}] ${r.task_id} airgap=${r.airgap_ok} noleak=${r.zero_leak_ok} noop=${r.noop_reward} oracle=${r.oracle_reward} (${r.elapsedSec}s)\n`,
              );
            }
          });
          try {
            rep = await ctl.runHarborSelfTest();
          } finally {
            process.off('SIGINT', stSig);
            process.off('SIGTERM', stSig);
          }
        }

        if (cfg.json) process.stdout.write(JSON.stringify(rep, null, 2) + '\n');
        else process.stdout.write(formatUtSelfTestReport(rep));
        return rep.ok ? 0 : 1;
      }

      if (useUtTui) {
        const summaries = await withModalFlowTui(
          {
            mode: 'ut',
            utSelfTest: false,
            targetTotal: cfg.targets.length,
            targetIndex: 1,
            title: `Baffle Forge × UltraTerminal [${cfg.suite}${cfg.tag ? ` · ${cfg.tag}` : ''}]`,
            subtitle: `${cfg.targets.length} model(s) · c=${cfg.concurrency}`,
            gpu: cfg.targets[0]?.gpu || '',
            model: cfg.targets[0]?.model || '',
            phase: 'starting Harbor sandbox bridge…',
          },
          async (store) => {
            ctl.on('log', (l) => store.pushLog(l));
            ctl.on('target-start', (ev) => {
              store.patch({
                targetIndex: ev.index,
                targetTotal: ev.total,
                model: ev.model,
                gpu: ev.gpu,
                lora: ev.lora || '',
                utDone: ev.cachedRows?.length || 0,
                utTotal: ev.totalTasks || 0,
                utActive: null,
                utRows: ev.cachedRows || [],
                phase: `spawning ${ev.model.split('/').pop()} on ${String(ev.gpu || '').toUpperCase()}…`,
              });
            });
            ctl.on('target-done', (sum) => {
              store.patch((prev) => ({
                utActive: null,
                utModelSummaries: [...prev.utModelSummaries, sum],
              }));
            });
            ctl.on('task-start', (ev) => {
              store.patch({
                model: ev.model,
                utTotal: ev.total,
                phase: `evaluating ${ev.model.split('/').pop()} on UltraTerminal`,
                utActive: { index: ev.index, total: ev.total, taskId: ev.taskId, step: 'running bf_ops + CoW tx + air-gapped shell' },
              });
            });
            ctl.on('task-done', (r) => {
              store.patch((prev) => ({
                utDone: prev.utDone + 1,
                utActive: null,
                utRows: [...prev.utRows, r],
              }));
            });
            const out = await ctl.run();
            store.patch({ status: 'done', phase: 'UltraTerminal sweep complete' });
            return out;
          },
          {
            onAbort: () => {
              ctl.abort();
              reapAllTrackedModalResourcesSync();
            },
          },
        );
        process.stdout.write(formatUtLeaderboard(summaries));
        return 0;
      }

      const utSig = () => {
        ctl.abort();
        reapAllTrackedModalResourcesSync();
        process.exit(130);
      };
      process.once('SIGINT', utSig);
      process.once('SIGTERM', utSig);
      ctl.on('log', (l) => process.stderr.write(`${l}\n`));
      ctl.on('task-done', (r) => {
        const badge = r.status === 'void' ? 'VOID' : r.passed ? '✓ PASS' : '✗ FAIL';
        process.stderr.write(
          `  [${badge}] ${r.taskId} (${r.stratum}) r=${r.reward} turns=${r.turns} outTok=${r.outTokens}${r.usedTx ? ' [tx]' : ''}\n`,
        );
      });
      try {
        const summaries = await ctl.run();
        if (cfg.json) process.stdout.write(JSON.stringify(summaries, null, 2) + '\n');
        else process.stdout.write(formatUtLeaderboard(summaries));
        return 0;
      } finally {
        process.off('SIGINT', utSig);
        process.off('SIGTERM', utSig);
      }
      } finally {
        await utMonSrv?.close().catch(() => {});
      }
    }
    if (sub === 'speculator' || sub === 'completion-spec') {
      const { harvestCompletionSpeculatorDataset } = await import('../src/forge/index.js');
      const home = resolveBaffleHome();
      const tail = rawArgv.slice(2);
      if (tail.includes('-h') || tail.includes('--help')) {
        process.stdout.write(
          `Usage: baffle forge speculator [--out-dir <dir>] [--max-sessions <n>] [--dry-run] [--json]\n\n` +
            `Mines ~/.baffle, ~/.davai, ~/.davag, ~/.blenderbot sessions + live auto-continue scenarios + UltraTerminal\n` +
            `trajectories to train the 6-slot DFlash-style Discrete-Diffusion CompletionSpeculator (Solution A) and\n` +
            `export contrastive premature-stop continuation pairs (dpo_continuation_onpolicy.jsonl).\n`,
        );
        return 0;
      }
      let outDir = path.join(home, 'forge_data');
      let maxSessions = 500;
      let dryRun = false;
      let asJson = false;
      for (let i = 0; i < tail.length; i++) {
        const a = tail[i];
        if ((a === '--out-dir' || a === '-o') && tail[i + 1]) outDir = path.resolve(tail[++i]);
        else if (a === '--max-sessions' && tail[i + 1]) maxSessions = Math.max(1, Number(tail[++i]) || 500);
        else if (a === '--dry-run' || a === '-n') dryRun = true;
        else if (a === '--json') asJson = true;
      }
      const rep = harvestCompletionSpeculatorDataset({
        baffleHome: home,
        baffleRepoRoot: process.cwd(),
        outDir,
        maxSessions,
        trainWeights: true,
        writeFiles: !dryRun,
      });
      const { weights: _w, ...summary } = rep;
      if (asJson) {
        process.stdout.write(JSON.stringify(summary, null, 2) + '\n');
      } else {
        process.stdout.write(
          `✓ Baffle 6-Slot Discrete-Diffusion CompletionSpeculator (${dryRun ? 'DRY RUN' : 'TRAINED'})\n` +
            `  Sessions scanned      : ${rep.scannedSessions} across ${rep.rootsScanned.length} root(s)\n` +
            `  Supervision rows      : ${rep.totalSpecRows} (CONTINUE=${rep.continueCount}, DONE=${rep.doneCount})\n` +
            `  Premature-stop signals: ${rep.operatorPushbacksFound} operator pushback(s) · ${rep.dirtyPrematureStopsFound} unverified-edit/error stops\n` +
            `  Contrastive DPO pairs : ${rep.dpoContinuationPairs}\n` +
            `  Denoiser eval metrics : acc=${((rep.metrics?.accuracy || 0) * 100).toFixed(1)}% · F1(continue)=${((rep.metrics?.f1Continue || 0) * 100).toFixed(1)}%\n` +
            (rep.writtenFiles
              ? `  Weights saved         : ${rep.writtenFiles.weightsPath}\n` +
                `  Dataset saved         : ${rep.writtenFiles.datasetPath}\n` +
                (rep.dpoContinuationPairs > 0 ? `  Continuation DPO      : ${rep.writtenFiles.dpoPath}\n` : '')
              : ''),
        );
      }
      return 0;
    }
    process.stderr.write(
      'Usage: baffle forge <profiles | template | pathclear | dflash | speculator | bench | ut-bench | harvest | dataset [outDir] | ds1214-sft | validate [files...] | distill | rollout | cache | inspect | train | resume | merge | push | quantize | eval [A0|A1] | jobs | diag>\n',
    );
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
      const tag = s.name ? `[${s.tabTitle || `baffle-${s.name}`}] ` : '';
      process.stdout.write(
        `${s.id}  ${s.startedAt}  ${s.provider}/${s.model}  obf=${s.obfuscate}(${s.symbolCount ?? 0} @sym)  ${tag}${s.cwd}\n`,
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

    const { createBaffleSession } = await import('../src/session/bootstrap.js');
    const pocketSession = await createBaffleSession({
      cwd: args.cwd,
      overrides: args.overrides,
      name: args.name || 'pocket',
    });
    if (args.modalGpu) {
      const effPocketGpu = args.modalGpu === 'auto' ? undefined : args.modalGpu;
      process.stdout.write(
        `\n  [baffle --pocket] Spawning E2EE Modal ${(effPocketGpu || pocketSession.modalManager.gpuConfig.gpu).toUpperCase()} worker for iPhone Walking Journal…\n`,
      );
      await pocketSession.modalManager.spawn({
        gpu: effPocketGpu,
        lora: args.lora || null,
        maxModelLen: args.maxModelLen,
        onLog: (l) => process.stdout.write(`    ${l}\n`),
      });
    }
    const srv = await startPocketServer({
      session: pocketSession,
      smsInbox: pocketSession.smsInbox,
      phoneUnlock: pocketSession.phoneUnlock,
    });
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
    await pocketSession.teardown('pocket-cli-exit');
    return 0;
  }

  const interactive = !args.print && process.stdout.isTTY && process.stdin.isTTY;

  // Start local static Studio & SSE Monitor server whenever `--web` / `--port` is supplied!
  let monitorSrv = null;
  if (args.port !== undefined) {
    const { startMonitorServer } = await import('../src/server/monitor_server.js');
    monitorSrv = await startMonitorServer({
      host: args.host || '127.0.0.1',
      port: args.port,
      webKey: args.webKey,
    });
    if (!interactive) {
      process.stderr.write(
        `\n  [baffle-monitor] Agent Web Workbench listening on ${monitorSrv.agentAuthUrl}` +
          (monitorSrv.webAuthEnabled ? ' [🔒 256-bit ephemeral key active]' : ' [unauthenticated loopback]') +
          `\n\n`,
      );
    }
    if (args.webOpen) {
      const { spawn } = await import('node:child_process');
      const openTarget = monitorSrv.agentAuthUrl;
      if (process.platform === 'win32') {
        spawn('cmd', ['/c', 'start', '', openTarget], { detached: true, stdio: 'ignore', windowsHide: true }).unref();
      } else if (process.platform === 'darwin') {
        spawn('open', [openTarget], { detached: true, stdio: 'ignore' }).unref();
      } else {
        spawn('xdg-open', [openTarget], { detached: true, stdio: 'ignore' }).unref();
      }
    }
  }
  if (!interactive) {
    // If `--port` was passed without `-p <prompt>` in a non-TTY / daemon invocation, keep serving
    // the monitor studio (and optional `--modal` worker!) cleanly until SIGINT/SIGTERM!
    if (!args.input && monitorSrv) {
      const { createBaffleSession } = await import('../src/session/bootstrap.js');
      const daemonSession = await createBaffleSession({
        cwd: args.cwd,
        overrides: args.overrides,
        resume: args.resume,
        name: args.name,
      });
      if (args.lora) daemonSession.modalManager.activeLora = args.lora;
      if (args.maxModelLen) daemonSession.modalManager.configuredMaxModelLen = args.maxModelLen;
      monitorSrv.attachSession(daemonSession);
      if (args.modalGpu) {
        const effMonGpu = args.modalGpu === 'auto' ? undefined : args.modalGpu;
        process.stderr.write(
          `  [baffle-monitor] Spawning E2EE Modal ${(effMonGpu || daemonSession.modalManager.gpuConfig.gpu).toUpperCase()} worker…\n`,
        );
        await daemonSession.modalManager.spawn({
          gpu: effMonGpu,
          lora: args.lora || null,
          maxModelLen: args.maxModelLen,
          onLog: (l) => process.stderr.write(`    ${l}\n`),
        });
      }
      await new Promise((resolve) => {
        process.once('SIGINT', resolve);
        process.once('SIGTERM', resolve);
      });
      await monitorSrv.close();
      await daemonSession.teardown('monitor-stop');
      return 0;
    }
    if (!args.input) {
      await monitorSrv?.close();
      process.stderr.write('Pass a prompt or run interactively in a terminal.\n');
      return 2;
    }
    const { runBaffleHeadless } = await import('../src/headless.js');
    try {
      return await runBaffleHeadless(args.input, {
        json: args.json,
        yes: args.yes,
        cwd: args.cwd,
        overrides: args.overrides,
        resume: args.resume,
        name: args.name,
        modalGpu: args.modalGpu,
        lora: args.lora,
        maxModelLen: args.maxModelLen,
        monitorSrv,
      });
    } finally {
      await monitorSrv?.close();
    }
  }

  const { startBaffleTui } = await import('../src/ui/start.js');
  try {
    return await startBaffleTui({
      input: args.input,
      cwd: args.cwd,
      overrides: args.overrides,
      resume: args.resume,
      name: args.name,
      modalGpu: args.modalGpu,
      lora: args.lora,
      maxModelLen: args.maxModelLen,
      monitorSrv,
      copyWebUrl: Boolean(args.copyWebUrl),
    });
  } finally {
    await monitorSrv?.close();
  }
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