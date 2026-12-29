/**
 * Air-Gapped `UltraTerminal` Multi-Model Open-Source Benchmark Orchestrator (`src/forge/ultraterminal.js`).
 *
 * Implements `nemochonk.md` §4 & §6 (`baffle forge ut-bench`):
 *   - Benchmarks open-weight models (`nemochonk-nano`, `nemochonk-flash`, `deepseek-v4.1-flash-1214`,
 *     `ripple-65b-preview`, `arex-2`, `qwen3.6-35b-a3b`, `inkling-2-mini`, `ergo`, etc.) head-to-head
 *     on `harness-hub/UltraTerminal` (`det75` 75-task deterministic suite or full `dev100`).
 *   - Zero local Docker on the operator's host.
 *   - Strictly ZERO network access for the LLM (`block_network=True` in Modal Harbor Sandboxes, or
 *     `unshare -rn` / `bwrap --unshare-net` on bare-metal Linux `--runner baremetal`).
 *   - Synchronizes a host-side Copy-on-Write workspace mirror (`Sandbox` + `Journal`) with the air-gapped
 *     task container so `bf_ops` (`read`, `write`, `replace`, `list`, `glob`, `grep`, `tx`) run in <15ms
 *     and flush dirty files atomically before every `shell` command and before Phase-2 `/tests/test.sh` grading!
 *   - Supports both `--bad-words` (default) and `--allow-native-tools` (uninhibited policy + graceful
 *     `<｜DSML｜>` / `<tool_call>` / `[TOOL_CALLS]` -> `bf_ops` transpilation) for controlled A/B ablations.
 */
import { spawn, spawnSync } from 'node:child_process';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { buildBaffleSystemPrompt, buildSwaSyntaxAnchor } from '../harness/prompt.js';
import { extractBfOps } from '../harness/parser.js';
import { normalizeBfBatch } from '../harness/planner.js';
import { executeBfBatch, formatBfResults } from '../harness/executor.js';
import { BfIgnore, Sandbox } from '../harness/sandbox.js';
import { Journal } from '../harness/journal.js';
import { compactMessagesInPlace, detectPrematureStall, stripResidualThinkTags } from '../harness/loop.js';
import { evaluateTurnCompletionGate } from '../harness/completion_gate.js';
import { runBoostedTurn } from '../harness/boost.js';
import { defaultGpuForModel, getModelSpec, resolveHfModelId } from '../baffle/model_specs.js';
import { discoverLocalHfToken, ModalEphemeralManager, resolveModalRunner } from '../baffle/modal_ephemeral.js';
import { trackModalAppId, trackModalChildPid, untrackModalAppId, untrackModalChildPid } from '../baffle/modal_reaper.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');
const HARBOR_SCRIPT = path.resolve(REPO_ROOT, 'baffle_modal', 'harbor_runner.py');
const FILTER_SCRIPT = path.resolve(REPO_ROOT, 'scripts', 'filter_ultraterminal.py');

export const UT_GPU_HOURLY_USD = {
  'rtx-pro-6000': 3.39,
  '1xh100': 3.95,
  '1xh200': 4.54,
  '1xb200': 7.49,
  '1xb300': 8.99,
  '2xb200': 14.98,
  '2xb300': 17.98,
  '4xh100': 15.8,
  '4xh200': 18.16,
  '4xb200': 29.96,
  '4xb300': 35.96,
  '8xb200': 59.92,
};

export const UT_BENCH_POOLS = {
  tier1: [
    { model: 'meta-models/Muse-Glimmer-1.5-30B', gpu: '1xb200' },
    { model: 'Qwen/Qwen4-35B-A3B', gpu: '1xb200' },
    { model: 'thinkingmachines/Inkling-2-Mini', gpu: '1xb200' },
    { model: 'BAAI/AREX-2', gpu: '1xb200' },
    { model: 'Qwen/Qwen3.6-35B-A3B', gpu: '1xb200' },
    { model: 'mistralai/NemoChonk-Nano-95B-A7B-Preview', gpu: '1xb200' },
    { model: 'ricursiveAI/Ripple-65B-Preview', gpu: '1xb300' },
  ],
  frontier: [
    { model: 'meta-models/Muse-Glimmer-1.5-30B', gpu: '1xb200' },
    { model: 'Qwen/Qwen4-35B-A3B', gpu: '1xb200' },
    { model: 'mistralai/NemoChonk-Nano-95B-A7B-Preview', gpu: '1xb200' },
    { model: 'mistralai/NemoChonk-Flash-422B-A24B-Preview', gpu: '4xb200' },
    { model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xb200' },
    { model: 'ricursiveAI/Ripple-65B-Preview', gpu: '1xb300' },
    { model: 'Amazon-FMR/Ergo', gpu: '4xb200' },
  ],
  nemochonk: [
    { model: 'mistralai/NemoChonk-Nano-95B-A7B-Preview', gpu: '1xb200' },
    { model: 'mistralai/NemoChonk-Flash-422B-A24B-Preview', gpu: '4xb200' },
  ],
  muse: [
    { model: 'meta-models/Muse-Glimmer-1.5-30B', gpu: '1xb200' },
  ],
  qwen4: [
    { model: 'Qwen/Qwen4-35B-A3B', gpu: '1xb200' },
  ],
};

function resolvePythonBin() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  if (fs.existsSync(venvPy)) return venvPy;
  const runner = resolveModalRunner();
  if (runner.prefixArgs[0] === '-m') return runner.cmd;
  return process.platform === 'win32' ? 'python' : 'python3';
}

export function normalizeUtExperimentTag(raw = '') {
  const s = String(raw || '').trim();
  if (!s) return '';
  return s
    .replace(/[^A-Za-z0-9_.-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64);
}

export function buildUtTaskGrounding({ workdir = '/app', entries = [], extraDirs = [] } = {}) {
  return [
    '# Project Grounding',
    `Working directory: ${workdir}`,
    ...(extraDirs.length ? [`Additional container paths: ${extraDirs.join(', ')}`] : []),
    'Platform: linux (x64)',
    entries.length ? `Entries:\n${entries.map((e) => `  ${e}`).join('\n')}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

function stripYamlInlineComment(raw = '') {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch === '\\' && inDouble) {
      i++;
      continue;
    }
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    else if (ch === '#' && !inSingle && !inDouble && (i === 0 || /\s/.test(raw[i - 1]))) {
      return raw.slice(0, i).trim();
    }
  }
  return raw.trim();
}

function parseYamlScalarValue(raw = '') {
  const s = stripYamlInlineComment(raw);
  if (!s || s === 'null' || s === '~') return null;
  if (s === 'true') return true;
  if (s === 'false') return false;
  if (s === '[]') return [];
  if (s === '{}') return {};
  if (s.startsWith('[') && s.endsWith(']')) {
    const inner = s.slice(1, -1).trim();
    if (!inner) return [];
    return inner.split(',').map((part) => parseYamlScalarValue(part));
  }
  if (s.startsWith('"') && s.endsWith('"') && s.length >= 2) {
    try {
      return JSON.parse(s);
    } catch {
      return s.slice(1, -1);
    }
  }
  if (s.startsWith("'") && s.endsWith("'") && s.length >= 2) {
    return s.slice(1, -1).replace(/''/g, "'");
  }
  if (/^-?\d+(?:\.\d+)?$/.test(s)) return Number(s);
  return s;
}

/**
 * Deterministic zero-dependency YAML parser for `ut-bench` config files.
 * Supports top-level scalars, string lists (`- model@gpu`), object lists (`- model: ...`),
 * inline arrays (`[a, b]`), comments, booleans, numbers, and `null`.
 */
export function parseUtBenchYaml(yamlText = '') {
  const doc = {};
  let currentKey = null;
  let currentKeyIndent = -1;
  let activeListObj = null;
  let activeListIndent = -1;

  for (const rawLine of String(yamlText || '').split(/\r?\n/)) {
    const cleaned = stripYamlInlineComment(rawLine);
    if (!cleaned) continue;
    const indent = rawLine.search(/\S/);

    if (indent <= currentKeyIndent && !cleaned.startsWith('-')) {
      currentKey = null;
      currentKeyIndent = -1;
      activeListObj = null;
      activeListIndent = -1;
    }

    if (cleaned.startsWith('-')) {
      const itemRest = cleaned.slice(1).trim();
      if (!currentKey) continue;
      if (!Array.isArray(doc[currentKey])) doc[currentKey] = [];
      activeListIndent = indent;

      const colonIdx = itemRest.indexOf(':');
      // Detect `- model: nemochonk-nano` object item vs `- nemochonk-nano@1xb200` string item
      const looksLikeKeyVal =
        colonIdx > 0 &&
        /^[A-Za-z_][A-Za-z0-9_-]*$/.test(itemRest.slice(0, colonIdx).trim()) &&
        !itemRest.startsWith('"') &&
        !itemRest.startsWith("'");
      if (looksLikeKeyVal) {
        const k = itemRest.slice(0, colonIdx).trim();
        const vRaw = itemRest.slice(colonIdx + 1).trim();
        activeListObj = { [k]: parseYamlScalarValue(vRaw) };
        doc[currentKey].push(activeListObj);
      } else {
        activeListObj = null;
        if (itemRest) doc[currentKey].push(parseYamlScalarValue(itemRest));
      }
      continue;
    }

    const colonIdx = cleaned.indexOf(':');
    if (colonIdx === -1) continue;
    const key = cleaned.slice(0, colonIdx).trim();
    const rest = cleaned.slice(colonIdx + 1).trim();

    if (activeListObj && indent > activeListIndent) {
      activeListObj[key] = parseYamlScalarValue(rest);
      continue;
    }

    activeListObj = null;
    if (rest === '') {
      currentKey = key;
      currentKeyIndent = indent;
      if (!(key in doc)) doc[key] = [];
    } else {
      currentKey = null;
      currentKeyIndent = -1;
      doc[key] = parseYamlScalarValue(rest);
    }
  }

  return doc;
}

function formatYamlScalar(val) {
  if (val === null || val === undefined) return 'null';
  if (typeof val === 'boolean' || typeof val === 'number') return String(val);
  const s = String(val);
  if (s === '') return '""';
  if (/^[A-Za-z0-9_./:@-]+$/.test(s) && !/^(?:true|false|null|~|\d+(?:\.\d+)?)$/i.test(s)) {
    return s;
  }
  return JSON.stringify(s);
}

/**
 * Render a complete, commented YAML configuration file from a parsed `ut-bench` config object.
 * Every field includes its resolved value (CLI runargs + defaults) and inline documentation.
 */
export function serializeUtBenchConfigYaml(cfg, { cwd = process.cwd() } = {}) {
  const relOrAbs = (p) => {
    if (!p) return '';
    const rel = path.relative(cwd, p);
    if (!rel) return '.';
    return !rel.startsWith('..') && !path.isAbsolute(rel) ? rel.split(path.sep).join('/') : p.split(path.sep).join('/');
  };

  const explicitModels = Boolean(cfg.explicitModels);
  const modelEntries = (cfg.targets || []).map((t) => {
    const spec = `${t.model}@${t.gpu}`;
    return spec;
  });

  const lines = [
    '# ============================================================================',
    '# Baffle Forge × UltraTerminal Benchmark Configuration (`ut-bench`)',
    '# ============================================================================',
    '# Usage:',
    '#   1. Run benchmark from this YAML file:',
    '#        node ./bin/baffle.js forge ut-bench --config ./ut-bench.yaml',
    '#',
    '#   2. Override ANY setting from the command line (CLI runargs ALWAYS take precedence!):',
    '#        node ./bin/baffle.js forge ut-bench --config ./ut-bench.yaml --tag exp-v3 --concurrency 24',
    '#        node ./bin/baffle.js forge ut-bench --config ./ut-bench.yaml -m nemochonk-nano@1xb200 --suite smoke5',
    '#',
    '#   3. Regenerate / snapshot effective CLI args + defaults into a new YAML file:',
    '#        node ./bin/baffle.js forge ut-bench --pool frontier --tag v3 --dump-yaml ./ut-frontier.yaml',
    '# ============================================================================',
    '',
    '# ── 1. Experiment Identity & Benchmark Suite ────────────────────────────────',
    '# Experiment tag isolating run artifacts under `<out_dir>/runs/<suite>_<tag>_<model>/`',
    '# and `<out_dir>/leaderboard_<suite>_<tag>.json` ("" = untagged default namespace).',
    `tag: ${formatYamlScalar(cfg.tag || '')}`,
    '',
    '# Benchmark suite to evaluate:',
    '#   - det75  : 75 deterministic offline tasks (30 SmolDataEnvs + 25 TermGrade + 20 SETA; $0 judge API)',
    '#   - dev100 : Full 100-task held-out panel (det75 + 25 DataWorld-Bench rubric tasks)',
    '#   - smoke5 : 5 stratified smoke tasks for fast end-to-end verification',
    `suite: ${formatYamlScalar(cfg.suite || 'det75')}`,
    '',
    '# Directory storing exported UltraTerminal manifests, per-model run checkpoints, and leaderboards.',
    `out_dir: ${formatYamlScalar(relOrAbs(cfg.outDir))}`,
    '',
    '# Optional custom JSONL manifest path ("" = auto-select `ut_det_75.jsonl` / `ut_dev_panel_100.jsonl` / `ut_smoke_5.jsonl` from `suite`).',
    `manifest: ${formatYamlScalar(cfg.explicitManifest ? relOrAbs(cfg.manifestFile) : '')}`,
    '',
    '# ── 2. Target Open-Weight Models & Hardware Pool ────────────────────────────',
    '# Named model pool used when `models` below is empty (`[]`):',
    '#   - nemochonk : NemoChonk-Nano-95B (1xb200) + NemoChonk-Flash-422B (4xb200)',
    '#   - muse      : Muse-Glimmer-1.5-30B BF16 (1xb200 + DFlash-2 k=15)',
    '#   - qwen4     : Qwen4-35B-A3B BF16 (1xb200 + NVFP4 KV + 3-tok MTP)',
    '#   - tier1     : Muse-Glimmer-1.5-30B, Qwen4-35B-A3B, Inkling-2-Mini, AREX-2, Qwen3.6-35B-A3B, NemoChonk-Nano-95B (1xb200), Ripple-65B-Preview (1xb300)',
    '#   - frontier  : Muse-Glimmer-1.5-30B (1xb200), Qwen4-35B-A3B (1xb200), NemoChonk-Nano-95B (1xb200), NemoChonk-Flash-422B (4xb200), DeepSeek-V4.1-Flash-1214 (4xb200), Ripple-65B-Preview (1xb300), Ergo (4xb200)',
    `pool: ${formatYamlScalar(cfg.pool || 'nemochonk')}`,
    '',
    '# Explicit model list (`<alias_or_hf_repo>@<gpu_preset>`).',
    '# When non-empty, `models` overrides `pool`. CLI `-m / --models` or `--pool` overrides both!',
  ];

  if (explicitModels && modelEntries.length > 0) {
    lines.push('models:');
    for (const m of modelEntries) {
      lines.push(`  - ${formatYamlScalar(m)}`);
    }
  } else {
    lines.push('models: []');
    if (modelEntries.length > 0) {
      lines.push(`# Active targets resolved from pool '${cfg.pool || 'nemochonk'}':`);
      for (const m of modelEntries) {
        lines.push(`#   - ${m}`);
      }
    }
  }

  lines.push(
    '',
    '# Optional LoRA / merged checkpoint name on `baffle-hf-cache` (`null` = model default, `"none"` = force stock base weights).',
    `lora: ${formatYamlScalar(cfg.lora === undefined ? null : cfg.lora)}`,
    '',
    '# ── 3. Baffle Harness, Sampling & Reasoning Controls ────────────────────────',
    '# Concurrent air-gapped Harbor task sandboxes sharing the ephemeral vLLM GPU worker (`1..64`).',
    `concurrency: ${cfg.concurrency}`,
    '',
    '# Maximum `bf_ops` + `tx` + `shell` turns per task (`1..60`; UltraTerminal best practice: `30`).',
    `max_turns: ${cfg.maxTurns}`,
    '',
    '# Per-turn output token ceiling (`2048..65536`; UltraTerminal best practice: >= `24576` to prevent CoT truncation).',
    `max_tokens: ${cfg.maxTokens}`,
    '',
    '# Sampling temperature override (`null` = use calibrated model profile default, e.g. `1.0` on NemoChonk w/ `min_p=0.005`, `0.2` on DS-1214).',
    `temperature: ${formatYamlScalar(cfg.temperature)}`,
    '',
    '# Reasoning effort override (`null` = model default, or `low` | `high` | `max` | `none`).',
    `reasoning_effort: ${formatYamlScalar(cfg.reasoningEffort)}`,
    '',
    '# Agentic execution mode: `solo` (single stream) or `boost` (Multi-Trunk KV-Forest parallel CoW verification).',
    `agentic: ${formatYamlScalar(cfg.agentic || 'solo')}`,
    `boost_trunks: ${cfg.boostTrunks}`,
    `boost_leaves: ${cfg.boostLeaves}`,
    '',
    '# Native tool-call ablation (`false` = mask vendor tool tokens via `bad_words`; `true` = allow & transpile `[TOOL_CALLS]` / `<｜DSML｜>` -> `bf_ops`).',
    `allow_native_tools: ${Boolean(cfg.allowNativeTools)}`,
    '',
    '# ── 4. Sandbox Runner, Checkpointing & Output Formatting ────────────────────',
    '# Task sandbox backend: `modal-sandbox` (0 local Docker, `block_network=True` on Modal CPU) or `baremetal` (Linux `unshare -rn`).',
    `runner: ${formatYamlScalar(cfg.runner || 'modal-sandbox')}`,
    '',
    '# Cap number of tasks evaluated from the suite (`0` = run full suite).',
    `limit: ${cfg.limit || 0}`,
    '',
    '# Ignore cached `results.jsonl` checkpoints and re-evaluate all tasks from scratch (`false` = resume completed non-void tasks).',
    `fresh: ${Boolean(cfg.fresh)}`,
    '',
    '# Run the $0-GPU UT-PC-3 Harbor sandbox calibration self-test (`No-Op=0.0`, `Oracle=1.0`, `AirGap=BLOCK`) instead of LLM benchmarking.',
    `self_test: ${Boolean(cfg.selfTest)}`,
    '',
    '# Disable interactive Ink TUI dashboard (`true` = stream plain line logs to stderr).',
    `plain: ${Boolean(cfg.noTui)}`,
    '',
    '# Optional JSONL output path harvesting verified passing Harbor trajectories (`shell` + `bf_ops` + `tx`) for RFT/SFT.',
    '# Held-out evaluation rows (`pool == "dev_panel_100"` / `usage == "held_out_eval"`) are automatically excluded.',
    `save_sft: ${formatYamlScalar(cfg.saveSftFile ? relOrAbs(cfg.saveSftFile) : '')}`,
    '',
    '# Emit machine-readable JSON leaderboard to stdout on completion.',
    `json: ${Boolean(cfg.json)}`,
    '',
  );

  return lines.join('\n');
}

export const UT_BENCH_HELP_TEXT = `
baffle forge ut-bench — Air-Gapped UltraTerminal Multi-Model Benchmark Suite

USAGE
  baffle forge ut-bench [options]
  baffle forge ut-bench --config ./ut-bench.yaml [cli-overrides...]
  baffle forge ut-bench [options] --dump-yaml ./ut-bench.yaml

CONFIG & EXPERIMENT OPTIONS
  -f, --config, --yaml <file>   load YAML run configuration (any CLI flag overrides YAML values)
      --dump-yaml <file>        write effective runargs + defaults + usage comments to YAML and exit (use "-" for stdout)
  -t, --tag <label>             tag experiment (isolates runs/<suite>_<tag>_<model>/ & leaderboard_<suite>_<tag>.json)
      --suite <name>            det75 (default, $0 judge) | dev100 | smoke5 | rl_prime | val
      --manifest <file>         override JSONL task manifest path
      --save-sft <file>         harvest passing non-held-out Harbor trajectories (shell + bf_ops + tx) to SFT JSONL
  -o, --out-dir <dir>           output directory (default: ./eval_sweep/ultraterminal)

MODEL & HARNESS OPTIONS
  -m, --models <spec,...>       comma-separated <alias_or_repo>[@<gpu>] targets (overrides --pool)
      --pool <name>             nemochonk (default) | tier1 | frontier
      --lora <name>             attach LoRA / merged checkpoint on baffle-hf-cache (--base forces stock weights)
  -c, --concurrency <n>         concurrent Harbor task sandboxes per GPU worker (default: 16)
      --max-turns <n>           turn limit per task (default: 30)
      --max-tokens <n>          per-turn output token cap (default: 24576)
      --temp <float>            override model default sampling temperature
      --effort <level>          override reasoning effort (low | high | max | none)
      --agentic <mode>          solo (default) | boost (or --boost-n <2..128>)
      --allow-native-tools      allow & transpile native [TOOL_CALLS] / <｜DSML｜> tool calls (--bad-words to disable)
      --runner <backend>        modal-sandbox (default, block_network=True) | baremetal
  -n, --limit <n>               evaluate first n tasks (0 = full suite)
      --fresh                   re-run from scratch instead of resuming cached results.jsonl (--resume to keep cache)
      --self-test               run $0-GPU UT-PC-3 Harbor air-gap & No-Op/Oracle calibration gate
      --export-manifests        export UltraTerminal JSONL manifests and exit
      --dry-run                 print resolved JSON config and exit
      --port <port>             serve live Modal Telemetry GUI (/monitor.html, /agent.html, /lab.html)
      --web                     shortcut for --port 45960
      --plain, --no-tui         disable Ink TUI (--tui to force-enable)
      --json                    print JSON summary to stdout
  -h, --help                    show this help
`;

export function parseUtBenchArgs(argv = [], { cwd = process.cwd() } = {}) {
  let configFile = '';
  let dumpYamlFile = '';
  let help = false;

  // Pass 1: discover `--config` / `--yaml` / `-f`, `--dump-yaml`, and `--help`
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') {
      help = true;
    } else if (a === '--config' || a === '--yaml' || a === '-f') {
      configFile = argv[++i] || '';
    } else if (a.startsWith('--config=') || a.startsWith('--yaml=')) {
      configFile = a.slice(a.indexOf('=') + 1);
    } else if (a === '--dump-yaml') {
      dumpYamlFile = argv[++i] || '';
    } else if (a.startsWith('--dump-yaml=')) {
      dumpYamlFile = a.slice(a.indexOf('=') + 1);
    }
  }

  let models = '';
  let yamlTargetObjs = null;
  let pool = '';
  let suite = 'det75'; // 'det75' | 'dev100' | 'smoke5'
  let tag = '';
  let manifestFile = '';
  let outDir = path.resolve(cwd, 'eval_sweep', 'ultraterminal');
  let concurrency = 16;
  let maxTurns = 30;
  let maxTokens = 24576;
  let temperature = null;
  let reasoningEffort = null;
  let agentic = 'solo';
  let boostTrunks = 4;
  let boostLeaves = 4;
  let runner = 'modal-sandbox'; // 'modal-sandbox' | 'baremetal'
  let allowNativeTools = false;
  let lora = undefined;
  let limit = 0;
  let selfTest = false;
  let exportManifestsOnly = false;
  let dryRun = false;
  let json = false;
  let noTui = false;
  let fresh = false;
  let saveSftFile = '';
  let port = 0;
  let host = '127.0.0.1';

  const applyBoostN = (rawBn) => {
    const bn = Math.max(2, Math.min(128, Number(rawBn) || 16));
    agentic = 'boost';
    boostTrunks = bn > 64 ? 8 : Math.min(4, bn);
    boostLeaves = Math.max(1, Math.ceil(bn / boostTrunks));
  };

  // Layer 1: Optional YAML configuration file (overrides built-in defaults; overridden by any CLI flag)
  let resolvedConfigFile = '';
  if (configFile) {
    resolvedConfigFile = path.resolve(cwd, configFile);
    if (!fs.existsSync(resolvedConfigFile)) {
      throw new Error(`UT-Bench YAML config file not found: ${resolvedConfigFile}`);
    }
    const y = parseUtBenchYaml(fs.readFileSync(resolvedConfigFile, 'utf8'));
    const pick = (...keys) => {
      for (const k of keys) {
        if (k in y && y[k] !== undefined) return y[k];
      }
      return undefined;
    };

    const yPool = pick('pool');
    if (typeof yPool === 'string' && yPool.trim()) pool = yPool.trim().toLowerCase();

    const yModels = pick('models', 'targets');
    if (typeof yModels === 'string' && yModels.trim()) {
      models = yModels.trim();
    } else if (Array.isArray(yModels) && yModels.length > 0) {
      if (yModels.every((item) => typeof item === 'string')) {
        models = yModels.map((s) => s.trim()).filter(Boolean).join(',');
      } else {
        yamlTargetObjs = yModels
          .map((item) => {
            if (typeof item === 'string') {
              const [mPart, gPart] = item.split('@');
              return { alias: mPart, model: mPart, gpu: gPart || '', lora: undefined };
            }
            if (item && typeof item === 'object') {
              const mId = String(item.model || item.id || item.alias || '').trim();
              if (!mId) return null;
              return {
                alias: String(item.alias || mId),
                model: mId,
                gpu: item.gpu ? String(item.gpu).trim() : '',
                lora: item.lora !== undefined ? item.lora : undefined,
              };
            }
            return null;
          })
          .filter(Boolean);
      }
    }

    const ySuite = pick('suite');
    if (typeof ySuite === 'string' && ySuite.trim()) suite = ySuite.trim().toLowerCase();

    const yTag = pick('tag', 'experiment', 'exp');
    if (yTag !== undefined && yTag !== null) tag = normalizeUtExperimentTag(String(yTag));

    const yOutDir = pick('out_dir', 'outDir');
    if (typeof yOutDir === 'string' && yOutDir.trim()) outDir = path.resolve(cwd, yOutDir.trim());

    const yManifest = pick('manifest', 'manifest_file', 'manifestFile');
    if (typeof yManifest === 'string' && yManifest.trim()) manifestFile = path.resolve(cwd, yManifest.trim());

    const yConc = pick('concurrency');
    if (yConc !== undefined && yConc !== null && Number.isFinite(Number(yConc))) {
      concurrency = Math.max(1, Math.min(64, Math.trunc(Number(yConc)) || 16));
    }

    const yTurns = pick('max_turns', 'maxTurns');
    if (yTurns !== undefined && yTurns !== null && Number.isFinite(Number(yTurns))) {
      maxTurns = Math.max(1, Math.min(60, Math.trunc(Number(yTurns)) || 30));
    }

    const yToks = pick('max_tokens', 'maxTokens');
    if (yToks !== undefined && yToks !== null && Number.isFinite(Number(yToks))) {
      maxTokens = Math.max(2048, Math.min(65536, Math.trunc(Number(yToks)) || 24576));
    }

    const yTemp = pick('temperature', 'temp');
    if (yTemp === null || yTemp === '') temperature = null;
    else if (yTemp !== undefined && Number.isFinite(Number(yTemp))) temperature = Number(yTemp);

    const yEffort = pick('reasoning_effort', 'reasoningEffort', 'effort');
    if (yEffort === null || yEffort === '') reasoningEffort = null;
    else if (yEffort !== undefined) reasoningEffort = String(yEffort).trim();

    const yAgentic = pick('agentic');
    if (typeof yAgentic === 'string' && yAgentic.trim()) agentic = yAgentic.trim().toLowerCase();

    const yBoostTrunks = pick('boost_trunks', 'boostTrunks');
    if (yBoostTrunks !== undefined && yBoostTrunks !== null && Number.isFinite(Number(yBoostTrunks))) {
      boostTrunks = Math.max(1, Math.min(16, Math.trunc(Number(yBoostTrunks)) || 4));
    }

    const yBoostLeaves = pick('boost_leaves', 'boostLeaves');
    if (yBoostLeaves !== undefined && yBoostLeaves !== null && Number.isFinite(Number(yBoostLeaves))) {
      boostLeaves = Math.max(1, Math.min(32, Math.trunc(Number(yBoostLeaves)) || 4));
    }

    const yBoostN = pick('boost_n', 'boostN');
    if (yBoostN !== undefined && yBoostN !== null && Number.isFinite(Number(yBoostN))) {
      applyBoostN(yBoostN);
    }

    const yRunner = pick('runner');
    if (typeof yRunner === 'string' && yRunner.trim()) runner = yRunner.trim().toLowerCase();

    const yAllowNative = pick('allow_native_tools', 'allowNativeTools', 'allow_dsml');
    if (typeof yAllowNative === 'boolean') allowNativeTools = yAllowNative;

    const yLora = pick('lora');
    if (yLora === null) lora = undefined;
    else if (yLora !== undefined && String(yLora).trim()) lora = String(yLora).trim();

    const yLimit = pick('limit');
    if (yLimit !== undefined && yLimit !== null && Number.isFinite(Number(yLimit))) {
      limit = Math.max(0, Math.trunc(Number(yLimit)));
    }

    const ySelfTest = pick('self_test', 'selfTest');
    if (typeof ySelfTest === 'boolean') selfTest = ySelfTest;

    const yFresh = pick('fresh');
    if (typeof yFresh === 'boolean') fresh = yFresh;

    const yPlain = pick('plain', 'no_tui', 'noTui');
    if (typeof yPlain === 'boolean') noTui = yPlain;

    const ySaveSft = pick('save_sft', 'saveSft', 'saveSftFile');
    if (typeof ySaveSft === 'string') {
      saveSftFile = ySaveSft.trim() ? path.resolve(cwd, ySaveSft.trim()) : '';
    }

    const yJson = pick('json');
    if (typeof yJson === 'boolean') json = yJson;
  }

  // Layer 2: Command-line runargs (strictly override YAML & defaults!)
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i] ?? '';
    if (a === '-h' || a === '--help') {
      help = true;
    } else if (a === '--config' || a === '--yaml' || a === '-f' || a === '--dump-yaml') {
      i++; // consumed in Pass 1
    } else if (a.startsWith('--config=') || a.startsWith('--yaml=') || a.startsWith('--dump-yaml=')) {
      /* consumed in Pass 1 */
    } else if (a === '--models' || a === '-m') {
      models = next();
      yamlTargetObjs = null;
    } else if (a === '--pool') {
      pool = next().toLowerCase();
      // Explicit CLI `--pool` overrides `models` loaded from a YAML file unless CLI `-m` is also passed
      models = '';
      yamlTargetObjs = null;
    } else if (a === '--suite') {
      suite = next().toLowerCase();
    } else if (a === '--tag' || a === '-t' || a === '--exp' || a === '--experiment') {
      tag = normalizeUtExperimentTag(next());
    } else if (a === '--no-tag') {
      tag = '';
    } else if (a === '--manifest') {
      const mVal = next();
      manifestFile = mVal ? path.resolve(cwd, mVal) : '';
    } else if (a === '--save-sft' || a === '--export-sft') {
      const sVal = next();
      saveSftFile = sVal ? path.resolve(cwd, sVal) : '';
    } else if (a === '--out-dir' || a === '-o') {
      outDir = path.resolve(cwd, next());
    } else if (a === '--concurrency' || a === '-c') {
      concurrency = Math.max(1, Math.min(64, Number(next()) || 16));
    } else if (a === '--max-turns') {
      maxTurns = Math.max(1, Math.min(60, Number(next()) || 30));
    } else if (a === '--max-tokens') {
      maxTokens = Math.max(2048, Math.min(65536, Number(next()) || 24576));
    } else if (a === '--temp' || a === '--temperature') {
      const rawT = next();
      temperature = rawT === '' || rawT === 'null' || rawT === 'default' ? null : Number(rawT);
    } else if (a === '--effort' || a === '--reasoning-effort') {
      const rawE = next();
      reasoningEffort = rawE === '' || rawE === 'null' || rawE === 'default' ? null : rawE;
    } else if (a === '--agentic') {
      agentic = next().toLowerCase() || 'solo';
    } else if (a === '--boost-trunks') {
      boostTrunks = Math.max(1, Math.min(16, Number(next()) || 4));
    } else if (a === '--boost-leaves') {
      boostLeaves = Math.max(1, Math.min(32, Number(next()) || 4));
    } else if (a === '--boost-n') {
      applyBoostN(next());
    } else if (a === '--runner') {
      runner = next().toLowerCase() || 'modal-sandbox';
    } else if (a === '--allow-native-tools' || a === '--allow-dsml') {
      allowNativeTools = true;
    } else if (a === '--no-allow-native-tools' || a === '--bad-words') {
      allowNativeTools = false;
    } else if (a === '--lora') {
      lora = next();
    } else if (a === '--base') {
      lora = 'none';
    } else if (a === '--limit' || a === '-n') {
      const rawLim = Number(next());
      limit = Number.isFinite(rawLim) && rawLim >= 0 ? Math.trunc(rawLim) : 0;
    } else if (a === '--self-test') {
      selfTest = true;
    } else if (a === '--no-self-test') {
      selfTest = false;
    } else if (a === '--export-manifests') {
      exportManifestsOnly = true;
    } else if (a === '--dry-run') {
      dryRun = true;
    } else if (a === '--json') {
      json = true;
    } else if (a === '--no-json') {
      json = false;
    } else if (a === '--plain' || a === '--no-tui') {
      noTui = true;
    } else if (a === '--tui') {
      noTui = false;
    } else if (a === '--port') {
      const p = Number(next());
      if (!Number.isInteger(p) || p < 0 || p > 65535) {
        throw new Error(`Invalid --port '${p}' (expected 0..65535)`);
      }
      port = p;
    } else if (a === '--web') {
      port = port || 45960;
    } else if (a === '--host') {
      host = next() || '127.0.0.1';
    } else if (a === '--fresh') {
      fresh = true;
    } else if (a === '--no-fresh' || a === '--resume') {
      fresh = false;
    }
  }

  if (!['det75', 'dev100', 'smoke5', 'rl_prime', 'val'].includes(suite)) {
    throw new Error(`Invalid --suite '${suite}' (expected det75 | dev100 | smoke5 | rl_prime | val)`);
  }
  if (!['modal-sandbox', 'baremetal'].includes(runner)) {
    throw new Error(`Invalid --runner '${runner}' (expected modal-sandbox | baremetal)`);
  }

  const effPool = pool || 'nemochonk';
  let targets = [];
  let explicitModels = false;
  if (yamlTargetObjs && yamlTargetObjs.length > 0) {
    explicitModels = true;
    targets = yamlTargetObjs.map((t) => {
      const resolved = resolveHfModelId(t.model);
      return {
        alias: t.alias || resolved.split('/').pop(),
        model: resolved,
        gpu: t.gpu || defaultGpuForModel(resolved),
        lora: lora !== undefined ? lora : t.lora !== undefined ? t.lora : null,
      };
    });
  } else if (models) {
    explicitModels = true;
    targets = models
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((entry) => {
        const [mPart, gPart] = entry.split('@');
        const resolved = resolveHfModelId(mPart);
        return {
          alias: mPart,
          model: resolved,
          gpu: gPart || defaultGpuForModel(resolved),
          lora: lora !== undefined ? lora : null,
        };
      });
  } else {
    const chosenPool = UT_BENCH_POOLS[effPool];
    if (!chosenPool) {
      throw new Error(`Unknown --pool '${effPool}'. Known: ${Object.keys(UT_BENCH_POOLS).join(', ')}`);
    }
    targets = chosenPool.map((t) => ({
      alias: t.model.split('/').pop(),
      model: resolveHfModelId(t.model),
      gpu: t.gpu,
      lora: lora !== undefined ? lora : null,
    }));
  }

  const defaultManifestName =
    suite === 'dev100'
      ? 'ut_dev_panel_100.jsonl'
      : suite === 'smoke5'
        ? 'ut_smoke_5.jsonl'
        : suite === 'rl_prime'
          ? 'ut_train_rl_prime.jsonl'
          : suite === 'val'
            ? 'ut_val_manifest.jsonl'
            : 'ut_det_75.jsonl';
  const explicitManifest = Boolean(manifestFile);
  const resolvedManifest = manifestFile || path.join(outDir, defaultManifestName);
  const resolvedDumpYaml =
    dumpYamlFile === '-' ? '-' : dumpYamlFile ? path.resolve(cwd, dumpYamlFile) : '';

  return {
    targets,
    pool: effPool,
    explicitModels,
    lora,
    suite,
    tag,
    manifestFile: resolvedManifest,
    explicitManifest,
    outDir,
    concurrency,
    maxTurns,
    maxTokens,
    temperature,
    reasoningEffort,
    agentic,
    boostTrunks,
    boostLeaves,
    runner,
    allowNativeTools,
    limit,
    selfTest,
    exportManifestsOnly,
    dryRun,
    json,
    noTui,
    fresh,
    saveSftFile,
    port,
    host,
    configFile: resolvedConfigFile,
    dumpYamlFile: resolvedDumpYaml,
    help,
  };
}

export function ensureUtManifestsExported(outDir) {
  const detPath = path.join(outDir, 'ut_det_75.jsonl');
  const devPath = path.join(outDir, 'ut_dev_panel_100.jsonl');
  const smokePath = path.join(outDir, 'ut_smoke_5.jsonl');
  const rlPrimePath = path.join(outDir, 'ut_train_rl_prime.jsonl');
  if (fs.existsSync(detPath) && fs.existsSync(devPath) && fs.existsSync(smokePath) && fs.existsSync(rlPrimePath)) {
    const summaryPath = path.join(outDir, 'manifest_summary.json');
    return fs.existsSync(summaryPath) ? JSON.parse(fs.readFileSync(summaryPath, 'utf8')) : { cached: true };
  }
  const pyBin = resolvePythonBin();
  const hfToken = discoverLocalHfToken();
  const res = spawnSync(pyBin, [FILTER_SCRIPT, '--out-dir', outDir], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    windowsHide: true,
    env: { ...process.env, ...(hfToken ? { HF_TOKEN: hfToken } : {}) },
  });
  if (res.status !== 0) {
    throw new Error(`filter_ultraterminal.py failed (exit ${res.status}): ${res.stderr || res.stdout}`);
  }
  return JSON.parse(res.stdout.trim());
}

/**
 * Persistent NDJSON RPC client to `python -u -m baffle_modal.harbor_runner --rpc`.
 */
export class HarborRpcBridge {
  constructor({ onLog = () => {} } = {}) {
    this.onLog = onLog;
    this.proc = null;
    this.appId = null;
    this.nextId = 1;
    this.pending = new Map();
  }

  async start() {
    if (this.proc) return;
    const pyBin = resolvePythonBin();
    const hfToken = discoverLocalHfToken();
    const child = spawn(pyBin, ['-u', HARBOR_SCRIPT, '--rpc'], {
      cwd: REPO_ROOT,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
      env: {
        ...process.env,
        PYTHONUTF8: '1',
        ...(hfToken ? { BAFFLE_HF_TOKEN: hfToken, HF_TOKEN: hfToken } : {}),
      },
    });
    this.proc = child;
    if (child.pid) trackModalChildPid(child.pid);

    let buf = '';
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      buf += chunk;
      let nl;
      while ((nl = buf.indexOf('\n')) !== -1) {
        const ln = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!ln) continue;
        try {
          const msg = JSON.parse(ln);
          if (msg.id === '__init__' && msg.appId) {
            this.appId = msg.appId;
            trackModalAppId(msg.appId);
            this.onLog(`[harbor] Modal Sandbox pool active (${msg.appId})`);
            continue;
          }
          const waiter = this.pending.get(msg.id);
          if (waiter) {
            this.pending.delete(msg.id);
            if (msg.ok === false) waiter.reject(new Error(msg.error || 'Harbor RPC error'));
            else waiter.resolve(msg);
          }
        } catch {
          this.onLog(`[harbor] ${ln}`);
        }
      }
    });

    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk) => {
      for (const l of chunk.split(/\r?\n/).filter(Boolean)) {
        const appMatch = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(l);
        if (appMatch && !this.appId) {
          this.appId = appMatch[1];
          trackModalAppId(this.appId);
        }
        this.onLog(`[harbor] ${l}`);
      }
    });

    child.on('close', (code) => {
      if (child.pid) untrackModalChildPid(child.pid);
      if (this.appId) untrackModalAppId(this.appId);
      for (const [, w] of this.pending) {
        w.reject(new Error(`Harbor RPC daemon exited (code ${code})`));
      }
      this.pending.clear();
      this.proc = null;
    });
  }

  request(op, payload = {}) {
    if (!this.proc) throw new Error('HarborRpcBridge not started');
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.proc.stdin.write(JSON.stringify({ id, op, ...payload }) + '\n');
    });
  }

  async close() {
    if (!this.proc) return;
    try {
      await Promise.race([
        this.request('shutdown'),
        new Promise((r) => setTimeout(r, 4000)),
      ]);
    } catch {
      /* ignore */
    }
    if (this.proc) {
      try {
        this.proc.kill('SIGTERM');
      } catch {
        /* ignore */
      }
      this.proc = null;
    }
  }
}

function snapshotMirrorTree(rootDir) {
  const map = new Map();
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      if (ent.name === '.git') continue;
      const abs = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(abs);
      else if (ent.isFile()) {
        const rel = path.relative(rootDir, abs).split(path.sep).join('/');
        map.set(rel, fs.readFileSync(abs));
      }
    }
  };
  if (fs.existsSync(rootDir)) walk(rootDir);
  return map;
}

function diffMirrorTrees(beforeMap, afterMap) {
  const writesB64 = {};
  const deletes = [];
  for (const [rel, buf] of afterMap.entries()) {
    const prev = beforeMap.get(rel);
    if (!prev || !prev.equals(buf)) {
      writesB64[rel] = buf.toString('base64');
    }
  }
  for (const rel of beforeMap.keys()) {
    if (!afterMap.has(rel)) deletes.push(rel);
  }
  return { writesB64, deletes, changed: Object.keys(writesB64).length > 0 || deletes.length > 0 };
}

/**
 * Run a single UltraTerminal task through Baffle's `bf_ops` + Copy-on-Write `tx` + air-gapped `shell` loop.
 */
function materializeB64Tree(rootDir, filesB64 = {}, { wipeMissing = false } = {}) {
  const incomingKeys = new Set();
  for (const [rel, b64] of Object.entries(filesB64 || {})) {
    const clean = String(rel || '').replace(/^\/+/, '');
    if (!clean || clean.split('/').includes('..')) continue;
    incomingKeys.add(clean);
    const dst = path.join(rootDir, ...clean.split('/'));
    const nextBuf = Buffer.from(b64, 'base64');
    if (fs.existsSync(dst) && fs.statSync(dst).isFile()) {
      const curBuf = fs.readFileSync(dst);
      if (curBuf.equals(nextBuf)) continue;
    }
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.writeFileSync(dst, nextBuf);
  }
  if (wipeMissing && fs.existsSync(rootDir)) {
    const curMap = snapshotMirrorTree(rootDir);
    for (const rel of curMap.keys()) {
      if (!incomingKeys.has(rel)) {
        fs.rmSync(path.join(rootDir, ...rel.split('/')), { force: true });
      }
    }
  }
}

function createAsyncSlotSemaphore(maxConcurrent = 1) {
  const cap = Math.max(1, Math.trunc(Number(maxConcurrent) || 1));
  let active = 0;
  const waiters = [];
  return {
    async acquire() {
      if (active < cap) {
        active++;
        return;
      }
      await new Promise((resolve) => waiters.push(resolve));
    },
    release() {
      const next = waiters.shift();
      if (next) next();
      else active = Math.max(0, active - 1);
    },
  };
}

export async function evaluateSingleUtTask({
  row,
  adapter,
  workspaceBackend, // { startTask, syncFiles, execShell, gradeAndClose, closeTask }
  maxTurns = 30,
  maxTokens = 24576,
  temperature = null,
  reasoningEffort = null,
  agentic = 'solo',
  boostTrunks = 4,
  boostLeaves = 4,
  boostWaveSemaphore = null,
  allowNativeTools = false,
  includeTrajectory = false,
  tag = '',
  signal = null,
}) {
  const tid = row.task_id;
  const sessionId = `ut-${tid}-${Math.random().toString(36).slice(2, 8)}`;
  const localMirrorDir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ut-mirror-'));
  const localExtraRootDir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ut-extraroot-'));
  const localJournalDir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ut-journal-'));
  const tTask0 = performance.now();

  let turns = 0;
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let totalThinkChars = 0;
  let usedTx = false;
  let nativeTranspiledTurns = 0;
  let started = false;

  try {
    const init = await workspaceBackend.startTask(sessionId, row);
    started = true;
    const workdir = init.workdir || '/app';
    materializeB64Tree(localMirrorDir, init.workspace_files_b64 || {});
    materializeB64Tree(localExtraRootDir, init.extra_root_files_b64 || {});

    for (const wdDir of Array.isArray(init.workspace_dirs) ? init.workspace_dirs : []) {
      const clean = String(wdDir || '').replace(/^\/+/, '');
      if (clean && !clean.split('/').includes('..')) {
        fs.mkdirSync(path.join(localMirrorDir, ...clean.split('/')), { recursive: true });
      }
    }

    const extraDirs = Array.isArray(init.extra_dirs) ? init.extra_dirs : [];
    for (const d of extraDirs) {
      const clean = String(d || '').replace(/^\/+/, '');
      if (clean && !clean.split('/').includes('..')) {
        fs.mkdirSync(path.join(localExtraRootDir, ...clean.split('/')), { recursive: true });
      }
    }

    let syncedSnapshot = snapshotMirrorTree(localMirrorDir);
    let syncedExtraSnapshot = snapshotMirrorTree(localExtraRootDir);
    const flushDirtyMirrorToSandbox = async () => {
      const cur = snapshotMirrorTree(localMirrorDir);
      const curExtra = snapshotMirrorTree(localExtraRootDir);
      const delta = diffMirrorTrees(syncedSnapshot, cur);
      const extraDelta = diffMirrorTrees(syncedExtraSnapshot, curExtra);
      if (delta.changed || extraDelta.changed) {
        await workspaceBackend.syncFiles(
          sessionId,
          delta.writesB64,
          delta.deletes,
          extraDelta.writesB64,
          extraDelta.deletes,
        );
        syncedSnapshot = cur;
        syncedExtraSnapshot = curExtra;
      }
    };

    const topEntries = fs
      .readdirSync(localMirrorDir, { withFileTypes: true })
      .slice(0, 40)
      .map((e) => (e.isDirectory() ? `${e.name}/` : e.name));

    const grounding = buildUtTaskGrounding({
      workdir,
      entries: topEntries,
      extraDirs,
    });

    const systemPrompt = buildBaffleSystemPrompt({
      grounding,
      codeMode: true,
      agenticMode: agentic,
    });

    // Map both `<workdir>` (e.g. `/workdir` or `/app`) AND `/` (for `/home/user/input`, `/data`, `/etc`, etc.)
    // into the host `Sandbox` so `read`, `write`, `replace`, `list`, `glob`, `grep`, and V8 CoW `tx` resolve
    // container-absolute POSIX paths cleanly on Windows/macOS/Linux without escaping `os.tmpdir()`!
    const virtualPosixRoots = [
      [workdir, localMirrorDir],
      ['/', localExtraRootDir],
    ];

    const instruction = String(init.meta?.instruction || row.instruction || '').trim();
    const messages = [{ role: 'user', content: [{ type: 'text', text: instruction }] }];
    const containerIgnore = new BfIgnore({ root: localMirrorDir, patterns: ['.git'], useDefaults: false });
    const sandbox = new Sandbox({ cwd: localMirrorDir, virtualPosixRoots, ignore: containerIgnore });
    const journal = new Journal({ dir: localJournalDir });
    const swaAnchor = buildSwaSyntaxAnchor({ codeMode: true, dialect: 'bf_ops' });
    const txState = {};

    let repairs = 0;
    let nudges = 0;
    let emptyThinkingRetries = 0;
    let forceDisableThinkingNext = false;
    let executedAnyOps = false;
    let dirtySinceVerify = false;
    let cowBeams = [];
    for (let step = 0; step < maxTurns; step++) {
      if (signal?.aborted) throw new Error('aborted');
      turns++;

      // Auto-compact older `bf_results` observations proportionally to the active serving context window
      // (e.g. `262,144` tok on `1xB200` Muse-Glimmer/Qwen4/NemoChonk -> `640,000` chars vs `360,000` on 64k/128k models)
      const activeCtxToks = Number(adapter?.maxModelLen || 0);
      const compactCharBudget =
        activeCtxToks >= 262144 ? Math.min(720_000, Math.floor(activeCtxToks * 2.5)) : 360_000;
      compactMessagesInPlace(messages, compactCharBudget, { systemChars: systemPrompt.length });

      const disableThinkingThisTurn = forceDisableThinkingNext;
      forceDisableThinkingNext = false;
      const tplKw = {
        enable_ops: true,
        enable_tx: true,
        enable_engineer: false,
        ...(agentic !== 'solo' ? { agentic_mode: agentic } : {}),
        ...(disableThinkingThisTurn ? { enable_thinking: false } : {}),
        ...(allowNativeTools ? { allow_native_tools: true } : {}),
      };

      let rawReply = '';
      let rawThinking = '';

      if (
        agentic === 'boost' &&
        !disableThinkingThisTurn &&
        (typeof adapter.boost === 'function' || typeof adapter.sendBoost === 'function')
      ) {
        let bRes = null;
        for (let attempt = 0; attempt < 2; attempt++) {
          if (boostWaveSemaphore) await boostWaveSemaphore.acquire();
          try {
            bRes = await runBoostedTurn({
              adapter,
              model: adapter?.model || '',
              system: systemPrompt,
              messages,
              cowBeams,
              maxTokens,
              baseTemperature: temperature,
              baseReasoningEffort: reasoningEffort,
              verifyCtx: {
                sandbox,
                txState,
                codeMode: true,
                priorMessages: messages,
                platform: 'linux',
                strictPayloads: true,
                requireOps: !executedAnyOps,
                preferActionOverProse: !executedAnyOps || dirtySinceVerify,
              },
              maxTrunks: boostTrunks,
              leavesPerTrunk: boostLeaves,
              baseChatTemplateKwargs: tplKw,
              signal,
            });
            break;
          } catch (boostErr) {
            if (signal?.aborted || attempt === 1) throw boostErr;
            const msg = String(boostErr?.message || boostErr);
            if (!/terminated|socket|ECONNRESET|UND_ERR|fetch failed|premature close/i.test(msg)) {
              throw boostErr;
            }
            await new Promise((r) => setTimeout(r, 1500));
          } finally {
            if (boostWaveSemaphore) boostWaveSemaphore.release();
          }
        }
        cowBeams = bRes?.clusterReport?.cowBeams || [];
        rawReply = bRes?.text || bRes?.winner?.text || '';
        rawThinking = bRes?.thinking || bRes?.winner?.thinking || '';
        totalInTokens += bRes?.usage?.in || 0;
        totalOutTokens += bRes?.totalOutTokens || bRes?.usage?.out || 0;
      } else {
        // CRITICAL: Pass `cancelPrior: false` so `c=16..32` concurrent UltraTerminal task workers share
        // the same vLLM continuous batcher without cancelling each other's in-flight HTTP streams!
        for (let attempt = 0; attempt < 2; attempt++) {
          rawReply = '';
          rawThinking = '';
          try {
            for await (const ev of adapter.send({
              system: systemPrompt,
              messages,
              maxTokens,
              ...(typeof temperature === 'number' && Number.isFinite(temperature) ? { temperature } : {}),
              ...(reasoningEffort ? { reasoningEffort } : {}),
              chatTemplateKwargs: tplKw,
              cancelPrior: false,
              signal,
            })) {
              if (ev.t === 'thinking') rawThinking += ev.delta;
              else if (ev.t === 'text') rawReply += ev.delta;
              else if (ev.t === 'usage') {
                totalInTokens += ev.in || 0;
                totalOutTokens += ev.out || 0;
              }
            }
            break;
          } catch (streamErr) {
            if (signal?.aborted || attempt === 1) throw streamErr;
            const msg = String(streamErr?.message || streamErr);
            if (!/terminated|socket|ECONNRESET|UND_ERR|fetch failed|premature close/i.test(msg)) {
              throw streamErr;
            }
            await new Promise((r) => setTimeout(r, 1500));
          }
        }
      }

      const stripped = stripResidualThinkTags(rawReply);
      const cleanText = stripped.cleanText;
      const turnThink = [rawThinking, stripped.extractedThink].filter(Boolean).join('\n');
      totalThinkChars += turnThink.length;

      messages.push({
        role: 'assistant',
        content: [{ type: 'text', text: cleanText.trim() || '(no output)' }],
        ...(turnThink ? { reasoning_content: turnThink } : {}),
      });

      // Mirror `BaffleAgent` (`loop.js`): recover if the model burned a turn purely on thinking with 0 visible text
      if (!cleanText.trim() && turnThink.trim()) {
        if (emptyThinkingRetries++ < 2) {
          forceDisableThinkingNext = true;
          messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text:
                  `[EMPTY_THINKING_TURN] Your previous turn produced internal reasoning (${turnThink.length.toLocaleString()} chars) ` +
                  `with zero visible text. Emit your \`\`\`bf_ops block or visible conclusion directly now.`,
              },
            ],
          });
          continue;
        }
        break;
      }
      emptyThinkingRetries = 0;

      const extracted = extractBfOps(cleanText);
      if (extracted.recovered && extracted.recovered.includes('transpiled')) {
        nativeTranspiledTurns++;
      }

      if (extracted.parseError) {
        if (repairs++ < 2) {
          messages.pop();
          messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text: `[PROTOCOL_ERROR] ${extracted.parseError} Re-emit ONE valid \`\`\`bf_ops block with closed \`--baffle:NAME-- ... --baffle:end--\` payloads.`,
              },
            ],
          });
          continue;
        }
        break;
      }

      // Clean up transient `[EMPTY_THINKING_TURN]`, `[PROTOCOL_ERROR]`, `[STALL_NUDGE]`, or `[AUTO_CONTINUE]` prompts once a clean turn lands
      const isUtTransientNudge = (t) =>
        typeof t === 'string' &&
        (t.startsWith('[EMPTY_THINKING_TURN]') ||
          t.startsWith('[PROTOCOL_ERROR]') ||
          t.startsWith('[STALL_NUDGE]') ||
          t.startsWith('[AUTO_CONTINUE]'));
      if (
        messages.length >= 3 &&
        messages[messages.length - 3]?.role === 'assistant' &&
        messages[messages.length - 3]?.content?.[0]?.text === '(no output)' &&
        messages[messages.length - 2]?.role === 'user' &&
        isUtTransientNudge(messages[messages.length - 2]?.content?.[0]?.text)
      ) {
        messages.splice(messages.length - 3, 2);
      } else if (
        messages.length >= 2 &&
        messages[messages.length - 2]?.role === 'user' &&
        isUtTransientNudge(messages[messages.length - 2]?.content?.[0]?.text)
      ) {
        messages.splice(messages.length - 2, 1);
      }

      if (!extracted.ops || extracted.ops.length === 0) {
        const stallReason = detectPrematureStall(extracted.prose || cleanText, {
          afterObservation: executedAnyOps,
        });
        const utGate = evaluateTurnCompletionGate({
          userGoal: instruction,
          assistantText: extracted.prose || cleanText,
          thinkingText: turnThink,
          stallReason,
          stepTurns: executedAnyOps ? Math.max(1, turns - 1) : 0,
          mutatedFileCount: dirtySinceVerify ? 1 : 0,
          dirtySinceVerify,
          verifiedByShell: executedAnyOps && !dirtySinceVerify,
          autoContinuesUsed: nudges,
          maxAutoContinues: 2,
          requireInitialOps: !executedAnyOps,
        });
        if (utGate.shouldContinue && nudges++ < 2) {
          if (turnThink.length >= 30_000) forceDisableThinkingNext = true;
          messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text: stallReason
                  ? `[STALL_NUDGE] Your turn ended without a \`\`\`bf_ops block (${stallReason}). ` +
                    `Emit ONE valid \`\`\`bf_ops block now to inspect/modify the container workspace, or state your final conclusion only if all required task outputs are already written.`
                  : utGate.repromptText,
              },
            ],
          });
          continue;
        }
        // Agent genuinely converged in prose -> finish Phase 1 and grade!
        break;
      }
      repairs = 0;
      nudges = 0;

      const norm = normalizeBfBatch(extracted.ops);
      if (norm.errors.length > 0) {
        const errBlock = formatBfResults({ status: 'plan-failed', errors: norm.errors, results: [] });
        messages.push({
          role: 'user',
          content: [{ type: 'text', text: `${errBlock}\n${swaAnchor}` }],
        });
        continue;
      }
      executedAnyOps = true;
      if (norm.ops.some((o) => o.op === 'tx')) usedTx = true;

      const preBatchSnap = snapshotMirrorTree(localMirrorDir);
      const preBatchExtraSnap = snapshotMirrorTree(localExtraRootDir);
      let ranShellThisBatch = false;

      const batchRes = await executeBfBatch(norm.ops, {
        sandbox,
        journal,
        sanitizer: null,
        txState,
        cfg: { allowSecretWrite: true, codeMode: true },
        approve: async () => ({ allow: true }), // Auto-approve inside the isolated air-gapped sandbox ONLY!
        shellTimeout: 180_000,
        signal,
        shellExecOverride: async (cmd, { rawCwd, timeoutMs }) => {
          ranShellThisBatch = true;
          // 1. Flush any prior `write` / `replace` / `tx` edits in the same or earlier batch before `shell` runs!
          await flushDirtyMirrorToSandbox();
          const shOut = await workspaceBackend.execShell(sessionId, cmd, {
            cwd: rawCwd || '',
            timeoutSec: Math.ceil(timeoutMs / 1000),
          });
          // 2. Two-way mirror sync: pull files created/modified/deleted by `shell` back into the host Sandbox
          //    so subsequent `read` / `replace` / `tx` ops see live container state!
          if (shOut && shOut.workspace_files_b64) {
            materializeB64Tree(localMirrorDir, shOut.workspace_files_b64, { wipeMissing: true });
            for (const wdDir of Array.isArray(shOut.workspace_dirs) ? shOut.workspace_dirs : []) {
              const clean = String(wdDir || '').replace(/^\/+/, '');
              if (clean && !clean.split('/').includes('..')) {
                fs.mkdirSync(path.join(localMirrorDir, ...clean.split('/')), { recursive: true });
              }
            }
            syncedSnapshot = snapshotMirrorTree(localMirrorDir);
          }
          if (shOut && shOut.extra_root_files_b64) {
            materializeB64Tree(localExtraRootDir, shOut.extra_root_files_b64, { wipeMissing: false });
            syncedExtraSnapshot = snapshotMirrorTree(localExtraRootDir);
          }
          const {
            workspace_files_b64: _w,
            workspace_dirs: _wd,
            extra_root_files_b64: _e,
            ...cleanShellRes
          } = shOut || {};
          return cleanShellRes;
        },
      });

      const postBatchDelta = diffMirrorTrees(preBatchSnap, snapshotMirrorTree(localMirrorDir));
      const postBatchExtraDelta = diffMirrorTrees(preBatchExtraSnap, snapshotMirrorTree(localExtraRootDir));
      if (ranShellThisBatch) {
        dirtySinceVerify = false;
      } else if (postBatchDelta.changed || postBatchExtraDelta.changed) {
        dirtySinceVerify = true;
      }

      const formattedObs = formatBfResults(batchRes);
      messages.push({
        role: 'user',
        content: [
          {
            type: 'text',
            text: `Results of your bf_ops batch — continue or state your conclusion:\n\n${formattedObs}\n${swaAnchor}`,
          },
        ],
      });
    }

    await flushDirtyMirrorToSandbox();
    const gradeResp = await workspaceBackend.gradeAndClose(sessionId);
    started = false;
    const grade = gradeResp.grade || gradeResp;
    const passed = Boolean(grade.passed ?? grade.reward >= 0.999);
    const isHeldOutEval =
      row.pool === 'dev_panel_100' ||
      row.usage === 'held_out_eval' ||
      String(row._stratum || '').endsWith('_heldout') ||
      row._stratum === 'smoldataenvs_eval' ||
      row._stratum === 'dataworld_bench';

    let sftRecord = null;
    if (includeTrajectory && passed && !isHeldOutEval && row.training_admissible !== false) {
      const flatMsgs = [
        { role: 'system', content: systemPrompt },
        ...messages.map((m) => {
          const txt =
            typeof m.content === 'string'
              ? m.content
              : Array.isArray(m.content)
                ? m.content.map((p) => (typeof p === 'string' ? p : p?.text || '')).join('\n')
                : '';
          return {
            role: m.role,
            content: txt,
            ...(m.role === 'assistant' && m.reasoning_content ? { reasoning_content: m.reasoning_content } : {}),
          };
        }),
      ];
      if (flatMsgs[flatMsgs.length - 1]?.role === 'assistant') {
        sftRecord = {
          source: `ultraterminal:${tid}`,
          harness: 'baffle',
          dialect: 'bf_ops',
          tags: [
            'sovereign',
            'ultraterminal',
            'onpolicy-rft',
            'multi-turn',
            'has-cot',
            ...(usedTx ? ['code-mode', 'tx'] : ['shell-verified']),
            ...(row._split ? [`split:${row._split}`] : []),
          ],
          chat_template_kwargs: {
            enable_ops: true,
            enable_tx: true,
            enable_engineer: false,
            ...(reasoningEffort ? { reasoning_effort: reasoningEffort } : {}),
          },
          messages: flatMsgs,
        };
      }
    }

    return {
      taskId: tid,
      ...(tag ? { tag } : {}),
      stratum: row._stratum || row.pool || 'unknown',
      status: grade.status || 'ok',
      voidReason: grade.voidReason || null,
      reward: typeof grade.reward === 'number' ? grade.reward : 0,
      passed,
      turns,
      inTokens: totalInTokens,
      outTokens: totalOutTokens,
      thinkChars: totalThinkChars,
      usedTx,
      nativeTranspiledTurns,
      elapsedMs: Math.round(performance.now() - tTask0),
      ...(sftRecord ? { sftRecord } : {}),
    };
  } catch (err) {
    return {
      taskId: tid,
      ...(tag ? { tag } : {}),
      stratum: row._stratum || row.pool || 'unknown',
      status: 'void',
      voidReason: String(err?.message || err).slice(0, 240),
      reward: 0,
      passed: false,
      turns,
      inTokens: totalInTokens,
      outTokens: totalOutTokens,
      thinkChars: totalThinkChars,
      usedTx,
      nativeTranspiledTurns,
      elapsedMs: Math.round(performance.now() - tTask0),
    };
  } finally {
    if (started) {
      await workspaceBackend.closeTask(sessionId).catch(() => {});
    }
    fs.rmSync(localMirrorDir, { recursive: true, force: true });
    fs.rmSync(localExtraRootDir, { recursive: true, force: true });
    fs.rmSync(localJournalDir, { recursive: true, force: true });
  }
}

export function summarizeUtModelRun({
  model,
  gpu,
  lora = null,
  tag = '',
  spinupSec = null,
  gpuWallSec = 0,
  taskResults = [],
}) {
  const valid = taskResults.filter((r) => r.status !== 'void');
  const voids = taskResults.filter((r) => r.status === 'void');
  const detRows = valid.filter((r) => r.stratum !== 'dataworld_bench');
  const dwRows = valid.filter((r) => r.stratum === 'dataworld_bench');

  const detSolved = detRows.filter((r) => r.passed).length;
  const detPassPct = detRows.length ? Number(((detSolved / detRows.length) * 100).toFixed(1)) : 0;
  const dwMeanScore = dwRows.length
    ? Number(((dwRows.reduce((s, r) => s + r.reward, 0) / dwRows.length) * 100).toFixed(1))
    : null;
  const overallScore = valid.length
    ? Number(((valid.reduce((s, r) => s + r.reward, 0) / valid.length) * 100).toFixed(1))
    : 0;

  const sortedTurns = valid.map((r) => r.turns).sort((a, b) => a - b);
  const medianTurns = sortedTurns.length ? sortedTurns[Math.floor(sortedTurns.length / 2)] : 0;
  const meanOutTokens = valid.length ? Math.round(valid.reduce((s, r) => s + r.outTokens, 0) / valid.length) : 0;
  const txRatePct = valid.length
    ? Number(((valid.filter((r) => r.usedTx).length / valid.length) * 100).toFixed(1))
    : 0;
  const voidRatePct = taskResults.length
    ? Number(((voids.length / taskResults.length) * 100).toFixed(1))
    : 0;

  const hourly = UT_GPU_HOURLY_USD[String(gpu || '').toLowerCase()] || 7.49;
  const gpuCostUsd = Number(((gpuWallSec / 3600) * hourly).toFixed(2));

  const byStratum = {};
  for (const r of valid) {
    const st = (byStratum[r.stratum] = byStratum[r.stratum] || { count: 0, solved: 0, rewardSum: 0 });
    st.count++;
    if (r.passed) st.solved++;
    st.rewardSum += r.reward;
  }

  const normTag = normalizeUtExperimentTag(tag);
  return {
    model,
    gpu,
    lora,
    tag: normTag || null,
    spinupSec,
    totalTasks: taskResults.length,
    validTasks: valid.length,
    voidTasks: voids.length,
    voidRatePct,
    det75Count: detRows.length,
    det75Solved: detSolved,
    det75PassAt1: detPassPct,
    dataworld25Score: dwMeanScore,
    overallScore,
    medianTurns,
    meanOutTokens,
    txRatePct,
    gpuWallSec: Math.round(gpuWallSec),
    gpuCostUsd,
    byStratum,
    tasks: taskResults,
  };
}

export function formatUtLeaderboard(summaries = []) {
  const anyTag = summaries.some((s) => s?.tag);
  if (!anyTag) {
    const lines = [
      '\n┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐',
      '│ BAFFLE FORGE × ULTRATERMINAL — AIR-GAPPED OPEN-WEIGHT LEADERBOARD (bf_ops + CoW tx + block_network=True)              │',
      '├────────────────────────────────────────────┬──────────┬──────────┬──────────┬────────┬──────────┬────────┬────────────┤',
      '│ Model                                      │ GPU      │ Det Pass │ Overall  │ Void % │ Med Turn │ OutTok │ GPU Cost   │',
      '├────────────────────────────────────────────┼──────────┼──────────┼──────────┼────────┼──────────┼────────┼────────────┤',
    ];
    const sorted = [...summaries].sort((a, b) => b.overallScore - a.overallScore);
    for (const s of sorted) {
      const label = (s.lora && s.lora !== 'none' ? `${s.model.split('/').pop()}+${s.lora}` : s.model).slice(0, 42);
      const det = `${s.det75PassAt1.toFixed(1)}%`.padStart(8);
      const ov = `${s.overallScore.toFixed(1)}%`.padStart(8);
      const vd = `${s.voidRatePct.toFixed(1)}%`.padStart(6);
      const mt = String(s.medianTurns).padStart(8);
      const ot = String(s.meanOutTokens).padStart(6);
      const cost = `$${s.gpuCostUsd.toFixed(2)}`.padStart(10);
      lines.push(
        `│ ${label.padEnd(42)} │ ${String(s.gpu).padEnd(8)} │ ${det} │ ${ov} │ ${vd} │ ${mt} │ ${ot} │ ${cost} │`,
      );
    }
    lines.push('└────────────────────────────────────────────┴──────────┴──────────┴──────────┴────────┴──────────┴────────┴────────────┘\n');
    return lines.join('\n');
  }

  const lines = [
    '\n┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐',
    '│ BAFFLE FORGE × ULTRATERMINAL — AIR-GAPPED OPEN-WEIGHT LEADERBOARD (bf_ops + CoW tx + block_network=True)                                 │',
    '├──────────────────────────────────────┬────────────────────┬──────────┬──────────┬──────────┬────────┬──────────┬────────┬────────────┤',
    '│ Model                                │ Tag                │ GPU      │ Det Pass │ Overall  │ Void % │ Med Turn │ OutTok │ GPU Cost   │',
    '├──────────────────────────────────────┼────────────────────┼──────────┼──────────┼──────────┼────────┼──────────┼────────┼────────────┤',
  ];
  const sorted = [...summaries].sort((a, b) => b.overallScore - a.overallScore);
  for (const s of sorted) {
    const label = (s.lora && s.lora !== 'none' ? `${s.model.split('/').pop()}+${s.lora}` : s.model).slice(0, 36);
    const tg = String(s.tag || 'default').slice(0, 18);
    const det = `${s.det75PassAt1.toFixed(1)}%`.padStart(8);
    const ov = `${s.overallScore.toFixed(1)}%`.padStart(8);
    const vd = `${s.voidRatePct.toFixed(1)}%`.padStart(6);
    const mt = String(s.medianTurns).padStart(8);
    const ot = String(s.meanOutTokens).padStart(6);
    const cost = `$${s.gpuCostUsd.toFixed(2)}`.padStart(10);
    lines.push(
      `│ ${label.padEnd(36)} │ ${tg.padEnd(18)} │ ${String(s.gpu).padEnd(8)} │ ${det} │ ${ov} │ ${vd} │ ${mt} │ ${ot} │ ${cost} │`,
    );
  }
  lines.push('└──────────────────────────────────────┴────────────────────┴──────────┴──────────┴──────────┴────────┴──────────┴────────┴────────────┘\n');
  return lines.join('\n');
}

export function formatUtSelfTestReport(rep) {
  const tasks = Array.isArray(rep?.tasks) ? rep.tasks : [];
  const passed = tasks.filter((t) => t.ok).length;
  const lines = [
    '\n┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐',
    `│ BAFFLE FORGE × ULTRATERMINAL — UT-PC-3 HARBOR SANDBOX CALIBRATION (${rep?.ok ? '✓ ALL GATES PASSED' : '✗ GATE FAILED'})`.padEnd(115) + '│',
    '├──────────────────────────────────┬──────────────────────┬──────────┬──────────┬──────────┬──────────┬────────────┤',
    '│ Task ID                          │ Pool / Stratum       │ Air-Gap  │ ZeroLeak │ No-Op    │ Oracle   │ Elapsed    │',
    '├──────────────────────────────────┼──────────────────────┼──────────┼──────────┼──────────┼──────────┼────────────┤',
  ];
  for (const t of tasks) {
    const tid = String(t.task_id || '').slice(0, 32).padEnd(32);
    const st = String(t.stratum || '').slice(0, 20).padEnd(20);
    const air = (t.airgap_ok ? '✓ BLOCK' : '✗ LEAK').padEnd(8);
    const zl = (t.zero_leak_ok ? '✓ CLEAN' : '✗ LEAK').padEnd(8);
    const noop = `${t.noop_status === 'ok' ? Number(t.noop_reward).toFixed(2) : 'VOID'}`.padStart(8);
    const ora = (t.oracle_tested ? (t.oracle_status === 'ok' ? Number(t.oracle_reward).toFixed(2) : 'VOID') : 'n/a').padStart(8);
    const el = `${Number(t.elapsedSec || 0).toFixed(1)}s`.padStart(10);
    lines.push(`│ ${tid} │ ${st} │ ${air} │ ${zl} │ ${noop} │ ${ora} │ ${el} │`);
    if (!t.ok && t.oracle_stderr) {
      lines.push(`│   ↳ ${String(t.oracle_stderr).replace(/\r?\n/g, ' ').slice(0, 108).padEnd(108)} │`);
    }
  }
  lines.push('└──────────────────────────────────┴──────────────────────┴──────────┴──────────┴──────────┴──────────┴────────────┘');
  lines.push(`  Summary: ${passed}/${tasks.length} stratified tasks verified ($0 GPU · Phase-1 block_network=True · No-Op=0.0 · Oracle=1.0)\n`);
  return lines.join('\n');
}

export class UtBenchController extends EventEmitter {
  constructor(cfg) {
    super();
    this.cfg = cfg;
    this.aborted = false;
    this.activeChild = null;
    this.activeHarbor = null;
    this.activeMgr = null;
  }

  abort() {
    this.aborted = true;
    if (this.activeChild) {
      try {
        this.activeChild.kill('SIGTERM');
      } catch {
        /* ignore */
      }
    }
    if (this.activeMgr) {
      this.activeMgr.kill().catch(() => {});
    }
    if (this.activeHarbor) {
      this.activeHarbor.close().catch(() => {});
    }
  }

  async runHarborSelfTest() {
    this.emit('ut-event', { event: 'phase', phase: 'verifying local UltraTerminal manifests…' });
    ensureUtManifestsExported(this.cfg.outDir);
    const pyBin = resolvePythonBin();
    const hfToken = discoverLocalHfToken();
    const smokeFile = path.join(this.cfg.outDir, 'ut_smoke_5.jsonl');
    const lim = this.cfg.limit > 0 ? this.cfg.limit : 5;

    return await new Promise((resolve, reject) => {
      const child = spawn(pyBin, ['-u', HARBOR_SCRIPT, '--self-test', smokeFile, '--limit', String(lim)], {
        cwd: REPO_ROOT,
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONUNBUFFERED: '1',
          ...(hfToken ? { BAFFLE_HF_TOKEN: hfToken, HF_TOKEN: hfToken } : {}),
        },
      });
      this.activeChild = child;
      if (child.pid) trackModalChildPid(child.pid);

      let trackedApp = null;
      let stdoutBuf = '';
      let stderrBuf = '';
      let finalResult = null;
      const errTail = [];

      const handleLine = (rawLine, isErr = false) => {
        const ln = rawLine.trim();
        if (!ln) return;
        const appM = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(ln);
        if (appM && !trackedApp) {
          trackedApp = appM[1];
          trackModalAppId(trackedApp);
        }
        if (ln.startsWith('BAFFLE_UT_EVENT ')) {
          try {
            const ev = JSON.parse(ln.slice('BAFFLE_UT_EVENT '.length));
            if (ev.appId && !trackedApp) {
              trackedApp = ev.appId;
              trackModalAppId(trackedApp);
            }
            this.emit('ut-event', ev);
            return;
          } catch {
            /* fall through */
          }
        }
        const resM = /^BAFFLE_UT_SELFTEST_RESULT\s+(\{.+\})$/.exec(ln);
        if (resM) {
          try {
            finalResult = JSON.parse(resM[1]);
            return;
          } catch {
            /* fall through */
          }
        }
        if (isErr) {
          errTail.push(ln);
          if (errTail.length > 40) errTail.shift();
        }
        this.emit('log', ln);
      };

      child.stdout.setEncoding('utf8');
      child.stdout.on('data', (chunk) => {
        stdoutBuf += chunk;
        let nl;
        while ((nl = stdoutBuf.indexOf('\n')) !== -1) {
          handleLine(stdoutBuf.slice(0, nl), false);
          stdoutBuf = stdoutBuf.slice(nl + 1);
        }
      });

      child.stderr.setEncoding('utf8');
      child.stderr.on('data', (chunk) => {
        stderrBuf += chunk;
        let nl;
        while ((nl = stderrBuf.indexOf('\n')) !== -1) {
          handleLine(stderrBuf.slice(0, nl), true);
          stderrBuf = stderrBuf.slice(nl + 1);
        }
      });

      child.on('error', (err) => {
        if (child.pid) untrackModalChildPid(child.pid);
        this.activeChild = null;
        reject(err);
      });

      child.on('close', (code) => {
        if (stdoutBuf.trim()) handleLine(stdoutBuf, false);
        if (stderrBuf.trim()) handleLine(stderrBuf, true);
        if (child.pid) untrackModalChildPid(child.pid);
        if (code === 0 && trackedApp) untrackModalAppId(trackedApp);
        this.activeChild = null;
        if (finalResult) {
          resolve(finalResult);
        } else {
          reject(new Error(`Harbor self-test exited (code ${code}):\n${errTail.join('\n')}`));
        }
      });
    });
  }

  async run() {
    ensureUtManifestsExported(this.cfg.outDir);
    const rawLines = fs
      .readFileSync(this.cfg.manifestFile, 'utf8')
      .split(/\r?\n/)
      .filter((l) => l.trim());
    let rows = rawLines.map((l) => JSON.parse(l));
    if (this.cfg.limit > 0) rows = rows.slice(0, this.cfg.limit);

    const harbor = new HarborRpcBridge({ onLog: (l) => this.emit('log', l) });
    this.activeHarbor = harbor;
    await harbor.start();

    const workspaceBackend = {
      startTask: (sessionId, row) => harbor.request('start_task', { sessionId, row }),
      syncFiles: (sessionId, writesB64, deletes, rootWritesB64 = {}, rootDeletes = []) =>
        harbor.request('sync_files', { sessionId, writesB64, deletes, rootWritesB64, rootDeletes }),
      execShell: (sessionId, cmd, { cwd, timeoutSec }) =>
        harbor.request('exec_shell', { sessionId, cmd, cwd, timeoutSec }),
      gradeAndClose: (sessionId) => harbor.request('grade_and_close', { sessionId }),
      closeTask: (sessionId) => harbor.request('close_task', { sessionId }),
    };

    const runTag = normalizeUtExperimentTag(this.cfg.tag || '');
    const leaderboardName = runTag ? `leaderboard_${this.cfg.suite}_${runTag}.json` : `leaderboard_${this.cfg.suite}.json`;
    const leaderboardPath = path.join(this.cfg.outDir, leaderboardName);
    const allSummaries = [];
    const spawnFailures = [];
    const persistLeaderboard = () => {
      if (allSummaries.length > 0) {
        fs.writeFileSync(leaderboardPath, JSON.stringify(allSummaries, null, 2) + '\n', 'utf8');
      }
    };
    try {
      this.emit('log', `[ut-bench] Pre-staging ${rows.length} UltraTerminal task bundle(s) onto Modal Volume ($0 GPU)…`);
      await harbor.request('stage_batch', { rows });

      for (let ti = 0; ti < this.cfg.targets.length; ti++) {
        if (this.aborted) break;
        const target = this.cfg.targets[ti];
        const slug = `${target.model.split('/').pop()}${target.lora && target.lora !== 'none' ? `_${target.lora}` : ''}`
          .replace(/[^A-Za-z0-9_.-]+/g, '_')
          .toLowerCase();
        const runFolder = runTag ? `${this.cfg.suite}_${runTag}_${slug}` : `${this.cfg.suite}_${slug}`;
        const runDir = path.join(this.cfg.outDir, 'runs', runFolder);
        fs.mkdirSync(runDir, { recursive: true });
        const resultsJsonl = path.join(runDir, 'results.jsonl');
        const prevSummaryPath = path.join(runDir, 'summary.json');

        const completedByTask = new Map();
        if (!this.cfg.fresh && fs.existsSync(resultsJsonl)) {
          for (const ln of fs.readFileSync(resultsJsonl, 'utf8').split(/\r?\n/)) {
            if (!ln.trim()) continue;
            try {
              const prev = JSON.parse(ln);
              if (prev && prev.taskId && prev.status !== 'void') {
                completedByTask.set(prev.taskId, prev);
              }
            } catch {
              /* ignore */
            }
          }
        }

        const cachedRows = rows.map((r) => completedByTask.get(r.task_id)).filter(Boolean);
        this.emit('target-start', {
          index: ti + 1,
          total: this.cfg.targets.length,
          model: target.model,
          gpu: target.gpu,
          lora: target.lora,
          tag: runTag || null,
          totalTasks: rows.length,
          cachedRows,
        });

        const pendingRows = rows.filter((r) => !completedByTask.has(r.task_id));
        if (pendingRows.length === 0) {
          let prevSpinupSec = null;
          let prevWallSec = 0;
          if (!this.cfg.fresh && fs.existsSync(prevSummaryPath)) {
            try {
              const prevSum = JSON.parse(fs.readFileSync(prevSummaryPath, 'utf8'));
              if (typeof prevSum.spinupSec === 'number') prevSpinupSec = prevSum.spinupSec;
              if (typeof prevSum.gpuWallSec === 'number') prevWallSec = prevSum.gpuWallSec;
            } catch {
              /* ignore */
            }
          }
          const cachedSummary = summarizeUtModelRun({
            model: target.model,
            gpu: target.gpu,
            lora: target.lora,
            tag: runTag,
            spinupSec: prevSpinupSec,
            gpuWallSec: prevWallSec,
            taskResults: cachedRows,
          });
          allSummaries.push(cachedSummary);
          persistLeaderboard();
          this.emit('target-done', cachedSummary);
          continue;
        }

        const mgr = new ModalEphemeralManager({
          defaultModel: target.model,
          defaultGpu: target.gpu,
          idleKillSec: 1800,
        });
        mgr.allowNativeTools = Boolean(this.cfg.allowNativeTools);
        this.activeMgr = mgr;

        const tGpu0 = performance.now();
        let spinupSec = null;
        let targetFailedErr = null;
        try {
          this.emit('log', `[ut-bench] Spawning ${target.model} on ${target.gpu}${runTag ? ` [tag=${runTag}]` : ''}…`);
          const st = await mgr.spawn({
            model: target.model,
            gpu: target.gpu,
            lora: target.lora,
            onLog: (l) => this.emit('log', `  [vllm] ${l}`),
          });
          spinupSec = Number(((st.timings.spinupTotalMs || 0) / 1000).toFixed(1));
          const adapter = mgr.asProviderAdapter();

          // Pace simultaneous in-flight Boost leaf waves against vLLM's `--max-num-seqs` (`32` on single-GPU
          // `1xB200`/`1xH200`, `128` on `4xB200`/`1xB300`) while still allowing `concurrency` Harbor sandboxes
          // to run `shell` / file sync / grading concurrently with zero `Waiting` queue thrash!
          let boostWaveSemaphore = null;
          if (this.cfg.agentic === 'boost') {
            const gLow = String(target.gpu || '').toLowerCase();
            const vllmSeqCap = gLow.startsWith('4x') || gLow.startsWith('8x') || gLow.includes('b300') ? 128 : 32;
            const streamsPerWave = Math.max(1, this.cfg.boostTrunks * this.cfg.boostLeaves);
            const maxConcurrentWaves = Math.max(1, Math.floor(vllmSeqCap / streamsPerWave));
            boostWaveSemaphore = createAsyncSlotSemaphore(maxConcurrentWaves);
          }

          let cursor = 0;
          const workerLoop = async () => {
            while (!this.aborted) {
              const idx = cursor++;
              if (idx >= pendingRows.length) break;
              const row = pendingRows[idx];
              this.emit('task-start', {
                model: target.model,
                taskId: row.task_id,
                index: cachedRows.length + idx + 1,
                total: rows.length,
              });
              const rawRes = await evaluateSingleUtTask({
                row,
                adapter,
                workspaceBackend,
                maxTurns: this.cfg.maxTurns,
                maxTokens: this.cfg.maxTokens,
                temperature: this.cfg.temperature,
                reasoningEffort: this.cfg.reasoningEffort,
                agentic: this.cfg.agentic,
                boostTrunks: this.cfg.boostTrunks,
                boostLeaves: this.cfg.boostLeaves,
                boostWaveSemaphore,
                allowNativeTools: this.cfg.allowNativeTools,
                includeTrajectory: Boolean(this.cfg.saveSftFile),
                tag: runTag,
              });
              const { sftRecord, ...res } = rawRes;
              if (sftRecord && this.cfg.saveSftFile) {
                fs.mkdirSync(path.dirname(this.cfg.saveSftFile), { recursive: true });
                fs.appendFileSync(this.cfg.saveSftFile, JSON.stringify(sftRecord) + '\n', 'utf8');
              }
              completedByTask.set(row.task_id, res);
              fs.appendFileSync(resultsJsonl, JSON.stringify(res) + '\n', 'utf8');
              this.emit('task-done', res);
            }
          };

          const workers = Array.from(
            { length: Math.min(this.cfg.concurrency, pendingRows.length) },
            () => workerLoop(),
          );
          await Promise.all(workers);
        } catch (err) {
          targetFailedErr = err;
          spawnFailures.push({ model: target.model, gpu: target.gpu, error: err?.message || String(err) });
          this.emit('log', `[ut-bench] ✗ ${target.model} (${target.gpu}) failed: ${err?.message || err}`);
          if (this.cfg.targets.length === 1) throw err;
        } finally {
          this.activeMgr = null;
          await mgr.kill().catch(() => {});
        }

        const evaluatedRows = rows.map((r) => completedByTask.get(r.task_id)).filter(Boolean);
        if (targetFailedErr && evaluatedRows.length === 0) {
          continue;
        }

        const gpuWallSec = (performance.now() - tGpu0) / 1000;
        const summary = summarizeUtModelRun({
          model: target.model,
          gpu: target.gpu,
          lora: target.lora,
          tag: runTag,
          spinupSec,
          gpuWallSec,
          taskResults: evaluatedRows,
        });
        fs.writeFileSync(prevSummaryPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
        allSummaries.push(summary);
        persistLeaderboard();
        this.emit('target-done', summary);
      }
    } finally {
      persistLeaderboard();
      this.activeHarbor = null;
      await harbor.close();
    }

    if (allSummaries.length === 0 && spawnFailures.length > 0) {
      throw new Error(spawnFailures[0].error);
    }
    return allSummaries;
  }
}