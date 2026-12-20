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
import { Sandbox } from '../harness/sandbox.js';
import { Journal } from '../harness/journal.js';
import { compactMessagesInPlace, detectPrematureStall, stripResidualThinkTags } from '../harness/loop.js';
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
    { model: 'thinkingmachines/Inkling-2-Mini', gpu: '1xb200' },
    { model: 'BAAI/AREX-2', gpu: '1xb200' },
    { model: 'Qwen/Qwen3.6-35B-A3B', gpu: '1xb200' },
    { model: 'mistralai/NemoChonk-Nano-95B-A7B-Preview', gpu: '1xb200' },
    { model: 'ricursiveAI/Ripple-65B-Preview', gpu: '1xb300' },
  ],
  frontier: [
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

export function parseUtBenchArgs(argv = [], { cwd = process.cwd() } = {}) {
  let models = '';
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

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i] || '';
    if (a === '--models' || a === '-m') models = next();
    else if (a === '--pool') pool = next().toLowerCase();
    else if (a === '--suite') suite = next().toLowerCase();
    else if (a === '--tag' || a === '-t' || a === '--exp' || a === '--experiment') tag = normalizeUtExperimentTag(next());
    else if (a === '--manifest') manifestFile = path.resolve(next());
    else if (a === '--out-dir' || a === '-o') outDir = path.resolve(next());
    else if (a === '--concurrency' || a === '-c') concurrency = Math.max(1, Math.min(64, Number(next()) || 16));
    else if (a === '--max-turns') maxTurns = Math.max(1, Math.min(60, Number(next()) || 30));
    else if (a === '--max-tokens') maxTokens = Math.max(2048, Math.min(65536, Number(next()) || 24576));
    else if (a === '--temp' || a === '--temperature') temperature = Number(next());
    else if (a === '--effort' || a === '--reasoning-effort') reasoningEffort = next();
    else if (a === '--agentic') agentic = next().toLowerCase() || 'solo';
    else if (a === '--boost-n') {
      const bn = Math.max(2, Math.min(128, Number(next()) || 16));
      agentic = 'boost';
      boostTrunks = bn > 64 ? 8 : Math.min(4, bn);
      boostLeaves = Math.max(1, Math.ceil(bn / boostTrunks));
    } else if (a === '--runner') runner = next().toLowerCase() || 'modal-sandbox';
    else if (a === '--allow-native-tools' || a === '--allow-dsml') allowNativeTools = true;
    else if (a === '--lora') lora = next();
    else if (a === '--base') lora = 'none';
    else if (a === '--limit' || a === '-n') limit = Math.max(1, Number(next()) || 0);
    else if (a === '--self-test') selfTest = true;
    else if (a === '--export-manifests') exportManifestsOnly = true;
    else if (a === '--dry-run') dryRun = true;
    else if (a === '--json') json = true;
    else if (a === '--plain' || a === '--no-tui') noTui = true;
    else if (a === '--fresh') fresh = true;
  }

  if (!['det75', 'dev100', 'smoke5'].includes(suite)) {
    throw new Error(`Invalid --suite '${suite}' (expected det75 | dev100 | smoke5)`);
  }
  if (!['modal-sandbox', 'baremetal'].includes(runner)) {
    throw new Error(`Invalid --runner '${runner}' (expected modal-sandbox | baremetal)`);
  }

  let targets = [];
  if (models) {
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
    const chosenPool = UT_BENCH_POOLS[pool || 'nemochonk'];
    if (!chosenPool) {
      throw new Error(`Unknown --pool '${pool}'. Known: ${Object.keys(UT_BENCH_POOLS).join(', ')}`);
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
        : 'ut_det_75.jsonl';
  const resolvedManifest = manifestFile || path.join(outDir, defaultManifestName);

  return {
    targets,
    suite,
    tag,
    manifestFile: resolvedManifest,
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
  allowNativeTools = false,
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
    const sandbox = new Sandbox({ cwd: localMirrorDir, virtualPosixRoots });
    const journal = new Journal({ dir: localJournalDir });
    const swaAnchor = buildSwaSyntaxAnchor({ codeMode: true, dialect: 'bf_ops' });
    const txState = {};

    let repairs = 0;
    let nudges = 0;
    let emptyThinkingRetries = 0;
    let forceDisableThinkingNext = false;
    for (let step = 0; step < maxTurns; step++) {
      if (signal?.aborted) throw new Error('aborted');
      turns++;

      // Auto-compact older `bf_results` observations if long-horizon terminal outputs approach context limits
      compactMessagesInPlace(messages, 360_000, { systemChars: systemPrompt.length });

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

      if (agentic === 'boost' && (typeof adapter.boost === 'function' || typeof adapter.sendBoost === 'function')) {
        const bRes = await runBoostedTurn({
          adapter,
          system: systemPrompt,
          messages,
          verifyCtx: { sandbox, codeMode: true },
          maxTrunks: boostTrunks,
          leavesPerTrunk: boostLeaves,
          baseChatTemplateKwargs: tplKw,
          signal,
        });
        rawReply = bRes.text || bRes.winner?.text || '';
        rawThinking = bRes.thinking || bRes.winner?.thinking || '';
        totalInTokens += bRes.usage?.in || 0;
        totalOutTokens += bRes.totalOutTokens || bRes.usage?.out || 0;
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

      // Clean up transient `[EMPTY_THINKING_TURN]`, `[PROTOCOL_ERROR]`, or `[STALL_NUDGE]` prompts once a clean turn lands
      if (
        messages.length >= 3 &&
        messages[messages.length - 3]?.role === 'assistant' &&
        messages[messages.length - 3]?.content?.[0]?.text === '(no output)' &&
        messages[messages.length - 2]?.role === 'user' &&
        (messages[messages.length - 2]?.content?.[0]?.text?.startsWith('[EMPTY_THINKING_TURN]') ||
          messages[messages.length - 2]?.content?.[0]?.text?.startsWith('[STALL_NUDGE]'))
      ) {
        messages.splice(messages.length - 3, 2);
      } else if (
        messages.length >= 2 &&
        messages[messages.length - 2]?.role === 'user' &&
        (messages[messages.length - 2]?.content?.[0]?.text?.startsWith('[PROTOCOL_ERROR]') ||
          messages[messages.length - 2]?.content?.[0]?.text?.startsWith('[STALL_NUDGE]'))
      ) {
        messages.splice(messages.length - 2, 1);
      }

      if (!extracted.ops || extracted.ops.length === 0) {
        // Mirror `BaffleAgent` (`loop.js`): catch premature stalls ("Let me inspect...", unfenced ops, empty turn)
        const stallReason = detectPrematureStall(extracted.prose || cleanText);
        if (stallReason && nudges++ < 2) {
          messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text:
                  `[STALL_NUDGE] Your turn ended without a \`\`\`bf_ops block (${stallReason}). ` +
                  `Emit ONE valid \`\`\`bf_ops block now to execute the step, or state your final conclusion plainly if all work is truly finished.`,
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
      if (norm.ops.some((o) => o.op === 'tx')) usedTx = true;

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
            syncedSnapshot = snapshotMirrorTree(localMirrorDir);
          }
          if (shOut && shOut.extra_root_files_b64) {
            materializeB64Tree(localExtraRootDir, shOut.extra_root_files_b64, { wipeMissing: false });
            syncedExtraSnapshot = snapshotMirrorTree(localExtraRootDir);
          }
          const { workspace_files_b64: _w, extra_root_files_b64: _e, ...cleanShellRes } = shOut || {};
          return cleanShellRes;
        },
      });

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

    return {
      taskId: tid,
      ...(tag ? { tag } : {}),
      stratum: row._stratum || row.pool || 'unknown',
      status: grade.status || 'ok',
      voidReason: grade.voidReason || null,
      reward: typeof grade.reward === 'number' ? grade.reward : 0,
      passed: Boolean(grade.passed ?? grade.reward >= 0.999),
      turns,
      inTokens: totalInTokens,
      outTokens: totalOutTokens,
      thinkChars: totalThinkChars,
      usedTx,
      nativeTranspiledTurns,
      elapsedMs: Math.round(performance.now() - tTask0),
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
    const allSummaries = [];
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
          const cachedSummary = summarizeUtModelRun({
            model: target.model,
            gpu: target.gpu,
            lora: target.lora,
            tag: runTag,
            taskResults: cachedRows,
          });
          allSummaries.push(cachedSummary);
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
              const res = await evaluateSingleUtTask({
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
                allowNativeTools: this.cfg.allowNativeTools,
                tag: runTag,
              });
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
        } finally {
          this.activeMgr = null;
          await mgr.kill().catch(() => {});
        }

        const gpuWallSec = (performance.now() - tGpu0) / 1000;
        const summary = summarizeUtModelRun({
          model: target.model,
          gpu: target.gpu,
          lora: target.lora,
          tag: runTag,
          spinupSec,
          gpuWallSec,
          taskResults: rows.map((r) => completedByTask.get(r.task_id)).filter(Boolean),
        });
        fs.writeFileSync(path.join(runDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n', 'utf8');
        allSummaries.push(summary);
        this.emit('target-done', summary);
      }
    } finally {
      this.activeHarbor = null;
      await harbor.close();
    }

    const leaderboardName = runTag ? `leaderboard_${this.cfg.suite}_${runTag}.json` : `leaderboard_${this.cfg.suite}.json`;
    fs.writeFileSync(
      path.join(this.cfg.outDir, leaderboardName),
      JSON.stringify(allSummaries, null, 2) + '\n',
      'utf8',
    );
    return allSummaries;
  }
}