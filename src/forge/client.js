/**
 * Local Host Controller & Telemetry Streamer for `baffle forge train` (`src/forge/client.js`).
 *
 * Mirrors `blenderbot/src/blenderbot/splats/client.py`:
 *   1. Spawns `baffle_modal/forge_trainer.py` with structured `BAFFLE_FORGE_EVENT {...}` parsing.
 *   2. Persists every scalar telemetry tick locally to `~/.baffle/forge_jobs/<jobId>/telemetry.jsonl`
 *      + `meta.json` so `/forge diag` and resume bursts work offline!
 *   3. Pushes live mid-training controls (`paused`, `stop_early`, `stop_phase`, `save_checkpoint`,
 *      `lr_scale`) into `modal.Dict("baffle-forge-ctl")` without interrupting GPU kernels!
 */
import { EventEmitter } from 'node:events';
import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveModalRunner, resolveHfModelId, discoverLocalHfToken } from '../baffle/modal_ephemeral.js';
import { defaultForgeAdapterName, getModelSpec } from '../baffle/model_specs.js';
import {
  setModalPythonCmd,
  trackModalChildPid,
  untrackModalChildPid,
  trackModalAppId,
  untrackModalAppId,
  stopModalAppsSync,
} from '../baffle/modal_reaper.js';
import { resolveBaffleHome } from '../session/bootstrap.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TRAINER_SCRIPT = path.resolve(HERE, '..', '..', 'baffle_modal', 'forge_trainer.py');
const ANSI_RE = /\x1b\[[0-9;]*[A-Za-z]/g;

export function makeForgeJobId(adapterName = 'inkling2_bf_ops') {
  const clean = String(adapterName).replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 28);
  const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, '');
  const rnd = crypto.randomBytes(2).toString('hex');
  return `${clean}_${stamp}_${rnd}`;
}

export function listForgeJobs(home = resolveBaffleHome()) {
  const root = path.join(home, 'forge_jobs');
  if (!fs.existsSync(root)) return [];
  const out = [];
  for (const name of fs.readdirSync(root).sort().reverse()) {
    const jdir = path.join(root, name);
    const metaFile = path.join(jdir, 'meta.json');
    const telemFile = path.join(jdir, 'telemetry.jsonl');
    if (!fs.existsSync(metaFile) && !fs.existsSync(telemFile)) continue;
    try {
      const meta = fs.existsSync(metaFile) ? JSON.parse(fs.readFileSync(metaFile, 'utf8')) : { jobId: name };
      out.push({ ...meta, dir: jdir });
    } catch {
      /* skip */
    }
  }
  return out;
}

export function summarizeForgeTelemetry(jobDir) {
  const telemFile = path.join(jobDir, 'telemetry.jsonl');
  const metaFile = path.join(jobDir, 'meta.json');
  const meta = fs.existsSync(metaFile) ? JSON.parse(fs.readFileSync(metaFile, 'utf8')) : {};
  const sftTicks = [];
  const dpoTicks = [];
  const opdTicks = [];
  const probeTicks = [];
  if (fs.existsSync(telemFile)) {
    for (const ln of fs.readFileSync(telemFile, 'utf8').split(/\r?\n/)) {
      if (!ln.trim()) continue;
      try {
        const ev = JSON.parse(ln);
        if (ev.event === 'telemetry') {
          if (ev.phase === 'dpo') dpoTicks.push(ev);
          else if (ev.phase === 'opd') opdTicks.push(ev);
          else sftTicks.push(ev);
        } else if (ev.event === 'probe') {
          probeTicks.push(ev);
        }
      } catch {
        /* ignore */
      }
    }
  }
  const statSeries = (arr) => {
    if (!arr.length) return null;
    const losses = arr.map((t) => t.loss);
    const stepMs = arr.slice(Math.min(1, arr.length - 1)).map((t) => t.step_ms);
    const meanMs = stepMs.reduce((a, b) => a + b, 0) / Math.max(1, stepMs.length);
    return {
      steps: arr.length,
      firstLoss: losses[0],
      lastLoss: losses[losses.length - 1],
      lastEma: arr[arr.length - 1].loss_ema,
      minLoss: Math.min(...losses),
      maxGradNorm: Math.max(...arr.map((t) => t.grad_norm || 0)),
      steadyStepMs: Math.round(meanMs),
      peakVramGiB: Math.max(...arr.map((t) => t.vram_gib || 0)),
      lastRewardMargin: arr[arr.length - 1].reward_margin ?? null,
      lastRewardAcc: arr[arr.length - 1].reward_acc ?? null,
    };
  };
  // Zero-gradient in-loop protocol probes (`--probe-every N`). Structural subset of the real
  // verifier, so these read optimistically high vs. `baffle forge eval` — trend, not ground truth.
  const probeSeries = probeTicks.length
    ? {
        count: probeTicks.length,
        lastStep: probeTicks[probeTicks.length - 1].step ?? null,
        firstProtocolOk: probeTicks[0].protocol_ok_rate ?? null,
        lastProtocolOk: probeTicks[probeTicks.length - 1].protocol_ok_rate ?? null,
        bestProtocolOk: Math.max(...probeTicks.map((p) => p.protocol_ok_rate ?? 0)),
        lastPayloadOk: probeTicks[probeTicks.length - 1].payload_ok_rate ?? null,
        lastSentinelOk: probeTicks[probeTicks.length - 1].sentinel_ok_rate ?? null,
        totalBleed: probeTicks.reduce((a, p) => a + (p.bleed_count || 0), 0),
        errors: probeTicks.filter((p) => p.error).length,
      }
    : null;

  return {
    jobDir,
    meta,
    sft: statSeries(sftTicks),
    dpo: statSeries(dpoTicks),
    opd: statSeries(opdTicks),
    probe: probeSeries,
    probeTicks,
  };
}

/**
 * Push a live mid-training control update into `modal.Dict("baffle-forge-ctl")` (`paused`, `stop_early`,
 * `stop_phase`, `save_checkpoint`, `lr_scale`).
 */
export function pushForgeControl(jobId, updates) {
  const runner = resolveModalRunner();
  const pyCmd = runner.prefixArgs[0] === '-m' ? runner.cmd : 'python';
  const pyCode = [
    'import json, sys, time, modal',
    'jid, raw = sys.argv[1], sys.argv[2]',
    'd = modal.Dict.from_name("baffle-forge-ctl", create_if_missing=True)',
    'cur = d.get(jid)',
    'm = dict(cur) if isinstance(cur, dict) else {}',
    'm.update(json.loads(raw))',
    'm["seq"] = int(m.get("seq", 0)) + 1',
    'm["ts"] = round(time.time(), 3)',
    'd[jid] = m',
    'print(json.dumps(m))',
  ].join('; ');

  return new Promise((resolve, reject) => {
    const child = spawn(pyCmd, ['-W', 'ignore', '-c', pyCode, jobId, JSON.stringify(updates)], {
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
    });
    let out = '';
    let err = '';
    child.stdout.on('data', (d) => (out += d.toString()));
    child.stderr.on('data', (d) => (err += d.toString()));
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0 && out.trim()) {
        try {
          resolve(JSON.parse(out.trim().split(/\r?\n/).pop()));
          return;
        } catch {
          /* fallthrough */
        }
      }
      reject(new Error(err.trim() || `pushForgeControl exited ${code}`));
    });
  });
}

/**
 * Unified CLI & REPL `/forge <train|resume|merge|inspect|cache>` flag parser.
 *
 * Eliminates the flag drift between `bin/baffle.js` and `src/ui/commands.js`, auto-resolves
 * model-specific adapter names (`BAAI/AREX-2` -> `arex2_27b_bf_ops_v1`, `Inkling-2-Mini` ->
 * `inkling2_26b_bf_ops_v1`), and supports zero-thrash `--inspect-only` & `--cache-only` preflights!
 *
 * @param {string[]} argv
 * @param {{ sub?: 'train'|'resume'|'merge'|'inspect'|'cache', home?: string }} [ctx]
 */
export function parseForgeTrainArgs(argv = [], { sub = 'train', home = resolveBaffleHome() } = {}) {
  const dataDir = path.join(home, 'forge_data');
  let sftFile = path.join(dataDir, 'sft_trajectories.jsonl');
  let sftFileExplicit = false;
  let dpoFile = path.join(dataDir, 'dpo_pairs.jsonl');
  let dpoFileExplicit = false;
  let modelRaw = 'inkling-2-mini';
  let adapterExplicit = '';
  let gpuExplicit = '';
  let loraRank = 16;
  let rankExplicit = false;
  let maxSeqLength = 8192;
  let ctxExplicit = false;
  let numEpochs = 1;
  let learningRate = 1e-4;
  let lrExplicit = false;
  let cotExplicit = false;
  let reasoningEffort = '';
  let effortExplicit = false;
  let loadIn4bitMode = 'auto';
  let probeEvery = 0;
  let probePrompts = 4;
  let probeMaxTokens = 256;
  let smokeSteps = 0;
  let addSteps = 0;
  let gradAccum = 0;
  let dpoOnly = false;
  let opdSelf = sub === 'opd';
  let opdOnly = sub === 'opd';
  let opdSteps = 0;
  let opdTopk = 64;
  let opdMaxTokens = 512;
  let opdLr = 0;
  let mergeOnly = sub === 'merge';
  let inspectOnly = sub === 'inspect';
  let cacheOnly = sub === 'cache';
  let pushOnly = sub === 'push';
  let pushArtifact = 'auto';
  let pushPublic = false;
  let sftOnlyBackup = false;
  let fromAdapter = '';
  let mergedName = '';
  let dpoBeta = 0.35;
  let dpoBetaExplicit = false;
  let dpoLr = 2e-6;
  let dpoLrExplicit = false;
  let dpoMaxMargin = 1.5;
  let dpoMaxMarginExplicit = false;
  let dpoLossType = 'robust';
  let dpoLabelSmoothing = 0.1;
  let dpoLabelSmoothingExplicit = false;
  let dpoRpoAlpha = 0.1;
  let dpoRpoAlphaExplicit = false;
  let dpoSteps = 0;
  let dpoStepsExplicit = false;
  let gentleDpo = false;
  let noHesitantDpo = false;
  let replayRatio = 0;
  let replayRatioExplicit = false;
  let resumeAdapter = sub === 'resume' || mergeOnly;
  let merge16bit = mergeOnly;
  let exportGguf = '';
  let pushToHub = '';
  let includeTags = '';
  let excludeTags = '';
  let cotMode = 'strip';
  let noDpo = false;
  let noTui = false;
  let dryRun = false;
  const positionals = [];

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--model' || a === '-m') modelRaw = argv[++i] || modelRaw;
    else if (a === '--adapter') adapterExplicit = argv[++i] || adapterExplicit;
    else if (a === '--from' || a === '--from-adapter') fromAdapter = argv[++i] || '';
    else if (a === '--beta' || a === '--dpo-beta') {
      dpoBeta = Number(argv[++i] || dpoBeta);
      dpoBetaExplicit = true;
    } else if (a === '--dpo-lr') {
      dpoLr = Number(argv[++i] || dpoLr);
      dpoLrExplicit = true;
    } else if (a === '--lr' || a === '--learning-rate') {
      learningRate = Number(argv[++i] || learningRate);
      lrExplicit = true;
    } else if (a === '--max-margin' || a === '--dpo-max-margin') {
      dpoMaxMargin = Number(argv[++i] ?? dpoMaxMargin);
      dpoMaxMarginExplicit = true;
    } else if (a === '--dpo-loss' || a === '--dpo-loss-type' || a === '--loss-type')
      dpoLossType = String(argv[++i] || dpoLossType).toLowerCase();
    else if (a === '--label-smoothing' || a === '--dpo-label-smoothing') {
      dpoLabelSmoothing = Number(argv[++i] ?? dpoLabelSmoothing);
      dpoLabelSmoothingExplicit = true;
    } else if (a === '--rpo-alpha' || a === '--dpo-rpo-alpha') {
      dpoRpoAlpha = Number(argv[++i] ?? dpoRpoAlpha);
      dpoRpoAlphaExplicit = true;
    } else if (a === '--dpo-steps') {
      dpoSteps = Math.max(0, Number(argv[++i] || 0));
      dpoStepsExplicit = true;
    } else if (a === '--gentle-dpo' || a === '--nerf-dpo' || a === '--safe-dpo') {
      gentleDpo = true;
    } else if (a === '--replay-ratio') {
      replayRatio = Math.min(0.85, Math.max(0, Number(argv[++i] ?? 0)));
      replayRatioExplicit = true;
    } else if (a === '--no-hesitant-dpo' || a === '--syntax-dpo-only') noHesitantDpo = true;
    else if (a === '--4bit' || a === '--qlora') loadIn4bitMode = 'true';
    else if (a === '--16bit' || a === '--bf16' || a === '--no-4bit') loadIn4bitMode = 'false';
    else if (a === '--load-in-4bit') loadIn4bitMode = String(argv[++i] || 'auto').toLowerCase();
    else if (a === '--inspect' || a === '--inspect-only') inspectOnly = true;
    else if (a === '--cache-only') cacheOnly = true;
    else if (a === '--sft-only' || a === '--unwrap-dpo' || a === '--sft-backup') {
      sftOnlyBackup = true;
      mergeOnly = true;
      resumeAdapter = true;
      merge16bit = true;
    } else if (a === '--out-name' || a === '--merged-name') mergedName = argv[++i] || '';
    else if (a === '--gpu') gpuExplicit = argv[++i] || '';
    else if (a === '--rank') {
      loraRank = Number(argv[++i] || loraRank);
      rankExplicit = true;
    } else if (a === '--max-seq-length' || a === '--ctx') {
      const rawCtx = String(argv[++i] || maxSeqLength);
      maxSeqLength = /^\d+[km]$/i.test(rawCtx)
        ? Number(rawCtx.slice(0, -1)) * (rawCtx.toLowerCase().endsWith('m') ? 1048576 : 1024)
        : Number(rawCtx);
      ctxExplicit = true;
    } else if (a === '--epochs') numEpochs = Number(argv[++i] || numEpochs);
    else if (a === '--add-steps') {
      addSteps = Number(argv[++i] || 100);
      resumeAdapter = true;
    } else if (a === '--probe-every') probeEvery = Math.max(0, Number(argv[++i] || 0));
    else if (a === '--probe') probeEvery = 50;
    else if (a === '--no-probe') probeEvery = 0;
    else if (a === '--probe-prompts') probePrompts = Math.max(1, Number(argv[++i] || 4));
    else if (a === '--probe-max-tokens') probeMaxTokens = Math.max(64, Number(argv[++i] || 256));
    else if (a === '--smoke-steps' || a === '--steps') smokeSteps = Number(argv[++i] || 5);
    else if (a === '--smoke') smokeSteps = 5;
    else if (a === '--grad-accum' || a === '--gradient-accumulation-steps') gradAccum = Math.max(0, Number(argv[++i] || 0));
    else if (a === '--dpo-only') dpoOnly = true;
    else if (a === '--opd-self' || a === '--self-opd') opdSelf = true;
    else if (a === '--opd-only') {
      opdSelf = true;
      opdOnly = true;
      noDpo = true;
    } else if (a === '--opd-steps') {
      opdSelf = true;
      opdSteps = Math.max(1, Number(argv[++i] || 40));
    } else if (a === '--opd-topk') {
      opdTopk = Math.max(8, Math.min(256, Number(argv[++i] || 64)));
    } else if (a === '--opd-max-tokens') {
      opdMaxTokens = Math.max(64, Number(argv[++i] || 512));
    } else if (a === '--opd-lr') {
      opdLr = Math.max(0, Number(argv[++i] || 0));
    } else if (a === '--merge-only') {
      mergeOnly = true;
      resumeAdapter = true;
      merge16bit = true;
    } else if (a === '--resume') resumeAdapter = true;
    else if (a === '--merge' || a === '--merge-16bit') merge16bit = true;
    else if (a === '--export-gguf') exportGguf = argv[++i] || 'q4_k_m';
    else if (a === '--push-to-hub' || a === '--hub-repo' || a === '--repo') pushToHub = argv[++i] || '';
    else if (a === '--push-only') pushOnly = true;
    else if (a === '--lora-only') pushArtifact = 'lora';
    else if (a === '--merged-only') pushArtifact = 'merged';
    else if (a === '--artifact') pushArtifact = String(argv[++i] || 'auto').toLowerCase();
    else if (a === '--public') pushPublic = true;
    else if (a === '--private') pushPublic = false;
    else if (a === '--sft-file') {
      sftFile = argv[++i] || sftFile;
      sftFileExplicit = true;
    } else if (a === '--dpo-file') {
      dpoFile = argv[++i] || dpoFile;
      dpoFileExplicit = true;
    } else if (a === '--effort' || a === '--reasoning-effort') {
      reasoningEffort = String(argv[++i] || '').trim();
      effortExplicit = true;
    } else if (a === '--include-tags' || a === '--only-tags') {
      const v = argv[++i] || '';
      includeTags = includeTags ? `${includeTags},${v}` : v;
    } else if (a === '--exclude-tags' || a === '--skip-tags') {
      const v = argv[++i] || '';
      excludeTags = excludeTags ? `${excludeTags},${v}` : v;
    } else if (a === '--cot') {
      cotMode = String(argv[++i] || 'strip').toLowerCase() === 'keep' ? 'keep' : 'strip';
      cotExplicit = true;
    } else if (a === '--keep-cot' || a === '--keep-think') {
      cotMode = 'keep';
      cotExplicit = true;
    } else if (a === '--strip-cot' || a === '--strip-think' || a === '--no-think') {
      cotMode = 'strip';
      cotExplicit = true;
    } else if (a === '--no-dpo') {
      noDpo = true;
      dpoFile = '';
    } else if (a === '--plain' || a === '--no-tui') noTui = true;
    else if (a === '--dry-run') dryRun = true;
    else if (!a.startsWith('-')) positionals.push(a);
  }

  if (positionals[0] && modelRaw === 'inkling-2-mini') modelRaw = positionals[0];
  if (positionals[1] && !adapterExplicit) adapterExplicit = positionals[1];

  const baseModel = resolveHfModelId(modelRaw);
  const spec = getModelSpec(baseModel);
  const adapterName = adapterExplicit || defaultForgeAdapterName(baseModel);
  const gpu = gpuExplicit || spec.defaultTrainGpu || 'RTX-PRO-6000';
  if (!effortExplicit) {
    reasoningEffort = spec.defaultReasoningEffort || 'low';
  }

  // Non-base `ricursiveAI/Ripple-65B-Preview` (`ripple_instruct`) surgical post-train defaults:
  // preserve its `<think>...</think>` RL circuit (`--cot keep`), gentler `5e-5` LR, `r=32`, `16k` ctx,
  // and auto-select the curated `sft_instruct.jsonl` slice when present!
  if (spec.family === 'ripple_instruct') {
    if (!cotExplicit) cotMode = 'keep';
    if (!lrExplicit) learningRate = 5e-5;
    if (!rankExplicit) loraRank = 32;
    if (!ctxExplicit) maxSeqLength = 16384;
    const tx64Candidate = path.join(dataDir, 'sft_tx_64ctx.jsonl');
    const instructCandidate = path.join(dataDir, 'sft_instruct.jsonl');
    if (!sftFileExplicit) {
      if (maxSeqLength >= 32768 && fs.existsSync(tx64Candidate)) {
        sftFile = tx64Candidate;
      } else if (fs.existsSync(instructCandidate)) {
        sftFile = instructCandidate;
      }
    }
  } else if (spec.family === 'muse_glimmer') {
    // 30B `Muse-Glimmer-1.5-30B` `v2` surgical BF16 LoRA defaults (`1xB200`):
    //   - Rank-32 BF16 (`alpha/r = 1.0`), `--cot keep` (`to=self<|message|>...<|eom|>`), `effort=xhigh` (`512`), `lr=8e-6`, `32k` ctx.
    //   - Defaults to pure SFT/RFT (`noDpo = true`) unless DPO is explicitly requested (`--dpo-only`, `--dpo-steps`,
    //     `--gentle-dpo`, or `--dpo-file`), and prefers `dpo_onpolicy.jsonl` over off-policy synthetic `dpo_pairs.jsonl`!
    if (!cotExplicit) cotMode = 'keep';
    if (!lrExplicit) learningRate = 8e-6;
    if (!rankExplicit) loraRank = 32;
    if (!ctxExplicit) maxSeqLength = 32768;
    if (loadIn4bitMode === 'auto') loadIn4bitMode = 'false';
    if (!sftFileExplicit) {
      // Prefer curated Glimmer multi-source mixes & pure on-policy RFT winners BEFORE single-stratum
      // `eval_sweep/ultraterminal/ut_sft_trajectories.jsonl` (159 `knowledge_work`-only rows) so running
      // `forge train` without `--sft-file` never silently shadows freshly harvested RFT/hardfull mixes!
      const mgCandidates = [
        path.join(dataDir, 'sft_glimmer_v5_branch.jsonl'),
        path.join(dataDir, 'sft_glimmer_v2_mix.jsonl'),
        path.join(dataDir, 'sft_onpolicy_rft.jsonl'),
        path.join(dataDir, 'sft_onpolicy_rft_v7.jsonl'),
        path.join(process.cwd(), 'eval_sweep', 'ultraterminal', 'ut_sft_hardfull_v3_winners.jsonl'),
        path.join(process.cwd(), 'eval_sweep', 'ultraterminal', 'ut_sft_trajectories.jsonl'),
        path.join(dataDir, 'ut_sft_trajectories.jsonl'),
        path.join(dataDir, 'sft_trajectories.jsonl'),
      ];
      const foundMg = mgCandidates.find((p) => fs.existsSync(p) && fs.statSync(p).size > 0);
      if (foundMg) sftFile = foundMg;
    }
    const explicitDpoOptIn = dpoFileExplicit || dpoOnly || dpoStepsExplicit || gentleDpo;
    if (!explicitDpoOptIn) {
      noDpo = true;
      dpoFile = '';
    } else if (!dpoFileExplicit) {
      const onPolicyDpo = path.join(dataDir, 'dpo_onpolicy.jsonl');
      if (fs.existsSync(onPolicyDpo) && fs.statSync(onPolicyDpo).size > 0) {
        dpoFile = onPolicyDpo;
      }
    }
  } else if (spec.family === 'deepseek_frontier') {
    // 763B `DeepSeek-V4.1-Flash-1214` Stage-1 Agentic SFT defaults (`ds1214_agent.md` §6.1–6.2):
    // Rank-32 BF16 LoRA on MLA + dense/shared-expert linears across `4xB200`, `--cot keep`, `lr=1.5e-5`, `32k` ctx.
    if (!cotExplicit) cotMode = 'keep';
    if (!lrExplicit) learningRate = 1.5e-5;
    if (!rankExplicit) loraRank = 32;
    if (!ctxExplicit) maxSeqLength = 32768;
    if (loadIn4bitMode === 'auto') loadIn4bitMode = 'false';
    if (!sftFileExplicit) {
      const dsCandidates = [
        path.join(process.cwd(), 'eval_sweep', 'ds1214_agent_sft_v1.jsonl'),
        path.join(dataDir, 'ds1214_agent_sft_v1.jsonl'),
      ];
      const foundDs = dsCandidates.find((p) => fs.existsSync(p));
      if (foundDs) sftFile = foundDs;
    }
  }

  if (resumeAdapter && !fromAdapter && smokeSteps > 0 && addSteps === 0) {
    addSteps = smokeSteps;
    smokeSteps = 0;
  }
  if (gentleDpo) {
    if (!dpoLrExplicit) dpoLr = 4e-7;
    if (!dpoBetaExplicit) dpoBeta = 0.5;
    if (!dpoMaxMarginExplicit) dpoMaxMargin = 0.85;
    if (!dpoRpoAlphaExplicit) dpoRpoAlpha = 0.35;
    if (!dpoLabelSmoothingExplicit) dpoLabelSmoothing = 0.15;
    if (!dpoStepsExplicit) dpoSteps = 8;
    noHesitantDpo = true;
  }
  if (fromAdapter) {
    resumeAdapter = true;
    // Automatically blend 35% general/sovereign replay whenever branching `--from-adapter` with `--include-tags`
    // so narrow tag bursts never overfit or erode general prose/reasoning fluency!
    if (includeTags && !replayRatioExplicit && !dpoOnly && !mergeOnly && !inspectOnly && !cacheOnly) {
      replayRatio = 0.35;
    }
  }

  return {
    home,
    model: baseModel,
    baseModel,
    adapterName,
    fromAdapter,
    mergedName,
    gpu,
    loraRank,
    maxSeqLength,
    numEpochs,
    learningRate,
    loadIn4bitMode,
    inspectOnly,
    cacheOnly,
    pushOnly,
    pushArtifact,
    pushPublic,
    probeEvery,
    probePrompts,
    probeMaxTokens,
    smokeSteps,
    addSteps,
    gradAccum,
    dpoOnly,
    opdSelf,
    opdOnly,
    opdSteps,
    opdTopk,
    opdMaxTokens,
    opdLr,
    mergeOnly,
    sftOnlyBackup,
    dpoBeta,
    dpoLr,
    dpoMaxMargin,
    dpoLossType,
    dpoLabelSmoothing,
    dpoRpoAlpha,
    dpoSteps,
    gentleDpo,
    noHesitantDpo,
    replayRatio,
    resumeAdapter,
    merge16bit,
    exportGguf,
    pushToHub,
    includeTags,
    excludeTags,
    cotMode,
    reasoningEffort,
    sftFile,
    dpoFile: noDpo ? '' : dpoFile,
    noDpo: noDpo || !dpoFile,
    noTui,
    dryRun,
  };
}

export function formatForgeDryRunSummary(ctl) {
  const { cmd, args } = ctl.buildModalSpawnSpec({ includeJobId: false });
  const targetMergedLabel =
    ctl.mergedName || (ctl.sftOnlyBackup ? `${ctl.adapterName}_sft_only` : ctl.adapterName);
  const modeTag = ctl.pushOnly
    ? ` [CPU HF HUB UPLOAD ONLY (${ctl.pushArtifact.toUpperCase()}) — $0 GPU]`
    : ctl.cacheOnly
      ? ' [CPU WEIGHT CACHE PRE-STAGE ONLY — $0 GPU]'
      : ctl.inspectOnly
        ? ' [PREFLIGHT ARCH + LoRA + TEMPLATE INSPECT ONLY — 0 STEPS]'
        : ctl.mergeOnly
          ? ' [MERGE ONLY]'
          : ctl.addSteps > 0
            ? ` (+${ctl.addSteps} burst steps)`
            : ctl.smokeSteps > 0
              ? ` (${ctl.smokeSteps} steps)`
              : ` (${ctl.numEpochs} epoch)`;
  const sftDesc =
    ctl.mergeOnly || ctl.dpoOnly || ctl.cacheOnly || ctl.pushOnly
      ? '(skipped)'
      : fs.existsSync(ctl.sftFile)
        ? `${ctl.sftFile} (${(fs.statSync(ctl.sftFile).size / (1024 * 1024)).toFixed(2)} MB)`
        : `${ctl.sftFile} (not generated yet — run \`baffle forge dataset\`)`;
  const dpoDesc =
    ctl.mergeOnly || ctl.inspectOnly || ctl.cacheOnly || ctl.pushOnly
      ? '(none needed)'
      : ctl.dpoFile && fs.existsSync(ctl.dpoFile)
        ? `${ctl.dpoFile} (${(fs.statSync(ctl.dpoFile).size / (1024 * 1024)).toFixed(2)} MB)`
        : 'none';
  return (
    `Baffle Forge LoRA SFT + DPO Trainer\n` +
    `  Base Model : ${ctl.baseModel} (family=${getModelSpec(ctl.baseModel).family || 'auto'}, 4bit=${ctl.loadIn4bitMode})\n` +
    `  Adapter    : /cache/loras/${ctl.adapterName}${ctl.fromAdapter ? ` (branched from /cache/loras/${ctl.fromAdapter}/sft_final_backup!)` : ctl.sftOnlyBackup ? '/sft_final_backup [UNWRAP DPO -> SFT-ONLY]' : ''} (rank=${ctl.loraRank}, maxSeq=${ctl.maxSeqLength}, lr=${ctl.learningRate}${ctl.gradAccum > 0 ? `, gradAccum=${ctl.gradAccum}` : ''})\n` +
    `  GPU        : ${ctl.pushOnly ? 'CPU-8core' : ctl.gpu}${modeTag}${ctl.resumeAdapter ? ' [RESUME]' : ''}${ctl.dpoOnly ? ` [DPO-ONLY · loss=${ctl.dpoLossType} · smooth=${ctl.dpoLabelSmoothing} · rpo=${ctl.dpoRpoAlpha} · beta=${ctl.dpoBeta} · lr=${ctl.dpoLr} · maxMargin=${ctl.dpoMaxMargin}${ctl.noHesitantDpo ? ' · syntax-only' : ''}]` : ''}${ctl.opdSelf ? ` [SELF-OPD${ctl.opdOnly ? '-ONLY' : ''} · topK=${ctl.opdTopk} · steps=${ctl.opdSteps || ctl.smokeSteps || 40} · maxTok=${ctl.opdMaxTokens}]` : ''}\n` +
    `  Exports    : merge16bit=${ctl.merge16bit} (-> /cache/merged/${targetMergedLabel}) · gguf=${ctl.exportGguf || 'none'}${ctl.pushToHub ? ` · hub=${ctl.pushToHub} (${ctl.pushPublic ? 'public' : 'private'})` : ''}\n` +
    `  SFT Data   : ${sftDesc}\n` +
    `  DPO Data   : ${dpoDesc}\n` +
    (ctl.includeTags || ctl.excludeTags
      ? `  Tag Filter : include=[${ctl.includeTags || '*'}] · exclude=[${ctl.excludeTags || 'none'}]${ctl.replayRatio > 0 ? ` · replayRatio=${ctl.replayRatio}` : ''}\n`
      : '') +
    `  CoT Policy : ${ctl.cotMode} · effort=${ctl.reasoningEffort} (stored \`reasoning_content\` ${
      ctl.cotMode === 'keep'
        ? getModelSpec(ctl.baseModel).family === 'muse_glimmer'
          ? 'rendered in native `to=self<|message|>...<|eom|>` channel'
          : 'wrapped in <think>...</think>'
        : 'filtered out at train time'
    })\n` +
    `  In-Loop Probe : ${
      ctl.probeEvery > 0
        ? `every ${ctl.probeEvery} steps · ${ctl.probePrompts} held-out prompts · ${ctl.probeMaxTokens} max tokens [zero-gradient, structural subset of \`forge eval\`]`
        : 'disabled (--probe-every N to enable)'
    }\n` +
    `  Command    : ${cmd} ${args.join(' ')}\n`
  );
}

export class ForgeTrainController extends EventEmitter {
  constructor(opts = {}) {
    super();
    const home = opts.home || resolveBaffleHome();
    const dataDir = opts.dataDir || path.join(home, 'forge_data');
    this.baseModel = resolveHfModelId(opts.model || opts.baseModel || 'inkling-2-mini');
    const modelSpec = getModelSpec(this.baseModel);
    this.adapterName = opts.adapterName || defaultForgeAdapterName(this.baseModel);
    this.jobId = opts.jobId || makeForgeJobId(this.adapterName);
    this.gpu = opts.gpu || modelSpec.defaultTrainGpu || 'rtx-pro-6000';
    this.reasoningEffort = String(opts.reasoningEffort || modelSpec.defaultReasoningEffort || 'low').trim();
    this.loraRank = Number(opts.loraRank || 16);
    this.maxSeqLength = Number(opts.maxSeqLength || 8192);
    this.numEpochs = Number(opts.numEpochs || 1);
    this.learningRate = Number(opts.learningRate || 1e-4);
    this.loadIn4bitMode = opts.loadIn4bitMode || 'auto';
    this.inspectOnly = Boolean(opts.inspectOnly);
    this.cacheOnly = Boolean(opts.cacheOnly);
    this.pushOnly = Boolean(opts.pushOnly);
    this.pushArtifact = String(opts.pushArtifact || 'auto').toLowerCase();
    this.pushPublic = Boolean(opts.pushPublic);
    this.smokeSteps = Number(opts.smokeSteps || 0);
    this.probeEvery = Number(opts.probeEvery || 0);
    this.probePrompts = Number(opts.probePrompts || 4);
    this.probeMaxTokens = Number(opts.probeMaxTokens || 256);
    this.addSteps = Number(opts.addSteps || 0);
    this.gradAccum = Math.max(0, Number(opts.gradAccum || 0));
    this.dpoOnly = Boolean(opts.dpoOnly);
    this.opdSelf = Boolean(opts.opdSelf || opts.opdOnly || Number(opts.opdSteps || 0) > 0);
    this.opdOnly = Boolean(opts.opdOnly);
    this.opdSteps = Math.max(0, Number(opts.opdSteps || 0));
    this.opdTopk = Math.max(8, Number(opts.opdTopk || 64));
    this.opdMaxTokens = Math.max(64, Number(opts.opdMaxTokens || 512));
    this.opdLr = Math.max(0, Number(opts.opdLr || 0));
    this.mergeOnly = Boolean(opts.mergeOnly);
    this.sftOnlyBackup = Boolean(opts.sftOnlyBackup);
    this.fromAdapter = opts.fromAdapter || '';
    this.mergedName = opts.mergedName || '';
    this.dpoBeta = Number(opts.dpoBeta || 0.35);
    this.dpoLr = Number(opts.dpoLr || 2e-6);
    this.dpoMaxMargin = opts.dpoMaxMargin !== undefined ? Number(opts.dpoMaxMargin) : 1.5;
    this.dpoLossType = String(opts.dpoLossType || 'robust').toLowerCase();
    this.dpoLabelSmoothing = opts.dpoLabelSmoothing !== undefined ? Number(opts.dpoLabelSmoothing) : 0.1;
    this.dpoRpoAlpha = opts.dpoRpoAlpha !== undefined ? Number(opts.dpoRpoAlpha) : 0.1;
    this.dpoSteps = Number(opts.dpoSteps || 0);
    this.noHesitantDpo = Boolean(opts.noHesitantDpo);
    this.resumeAdapter = Boolean(
      opts.resumeAdapter || this.addSteps > 0 || this.mergeOnly || this.sftOnlyBackup || this.fromAdapter,
    );
    this.merge16bit = Boolean(opts.merge16bit || this.mergeOnly);
    this.exportGguf = opts.exportGguf || '';
    this.pushToHub = opts.pushToHub || '';
    this.includeTags = opts.includeTags || '';
    this.excludeTags = opts.excludeTags || '';
    this.replayRatio = Number(opts.replayRatio || 0);
    this.cotMode = opts.cotMode === 'keep' ? 'keep' : 'strip';
    this.sftFile = opts.sftFile || path.join(dataDir, 'sft_trajectories.jsonl');
    this.dpoFile = opts.noDpo ? '' : opts.dpoFile !== undefined ? opts.dpoFile : path.join(dataDir, 'dpo_pairs.jsonl');
    this.home = home;
    this.vault = opts.vault || null;

    this.jobDir = path.join(home, 'forge_jobs', this.jobId);
    this.proc = null;
    this.modalAppId = null;
    this.state = 'idle'; // 'idle' | 'starting' | 'running' | 'paused' | 'stopping' | 'done' | 'error'
    this.stage = 'init';
    this.paused = false;
    this.lrScale = 1.0;
    this.gpuInfo = null;
    this.modelInfo = null;
    this.sftTicks = [];
    this.dpoTicks = [];
    this.opdTicks = [];
    this.probeTicks = [];
    this.logs = [];
    this.doneMeta = null;
    this.error = null;
  }

  snapshot() {
    // `dpo_train` / `opd_train` flip BEFORE the first telemetry tick lands, so fall back cleanly to prior phase ticks.
    const opdActive = this.stage.startsWith('opd') || (this.opdTicks.length && this.state !== 'idle');
    const dpoActive = this.stage.startsWith('dpo') || (this.dpoTicks.length && this.state !== 'idle');
    const activeTicks =
      opdActive && this.opdTicks.length
        ? this.opdTicks
        : dpoActive && this.dpoTicks.length
          ? this.dpoTicks
          : this.sftTicks;
    const latest = activeTicks[activeTicks.length - 1] || null;
    const lastAnyTick =
      this.opdTicks[this.opdTicks.length - 1] ||
      this.dpoTicks[this.dpoTicks.length - 1] ||
      this.sftTicks[this.sftTicks.length - 1] ||
      null;
    return {
      jobId: this.jobId,
      adapterName: this.adapterName,
      baseModel: this.baseModel,
      gpu: this.gpu,
      loraRank: this.loraRank,
      maxSeqLength: this.maxSeqLength,
      smokeSteps: this.smokeSteps,
      resumeAdapter: this.resumeAdapter,
      merge16bit: this.merge16bit,
      exportGguf: this.exportGguf,
      state: this.state,
      stage: this.stage,
      paused: this.paused,
      lrScale: this.lrScale,
      modalAppId: this.modalAppId,
      gpuInfo: this.gpuInfo,
      modelInfo: this.modelInfo,
      sftTicks: this.sftTicks,
      dpoTicks: this.dpoTicks,
      probeTicks: this.probeTicks,
      latestProbe: this.probeTicks[this.probeTicks.length - 1] || null,
      latestTick: latest,
      lastAnyTick,
      logs: this.logs,
      doneMeta: this.doneMeta,
      error: this.error,
      jobDir: this.jobDir,
    };
  }

  #pushLog(rawLine) {
    const clean = String(rawLine || '').replace(ANSI_RE, '').replace(/\r/g, '').trim();
    if (!clean || clean.includes('DeprecationWarning') || clean.includes('WindowsSelectorEventLoopPolicy')) return;
    // Drop pure Rich box-drawing borders so logs stay crisp
    if (/^[│┌┐└┘├┤─\s]+$/.test(clean)) return;
    const appM = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(clean);
    if (appM && !this.modalAppId) {
      this.modalAppId = appM[1];
      trackModalAppId(this.modalAppId);
      try {
        fs.mkdirSync(this.jobDir, { recursive: true });
        fs.writeFileSync(path.join(this.jobDir, 'modal_app_id.txt'), `${this.modalAppId}\n`);
      } catch {
        /* ignore */
      }
    }
    try {
      fs.mkdirSync(this.jobDir, { recursive: true });
      fs.appendFileSync(path.join(this.jobDir, 'console.log'), `${clean}\n`);
    } catch {
      /* ignore */
    }
    this.logs = [...this.logs.slice(-24), clean];
    this.emit('log', clean);
    this.emit('update', this.snapshot());
  }

  #handleEvent(ev) {
    try {
      fs.mkdirSync(this.jobDir, { recursive: true });
      fs.appendFileSync(path.join(this.jobDir, 'telemetry.jsonl'), JSON.stringify(ev) + '\n');
    } catch {
      /* non-fatal */
    }

    if (ev.event === 'stage') {
      this.stage = ev.stage || this.stage;
      if (ev.stage === 'paused') {
        this.paused = true;
        this.state = 'paused';
      } else if (ev.stage?.endsWith('_resumed')) {
        this.paused = false;
        this.state = 'running';
      } else if (this.state === 'starting') {
        this.state = 'running';
      }
      if (ev.stage === 'gpu_online') {
        this.gpuInfo = { name: ev.gpu, vramGiB: ev.vram_total_gib, hourlyUsd: ev.hourly_usd };
      } else if (ev.stage === 'model_loaded') {
        this.modelInfo = {
          loadSec: ev.load_sec,
          reservedGiB: ev.vram_reserved_gib,
          trainableParams: ev.trainable_params,
          totalParams: ev.total_params,
          resumed: ev.resumed,
        };
      } else if (ev.stage === 'sft_train') {
        this.#pushLog(
          `▶ SFT: ${ev.rows} rows · step ${ev.start_step} -> ${ev.target_steps} · micro=${ev.micro_batch_size}×accum=${ev.grad_accum}`,
        );
      } else if (ev.stage === 'dpo_train') {
        const wNote = ev.weight_summary?.meanWeight ? ` (meanW=${ev.weight_summary.meanWeight})` : '';
        const lossTag = ev.loss_type ? `loss=${ev.loss_type}` : 'loss=robust';
        const smTag = ev.label_smoothing !== undefined ? ` · smooth=${ev.label_smoothing}` : '';
        this.#pushLog(
          `▶ Robust DPO [${lossTag}${smTag}]: ${ev.pairs} pairs${wNote} · steps=${ev.target_steps ?? '—'} · beta=${ev.beta} · lr=${ev.dpo_lr} · maxMargin=${ev.max_margin}`,
        );
      } else if (ev.stage === 'opd_train') {
        this.#pushLog(
          `▶ Hindsight Self-OPD [topK=${ev.topk} · dualAdapter=${ev.dual_adapter}]: ${ev.tasks} tasks · steps=${ev.target_steps} · lr=${ev.opd_lr}`,
        );
      } else if (ev.stage === 'dpo_margin_guard_stop') {
        this.#pushLog(
          `✓ Robust DPO margin guard: EMA margin ${ev.margin_ema} >= cap ${ev.cap} at step ${ev.step} ` +
            `(chosenEMA=${ev.chosen_reward_ema ?? '—'}) — stopping DPO cleanly`,
        );
      } else if (ev.stage === 'dpo_chosen_drift_guard_stop') {
        this.#pushLog(
          `✓ Robust DPO chosen-anchor guard: chosenEMA ${ev.chosen_reward_ema} drifted negative at step ${ev.step} ` +
            `with marginEMA=${ev.margin_ema} — stopping DPO to preserve SFT fluency`,
        );
      } else if (ev.stage === 'sft_preflight') {
        this.#pushLog(
          (ev.ok ? '✓' : '✗') + ' SFT preflight: ' + ev.rows_checked + ' rows · status=' + JSON.stringify(ev.row_status) +
            ' · supervised=' + ev.supervised_tokens + ' tok · missing stop=' + ev.rows_missing_stop_token +
            (ev.problem ? ' · ' + ev.problem : ''),
        );
      } else if (ev.stage === 'sft_preflight_skipped') {
        this.#pushLog('⚠ SFT preflight skipped: ' + ev.reason);
      } else if (ev.stage === 'response_loss_mask_enabled') {
        this.#pushLog(
          '✓ SFT masks + weights: ' + ev.rows_trained + '/' + ev.rows_in + ' rows · status=' + JSON.stringify(ev.row_status),
        );
      } else if (ev.stage === 'response_loss_mask_failed') {
        this.#pushLog('✗ SFT masking failed, stopping: ' + ev.reason);
      } else if (ev.stage === 'stopped_early_saving') {
        this.#pushLog(`⏹ Stop requested at ${ev.phase} step ${ev.step} — saving & committing adapter…`);
      }
    } else if (ev.event === 'telemetry') {
      this.state = 'running';
      this.stage = ev.phase === 'dpo' ? 'dpo_train' : ev.phase === 'opd' ? 'opd_train' : 'sft_train';
      if (ev.phase === 'dpo') this.dpoTicks = [...this.dpoTicks, ev];
      else if (ev.phase === 'opd') this.opdTicks = [...this.opdTicks, ev];
      else this.sftTicks = [...this.sftTicks, ev];
    } else if (ev.event === 'probe') {
      this.probeTicks = [...this.probeTicks, ev];
      if (ev.error) {
        this.#pushLog(`⚠ Probe failed at ${ev.phase} step ${ev.step}: ${ev.error}`);
      } else {
        const pct = (x) => (typeof x === 'number' ? `${Math.round(x * 100)}%` : '—');
        const splitTag =
          typeof ev.thinking_ok_rate === 'number' || typeof ev.non_thinking_ok_rate === 'number'
            ? ` [think=${pct(ev.thinking_ok_rate)} zeroCoT=${pct(ev.non_thinking_ok_rate)}]`
            : '';
        this.#pushLog(
          `◆ Probe @${ev.phase} step ${ev.step}: protocol=${pct(ev.protocol_ok_rate)}${splitTag} ` +
            `payload=${pct(ev.payload_ok_rate)} sentinel=${pct(ev.sentinel_ok_rate)} (n=${ev.n}, ${ev.probe_ms}ms)`,
        );
      }
    } else if (ev.event === 'checkpoint_saved') {
      this.#pushLog(`✓ Saved mid-run checkpoint (${ev.phase} step ${ev.step}) -> ${ev.path}`);
    } else if (ev.event === 'control_ack') {
      if (ev.lr_scale) this.lrScale = ev.lr_scale;
      this.#pushLog(`✓ Applied live control: ${ev.action} = ${ev.lr_scale ?? ''}`);
    } else if (ev.event === 'done') {
      this.doneMeta = ev;
      this.state = 'done';
      this.stage = 'done';
      try {
        fs.writeFileSync(path.join(this.jobDir, 'meta.json'), JSON.stringify(ev, null, 2) + '\n');
      } catch {
        /* ignore */
      }
    }
    this.emit('event', ev);
    this.emit('update', this.snapshot());
  }

  buildModalSpawnSpec({ includeJobId = true } = {}) {
    const runner = resolveModalRunner();
    const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? TRAINER_SCRIPT : x));
    const skipData = this.mergeOnly || this.inspectOnly || this.cacheOnly || this.pushOnly;
    const args = [
      ...(runner.prefixArgs[0] === '-m' && includeJobId ? ['-W', 'ignore'] : []),
      ...modalArgs,
      ...(includeJobId ? ['--job-id', this.jobId] : []),
      '--base-model',
      this.baseModel,
      ...((!skipData || this.inspectOnly) && this.sftFile && fs.existsSync(this.sftFile) ? ['--sft-file', this.sftFile] : []),
      ...(!skipData && this.dpoFile && fs.existsSync(this.dpoFile) ? ['--dpo-file', this.dpoFile] : []),
      '--adapter-name',
      this.adapterName,
      '--gpu',
      this.gpu,
      '--lora-rank',
      String(this.loraRank),
      '--max-seq-length',
      String(this.maxSeqLength),
      '--num-epochs',
      String(this.numEpochs),
      ...(this.learningRate !== 1e-4 ? ['--learning-rate', String(this.learningRate)] : []),
      ...(this.loadIn4bitMode && this.loadIn4bitMode !== 'auto'
        ? ['--load-in-4bit-mode', this.loadIn4bitMode]
        : []),
      ...(this.inspectOnly ? ['--inspect-only'] : []),
      ...(this.cacheOnly ? ['--cache-only'] : []),
      ...(this.probeEvery > 0
        ? [
            '--probe-every',
            String(this.probeEvery),
            '--probe-prompts',
            String(this.probePrompts),
            '--probe-max-tokens',
            String(this.probeMaxTokens),
          ]
        : []),
      ...(this.smokeSteps > 0 ? ['--smoke-steps', String(this.smokeSteps)] : []),
      ...(this.addSteps > 0 ? ['--add-steps', String(this.addSteps)] : []),
      ...(this.gradAccum > 0 ? ['--grad-accum', String(this.gradAccum)] : []),
      ...(this.dpoOnly ? ['--dpo-only'] : []),
      ...(this.opdSelf ? ['--opd-self'] : []),
      ...(this.opdOnly ? ['--opd-only'] : []),
      ...(this.opdSteps > 0 ? ['--opd-steps', String(this.opdSteps)] : []),
      ...(this.opdSelf && this.opdTopk !== 64 ? ['--opd-topk', String(this.opdTopk)] : []),
      ...(this.opdSelf && this.opdMaxTokens !== 512 ? ['--opd-max-tokens', String(this.opdMaxTokens)] : []),
      ...(this.opdSelf && this.opdLr > 0 ? ['--opd-lr', String(this.opdLr)] : []),
      ...(this.mergeOnly ? ['--merge-only'] : []),
      ...(this.sftOnlyBackup ? ['--sft-only-backup'] : []),
      ...(this.fromAdapter ? ['--from-adapter', this.fromAdapter] : []),
      ...(this.mergedName ? ['--merged-name', this.mergedName] : []),
      '--dpo-beta',
      String(this.dpoBeta),
      '--dpo-lr',
      String(this.dpoLr),
      '--dpo-max-margin',
      String(this.dpoMaxMargin),
      '--dpo-loss-type',
      String(this.dpoLossType || 'robust'),
      '--dpo-label-smoothing',
      String(this.dpoLabelSmoothing),
      '--dpo-rpo-alpha',
      String(this.dpoRpoAlpha),
      ...(this.dpoSteps > 0 ? ['--dpo-steps', String(this.dpoSteps)] : []),
      ...(this.noHesitantDpo ? ['--no-hesitant-dpo'] : []),
      ...(this.resumeAdapter ? ['--resume-adapter'] : []),
      ...(this.merge16bit ? ['--merge-16bit'] : []),
      ...(this.exportGguf ? ['--export-gguf', this.exportGguf] : []),
      ...(this.pushToHub ? ['--push-to-hub', this.pushToHub] : []),
      ...(this.pushOnly ? ['--push-only'] : []),
      ...(this.pushArtifact && this.pushArtifact !== 'auto' ? ['--push-artifact', this.pushArtifact] : []),
      ...(this.pushPublic ? ['--push-public'] : []),
      ...(this.includeTags ? ['--include-tags', this.includeTags] : []),
      ...(this.excludeTags ? ['--exclude-tags', this.excludeTags] : []),
      ...(this.replayRatio > 0 ? ['--replay-ratio', String(this.replayRatio)] : []),
      ...(this.cotMode && this.cotMode !== 'strip' ? ['--cot-mode', this.cotMode] : []),
      ...(this.reasoningEffort && this.reasoningEffort !== 'low'
        ? ['--reasoning-effort', this.reasoningEffort]
        : []),
    ];
    return { cmd: runner.cmd, args, runner };
  }

  #discoverHfToken() {
    return discoverLocalHfToken({ vault: this.vault, home: this.home });
  }

  start() {
    if (!this.mergeOnly && !this.dpoOnly && !this.inspectOnly && !this.cacheOnly && !this.pushOnly && !fs.existsSync(this.sftFile)) {
      throw new Error(`Missing ${this.sftFile} — run \`baffle forge dataset\` first.`);
    }
    if (this.dpoOnly && !this.inspectOnly && !this.cacheOnly && !this.pushOnly && (!this.dpoFile || !fs.existsSync(this.dpoFile))) {
      throw new Error(`Missing ${this.dpoFile} — run \`baffle forge dataset\` first.`);
    }
    fs.mkdirSync(this.jobDir, { recursive: true });
    this.state = 'starting';
    this.stage = 'spawning_modal';

    const { cmd, args: fullArgs, runner } = this.buildModalSpawnSpec({ includeJobId: true });
    const hfTok = this.#discoverHfToken();

    if (runner.prefixArgs[0] === '-m') setModalPythonCmd(runner.cmd);
    return new Promise((resolve, reject) => {
      const child = spawn(cmd, fullArgs, {
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          ...(hfTok ? { BAFFLE_HF_TOKEN: hfTok } : {}),
        },
      });
      this.proc = child;
      if (child.pid) trackModalChildPid(child.pid);

      let outBuf = '';
      child.stdout.setEncoding('utf8');
      child.stdout.on('data', (chunk) => {
        outBuf += chunk;
        let nl;
        while ((nl = outBuf.indexOf('\n')) !== -1) {
          const line = outBuf.slice(0, nl).trim();
          outBuf = outBuf.slice(nl + 1);
          if (!line) continue;
          if (line.startsWith('BAFFLE_FORGE_EVENT ')) {
            try {
              this.#handleEvent(JSON.parse(line.slice('BAFFLE_FORGE_EVENT '.length)));
              continue;
            } catch {
              /* fall through to log */
            }
          }
          if (line.startsWith('BAFFLE_FORGE_DONE ')) {
            try {
              const meta = JSON.parse(line.slice('BAFFLE_FORGE_DONE '.length));
              if (!this.doneMeta) this.#handleEvent({ event: 'done', ...meta });
              continue;
            } catch {
              /* ignore */
            }
          }
          this.#pushLog(line);
        }
      });

      child.stderr.setEncoding('utf8');
      child.stderr.on('data', (chunk) => {
        // Split on `\r` as well as `\n` so HuggingFace / Unsloth `tqdm` progress bars (`Fetching 22 files: 86%...`)
        // stream live tick-by-tick instead of buffering silently until download completion!
        for (const ln of chunk.split(/[\r\n]+/)) {
          if (ln.trim()) this.#pushLog(ln);
        }
      });

      child.on('error', (err) => {
        this.state = 'error';
        this.error = err.message;
        this.proc = null;
        this.emit('update', this.snapshot());
        reject(err);
      });

      child.on('close', (code) => {
        if (child.pid) untrackModalChildPid(child.pid);
        this.proc = null;
        if (this.aborted) {
          if (this.modalAppId) untrackModalAppId(this.modalAppId);
          this.state = 'done';
          this.stage = 'aborted';
          this.emit('update', this.snapshot());
          resolve(this.snapshot());
        } else if (code === 0 || this.doneMeta) {
          if (this.modalAppId) untrackModalAppId(this.modalAppId);
          this.state = 'done';
          this.emit('update', this.snapshot());
          resolve(this.doneMeta || this.snapshot());
        } else {
          this.state = 'error';
          this.error = this.error || `Trainer exited with code ${code}`;
          this.emit('update', this.snapshot());
          reject(new Error(this.error));
        }
      });
    });
  }

  async togglePause() {
    const next = !this.paused;
    this.paused = next;
    this.emit('update', this.snapshot());
    return pushForgeControl(this.jobId, { paused: next });
  }

  async saveCheckpoint() {
    this.#pushLog('⏳ Requesting mid-run LoRA checkpoint save on next step…');
    return pushForgeControl(this.jobId, { save_checkpoint: true });
  }

  async scaleLr(factor) {
    const next = Math.max(0.05, Math.min(5.0, Number((this.lrScale * factor).toFixed(3))));
    this.lrScale = next;
    this.emit('update', this.snapshot());
    return pushForgeControl(this.jobId, { lr_scale: next });
  }

  async skipCurrentPhase() {
    this.#pushLog('⏭ Requesting early finish of current phase (proceeding to next phase/save)…');
    return pushForgeControl(this.jobId, { stop_phase: true });
  }

  async stopEarlyAndSave() {
    this.state = 'stopping';
    this.#pushLog('⏹ Stopping early — saving & committing trained LoRA adapter after current step…');
    return pushForgeControl(this.jobId, { stop_early: true, paused: false });
  }

  async hardKill() {
    this.aborted = true;
    this.state = 'stopping';
    this.#pushLog('⏹ Aborting remote Modal Forge app & freeing GPU…');

    if (this.proc?.pid && this.proc.exitCode === null) {
      if (process.platform === 'win32') {
        spawnSync('taskkill', ['/pid', String(this.proc.pid), '/t', '/f'], {
          stdio: 'ignore',
          timeout: 4000,
          windowsHide: true,
        });
      } else {
        try {
          this.proc.kill('SIGTERM');
        } catch {
          /* ignore */
        }
      }
    }

    if (this.proc?.pid) untrackModalChildPid(this.proc.pid);

    // Synchronously guarantee remote Modal teardown BEFORE process exit via `stopModalAppsSync`!
    const runner = resolveModalRunner();
    if (runner.prefixArgs[0] === '-m') {
      const targetId = this.modalAppId;
      this.modalAppId = null;
      stopModalAppsSync({
        pyCmd: runner.cmd,
        appIds: targetId ? [targetId] : [],
        sweepBaffleEphemeral: !targetId,
      });
    }
  }
}