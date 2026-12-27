/**
 * Staged `DFlash2 (k=16)` 1M-Context Path-Clear & Drafter Alignment Controller (`src/forge/dflash.js`).
 *
 * Bridges local `baffle forge pathclear --1m` and `baffle forge dflash <pathclear|train>` to
 * `baffle_modal/forge_dflash.py` (`vllm_nightly_image`, 0 Docker rebuild):
 *   1. Deterministic host-side 1,048,576-token HBM3e budget & config readiness verifier (`computeOneMillionContextReadiness`).
 *   2. `$0`-GPU Modal Volume + `model.safetensors` schema & 1M `max_position_embeddings` patch verifier (`pathclear`).
 *   3. Optional live `1xB300` 1M-context + `DFlash2` vLLM boot & 3-regime acceptance rate diagnostic (`--gpu-probe`).
 *   4. `1xB300` frozen-target hidden-state (`layers [1,20,39,58,77]`) + Top-64 Forward-KL drafter alignment (`train`),
 *      saving `/cache/dflash/<adapter>` (auto-selected by `vllm_runtime.resolve_cached_draft_model_dir`).
 */
import { EventEmitter } from 'node:events';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { resolveBaffleHome } from '../session/bootstrap.js';
import {
  DEFAULT_RIPPLE_INSTRUCT_ADAPTER,
  defaultMaxModelLenForConfig,
  getModelSpec,
  resolveHfModelId,
} from '../baffle/model_specs.js';
import { discoverLocalHfToken, resolveModalRunner } from '../baffle/modal_ephemeral.js';
import {
  setModalPythonCmd,
  trackModalAppId,
  trackModalChildPid,
  untrackModalAppId,
  untrackModalChildPid,
} from '../baffle/modal_reaper.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DFLASH_SCRIPT = path.resolve(HERE, '..', '..', 'baffle_modal', 'forge_dflash.py');

/**
 * Compute deterministic `1xB300` (`267.7 GiB` HBM3e) VRAM & config readiness for running
 * `Ripple-65B-Preview` + `DFlash2 (k=16)` simultaneously at `1,048,576` (`1M`) tokens.
 */
export function computeOneMillionContextReadiness({
  model = 'ripple-65b-preview',
  gpu = '1xb300',
  ctxLen = 1048576,
  lora = DEFAULT_RIPPLE_INSTRUCT_ADAPTER,
} = {}) {
  const resolvedModel = resolveHfModelId(model);
  const spec = getModelSpec(resolvedModel);
  const defaultCtx = defaultMaxModelLenForConfig(resolvedModel, gpu);
  const g = String(gpu || '').toLowerCase();
  const gpuVramGiB = g.includes('2xb300')
    ? 535.4
    : g.includes('b300')
      ? 267.7
      : g.includes('2xb200')
        ? 356.7
        : g.includes('b200')
          ? 178.4
          : 141.0;

  const isMuseGlimmer = spec.family === 'muse_glimmer';
  const numKvHeads = isMuseGlimmer ? 2 : 8;
  const bytesPerTokLayer = 2 * numKvHeads * 128 * 2; // K/V * numKvHeads * 128 head_dim * BF16
  const gib = 1024 ** 3;
  const targetWeightsGiB = isMuseGlimmer ? 55.6 : 121.3;
  const draftWeightsGiB = isMuseGlimmer ? 5.15 : 7.53;
  const targetSwaLayers = isMuseGlimmer ? 39 : 64;
  const targetSwaWindow = isMuseGlimmer ? 2048 : 1024;
  const targetGlobalLayers = isMuseGlimmer ? 13 : 16;
  const draftSwaWindow = isMuseGlimmer ? 2048 : 4096;
  const targetSwaKvGiB = (targetSwaLayers * Math.min(ctxLen, targetSwaWindow) * bytesPerTokLayer) / gib;
  const targetGlobalKvGiB = (targetGlobalLayers * ctxLen * bytesPerTokLayer) / gib;
  const draftSwaKvGiB = (4 * Math.min(ctxLen, draftSwaWindow) * bytesPerTokLayer) / gib;
  const draftGlobalKvGiB = (1 * ctxLen * bytesPerTokLayer) / gib;
  const ropeCacheGiB = (2 * ctxLen * 128 * 4) / gib;

  const total1SeqGiB = Number(
    (
      targetWeightsGiB +
      draftWeightsGiB +
      targetSwaKvGiB +
      targetGlobalKvGiB +
      draftSwaKvGiB +
      draftGlobalKvGiB +
      ropeCacheGiB
    ).toFixed(2),
  );
  const freeHeadroomGiB = Number((gpuVramGiB - total1SeqGiB).toFixed(2));
  const fitsHardware = freeHeadroomGiB >= 24.0;

  return {
    ok: Boolean(fitsHardware && spec.speculativeDraftModel && defaultCtx >= ctxLen),
    targetModel: resolvedModel,
    draftModel: spec.speculativeDraftModel || 'ricursiveAI/Ripple-65B-Preview-DFlash2',
    lora: lora || spec.defaultAdapter || null,
    gpu,
    ctxLen,
    defaultCtxForGpu: defaultCtx,
    draftPositionPatch: {
      stockMaxPositionEmbeddings: 131072,
      stagedNvmeMaxPositionEmbeddings: ctxLen,
      swaWindow: 4096,
      noRopeLayers: [4],
      mechanism: 'align_draft_config_max_position_embeddings (/tmp/draft_model_nvme/config.json)',
    },
    vramBudget: {
      gpuVramGiB,
      targetWeightsGiB,
      draftWeightsGiB,
      targetKvGiB: Number((targetSwaKvGiB + targetGlobalKvGiB).toFixed(2)),
      draftKvGiB: Number((draftSwaKvGiB + draftGlobalKvGiB).toFixed(2)),
      ropeCacheGiB: Number(ropeCacheGiB.toFixed(2)),
      total1SeqGiB,
      freeHeadroomGiB,
      fitsHardware,
    },
  };
}

export function formatOneMillionReadinessReport(rep) {
  const b = rep.vramBudget;
  return [
    `  1M Context + DFlash2 (k=16) Readiness [${rep.gpu.toUpperCase()} · ${rep.ctxLen.toLocaleString()} tok]`,
    `    ${rep.ok ? '✓' : '✗'} Target + Merge  : ${rep.targetModel}${rep.lora ? ` + /cache/merged/${rep.lora}` : ''} (defaultCtx=${rep.defaultCtxForGpu.toLocaleString()})`,
    `    ✓ Spec Drafter    : ${rep.draftModel} (4× SWA-4096 RoPE + 1× NoPE layer 4)`,
    `    ✓ 1M Draft Unlock : ${rep.draftPositionPatch.stockMaxPositionEmbeddings.toLocaleString()} -> ${rep.draftPositionPatch.stagedNvmeMaxPositionEmbeddings.toLocaleString()} via ${rep.draftPositionPatch.mechanism}`,
    `    ${b.fitsHardware ? '✓' : '✗'} HBM3e Footprint : ${b.total1SeqGiB} / ${b.gpuVramGiB} GiB (${b.freeHeadroomGiB} GiB free headroom for CUDA graphs & multi-seq cache)`,
    `        weights=${b.targetWeightsGiB} GiB (65B) + ${b.draftWeightsGiB} GiB (DFlash2) · 1M KV=${b.targetKvGiB} GiB (target 4:1) + ${b.draftKvGiB} GiB (draft 4:1) · RoPE=${b.ropeCacheGiB} GiB`,
  ].join('\n');
}

export function parseForgeDflashArgs(argv = [], { home = resolveBaffleHome() } = {}) {
  const dataDir = path.join(home, 'forge_data');
  let mode = 'pathclear';
  let modelRaw = 'ripple-65b-preview';
  let lora = DEFAULT_RIPPLE_INSTRUCT_ADAPTER;
  let explicitLora = false;
  let draftRepo = 'ricursiveAI/Ripple-65B-Preview-DFlash2';
  let explicitDraftRepo = false;
  let draftCheckpoint = '';
  let outName = '';
  let gpu = '1xb300';
  let explicitGpu = false;
  let ctxLen = 1048576;
  let explicitCtx = false;
  let steps = 200;
  let lr = 2e-5;
  let maxSeqLength = 8192;
  let gradAccum = 4;
  let gpuProbe = false;
  let noTui = false;
  let dryRun = false;
  let json = false;

  const defaultSftCandidates = [
    path.join(dataDir, 'sft_onpolicy_rft_v7.jsonl'),
    path.join(dataDir, 'sft_onpolicy_rft.jsonl'),
    path.join(dataDir, 'sft_onpolicy_rft_v5.jsonl'),
    path.join(dataDir, 'sft_onpolicy_rft_v4.jsonl'),
    path.join(dataDir, 'sft_onpolicy_rft_v3.jsonl'),
    path.join(dataDir, 'sft_tx_64ctx.jsonl'),
    path.join(dataDir, 'sft_instruct.jsonl'),
    path.join(dataDir, 'sft_trajectories.jsonl'),
  ];
  let sftFile = defaultSftCandidates.find((p) => fs.existsSync(p)) || defaultSftCandidates[0];
  let explicitSftFile = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === 'train' || a === 'pathclear' || a === 'inspect') mode = a === 'inspect' ? 'pathclear' : a;
    else if (a === '--train') mode = 'train';
    else if (a === '--pathclear' || a === '--pathclear-1m' || a === '--inspect') mode = 'pathclear';
    else if (a === '-m' || a === '--model') modelRaw = argv[++i] || modelRaw;
    else if (a === '--lora' || a === '--adapter') {
      lora = argv[++i] ?? '';
      explicitLora = true;
    } else if (a === '--base') {
      lora = '';
      explicitLora = true;
    } else if (a === '--draft-repo') {
      draftRepo = argv[++i] || draftRepo;
      explicitDraftRepo = true;
    } else if (a === '--draft-ckpt' || a === '--draft-checkpoint') draftCheckpoint = argv[++i] || '';
    else if (a === '--out-name') outName = argv[++i] || '';
    else if (a === '--sft-file') {
      sftFile = argv[++i] || sftFile;
      explicitSftFile = true;
    }
    else if (a === '--gpu' || a === '--modal') {
      gpu = argv[++i] || gpu;
      explicitGpu = true;
    } else if (a === '--ctx' || a === '--max-model-len') {
      const raw = String(argv[++i] || ctxLen);
      ctxLen = /^\d+[km]$/i.test(raw)
        ? Number(raw.slice(0, -1)) * (raw.toLowerCase().endsWith('m') ? 1048576 : 1024)
        : Number(raw);
      explicitCtx = true;
    } else if (a === '--steps') steps = Math.max(1, Number(argv[++i] || steps));
    else if (a === '--lr') lr = Number(argv[++i] || lr);
    else if (a === '--seq-len' || a === '--max-seq-length') maxSeqLength = Math.max(1024, Number(argv[++i] || maxSeqLength));
    else if (a === '--grad-accum') gradAccum = Math.max(1, Number(argv[++i] || gradAccum));
    else if (a === '--gpu-probe' || a === '--live-probe') gpuProbe = true;
    else if (a === '--plain' || a === '--no-tui') noTui = true;
    else if (a === '--dry-run') dryRun = true;
    else if (a === '--json') json = true;
  }

  const resolvedModel = resolveHfModelId(modelRaw);
  const modelSpec = getModelSpec(resolvedModel);
  const isNonRipple = modelSpec.family && !modelSpec.family.startsWith('ripple');
  if (isNonRipple) {
    if (!explicitDraftRepo && modelSpec.speculativeDraftModel) {
      draftRepo = modelSpec.speculativeDraftModel;
    }
    if (!explicitGpu && modelSpec.defaultServeGpu) {
      gpu = modelSpec.defaultServeGpu;
    }
    if (!explicitCtx) {
      ctxLen = defaultMaxModelLenForConfig(resolvedModel, gpu) || 262144;
    }
    if (!explicitLora) {
      lora = modelSpec.defaultAdapter || '';
    }
    if (!explicitSftFile && modelSpec.family === 'muse_glimmer') {
      const mgDflashCandidates = [
        path.join(dataDir, 'sft_glimmer_v5_branch.jsonl'),
        path.join(dataDir, 'sft_glimmer_v2_mix.jsonl'),
        path.join(dataDir, 'sft_onpolicy_rft.jsonl'),
        path.join(process.cwd(), 'eval_sweep', 'ultraterminal', 'ut_sft_hardfull_v3_winners.jsonl'),
      ];
      const foundMgDf = mgDflashCandidates.find((p) => fs.existsSync(p) && fs.statSync(p).size > 0);
      if (foundMgDf) sftFile = foundMgDf;
    }
  }
  const defaultOutSlug =
    modelSpec.family === 'muse_glimmer' ? 'muse_glimmer_dflash2_aligned' : 'ripple65b_dflash2_aligned';

  return {
    home,
    mode,
    model: resolvedModel,
    lora,
    draftRepo,
    draftCheckpoint,
    outName: outName || lora || defaultOutSlug,
    sftFile,
    gpu,
    ctxLen,
    steps,
    lr,
    maxSeqLength,
    gradAccum,
    gpuProbe,
    noTui,
    dryRun,
    json,
  };
}

export function formatForgeDflashDryRun(cfg) {
  const ready = computeOneMillionContextReadiness({
    model: cfg.model,
    gpu: cfg.gpu,
    ctxLen: cfg.ctxLen,
    lora: cfg.lora,
  });
  const header =
    cfg.mode === 'train'
      ? `Baffle Forge DFlash2 (k=16) Hidden-State & Top-64 KL Alignment [STAGE: TRAIN -> /cache/dflash/${cfg.outName}]`
      : `Baffle Forge DFlash2 (k=16) + 1M Context Path-Clear [STAGE: ${cfg.gpuProbe ? 'CPU + LIVE 1xB300 VLLM PROBE' : '$0 CPU VOLUME & SAFETENSORS CHECK'}]`;
  const lines = [
    header,
    formatOneMillionReadinessReport(ready),
  ];
  if (cfg.mode === 'train') {
    lines.push(
      `  Alignment Spec:`,
      `    SFT Corpus  : ${cfg.sftFile}`,
      `    Schedule    : ${cfg.steps} steps · grad_accum=${cfg.gradAccum} · lr=${cfg.lr} · seq_len=${cfg.maxSeqLength} on Modal ${cfg.gpu.toUpperCase()}`,
      `    Output      : /cache/dflash/${cfg.outName} (auto-attached by ephemeral_vllm.py when --lora ${cfg.outName} is served)`,
    );
  }
  return lines.join('\n') + '\n';
}

export class ForgeDflashController extends EventEmitter {
  constructor(cfg) {
    super();
    this.cfg = cfg;
    this.modalAppId = null;
  }

  buildModalSpawnSpec() {
    const { cfg } = this;
    const runner = cfg.modalRunnerOverride || resolveModalRunner();
    const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? DFLASH_SCRIPT : x));
    const args = [
      ...(runner.prefixArgs[0] === '-m' ? ['-W', 'ignore'] : []),
      ...modalArgs,
      '--mode',
      cfg.mode,
      '--target-model',
      cfg.model,
      '--lora',
      cfg.lora || '',
      '--draft-repo',
      cfg.draftRepo,
      '--ctx-len',
      String(cfg.ctxLen),
      '--gpu',
      cfg.gpu,
    ];
    if (cfg.draftCheckpoint) args.push('--draft-checkpoint', cfg.draftCheckpoint);
    if (cfg.mode === 'pathclear' && cfg.gpuProbe) args.push('--gpu-probe');
    if (cfg.mode === 'train') {
      args.push(
        '--out-name',
        cfg.outName,
        '--sft-file',
        cfg.sftFile,
        '--steps',
        String(cfg.steps),
        '--lr',
        String(cfg.lr),
        '--max-seq-length',
        String(cfg.maxSeqLength),
        '--grad-accum',
        String(cfg.gradAccum),
      );
    }
    return { cmd: runner.cmd, args };
  }

  async run() {
    const { cfg } = this;
    const spec = this.buildModalSpawnSpec();
    if (!cfg.modalRunnerOverride && spec.args.includes('modal')) setModalPythonCmd(spec.cmd);
    const hfTok = discoverLocalHfToken({ home: cfg.home });

    return await new Promise((resolve, reject) => {
      const child = spawn(spec.cmd, spec.args, {
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          ...(hfTok ? { BAFFLE_HF_TOKEN: hfTok, HF_TOKEN: hfTok } : {}),
        },
      });
      if (child.pid) trackModalChildPid(child.pid);
      let resultPayload = null;
      let errBuf = '';

      const onLine = (raw) => {
        const line = raw.trim();
        if (!line) return;
        const appMatch = line.match(/\b(ap-[A-Za-z0-9]{12,})\b/);
        if (appMatch && !this.modalAppId) {
          this.modalAppId = appMatch[1];
          trackModalAppId(this.modalAppId);
        }
        if (line.startsWith('BAFFLE_DFLASH_EVENT ')) {
          try {
            this.emit('event', JSON.parse(line.slice('BAFFLE_DFLASH_EVENT '.length)));
          } catch {
            /* ignore */
          }
          return;
        }
        if (line.startsWith('BAFFLE_DFLASH_PATHCLEAR ')) {
          resultPayload = JSON.parse(line.slice('BAFFLE_DFLASH_PATHCLEAR '.length));
          return;
        }
        if (line.startsWith('BAFFLE_DFLASH_DONE ')) {
          resultPayload = JSON.parse(line.slice('BAFFLE_DFLASH_DONE '.length));
          return;
        }
        this.emit('log', line);
      };

      let outCarry = '';
      child.stdout.on('data', (chunk) => {
        outCarry += chunk.toString('utf8');
        const parts = outCarry.split(/\r?\n/);
        outCarry = parts.pop() || '';
        for (const p of parts) onLine(p);
      });
      child.stderr.on('data', (chunk) => {
        const s = chunk.toString('utf8');
        errBuf = (errBuf + s).slice(-4000);
        for (const p of s.split(/\r?\n/)) onLine(p);
      });
      child.on('error', (err) => {
        if (child.pid) untrackModalChildPid(child.pid);
        if (this.modalAppId) untrackModalAppId(this.modalAppId);
        reject(err);
      });
      child.on('close', (code) => {
        if (outCarry.trim()) onLine(outCarry);
        if (child.pid) untrackModalChildPid(child.pid);
        if (this.modalAppId) untrackModalAppId(this.modalAppId);
        if (code !== 0 && !resultPayload) {
          reject(new Error(`forge_dflash exited ${code}: ${errBuf.trim().slice(-600)}`));
          return;
        }
        resolve(resultPayload || { ok: code === 0 });
      });
    });
  }
}