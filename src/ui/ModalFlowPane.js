/**
 * Unified Ink TUI Studio for Baffle Modal Flows (`src/ui/ModalFlowPane.js`).
 *
 * Provides clean, scrollback-preserving Ink UIs across every Modal GPU/CPU workflow:
 *   - `mode: 'eval'`   : Single-checkpoint & multi-snapshot (`--loras` / `--sweep`) `baffle forge eval`
 *                        with live task-by-task token streaming, running Pass@1 / Reward aggregates,
 *                        live lineage trend table, and collapsible container log viewport.
 *   - `mode: 'bench'`  : `baffle forge bench` multi-model spin-up & decode throughput sweep table.
 *   - `mode: 'dflash'` : `baffle forge dflash <pathclear|train>` 1M readiness, loss sparkline & probe table.
 *   - `mode: 'job'`    : `baffle serve` spin-up & headless E2EE bridge dashboard, `forge rollout`,
 *                        `forge distill`, `forge pathclear --modal-check`, and `forge cache|inspect|push|quantize`.
 */
import { EventEmitter } from 'node:events';
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';
import Spinner from 'ink-spinner';
import { renderSparkline } from './ForgeTrainPane.js';
import { sanitizeTerminalLine, truncateInline } from './TxPane.js';
import { BoostTilesPane, reduceBoostGridState } from './BoostTilesPane.js';

const h = React.createElement;

export function shouldUseModalTui({
  stdout = process.stdout,
  stdin = process.stdin,
  json = false,
  dryRun = false,
  noTui = false,
} = {}) {
  if (json || dryRun || noTui) return false;
  if (/^(1|true|yes)$/i.test(String(process.env.BAFFLE_NO_TUI || '').trim())) return false;
  return Boolean(stdout?.isTTY && stdin?.isTTY);
}

export function formatElapsedClock(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const hCount = Math.floor(m / 60);
  if (hCount > 0) {
    return `${hCount}:${String(m % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }
  return `${m}:${String(s % 60).padStart(2, '0')}`;
}

export function renderProgressBar(done, total, width = 22) {
  const frac = total > 0 ? Math.max(0, Math.min(1, done / total)) : 0;
  const filled = Math.round(frac * width);
  return '█'.repeat(filled) + '░'.repeat(Math.max(0, width - filled));
}

/**
 * Infer human-readable Modal / vLLM execution phase from container log tail.
 */
export function inferModalPhase(logs = []) {
  for (let i = logs.length - 1; i >= 0; i--) {
    const l = logs[i];
    if (/Wrote \d+ token-ID logprob sidecar/i.test(l)) return 'writing token-ID logprob sidecars';
    if (/verifying candidates in V8/i.test(l)) return 'verifying rollouts in V8 CoW sandbox';
    if (/Pass 2:.*Turn-2 CoW recovery/i.test(l)) return 'sampling Turn-2 CoW recovery rollouts';
    if (
      /\d+\/\d+\s+prompts complete|ready in [\d.]+s\s+[—-]\s+running \d+ prompts|Engine \d+:\s*Avg prompt throughput:|Completed \d+\/\d+/i.test(
        l,
      )
    ) {
      return 'sampling batch completions';
    }
    if (/BAFFLE_MODAL_READY|Application startup complete/i.test(l)) return 'E2EE worker ready';
    if (/Uploading (?:merged|lora)|upload_large_folder|pushing_to_hub/i.test(l)) return 'uploading checkpoint to HuggingFace Hub';
    if (/Quantizing layer|NVFP4|MXFP8|quantizing_nvfp4/i.test(l)) return 'quantizing NVFP4 + MXFP8 experts';
    if (/Capturing dflash2 CUDA graphs/i.test(l)) return 'capturing DFlash2 CUDA graphs';
    if (/Capturing CUDA graphs|Graph capturing/i.test(l)) return 'capturing CUDA graphs';
    if (/JIT kernel warmup|Warming up FlashInfer|flashinfer\.jit|Building JIT/i.test(l)) {
      return 'warming JIT attention kernels';
    }
    if (/\[dflash_head\]|\[dflash2_candidate_selector\]/i.test(l)) return 'torch.compile DFlash2 drafter';
    if (/torch\.compile|Compiling a graph|Dynamo bytecode/i.test(l)) return 'torch.compile backbone';
    if (/Loading safetensors|Loading weights|Prefetching checkpoint|model weights loaded/i.test(l)) {
      return 'loading safetensors into HBM';
    }
    if (/Extracting warm JIT/i.test(l)) return 'extracting warm JIT bundle';
    if (/Booting batch teacher|Launching vLLM|Initializing a V1 LLM engine/i.test(l)) return 'starting vLLM engine';
    if (/Staging checkpoint|Staged .* to local NVMe|draft_model_nvme|local_model_nvme|model_nvme/i.test(l)) {
      return 'staging weights to local NVMe';
    }
    if (/Volume reply-ckpt HIT/i.test(l)) return 'rehydrating cached Volume rollouts';
    if (/Dispatching \d+ perturbed|Pass 1: sampling/i.test(l)) return 'launching Modal batch worker';
    if (/Pre-staging \d+ UltraTerminal|Pre-staged \d+\/\d+ UltraTerminal/i.test(l)) {
      return 'pre-staging task bundles ($0 GPU)';
    }
    if (/Pre-caching|Fetching \d+ files|Caching '.*' on CPU/i.test(l)) return 'CPU pre-caching weights ($0 GPU)';
    if (/Created objects\.|Initialized\. View run/i.test(l)) return 'initializing Modal app';
  }
  return 'allocating Modal container';
}

/**
 * Extract structured `{ done, total, label }` progress from tqdm / vLLM / batch logs.
 */
export function extractSubProgress(logs = []) {
  let latestEngineTelem = null;
  for (let i = logs.length - 1; i >= Math.max(0, logs.length - 10); i--) {
    const em =
      /Engine \d+:.*Avg generation throughput:\s*([\d.]+)\s*tokens\/s,\s*Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs/i.exec(
        logs[i],
      );
    if (em) {
      latestEngineTelem = {
        tps: em[1],
        running: Number(em[2]),
        waiting: Number(em[3]),
      };
      break;
    }
  }

  for (let i = logs.length - 1; i >= Math.max(0, logs.length - 8); i--) {
    const l = logs[i];
    // UltraTerminal Harbor pre-stager progress: `Pre-staged 30/75 UltraTerminal task bundles`
    let m = /\bPre-staged\s+(\d+)\s*\/\s*(\d+)\s+UltraTerminal/i.exec(l);
    if (m) {
      return { done: Number(m[1]), total: Number(m[2]), label: `staged ${m[1]}/${m[2]}` };
    }
    // NVMe parallel stager: `Staging checkpoint -> local NVMe: 53.1/120.7 GiB (44%, 5.31 GiB/s)`
    m = /Staging checkpoint -> local NVMe:\s*([\d.]+)\/([\d.]+)\s*GiB\s*\(\d+%,\s*([\d.]+\s*GiB\/s)\)/i.exec(l);
    if (m) {
      return {
        done: Math.round(Number(m[1]) * 10),
        total: Math.max(1, Math.round(Number(m[2]) * 10)),
        label: `${m[1]}/${m[2]} GiB @ ${m[3]}`,
      };
    }
    // tqdm bar: `Loading safetensors checkpoint shards: 52% Completed | 14/27` or `Capturing CUDA graphs (PIECEWISE): 50%|...| 27/54`
    m = /([^:|]+):\s*\d+%(?:\|[^|]*\||[^|]*\|)\s*(\d+)\/(\d+)/.exec(l);
    if (m) {
      const rawTag = m[1].trim();
      const tag = rawTag.length > 36 ? rawTag.slice(-36) : rawTag;
      return { done: Number(m[2]), total: Number(m[3]), label: `${tag} ${m[2]}/${m[3]}` };
    }
  }

  // Sticky batch distill / rollout progress across the full 80-line ring (survives periodic 10s vLLM Engine throughput logs!)
  let totalPrompts = 0;
  for (let i = logs.length - 1; i >= 0; i--) {
    const l = logs[i];
    let m =
      /(\d+)\s*\/\s*(\d+)\s+prompts complete(?:\s*\((\d+)\s*\/\s*(\d+)\s+total,\s*([\d.]+\s*out\s*tok\/s)\))?/i.exec(
        l,
      );
    if (m) {
      const done = m[3] ? Number(m[3]) : Number(m[1]);
      const total = m[4] ? Number(m[4]) : Number(m[2]);
      const rateSuffix = latestEngineTelem
        ? ` · ${latestEngineTelem.tps} tok/s (${latestEngineTelem.running} active${latestEngineTelem.waiting > 0 ? `, ${latestEngineTelem.waiting} queued` : ''})`
        : m[5]
          ? ` · ${m[5]}`
          : '';
      return { done, total, label: `${done}/${total} prompts${rateSuffix}` };
    }
    m = /\bCompleted\s+(\d+)\s*\/\s*(\d+)\b/i.exec(l);
    if (m && !/checkpoint shards/i.test(l)) {
      return { done: Number(m[1]), total: Number(m[2]), label: `${m[1]}/${m[2]} batch` };
    }
    if (!totalPrompts) {
      const rm = /running\s+(\d+)\s+prompts\s*×\s*(\d+)\s+sample/i.exec(l);
      if (rm) totalPrompts = Number(rm[1]);
    }
  }

  if (latestEngineTelem) {
    return {
      done: 0,
      total: totalPrompts || Math.max(1, latestEngineTelem.running + latestEngineTelem.waiting),
      label: `${totalPrompts ? `0/${totalPrompts} prompts · ` : ''}${latestEngineTelem.tps} tok/s (${latestEngineTelem.running} active${latestEngineTelem.waiting > 0 ? `, ${latestEngineTelem.waiting} queued` : ''})`,
    };
  }
  return null;
}

/**
 * Observable store driving `ModalFlowPane` across async Modal lifecycles without prop-drilling.
 */
export function createModalFlowStore(initial = {}) {
  const emitter = new EventEmitter();
  const startedAt = initial.startedAt || Date.now();
  let state = {
    mode: 'job', // 'eval' | 'bench' | 'dflash' | 'ut' | 'job'
    title: 'Baffle Modal Studio',
    subtitle: '',
    status: 'running', // 'running' | 'ready' | 'teardown' | 'done' | 'error'
    phase: 'allocating Modal container',
    gpu: '',
    model: '',
    lora: '',
    ctxLen: null,
    specLabel: '',
    appId: null,
    error: null,
    startedAt,
    logs: [],
    subProgress: null,
    metrics: [], // [{ label, value, color? }]
    // `eval` mode fields
    arm: 'A1',
    suite: 'extended',
    targetIndex: 0,
    targetTotal: 1,
    completedTargets: [], // [{ label, model, lora, spinupSec, rep }]
    taskDone: 0,
    taskTotal: 0,
    activeTask: null, // { id, index, total, bucketTokens, thinkingChars, textChars, preview, ttftMs, tokPerSec, startedAt }
    boostGrid: null,
    taskRows: [],
    // `bench` mode fields
    benchIndex: 0,
    benchTotal: 0,
    benchRows: [],
    // `dflash` mode fields
    dflashTicks: [],
    dflashStage: 'starting',
    dflashReadiness: null,
    dflashRegimes: null,
    // `ut` mode fields (`baffle forge ut-bench` & `--self-test`)
    utSelfTest: false,
    utDone: 0,
    utTotal: 0,
    utActive: null, // { index, total, taskId, stratum, step }
    utRows: [],
    utModelSummaries: [],
    // `bridge` live fields (`baffle serve --headless`)
    bridgeUrl: '',
    hw: null,
    ...initial,
  };

  const emit = () => emitter.emit('change', state);

  return {
    getState: () => state,
    subscribe(fn) {
      emitter.on('change', fn);
      return () => emitter.off('change', fn);
    },
    patch(partial) {
      state = { ...state, ...(typeof partial === 'function' ? partial(state) : partial) };
      emit();
    },
    pushLog(rawLine) {
      const clean = sanitizeTerminalLine(String(rawLine || '')).trim();
      if (!clean) return;
      // Filter noisy Python 3.16 asyncio Windows deprecation warnings so logs stay high-signal
      if (
        clean.includes('WindowsSelectorEventLoopPolicy') ||
        clean.includes('DeprecationWarning:') ||
        clean.startsWith('asyncio.set_event_loop_policy')
      ) {
        return;
      }
      const appM = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(clean);
      const nextLogs = [...state.logs.slice(-79), clean];
      const inferred = inferModalPhase(nextLogs);
      // Never regress from an active execution phase back to `'allocating Modal container'` when periodic
      // runtime logs scroll initial boot markers out of the 80-line ring buffer!
      const nextPhase =
        inferred === 'allocating Modal container' && state.phase && state.phase !== 'allocating Modal container'
          ? state.phase
          : inferred;
      state = {
        ...state,
        appId: state.appId || (appM ? appM[1] : null),
        logs: nextLogs,
        phase: nextPhase,
        subProgress: extractSubProgress(nextLogs),
      };
      emit();
    },
  };
}

function summarizeLiveEvalRows(rows) {
  if (!rows.length) return null;
  const n = rows.length;
  const pass = rows.filter((r) => r.validProtocol).length;
  const payload = rows.filter((r) => r.payloadOk).length;
  const hit = rows.filter((r) => r.replaceExactOk ?? r.reward >= 1.0).length;
  const sent = rows.filter((r) => r.sentinelOk ?? true).length;
  const leaks = rows.filter((r) => r.cotLeak).length;
  const meanR = rows.reduce((a, r) => a + (r.reward || 0), 0) / n;
  const meanTps = rows.reduce((a, r) => a + (r.tokPerSec || 0), 0) / n;
  return {
    passPct: ((pass / n) * 100).toFixed(1),
    payloadPct: ((payload / n) * 100).toFixed(1),
    hitPct: ((hit / n) * 100).toFixed(1),
    sentPct: ((sent / n) * 100).toFixed(1),
    leaks,
    meanR: meanR.toFixed(3),
    meanTps: meanTps.toFixed(1),
  };
}

function EvalBody({ snap, verbose, cols }) {
  const agg = summarizeLiveEvalRows(snap.taskRows);
  const active = snap.activeTask;
  const pct = snap.taskTotal > 0 ? ((snap.taskDone / snap.taskTotal) * 100).toFixed(0) : '0';

  return h(
    Box,
    { flexDirection: 'column', marginTop: 0 },
    snap.targetTotal > 1
      ? h(
          Text,
          { color: 'white' },
          `Sweep   : [${renderProgressBar(snap.targetIndex, snap.targetTotal, 18)}] `,
          h(Text, { bold: true, color: 'cyan' }, `${snap.targetIndex}/${snap.targetTotal}`),
          ` snapshots · current `,
          h(Text, { bold: true, color: 'yellow' }, snap.lora || 'base'),
        )
      : null,
    snap.taskTotal > 0
      ? h(
          Text,
          { color: 'white' },
          `Tasks   : [${renderProgressBar(snap.taskDone, snap.taskTotal, 22)}] `,
          h(Text, { bold: true, color: 'cyan' }, `${snap.taskDone}/${snap.taskTotal}`),
          ` (${pct}%)`,
          agg
            ? ` · Pass@1 ${agg.passPct}% · @NAME ${agg.payloadPct}% · Hit ${agg.hitPct}% · R̄ ${agg.meanR} · ${agg.meanTps} tok/s` +
              (agg.leaks > 0 ? ` · leaks=${agg.leaks}` : '')
            : '',
        )
      : null,
    active
      ? h(
          Box,
          {
            flexDirection: 'column',
            borderStyle: 'single',
            borderColor: 'cyan',
            paddingX: 1,
            marginTop: 0,
          },
          h(
            Text,
            { color: 'cyan' },
            h(Spinner, { type: 'dots' }),
            ` [${active.index}/${active.total}] `,
            h(Text, { bold: true, color: 'white' }, active.id),
            ` (${Math.round((active.bucketTokens || 0) / 1024)}k ctx)`,
            active.ttftMs != null ? ` · TTFT ${active.ttftMs}ms` : ' · prefilling…',
            active.tokPerSec > 0 ? ` · ${active.tokPerSec.toFixed(1)} tok/s` : '',
            ` · 💭 ${active.thinkingChars || 0}ch · out ${active.textChars || 0}ch`,
          ),
          active.preview && !snap.boostGrid
            ? h(Text, { color: 'gray', wrap: 'truncate-end' }, `  ${truncateInline(active.preview, Math.max(40, cols - 10))}`)
            : null,
          snap.boostGrid
            ? h(BoostTilesPane, {
                grid: snap.boostGrid,
                columns: Math.max(72, cols - 6),
                compact: true,
                maxTilesPerPage: 4,
              })
            : null,
        )
      : null,
    snap.taskRows.length > 0
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 0 },
          ...snap.taskRows.slice(snap.targetTotal > 1 ? -6 : -12).map((r, idx) => {
            const actionMatch = r.requireOps === false ? !r.emittedOps : r.emittedOps;
            const ok = r.validProtocol && actionMatch && r.reward >= 1.0 && !r.cotLeak;
            const warn = !ok && r.validProtocol && r.reward >= 0.7;
            const badge = ok ? '✓ PASS' : warn ? '! WARN' : '✗ FAIL';
            const col = ok ? 'green' : warn ? 'yellow' : 'red';
            const ctxK = `${Math.round((r.bucketTokens || 0) / 1024)}k`.padStart(4);
            return h(
              Box,
              { key: `${r.id}-${idx}`, flexDirection: 'column' },
              h(
                Text,
                { wrap: 'truncate-end' },
                '  ',
                h(Text, { color: col, bold: true }, badge),
                `  ${String(r.id).padEnd(36)} ${ctxK}  r=${Number(r.reward).toFixed(2)}  ${String(r.ttftMs + 'ms').padStart(7)}  ${Number(r.tokPerSec).toFixed(1).padStart(5)} t/s`,
              ),
              !ok && r.reasons?.length
                ? h(
                    Text,
                    { color: 'yellow', wrap: 'truncate-end' },
                    `          ↳ ${truncateInline(r.reasons.join('; '), Math.max(40, cols - 16))}`,
                  )
                : null,
              !ok && verbose && r.outputPreview
                ? h(
                    Text,
                    { color: 'gray', wrap: 'truncate-end' },
                    `          raw: ${truncateInline(r.outputPreview, Math.max(40, cols - 18))}`,
                  )
                : null,
            );
          }),
        )
      : null,
    snap.completedTargets.length > 0
      ? h(
          Box,
          { flexDirection: 'column', borderStyle: 'single', borderColor: 'green', paddingX: 1, marginTop: 1 },
          h(
            Text,
            { bold: true, color: 'green' },
            `Lineage Sweep Trend (${snap.completedTargets.length}/${snap.targetTotal} completed)`,
          ),
          h(
            Text,
            { color: 'gray' },
            `${'SNAPSHOT'.padEnd(28)} ${'PASS@1'.padStart(7)} ${'THINK'.padStart(7)} ${'NOCOT'.padStart(7)} ${'@NAME'.padStart(7)} ${'HIT'.padStart(7)} ${'SENT'.padStart(7)} ${'REWARD'.padStart(7)} ${'SPEED'.padStart(9)}`,
          ),
          ...snap.completedTargets.map(( entry, idx ) => {
            const rep = entry.rep;
            const avgTps = rep.rows?.length
              ? (rep.rows.reduce((s, r) => s + (r.tokPerSec || 0), 0) / rep.rows.length).toFixed(1)
              : '0.0';
            const fPct = (v) => (v == null ? '   —   ' : `${Number(v).toFixed(1).padStart(6)}%`);
            return h(
              Text,
              { key: `${entry.label}-${idx}`, color: 'white', wrap: 'truncate-end' },
              `${String(entry.label).slice(0, 28).padEnd(28)} ${fPct(rep.protocolPassAt1)} ${fPct(rep.thinkingPassAt1)} ${fPct(rep.nonThinkingPassAt1)} ${fPct(rep.payloadDisciplineRate)} ${fPct(rep.uniqueReplaceHitRate)} ${fPct(rep.sentinelPreservationRate)} ${Number(rep.meanReward).toFixed(3).padStart(7)} ${(avgTps + ' t/s').padStart(9)}`,
            );
          }),
        )
      : null,
  );
}

function BenchBody({ snap }) {
  return h(
    Box,
    { flexDirection: 'column', marginTop: 0 },
    snap.benchTotal > 0
      ? h(
          Text,
          { color: 'white' },
          `Models  : [${renderProgressBar(snap.benchIndex, snap.benchTotal, 22)}] `,
          h(Text, { bold: true, color: 'cyan' }, `${snap.benchIndex}/${snap.benchTotal}`),
          snap.model ? ` · active ${snap.model} @ ${String(snap.gpu || '').toUpperCase()}` : '',
        )
      : null,
    snap.benchRows.length > 0
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(
            Text,
            { color: 'gray' },
            `  ${'MODEL'.padEnd(36)} ${'GPU'.padEnd(10)} ${'SPINUP'.padStart(8)} ${'TTFT'.padStart(8)} ${'DECODE'.padStart(11)} ${'TOKENS'.padStart(8)}`,
          ),
          ...snap.benchRows.map((r, idx) => {
            if (!r.instantiated) {
              return h(
                Text,
                { key: idx, color: 'red', wrap: 'truncate-end' },
                `  ✗ ${String(r.model).slice(0, 34).padEnd(34)} ${String(r.gpu).padEnd(10)} FAILED: ${r.error || 'no output'}`,
              );
            }
            const hd = r.headline || {};
            const spin = r.spinupTotalMs != null ? `${(r.spinupTotalMs / 1000).toFixed(1)}s` : '—';
            const ttft = hd.ttftMs != null ? `${hd.ttftMs}ms` : '—';
            const dec = hd.decodeTokPerSec != null ? `${hd.decodeTokPerSec} t/s` : '—';
            const tok = hd.outTokens != null ? `${hd.outTokens}${hd.tokensEstimated ? '~' : ''}` : '—';
            return h(
              Text,
              { key: idx, color: 'green', wrap: 'truncate-end' },
              `  ✓ ${String(r.model).slice(0, 34).padEnd(34)} ${String(r.gpu).padEnd(10)} ${spin.padStart(8)} ${ttft.padStart(8)} ${dec.padStart(11)} ${tok.padStart(8)}`,
            );
          }),
        )
      : null,
  );
}

function DflashBody({ snap }) {
  const ticks = snap.dflashTicks || [];
  const last = ticks[ticks.length - 1] || null;
  const spark = renderSparkline(ticks.map((t) => t.loss_ema ?? t.loss), 30);
  const rd = snap.dflashReadiness;
  return h(
    Box,
    { flexDirection: 'column', marginTop: 0 },
    rd
      ? h(
          Text,
          { color: 'gray' },
          `1M HBM3e: ${rd.vramBudget.total1SeqGiB}/${rd.vramBudget.gpuVramGiB} GiB (${rd.vramBudget.freeHeadroomGiB} GiB free) · draft=${rd.draftModel}`,
        )
      : null,
    last
      ? h(
          Box,
          { flexDirection: 'column' },
          h(
            Text,
            { color: 'white' },
            `Progress: [${renderProgressBar(last.step, last.total_steps, 22)}] ${last.step}/${last.total_steps} · ${last.step_ms}ms/it · VRAM ${last.vram_gib} GiB`,
          ),
          h(
            Text,
            { color: 'cyan' },
            `KL+Feat : ${spark}  loss=${last.loss} ema=${last.loss_ema} ‖∇‖=${last.grad_norm} lr=${last.lr}`,
          ),
        )
      : null,
    Array.isArray(snap.dflashRegimes) && snap.dflashRegimes.length > 0
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(Text, { bold: true, color: 'green' }, 'Live 1xB300 1M + DFlash2 Acceptance Regimes:'),
          ...snap.dflashRegimes.map((r, i) =>
            h(
              Text,
              { key: i, color: 'white' },
              `  · ${String(r.regime).padEnd(20)} ${String(r.tokPerSec + ' tok/s').padStart(11)} · accept=${r.acceptRatePct}% (${r.acceptedTokens}/${r.draftTokens}) · mean=${r.meanAcceptLen} tok/pass`,
            ),
          ),
        )
      : null,
  );
}

function UtBody({ snap }) {
  const rows = snap.utRows || [];
  const active = snap.utActive;
  const pct = snap.utTotal > 0 ? ((snap.utDone / snap.utTotal) * 100).toFixed(0) : '0';

  if (snap.utSelfTest) {
    const passCount = rows.filter((r) => r.ok).length;
    return h(
      Box,
      { flexDirection: 'column', marginTop: 0 },
      snap.utTotal > 0
        ? h(
            Text,
            { color: 'white' },
            `Gates   : [${renderProgressBar(snap.utDone, snap.utTotal, 22)}] `,
            h(Text, { bold: true, color: 'cyan' }, `${snap.utDone}/${snap.utTotal}`),
            ` (${pct}%)`,
            rows.length > 0 ? ` · Verified ${passCount}/${rows.length} (No-Op=0.0 · Oracle=1.0 · AirGap=ON)` : '',
          )
        : null,
      active
        ? h(
            Box,
            { flexDirection: 'column', borderStyle: 'single', borderColor: 'cyan', paddingX: 1, marginTop: 0 },
            h(
              Text,
              { color: 'cyan' },
              h(Spinner, { type: 'dots' }),
              ` [${active.index}/${active.total}] `,
              h(Text, { bold: true, color: 'white' }, active.taskId),
              active.stratum ? ` (${active.stratum})` : '',
              ` — ${active.step || 'running…'}`,
            ),
          )
        : null,
      rows.length > 0
        ? h(
            Box,
            { flexDirection: 'column', marginTop: 0 },
            ...rows.slice(-10).map((r, idx) => {
              const badge = r.ok ? '✓ PASS' : '✗ FAIL';
              const col = r.ok ? 'green' : 'red';
              const air = r.airgap_ok ? 'airgap=✓' : 'airgap=✗';
              const leak = r.zero_leak_ok ? 'noleak=✓' : 'noleak=✗';
              const noop = `noop=${Number(r.noop_reward ?? 0).toFixed(1)}`;
              const ora = r.oracle_tested ? `oracle=${Number(r.oracle_reward ?? 0).toFixed(1)}` : 'oracle=n/a';
              return h(
                Text,
                { key: `${r.task_id}-${idx}`, wrap: 'truncate-end' },
                '  ',
                h(Text, { color: col, bold: true }, badge),
                `  ${String(r.task_id).padEnd(32)} ${air}  ${leak}  ${noop}  ${ora}  (${r.elapsedSec ?? 0}s)`,
              );
            }),
          )
        : null,
    );
  }

  const valid = rows.filter((r) => r.status !== 'void');
  const solved = valid.filter((r) => r.passed).length;
  const voids = rows.filter((r) => r.status === 'void').length;
  const solvePct = valid.length > 0 ? ((solved / valid.length) * 100).toFixed(1) : '0.0';

  return h(
    Box,
    { flexDirection: 'column', marginTop: 0 },
    snap.targetTotal > 1
      ? h(
          Text,
          { color: 'white' },
          `Models  : [${renderProgressBar(snap.targetIndex, snap.targetTotal, 18)}] `,
          h(Text, { bold: true, color: 'cyan' }, `${snap.targetIndex}/${snap.targetTotal}`),
          snap.model ? ` · active ${snap.model}` : '',
        )
      : null,
    snap.utTotal > 0
      ? h(
          Text,
          { color: 'white' },
          `Tasks   : [${renderProgressBar(snap.utDone, snap.utTotal, 22)}] `,
          h(Text, { bold: true, color: 'cyan' }, `${snap.utDone}/${snap.utTotal}`),
          ` (${pct}%)`,
          rows.length > 0 ? ` · Pass@1 ${solvePct}% (${solved}/${valid.length}) · Void ${voids}` : '',
        )
      : null,
    active
      ? h(
          Box,
          { flexDirection: 'column', borderStyle: 'single', borderColor: 'cyan', paddingX: 1, marginTop: 0 },
          h(
            Text,
            { color: 'cyan' },
            h(Spinner, { type: 'dots' }),
            ` [${active.index}/${active.total}] `,
            h(Text, { bold: true, color: 'white' }, active.taskId),
            ` — ${active.step || 'evaluating in air-gapped Harbor sandbox…'}`,
          ),
        )
      : null,
    rows.length > 0
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 0 },
          ...rows.slice(-8).map((r, idx) => {
            const badge = r.status === 'void' ? '! VOID' : r.passed ? '✓ PASS' : '✗ FAIL';
            const col = r.status === 'void' ? 'yellow' : r.passed ? 'green' : 'red';
            return h(
              Text,
              { key: `${r.taskId}-${idx}`, wrap: 'truncate-end' },
              '  ',
              h(Text, { color: col, bold: true }, badge),
              `  ${String(r.taskId).padEnd(32)} ${String(r.stratum || '').padEnd(20)} r=${Number(r.reward || 0).toFixed(2)}  turns=${String(r.turns).padStart(2)}  out=${r.outTokens}tok${r.usedTx ? ' [tx]' : ''}`,
            );
          }),
        )
      : null,
  );
}

function JobBody({ snap, cols = 120 }) {
  const hw = snap.hw;
  return h(
    Box,
    { flexDirection: 'column', marginTop: 0 },
    snap.bridgeUrl
      ? h(
          Box,
          { flexDirection: 'column', borderStyle: 'single', borderColor: 'green', paddingX: 1, marginTop: 0 },
          h(
            Text,
            { color: 'green', bold: true },
            `✓ Local E2EE OpenAI Bridge Listening -> ${snap.bridgeUrl}`,
          ),
          h(
            Text,
            { color: 'gray' },
            `  Attach TUI in another terminal: davai --baffle --code-mode`,
          ),
          hw
            ? h(
                Text,
                { color: 'cyan' },
                `  GPU Telemetry: VRAM ${hw.vramUsedGiB ?? '—'} GiB · KV ${(hw.kvUsagePct ?? 0).toFixed(1)}% · PrefixHit ${(hw.prefixHitPct ?? 0).toFixed(1)}%` +
                  (hw.specAcceptRate != null
                    ? ` · Spec ${hw.specAcceptRate.toFixed(1)}% (${hw.specMeanAcceptLen ?? 1}t/pass)`
                    : ''),
              )
            : null,
        )
      : null,
    snap.boostGrid
      ? h(BoostTilesPane, {
          grid: snap.boostGrid,
          columns: Math.max(72, cols - 4),
          maxTilesPerPage: 8,
        })
      : null,
    Array.isArray(snap.metrics) && snap.metrics.length > 0
      ? h(
          Box,
          { flexDirection: 'row', flexWrap: 'wrap', marginTop: 0 },
          h(
            Text,
            { color: 'white' },
            snap.metrics.map((m) => `${m.label}: ${m.value}`).join('  ·  '),
          ),
        )
      : null,
  );
}

export function ModalFlowPane({ store, onAbort }) {
  const [snap, setSnap] = useState(() => store.getState());
  const [showLogs, setShowLogs] = useState(true);
  const [verbose, setVerbose] = useState(Boolean(store.getState().verbose));
  const [, setClockTick] = useState(0);

  useEffect(() => store.subscribe((next) => setSnap({ ...next })), [store]);

  useEffect(() => {
    if (snap.status === 'done' || snap.status === 'error') return undefined;
    const t = setInterval(() => setClockTick((n) => n + 1), 1000);
    t.unref?.();
    return () => clearInterval(t);
  }, [snap.status]);

  useInput((input, key) => {
    if (input === 'l' || (key.ctrl && input === 'l')) {
      setShowLogs((v) => !v);
      return;
    }
    if (input === 'v') {
      setVerbose((v) => !v);
      return;
    }
    if (input === 'q' || (key.ctrl && input === 'c')) {
      onAbort?.();
    }
  });

  const cols = process.stdout?.columns || 100;
  const elapsedSec = (Date.now() - (snap.startedAt || Date.now())) / 1000;
  const borderColor =
    snap.status === 'done'
      ? 'green'
      : snap.status === 'error'
        ? 'red'
        : snap.status === 'ready'
          ? 'green'
          : snap.status === 'teardown'
            ? 'yellow'
            : 'cyan';

  const statusGlyph =
    snap.status === 'done' || snap.status === 'ready'
      ? '✓ '
      : snap.status === 'error'
        ? '✗ '
        : null;

  const targetSummary = [
    snap.gpu ? String(snap.gpu).toUpperCase() : '',
    snap.model ? `${snap.model}${snap.lora ? `+${snap.lora}` : ''}` : '',
    snap.ctxLen ? `ctx=${snap.ctxLen >= 1048576 ? `${(snap.ctxLen / 1048576).toFixed(0)}M` : `${Math.round(snap.ctxLen / 1024)}k`}` : '',
    snap.specLabel ? `spec=${snap.specLabel}` : '',
  ]
    .filter(Boolean)
    .join(' · ');

  const sub = snap.subProgress;
  // Auto-compact log lines during active eval tasks unless user toggled logs
  const logTailCount =
    snap.mode === 'eval' && snap.activeTask
      ? 3
      : snap.status === 'error'
        ? 10
        : 6;

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor,
      paddingX: 1,
      marginTop: 0,
    },
    // Top Header
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { bold: true, color: borderColor },
        statusGlyph || '⚡ ',
        statusGlyph ? null : h(Spinner, { type: 'dots' }),
        statusGlyph ? null : ' ',
        snap.title,
        snap.subtitle ? h(Text, { bold: false, color: 'white' }, ` · ${snap.subtitle}`) : null,
      ),
      h(
        Text,
        { color: 'gray' },
        [snap.appId || null, formatElapsedClock(elapsedSec)].filter(Boolean).join(' · '),
      ),
    ),
    // Target + Phase Bar
    h(
      Box,
      { flexDirection: 'column' },
      targetSummary ? h(Text, { color: 'cyan' }, `Target  : ${targetSummary}`) : null,
      h(
        Text,
        { color: 'white' },
        `Phase   : `,
        h(
          Text,
          { bold: true, color: snap.status === 'error' ? 'red' : snap.status === 'ready' || snap.status === 'done' ? 'green' : 'yellow' },
          snap.error ? `ERROR — ${snap.error}` : snap.phase,
        ),
        sub && sub.total > 0 && snap.status === 'running' && !snap.activeTask
          ? `  [${renderProgressBar(sub.done, sub.total, 18)}] ${sub.label}`
          : '',
      ),
    ),
    // Mode-Specific Body
    snap.mode === 'eval'
      ? h(EvalBody, { snap, verbose, cols })
      : snap.mode === 'bench'
        ? h(BenchBody, { snap })
        : snap.mode === 'dflash'
          ? h(DflashBody, { snap })
          : snap.mode === 'ut'
            ? h(UtBody, { snap })
            : h(JobBody, { snap, cols }),
    // Segregated Collapsible Modal Container Log Viewport
    showLogs && snap.logs.length > 0
      ? h(
          Box,
          {
            flexDirection: 'column',
            borderStyle: 'single',
            borderColor: 'gray',
            paddingX: 1,
            marginTop: 1,
          },
          ...snap.logs.slice(-logTailCount).map((ln, idx) =>
            h(
              Text,
              {
                key: idx,
                color: /Error|Traceback|BAFFLE_VLLM_FATAL|FAILED/i.test(ln) ? 'red' : 'gray',
                wrap: 'truncate-end',
              },
              ln,
            ),
          ),
        )
      : null,
    // Footer Keybindings
    h(
      Box,
      { marginTop: 0 },
      h(
        Text,
        { color: 'gray' },
        `[l] ${showLogs ? 'Hide' : 'Show'} Modal Logs (${snap.logs.length})` +
          (snap.mode === 'eval' ? ` · [v] ${verbose ? 'Hide' : 'Show'} Raw Previews` : '') +
          ' · [Ctrl+C / q] Safe Teardown & Exit',
      ),
    ),
  );
}

/**
 * Mount `ModalFlowPane` for the duration of an async Modal workflow and unmount cleanly on completion,
 * leaving terminal scrollback pristine for the final summary card / artifact!
 */
export async function withModalFlowTui(initialState, workFn, { onAbort } = {}) {
  const store = createModalFlowStore(initialState);
  const { render } = await import('ink');
  let aborted = false;
  let inst = null;

  const triggerAbort = () => {
    if (aborted) return;
    aborted = true;
    store.patch({ status: 'teardown', phase: 'tearing down Modal resources…' });
    Promise.resolve(onAbort?.())
      .catch(() => {})
      .finally(() => {
        try {
          inst?.unmount();
        } catch {
          /* ignore */
        }
        process.exit(130);
      });
  };

  inst = render(h(ModalFlowPane, { store, onAbort: triggerAbort }), {
    exitOnCtrlC: false,
  });

  process.once('SIGINT', triggerAbort);
  process.once('SIGTERM', triggerAbort);
  try {
    return await workFn(store, {
      unmountNow: () => {
        if (inst) {
          inst.unmount();
          inst = null;
        }
      },
    });
  } finally {
    process.off('SIGINT', triggerAbort);
    process.off('SIGTERM', triggerAbort);
    if (inst) {
      try {
        inst.unmount();
      } catch {
        /* ignore */
      }
      inst = null;
    }
  }
}