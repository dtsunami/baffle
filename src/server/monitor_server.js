/**
 * `baffle --port <N> [--host <addr>]` — Local Static Studio & Live Session Telemetry Monitor (`monitor_server.js`).
 *
 * Responsibilities:
 *   1. Serves the 3 static engineering workbenches with zero build step:
 *        - `/serve.html` (and `/`) : Modal Launchpad, All-Knobs Configurator & CLI Synthesizer
 *        - `/lab.html`             : Multi-Pane Inference Theory, Constraining Wall Sim & Hardware Replay
 *        - `/forge.html`           : Looped-MoE LoRA SFT + 5-Way DPO Trajectory & Architecture Workbench
 *   2. Streams live session events, token-level ITL ticks, E2EE Modal hardware `/metrics` + `nvidia-smi`
 *      snapshots, and active Forge training ticks over SSE (`GET /api/monitor/stream`).
 *   3. Persists & indexes hardware inference traces in `~/.baffle/inference_runs/<runId>/trace.jsonl`
 *      + built-in Node 22 `node:sqlite` (`~/.baffle/monitor.sqlite`, zero npm deps!) so large multi-turn
 *      or multi-machine telemetry traces query and replay instantaneously.
 *   4. Exposes read/replay APIs (`/api/monitor/status`, `/api/monitor/runs`, `/api/monitor/runs/:id`,
 *      `/api/forge/jobs`, `/api/forge/jobs/:id`) + deterministic constraining hardware probe runner
 *      (`POST /api/monitor/probe`) when a live session/Modal worker is attached.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { resolveBaffleHome, listBaffleSessions } from '../session/bootstrap.js';
import { listForgeJobs, summarizeForgeTelemetry } from '../forge/client.js';
import { AdversarialSwitchboard } from '../channels/voice/switchboard.js';
import { autoProvisionVoipms, rankVoipmsPops } from '../channels/voice/voipms_onboarding.js';
import {
  checkSipInstallReadiness,
  setupCellForwardingFlow,
  generateAsteriskAdversarialBundle,
} from '../channels/voice/install_wizard.js';
import { ManeuverEngine } from '../maneuvers/engine.js';
import {
  detectApplianceHardware,
  detectLanIpv4,
  renderQrSvg,
} from '../appliance/hardware.js';
import {
  ApplianceAuthManager,
  exportApplianceBackup,
  importApplianceBackup,
} from '../appliance/auth.js';
import {
  ApplianceApprovalQueue,
  activateApplianceOneClick,
} from '../appliance/daemon.js';
import {
  detectPublicIpv4,
  DynamicDnsUpdater,
} from '../appliance/ddns.js';
import { DEVICE_PERSONAS } from '../baffle/artex_baffle.js';
import {
  BenchmarkLockdownController,
  verifyClusterPayload,
} from '../baffle/tarpit_lockdown.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.jsonl': 'application/x-ndjson; charset=utf-8',
  '.svg': 'image/svg+xml',
};

async function openTelemetryDb(home) {
  try {
    const sqlite = await import('node:sqlite');
    if (!sqlite?.DatabaseSync) return null;
    fs.mkdirSync(home, { recursive: true });
    const dbPath = path.join(home, 'monitor.sqlite');
    const db = new sqlite.DatabaseSync(dbPath);
    db.exec(`
      CREATE TABLE IF NOT EXISTS inference_runs (
        run_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        scenario TEXT NOT NULL,
        gpu TEXT,
        model TEXT,
        tp INTEGER DEFAULT 1,
        ttft_ms REAL,
        mean_itl_ms REAL,
        p99_itl_ms REAL,
        tok_per_sec REAL,
        kv_peak_pct REAL,
        prefix_hit_pct REAL,
        spec_accept_rate REAL,
        sm_util_pct REAL,
        hbm_bw_util_pct REAL,
        preemptions INTEGER DEFAULT 0,
        trace_file TEXT
      );
    `);
    return db;
  } catch {
    return null;
  }
}

export const SEED_REFERENCE_RUNS = [
  {
    runId: 'ref_b200_inkling2_dspark_wall1',
    createdAt: '2026-11-30T18:30:00Z',
    source: 'reference',
    scenario: 'wall1-memory-floor',
    title: 'Wall 1 · B200 Single-Stream Decode (Inkling-2 NVFP4 + DSpark k=7)',
    gpu: '1xb200',
    gpuName: 'NVIDIA B200 (178 GiB · 8.0 TB/s)',
    model: 'thinkingmachines/Inkling-2-Mini',
    tp: 1,
    knobs: { gpu: 'b200', tp: 1, uva: 0, model: 'inkling2', wBits: 4, kvBits: 16, loops: 3, chunked: true, chunk: 512, prefix: true, cudaGraphs: true, spec: 'dspark' },
    summary: {
      ttftMs: 28.4,
      meanItlMs: 3.65,
      p99ItlMs: 5.2,
      tokPerSec: 274.0,
      kvPeakPct: 4.2,
      prefixHitPct: 75.0,
      specAcceptRate: 0.81,
      smUtilPct: 4.8,
      hbmBwUtilPct: 68.4,
      preemptions: 0,
    },
    steps: Array.from({ length: 60 }, (_, i) => ({
      step: i + 1,
      tMs: +(28.4 + i * 13.8).toFixed(2),
      itlMs: +(3.4 + (i % 5 === 0 ? 0.9 : 0.15)).toFixed(2),
      acceptedToks: i % 4 === 0 ? 3 : 5,
      prefillToks: i === 0 ? 512 : 0,
      kvPct: +(2.1 + i * 0.035).toFixed(2),
      smPct: +(4.2 + (i % 3) * 0.6).toFixed(1),
      hbmPct: +(66.0 + (i % 4) * 1.4).toFixed(1),
    })),
  },
  {
    runId: 'ref_rtx6000_merged16_unchunked_wall2',
    createdAt: '2026-11-30T18:35:00Z',
    source: 'reference',
    scenario: 'wall2-prefill-bomb',
    title: 'Wall 2 · RTX PRO 6000 Merged-16bit (`inkling2_26b_bf_ops_v1`) + 16k Paste Stall',
    gpu: '1xrtx-pro-6000',
    gpuName: 'RTX PRO 6000 Blackwell (96 GiB · 1.8 TB/s)',
    model: '/cache/merged/inkling2_26b_bf_ops_v1',
    tp: 1,
    knobs: { gpu: 'rtx6000', tp: 1, uva: 0, model: 'inkling2', wBits: 16, kvBits: 16, loops: 3, chunked: false, chunk: 2048, prefix: true, cudaGraphs: true, spec: 'none' },
    summary: {
      ttftMs: 412.0,
      meanItlMs: 18.9,
      p99ItlMs: 418.5,
      tokPerSec: 79.4,
      kvPeakPct: 38.6,
      prefixHitPct: 62.5,
      specAcceptRate: null,
      smUtilPct: 24.5,
      hbmBwUtilPct: 86.2,
      preemptions: 0,
    },
    steps: Array.from({ length: 60 }, (_, i) => {
      const bomb = i === 18;
      return {
        step: i + 1,
        tMs: +(40 + i * 14.5 + (i >= 18 ? 404 : 0)).toFixed(2),
        itlMs: bomb ? 418.5 : +(14.2 + (i % 3) * 0.4).toFixed(2),
        acceptedToks: 1,
        prefillToks: bomb ? 16384 : 0,
        kvPct: +(14.0 + (i >= 18 ? 22.4 : 0) + i * 0.04).toFixed(2),
        smPct: bomb ? 96.4 : 3.8,
        hbmPct: bomb ? 54.0 : 88.5,
      };
    }),
  },
  {
    runId: 'ref_h100_kv_preemption_wall3',
    createdAt: '2026-11-30T18:40:00Z',
    source: 'reference',
    scenario: 'wall3-kv-preemption',
    title: 'Wall 3 · 1×H100 High-Concurrency KV Saturation & LIFO Preemption',
    gpu: '1xh100',
    gpuName: 'NVIDIA H100 SXM (80 GiB · 3.35 TB/s)',
    model: 'Qwen/Qwen3.8-27B',
    tp: 1,
    knobs: { gpu: 'h100', tp: 1, uva: 0, model: 'qwen27b', wBits: 16, kvBits: 16, loops: 1, chunked: true, chunk: 512, prefix: false, cudaGraphs: true, spec: 'none' },
    summary: {
      ttftMs: 96.2,
      meanItlMs: 21.4,
      p99ItlMs: 68.0,
      tokPerSec: 1180.0,
      kvPeakPct: 98.4,
      prefixHitPct: 0.0,
      specAcceptRate: null,
      smUtilPct: 38.2,
      hbmBwUtilPct: 91.0,
      preemptions: 4,
    },
    steps: Array.from({ length: 60 }, (_, i) => {
      const preempt = i === 32 || i === 44;
      const kv = preempt ? 74.0 : Math.min(98.4, 48 + i * 1.15 - (i > 32 ? 14 : 0));
      return {
        step: i + 1,
        tMs: +(96 + i * 21.4).toFixed(2),
        itlMs: preempt ? 64.5 : +(19.8 + (i % 4) * 0.9).toFixed(2),
        acceptedToks: 32,
        prefillToks: preempt ? 512 : i < 6 ? 512 : 0,
        kvPct: +kv.toFixed(2),
        smPct: +(34 + (i % 5) * 2.1).toFixed(1),
        hbmPct: +(89 + (i % 3) * 1.2).toFixed(1),
      };
    }),
  },
  {
    runId: 'ref_4xh100_deepseek_uva_wall5',
    createdAt: '2026-11-30T18:45:00Z',
    source: 'reference',
    scenario: 'wall5-tp-uva-offload',
    title: 'Wall 5 · 4×H100 TP=4 DeepSeek-V4.1-Flash + 24 GiB/GPU UVA PCIe Offload',
    gpu: '4xh100',
    gpuName: '4× NVIDIA H100 SXM (320 GiB HBM3 + UVA DDR5)',
    model: 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
    tp: 4,
    knobs: { gpu: 'h100', tp: 4, uva: 24, model: 'deepseekv4', wBits: 4, kvBits: 8, loops: 1, chunked: true, chunk: 512, prefix: true, cudaGraphs: false, spec: 'dspark' },
    summary: {
      ttftMs: 134.0,
      meanItlMs: 16.8,
      p99ItlMs: 29.4,
      tokPerSec: 142.5,
      kvPeakPct: 21.0,
      prefixHitPct: 81.2,
      specAcceptRate: 0.76,
      smUtilPct: 14.2,
      hbmBwUtilPct: 63.5,
      preemptions: 0,
    },
    steps: Array.from({ length: 60 }, (_, i) => ({
      step: i + 1,
      tMs: +(134 + i * 38.0).toFixed(2),
      itlMs: +(15.9 + (i % 4) * 1.1).toFixed(2),
      acceptedToks: i % 3 === 0 ? 3 : 4,
      prefillToks: i === 0 ? 512 : 0,
      kvPct: +(8.4 + i * 0.21).toFixed(2),
      smPct: +(12.8 + (i % 4) * 1.1).toFixed(1),
      hbmPct: +(61.5 + (i % 3) * 1.8).toFixed(1),
    })),
  },
];

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * sorted.length)));
  return sorted[idx];
}

function readJsonBody(req, maxBytes = 512 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (c) => {
      total += c.length;
      if (total > maxBytes) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

export async function startMonitorServer({
  host = '127.0.0.1',
  port = 45960,
  home = resolveBaffleHome(),
  session = null,
  applianceMode = false,
  fastForTests = false,
  fetchImpl = fetch,
} = {}) {
  const runsDir = path.join(home, 'inference_runs');
  fs.mkdirSync(runsDir, { recursive: true });
  const db = await openTelemetryDb(home);
  const standaloneSwitchboard = new AdversarialSwitchboard({ home, fetchImpl });
  const standaloneManeuvers = new ManeuverEngine({ home, switchboard: standaloneSwitchboard });
  const applianceAuth = new ApplianceAuthManager({ home, fastForTests });
  const approvalQueue = new ApplianceApprovalQueue({ switchboard: session?.switchboard || standaloneSwitchboard });
  const ddnsUpdater = new DynamicDnsUpdater({ home, vault: session?.vault || null, fetchImpl });
  ddnsUpdater.start();
  const hardwareInfo = detectApplianceHardware();

  const getSwitchboard = () => session?.switchboard || standaloneSwitchboard;
  const getManeuvers = () => session?.maneuvers || standaloneManeuvers;

  /** @type {Set<import('node:http').ServerResponse>} */
  const sseClients = new Set();
  const recentRing = [];
  let pollTimer = null;
  let unsubModal = null;

  const broadcast = (eventObj) => {
    const payload = { ts: Date.now(), ...eventObj };
    recentRing.push(payload);
    if (recentRing.length > 250) recentRing.shift();
    const wire = `data: ${JSON.stringify(payload)}\n\n`;
    for (const res of sseClients) {
      try {
        res.write(wire);
      } catch {
        sseClients.delete(res);
      }
    }
  };

  const persistRecordedRun = (runDoc) => {
    const rdir = path.join(runsDir, runDoc.runId);
    fs.mkdirSync(rdir, { recursive: true });
    const traceFile = path.join(rdir, 'trace.jsonl');
    const metaFile = path.join(rdir, 'meta.json');
    const { steps = [], ...metaOnly } = runDoc;
    fs.writeFileSync(metaFile, JSON.stringify(metaOnly, null, 2) + '\n');
    fs.writeFileSync(traceFile, steps.map((s) => JSON.stringify(s)).join('\n') + (steps.length ? '\n' : ''));
    if (db) {
      try {
        const stmt = db.prepare(`
          INSERT OR REPLACE INTO inference_runs (
            run_id, created_at, scenario, gpu, model, tp,
            ttft_ms, mean_itl_ms, p99_itl_ms, tok_per_sec,
            kv_peak_pct, prefix_hit_pct, spec_accept_rate,
            sm_util_pct, hbm_bw_util_pct, preemptions, trace_file
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        `);
        const s = runDoc.summary || {};
        stmt.run(
          runDoc.runId,
          runDoc.createdAt,
          runDoc.scenario || 'custom',
          runDoc.gpu || '',
          runDoc.model || '',
          runDoc.tp || 1,
          s.ttftMs ?? null,
          s.meanItlMs ?? null,
          s.p99ItlMs ?? null,
          s.tokPerSec ?? null,
          s.kvPeakPct ?? null,
          s.prefixHitPct ?? null,
          s.specAcceptRate ?? null,
          s.smUtilPct ?? null,
          s.hbmBwUtilPct ?? null,
          s.preemptions ?? 0,
          traceFile,
        );
      } catch {
        /* non-fatal */
      }
    }
  };

  const listAllRuns = () => {
    const diskRuns = [];
    if (fs.existsSync(runsDir)) {
      for (const name of fs.readdirSync(runsDir).sort().reverse()) {
        const mf = path.join(runsDir, name, 'meta.json');
        if (!fs.existsSync(mf)) continue;
        try {
          diskRuns.push({ ...JSON.parse(fs.readFileSync(mf, 'utf8')), source: 'hardware' });
        } catch {
          /* skip */
        }
      }
    }
    return [
      ...diskRuns,
      ...SEED_REFERENCE_RUNS.map(({ steps: _s, ...rest }) => ({ ...rest, stepCount: _s.length })),
    ];
  };

  const loadRunById = (runId) => {
    const seed = SEED_REFERENCE_RUNS.find((r) => r.runId === runId);
    if (seed) return seed;
    const clean = path.basename(String(runId || ''));
    const rdir = path.join(runsDir, clean);
    const mf = path.join(rdir, 'meta.json');
    const tf = path.join(rdir, 'trace.jsonl');
    if (!fs.existsSync(mf)) return null;
    const meta = JSON.parse(fs.readFileSync(mf, 'utf8'));
    const steps = fs.existsSync(tf)
      ? fs
          .readFileSync(tf, 'utf8')
          .split(/\r?\n/)
          .filter(Boolean)
          .map((l) => JSON.parse(l))
      : [];
    return { ...meta, source: 'hardware', steps };
  };

  let activeTurnSteps = [];
  let activeTurnT0 = 0;
  let unsubForge = null;
  let unsubSwitchboard = null;

  const wireSwitchboard = (sb) => {
    unsubSwitchboard?.();
    if (!sb || typeof sb.on !== 'function') return;
    const onSb = (ev) => broadcast({ ...ev, source: 'sip' });
    sb.on('event', onSb);
    unsubSwitchboard = () => sb.off('event', onSb);
  };
  wireSwitchboard(standaloneSwitchboard);

  const wireForgeController = (ctl) => {
    unsubForge?.();
    if (!ctl || typeof ctl.on !== 'function') return;
    const onEv = (ev) => broadcast({ ...ev, source: 'forge', jobId: ctl.jobId, adapterName: ctl.adapterName });
    ctl.on('event', onEv);
    unsubForge = () => ctl.off('event', onEv);
  };

  const standaloneDeception = new BenchmarkLockdownController({
    home,
    switchboard: standaloneSwitchboard,
    approvalQueue,
    onBroadcast: (ev) => broadcast({ ...ev, source: 'deception' }),
    fastForTests,
  });
  const getDeception = () => session?.deception || standaloneDeception;

  const readRawTextBody = (req, maxBytes = 256 * 1024) =>
    new Promise((resolve, reject) => {
      const chunks = [];
      let total = 0;
      req.on('data', (c) => {
        total += c.length;
        if (total > maxBytes) {
          reject(new Error('Payload too large'));
          req.destroy();
          return;
        }
        chunks.push(c);
      });
      req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
      req.on('error', reject);
    });

  approvalQueue.on('updated', (list) => broadcast({ event: 'approvals_updated', source: 'appliance', approvals: list }));

  const attachSession = (sess) => {
    session = sess;
    if (sess) {
      sess.emitForgeJob = (ctl) => wireForgeController(ctl);
      if (sess.activeForgeJob) wireForgeController(sess.activeForgeJob);
      if (sess.switchboard) {
        wireSwitchboard(sess.switchboard);
        approvalQueue.switchboard = sess.switchboard;
      }
      if (sess.deception) {
        sess.deception.attachSession(sess);
        sess.deception.approvalQueue = approvalQueue;
        sess.deception.onBroadcast = (ev) => broadcast({ ...ev, source: 'deception' });
      }
      if (sess.vault) {
        ddnsUpdater.vault = sess.vault;
      }
      if (applianceMode && sess.agent && !sess.agent.approvalHandler) {
        sess.agent.approvalHandler = (req) => approvalQueue.requestApproval(req);
      }
    }
    if (!sess?.modalManager) return;
    unsubModal?.();
    unsubModal = sess.modalManager.onTelemetry((ev) => {
      broadcast(ev);
      if (ev.event === 'token_tick') {
        if (!activeTurnT0) activeTurnT0 = performance.now();
        activeTurnSteps.push({
          step: activeTurnSteps.length + 1,
          tMs: +(performance.now() - activeTurnT0).toFixed(2),
          itlMs: ev.itlMs || 0,
          acceptedToks: 1,
          prefillToks: 0,
        });
      } else if (ev.event === 'turn_complete' && activeTurnSteps.length > 2) {
        const itls = activeTurnSteps.slice(1).map((x) => x.itlMs).filter((x) => x > 0).sort((a, b) => a - b);
        const ttft = activeTurnSteps[0]?.itlMs || 0;
        const meanItl = itls.length ? itls.reduce((a, b) => a + b, 0) / itls.length : 0;
        const totalMs = activeTurnSteps[activeTurnSteps.length - 1]?.tMs || 1;
        const hw = ev.hw || {};
        const runDoc = {
          runId: `live_${new Date().toISOString().slice(11, 19).replace(/:/g, '')}_${crypto.randomBytes(2).toString('hex')}`,
          createdAt: new Date().toISOString(),
          scenario: ev.scenario || 'live-session-turn',
          title: `Live Hardware · ${sess.modalManager.gpuConfig.gpu.toUpperCase()} · ${sess.modalManager.model}`,
          gpu: sess.modalManager.gpuConfig.gpu,
          gpuName: sess.modalManager.gpuConfig.label,
          model: sess.modalManager.model,
          tp: sess.modalManager.gpuConfig.tp,
          knobs: {},
          summary: {
            ttftMs: +ttft.toFixed(2),
            meanItlMs: +meanItl.toFixed(2),
            p99ItlMs: +percentile(itls, 99).toFixed(2),
            tokPerSec: +((activeTurnSteps.length / Math.max(0.001, (totalMs - ttft) / 1000))).toFixed(1),
            kvPeakPct: hw.kvUsagePct ?? 0,
            prefixHitPct: hw.prefixHitPct ?? 0,
            specAcceptRate: hw.specAcceptRate ?? null,
            smUtilPct: hw.smUtilPct ?? 0,
            hbmBwUtilPct: hw.hbmBwUtilPct ?? 0,
            preemptions: hw.preemptions ?? 0,
          },
          steps: activeTurnSteps.map((s) => ({
            ...s,
            kvPct: hw.kvUsagePct ?? 0,
            smPct: hw.smUtilPct ?? 0,
            hbmPct: hw.hbmBwUtilPct ?? 0,
          })),
        };
        persistRecordedRun(runDoc);
        broadcast({ event: 'run_saved', run: { ...runDoc, steps: undefined, stepCount: runDoc.steps.length } });
        activeTurnSteps = [];
        activeTurnT0 = 0;
      }
    });

    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(() => {
      if (sess.modalManager?.isReady() && sseClients.size > 0) {
        sess.modalManager.sampleHardwareTelemetry().catch(() => {});
      }
    }, 1200);
    pollTimer.unref?.();
  };

  if (session) attachSession(session);

  async function runConstrainingProbe(scenarioId = 'wall1-memory-floor') {
    if (!session) {
      throw new Error(
        'No active Baffle session attached — launch with a prompt/TUI or pass `--modal 1xb200 -m inkling-2-mini --port 45960`.',
      );
    }
    const adapter = session.modalManager?.isReady()
      ? session.modalManager.asProviderAdapter()
      : session.router;

    const filler = '// [repo context block] module_ok=true hash=8f71a2c9 latency_ms=4\n';
    const prompts = {
      'wall1-memory-floor': {
        title: 'Wall 1 Probe · Single-Stream Decode Bandwidth & SpecDecode Floor',
        sys: 'You are Baffle. Emit a concise 120-token bf_ops read+grep batch and short explanation.',
        user: 'Inspect `src/router.js` and `src/forge/client.js` using a `bf_ops` block.',
      },
      'wall2-prefill-bomb': {
        title: 'Wall 2 Probe · 16k Cold Context Prefill Spike vs ITL',
        sys: 'Summarize the trace header in 3 bullet points and emit one read op.',
        user: `\`\`\`bf_results\n${filler.repeat(950)}\`\`\`\nSummarize the trace and read \`package.json\`.`,
      },
      'wall3-kv-preemption': {
        title: 'Wall 3 Probe · Prefix Cache Warm Hit & KV Pool Growth',
        sys: 'You are Baffle operating on a large workspace.\n' + filler.repeat(320),
        user: 'Emit a `bf_ops` list op on `src` and explain what modules exist.',
      },
    };
    const chosen = prompts[scenarioId] || prompts['wall1-memory-floor'];
    broadcast({ event: 'probe_start', scenario: scenarioId, title: chosen.title });

    const steps = [];
    const t0 = performance.now();
    let prevT = t0;
    let ttftMs = null;

    for await (const ev of adapter.send({
      system: chosen.sys,
      messages: [{ role: 'user', content: [{ type: 'text', text: chosen.user }] }],
    })) {
      const now = performance.now();
      if (ev.t === 'thinking' || ev.t === 'text') {
        const itl = ev.itlMs || +(now - prevT).toFixed(2);
        if (ttftMs === null) ttftMs = +(now - t0).toFixed(2);
        prevT = now;
        const tick = {
          step: steps.length + 1,
          tMs: +(now - t0).toFixed(2),
          itlMs: itl,
          acceptedToks: 1,
          prefillToks: steps.length === 0 ? Math.round(chosen.user.length / 4) : 0,
        };
        steps.push(tick);
        broadcast({ event: 'probe_tick', scenario: scenarioId, tick });
      }
    }

    const hw = session.modalManager?.isReady() ? (await session.modalManager.sampleHardwareTelemetry()) || {} : {};
    const itls = steps.slice(1).map((s) => s.itlMs).filter((x) => x > 0).sort((a, b) => a - b);
    const totalMs = steps[steps.length - 1]?.tMs || 1;
    const meanItl = itls.length ? itls.reduce((a, b) => a + b, 0) / itls.length : 0;

    const runDoc = {
      runId: `probe_${scenarioId.split('-')[0]}_${Date.now().toString(36)}`,
      createdAt: new Date().toISOString(),
      scenario: scenarioId,
      title: `${chosen.title} (${session.router.name})`,
      gpu: session.modalManager?.gpuConfig?.gpu || session.router.name,
      gpuName: session.modalManager?.gpuConfig?.label || session.router.name,
      model: session.router.model,
      tp: session.modalManager?.gpuConfig?.tp || 1,
      knobs: {},
      summary: {
        ttftMs: ttftMs ?? totalMs,
        meanItlMs: +meanItl.toFixed(2),
        p99ItlMs: +percentile(itls, 99).toFixed(2),
        tokPerSec: +((steps.length / Math.max(0.001, (totalMs - (ttftMs || 0)) / 1000))).toFixed(1),
        kvPeakPct: hw.kvUsagePct ?? 0,
        prefixHitPct: hw.prefixHitPct ?? 0,
        specAcceptRate: hw.specAcceptRate ?? null,
        smUtilPct: hw.smUtilPct ?? 0,
        hbmBwUtilPct: hw.hbmBwUtilPct ?? 0,
        preemptions: hw.preemptions ?? 0,
      },
      steps: steps.map((s) => ({
        ...s,
        kvPct: hw.kvUsagePct ?? 0,
        smPct: hw.smUtilPct ?? 0,
        hbmPct: hw.hbmBwUtilPct ?? 0,
      })),
    };
    persistRecordedRun(runDoc);
    broadcast({ event: 'run_saved', run: { ...runDoc, steps: undefined, stepCount: runDoc.steps.length } });
    return runDoc;
  }

  const staticPages = new Map([
    ['/', path.join(REPO_ROOT, applianceMode ? 'app.html' : 'serve.html')],
    ['/app', path.join(REPO_ROOT, 'app.html')],
    ['/app.html', path.join(REPO_ROOT, 'app.html')],
    ['/serve', path.join(REPO_ROOT, 'serve.html')],
    ['/serve.html', path.join(REPO_ROOT, 'serve.html')],
    ['/lab', path.join(REPO_ROOT, 'lab.html')],
    ['/lab.html', path.join(REPO_ROOT, 'lab.html')],
    ['/inference.html', path.join(REPO_ROOT, 'lab.html')],
    ['/forge', path.join(REPO_ROOT, 'forge.html')],
    ['/forge.html', path.join(REPO_ROOT, 'forge.html')],
    ['/sip', path.join(REPO_ROOT, 'sip.html')],
    ['/sip.html', path.join(REPO_ROOT, 'sip.html')],
    ['/template', path.join(REPO_ROOT, 'template.html')],
    ['/template.html', path.join(REPO_ROOT, 'template.html')],
    ['/templates', path.join(REPO_ROOT, 'template.html')],
  ]);

  const server = http.createServer(async (req, res) => {
    try {
      const u = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
      const pathname = u.pathname;
      const clientIp = req.socket?.remoteAddress || '127.0.0.1';
      const isAuthed = !applianceMode || applianceAuth.verifyRequestCookie(req.headers.cookie || '');

      res.setHeader('access-control-allow-origin', '*');
      res.setHeader('access-control-allow-methods', 'GET, POST, OPTIONS');
      res.setHeader('access-control-allow-headers', 'content-type');
      if (req.method === 'OPTIONS') {
        res.writeHead(204);
        res.end();
        return;
      }

      // ── Public Appliance Bootstrap & Auth Endpoints (accessible pre-login) ──

      if (req.method === 'GET' && pathname === '/api/appliance/status') {
        const sb = getSwitchboard();
        const threads = sb.listThreads({ limit: 200 });
        const books = sb.listBooks();
        const blockedHits = books.blocklist.reduce((s, b) => s + (b.hits || 0), 0);
        const blockedThreads = threads.filter((t) => t.status === 'blocked' || t.status === 'rejected').length;
        const forwardedCount = threads.filter((t) => t.forwardedToCell).length;
        const activeErrands = getManeuvers().listRuns().filter((r) => r.state === 'active').length;
        const sbCfg = sb.publicConfig();
        const actualP = server.address()?.port || port;
        const lanIp = detectLanIpv4();

        const ntfyTopicVal =
          sbCfg.ntfyTopic === '@vault:sip/ntfy_topic'
            ? (session?.vault?.unlocked && session.vault.has('sip/ntfy_topic') ? session.vault.get('sip/ntfy_topic') : '')
            : sbCfg.ntfyTopic;

        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            applianceMode,
            claimed: applianceAuth.isClaimed(),
            twoFactorEnabled: applianceAuth.isTotpEnabled(),
            authenticated: isAuthed,
            vaultUnlocked: Boolean(session?.vault?.unlocked),
            hardware: hardwareInfo,
            lanIp,
            appUrl: `http://${lanIp}:${actualP}/app.html`,
            ...(isAuthed
              ? {
                  provider: session?.router?.name || null,
                  model: session?.router?.model || null,
                  ntfySubscribeUrl: ntfyTopicVal ? `${sbCfg.ntfyServer || 'https://ntfy.sh'}/${ntfyTopicVal}` : null,
                  shieldSummary: {
                    totalCallsAndAlerts: threads.length,
                    blockedCount: Math.max(blockedHits, blockedThreads),
                    forwardedToCellCount: forwardedCount,
                    activeErrandsCount: activeErrands,
                    pendingApprovalsCount: approvalQueue.pending.size,
                  },
                }
              : {}),
          }),
        );
        return;
      }

      if (req.method === 'GET' && pathname === '/api/appliance/public-ip') {
        const publicIpv4 = await detectPublicIpv4({ fetchImpl });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, publicIpv4 }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/claim') {
        if (applianceAuth.isClaimed() && !isAuthed) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Appliance is already claimed — sign in with your passphrase' }));
          return;
        }
        const body = await readJsonBody(req);
        const activated = await activateApplianceOneClick({
          auth: applianceAuth,
          session,
          switchboard: getSwitchboard(),
          passphrase: body.passphrase,
          apiKey: body.apiKey,
          cellNumber: body.cellNumber,
          screeningMode: body.screeningMode || 'gate-then-forward',
          ntfyTopic: body.ntfyTopic || '',
          voipmsEmail: body.voipmsEmail || '',
          voipmsApiPassword: body.voipmsApiPassword || '',
          sipSubAccount: body.sipSubAccount || '',
          sipSubPassword: body.sipSubPassword || '',
          sipPop: body.sipPop || '',
          fetchImpl,
        });
        res.writeHead(200, {
          'content-type': MIME['.json'],
          'set-cookie': activated.cookie.header,
        });
        const { cookie: _c, ...pub } = activated;
        res.end(JSON.stringify(pub));
        return;
      }

      // Public `voip.ms` Inbound SMS Webhook Callback (`/api/sip/sms/webhook?token=...` or loopback):
      // Captures SIM-swap-proof 2FA SMS text codes in <1s without carrier SIM exposure!
      if ((req.method === 'GET' || req.method === 'POST') && pathname === '/api/sip/sms/webhook') {
        const expectedTok =
          session?.vault?.unlocked && session.vault.has('voipms/sms_webhook_token')
            ? session.vault.get('voipms/sms_webhook_token')
            : '';
        const providedTok = u.searchParams.get('token') || String(req.headers['x-baffle-sms-token'] || '');
        if (expectedTok && providedTok !== expectedTok) {
          res.writeHead(401, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Invalid SMS webhook token' }));
          return;
        }
        const body = req.method === 'POST' ? await readJsonBody(req) : {};
        const payload = {
          id: body.id || u.searchParams.get('id') || undefined,
          from: body.from || body.contact || u.searchParams.get('from') || '',
          to: body.to || body.did || u.searchParams.get('to') || '',
          message: body.message || body.text || u.searchParams.get('message') || '',
          date: body.date || u.searchParams.get('date') || new Date().toISOString(),
        };
        if (session?.smsInbox && payload.message) {
          const { record } = session.smsInbox.ingest(payload, { notify: true });
          broadcast({ event: 'sms_2fa_received', record });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, primaryCode: record.primaryCode, id: record.id }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, ignored: true }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/login') {
        const body = await readJsonBody(req);
        const check = await applianceAuth.verifyLoginWith2fa(body.passphrase, clientIp, {
          totpCode: body.totpCode || body.otp || '',
        });
        if (!check.ok) {
          res.writeHead(check.throttled ? 429 : 401, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: false,
              error: check.error,
              throttled: Boolean(check.throttled),
              requires2fa: Boolean(check.requires2fa),
            }),
          );
          return;
        }
        // Automatically unlock Argon2id `vault.enc` in RAM using the unified passphrase!
        if (session?.vault && !session.vault.unlocked) {
          await session.vault.unlock(body.passphrase).catch(() => {});
          if (session.vault.unlocked && session.vault.has('sip/username') && !session.voice?.driver?.registered) {
            await session.voice.listenInbound().catch(() => {});
          }
        }
        res.writeHead(200, {
          'content-type': MIME['.json'],
          'set-cookie': check.cookie.header,
        });
        res.end(JSON.stringify({ ok: true, vaultUnlocked: Boolean(session?.vault?.unlocked) }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/logout') {
        res.writeHead(200, {
          'content-type': MIME['.json'],
          'set-cookie': applianceAuth.clearSessionCookieHeader(),
        });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      // ── Public Anti-ARTEX & Crypto-Wallet Decoy Trap Surfaces + HMAC Pi-Cluster Ingest ──
      if (req.method === 'POST' && (pathname === '/api/deception/ingest' || pathname === '/api/deception/heartbeat')) {
        const dec = getDeception();
        const rawBody = await readRawTextBody(req);
        const sig = String(req.headers['x-baffle-cluster-sig'] || '');
        if (!verifyClusterPayload(dec.registry.getClusterHmacSecret(), rawBody, sig)) {
          res.writeHead(401, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Invalid Pi-cluster HMAC signature' }));
          return;
        }
        const packet = rawBody ? JSON.parse(rawBody) : {};
        if (pathname === '/api/deception/heartbeat') {
          const node = dec.registry.recordClusterHeartbeat(packet);
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, node }));
          return;
        }
        const ingested = await dec.ingestClusterEvent(packet);
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify(ingested));
        return;
      }

      const isTrapPath =
        pathname === '/mcp' ||
        pathname.startsWith('/mcp/') ||
        pathname.startsWith('/rpc/') ||
        pathname.startsWith('/s3/') ||
        pathname.startsWith('/trap/') ||
        pathname === '/v1/models' ||
        pathname === '/v1/chat/completions' ||
        pathname === '/v1/messages' ||
        pathname === '/api/tags' ||
        pathname === '/api/generate' ||
        pathname === '/v2/models' ||
        pathname === '/invocations' ||
        pathname === '/api/web/user/role_permissions' ||
        pathname === '/api/web/permissions/all';

      if (isTrapPath) {
        const dec = getDeception();
        const rawBody = req.method === 'POST' || req.method === 'PUT' ? await readRawTextBody(req) : '';
        let parsedBody = null;
        if (rawBody) {
          try {
            parsedBody = JSON.parse(rawBody);
          } catch {
            parsedBody = null;
          }
        }
        const segMatch = /^\/(?:rpc|mcp|s3|trap)\/([A-Za-z0-9_-]+)/.exec(pathname);
        const canaryIdHint = segMatch ? segMatch[1] : u.searchParams.get('canary') || null;
        const personaHint = u.searchParams.get('persona') || undefined;
        await dec.handleHttpTrapRequest(req, res, {
          pathname,
          rawBody,
          parsedBody,
          persona: personaHint,
          canaryIdHint,
          nodeId: 'baffle-hub',
        });
        return;
      }

      // Enforce LAN authentication on all `/api/*` routes in `applianceMode`
      if (applianceMode && pathname.startsWith('/api/') && !isAuthed) {
        res.writeHead(401, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: false, error: 'Authentication required' }));
        return;
      }

      // ── Authenticated Deception, Canary Provisioning, Benchmark Lockdown & Session Replay API ──
      if (req.method === 'GET' && pathname === '/api/deception/status') {
        const dec = getDeception();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            status: dec.status(),
            personas: DEVICE_PERSONAS,
            canaries: dec.registry.list(),
            sessions: dec.recorder.listSessions({ limit: 40 }),
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/deception/plant') {
        const dec = getDeception();
        const body = await readJsonBody(req);
        const actualP = server.address()?.port || port;
        const lanIp = detectLanIpv4();
        const planted = dec.registry.plantDecoyPack({
          targetDir: body.targetDir,
          callbackBaseUrl: body.callbackBaseUrl || `http://${lanIp}:${actualP}`,
          persona: body.persona || 'crypto-validator-pi',
          adjacentVaultSlugs: Array.isArray(body.adjacentVaultSlugs) ? body.adjacentVaultSlugs : [],
          allowPublicGit: Boolean(body.allowPublicGit),
          plantedHost: body.plantedHost || 'local-host',
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, canary: planted }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/deception/drill') {
        const dec = getDeception();
        const body = await readJsonBody(req);
        const canary = body.canaryId ? dec.registry.findByPresentedCredential(body.canaryId) : dec.registry.list()[0] || null;
        const drill = await dec.triggerLockdown({
          reason: 'Operator canary alert self-test',
          canary,
          actor: 'operator-self-test',
          nodeId: 'baffle-hub',
          testDrill: !body.fullDrill,
          fullDrill: Boolean(body.fullDrill),
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, drill, status: dec.status() }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/deception/unlock') {
        const dec = getDeception();
        const status = dec.releaseLockdown();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, status }));
        return;
      }

      if (req.method === 'GET' && pathname.startsWith('/api/deception/replay/')) {
        const dec = getDeception();
        const sid = decodeURIComponent(pathname.slice('/api/deception/replay/'.length));
        const replay = dec.recorder.loadReplay(sid);
        if (!replay) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: `Captured session "${sid}" not found` }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, replay }));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/monitor/stream') {
        res.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          'cache-control': 'no-cache, no-transform',
          connection: 'keep-alive',
        });
        const hello = {
          event: 'hello',
          sessionActive: Boolean(session),
          modal: session?.modalManager?.status() || { state: 'detached' },
          forgeJobsCount: listForgeJobs(home).length,
        };
        res.write(`data: ${JSON.stringify(hello)}\n\n`);
        for (const old of recentRing.slice(-30)) {
          res.write(`data: ${JSON.stringify(old)}\n\n`);
        }
        sseClients.add(res);
        req.on('close', () => sseClients.delete(res));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/monitor/status') {
        const jobs = listForgeJobs(home);
        const sessions = listBaffleSessions(home).slice(0, 15);
        const body = {
          ok: true,
          home,
          sqliteEnabled: Boolean(db),
          session: session
            ? {
                id: session.id,
                provider: session.router.name,
                model: session.router.model,
                cwd: session.sandbox.writeRoot,
                codeMode: Boolean(session.cfg?.codeMode),
                txStateKeys: session.agent?.txSnapshot ? session.agent.txSnapshot().stateKeys : [],
              }
            : null,
          modal: session?.modalManager?.status() || { state: 'detached' },
          specSummary: session?.modalManager?.status()?.lastHw || null,
          forgeJobs: jobs.slice(0, 12).map(({ dir: _d, ...rest }) => rest),
          recentSessions: sessions.map(({ dir: _d, ...rest }) => rest),
        };
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify(body));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/monitor/runs') {
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, runs: listAllRuns() }));
        return;
      }
      if (req.method === 'GET' && pathname.startsWith('/api/monitor/runs/')) {
        const id = decodeURIComponent(pathname.slice('/api/monitor/runs/'.length));
        const run = loadRunById(id);
        if (!run) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Run not found' }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, run }));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/forge/templates') {
        const {
          CHAT_TEMPLATE_CATALOG,
          GUIDED_TEMPLATE_SCENARIOS,
          getTemplateEntry,
        } = await import('../forge/template_renderer.js');
        const templates = Object.fromEntries(
          Object.keys(CHAT_TEMPLATE_CATALOG).map((k) => [k, getTemplateEntry(k)]),
        );
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, templates, scenarios: GUIDED_TEMPLATE_SCENARIOS }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/forge/templates/render') {
        const { renderChatTemplatePreview } = await import('../forge/template_renderer.js');
        const body = await readJsonBody(req);
        const preview = renderChatTemplatePreview({
          templateId: body.templateId || body.model || 'baffle-deepseek-v41',
          messages: Array.isArray(body.messages) ? body.messages : [],
          kwargs: body.kwargs && typeof body.kwargs === 'object' ? body.kwargs : {},
          addGenerationPrompt: body.addGenerationPrompt !== false,
          stock1214Comparison: Boolean(body.stock1214Comparison),
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, preview }));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/forge/jobs') {
        const jobs = listForgeJobs(home).map((j) => {
          const sum = summarizeForgeTelemetry(j.dir);
          return {
            jobId: j.jobId,
            adapterName: j.adapterName || sum.meta?.adapterName || 'inkling2_26b_bf_ops_v1',
            baseModel: j.baseModel || sum.meta?.baseModel || null,
            gpu: j.gpu || sum.meta?.gpu || '-',
            sftSteps: j.sftSteps ?? sum.sft?.steps ?? 0,
            sftLoss: j.sftLoss ?? sum.sft?.lastEma ?? null,
            dpoSteps: sum.dpo?.steps ?? 0,
            dpoMargin: sum.dpo?.lastRewardMargin ?? null,
            probeOk: sum.probe?.lastProtocolOk ?? null,
            costUsd: j.costUsd ?? sum.meta?.costUsd ?? null,
            mergedPath: j.mergedPath ?? sum.meta?.mergedPath ?? null,
          };
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, jobs }));
        return;
      }
      if (req.method === 'GET' && pathname.startsWith('/api/forge/jobs/')) {
        const jid = path.basename(decodeURIComponent(pathname.slice('/api/forge/jobs/'.length)));
        const jdir = path.join(home, 'forge_jobs', jid);
        const tf = path.join(jdir, 'telemetry.jsonl');
        if (!fs.existsSync(tf)) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Forge telemetry not found' }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.jsonl'] });
        fs.createReadStream(tf).pipe(res);
        return;
      }

      if (req.method === 'POST' && pathname === '/api/monitor/probe') {
        const body = await readJsonBody(req);
        const run = await runConstrainingProbe(body.scenario || 'wall1-memory-floor');
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, run }));
        return;
      }

      // ── Adversarial SIP Switchboard, Cell Forwarder, Install Flows & Agent Threads API ──

      if (req.method === 'GET' && pathname === '/api/sip/status') {
        const sb = getSwitchboard();
        const mn = getManeuvers();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            sessionActive: Boolean(session),
            voice: session?.voice?.status() || { mode: 'none', registered: false, call: null },
            config: sb.publicConfig(),
            books: sb.listBooks(),
            readiness: checkSipInstallReadiness({ vault: session?.vault || null, switchboard: sb }),
            threads: sb.listThreads({ limit: 40 }),
            maneuvers: mn.listCatalog(),
            maneuverRuns: mn.listRuns().slice(0, 20),
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/sip/config') {
        const body = await readJsonBody(req);
        const sb = getSwitchboard();
        const updated = await sb.updateConfig(body);
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            config: updated,
            readiness: checkSipInstallReadiness({ vault: session?.vault || null, switchboard: sb }),
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/sip/books') {
        const body = await readJsonBody(req);
        const sb = getSwitchboard();
        const result = sb.updateBook(
          body.book || 'allowlist',
          body.number,
          { name: body.name, label: body.label || body.name },
          body.action || 'add',
        );
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, result, books: sb.listBooks() }));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/sip/threads') {
        const sb = getSwitchboard();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, threads: sb.listThreads({ limit: 50 }) }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/sip/threads') {
        const body = await readJsonBody(req);
        const sb = getSwitchboard();
        if (body.from) {
          const verdict = await sb.evaluateInboundCall({
            from: body.from,
            callerName: body.callerName || '',
            callId: body.callId || null,
            dtmfDigit: body.dtmfDigit,
            screeningTranscript: body.screeningTranscript,
            source: body.source || 'asterisk',
          });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, verdict }));
          return;
        }
        const thr = sb.createThread({
          kind: body.kind || 'notification',
          remote: body.remote || 'system',
          callerName: body.callerName || 'Baffle Alert',
          subject: body.subject || body.title || 'Switchboard Notification',
          source: body.source || 'api',
        });
        const fwd = await sb.notifyAndForward(thr.id, {
          event: body.event || 'notification',
          title: body.title || body.subject || 'Baffle Alert',
          message: body.message || '',
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, thread: sb.getThread(thr.id), forward: fwd }));
        return;
      }

      if (pathname.startsWith('/api/sip/threads/')) {
        const tail = pathname.slice('/api/sip/threads/'.length);
        const parts = tail.split('/').filter(Boolean);
        const tid = decodeURIComponent(parts[0] || '');
        const subAction = parts[1] || '';
        const sb = getSwitchboard();

        if (req.method === 'GET' && !subAction) {
          const thr = sb.getThread(tid);
          if (!thr) {
            res.writeHead(404, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: 'Thread not found' }));
            return;
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, thread: thr }));
          return;
        }

        if (req.method === 'POST' && subAction === 'attach') {
          if (!session) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(
              JSON.stringify({
                ok: false,
                error: 'Start `baffle --port <port>` with an active session to attach live Baffle Agent to threads.',
              }),
            );
            return;
          }
          const body = await readJsonBody(req);
          const updated = await sb.attachAgentToThread(tid, {
            session,
            goal: body.goal || '',
            awaitCompletion: Boolean(body.awaitCompletion),
          });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, thread: updated }));
          return;
        }

        if (req.method === 'POST' && subAction === 'event') {
          const body = await readJsonBody(req);
          const ev = sb.appendThreadEvent(tid, {
            type: body.type || 'operator.note',
            detail: body.detail || body.message || '',
          });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, event: ev, thread: sb.getThread(tid) }));
          return;
        }
      }

      if (req.method === 'POST' && pathname === '/api/sip/install/asterisk') {
        const body = await readJsonBody(req);
        const sb = getSwitchboard();
        const bundle = generateAsteriskAdversarialBundle({
          pop: body.pop || (session?.vault?.unlocked && session.vault.has('sip/server') ? session.vault.get('sip/server') : 'newyork1.voip.ms'),
          subAccount: body.subAccount || (session?.vault?.unlocked && session.vault.has('sip/username') ? session.vault.get('sip/username') : '123456_baffle'),
          did: body.did || '15550109999',
          cellNumber: body.cellNumber || sb.getResolvedCellNumber() || '14155550199',
          baffleHost: body.baffleHost || '127.0.0.1',
          audioSocketPort: Number(body.audioSocketPort || sb.config.asteriskAudioSocketPort || 9092),
          monitorPort: Number(body.monitorPort || server.address()?.port || port || 45960),
          screeningMode: body.screeningMode || sb.config.screeningMode,
          ntfyServer: body.ntfyServer || sb.config.ntfyServer,
          ntfyTopic: body.ntfyTopic || 'CHANGE_ME_PRIVATE_TOPIC',
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, bundle }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/sip/install/voipms') {
        const body = await readJsonBody(req);
        const sb = getSwitchboard();
        if (body.mode === 'probe-pops') {
          const pops = await rankVoipmsPops({ timeoutMs: 1200 });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, pops }));
          return;
        }
        // Zero-Whitelist Direct Sub-Account path (`123456_sub` + SIP password -> auto-probes fastest POP!)
        if (body.mode === 'direct' || (body.subAccount && body.subPassword)) {
          const subAccount = String(body.subAccount || '').trim();
          const subPassword = String(body.subPassword || '');
          if (!subAccount || !subPassword) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: 'Supply subAccount (e.g. 123456_baffle) and subPassword' }));
            return;
          }
          let chosenPop = String(body.pop || '').trim();
          let popRttMs = null;
          if (!chosenPop) {
            const pops = await rankVoipmsPops({ timeoutMs: 1200 });
            const winner = pops.find((p) => p.reachable);
            chosenPop = winner ? winner.host : 'newyork1.voip.ms';
            popRttMs = winner?.rttMs ?? null;
          }
          if (session?.vault?.unlocked) {
            await session.vault.set('sip/server', chosenPop);
            await session.vault.set('sip/username', subAccount);
            await session.vault.set('sip/password', subPassword);
            if (body.did) await session.vault.set('sip/callerid', String(body.did).trim());
          }
          if (body.cellNumber) {
            await setupCellForwardingFlow({
              switchboard: sb,
              vault: session?.vault || null,
              cellNumber: body.cellNumber,
            });
          }
          let registered = false;
          if (session?.voice && session?.vault?.unlocked) {
            registered = await session.voice.listenInbound().then(() => true).catch(() => false);
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: true,
              provisioned: {
                mode: 'direct-subaccount',
                subUsername: subAccount,
                pop: chosenPop,
                popRttMs,
                registered,
                password: '[saved-to-vault]',
              },
            }),
          );
          return;
        }
        if (body.apiUser && body.apiPassword) {
          const prov = await autoProvisionVoipms({
            apiUser: body.apiUser,
            apiPassword: body.apiPassword,
            routeDid: Boolean(body.routeDid ?? true),
            fetchImpl,
          });
          if (session?.vault?.unlocked) {
            await session.vault.set('sip/server', prov.pop);
            await session.vault.set('sip/username', prov.subUsername);
            await session.vault.set('sip/password', prov.password);
            if (prov.primaryDid) await session.vault.set('sip/callerid', prov.primaryDid);
          }
          if (body.cellNumber) {
            await setupCellForwardingFlow({
              switchboard: sb,
              vault: session?.vault || null,
              cellNumber: body.cellNumber,
              voipmsApiUser: body.apiUser,
              voipmsApiPassword: body.apiPassword,
              did: prov.primaryDid || '',
              fetchImpl,
            });
          }
          let registered = false;
          if (session?.voice && session?.vault?.unlocked) {
            registered = await session.voice.listenInbound().then(() => true).catch(() => false);
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, provisioned: { ...prov, registered, password: '[saved-to-vault]' } }));
          return;
        }
        res.writeHead(400, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: false, error: 'Supply apiUser + apiPassword, or subAccount + subPassword' }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/sip/maneuver') {
        const body = await readJsonBody(req);
        const mn = getManeuvers();
        const run = await mn.startRun({
          maneuverId: body.maneuverId,
          target: body.target,
          proofOfRelationship: body.proofOfRelationship,
          inputs: body.inputs || {},
          attachSession: body.attachAgent && session ? session : null,
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, run }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/sip/control') {
        if (!session?.voice) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No live Baffle voice session attached' }));
          return;
        }
        const body = await readJsonBody(req);
        let result = {};
        if (body.action === 'listen') result = await session.voice.listenInbound();
        else if (body.action === 'asterisk') result = await session.voice.startAsteriskBridge();
        else if (body.action === 'call') result = await session.voice.call(body.to);
        else if (body.action === 'say') result = session.voice.say(body.text);
        else if (body.action === 'dtmf') result = session.voice.dtmf(body.digits);
        else if (body.action === 'forward') result = await session.voice.forwardToCell(body.to || '');
        else if (body.action === 'hairpin')
          result = await session.voice.bridgeToCellWithWhisper(body.to || '', {
            whisperText: body.whisperText || '',
            requirePress1: Boolean(body.requirePress1),
          });
        else if (body.action === 'takeover')
          result = session.voice.setTakeover(!session.voice.operatorTakeover, { micUplink: Boolean(body.mic) });
        else if (body.action === 'hangup') result = await session.voice.hangup();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, result, voice: session.voice.status() }));
        return;
      }

      // ── Authenticated Appliance Routes (QR, 1-Tap Approvals, Notebook Cell Ask, Encrypted Backup) ──

      if (req.method === 'GET' && pathname === '/api/appliance/qr') {
        const text = u.searchParams.get('text') || `http://${detectLanIpv4()}:${port}/app.html`;
        const svg = renderQrSvg(text);
        res.writeHead(200, { 'content-type': MIME['.svg'], 'cache-control': 'no-cache' });
        res.end(svg);
        return;
      }

      if (pathname === '/api/appliance/2fa') {
        if (req.method === 'GET') {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, enabled: applianceAuth.isTotpEnabled() }));
          return;
        }
        if (req.method === 'POST') {
          const body = await readJsonBody(req);
          if (body.action === 'disable') {
            applianceAuth.disableTotp();
            res.writeHead(200, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: true, enabled: false }));
            return;
          }
          const enrolled = await applianceAuth.enrollTotp({
            secret: body.secret || '',
            account: body.account || 'operator',
            issuer: 'Baffle',
          });
          if (session?.vault?.unlocked) {
            await session.vault.set('totp/baffle', enrolled.uri);
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: true,
              enabled: true,
              uri: enrolled.uri,
              secret: enrolled.secret,
              qrSvg: renderQrSvg(enrolled.uri),
            }),
          );
          return;
        }
      }

      if (pathname === '/api/sip/sms') {
        if (req.method === 'GET') {
          const doPoll = u.searchParams.get('poll') === '1';
          if (
            doPoll &&
            session?.vault?.unlocked &&
            session.vault.has('voipms/api_user') &&
            session.vault.has('voipms/api_password')
          ) {
            const { pollVoipmsSmsInbox } = await import('../channels/voice/voipms_sms.js');
            const polled = await pollVoipmsSmsInbox({
              apiUser: session.vault.get('voipms/api_user'),
              apiPassword: session.vault.get('voipms/api_password'),
              did: session.vault.has('sip/callerid') ? session.vault.get('sip/callerid') : '',
              sanitizer: session.sanitizer,
              fetchImpl,
            });
            session.smsInbox?.ingestBatch(polled.messages);
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: true,
              messages: session?.smsInbox ? session.smsInbox.list({ limit: 25 }) : [],
            }),
          );
          return;
        }
      }

      if (req.method === 'GET' && pathname === '/api/appliance/approvals') {
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, approvals: approvalQueue.list() }));
        return;
      }

      if (req.method === 'POST' && pathname.startsWith('/api/appliance/approvals/')) {
        const aid = decodeURIComponent(pathname.slice('/api/appliance/approvals/'.length));
        const body = await readJsonBody(req);
        const resolved = approvalQueue.resolveApproval(aid, {
          allow: Boolean(body.allow),
          reason: body.reason || '',
        });
        if (!resolved) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Approval request not found or already resolved' }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, resolved }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/ask') {
        if (!session) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active Baffle session attached' }));
          return;
        }
        const body = await readJsonBody(req);
        const prompt = String(body.prompt || '').trim();
        if (!prompt) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Prompt required' }));
          return;
        }
        const sb = getSwitchboard();
        const thr = sb.createThread({
          kind: 'notebook-task',
          remote: 'operator',
          callerName: 'Notebook Cell',
          subject: prompt.slice(0, 64),
          source: 'app.html',
          status: 'running',
        });
        await sb.attachAgentToThread(thr.id, {
          session,
          goal: prompt,
          awaitCompletion: Boolean(body.awaitCompletion),
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, thread: sb.getThread(thr.id) }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/backup/export') {
        const body = await readJsonBody(req);
        const backup = await exportApplianceBackup({
          home,
          passphrase: body.passphrase,
          fastForTests,
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, backup }));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/appliance/ddns') {
        const publicIpv4 = await detectPublicIpv4({ fetchImpl });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, publicIpv4, ddns: ddnsUpdater.publicStatus() }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/ddns') {
        const body = await readJsonBody(req);
        if (body.action === 'sync') {
          const synced = await ddnsUpdater.syncNow({ force: true });
          res.writeHead(synced.ok ? 200 : 400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify(synced));
          return;
        }
        const result = await ddnsUpdater.configure({
          enabled: body.enabled !== false,
          provider: body.provider || 'duckdns',
          domain: body.domain || '',
          token: body.token || '',
          zoneId: body.zoneId || '',
        });
        if (result && result.ok === false) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify(result));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, result, ddns: ddnsUpdater.publicStatus() }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/appliance/backup/import') {
        const body = await readJsonBody(req);
        const restored = await importApplianceBackup({
          home,
          bundle: body.bundle,
          passphrase: body.passphrase,
          fastForTests,
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, restored }));
        return;
      }

      const pageFile = staticPages.get(pathname);
      if (req.method === 'GET' && pageFile && fs.existsSync(pageFile)) {
        const ext = path.extname(pageFile);
        res.writeHead(200, {
          'content-type': MIME[ext] || 'text/html; charset=utf-8',
          'cache-control': 'no-cache',
        });
        fs.createReadStream(pageFile).pipe(res);
        return;
      }

      res.writeHead(404, { 'content-type': MIME['.json'] });
      res.end(JSON.stringify({ ok: false, error: `Not found: ${pathname}` }));
    } catch (err) {
      res.writeHead(500, { 'content-type': MIME['.json'] });
      res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
    }
  });

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, resolve);
  });

  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : port;
  const displayHost = host === '0.0.0.0' ? '127.0.0.1' : host;
  const url = `http://${displayHost}:${actualPort}`;

  return {
    host,
    port: actualPort,
    url,
    appUrl: `${url}/app.html`,
    serveUrl: `${url}/serve.html`,
    labUrl: `${url}/lab.html`,
    forgeUrl: `${url}/forge.html`,
    sipUrl: `${url}/sip.html`,
    templateUrl: `${url}/template.html`,
    applianceAuth,
    approvalQueue,
    ddnsUpdater,
    get deception() {
      return getDeception();
    },
    broadcast,
    attachSession,
    close: async () => {
      if (pollTimer) clearInterval(pollTimer);
      ddnsUpdater.stop();
      unsubModal?.();
      unsubForge?.();
      unsubSwitchboard?.();
      for (const c of sseClients) {
        try {
          c.end();
        } catch {
          /* ignore */
        }
      }
      sseClients.clear();
      try {
        db?.close?.();
      } catch {
        /* ignore */
      }
      await new Promise((resolve) => server.close(() => resolve()));
    },
  };
}