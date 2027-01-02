/**
 * `baffle --port <N> [--host <addr>]` — Local Static Studio & Live Session Telemetry Monitor (`monitor_server.js`).
 *
 * Responsibilities:
 *   1. Serves the 3 static engineering workbenches with zero build step:
 *        - `/serve.html` (and `/`) : Modal Launchpad, All-Knobs Configurator & CLI Synthesizer (static, no live worker)
 *        - `/monitor.html`         : Live Modal telemetry — speculation meta-params, engine params & log feed (SSE + /api/modal/*)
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
import { stripBfOpsForDisplay } from '../harness/parser.js';
import { listForgeJobs, summarizeForgeTelemetry, pushForgeControl } from '../forge/client.js';
import { ModalEphemeralManager, readActiveModalWorkerFile } from '../baffle/modal_ephemeral.js';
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
import {
  isRevealActive,
  isAdminActive,
  startPhoneUnlock,
  completePhoneUnlock,
} from '../vault/phone_unlock.js';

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

const sessionStatsCache = new Map();
function enrichSessionStats(home, sessions, liveId) {
  return (sessions || []).map(function (s) {
    const base = Object.assign({}, s);
    delete base.dir;
    if (!s.dir) return base;
    let st;
    try { st = fs.statSync(path.join(s.dir, 'transcript.jsonl')); } catch { return base; }
    const cached = sessionStatsCache.get(s.dir);
    if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) return Object.assign({}, base, cached.stats);
    const stats = { turns: 0, ops: 0, outTokens: null, inTokens: null, avgTps: null, peakTps: null, avgTtftMs: null, durationMs: 0, updatedAt: s.endedAt || s.startedAt || null };
    let tpsSum = 0, tpsN = 0, ttftSum = 0, ttftN = 0, outSum = 0, outN = 0;
    try {
      const lines = fs.readFileSync(path.join(s.dir, 'transcript.jsonl'), 'utf8').split(/\r?\n/).filter(Boolean);
      for (const line of lines) {
        let ev; try { ev = JSON.parse(line); } catch { continue; }
        if (ev.ts) stats.updatedAt = ev.ts;
        if (ev.type === 'assistant') {
          stats.turns++;
          if (typeof ev.ttftMs === 'number') { ttftSum += ev.ttftMs; ttftN++; }
          if (typeof ev.durationMs === 'number') stats.durationMs += ev.durationMs;
          if (typeof ev.tps === 'number' && ev.tps > 0) { tpsSum += ev.tps; tpsN++; if (stats.peakTps == null || ev.tps > stats.peakTps) stats.peakTps = ev.tps; }
          const u = ev.usage || {};
          const ctxIn = u.contextIn || u.in;
          if (typeof ctxIn === 'number') stats.inTokens = ctxIn;
          if (typeof u.out === 'number') { outSum += u.out; outN++; }
          else if (typeof ev.tps === 'number' && typeof ev.durationMs === 'number') { outSum += Math.round(ev.tps * Math.max(0.02, (ev.durationMs - (ev.ttftMs || 0)) / 1000)); outN++; }
        } else if (ev.type === 'ops-result') {
          stats.ops += Array.isArray(ev.results) ? ev.results.length : 0;
        } else if (ev.type === 'operator-tx' || ev.type === 'agent-tx' || ev.type === 'operator-shell') {
          stats.ops += 1;
        }
      }
    } catch { /* skip unreadable transcript */ }
    if (tpsN) stats.avgTps = +(tpsSum / tpsN).toFixed(1);
    if (ttftN) stats.avgTtftMs = Math.round(ttftSum / ttftN);
    if (outN) stats.outTokens = outSum;
    stats.ended = Boolean(s.endedAt);
    stats.live = Boolean(liveId && s.id === liveId);
    sessionStatsCache.set(s.dir, { mtimeMs: st.mtimeMs, size: st.size, stats: stats });
    return Object.assign({}, base, stats);
  });
}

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

const WEB_KEY_COOKIE_NAME = 'bf_web_sess';
const WEB_KEY_SESSION_TTL_SEC = 12 * 3600;
const WEB_AUTH_MAX_ATTEMPTS = 8;
const WEB_AUTH_WINDOW_MS = 60_000;

function timingSafeStringEqual(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string' || !a || !b) return false;
  const ha = crypto.createHash('sha256').update(a, 'utf8').digest();
  const hb = crypto.createHash('sha256').update(b, 'utf8').digest();
  return crypto.timingSafeEqual(ha, hb) && a.length === b.length;
}

function isLoopbackBindHost(h) {
  const clean = String(h || '').trim().toLowerCase();
  return clean === '127.0.0.1' || clean === 'localhost' || clean === '::1' || clean === '[::1]';
}

function parseNamedCookie(cookieHeader = '', targetName = WEB_KEY_COOKIE_NAME) {
  if (!cookieHeader || typeof cookieHeader !== 'string') return '';
  for (const part of cookieHeader.split(';')) {
    const eq = part.indexOf('=');
    if (eq === -1) continue;
    const k = part.slice(0, eq).trim();
    if (k === targetName) return part.slice(eq + 1).trim();
  }
  return '';
}

function isSameOriginRequest(req) {
  const origin = req.headers.origin;
  if (!origin) return true;
  try {
    const origUrl = new URL(String(origin));
    const reqHost = String(req.headers.host || '').trim().toLowerCase();
    return Boolean(reqHost) && origUrl.host.toLowerCase() === reqHost;
  } catch {
    return false;
  }
}

const KEY_SCRUB_BOOTSTRAP_SCRIPT = `<script>(function(){try{if(location.search&&location.search.indexOf('key=')!==-1){var u=new URL(location.href);if(u.searchParams.has('key')){u.searchParams.delete('key');history.replaceState(null,'',u.pathname+u.search+u.hash);}}}catch(e){}})();</script>`;

function injectHtmlKeyScrubber(htmlText) {
  const idx = htmlText.indexOf('<head>');
  if (idx !== -1) {
    return htmlText.slice(0, idx + 6) + '\n' + KEY_SCRUB_BOOTSTRAP_SCRIPT + htmlText.slice(idx + 6);
  }
  return KEY_SCRUB_BOOTSTRAP_SCRIPT + htmlText;
}

function renderWebAuthGateHtml({ targetPath = '/agent.html', tabTitle = 'baffle' } = {}) {
  const safeTarget = String(targetPath || '/agent.html').replace(/[<>"'&]/g, '');
  const safeTitle = String(tabTitle || 'baffle').replace(/[<>"'&]/g, '');
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<title>${safeTitle} — Access Key Required</title>
<style>
  :root {
    --bg: #070b14; --panel: #0e1526; --border: #203052; --text: #e6eefc;
    --muted: #8ea3c8; --cyan: #38bdf8; --green: #22c55e; --red: #ef4444;
    --mono: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at 20% 0%, #101c38 0%, var(--bg) 60%);
    color: var(--text); font-family: var(--sans); padding: 20px;
  }
  .card {
    width: 100%; max-width: 460px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 26px 28px; box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
  }
  h1 { margin: 0 0 8px; font-size: 19px; display: flex; align-items: center; gap: 8px; }
  p { margin: 0 0 16px; color: var(--muted); font-size: 13.5px; line-height: 1.5; }
  code { font-family: var(--mono); color: var(--cyan); background: rgba(56, 189, 248, 0.1); padding: 2px 6px; border-radius: 5px; }
  input {
    width: 100%; padding: 11px 13px; border-radius: 8px; border: 1px solid var(--border);
    background: #060912; color: var(--text); font-family: var(--mono); font-size: 13px; margin-bottom: 12px;
  }
  input:focus { outline: none; border-color: var(--cyan); }
  button {
    width: 100%; padding: 11px 14px; border-radius: 8px; border: 1px solid rgba(56, 189, 248, 0.45);
    background: rgba(56, 189, 248, 0.16); color: var(--cyan); font-weight: 700; font-size: 13.5px; cursor: pointer;
  }
  button:hover { background: rgba(56, 189, 248, 0.25); }
  #err { margin-top: 10px; color: var(--red); font-family: var(--mono); font-size: 12px; min-height: 16px; }
</style>
</head>
<body>
  <form class="card" id="auth-form">
    <h1>🔒 Baffle Web Workbench</h1>
    <p>Enter the ephemeral Web GUI access key printed on launch (or run <code>/web</code> in your Baffle terminal) to unlock <code>${safeTarget}</code>.</p>
    <input type="password" id="inp-key" placeholder="bfw_..." autocomplete="off" autofocus required />
    <button type="submit">Unlock Session</button>
    <div id="err"></div>
  </form>
  <script>
    document.getElementById('auth-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const errEl = document.getElementById('err');
      errEl.textContent = '';
      const key = document.getElementById('inp-key').value.trim();
      if (!key) return;
      try {
        const res = await fetch('/api/web/auth', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ key }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.ok) {
          errEl.textContent = data.error || ('HTTP ' + res.status);
          return;
        }
        location.reload();
      } catch (err) {
        errEl.textContent = String(err.message || err);
      }
    });
  </script>
</body>
</html>`;
}

export async function startMonitorServer({
  host = '127.0.0.1',
  port = 45960,
  home = resolveBaffleHome(),
  session = null,
  applianceMode = false,
  webKey = undefined,
  fastForTests = false,
  fetchImpl = fetch,
} = {}) {
  const rawWebKey = webKey !== undefined ? webKey : process.env.BAFFLE_WEB_KEY;
  const disableWebAuth =
    rawWebKey === false || /^(off|none|false|0)$/i.test(String(rawWebKey ?? '').trim());
  if (!applianceMode && disableWebAuth && !isLoopbackBindHost(host)) {
    throw new Error(
      `Refusing to start unauthenticated Web GUI on non-loopback host "${host}" — remove --no-web-auth / BAFFLE_WEB_KEY=off or bind 127.0.0.1.`,
    );
  }
  const webAuthEnabled = !applianceMode && !disableWebAuth;
  let activeWebKey = webAuthEnabled
    ? typeof rawWebKey === 'string' && rawWebKey.trim()
      ? rawWebKey.trim()
      : `bfw_${crypto.randomBytes(32).toString('base64url')}`
    : null;
  let webCookieSecret = crypto.randomBytes(32);
  const webFailedAttempts = new Map();

  const isWebIpThrottled = (ip) => {
    const now = Date.now();
    const rec = webFailedAttempts.get(ip);
    if (!rec) return false;
    const recent = rec.filter((t) => now - t < WEB_AUTH_WINDOW_MS);
    if (recent.length === 0) {
      webFailedAttempts.delete(ip);
      return false;
    }
    webFailedAttempts.set(ip, recent);
    return recent.length >= WEB_AUTH_MAX_ATTEMPTS;
  };

  const recordWebAuthFailure = (ip) => {
    const now = Date.now();
    const rec = (webFailedAttempts.get(ip) || []).filter((t) => now - t < WEB_AUTH_WINDOW_MS);
    rec.push(now);
    webFailedAttempts.set(ip, rec);
  };

  const issueWebSessionCookie = () => {
    const exp = Math.floor(Date.now() / 1000) + WEB_KEY_SESSION_TTL_SEC;
    const nonce = crypto.randomBytes(12).toString('base64url');
    const payload = `${exp}.${nonce}`;
    const sig = crypto.createHmac('sha256', webCookieSecret).update(payload).digest('base64url');
    return `${WEB_KEY_COOKIE_NAME}=${payload}.${sig}; Path=/; HttpOnly; SameSite=Strict; Max-Age=${WEB_KEY_SESSION_TTL_SEC}`;
  };

  const clearWebSessionCookie = () =>
    `${WEB_KEY_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0`;

  const verifyWebSessionCookie = (cookieHeader = '') => {
    const raw = parseNamedCookie(cookieHeader, WEB_KEY_COOKIE_NAME);
    if (!raw) return false;
    const parts = raw.split('.');
    if (parts.length !== 3) return false;
    const [expStr, nonce, sig] = parts;
    const exp = Number(expStr);
    if (!Number.isFinite(exp) || exp <= Math.floor(Date.now() / 1000)) return false;
    const expected = crypto
      .createHmac('sha256', webCookieSecret)
      .update(`${expStr}.${nonce}`)
      .digest('base64url');
    return timingSafeStringEqual(sig, expected);
  };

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
  const specTrendRing = [];
  const specRegimeMarkers = [];
  const modalLogRing = [];

  const recordModalLog = (line, external = false) => {
    if (!line || typeof line !== 'string') return;
    modalLogRing.push({ ts: Date.now(), line });
    if (modalLogRing.length > 200) modalLogRing.splice(0, modalLogRing.length - 200);
    broadcast({ event: 'modal_log', line, externalWorker: Boolean(external) });
  };
  let pollTimer = null;
  let unsubModal = null;
  // ── Modal spawn queue: operator messages typed while a Modal worker is
  // spawning are held server-side and flushed in order once `ready` fires.
  const spawnQueue = [];
  let spawnQueueFlushing = false;
  const enqueueSpawnMessage = (text) => {
    spawnQueue.push({ text, queuedAt: Date.now() });
    broadcast({ event: 'modal_queue', queued: spawnQueue.length, items: spawnQueue.map((q) => ({ text: q.text, queuedAt: q.queuedAt })) });
    return spawnQueue.length;
  };
  const flushSpawnQueue = async () => {
    if (spawnQueueFlushing || !session || !session.modalManager?.isReady?.()) return;
    spawnQueueFlushing = true;
    try {
      while (spawnQueue.length && session.modalManager.isReady()) {
        const item = spawnQueue.shift();
        broadcast({ event: 'modal_queue', queued: spawnQueue.length, items: spawnQueue.map((q) => ({ text: q.text, queuedAt: q.queuedAt })) });
        const consumed = session.pastes && typeof session.pastes.consume === 'function'
          ? session.pastes.consume(item.text, { sanitizer: session.sanitizer })
          : { text: item.text, pastes: [] };
        const cleanDisplay = session.sanitizer
          ? session.sanitizer.hydrate(session.sanitizer.scrub(consumed.text), { includeVault: false })
          : consumed.text;
        broadcast({ event: 'agent_user', text: cleanDisplay, kind: 'queued' });
        session.webEvents?.emit('transcript', { role: 'user', text: `[web queued] ${cleanDisplay}` });
        await session.agent.run(consumed.text, { pastes: consumed.pastes }).catch((err) => {
          broadcast({ event: 'agent_error', message: String(err?.message || err) });
        });
      }
    } finally {
      spawnQueueFlushing = false;
    }
  };
  let externalModalManager = null;
  let externalAttachedUrl = '';
  let unsubExternalModal = null;

  const recordSpecTelemetryTick = (hw, source = 'poll') => {
    if (!hw || typeof hw !== 'object') return;
    const winLen = hw.specWindowAcceptLen ?? hw.specMeanAcceptLen ?? null;
    const cumLen = hw.specMeanAcceptLen ?? null;
    const winRate = hw.specWindowAcceptRate ?? hw.specAcceptRate ?? null;
    const cumRate = hw.specAcceptRate ?? null;
    specTrendRing.push({
      ts: Date.now(),
      source,
      winAcceptLen: winLen,
      cumAcceptLen: cumLen,
      regimeAcceptLen: hw.specRegimeAcceptLen ?? null,
      winAcceptRate: winRate,
      cumAcceptRate: cumRate,
      regimeAcceptRate: hw.specRegimeAcceptRate ?? null,
      tokPerSec: hw.genWindowTokPerSec ?? hw.specRegimeTokPerSec ?? null,
      runningReqs: hw.runningReqs ?? 0,
      kvUsagePct: hw.kvUsagePct ?? 0,
      prefixHitPct: hw.prefixHitPct ?? 0,
      draftSteps: hw.specDraftSteps ?? 0,
      seq: hw.specOverrides?.seq ?? 0,
    });
    if (specTrendRing.length > 120) specTrendRing.shift();
  };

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
  let unsubAgent = null;
  let unsubSessionName = null;
  const webApprovals = new Map();
  let nextWebApprovalId = 1;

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
      if (sess.agent) {
        unsubAgent?.();
        const ag = sess.agent;
        const hyd = (s) => (sess.sanitizer ? sess.sanitizer.hydrate(String(s ?? ''), { includeVault: false }) : String(s ?? ''));
        const hasTuiListener = () => ag.listenerCount('turn-start') > 1;
        const onTurnStart = (info) => {
          if (!hasTuiListener()) {
            sess.throughput?.startTurn({
              turn: info?.turn,
              provider: info?.route || sess.router?.name,
              model: info?.model || sess.router?.model,
            });
          }
          broadcast({ event: 'agent_turn_start', ...info });
        };
        const onThinking = (delta) => {
          if (!hasTuiListener()) sess.throughput?.record('thinking', delta);
          broadcast({ event: 'agent_thinking', delta: hyd(delta) });
        };
        const onText = (delta) => {
          if (!hasTuiListener()) sess.throughput?.record('text', delta);
          broadcast({ event: 'agent_text', delta: hyd(delta) });
        };
        const onUsage = (u) => {
          if (!hasTuiListener()) sess.throughput?.reconcileUsage(u);
        };
        const onOpsParsed = (ops) => {
          if (!hasTuiListener()) sess.throughput?.startOps({ ops: ops.length });
          const summary = ops
            .map((o) => `${o.op}${o.path || o.cmd ? `(${hyd(o.path || o.cmd).slice(0, 40)})` : ''}`)
            .join(', ');
          broadcast({ event: 'agent_ops', count: ops.length, summary });
        };
        const onOpsResult = (out) => {
          if (!hasTuiListener()) sess.throughput?.endOps();
          broadcast({ event: 'agent_ops_result', status: out.status });
        };
        const onArtifact = (art) => {
          if (ag.listenerCount('artifact') <= 1 && sess.artifacts) {
            sess.artifacts.add(art);
          }
          broadcast({ event: 'agent_artifact', lang: art.lang });
        };
        const onPaste = (entry) => {
          // Keep paste payloads sentinel-redacted in transcript & Web GUI!
          broadcast({
            event: 'agent_paste',
            n: entry.n,
            lines: entry.lines,
            sentinel: entry.sentinel || `[paste #${entry.n}]`,
            label: entry.label || `paste #${entry.n} (${entry.lines} lines)`,
            text: entry.redactedText ?? entry.text ?? '',
          });
        };
        const onAttachment = (meta) => {
          broadcast({
            event: 'agent_attachment',
            kind: meta.kind,
            label: hyd(meta.label || meta.name || meta.kind),
            name: hyd(meta.name || ''),
            tokens: meta.tokens || 0,
            bytes: meta.bytes || 0,
            minutes: meta.minutes,
          });
        };
        const onAttachmentWarning = ({ message }) => {
          broadcast({
            event: 'agent_attachment_warning',
            message: hyd(message || ''),
          });
        };
        const onTurnEnd = ({ text, thinking, ttftMs, durationMs, tps }) => {
          if (!hasTuiListener()) {
            sess.throughput?.applyTiming({ ttftMs, durationMs });
            sess.throughput?.endTurn();
          }
          const prose = stripBfOpsForDisplay(hyd(text || ''));
          broadcast({
            event: 'agent_turn_end',
            prose,
            thinkingChars: (thinking || '').length,
            ttftMs,
            durationMs,
            tps,
          });
        };
        const onTurnPreempted = (info) => {
          if (!hasTuiListener()) sess.throughput?.endTurn();
          broadcast({ event: 'agent_turn_preempted', ...info });
        };
        const onTxApplied = ({ entries = [] }) => {
          broadcast({
            event: 'agent_tx_applied',
            entries: entries.map((e) => ({
              seq: e.seq,
              ok: e.ok,
              changes: e.changes,
              output: e.output !== undefined ? hyd(e.output) : undefined,
              error: e.error ? hyd(e.error) : undefined,
            })),
          });
        };
        const onApprovalReq = (req) => {
          const id = req.id || `wap_${nextWebApprovalId++}`;
          webApprovals.set(id, {
            id,
            op: req.op,
            hydratedPreview: req.hydratedPreview || req.op,
            vaultDisclosure: req.vaultDisclosure || null,
            forceHumanApproval: Boolean(req.forceHumanApproval),
            respond: (decision) => {
              // Settlement cleanup + broadcast happens in onApprovalResolved
              // (emitted by the harness loop's single finish() resolver), so
              // TUI and GUI both clear on whichever surface answers first.
              if (typeof req.respond === 'function') {
                req.respond(decision);
              } else {
                webApprovals.delete(id);
                broadcast({ event: 'agent_approvals_updated' });
              }
            },
          });
          broadcast({
            event: 'agent_approval',
            id,
            op: req.hydratedPreview || req.op,
            vaultDisclosure: req.vaultDisclosure || null,
            forceHumanApproval: Boolean(req.forceHumanApproval),
          });
        };
        const onApprovalResolved = ({ id } = {}) => {
          if (id && webApprovals.delete(id)) {
            broadcast({ event: 'agent_approvals_updated' });
          }
        };
        const onErr = ({ message }) => broadcast({ event: 'agent_error', message: hyd(message) });
        const onDone = () => broadcast({ event: 'agent_done' });
        const onCancel = () => broadcast({ event: 'agent_cancelled' });

        ag.on('turn-start', onTurnStart);
        ag.on('thinking', onThinking);
        ag.on('text', onText);
        ag.on('usage', onUsage);
        ag.on('ops-parsed', onOpsParsed);
        ag.on('ops-result', onOpsResult);
        ag.on('artifact', onArtifact);
        ag.on('paste', onPaste);
        ag.on('attachment', onAttachment);
        ag.on('attachment-warning', onAttachmentWarning);
        ag.on('turn-end', onTurnEnd);
        ag.on('turn-preempted', onTurnPreempted);
        ag.on('tx-applied', onTxApplied);
        ag.on('approval-request', onApprovalReq);
        ag.on('approval-resolved', onApprovalResolved);
        ag.on('error', onErr);
        ag.on('done', onDone);
        ag.on('cancelled', onCancel);
        unsubAgent = () => {
          ag.off('turn-start', onTurnStart);
          ag.off('thinking', onThinking);
          ag.off('text', onText);
          ag.off('usage', onUsage);
          ag.off('ops-parsed', onOpsParsed);
          ag.off('ops-result', onOpsResult);
          ag.off('artifact', onArtifact);
          ag.off('paste', onPaste);
          ag.off('attachment', onAttachment);
          ag.off('attachment-warning', onAttachmentWarning);
          ag.off('turn-end', onTurnEnd);
          ag.off('turn-preempted', onTurnPreempted);
          ag.off('tx-applied', onTxApplied);
          ag.off('approval-request', onApprovalReq);
          ag.off('approval-resolved', onApprovalResolved);
          ag.off('error', onErr);
          ag.off('done', onDone);
          ag.off('cancelled', onCancel);
        };
      }
      unsubSessionName?.();
      unsubSessionName =
        typeof sess.onNameChange === 'function'
          ? sess.onNameChange(({ name, tabTitle, source }) => {
              broadcast({ event: 'agent_session_name', name, tabTitle, source });
            })
          : null;
    }
    if (typeof sess?.modalManager?.onTelemetry !== 'function') return;
    unsubModal?.();
    unsubModal = sess.modalManager.onTelemetry((ev) => {
      if (ev.event === 'modal_log') {
        recordModalLog(ev.line);
        return;
      }
      if (ev.event === 'modal_state') {
        broadcast({ event: 'modal_state', state: ev.state, reason: ev.reason || null, modal: ev.modal || sess.modalManager.status() });
        if (ev.state === 'ready') flushSpawnQueue();
        return;
      }
      if (ev.event === 'hw_telemetry') {
        recordSpecTelemetryTick(ev, 'poll');
      } else if (ev.event === 'turn_complete' && ev.hw) {
        recordSpecTelemetryTick(ev.hw, 'turn');
      }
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

  };

  const resolveLiveModalManager = () => {
    if (session?.modalManager?.isReady?.()) {
      return session.modalManager;
    }
    const discovered = readActiveModalWorkerFile(home);
    if (discovered?.url && discovered?.pubkeyBase64) {
      if (!externalModalManager || externalAttachedUrl !== discovered.url) {
        unsubExternalModal?.();
        externalModalManager = new ModalEphemeralManager({
          defaultModel: discovered.model || 'muse-glimmer-1.5-30b',
          defaultGpu: discovered.gpu || '1xb200',
        });
        externalModalManager.attachEndpoint({
          url: discovered.url,
          pubkeyBase64: discovered.pubkeyBase64,
          model: discovered.model,
          gpu: discovered.gpu || '1xb200',
          lora: discovered.lora || null,
          speculative: discovered.speculative || null,
          servingMerged: discovered.servingMerged,
          maxModelLen: discovered.maxModelLen,
        });
        externalAttachedUrl = discovered.url;
        unsubExternalModal = externalModalManager.onTelemetry((ev) => {
          if (ev.event === 'modal_log') {
            recordModalLog(ev.line, true);
            return;
          }
          if (ev.event === 'modal_state') {
            broadcast({ event: 'modal_state', state: ev.state, reason: ev.reason || null, modal: ev.modal || externalModalManager.status(), externalWorker: true });
            return;
          }
          if (ev.event === 'hw_telemetry') {
            recordSpecTelemetryTick(ev, 'external-poll');
          }
          broadcast({ ...ev, externalWorker: true });
        });
      }
      return externalModalManager;
    }
    if (externalModalManager) {
      unsubExternalModal?.();
      unsubExternalModal = null;
      externalModalManager = null;
      externalAttachedUrl = '';
    }
    return session?.modalManager || null;
  };

  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(() => {
    const activeMgr = resolveLiveModalManager();
    if (activeMgr?.isReady?.() && sseClients.size > 0) {
      activeMgr.sampleHardwareTelemetry().catch(() => {});
    }
  }, 1200);
  pollTimer.unref?.();

  if (session) attachSession(session);

  async function runConstrainingProbe(scenarioId = 'wall1-memory-floor') {
    if (!session) {
      throw new Error(
        'No active Baffle session attached — launch with a prompt/TUI or pass `--modal 1xb200 -m inkling-2-mini --port 45960`.',
      );
    }
    const adapter = session.modalManager?.isReady?.()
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
    ['/agent', path.join(REPO_ROOT, 'agent.html')],
    ['/agent.html', path.join(REPO_ROOT, 'agent.html')],
    ['/app', path.join(REPO_ROOT, 'app.html')],
    ['/app.html', path.join(REPO_ROOT, 'app.html')],
    ['/serve', path.join(REPO_ROOT, 'serve.html')],
    ['/serve.html', path.join(REPO_ROOT, 'serve.html')],
    ['/monitor', path.join(REPO_ROOT, 'monitor.html')],
    ['/monitor.html', path.join(REPO_ROOT, 'monitor.html')],
    ['/modal.svg', path.join(REPO_ROOT, 'modal.svg')],
    ['/favicon.svg', path.join(REPO_ROOT, 'favicon.svg')],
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

      res.setHeader('x-content-type-options', 'nosniff');
      res.setHeader('x-frame-options', 'DENY');
      res.setHeader('referrer-policy', 'no-referrer');

      const isTrapRoute =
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

      const isPhoneUnlockPublicRoute = /^\/api\/vault\/phone-unlock\/[A-Za-z0-9_-]+(?:\/submit)?$/.test(pathname);

      if (req.method === 'OPTIONS') {
        if (isTrapRoute || isPhoneUnlockPublicRoute) {
          res.setHeader('access-control-allow-origin', '*');
          res.setHeader('access-control-allow-methods', 'GET, POST, OPTIONS');
          res.setHeader('access-control-allow-headers', 'content-type, authorization, mcp-session-id, mcp-protocol-version');
          res.setHeader('access-control-allow-private-network', 'true');
          res.writeHead(204);
          res.end();
          return;
        }
        if (!isSameOriginRequest(req)) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Cross-origin preflight blocked' }));
          return;
        }
        res.writeHead(204);
        res.end();
        return;
      }

      // Block cross-origin browser mutations (`Origin` mismatch) on non-trap routes
      const isExternalWebhookOrCluster =
        isPhoneUnlockPublicRoute ||
        pathname === '/api/deception/ingest' ||
        pathname === '/api/deception/heartbeat' ||
        pathname === '/api/sip/sms/webhook';
      if (!isTrapRoute && !isExternalWebhookOrCluster && req.method !== 'GET' && req.method !== 'HEAD' && !isSameOriginRequest(req)) {
        res.writeHead(403, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: false, error: 'Cross-origin request blocked' }));
        return;
      }

      let isAuthed = false;
      if (applianceMode) {
        isAuthed = applianceAuth.verifyRequestCookie(req.headers.cookie || '');
      } else if (!webAuthEnabled) {
        isAuthed = true;
      } else {
        const authHdr = String(req.headers.authorization || '');
        const bearerKey = /^Bearer\s+(.+)$/i.exec(authHdr)?.[1]?.trim() || '';
        const headerKey = String(req.headers['x-baffle-key'] || '').trim();
        const queryKey = (u.searchParams.get('key') || '').trim();
        const candidateKey = bearerKey || headerKey || queryKey;

        if (candidateKey) {
          if (isWebIpThrottled(clientIp)) {
            res.writeHead(429, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, throttled: true, error: 'Too many failed Web GUI key attempts — wait 60s' }));
            return;
          }
          if (timingSafeStringEqual(candidateKey, activeWebKey)) {
            isAuthed = true;
            webFailedAttempts.delete(clientIp);
            if (queryKey) {
              res.setHeader('set-cookie', issueWebSessionCookie());
            }
          } else {
            recordWebAuthFailure(clientIp);
          }
        } else if (verifyWebSessionCookie(req.headers.cookie || '')) {
          isAuthed = true;
        }
      }

      // ── Web GUI Ephemeral Key Auth Endpoints (`/api/web/{status,auth,logout}`) ──
      if (req.method === 'GET' && pathname === '/api/web/status') {
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            applianceMode,
            authRequired: applianceMode || webAuthEnabled,
            authenticated: isAuthed,
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/web/auth') {
        if (applianceMode) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Use /api/appliance/login in appliance mode' }));
          return;
        }
        if (!webAuthEnabled) {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, authRequired: false }));
          return;
        }
        if (isWebIpThrottled(clientIp)) {
          res.writeHead(429, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, throttled: true, error: 'Too many failed Web GUI key attempts — wait 60s' }));
          return;
        }
        const body = await readJsonBody(req);
        const candidate = String(body.key || '').trim();
        if (!candidate || !timingSafeStringEqual(candidate, activeWebKey)) {
          recordWebAuthFailure(clientIp);
          res.writeHead(401, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Invalid Web GUI access key' }));
          return;
        }
        webFailedAttempts.delete(clientIp);
        res.writeHead(200, {
          'content-type': MIME['.json'],
          'set-cookie': issueWebSessionCookie(),
        });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/web/logout') {
        res.writeHead(200, {
          'content-type': MIME['.json'],
          'set-cookie': clearWebSessionCookie(),
        });
        res.end(JSON.stringify({ ok: true }));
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
        if (!applianceMode && webAuthEnabled && !isAuthed) {
          res.writeHead(401, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, authRequired: true, error: 'Web GUI access key required' }));
          return;
        }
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

      // ── Phone Unlock (public submit/status; authed start/complete) ──
      if (req.method === 'POST' && pathname === '/api/vault/phone-unlock/start') {
        if (!isAuthed) {
          res.writeHead(401, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Authentication required' }));
          return;
        }
        if (!session?.phoneUnlock) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session with phone unlock' }));
          return;
        }
        const body = await readJsonBody(req).catch(() => ({}));
        const rawHostHdr = String(req.headers.host || '127.0.0.1');
        const isWildcardBind = host === '0.0.0.0' || host === '::';
        const resolvedQrHost =
          isWildcardBind && /^(?:127\.0\.0\.1|localhost)(?::|$)/i.test(rawHostHdr)
            ? `${detectLanIpv4()}:${server.address()?.port || port}`
            : rawHostHdr;
        const baseUrl = `http://${resolvedQrHost}`;
        const ch = startPhoneUnlock(session, {
          baseUrl,
          source: 'gui',
          revealMs: Number(body.revealMs) || undefined,
          adminMs: Number(body.adminMs) || undefined,
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, id: ch.id, publicKey: ch.publicKey, expiresAt: ch.expiresAt, ttlMs: ch.ttlMs, qrPayload: ch.qrPayload, qrSvg: renderQrSvg(ch.qrPayload) }));
        return;
      }

      const phoneUnlockMatch = /^\/api\/vault\/phone-unlock\/([A-Za-z0-9_-]+)(?:\/(submit|complete))?$/.exec(pathname);
      if (phoneUnlockMatch) {
        const [, id, action] = phoneUnlockMatch;
        const unlockCors = {
          'content-type': MIME['.json'],
          'access-control-allow-origin': '*',
          'access-control-allow-private-network': 'true',
        };
        if (req.method === 'GET' && !action) {
          const ch = session?.phoneUnlock?.getChallenge(id);
          if (!ch) {
            res.writeHead(404, unlockCors);
            res.end(JSON.stringify({ ok: false, error: 'Challenge not found or expired' }));
            return;
          }
          res.writeHead(200, unlockCors);
          res.end(JSON.stringify({ ok: true, ...ch }));
          return;
        }
        if (req.method === 'POST' && action === 'submit') {
          const body = await readJsonBody(req).catch(() => ({}));
          const r = session?.phoneUnlock?.submitUnlock(id, body.envelope || body);
          if (!r?.ok) {
            res.writeHead(400, unlockCors);
            res.end(JSON.stringify({ ok: false, error: r?.error || 'Invalid or expired unlock challenge' }));
            return;
          }
          try {
            const info = await completePhoneUnlock(session, id);
            res.writeHead(200, unlockCors);
            res.end(JSON.stringify({ ok: true, vaultUnlocked: true, count: info.count, revealUntil: session.revealUntil, adminUntil: session.adminUntil }));
          } catch (err) {
            res.writeHead(400, unlockCors);
            res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
          }
          return;
        }
        if (req.method === 'POST' && action === 'complete') {
          if (!isAuthed) {
            res.writeHead(401, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: 'Authentication required' }));
            return;
          }
          try {
            const info = await completePhoneUnlock(session, id);
            res.writeHead(200, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: true, vaultUnlocked: true, count: info.count, revealUntil: session.revealUntil, adminUntil: session.adminUntil }));
          } catch (err) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
          }
          return;
        }
      }

      // Enforce authentication on all protected `/api/*` routes in both `applianceMode` and Web GUI key mode
      if ((applianceMode || webAuthEnabled) && pathname.startsWith('/api/') && !isAuthed) {
        res.writeHead(401, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: false,
            authRequired: true,
            error: applianceMode
              ? 'Authentication required'
              : 'Web GUI access key required — open the ?key=... URL printed by Baffle or POST /api/web/auth',
          }),
        );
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
        const liveMgr = resolveLiveModalManager();
        const hello = {
          event: 'hello',
          sessionActive: Boolean(session),
          modal: liveMgr?.status?.() || { state: 'detached' },
          modalQueue: spawnQueue.map((q) => ({ text: q.text, queuedAt: q.queuedAt })),
          specTrend: specTrendRing.slice(-60),
          specMarkers: specRegimeMarkers.slice(-20),
          modalLogs: modalLogRing.slice(-40),
          forgeJobsCount: listForgeJobs(home).length,
        };
        res.write(`data: ${JSON.stringify(hello)}\n\n`);
        for (const old of recentRing.slice(-30)) {
          res.write(`data: ${JSON.stringify(old)}\n\n`);
        }
        sseClients.add(res);
        req.on('close', () => sseClients.delete(res));
        if (liveMgr?.isReady?.()) {
          liveMgr.sampleHardwareTelemetry().catch(() => {});
        }
        return;
      }

      if (req.method === 'GET' && pathname === '/api/monitor/status') {
        const jobs = listForgeJobs(home);
        const sessions = listBaffleSessions(home).slice(0, 15);
        const liveMgr = resolveLiveModalManager();
        const modalStatus = liveMgr?.status?.() || { state: 'detached' };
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
          modal: modalStatus,
          modalQueue: spawnQueue.map((q) => ({ text: q.text, queuedAt: q.queuedAt })),
          specSummary: modalStatus.lastHw || null,
          specParams: modalStatus.specParams || null,
          specTrend: specTrendRing.slice(-60),
          specMarkers: specRegimeMarkers.slice(-20),
          modalLogs: modalLogRing.slice(-40),
          forgeJobs: jobs.slice(0, 12).map(({ dir: _d, ...rest }) => rest),
          recentSessions: enrichSessionStats(home, sessions, session?.id),
        };
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify(body));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/modal/spec') {
        const liveMgr = resolveLiveModalManager();
        if (liveMgr?.isReady?.() && !liveMgr.lastHw) {
          await liveMgr.sampleHardwareTelemetry().catch(() => {});
        }
        const mSt = liveMgr?.status?.() || { state: 'detached' };
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            attached: Boolean(liveMgr?.isReady?.()),
            externalWorker: Boolean(liveMgr && liveMgr === externalModalManager),
            modal: mSt,
            specParams: mSt.specParams || null,
            hw: mSt.lastHw || null,
            trend: specTrendRing.slice(-90),
            markers: specRegimeMarkers.slice(-24),
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/modal/spec') {
        const body = await readJsonBody(req);
        const liveMgr = resolveLiveModalManager();
        if (!liveMgr) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: false,
              error: 'No active Modal worker or Baffle session found — launch `baffle --modal`, `baffle serve`, or `baffle forge ut-bench` first.',
            }),
          );
          return;
        }
        const ack = await liveMgr.updateSpecControl(body);
        if (ack.hw) {
          recordSpecTelemetryTick(ack.hw, 'spec-control');
        }
        const eff = ack.specParams?.effective || {};
        const labelParts = [];
        if (body.clearAll || body.resetOverrides) labelParts.push('reset->defaults');
        else {
          if (body.temperature !== undefined || body.temp !== undefined) labelParts.push(`T=${eff.temperature}`);
          if (body.topK !== undefined || body.top_k !== undefined) labelParts.push(`topK=${eff.topK}`);
          if (body.topP !== undefined || body.top_p !== undefined) labelParts.push(`topP=${eff.topP}`);
          if (body.minP !== undefined || body.min_p !== undefined) labelParts.push(`minP=${eff.minP}`);
          if (body.typicalP !== undefined || body.typical_p !== undefined) labelParts.push(`typP=${eff.typicalP}`);
          if (body.presencePenalty !== undefined || body.presence_penalty !== undefined) labelParts.push(`pp=${eff.presencePenalty}`);
          if (body.repetitionPenalty !== undefined || body.repetition_penalty !== undefined) labelParts.push(`rep=${eff.repetitionPenalty}`);
          if (body.reasoningEffort !== undefined || body.reasoning_effort !== undefined) labelParts.push(`eff=${eff.reasoningEffort}`);
          if (!labelParts.length && (body.resetBaseline || body.reset_baseline)) labelParts.push('baseline-reset');
        }
        const marker = {
          ts: Date.now(),
          seq: ack.specParams?.seq ?? 0,
          label: labelParts.join(' · ') || 'spec-update',
          effective: eff,
          trendIndex: specTrendRing.length,
        };
        specRegimeMarkers.push(marker);
        if (specRegimeMarkers.length > 32) specRegimeMarkers.shift();
        broadcast({
          event: 'spec_regime_changed',
          marker,
          specParams: ack.specParams,
          hw: ack.hw || null,
          remoteApplied: ack.remoteApplied,
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            remoteApplied: ack.remoteApplied,
            specParams: ack.specParams,
            hw: ack.hw || null,
            marker,
            trend: specTrendRing.slice(-90),
            markers: specRegimeMarkers.slice(-24),
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/modal/spawn') {
        if (!session?.modalManager) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req);
        const mgr = session.modalManager;
        if (mgr.state === 'spawning') {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, spawning: true, modal: mgr.status() }));
          return;
        }
        if (mgr.isReady()) {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, alreadyReady: true, modal: mgr.status() }));
          return;
        }
        const spawnOpts = {};
        if (body.gpu) spawnOpts.gpu = body.gpu;
        if (body.model) spawnOpts.model = body.model;
        if (body.lora) spawnOpts.lora = body.lora;
        if (body.idleKillSec !== undefined) spawnOpts.idleKillSec = body.idleKillSec;
        if (body.costCapUsd !== undefined) spawnOpts.costCapUsd = body.costCapUsd;
        if (body.maxModelLen !== undefined) spawnOpts.maxModelLen = body.maxModelLen;
        mgr.spawn(spawnOpts).catch((err) => {
          if (spawnQueue.length) {
            spawnQueue.length = 0;
            broadcast({ event: 'modal_queue', queued: 0, items: [] });
          }
          broadcast({ event: 'modal_state', state: 'error', reason: String(err?.message || err), modal: mgr.status() });
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, spawning: true, modal: mgr.status() }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/modal/kill') {
        if (!session?.modalManager) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        if (spawnQueue.length) {
          spawnQueue.length = 0;
          broadcast({ event: 'modal_queue', queued: 0, items: [] });
        }
        const td = await session.modalManager.kill();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, timings: td, modal: session.modalManager.status() }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/modal/config') {
        if (!session?.modalManager) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req);
        const mgr = session.modalManager;
        if (body.costCapUsd !== undefined) mgr.setCostCapUsd(body.costCapUsd);
        if (body.idleKillSec !== undefined) mgr.setIdleKillSec(body.idleKillSec);
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, modal: mgr.status() }));
        return;
      }

      if (req.method === 'GET' && pathname === '/api/modal/logs') {
        const liveMgr = resolveLiveModalManager();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            logs: modalLogRing.slice(-100),
            modal: liveMgr?.status?.() || { state: 'detached' },
          }),
        );
        return;
      }

      if (req.method === 'GET' && pathname === '/api/modal/engine') {
        const liveMgr = resolveLiveModalManager();
        const mSt = liveMgr?.status?.() || { state: 'detached' };
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            attached: Boolean(liveMgr?.isReady?.()),
            engineParams: mSt.engineParams || null,
            maxModelLen: mSt.maxModelLen || null,
            modal: mSt,
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/modal/engine') {
        const body = await readJsonBody(req);
        const liveMgr = resolveLiveModalManager();
        if (!liveMgr) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: false,
              error: 'No active Modal worker or Baffle session found — launch `baffle --modal` first.',
            }),
          );
          return;
        }
        const result = liveMgr.updateEngineParams(body);
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, ...result }));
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
      if (req.method === 'POST' && pathname.startsWith('/api/forge/jobs/') && pathname.endsWith('/control')) {
        const subPath = pathname.slice('/api/forge/jobs/'.length, -'/control'.length);
        const jid = path.basename(decodeURIComponent(subPath));
        const body = await readJsonBody(req);
        const ack = await pushForgeControl(jid, body);
        broadcast({ event: 'forge_control_pushed', jobId: jid, control: ack });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, jobId: jid, control: ack }));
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
        if (!isAdminActive(session)) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Admin grant required — unlock via phone to enable admin actions' }));
          return;
        }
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
        if (!isAdminActive(session)) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Admin grant required — unlock via phone to enable admin actions' }));
          return;
        }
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
        if (!isAdminActive(session)) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Admin grant required — unlock via phone to enable admin actions' }));
          return;
        }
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

      // Unauthenticated favicon routes so browser tabs always render the Modal logo (even on auth gate)
      if (req.method === 'GET' && pathname === '/modal.svg') {
        try {
          res.writeHead(200, { 'content-type': 'image/svg+xml', 'cache-control': 'public, max-age=86400' });
          res.end(fs.readFileSync(path.join(REPO_ROOT, 'modal.svg')));
        } catch { res.writeHead(404, { 'content-type': 'image/svg+xml' }); res.end(''); }
        return;
      }
      if (req.method === 'GET' && (pathname === '/favicon.svg' || pathname === '/favicon.ico')) {
        try {
          res.writeHead(200, { 'content-type': 'image/svg+xml', 'cache-control': 'public, max-age=86400' });
          res.end(fs.readFileSync(path.join(REPO_ROOT, 'favicon.svg')));
        } catch { res.writeHead(404, { 'content-type': 'image/svg+xml' }); res.end(''); }
        return;
      }

      // ── Vault unlock/set (screen-redacted modal endpoints) & reveal-gated secrets ──
      if (req.method === 'POST' && pathname === '/api/vault/unlock') {
        if (!session?.vault) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req).catch(() => ({}));
        const pass = String(body.passphrase ?? '').trim();
        if (!pass) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Vault passphrase is required' }));
          return;
        }
        try {
          const info = await session.vault.unlock(pass);
          if (session.priorDir) {
            const { SessionKeymap } = await import('../baffle/keymap.js');
            const byId = new Map(listBaffleSessions(home).map((s) => [s.id, s]));
            const chain = [];
            const seen = new Set();
            let cur = session.resumed?.id ? byId.get(session.resumed.id) : null;
            while (cur && !seen.has(cur.id)) {
              seen.add(cur.id);
              chain.unshift(cur);
              cur = cur.resumedFrom ? byId.get(cur.resumedFrom) : null;
            }
            if (!chain.length && session.resumed?.id) {
              chain.push({ dir: session.priorDir, id: session.resumed.id });
            }
            for (const anc of chain) {
              const pk = new SessionKeymap({ sessionDir: anc.dir, sessionId: anc.id, vault: session.vault });
              if (pk.exists) {
                try {
                  session.sanitizer.loadMap(await pk.load());
                } catch {
                  /* ignore */
                }
              }
            }
            if (session.sanitizer.symbolCount > 0) {
              await session.keymap?.save(session.sanitizer.exportMap()).catch(() => {});
            }
          }
          const msg = info.created
            ? `✓ Created & unlocked new ${info.kdf} vault`
            : `✓ Unlocked ${info.kdf} vault (${info.count} @vault:* secrets in RAM; wiped on exit)`;
          session.webEvents?.emit('transcript', { role: 'system', text: `[web /vault unlock]\n${msg}` });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, vaultUnlocked: true, ...info, message: msg }));
        } catch (err) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
        return;
      }

      if (req.method === 'POST' && pathname === '/api/vault/set') {
        if (!session?.vault) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        if (!session.vault.unlocked) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Vault is locked — unlock first' }));
          return;
        }
        const body = await readJsonBody(req).catch(() => ({}));
        const slug = String(body.slug ?? '').trim();
        const secret = String(body.secret ?? '');
        if (!slug || !secret) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Both slug and secret are required' }));
          return;
        }
        try {
          const meta = Array.isArray(body.origins) ? { origins: body.origins } : undefined;
          await session.vault.set(slug, secret, meta);
          const cleanSlug = slug.replace(/^@vault:/, '');
          const msg = `✓ Stored @vault:${cleanSlug} (literal occurrences auto-scrubbed)`;
          session.webEvents?.emit('transcript', { role: 'system', text: `[web /vault set ${cleanSlug}]\n${msg}` });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, slug: cleanSlug, message: msg }));
        } catch (err) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
        return;
      }

      if (req.method === 'GET' && pathname === '/api/vault/secrets') {
        if (!session?.vault) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        if (u.searchParams.get('reveal') === '1') {
          if (!isRevealActive(session)) {
            res.writeHead(403, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: 'Reveal window inactive — unlock via phone to view unredacted data' }));
            return;
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, reveal: true, entries: session.vault.entries() }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, reveal: false, slugs: session.vault.list() }));
        return;
      }

      if (req.method === 'GET' && pathname.startsWith('/api/sessions/') && pathname.endsWith('/transcript')) {
        const sid = decodeURIComponent(pathname.slice('/api/sessions/'.length, -'/transcript'.length));
        const target = listBaffleSessions(home).find((s) => s.id === sid);
        if (!target) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: `Session "${sid}" not found` }));
          return;
        }
        const wantReveal = u.searchParams.get('reveal') === '1';
        if (wantReveal && !isRevealActive(session)) {
          res.writeHead(403, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Reveal window inactive — unlock via phone to view unredacted data' }));
          return;
        }
        const { SentinelSanitizer } = await import('../baffle/sanitizer.js');
        const { SessionKeymap } = await import('../baffle/keymap.js');
        const sanitizer = new SentinelSanitizer({ level: 'pii', vault: session?.vault || null });
        if (session?.vault?.unlocked) {
          const km = new SessionKeymap({ sessionDir: target.dir, sessionId: target.id, vault: session.vault });
          if (km.exists) {
            try { sanitizer.loadMap(await km.load()); } catch { /* unreadable keymap */ }
          }
        }
        const includeVault = wantReveal && isRevealActive(session);
        const hyd = (s) => sanitizer.hydrate(String(s ?? ''), { includeVault });
        const items = [];
        const tf = path.join(target.dir, 'transcript.jsonl');
        if (fs.existsSync(tf)) {
          for (const ln of fs.readFileSync(tf, 'utf8').split(/\r?\n/).filter(Boolean).slice(-200)) {
            try {
              const ev = JSON.parse(ln);
              if (ev.type === 'user' && ev.text) items.push({ role: 'user', text: hyd(ev.text), meta: 'prompt' });
              else if (ev.type === 'assistant' && ev.text) items.push({ role: 'assistant', text: stripBfOpsForDisplay(hyd(ev.text)), meta: '' });
              else if (ev.type === 'steered' && ev.text) items.push({ role: 'user', text: `[steer] ${hyd(ev.text)}`, meta: 'steer' });
              else if (ev.type === 'operator-shell') items.push({ role: 'user', text: `$ ${hyd(ev.cmd || '')}`, meta: 'shell' });
            } catch { /* skip malformed */ }
          }
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, sessionId: target.id, reveal: includeVault, transcript: items }));
        return;
      }

      // ── Live Agent Web Workbench APIs (`/agent.html`) ──
      if (req.method === 'GET' && pathname === '/api/agent/state') {
        if (!session) {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active Baffle session attached' }));
          return;
        }
        const [{ analyzeSessionContext }, { byModel }, { suggestName }] = await Promise.all([
          import('../session/perf_context.js'),
          import('../ui/throughput.js'),
          import('../context/artifacts.js'),
        ]);
        const revealActive = isRevealActive(session);
        const hyd = (s) => (session.sanitizer ? session.sanitizer.hydrate(String(s ?? ''), { includeVault: revealActive }) : String(s ?? ''));
        const ctx = analyzeSessionContext(session);
        const liveMgr = resolveLiveModalManager();
        const mSt = liveMgr?.status?.() || session.modalManager?.status?.() || {};

        // Load persisted transcript entries (keeping `paste` entries strictly sentinel-redacted!)
        const transcriptItems = [];
        if (session.dir) {
          const tf = path.join(session.dir, 'transcript.jsonl');
          if (fs.existsSync(tf)) {
            const rawLines = fs.readFileSync(tf, 'utf8').split(/\r?\n/).filter(Boolean).slice(-200);
            for (const ln of rawLines) {
              try {
                const ev = JSON.parse(ln);
                if (ev.type === 'paste') {
                  const rawBody = String(ev.redactedText ?? ev.text ?? '').replace(/^\[paste\s*#\d+\]\r?\n?/i, '');
                  const pNum = Number(ev.n) || 1;
                  const pLines = Number(ev.lines) || (rawBody ? rawBody.split(/\r?\n/).length : 0);
                  transcriptItems.push({
                    role: 'paste',
                    n: pNum,
                    lines: pLines,
                    sentinel: ev.sentinel || `[paste #${pNum}]`,
                    text: rawBody,
                    meta: `${pLines} lines · redacted`,
                  });
                } else if (ev.type === 'attachment') {
                  const icon = ev.kind === 'youtube' ? '📺' : ev.kind === 'video' ? '🎬' : '🖼';
                  transcriptItems.push({
                    role: 'system',
                    text: `${icon} Attached ${hyd(ev.label || ev.name || ev.kind)} (~${Number(ev.tokens || 0).toLocaleString()} tok)`,
                    meta: ev.kind || 'media',
                  });
                } else if (ev.type === 'user' && ev.text) {
                  transcriptItems.push({ role: 'user', text: hyd(ev.text), meta: 'prompt' });
                } else if (ev.type === 'steered' && ev.text) {
                  transcriptItems.push({ role: 'user', text: `[steer] ${hyd(ev.text)}`, meta: 'steer' });
                } else if (ev.type === 'assistant' && ev.text) {
                  const prose = stripBfOpsForDisplay(hyd(ev.text));
                  if (prose) {
                    transcriptItems.push({
                      role: 'assistant',
                      text: prose,
                      meta: `${ev.tps || 0} tok/s · ttft ${ev.ttftMs || 0}ms`,
                    });
                  }
                } else if (ev.type === 'operator-tx') {
                  transcriptItems.push({
                    role: 'tx',
                    text: ev.ok
                      ? `✓ tx: ${(ev.changes || []).length} file(s) changed\n${hyd(ev.output ?? '')}`
                      : `✗ tx threw: ${hyd(ev.error || '')}`,
                    meta: 'tx',
                  });
                } else if (ev.type === 'operator-shell') {
                  transcriptItems.push({ role: 'user', text: `$ ${hyd(ev.cmd || '')}`, meta: 'shell' });
                  transcriptItems.push({
                    role: ev.exitCode === 0 ? 'shell' : 'error',
                    text: hyd(ev.output || `(exit ${ev.exitCode})`),
                    meta: `${ev.durationMs || 0}ms`,
                  });
                }
              } catch {
                /* skip malformed line */
              }
            }
          }
        }

        const pastesList = [];
        if (session.pastes?.items instanceof Map) {
          for (const [id, p] of session.pastes.items.entries()) {
            const red = session.sanitizer
              ? session.sanitizer.scrub(String(p.redactedText ?? p.text ?? ''))
              : String(p.redactedText ?? p.text ?? '');
            pastesList.push({
              n: id,
              lines: p.lines || (red ? red.split(/\r?\n/).length : 0),
              sentinel: `[paste #${id}]`,
              committed: Boolean(p.committed),
              text: red,
            });
          }
        }

        const sessionName = session.name || '';
        const tabTitle = session.tabTitle || (sessionName ? `baffle-${sessionName}` : 'baffle');

        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            sessionId: session.id,
            workspace: session.sandbox?.writeRoot || null,
            sessionName,
            tabTitle,
            busy: Boolean(session.agent?.busy),
            inThinking: Boolean(session.agent?.inThinkingPhase),
            provider: session.router?.name || '',
            model: session.router?.model || '',
            modalities: session.agent?.activeModalities ? session.agent.activeModalities() : { images: false, video: false, nativeYouTubeUrl: false },
            pendingAttachments: (session.agent?.pendingAttachments || []).length,
            vaultUnlocked: Boolean(session.vault?.unlocked),
            revealActive,
            revealUntil: session.revealUntil || 0,
            adminActive: isAdminActive(session),
            adminUntil: session.adminUntil || 0,
            obfuscateLevel: session.sanitizer?.level || 'pii',
            symbolCount: session.sanitizer?.symbolCount || 0,
            budgets: {
              thinkBudget: mSt.thinkBudgetTokens ?? session.cfg?.thinkBudget ?? null,
              maxTokens: mSt.maxTokensOverride ?? session.cfg?.maxTokens ?? 16384,
            },
            modal: mSt,
            modalQueue: spawnQueue.map((q) => ({ text: q.text, queuedAt: q.queuedAt })),
            specSummary: mSt.lastHw || null,
            specParams: mSt.specParams || null,
            specTrend: specTrendRing.slice(-90),
            specMarkers: specRegimeMarkers.slice(-24),
            context: {
              ...ctx,
              segments: (ctx.segments || []).map((s) => ({
                ...s,
                // Keep paste segments redacted in GUI context preview too!
                preview: s.kind === 'paste' ? s.preview : hyd(s.preview),
              })),
            },
            pastes: pastesList,
            transcript: transcriptItems,
            throughput: session.throughput
              ? {
                  snapshot: session.throughput.snapshot(),
                  session: session.throughput.sessionSummary(),
                  byModel: byModel(session.throughput.turns),
                }
              : null,
            artifacts: (session.artifacts?.items || []).map((a) => ({
              ...a,
              text: hyd(a.text),
              suggestedPath: suggestName(a),
            })),
            txStateKeys: session.agent?.txSnapshot ? session.agent.txSnapshot().stateKeys : [],
            monitor: {
              modalLogs: modalLogRing.slice(-40),
              forgeJobs: listForgeJobs(home).slice(0, 12).map(({ dir: _d, ...rest }) => rest),
              recentSessions: enrichSessionStats(home, listBaffleSessions(home).slice(0, 15), session.id),
              sqliteEnabled: Boolean(db),
            },
            approvals: [...webApprovals.values()].map(
              ({ id, op, hydratedPreview, vaultDisclosure, forceHumanApproval }) => ({
                id,
                op,
                hydratedPreview,
                ...(vaultDisclosure ? { vaultDisclosure } : {}),
                ...(forceHumanApproval ? { forceHumanApproval: true } : {}),
              }),
            ),
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/paste') {
        if (!session) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req);
        const rawText = String(body.text ?? '');
        if (!session.pastes || typeof session.pastes.capture !== 'function') {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, captured: false }));
          return;
        }
        const cap = session.pastes.capture(rawText, { sanitizer: session.sanitizer });
        if (!cap) {
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, captured: false }));
          return;
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            captured: true,
            n: cap.n,
            lines: cap.lines,
            sentinel: cap.sentinel,
            placeholder: cap.placeholder,
            redactedText: cap.redactedText,
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/media') {
        if (!session) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        // Allow up to 28 MB JSON envelope for 18 MB base64 video / 10 MB image uploads
        const body = await readJsonBody(req, 28 * 1024 * 1024);
        const { buildMediaFromBase64, isYouTubeUrl, loadImage, loadVideo, youtubeRef } = await import('../context/media.js');
        const caps = session.agent.activeModalities();

        let item;
        if (body.youtubeUrl || (body.url && isYouTubeUrl(body.url))) {
          if (!caps.video) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(
              JSON.stringify({
                ok: false,
                error: `Active model "${session.router.model}" does not accept video inputs — switch to Gemini or Muse Glimmer 1.5.`,
              }),
            );
            return;
          }
          item = youtubeRef(body.youtubeUrl || body.url, {
            minutes: body.minutes ? Number(body.minutes) : undefined,
          });
        } else if (body.path) {
          const pStr = String(body.path).trim();
          const isVid = /\.(?:mp4|mpeg|mpg|mov|avi|webm|wmv|3gp|flv|mkv)$/i.test(pStr);
          if (isVid && !caps.video) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(
              JSON.stringify({
                ok: false,
                error: `Active model "${session.router.model}" does not accept video inputs — switch to Gemini or Muse Glimmer 1.5.`,
              }),
            );
            return;
          }
          if (!isVid && !caps.images) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(
              JSON.stringify({
                ok: false,
                error: `Active model "${session.router.model}" does not accept image inputs — switch to Gemini or Muse Glimmer 1.5.`,
              }),
            );
            return;
          }
          item = isVid ? loadVideo(pStr, session.sandbox) : loadImage(pStr, session.sandbox);
        } else if (body.dataBase64 || body.data) {
          item = buildMediaFromBase64({
            name: body.name || 'attachment',
            mediaType: body.mediaType || '',
            dataBase64: body.dataBase64 || body.data,
          });
          if (item.kind === 'video' && !caps.video) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(
              JSON.stringify({
                ok: false,
                error: `Active model "${session.router.model}" does not accept video inputs — switch to Gemini or Muse Glimmer 1.5.`,
              }),
            );
            return;
          }
          if (item.kind === 'image' && !caps.images) {
            res.writeHead(400, { 'content-type': MIME['.json'] });
            res.end(
              JSON.stringify({
                ok: false,
                error: `Active model "${session.router.model}" does not accept image inputs — switch to Gemini or Muse Glimmer 1.5.`,
              }),
            );
            return;
          }
        } else {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Supply dataBase64, youtubeUrl, or sandbox path' }));
          return;
        }

        const attached = session.agent.attachMedia(item, { emitEvent: true });
        const hydLabel = session.sanitizer
          ? session.sanitizer.hydrate(
              String(attached.attachment?.label || attached.attachment?.name || item.name),
              { includeVault: false },
            )
          : String(attached.attachment?.label || item.name);
        if (attached.queued) {
          broadcast({
            event: 'agent_attachment',
            kind: item.kind,
            label: `${hydLabel} (queued)`,
            tokens: item.tokens,
            queued: true,
          });
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(
          JSON.stringify({
            ok: true,
            queued: attached.queued,
            kind: item.kind,
            name: hydLabel,
            tokens: item.tokens,
            bytes: item.bytes || 0,
            minutes: item.minutes,
          }),
        );
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/name') {
        if (!session) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req);
        const rawName = String(body.name ?? '').trim();
        const updated =
          typeof session.setName === 'function'
            ? session.setName(rawName, { source: 'web' })
            : {
                name: rawName.replace(/^baffle-/i, '').trim(),
                tabTitle: rawName ? `baffle-${rawName.replace(/^baffle-/i, '').trim()}` : 'baffle',
              };
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, name: updated.name, tabTitle: updated.tabTitle }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/send') {
        if (!session) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req);
        const text = String(body.text || '').trim();
        if (!text) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Empty message' }));
          return;
        }
        if (text.startsWith('/')) {
          const { handleSlashCommand, redactSensitiveSlashCommand } = await import('../ui/commands.js');
          const outLines = [];
          let promptSecret = null;
          await handleSlashCommand(text, {
            session,
            push: (m) => outLines.push(m.text),
            onWebPromptSecret: (spec) => {
              promptSecret = spec;
            },
            exit: () => {},
          });
          const rawJoined = outLines.join('\n');
          const safeSlashEcho = redactSensitiveSlashCommand(text);
          const safeJoined = session.sanitizer
            ? session.sanitizer.hydrate(session.sanitizer.scrub(rawJoined), { includeVault: false })
            : rawJoined;
          session.webEvents?.emit('transcript', { role: 'system', text: `[web ${safeSlashEcho}]\n${safeJoined}` });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(
            JSON.stringify({
              ok: true,
              commandOutput: safeJoined,
              ...(promptSecret ? { promptSecret } : {}),
              sessionName: session.name || '',
              tabTitle: session.tabTitle || 'baffle',
            }),
          );
          return;
        }
        if (session.modalManager?.state === 'spawning') {
          const queued = enqueueSpawnMessage(text);
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, queued: true, queueLength: queued }));
          return;
        }
        if (session.agent.busy) {
          const interrupt = text.startsWith('!');
          const steerRaw = interrupt ? text.slice(1).trim() : text;
          if (!steerRaw) {
            const cut = session.agent.actNow();
            res.writeHead(200, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify(cut));
            return;
          }
          const consumedSteer =
            session.pastes && typeof session.pastes.consume === 'function'
              ? session.pastes.consume(steerRaw, { sanitizer: session.sanitizer })
              : { text: steerRaw, pastes: [] };
          const st = session.agent.steer(consumedSteer.text, {
            interrupt,
            pastes: consumedSteer.pastes,
          });
          const steerDisplay = `${st.preempted ? '[!steer]' : '[steer]'} ${st.text}`;
          broadcast({ event: 'agent_user', text: steerDisplay, kind: 'steer' });
          session.webEvents?.emit('transcript', { role: 'user', text: `[web] ${steerDisplay}` });
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, steered: true, ...st }));
          return;
        }
        const consumedPrompt =
          session.pastes && typeof session.pastes.consume === 'function'
            ? session.pastes.consume(text, { sanitizer: session.sanitizer })
            : { text, pastes: [] };
        const { extractMediaRefs: extractWebMediaRefs } = await import('../context/media.js');
        const extractedDisplayText = extractWebMediaRefs(consumedPrompt.text, session.sandbox).text;
        const cleanDisplay = session.sanitizer
          ? session.sanitizer.hydrate(session.sanitizer.scrub(extractedDisplayText), { includeVault: false })
          : extractedDisplayText;
        broadcast({ event: 'agent_user', text: cleanDisplay, kind: 'prompt' });
        session.webEvents?.emit('transcript', { role: 'user', text: `[web] ${cleanDisplay}` });
        session.agent.run(consumedPrompt.text, { pastes: consumedPrompt.pastes }).catch((err) => {
          broadcast({ event: 'agent_error', message: String(err?.message || err) });
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, started: true, text: cleanDisplay }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/cancel') {
        session?.agent?.cancel?.();
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/act-now') {
        const body = await readJsonBody(req);
        const out = session?.agent ? session.agent.actNow(body.note || '') : { ok: false, reason: 'no session' };
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify(out));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/nudge') {
        if (!session?.agent) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const body = await readJsonBody(req);
        const note = String(body.note || '').trim();
        const preempt = Boolean(body.preempt);
        if (session.agent.busy) {
          const out =
            typeof session.agent.nudge === 'function'
              ? session.agent.nudge(note, { preempt })
              : session.agent.actNow(note);
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify(out));
          return;
        }
        const prompt =
          note ||
          'Continue from where you left off: emit the next bf_ops batch to make progress, or state plainly that the work is complete.';
        const cleanDisplay = session.sanitizer
          ? session.sanitizer.hydrate(session.sanitizer.scrub(prompt), { includeVault: false })
          : prompt;
        broadcast({ event: 'agent_user', text: cleanDisplay, kind: 'nudge' });
        session.webEvents?.emit('transcript', { role: 'user', text: `[web nudge] ${cleanDisplay}` });
        session.agent.run(prompt).catch((err) => {
          broadcast({ event: 'agent_error', message: String(err?.message || err) });
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, mode: 'continue-idle', nudged: true }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/budget') {
        const body = await readJsonBody(req);
        const { applyBaffleBudgetControl, parseOutBudget, parseThinkBudget } = await import('../ui/budgets.js');
        const payload = { action: 'set_budgets' };
        if (body.thinkBudget !== undefined) payload.thinkBudget = parseThinkBudget(body.thinkBudget);
        if (body.maxTokens !== undefined) payload.maxTokens = parseOutBudget(body.maxTokens);
        const ctrl = applyBaffleBudgetControl(session, payload);
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, ...ctrl }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/approve') {
        const body = await readJsonBody(req);
        const entry = webApprovals.get(String(body.id || ''));
        if (!entry) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Approval already settled or not found' }));
          return;
        }
        const canEnableYolo = Boolean(
          body.enableYolo && !entry.forceHumanApproval && !entry.vaultDisclosure?.escalatedCrossOrigin,
        );
        if (canEnableYolo && session?.cfg) session.cfg.yolo = true;
        const editedOp =
          body.editedCmd && entry.op?.op === 'shell' ? { ...entry.op, cmd: String(body.editedCmd) } : undefined;
        entry.respond({
          allow: Boolean(body.allow),
          enabledYolo: canEnableYolo,
          ...(editedOp ? { editedOp } : {}),
          reason: body.allow ? '' : 'denied via Agent Web GUI',
        });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/context') {
        const body = await readJsonBody(req);
        const { dropContextSegment, pinContextSegment, runManualCompact } = await import('../session/perf_context.js');
        let result = { ok: true };
        if (body.action === 'pin') {
          result = { ok: pinContextSegment(session, body.index, body.pinned !== false) };
        } else if (body.action === 'drop') {
          result = dropContextSegment(session, body.index);
        } else if (body.action === 'compact') {
          result = { ok: true, ...runManualCompact(session) };
        } else if (body.action === 'drop-pastes') {
          session?.pastes?.items?.clear?.();
        }
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify(result));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/artifacts/save') {
        const body = await readJsonBody(req);
        const saved = session.artifacts.save(Number(body.n), String(body.path || ''), session);
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, saved }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/tx') {
        const body = await readJsonBody(req);
        const out = session.agent.runOperatorTx(String(body.code || ''));
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, ...out }));
        return;
      }

      if (req.method === 'POST' && pathname === '/api/agent/shell') {
        if (!session || session.agent.busy) {
          res.writeHead(409, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Wait for active model turn to finish before running shell command' }));
          return;
        }
        const body = await readJsonBody(req);
        const r = await session.agent.runOperatorShell(String(body.cmd || ''));
        const combined = [r.stdout?.trimEnd(), r.stderr?.trimEnd()].filter(Boolean).join('\n');
        const hydrated = session.sanitizer ? session.sanitizer.hydrate(combined, { includeVault: false }) : combined;
        session.webEvents?.emit('transcript', { role: 'user', kind: 'shell', text: body.cmd });
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: r.ok, exitCode: r.exitCode, durationMs: r.durationMs, output: hydrated }));
        return;
      }

      // ── VS Code-style workspace file browser (sandbox-jailed, .bfignore-aware) ──
      if (req.method === 'GET' && pathname === '/api/agent/files') {
        if (!session?.sandbox) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'No active session' }));
          return;
        }
        const q = u.searchParams.get('path') || '';
        let abs;
        try {
          abs = session.sandbox.resolveForRead(q || '.', { allowIgnored: false });
        } catch (err) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
          return;
        }
        if (!fs.existsSync(abs)) {
          res.writeHead(404, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Not found: ' + session.sandbox.rel(abs) }));
          return;
        }
        const st = fs.statSync(abs);
        if (st.isFile()) {
          if (st.size > 512 * 1024) {
            res.writeHead(413, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: 'File too large to preview (>512 KiB)' }));
            return;
          }
          const text = fs.readFileSync(abs, 'utf8');
          if (text.includes('\0')) {
            res.writeHead(415, { 'content-type': MIME['.json'] });
            res.end(JSON.stringify({ ok: false, error: 'Binary file — preview not available' }));
            return;
          }
          res.writeHead(200, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: true, path: session.sandbox.rel(abs), name: path.basename(abs), size: st.size, text }));
          return;
        }
        if (!st.isDirectory()) {
          res.writeHead(400, { 'content-type': MIME['.json'] });
          res.end(JSON.stringify({ ok: false, error: 'Not a file or directory' }));
          return;
        }
        const entries = [];
        for (const ent of fs.readdirSync(abs, { withFileTypes: true })) {
          const childAbs = path.join(abs, ent.name);
          if (session.sandbox.isIgnored(childAbs)) continue;
          let size = 0;
          let mtime = 0;
          try {
            const cs = fs.statSync(childAbs);
            size = cs.size;
            mtime = cs.mtimeMs;
          } catch { /* unreadable entry */ }
          entries.push({ name: ent.name, type: ent.isDirectory() ? 'dir' : 'file', size, mtime });
        }
        entries.sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === 'dir' ? -1 : 1));
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({ ok: true, path: session.sandbox.rel(abs), entries }));
        return;
      }

      const pageFile = staticPages.get(pathname);
      if (req.method === 'GET' && pageFile && fs.existsSync(pageFile)) {
        if (webAuthEnabled && !isAuthed) {
          res.writeHead(401, {
            'content-type': 'text/html; charset=utf-8',
            'cache-control': 'no-store',
          });
          res.end(renderWebAuthGateHtml({ targetPath: pathname }));
          return;
        }
        const ext = path.extname(pageFile);
        if (webAuthEnabled && ext === '.html') {
          const htmlRaw = fs.readFileSync(pageFile, 'utf8');
          res.writeHead(200, {
            'content-type': 'text/html; charset=utf-8',
            'cache-control': 'no-store',
          });
          res.end(injectHtmlKeyScrubber(htmlRaw));
          return;
        }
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

  const withKey = (targetPath = '/agent.html') => {
    const normPath = targetPath.startsWith('/') ? targetPath : `/${targetPath}`;
    return activeWebKey ? `${url}${normPath}?key=${encodeURIComponent(activeWebKey)}` : `${url}${normPath}`;
  };

  const rotateWebKey = (customKey) => {
    if (!webAuthEnabled) return null;
    activeWebKey =
      typeof customKey === 'string' && customKey.trim()
        ? customKey.trim()
        : `bfw_${crypto.randomBytes(32).toString('base64url')}`;
    webCookieSecret = crypto.randomBytes(32);
    webFailedAttempts.clear();
    for (const c of sseClients) {
      try {
        c.end();
      } catch {
        /* ignore */
      }
    }
    sseClients.clear();
    return activeWebKey;
  };

  return {
    host,
    port: actualPort,
    url,
    webAuthEnabled,
    get webKey() {
      return activeWebKey;
    },
    get authHeaders() {
      return activeWebKey ? { authorization: `Bearer ${activeWebKey}` } : {};
    },
    withKey,
    rotateWebKey,
    agentUrl: `${url}/agent.html`,
    appUrl: `${url}/app.html`,
    serveUrl: `${url}/serve.html`,
    monitorUrl: `${url}/monitor.html`,
    labUrl: `${url}/lab.html`,
    forgeUrl: `${url}/forge.html`,
    sipUrl: `${url}/sip.html`,
    templateUrl: `${url}/template.html`,
    get agentAuthUrl() {
      return withKey('/agent.html');
    },
    get serveAuthUrl() {
      return withKey('/serve.html');
    },
    get monitorAuthUrl() {
      return withKey('/monitor.html');
    },
    get labAuthUrl() {
      return withKey('/lab.html');
    },
    get forgeAuthUrl() {
      return withKey('/forge.html');
    },
    get sipAuthUrl() {
      return withKey('/sip.html');
    },
    get templateAuthUrl() {
      return withKey('/template.html');
    },
    applianceAuth,
    approvalQueue,
    ddnsUpdater,
    get phoneUnlock() {
      return session?.phoneUnlock || null;
    },
    get deception() {
      return getDeception();
    },
    broadcast,
    attachSession,
    close: async () => {
      if (pollTimer) clearInterval(pollTimer);
      ddnsUpdater.stop();
      unsubAgent?.();
      unsubSessionName?.();
      unsubModal?.();
      unsubExternalModal?.();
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