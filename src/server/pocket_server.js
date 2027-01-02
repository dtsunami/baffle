/**
 * Ephemeral "Baffle Pocket" iOS PWA Onboarding & Acoustic/Optical Coupler Server (`pocket_server.js`).
 *
 * Why this exists (`baffle.md` §4.5):
 *   1. Zero App Store / Zero $99 Apple Developer Account:
 *      Run `/sync pocket` (or `baffle --pocket`) once on your LAN -> renders a QR code in your
 *      terminal pointing to `http://<lan-ip>:<port>/`. Open on iPhone Safari -> tap Share ->
 *      **"Add to Home Screen"**. The Service Worker (`sw.js`) caches 100% of the app + pure-JS
 *      DSSS/CSS spread-spectrum + Fountain-QR + WebCrypto PBKDF2/AES-GCM vault **offline forever**!
 *   2. Thereafter, your iPhone works **completely offline with Airplane Mode ON**, syncing keys
 *      and sessions with Windows, macOS, and headless SSH Raspberry Pis purely via:
 *      - **Animated TUI Fountain-QR (`▀▄█`)** -> iPhone Camera
 *      - **PSK Spread-Spectrum (`DSSS` / `CSS` LoRa-Chirp)** -> iPhone Mic / Speaker!
 *   3. Also exposes a one-time ephemeral encrypted coupler route (`GET /api/coupler/:ticketId`)
 *      when you want 200ms Wi-Fi bulk transfer encrypted under an acoustically beamed key.
 */
import http from 'node:http';
import https from 'node:https';
import net from 'node:net';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { ensurePocketTls } from './pocket_tls.js';
import {
  normalizeJournalPlan,
  toggleJournalTask,
  renderPrintableJournalHtml,
} from '../baffle/walking_journal.js';
import {
  transcribeWalkingAudio,
  distillWalkingJournal,
  runOverwhelmCondenser,
  listSystemPrinters,
  saveAndPrintJournal,
} from '../channels/journal/printer.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const POCKET_DIR = path.resolve(HERE, '..', 'ui', 'pocket');
const MODEM_DIR = path.resolve(HERE, '..', 'channels', 'modem');
const requireCjs = createRequire(import.meta.url);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
};

export function detectLanIpv4() {
  const nets = os.networkInterfaces();
  for (const list of Object.values(nets)) {
    for (const iface of list || []) {
      if (iface.family === 'IPv4' && !iface.internal) {
        return iface.address;
      }
    }
  }
  return '127.0.0.1';
}

let _cachedJsQrEsm = null;
function getJsQrEsmSource() {
  if (_cachedJsQrEsm) return _cachedJsQrEsm;
  const entry = requireCjs.resolve('jsqr');
  const umd = fs.readFileSync(entry, 'utf8');
  _cachedJsQrEsm =
    `// ESM wrapper around pure-JS jsQR so iOS Safari scans Fountain-QR with zero feature flags\n` +
    `const __cjs = { exports: {} };\n` +
    `(function(module, exports) {\n${umd}\n})(__cjs, __cjs.exports);\n` +
    `const jsQR = __cjs.exports.default || __cjs.exports;\n` +
    `export default jsQR;\n`;
  return _cachedJsQrEsm;
}

/**
 * Start the ephemeral Pocket PWA + One-Time Encrypted Coupler server.
 *
 * Speaks BOTH HTTPS (TLS 1.3 / ECDSA P-256) and HTTP on the same port via first-byte TLS
 * `ClientHello` (`0x16`) detection:
 *   - iPhone Safari over LAN (`https://<lan-ip>:<port>`) gets a Secure Context for Camera
 *     Fountain-QR (`jsQR` + `BarcodeDetector`), Raw Mic DSSS, WebCrypto Vault, and Service Worker.
 *   - `/ca.crt` works over plain `http://<lan-ip>:<port>/ca.crt` for 1-tap iOS Root CA install.
 *   - Loopback `http://127.0.0.1:<port>` & `https://127.0.0.1:<port>` both work transparently.
 */
export const DEFAULT_POCKET_PORT = 45959;

export function startPocketServer({
  host = '0.0.0.0',
  port = host === '127.0.0.1' ? 0 : DEFAULT_POCKET_PORT,
  preferHttps,
  persistCa,
  smsInbox = null,
  phoneUnlock = null,
  session = null,
  autoPrint = false,
  printer = '',
  journalTranscriber = null,
  printExecImpl = undefined,
} = {}) {
  /** @type {Map<string, Uint8Array>} ticketId -> AEAD-encrypted sync bundle */
  const couplerDrops = new Map();
  const lanIp = detectLanIpv4();
  const advertisedIp = host === '127.0.0.1' ? '127.0.0.1' : lanIp;
  const tls = ensurePocketTls({ hosts: [advertisedIp, '127.0.0.1', 'localhost'], persistCa });
  const safeRigSlug = String(tls.rigName || 'local')
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'local';
  const caFilename = `baffle-pocket-${safeRigSlug}-ca.crt`;

  // Serve shared pure-JS DSP, Fountain-QR, Air-Gap Bundle Codec, TOTP (RFC 6238), and jsQR decoder directly to the PWA!
  const sharedModules = new Map([
    ['/shared/dsss_chirp.js', path.join(MODEM_DIR, 'dsss_chirp.js')],
    ['/shared/rs_fec.js', path.join(MODEM_DIR, 'rs_fec.js')],
    ['/shared/fountain_qr.js', path.join(MODEM_DIR, 'fountain_qr.js')],
    ['/shared/airgap_bundle.js', path.join(MODEM_DIR, 'airgap_bundle.js')],
    ['/shared/totp.js', path.resolve(HERE, '..', 'baffle', 'totp.js')],
    ['/shared/walking_journal.js', path.resolve(HERE, '..', 'baffle', 'walking_journal.js')],
    ['/shared/phone_unlock.js', path.resolve(HERE, '..', 'vault', 'phone_unlock.js')],
    ['/shared/dsp_crc.js', null],
    ['/shared/jsqr.js', null],
  ]);

  /** @type {Set<(ev: { plan: object, printed: boolean, printer: string, sttBackend: string }) => void>} */
  const journalListeners = new Set();
  let latestJournalPlan = session?.walkingJournalPlan || null;

  /** @type {Set<(id: string, bytes: Uint8Array, meta: object) => void>} */
  const dropListeners = new Set();
  /** @type {Map<string, object>} */
  const dropMeta = new Map();
  /** @type {Set<(info: {mode: string, secure: boolean, ua: string, at: number}) => void>} */
  const clientListeners = new Set();
  /** @type {Set<(info: {tag: string, bytes: number, at: number}) => void>} */
  const fountainDoneListeners = new Set();
  /** @type {Set<(info: {role: string, sampleRate: number, at: number}) => void>} */
  const micListeners = new Set();
  /** @type {Set<(info: object) => void>} */
  const diagListeners = new Set();
  /** @type {Set<() => void>} */
  const hostMicReadyListeners = new Set();
  let hostMicReady = false;
  /** @type {Array<{mode: string, secure: boolean, ua: string, at: number}>} */
  const connectedClients = [];
  /** @type {Array<{role: string, sampleRate: number, at: number}>} */
  const micListeningEvents = [];
  /** @type {Array<object>} */
  const diagEvents = [];

  let lastNotifyAt = 0;
  const notifyClientReady = (info) => {
    const now = Date.now();
    // Deduplicate back-to-back `/pocket.js` script load + `/api/client-ready` beacon from the same open
    if (now - lastNotifyAt < 1200 && connectedClients.length > 0 && info?.source === 'script') {
      return;
    }
    lastNotifyAt = now;
    const entry = {
      mode: String(info?.mode || ''),
      secure: Boolean(info?.secure),
      ua: String(info?.ua || ''),
      at: now,
    };
    connectedClients.push(entry);
    for (const fn of clientListeners) {
      try {
        fn(entry);
      } catch {
        /* ignore listener error */
      }
    }
  };

  const corsHeaders = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'content-type, x-baffle-reencrypted',
    'access-control-allow-private-network': 'true',
  };

  const handleRequest = (req, res) => {
    const proto = req.socket.encrypted ? 'https' : 'http';
    const url = new URL(req.url || '/', `${proto}://${req.headers.host || 'localhost'}`);
    const pathname = url.pathname;

    if (req.method === 'OPTIONS') {
      res.writeHead(204, corsHeaders);
      res.end();
      return;
    }

    // 1-tap iOS Root CA download (`http://<ip>:<port>/ca.crt`) so iPhone Safari triggers the native
    // "Allow Configuration Profile" installer (`inline`, never `attachment`) and trusts both the
    // offline Home-Screen Service Worker and future coupler sessions!
    if (pathname === '/ca.crt' || pathname === '/baffle-pocket-ca.crt') {
      const caEv = {
        event: 'ca_downloaded',
        caCommonName: tls.caCommonName,
        rigName: tls.rigName,
        ua: String(req.headers['user-agent'] || ''),
        secure: Boolean(req.socket.encrypted),
        at: Date.now(),
      };
      diagEvents.push(caEv);
      for (const fn of diagListeners) {
        try {
          fn(caEv);
        } catch {
          /* ignore */
        }
      }
      res.writeHead(200, {
        ...corsHeaders,
        'content-type': 'application/x-x509-ca-cert',
        'content-disposition': `inline; filename="${caFilename}"`,
        'content-length': String(tls.caCertDer.length),
        'cache-control': 'no-store',
      });
      res.end(tls.caCertDer);
      return;
    }

    // Live phone connection beacon (fired by `pocket.js` as soon as the app loads on the phone,
    // even if index.html/pocket.js came from Service Worker cache, and ONLY after any TLS warning!)
    if (pathname === '/api/client-ready') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        let body = {};
        try {
          body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
        } catch {
          body = {};
        }
        notifyClientReady({
          mode: body.mode || url.searchParams.get('mode') || '',
          secure: body.secure ?? req.socket.encrypted,
          ua: body.ua || req.headers['user-agent'] || '',
        });
        res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
        res.end(JSON.stringify({ ok: true }));
      });
      return;
    }

    // Phone microphone armed & actively capturing PCM frames (`onaudioprocess` live!).
    // Ensures `/sync pickup` & `/sync dropoff` never chirp before the user taps the listen button & grants Mic permission!
    if (pathname === '/api/mic-listening' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        let body = {};
        try {
          body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
        } catch {
          body = {};
        }
        const info = {
          role: String(body.role || ''),
          sampleRate: Number(body.sampleRate || 16000),
          trackLabel: String(body.trackLabel || ''),
          pskTag: String(body.pskTag || ''),
          at: Date.now(),
        };
        micListeningEvents.push(info);
        for (const fn of micListeners) {
          try {
            fn(info);
          } catch {
            /* ignore */
          }
        }
        res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
        res.end(JSON.stringify({ ok: true }));
      });
      return;
    }

    // Phone RX/TX acoustic telemetry beacon (`/api/acoustic-diag`) so the Rig TUI immediately
    // prints phone mic dBFS, peak, sampleRate, correlation SNR, PSK tag check, or failure reason!
    if (pathname === '/api/acoustic-diag' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        let body = {};
        try {
          body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
        } catch {
          body = {};
        }
        const entry = { ...body, at: Date.now() };
        diagEvents.push(entry);
        for (const fn of diagListeners) {
          try {
            fn(entry);
          } catch {
            /* ignore */
          }
        }
        res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
        res.end(JSON.stringify({ ok: true }));
      });
      return;
    }

    // Optional Fountain-QR 100% completion ack from phone so TUI can auto-close the QR stream
    if (pathname === '/api/fountain-complete' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        let body = {};
        try {
          body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
        } catch {
          body = {};
        }
        const info = { tag: String(body.tag || ''), bytes: Number(body.bytes || 0), at: Date.now() };
        for (const fn of fountainDoneListeners) {
          try {
            fn(info);
          } catch {
            /* ignore */
          }
        }
        res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
        res.end(JSON.stringify({ ok: true }));
      });
      return;
    }

    // Rig B microphone live barrier (`/api/await-host-mic`): holds the phone's HTTP request until
    // Rig B's FFmpeg DirectShow / AVFoundation / PulseAudio recorder is genuinely capturing samples,
    // so the iPhone NEVER starts chirping the 256-bit key while Rig B's mic is still opening!
    if (pathname === '/api/await-host-mic') {
      if (hostMicReady) {
        res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
        res.end(JSON.stringify({ ready: true }));
        return;
      }
      const timeoutMs = Math.min(8000, Math.max(300, Number(url.searchParams.get('timeoutMs')) || 3500));
      let done = false;
      const finish = (ready) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        hostMicReadyListeners.delete(onReady);
        if (!res.writableEnded) {
          res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
          res.end(JSON.stringify({ ready }));
        }
      };
      const onReady = () => finish(true);
      const timer = setTimeout(() => finish(false), timeoutMs);
      hostMicReadyListeners.add(onReady);
      req.on('close', () => {
        clearTimeout(timer);
        hostMicReadyListeners.delete(onReady);
      });
      return;
    }

    // ── Phone Unlock status/submit (broker attached by TUI/GUI; waiting side completes unlock) ──
    const phoneUnlockMatch = /^\/api\/vault\/phone-unlock\/([A-Za-z0-9_-]+)(?:\/(submit))?$/.exec(pathname);
    if (phoneUnlockMatch) {
      const [, id, action] = phoneUnlockMatch;
      if (req.method === 'GET' && !action) {
        const ch = phoneUnlock?.getChallenge(id);
        if (!ch) {
          res.writeHead(404, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: false, error: 'Challenge not found or expired' }));
          return;
        }
        res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
        res.end(JSON.stringify({ ok: true, ...ch }));
        return;
      }
      if (req.method === 'POST' && action === 'submit') {
        const chunks = [];
        req.on('data', (c) => chunks.push(c));
        req.on('end', () => {
          let body = {};
          try { body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {}; } catch { body = {}; }
          const r = phoneUnlock?.submitUnlock(id, body.envelope || body);
          if (!r?.ok) {
            res.writeHead(400, { ...corsHeaders, 'content-type': 'application/json' });
            res.end(JSON.stringify({ ok: false, error: r?.error || 'Invalid or expired unlock challenge' }));
            return;
          }
          res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: true }));
        });
        return;
      }
    }

    // Sentinel-scrubbed SIM-swap-proof 2FA SMS OTP feed for Baffle Pocket iPhone `2FA` tab
    if (pathname === '/api/sms-2fa' && req.method === 'GET') {
      const messages = smsInbox ? smsInbox.list({ limit: 20 }) : [];
      res.writeHead(200, {
        ...corsHeaders,
        'content-type': 'application/json',
        'cache-control': 'no-store',
      });
      res.end(JSON.stringify({ ok: true, messages }));
      return;
    }

    // ── Walking Journal, `:overwhelm` Condenser & Top-3 Physical Laser Printer Bridge (`/api/journal/*`) ──
    if (pathname === '/api/journal/status' && req.method === 'GET') {
      const routerLabel = session?.router
        ? `${session.router.name}/${session.router.model}`
        : 'offline-deterministic';
      res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
      res.end(
        JSON.stringify({
          ok: true,
          rigName: tls.rigName,
          router: routerLabel,
          sovereignOnly: Boolean(session?.cfg?.sovereignOnly),
          modalReady: Boolean(session?.modalManager?.isReady?.()),
          autoPrint: Boolean(autoPrint),
          defaultPrinter: printer || '',
          printers: listSystemPrinters(printExecImpl ? { execImpl: printExecImpl } : {}),
          latestPlan: latestJournalPlan,
        }),
      );
      return;
    }

    if (pathname === '/api/journal/overwhelm' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', async () => {
        try {
          const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
          const text = String(body.text || '').trim();
          if (!text) {
            res.writeHead(400, { ...corsHeaders, 'content-type': 'application/json' });
            res.end(JSON.stringify({ ok: false, error: 'Missing text to condense' }));
            return;
          }
          const out = await runOverwhelmCondenser(text, {
            router: session?.router || null,
            sanitizer: session?.sanitizer || null,
          });
          res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
          res.end(JSON.stringify({ ok: true, ...out }));
        } catch (err) {
          res.writeHead(500, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
      });
      return;
    }

    if (pathname === '/api/journal/walk' && req.method === 'POST') {
      const chunks = [];
      let total = 0;
      req.on('data', (c) => {
        total += c.length;
        if (total <= 48 * 1024 * 1024) chunks.push(c);
      });
      req.on('end', async () => {
        try {
          const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
          let transcript = String(body.transcript || '').trim();
          let sttBackend = transcript ? 'iphone-live-speech' : 'none';

          if (!transcript && body.audioBase64) {
            const audioBuf = Buffer.from(String(body.audioBase64), 'base64');
            const stt = await transcribeWalkingAudio(audioBuf, {
              mimeType: String(body.mimeType || 'audio/wav'),
              sanitizer: session?.sanitizer || null,
              transcriber: journalTranscriber,
              sovereignOnly: Boolean(session?.cfg?.sovereignOnly),
              sttCloudOptIn: Boolean(session?.cfg?.sttCloudOptIn),
              openaiApiKey: session?.cfg?.keys?.openai || '',
            });
            transcript = stt.transcript;
            sttBackend = stt.sttBackend;
          }

          if (!transcript) {
            res.writeHead(400, { ...corsHeaders, 'content-type': 'application/json' });
            res.end(
              JSON.stringify({
                ok: false,
                error:
                  'Empty transcript (dictate with iPhone Live Speech or ensure local `whisper-cli` / `ffmpeg` is on PATH for raw audio).',
              }),
            );
            return;
          }

          const plan = await distillWalkingJournal(transcript, {
            router: session?.router || null,
            sanitizer: session?.sanitizer || null,
            title: body.title,
            date: body.date,
          });
          latestJournalPlan = plan;
          if (session) session.walkingJournalPlan = plan;

          const outDir = session?.cfg?.home || path.join(os.homedir(), '.baffle');
          const shouldPrint = Boolean(body.autoPrint ?? autoPrint);
          const dryRun = Boolean(body.dryRun);
          const chosenPrinter = String(body.printer || printer || '').trim();

          const printRes = saveAndPrintJournal(plan, {
            outDir,
            printer: chosenPrinter || undefined,
            spool: shouldPrint,
            dryRun,
            sanitizer: session?.sanitizer || null,
            hydrateForPaper: Boolean(session?.vault?.unlocked),
            ...(printExecImpl ? { execImpl: printExecImpl } : {}),
          });

          const evPayload = {
            plan,
            printed: Boolean(printRes.printed),
            printer: printRes.printer,
            sttBackend,
          };
          for (const fn of journalListeners) {
            try {
              fn(evPayload);
            } catch {
              /* ignore */
            }
          }

          res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json', 'cache-control': 'no-store' });
          res.end(
            JSON.stringify({
              ok: true,
              plan,
              sttBackend,
              printed: Boolean(printRes.printed),
              dryRun: Boolean(printRes.dryRun),
              printer: printRes.printer,
              printError: printRes.ok ? null : printRes.error,
              printableHtml: renderPrintableJournalHtml(plan, { autoPrint: false }),
            }),
          );
        } catch (err) {
          res.writeHead(500, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
      });
      return;
    }

    if (pathname === '/api/journal/check' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        try {
          const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
          const basePlan = body.plan ? normalizeJournalPlan(body.plan) : latestJournalPlan;
          if (!basePlan) {
            res.writeHead(404, { ...corsHeaders, 'content-type': 'application/json' });
            res.end(JSON.stringify({ ok: false, error: 'No active Walking Journal plan' }));
            return;
          }
          const toggled = toggleJournalTask(basePlan, String(body.itemId || ''));
          if (toggled.ok) {
            latestJournalPlan = toggled.plan;
            if (session) session.walkingJournalPlan = toggled.plan;
          }
          res.writeHead(toggled.ok ? 200 : 409, {
            ...corsHeaders,
            'content-type': 'application/json',
            'cache-control': 'no-store',
          });
          res.end(JSON.stringify(toggled));
        } catch (err) {
          res.writeHead(500, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
      });
      return;
    }

    if (pathname === '/api/journal/print' && req.method === 'POST') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        try {
          const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
          const targetPlan = body.plan ? normalizeJournalPlan(body.plan) : latestJournalPlan;
          if (!targetPlan) {
            res.writeHead(400, { ...corsHeaders, 'content-type': 'application/json' });
            res.end(JSON.stringify({ ok: false, error: 'No Walking Journal plan supplied to print' }));
            return;
          }
          const outDir = session?.cfg?.home || path.join(os.homedir(), '.baffle');
          const pr = saveAndPrintJournal(targetPlan, {
            outDir,
            printer: String(body.printer || printer || '').trim() || undefined,
            dryRun: Boolean(body.dryRun),
            sanitizer: session?.sanitizer || null,
            hydrateForPaper: Boolean(session?.vault?.unlocked),
            ...(printExecImpl ? { execImpl: printExecImpl } : {}),
          });
          res.writeHead(pr.ok ? 200 : 500, {
            ...corsHeaders,
            'content-type': 'application/json',
            'cache-control': 'no-store',
          });
          res.end(JSON.stringify(pr));
        } catch (err) {
          res.writeHead(500, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
      });
      return;
    }

    // One-time encrypted coupler drop (ciphertext only; key is beamed acoustically/optically!)
    if (pathname.startsWith('/api/coupler/')) {
      const id = pathname.slice('/api/coupler/'.length);
      if (req.method === 'GET') {
        const blob = couplerDrops.get(id);
        if (!blob) {
          res.writeHead(404, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ error: 'drop not found or already consumed' }));
          return;
        }
        couplerDrops.delete(id); // Burn on first read (ephemeral!)
        for (const fn of diagListeners) {
          try {
            fn({ event: 'drop_pulled', dropIdHex: id, bytes: blob.length, at: Date.now() });
          } catch {
            /* ignore */
          }
        }
        res.writeHead(200, {
          ...corsHeaders,
          'content-type': 'application/octet-stream',
          'cache-control': 'no-store',
        });
        res.end(Buffer.from(blob));
        return;
      }
      if (req.method === 'POST') {
        const chunks = [];
        req.on('data', (c) => chunks.push(c));
        req.on('end', () => {
          const uploaded = new Uint8Array(Buffer.concat(chunks));
          const meta = {
            reencrypted: req.headers['x-baffle-reencrypted'] === '1',
          };
          couplerDrops.set(id, uploaded);
          dropMeta.set(id, meta);
          for (const fn of dropListeners) {
            try {
              fn(id, uploaded, meta);
            } catch {
              /* listener err */
            }
          }
          res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ stored: true, id, bytes: uploaded.length, reencrypted: meta.reencrypted }));
        });
        return;
      }
    }

    // Serve shared DSP / Fountain / jsQR modules
    if (sharedModules.has(pathname)) {
      if (pathname === '/shared/dsp_crc.js') {
        res.writeHead(200, { 'content-type': MIME['.js'], 'cache-control': 'no-cache' });
        res.end(
          `export function crc16Ccitt(buf) {\n` +
            `  let crc = 0xffff;\n` +
            `  for (let i = 0; i < buf.length; i++) {\n` +
            `    crc ^= buf[i] << 8;\n` +
            `    for (let j = 0; j < 8; j++) crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;\n` +
            `  }\n` +
            `  return crc;\n` +
            `}\n`,
        );
        return;
      }
      if (pathname === '/shared/jsqr.js') {
        res.writeHead(200, { 'content-type': MIME['.js'], 'cache-control': 'no-cache' });
        res.end(getJsQrEsmSource());
        return;
      }
      const file = sharedModules.get(pathname);
      let src = fs.readFileSync(file, 'utf8');
      if (pathname === '/shared/phone_unlock.js') {
        src = src
          .replace(/import crypto from 'node:crypto';/, '')
          .replace(/export function generateP256Keypair[\s\S]*?export async function sealToP256PublicKeyBrowser/, 'export async function sealToP256PublicKeyBrowser')
          .replace(/export function sealToP256PublicKey[\s\S]*?export function openP256Sealed/, 'export function openP256Sealed')
          .replace(/export function openP256Sealed[\s\S]*?export class PhoneUnlockBroker/, 'export class PhoneUnlockBroker')
          .replace(/export class PhoneUnlockBroker[\s\S]*?export function buildUnlockQrPayload/, 'export function buildUnlockQrPayload')
          .replace(/export function startPhoneUnlock[\s\S]*$/, '');
      }
      src = src.replace(/from\s+['"]\.\/dsp_wasm\.js['"]/g, "from './dsp_crc.js'");
      res.writeHead(200, { 'content-type': MIME['.js'], 'cache-control': 'no-cache' });
      res.end(src);
      return;
    }

    const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
    const target = path.resolve(POCKET_DIR, rel);
    if (!target.startsWith(POCKET_DIR) || !fs.existsSync(target) || fs.statSync(target).isDirectory()) {
      res.writeHead(404, { 'content-type': 'text/plain' });
      res.end('Not found');
      return;
    }

    // Fallback connection trigger as soon as the phone browser fetches `/pocket.js`
    if (rel === 'pocket.js') {
      let refMode = '';
      try {
        refMode = new URL(req.headers.referer || 'http://localhost').searchParams.get('mode') || '';
      } catch {
        refMode = '';
      }
      notifyClientReady({
        mode: refMode,
        secure: Boolean(req.socket.encrypted),
        ua: req.headers['user-agent'] || '',
        source: 'script',
      });
    }

    const ext = path.extname(target).toLowerCase();
    res.writeHead(200, {
      'content-type': MIME[ext] || 'application/octet-stream',
      'service-worker-allowed': '/',
      'cache-control': 'no-cache',
    });
    res.end(fs.readFileSync(target));
  };

  const httpServer = http.createServer(handleRequest);
  const httpsServer = https.createServer({ key: tls.keyPem, cert: tls.certPem }, handleRequest);
  // Ignore expected iOS Safari first-probe TLS alert before the user taps "Visit Website" or trusts CA
  httpsServer.on('tlsClientError', () => {});
  httpServer.on('clientError', () => {});

  const activeSockets = new Set();
  const muxServer = net.createServer((socket) => {
    activeSockets.add(socket);
    socket.on('close', () => activeSockets.delete(socket));
    socket.on('error', () => {});

    const onReadable = () => {
      const first = socket.read(1);
      if (!first) return;
      socket.off('readable', onReadable);
      socket.unshift(first);
      if (first[0] === 0x16) {
        httpsServer.emit('connection', socket);
      } else {
        httpServer.emit('connection', socket);
      }
    };
    socket.on('readable', onReadable);
  });

  return new Promise((resolve, reject) => {
    let fellBackToEphemeral = false;
    const onListenError = (err) => {
      if (err?.code === 'EADDRINUSE' && port !== 0 && !fellBackToEphemeral) {
        fellBackToEphemeral = true;
        muxServer.listen(0, host);
        return;
      }
      reject(err);
    };
    muxServer.on('error', onListenError);
    muxServer.listen(port, host, () => {
      muxServer.off('error', onListenError);
      muxServer.on('error', () => {});
      const addr = muxServer.address();
      const useHttps = preferHttps ?? host !== '127.0.0.1';
      const httpUrl = `http://${advertisedIp}:${addr.port}`;
      const httpsUrl = `https://${advertisedIp}:${addr.port}`;
      const url = useHttps ? httpsUrl : httpUrl;
      resolve({
        ip: advertisedIp,
        port: addr.port,
        url,
        httpUrl,
        httpsUrl,
        caUrl: `${httpUrl}/ca.crt`,
        caCertPem: tls.caCertPem,
        caCertFile: tls.caCertFile,
        caCommonName: tls.caCommonName,
        rigName: tls.rigName,
        get clientCount() {
          return connectedClients.length;
        },
        get micListeningCount() {
          return micListeningEvents.length;
        },
        onClientReady(fn) {
          clientListeners.add(fn);
          return () => clientListeners.delete(fn);
        },
        onMicListening(fn) {
          micListeners.add(fn);
          return () => micListeners.delete(fn);
        },
        onAcousticDiag(fn) {
          diagListeners.add(fn);
          return () => diagListeners.delete(fn);
        },
        onFountainComplete(fn) {
          fountainDoneListeners.add(fn);
          return () => fountainDoneListeners.delete(fn);
        },
        onJournalPlan(fn) {
          journalListeners.add(fn);
          return () => journalListeners.delete(fn);
        },
        get latestJournalPlan() {
          return latestJournalPlan;
        },
        waitForClient(timeoutMs = 120_000) {
          if (connectedClients.length > 0) {
            return Promise.resolve(connectedClients[connectedClients.length - 1]);
          }
          return new Promise((resWait, rejWait) => {
            const timer = setTimeout(() => {
              clientListeners.delete(onReady);
              rejWait(new Error(`Timed out after ${timeoutMs}ms waiting for phone to open Baffle Pocket`));
            }, timeoutMs);
            const onReady = (info) => {
              clearTimeout(timer);
              clientListeners.delete(onReady);
              resWait(info);
            };
            clientListeners.add(onReady);
          });
        },
        waitForMicListening(timeoutMs = 120_000) {
          if (micListeningEvents.length > 0) {
            return Promise.resolve(micListeningEvents[micListeningEvents.length - 1]);
          }
          return new Promise((resWait, rejWait) => {
            const timer = setTimeout(() => {
              micListeners.delete(onMic);
              rejWait(new Error(`Timed out after ${timeoutMs}ms waiting for phone mic to start listening`));
            }, timeoutMs);
            const onMic = (info) => {
              clearTimeout(timer);
              micListeners.delete(onMic);
              resWait(info);
            };
            micListeners.add(onMic);
          });
        },
        markHostMicReady(isReady = true) {
          hostMicReady = Boolean(isReady);
          if (hostMicReady) {
            for (const fn of hostMicReadyListeners) {
              try {
                fn();
              } catch {
                /* ignore */
              }
            }
            hostMicReadyListeners.clear();
          }
        },
        hasDrop(id) {
          return couplerDrops.has(id);
        },
        get phoneUnlock() {
          return phoneUnlock;
        },
        stageDrop(id, encryptedBytes) {
          couplerDrops.set(id, new Uint8Array(encryptedBytes));
        },
        takeDrop(id) {
          const b = couplerDrops.get(id);
          couplerDrops.delete(id);
          return b || null;
        },
        waitForDrop(expectedId = null, timeoutMs = 60_000) {
          if (expectedId && couplerDrops.has(expectedId)) {
            const existing = couplerDrops.get(expectedId);
            const meta = dropMeta.get(expectedId) || {};
            couplerDrops.delete(expectedId);
            dropMeta.delete(expectedId);
            return Promise.resolve({ id: expectedId, bytes: existing, meta });
          }
          return new Promise((resWait, rejWait) => {
            const timer = setTimeout(() => {
              dropListeners.delete(onPost);
              rejWait(new Error(`Timed out after ${timeoutMs}ms waiting for iPhone coupler upload`));
            }, timeoutMs);
            const onPost = (id, bytes, meta = {}) => {
              if (expectedId && id !== expectedId) return;
              clearTimeout(timer);
              dropListeners.delete(onPost);
              couplerDrops.delete(id);
              dropMeta.delete(id);
              resWait({ id, bytes, meta });
            };
            dropListeners.add(onPost);
          });
        },
        close() {
          clientListeners.clear();
          micListeners.clear();
          diagListeners.clear();
          hostMicReadyListeners.clear();
          fountainDoneListeners.clear();
          journalListeners.clear();
          dropListeners.clear();
          couplerDrops.clear();
          dropMeta.clear();
          for (const s of activeSockets) {
            try {
              s.destroy();
            } catch {
              /* ignore */
            }
          }
          return new Promise((r) => muxServer.close(() => r()));
        },
      });
    });
  });
}