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
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const POCKET_DIR = path.resolve(HERE, '..', 'ui', 'pocket');
const MODEM_DIR = path.resolve(HERE, '..', 'channels', 'modem');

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

/**
 * Start the ephemeral Pocket PWA + One-Time Encrypted Coupler HTTP server.
 */
export function startPocketServer({ host = '0.0.0.0', port = 0 } = {}) {
  /** @type {Map<string, Uint8Array>} ticketId -> AEAD-encrypted sync bundle */
  const couplerDrops = new Map();

  // Serve shared pure-JS DSP & Fountain-QR modules directly to the iPhone PWA so browser & CLI
  // share 100% byte-identical modulation, framing, and Luby-Transform Fountain math!
  const sharedModules = new Map([
    ['/shared/dsss_chirp.js', path.join(MODEM_DIR, 'dsss_chirp.js')],
    ['/shared/fountain_qr.js', path.join(MODEM_DIR, 'fountain_qr.js')],
    ['/shared/dsp_crc.js', null], // lightweight browser-safe crc16 shim for dsss_chirp/fountain_qr
  ]);

  /** @type {Set<(id: string, bytes: Uint8Array) => void>} */
  const dropListeners = new Set();

  const corsHeaders = {
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'content-type',
  };

  const server = http.createServer((req, res) => {
    const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
    const pathname = url.pathname;

    if (req.method === 'OPTIONS') {
      res.writeHead(204, corsHeaders);
      res.end();
      return;
    }

    // One-time encrypted coupler drop (ciphertext only; key is beamed acoustically/optically!)
    // CORS-enabled so an offline Home-Screen iPhone PWA installed from Machine A can seamlessly
    // pull/push encrypted drops against Machine B's ephemeral coupler port!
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
          couplerDrops.set(id, uploaded);
          for (const fn of dropListeners) {
            try {
              fn(id, uploaded);
            } catch {
              /* listener err */
            }
          }
          res.writeHead(200, { ...corsHeaders, 'content-type': 'application/json' });
          res.end(JSON.stringify({ stored: true, id, bytes: uploaded.length }));
        });
        return;
      }
    }

    // Serve shared DSP / Fountain modules (rewriting `./dsp_wasm.js` import to browser-pure `./dsp_crc.js`)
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
      const file = sharedModules.get(pathname);
      const src = fs
        .readFileSync(file, 'utf8')
        .replace(/from\s+['"]\.\/dsp_wasm\.js['"]/g, "from './dsp_crc.js'");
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

    const ext = path.extname(target).toLowerCase();
    res.writeHead(200, {
      'content-type': MIME[ext] || 'application/octet-stream',
      'service-worker-allowed': '/',
      'cache-control': 'no-cache',
    });
    res.end(fs.readFileSync(target));
  });

  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(port, host, () => {
      const addr = server.address();
      const lanIp = detectLanIpv4();
      const url = `http://${host === '127.0.0.1' ? '127.0.0.1' : lanIp}:${addr.port}`;
      resolve({
        ip: host === '127.0.0.1' ? '127.0.0.1' : lanIp,
        port: addr.port,
        url,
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
            couplerDrops.delete(expectedId);
            return Promise.resolve({ id: expectedId, bytes: existing });
          }
          return new Promise((resWait, rejWait) => {
            const timer = setTimeout(() => {
              dropListeners.delete(onPost);
              rejWait(new Error(`Timed out after ${timeoutMs}ms waiting for iPhone coupler upload`));
            }, timeoutMs);
            const onPost = (id, bytes) => {
              if (expectedId && id !== expectedId) return;
              clearTimeout(timer);
              dropListeners.delete(onPost);
              couplerDrops.delete(id);
              resWait({ id, bytes });
            };
            dropListeners.add(onPost);
          });
        },
        close() {
          dropListeners.clear();
          couplerDrops.clear();
          return new Promise((r) => server.close(() => r()));
        },
      });
    });
  });
}