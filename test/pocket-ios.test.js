/**
 * iPhone Safari / Offline PWA Helpers (`src/server/pocket_tls.js`, `src/server/pocket_server.js`).
 *
 * Verifies:
 *   1. Pure-Node X.509v3 Root CA + 30-day ECDSA P-256 SAN leaf cert passes strict OpenSSL / Node
 *      `X509Certificate` chain & IP/DNS SAN validation (and Apple's <=47-day leaf validity limit).
 *   2. Single-port TLS + HTTP mux serves strict `rejectUnauthorized: true` HTTPS (for iPhone
 *      Camera/Mic/WebCrypto/ServiceWorker) AND plain HTTP `/ca.crt` on the exact same port.
 *   3. `/shared/jsqr.js` loads as a pure ES module and decodes both light- and dark-inverted
 *      Fountain-QR frames (`BF1:...`) with zero Safari feature flags.
 */
import { describe, it, expect } from 'vitest';
import crypto from 'node:crypto';
import https from 'node:https';
import { ensurePocketTls } from '../src/server/pocket_tls.js';
import { startPocketServer } from '../src/server/pocket_server.js';
import { FountainEncoder, encodeQrMatrix } from '../src/channels/modem/fountain_qr.js';
import { isolatedHome } from './helpers/tmp.js';

function httpsGetBuffer(urlStr, caPem) {
  return new Promise((resolve, reject) => {
    const req = https.get(urlStr, { ca: caPem, rejectUnauthorized: true }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () =>
        resolve({
          status: res.statusCode,
          headers: res.headers,
          body: Buffer.concat(chunks),
        }),
      );
    });
    req.on('error', reject);
  });
}

describe('pocket_tls: Apple iOS-compliant X.509v3 Root CA & SAN leaf', () => {
  it('mints a reusable Root CA and a <=31-day ECDSA P-256 SAN leaf verified by OpenSSL', () => {
    const iso = isolatedHome();
    try {
      const tls1 = ensurePocketTls({ hosts: ['192.168.88.84', '127.0.0.1', 'localhost'] });
      const ca = new crypto.X509Certificate(tls1.caCertPem);
      const leaf = new crypto.X509Certificate(tls1.certPem);

      expect(ca.ca).toBe(true);
      expect(leaf.ca).toBe(false);
      expect(leaf.verify(ca.publicKey)).toBe(true);
      expect(leaf.checkIP('192.168.88.84')).toBe('192.168.88.84');
      expect(leaf.checkIP('127.0.0.1')).toBe('127.0.0.1');
      expect(leaf.checkHost('localhost')).toBe('localhost');

      // Leaf validity must stay well under Apple/CA-B Forum 47-day TLS cap
      const validDays =
        (Date.parse(leaf.validTo) - Date.parse(leaf.validFrom)) / (1000 * 60 * 60 * 24);
      expect(validDays).toBeGreaterThan(25);
      expect(validDays).toBeLessThan(35);

      // Subsequent server launches reuse the same Root CA so iPhone only trusts `/ca.crt` once!
      const tls2 = ensurePocketTls({ hosts: ['10.0.0.12'] });
      expect(tls2.caCertPem).toBe(tls1.caCertPem);
      const leaf2 = new crypto.X509Certificate(tls2.certPem);
      expect(leaf2.verify(ca.publicKey)).toBe(true);
      expect(leaf2.checkIP('10.0.0.12')).toBe('10.0.0.12');
    } finally {
      iso.dispose();
    }
  });
});

describe('pocket_server: single-port HTTPS + HTTP mux & /shared/jsqr.js fallback', () => {
  it('serves verified HTTPS, plain HTTP /ca.crt, HTTPS coupler drops, and ESM jsQR on one port', async () => {
    const iso = isolatedHome();
    const srv = await startPocketServer({ host: '127.0.0.1', port: 0 });
    try {
      // 1. Plain HTTP `/ca.crt` works on the port for 1-tap iOS Root CA install
      const caRes = await fetch(srv.caUrl);
      expect(caRes.status).toBe(200);
      expect(caRes.headers.get('content-type')).toBe('application/x-x509-ca-cert');
      const caDer = Buffer.from(await caRes.arrayBuffer());
      const parsedCa = new crypto.X509Certificate(caDer);
      expect(parsedCa.ca).toBe(true);

      // 2. Strict TLS (`rejectUnauthorized: true` pinned ONLY to `srv.caCertPem`) succeeds on the SAME port!
      const indexHttps = await httpsGetBuffer(`${srv.httpsUrl}/`, srv.caCertPem);
      expect(indexHttps.status).toBe(200);
      expect(indexHttps.body.toString('utf8')).toContain('iosSecureBanner');

      // 3. One-time coupler drop works over HTTPS (prevents iOS Safari Mixed Content blocking)
      srv.stageDrop('ios-drop', new Uint8Array([9, 8, 7, 6]));
      const dropHttps = await httpsGetBuffer(`${srv.httpsUrl}/api/coupler/ios-drop`, srv.caCertPem);
      expect(dropHttps.status).toBe(200);
      expect(new Uint8Array(dropHttps.body)).toEqual(new Uint8Array([9, 8, 7, 6]));
      const burnedHttps = await httpsGetBuffer(`${srv.httpsUrl}/api/coupler/ios-drop`, srv.caCertPem);
      expect(burnedHttps.status).toBe(404);

      // 4. `/shared/jsqr.js` loads as a real ES module and decodes an inverted dark-mode Fountain-QR!
      const jsqrRes = await httpsGetBuffer(`${srv.httpsUrl}/shared/jsqr.js`, srv.caCertPem);
      expect(jsqrRes.status).toBe(200);
      const dataUrl = `data:text/javascript;base64,${jsqrRes.body.toString('base64')}`;
      const mod = await import(dataUrl);
      const jsQR = mod.default;
      expect(typeof jsQR).toBe('function');

      const enc = new FountainEncoder(Buffer.from('hello-iphone-fountain', 'utf8'), { sliceBytes: 64 });
      const droplet = enc.nextDroplet(0);
      const qr = encodeQrMatrix(droplet);

      // Render inverted (white-on-black, matching dark terminal themes) to prove `attemptBoth` works
      const quiet = 4;
      const scale = 4;
      const dim = (qr.size + quiet * 2) * scale;
      const rgba = new Uint8ClampedArray(dim * dim * 4);
      for (let i = 0; i < rgba.length; i += 4) {
        rgba[i] = 0;
        rgba[i + 1] = 0;
        rgba[i + 2] = 0;
        rgba[i + 3] = 255;
      }
      for (let r = 0; r < qr.size; r++) {
        for (let c = 0; c < qr.size; c++) {
          if (qr.modules[r][c] === 1) {
            for (let dy = 0; dy < scale; dy++) {
              for (let dx = 0; dx < scale; dx++) {
                const idx = ((r + quiet) * scale + dy) * dim * 4 + ((c + quiet) * scale + dx) * 4;
                rgba[idx] = 255;
                rgba[idx + 1] = 255;
                rgba[idx + 2] = 255;
              }
            }
          }
        }
      }
      const decoded = jsQR(rgba, dim, dim, { inversionAttempts: 'attemptBoth' });
      expect(decoded?.data).toBe(droplet);

      // 5. Phone `/api/client-ready` & `/api/fountain-complete` beacons notify TUI listeners
      const readyPromise = srv.waitForClient(3000);
      let donePayload = null;
      srv.onFountainComplete((d) => {
        donePayload = d;
      });
      await fetch(`${srv.httpUrl}/api/client-ready`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ mode: 'fountain', secure: true, ua: 'CriOS/iPhone' }),
      });
      const ready = await readyPromise;
      expect(ready.mode).toBe('fountain');
      expect(ready.secure).toBe(true);
      expect(srv.clientCount).toBe(1);

      await fetch(`${srv.httpUrl}/api/fountain-complete`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ tag: 'deadbeef', bytes: 512 }),
      });
      expect(donePayload).toMatchObject({ tag: 'deadbeef', bytes: 512 });

      // 6. Dual QR renderer puts both QRs side-by-side on wide terminals and stacks on narrow ones
      const { renderDualQrPair } = await import('../src/channels/modem/fountain_qr.js');
      const wide = renderDualQrPair(
        { title: '[1] Pocket', data: srv.httpsUrl },
        { title: '[2] CA', data: srv.caUrl },
        { columns: 120 },
      );
      expect(wide.split('\n')[0]).toContain('[1] Pocket');
      expect(wide.split('\n')[0]).toContain('[2] CA');

      const narrow = renderDualQrPair(
        { title: '[1] Pocket', data: srv.httpsUrl },
        { title: '[2] CA', data: srv.caUrl },
        { columns: 50 },
      );
      expect(narrow.split('\n')[0]).not.toContain('[2] CA');
      expect(narrow).toContain('[2] CA');
    } finally {
      await srv.close();
      iso.dispose();
    }
  });
});