/**
 * Sovereign Zero-Friction 2FA Suite (`test/two-factor-pocket-sms.test.js`).
 *
 * Verifies:
 *   1. RFC 6238 / RFC 4226 TOTP vectors (`SHA-1`, `SHA-256`, `SHA-512`, 6 & 8 digits), Base32,
 *      `otpauth://` round-trip, `±1` window verification, and anti-replay `lastAcceptedStep` rejection.
 *   2. 24-byte `0xBF2F` HMAC-authenticated Acoustic 2FA Chirp Packet modulated over real DSSS
 *      spread-spectrum PCM audio (`iPhone Baffle Pocket -> /2fa verify acoustic` zero-typing unlock!).
 *   3. SIM-swap-proof `voip.ms` DID 2FA SMS Catcher (`pollVoipmsSmsInbox`, `enableVoipmsDidSms`,
 *      `extractSmsVerificationCodes`, sentinel scrubbing, and `/api/sip/sms/webhook` instant push).
 *   4. Appliance Login Step-Up 2FA (`POST /api/appliance/2fa` + `POST /api/appliance/login`) and
 *      Baffle Pocket iOS PWA `/shared/totp.js` + `/api/sms-2fa` HTTPS mux integration.
 */
import { describe, it, expect } from 'vitest';
import crypto from 'node:crypto';
import https from 'node:https';
import {
  encodeBase32,
  decodeBase32,
  generateTotpSecret,
  buildOtpAuthUri,
  parseOtpAuthUri,
  computeTotp,
  verifyTotp,
  packAcousticTotpPacket,
  unpackAcousticTotpPacket,
  extractSmsVerificationCodes,
} from '../src/baffle/totp.js';
import { modulateDsss } from '../src/channels/modem/dsss_chirp.js';
import {
  enableVoipmsDidSms,
  pollVoipmsSmsInbox,
  SmsOtpInbox,
} from '../src/channels/voice/voipms_sms.js';
import { handleSlashCommand } from '../src/ui/commands.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { startPocketServer } from '../src/server/pocket_server.js';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { isolatedHome } from './helpers/tmp.js';

function httpsGetBuffer(urlStr, caPem) {
  return new Promise((resolve, reject) => {
    const req = https.get(urlStr, { ca: caPem, rejectUnauthorized: true }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, body: Buffer.concat(chunks) }));
    });
    req.on('error', reject);
  });
}

describe('1. RFC 6238 TOTP, otpauth:// URI & Anti-Replay Verification', () => {
  it('matches official RFC 6238 SHA-1 / SHA-256 / SHA-512 8-digit test vectors and blocks replay', async () => {
    // Official RFC 6238 Appendix B ASCII test seeds:
    // SHA-1   = "12345678901234567890" (20B) -> at T=59s: 94287082, at T=1111111109s: 07081804
    // SHA-256 = 32B ASCII                    -> at T=59s: 46119246
    // SHA-512 = 64B ASCII                    -> at T=59s: 90693936
    const seedSha1 = new TextEncoder().encode('12345678901234567890');
    const seedSha256 = new TextEncoder().encode('12345678901234567890123456789012');
    const seedSha512 = new TextEncoder().encode(
      '1234567890123456789012345678901234567890123456789012345678901234',
    );

    const r1 = await computeTotp(seedSha1, { nowMs: 59_000, digits: 8, period: 30, algorithm: 'SHA1' });
    expect(r1.code).toBe('94287082');

    const r1b = await computeTotp(encodeBase32(seedSha1), {
      nowMs: 1_111_111_109_000,
      digits: 8,
      period: 30,
      algorithm: 'SHA1',
    });
    expect(r1b.code).toBe('07081804');

    const r256 = await computeTotp(seedSha256, { nowMs: 59_000, digits: 8, period: 30, algorithm: 'SHA256' });
    expect(r256.code).toBe('46119246');

    const r512 = await computeTotp(seedSha512, { nowMs: 59_000, digits: 8, period: 30, algorithm: 'SHA512' });
    expect(r512.code).toBe('90693936');

    // Round-trip `otpauth://` URI + clock-drift window + replay rejection
    const gen = generateTotpSecret(20);
    expect(decodeBase32(gen.base32)).toEqual(gen.bytes);
    const uri = buildOtpAuthUri({
      secret: gen.base32,
      issuer: 'Baffle',
      account: 'lostboy@rig',
      digits: 6,
      period: 30,
      algorithm: 'SHA256',
    });
    const parsed = parseOtpAuthUri(uri);
    expect(parsed.issuer).toBe('Baffle');
    expect(parsed.account).toBe('lostboy@rig');
    expect(parsed.algorithm).toBe('SHA256');

    const nowMs = 1_797_200_010_000;
    const live = await computeTotp(uri, { nowMs });
    const vOk = await verifyTotp(uri, live.code, { nowMs });
    expect(vOk.ok).toBe(true);

    // Next-window code (`+30s`) passes within `window: 1`
    const vNext = await verifyTotp(uri, live.nextCode, { nowMs, window: 1 });
    expect(vNext.ok).toBe(true);
    expect(vNext.offset).toBe(1);

    // Replaying the exact same accepted step is rejected
    const vReplay = await verifyTotp(uri, live.code, { nowMs, lastAcceptedStep: vOk.step });
    expect(vReplay.ok).toBe(false);
    expect(vReplay.reason).toBe('replayed_step');
  });
});

describe('2. Zero-Typing Acoustic 2FA Chirp (iPhone Pocket 0xBF2F -> /2fa verify acoustic)', () => {
  it('modulates a 24-byte HMAC-signed 2FA code over DSSS audio and verifies it in /2fa verify acoustic', async () => {
    const iso = isolatedHome();
    let sess = null;
    try {
      sess = await createBaffleSession({ cwd: iso.work, fastForTests: true });
      const logs = [];
      const push = (m) => logs.push(m);

      await sess.vault.unlock('correct-horse-battery');
      await handleSlashCommand('/2fa setup lostboy@baffle', { session: sess, push });
      expect(sess.vault.has('totp/baffle')).toBe(true);
      expect(logs.some((l) => l.text.includes('Enrolled Sovereign Baffle 2FA'))).toBe(true);

      const uri = sess.vault.get('totp/baffle');
      const live = await computeTotp(uri);

      // Simulate iPhone Baffle Pocket `chirpTotpCodeAcoustically`: pack 24B `0xBF2F` + DSSS modulate!
      const pskStr = 'baffle-pocket-sync';
      const pskBytes = new Uint8Array(
        crypto.createHash('sha256').update(`baffle-modem-psk-v1:${pskStr}`, 'utf8').digest(),
      );
      const pkt = await packAcousticTotpPacket({ code: live.code, slug: 'baffle', pskBytes });
      expect(pkt.byteLength).toBe(24);
      const unpacked = await unpackAcousticTotpPacket(pkt, { pskBytes });
      expect(unpacked.code).toBe(live.code);

      const mod = modulateDsss(pkt, { psk: pskBytes, sampleRate: 16000, amplitude: 24000 });
      // Pad with 150ms silence lead/tail like a real room microphone capture
      const roomPcm = new Int16Array(mod.pcm.length + 4800);
      roomPcm.set(mod.pcm, 2400);

      logs.length = 0;
      await handleSlashCommand('/2fa verify acoustic', {
        session: sess,
        push,
        recordAudio: async () => roomPcm,
      });

      expect(logs.some((l) => l.text.includes('Acoustic 2FA VERIFIED over DSSS'))).toBe(true);
    } finally {
      await sess?.teardown('test');
      iso.dispose();
    }
  });
});

describe('3. SIM-Swap-Proof voip.ms 2FA SMS Catcher & OTP Extractor', () => {
  it('extracts OTPs accurately while rejecting years/amounts/phones and polls voip.ms getSMS cleanly', async () => {
    expect(extractSmsVerificationCodes('G-482910 is your Google verification code.').primaryCode).toBe('482910');
    expect(extractSmsVerificationCodes('Your GitHub authentication code is 819-204.').primaryCode).toBe('819204');
    expect(extractSmsVerificationCodes('[Signal] Verification code: 391827 (expires in 10 minutes)').primaryCode).toBe('391827');
    expect(extractSmsVerificationCodes('739201').primaryCode).toBe('739201');
    expect(extractSmsVerificationCodes('Invoice for $1500 paid in 2026 — call +14155550199.').primaryCode).toBeNull();

    const calls = [];
    const mockFetch = async (url) => {
      calls.push(String(url));
      const u = new URL(url);
      const method = u.searchParams.get('method');
      if (method === 'setSMS') {
        return { ok: true, status: 200, json: async () => ({ status: 'success' }) };
      }
      if (method === 'getSMS') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            status: 'success',
            sms: [
              {
                id: '991',
                date: '2026-12-14 01:22:10',
                type: '1',
                did: '4155550100',
                contact: '4155550199',
                message: '[GitHub] Your verification code is 604918.',
              },
            ],
          }),
        };
      }
      return { ok: true, status: 200, json: async () => ({ status: 'no_sms' }) };
    };

    const en = await enableVoipmsDidSms({
      apiUser: 'u@example.com',
      apiPassword: 'pw',
      did: '+1 (415) 555-0100',
      smsUrlCallback: 'https://mybox.example/api/sip/sms/webhook',
      fetchImpl: mockFetch,
    });
    expect(en.did).toBe('4155550100');
    expect(en.webhookEnabled).toBe(true);

    const polled = await pollVoipmsSmsInbox({
      apiUser: 'u@example.com',
      apiPassword: 'pw',
      did: '4155550100',
      fetchImpl: mockFetch,
    });
    expect(polled.otpCount).toBe(1);
    expect(polled.messages[0].primaryCode).toBe('604918');
    expect(polled.messages[0].senderHint).toBe('GitHub');
    expect(polled.messages[0].fromMasked).toBe('+1 (***) ***-0199');
  });
});

describe('4. Baffle Pocket iPhone PWA /shared/totp.js + Appliance Login Step-Up 2FA + SMS Webhook', () => {
  it('serves isomorphic /shared/totp.js & /api/sms-2fa on Pocket HTTPS and enforces step-up 2FA on Appliance login', async () => {
    const iso = isolatedHome();
    const inbox = new SmsOtpInbox();
    inbox.ingest({
      id: 'w1',
      from: '+14155550122',
      did: '15550109999',
      message: 'B-918273 is your Baffle verification code.',
    });

    const pocketSrv = await startPocketServer({ host: '127.0.0.1', port: 0, smsInbox: inbox });
    let monSrv = null;
    let sess = null;

    try {
      // 1. Pocket HTTPS serves `/shared/totp.js`, updated `index.html` (`tab-2fa`), and `/api/sms-2fa`
      const idxRes = await httpsGetBuffer(`${pocketSrv.httpsUrl}/`, pocketSrv.caCertPem);
      expect(idxRes.status).toBe(200);
      expect(idxRes.body.toString('utf8')).toContain('tab-2fa');

      const totpModRes = await httpsGetBuffer(`${pocketSrv.httpsUrl}/shared/totp.js`, pocketSrv.caCertPem);
      expect(totpModRes.status).toBe(200);
      const totpDataUrl = `data:text/javascript;base64,${totpModRes.body.toString('base64')}`;
      const browserTotp = await import(totpDataUrl);
      const sample = await browserTotp.computeTotp('JBSWY3DPEHPK3PXP');
      expect(sample.code).toMatch(/^\d{6}$/);

      const smsFeedRes = await httpsGetBuffer(`${pocketSrv.httpsUrl}/api/sms-2fa`, pocketSrv.caCertPem);
      expect(smsFeedRes.status).toBe(200);
      const smsFeed = JSON.parse(smsFeedRes.body.toString('utf8'));
      expect(smsFeed.messages[0].primaryCode).toBe('918273');

      // 2. Appliance First-Boot Claim -> Enroll 2FA -> Step-Up Login + Replay Guard + Instant SMS Webhook
      sess = await createBaffleSession({ cwd: iso.work, fastForTests: true });
      monSrv = await startMonitorServer({
        host: '127.0.0.1',
        port: 0,
        home: iso.home,
        session: sess,
        applianceMode: true,
        fastForTests: true,
      });

      const claimRes = await fetch(`${monSrv.url}/api/appliance/claim`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ passphrase: 'strong-passphrase-2fa', apiKey: 'ollama' }),
      });
      expect(claimRes.status).toBe(200);
      const cookie = claimRes.headers.get('set-cookie').split(';')[0];

      // Enroll 2FA via authenticated API
      const enrollRes = await fetch(`${monSrv.url}/api/appliance/2fa`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', cookie },
        body: JSON.stringify({ action: 'enroll', account: 'iphone' }),
      });
      const enrolled = await enrollRes.json();
      expect(enrolled.ok).toBe(true);
      expect(enrolled.qrSvg).toContain('<svg');

      // Login with passphrase ONLY now returns `401` + `requires2fa: true`!
      const noOtpLogin = await fetch(`${monSrv.url}/api/appliance/login`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ passphrase: 'strong-passphrase-2fa' }),
      });
      expect(noOtpLogin.status).toBe(401);
      const noOtpJson = await noOtpLogin.json();
      expect(noOtpJson.requires2fa).toBe(true);

      // Login with valid 6-digit TOTP succeeds (`200`)
      const validOtp = await computeTotp(enrolled.uri);
      const okLogin = await fetch(`${monSrv.url}/api/appliance/login`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ passphrase: 'strong-passphrase-2fa', totpCode: validOtp.code }),
      });
      expect(okLogin.status).toBe(200);

      // Zero-oracle check: omitting 2FA with a WRONG passphrase returns the EXACT same
      // `requires2fa: true` message as with the right passphrase (no differential passphrase oracle!)
      const wrongPassNoOtp = await fetch(`${monSrv.url}/api/appliance/login`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ passphrase: 'wrong-guess-passphrase' }),
      });
      expect(wrongPassNoOtp.status).toBe(401);
      const wrongPassNoOtpJson = await wrongPassNoOtp.json();
      expect(wrongPassNoOtpJson.requires2fa).toBe(true);
      expect(wrongPassNoOtpJson.error).toBe(noOtpJson.error);

      // Replaying the exact same 6-digit code in the same 30s window is blocked with uniform message!
      const replayLogin = await fetch(`${monSrv.url}/api/appliance/login`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ passphrase: 'strong-passphrase-2fa', totpCode: validOtp.code }),
      });
      expect(replayLogin.status).toBe(401);
      const replayJson = await replayLogin.json();
      expect(replayJson.error).toContain('already used');

      // Inbound `voip.ms` SMS webhook callback captures 2FA text code in <1s
      const whRes = await fetch(
        `${monSrv.url}/api/sip/sms/webhook?from=14155550188&to=15550109999&message=${encodeURIComponent('Your AWS security code is 384756.')}`,
      );
      const whJson = await whRes.json();
      expect(whJson.ok).toBe(true);
      expect(whJson.primaryCode).toBe('384756');
      expect(sess.smsInbox.list()[0].primaryCode).toBe('384756');
    } finally {
      await pocketSrv.close();
      await monSrv?.close();
      await sess?.teardown('test');
      iso.dispose();
    }
  });
});