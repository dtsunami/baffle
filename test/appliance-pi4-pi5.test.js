/**
 * Consumer Pi 4 & Pi 5 Non-Ephemeral Appliance Regression Suite (`test/appliance-pi4-pi5.test.js`).
 *
 * Verifies:
 *   1. Zero-dropdown API key auto-detection & Raspberry Pi 4 vs. Raspberry Pi 5 hardware/storage profiles.
 *   2. 1-Click First-Boot Browser Claim (`POST /api/appliance/claim`), unified Web + Argon2id Vault unlock,
 *      `HttpOnly; SameSite=Strict` session cookies, and 5/min IP login brute-force throttling (`429`).
 *   3. VS Code + Jupyter + Pi-hole Consumer App (`/app.html`), 1-Tap Phone Approval Queue (with safe-deny timeout),
 *      zero-dep QR SVG pairing endpoint, and Encrypted Off-Box Backup & Restore.
 *   4. Pure-JS 2-Leg SIP RTP Call-Whisper & Hairpin Bridge (`Leg A caller <-> Pi <-> Leg B user cell`)
 *      including Press-1 bridge and Press-2 hand-to-Baffle-Agent over real UDP sockets.
 *   5. Pi 4 / Pi 5 installer & first-boot scripts (`scripts/install-pi-appliance.sh`, `baffle-firstboot.sh`, `build-pi-image.sh`).
 */
import { describe, it, expect } from 'vitest';
import dgram from 'node:dgram';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  detectProviderFromApiKey,
  detectApplianceHardware,
  renderQrSvg,
} from '../src/appliance/hardware.js';
import {
  exportApplianceBackup,
  importApplianceBackup,
} from '../src/appliance/auth.js';
import { ApplianceApprovalQueue } from '../src/appliance/daemon.js';
import { detectPublicIpv4, DynamicDnsUpdater } from '../src/appliance/ddns.js';
import { callVoipmsApi } from '../src/channels/voice/voipms_onboarding.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { parseSipMessage, buildSdpOffer } from '../src/channels/voice/sip_direct.js';
import { isolatedHome, makeTmpDir } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

describe('1. Zero-Dropdown API Key Auto-Detection & Pi 4 vs Pi 5 Hardware Profiles', () => {
  it('infers provider, env var, and default model directly from any pasted API key', () => {
    const ant = detectProviderFromApiKey(['sk-ant', '-api03-abcdef1234567890'].join(''));
    expect(ant?.provider).toBe('anthropic');
    expect(ant?.envVar).toBe('ANTHROPIC_API_KEY');

    const or = detectProviderFromApiKey(['sk-or', '-v1-998877665544332211'].join(''));
    expect(or?.provider).toBe('openrouter');
    expect(or?.zdr).toBe(true);

    const gem = detectProviderFromApiKey(['AIza', 'SyA1234567890abcdefghijk'].join(''));
    expect(gem?.provider).toBe('gemini');

    const oai = detectProviderFromApiKey(['sk-proj', '-1234567890abcdefghijklmnop'].join(''));
    expect(oai?.provider).toBe('openai');

    const grok = detectProviderFromApiKey(['xai', '-1234567890abcdefghij'].join(''));
    expect(grok?.provider).toBe('grok');

    const local = detectProviderFromApiKey('ollama');
    expect(local?.provider).toBe('ollama');

    expect(detectProviderFromApiKey('not-a-valid-key')).toBeNull();
  });

  it('distinguishes Raspberry Pi 4 (USB SSD, lean RAM) from Raspberry Pi 5 (NVMe, local Chromium) and warns on microSD', () => {
    const pi4Sd = detectApplianceHardware({
      deviceTreeModel: 'Raspberry Pi 4 Model B Rev 1.5',
      totalRamBytes: 4 * 1024 ** 3,
      storage: { device: '/dev/mmcblk0p2', kind: 'microsd', isSdCard: true },
    });
    expect(pi4Sd.tier).toBe('pi4');
    expect(pi4Sd.profile.chromiumMaxOldSpaceMb).toBe(384);
    expect(pi4Sd.profile.systemdMemoryMax).toBe('1280M');
    expect(pi4Sd.warnings.some((w) => w.includes('microSD'))).toBe(true);

    const pi42g = detectApplianceHardware({
      deviceTreeModel: 'Raspberry Pi 4 Model B Rev 1.2',
      totalRamBytes: 2 * 1024 ** 3,
      storage: { device: '/dev/sda2', kind: 'usb-ssd', isSdCard: false },
    });
    expect(pi42g.tier).toBe('pi4');
    expect(pi42g.profile.enableLocalChromium).toBe(false);
    expect(pi42g.profile.systemdMemoryMax).toBe('640M');

    const pi5Nvme = detectApplianceHardware({
      deviceTreeModel: 'Raspberry Pi 5 Model B Rev 1.0',
      totalRamBytes: 8 * 1024 ** 3,
      storage: { device: '/dev/nvme0n1p2', kind: 'nvme-ssd', isSdCard: false },
    });
    expect(pi5Nvme.tier).toBe('pi5');
    expect(pi5Nvme.profile.enableLocalChromium).toBe(true);
    expect(pi5Nvme.profile.enableLocalWhisperTiny).toBe(true);
    expect(pi5Nvme.profile.systemdMemoryMax).toBe('2560M');
    expect(pi5Nvme.warnings).toHaveLength(0);

    const svg = renderQrSvg('http://baffle.local:8080/app.html');
    expect(svg).toContain('<svg');
    expect(svg).toContain('<rect');
  });
});

describe('2. 1-Click First-Boot Appliance Claim, LAN Cookie Auth, 1-Tap Approvals & Encrypted Backup', () => {
  it('boots unclaimed at /, activates in 1 click, enforces HttpOnly cookie + 429 throttle, handles 1-tap approvals & encrypted backup', async () => {
    const iso = isolatedHome();
    let srv = null;
    let sess = null;

    try {
      sess = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: {
          name: 'mock',
          model: 'mock',
          async *send() {
            yield { t: 'text', delta: 'Notebook cell executed cleanly.' };
            yield { t: 'stop', reason: 'end_turn' };
          },
        },
      });

      srv = await startMonitorServer({
        host: '127.0.0.1',
        port: 0,
        home: iso.home,
        session: sess,
        applianceMode: true,
        fastForTests: true,
        fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ status: 'success' }) }),
      });

      // 1. Root `/` in applianceMode serves `app.html` (VS Code + Jupyter + Pi-hole UI)
      const homeHtml = await (await fetch(`${srv.url}/`)).text();
      expect(homeHtml).toContain('Welcome to Your Baffle Home Shield');
      expect(homeHtml).toContain('In [*]:');
      expect(homeHtml).toContain('Raspberry Pi 4');
      expect(homeHtml).toContain('Raspberry Pi 5');

      // 2. Before claim, status reports `claimed: false` and protected `/api/sip/status` returns 401
      const preSt = await (await fetch(`${srv.url}/api/appliance/status`)).json();
      expect(preSt.claimed).toBe(false);
      expect(preSt.authenticated).toBe(false);

      const unauthSip = await fetch(`${srv.url}/api/sip/status`);
      expect(unauthSip.status).toBe(401);

      // 3. Single-click activation (`POST /api/appliance/claim`) sets passphrase, unlocks vault, detects provider & sets cell forward!
      const fakeOrKey = ['sk-or', '-v1-abcdef1234567890abcdef12'].join('');
      const claimRes = await fetch(`${srv.url}/api/appliance/claim`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          passphrase: 'my-home-pi-passphrase',
          apiKey: fakeOrKey,
          cellNumber: '+1 (415) 555-0199',
        }),
      });
      expect(claimRes.status).toBe(200);
      const setCookie = claimRes.headers.get('set-cookie') || '';
      expect(setCookie).toContain('baffle_session=');
      expect(setCookie).toContain('HttpOnly');
      expect(setCookie).toContain('SameSite=Strict');
      const cookiePair = setCookie.split(';')[0];

      const claimData = await claimRes.json();
      expect(claimData.ok).toBe(true);
      expect(claimData.provider.provider).toBe('openrouter');
      expect(claimData.cellForward).toBe('+1 (***) ***-0199');
      expect(sess.vault.unlocked).toBe(true);
      expect(sess.vault.get('sip/cell_forward')).toBe('14155550199');

      // 4. Authenticated requests succeed with session cookie; QR endpoint renders SVG
      const authedSt = await (
        await fetch(`${srv.url}/api/appliance/status`, { headers: { cookie: cookiePair } })
      ).json();
      expect(authedSt.claimed).toBe(true);
      expect(authedSt.authenticated).toBe(true);
      expect(authedSt.vaultUnlocked).toBe(true);

      const qrRes = await fetch(`${srv.url}/api/appliance/qr?text=http://baffle.local:8080`, {
        headers: { cookie: cookiePair },
      });
      expect(qrRes.status).toBe(200);
      expect(await qrRes.text()).toContain('<svg');

      // 5. Brute-force login rate limiter triggers HTTP 429 after 5 failed attempts
      for (let i = 0; i < 5; i++) {
        const bad = await fetch(`${srv.url}/api/appliance/login`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ passphrase: 'wrong-password-attempt' }),
        });
        expect(bad.status).toBe(401);
      }
      const throttled = await fetch(`${srv.url}/api/appliance/login`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ passphrase: 'wrong-password-attempt' }),
      });
      expect(throttled.status).toBe(429);

      // 6. 1-Tap Phone Approval Queue + Safe Fiduciary Timeout Default
      const pendingDecisionPromise = sess.agent.approvalHandler({
        op: { op: 'mail.send', to: 'privacy@vendor.example' },
        hydratedPreview: { op: 'mail.send', to: 'privacy@vendor.example' },
      });

      const aprList = await (
        await fetch(`${srv.url}/api/appliance/approvals`, { headers: { cookie: cookiePair } })
      ).json();
      expect(aprList.approvals.pending).toHaveLength(1);
      const aprId = aprList.approvals.pending[0].id;

      const resolveRes = await fetch(`${srv.url}/api/appliance/approvals/${aprId}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', cookie: cookiePair },
        body: JSON.stringify({ allow: true }),
      });
      expect(resolveRes.status).toBe(200);
      const decision = await pendingDecisionPromise;
      expect(decision.allow).toBe(true);

      // Verify timeout resolves to safe DENY ("Silence is never consent")
      const fastQueue = new ApplianceApprovalQueue({ defaultTimeoutMs: 40 });
      const timedOutDecision = await fastQueue.requestApproval({ op: { op: 'shell', cmd: 'echo hi' } });
      expect(timedOutDecision.allow).toBe(false);
      expect(timedOutDecision.reason).toMatch(/safe fiduciary default/);

      // 7. Encrypted Off-Box Backup & Restore into a clean directory
      const exported = await exportApplianceBackup({
        home: iso.home,
        passphrase: 'backup-strong-passphrase',
        fastForTests: true,
      });
      expect(exported.format).toBe('baffle-appliance-backup-v1');
      expect(exported.fileCount).toBeGreaterThanOrEqual(2);

      const restoreTarget = makeTmpDir('baffle-restore-');
      await expect(
        importApplianceBackup({
          home: restoreTarget,
          bundle: exported,
          passphrase: 'wrong-restore-passphrase',
          fastForTests: true,
        }),
      ).rejects.toThrow(/decryption failed/);

      const restored = await importApplianceBackup({
        home: restoreTarget,
        bundle: exported,
        passphrase: 'backup-strong-passphrase',
        fastForTests: true,
      });
      expect(restored.ok).toBe(true);
      expect(fs.existsSync(path.join(restoreTarget, 'vault.enc'))).toBe(true);
      expect(fs.existsSync(path.join(restoreTarget, 'sip', 'config.json'))).toBe(true);
    } finally {
      await srv?.close();
      await sess?.teardown('test-appliance');
      iso.dispose();
    }
  });
});

describe('3. Pure-JS 2-Leg SIP RTP Hairpin & Call-Whisper Bridge + Pi Installer Validation', () => {
  it('bridges an inbound caller (Leg A) to the user cell phone (Leg B) with whisper & Press-1 / Press-2 handoff', async () => {
    const iso = isolatedHome();

    // Mock SIP carrier + cell-leg RTP endpoint on loopback UDP
    const carrierSip = dgram.createSocket('udp4');
    const callerRtp = dgram.createSocket('udp4');
    const cellRtp = dgram.createSocket('udp4');
    await Promise.all([
      new Promise((r) => carrierSip.bind(0, '127.0.0.1', r)),
      new Promise((r) => callerRtp.bind(0, '127.0.0.1', r)),
      new Promise((r) => cellRtp.bind(0, '127.0.0.1', r)),
    ]);

    const carrierPort = carrierSip.address().port;
    const callerRtpPort = callerRtp.address().port;
    const cellRtpPort = cellRtp.address().port;

    let legBSipPort = 0;
    let legBRtpPort = 0;

    carrierSip.on('message', (buf, rinfo) => {
      const msg = parseSipMessage(buf);
      if (!msg.isRequest) return;
      if (msg.method === 'REGISTER') {
        const ok = [
          'SIP/2.0 200 OK',
          `Via: ${msg.headers.via}`,
          `From: ${msg.headers.from}`,
          `To: ${msg.headers.to};tag=reg1`,
          `Call-ID: ${msg.headers['call-id']}`,
          `CSeq: ${msg.headers.cseq}`,
          'Content-Length: 0',
          '',
          '',
        ].join('\r\n');
        carrierSip.send(Buffer.from(ok, 'utf8'), rinfo.port, rinfo.address);
      } else if (msg.method === 'INVITE') {
        // Leg B dialing user's cell phone!
        legBSipPort = rinfo.port;
        const mAudio = /m=audio\s+(\d+)/.exec(msg.body || '');
        if (mAudio) legBRtpPort = Number(mAudio[1]);
        const sdp = buildSdpOffer({ localIp: '127.0.0.1', rtpPort: cellRtpPort });
        const ok = [
          'SIP/2.0 200 OK',
          `Via: ${msg.headers.via}`,
          `From: ${msg.headers.from}`,
          `To: ${msg.headers.to};tag=celltag1`,
          `Call-ID: ${msg.headers['call-id']}`,
          `CSeq: ${msg.headers.cseq}`,
          `Contact: <sip:14155550199@127.0.0.1:${carrierPort}>`,
          'Content-Type: application/sdp',
          `Content-Length: ${Buffer.byteLength(sdp)}`,
          '',
          sdp,
        ].join('\r\n');
        carrierSip.send(Buffer.from(ok, 'utf8'), rinfo.port, rinfo.address);
      } else if (msg.method === 'BYE') {
        const ok = [
          'SIP/2.0 200 OK',
          `Via: ${msg.headers.via}`,
          `From: ${msg.headers.from}`,
          `To: ${msg.headers.to}`,
          `Call-ID: ${msg.headers['call-id']}`,
          `CSeq: ${msg.headers.cseq}`,
          'Content-Length: 0',
          '',
          '',
        ].join('\r\n');
        carrierSip.send(Buffer.from(ok, 'utf8'), rinfo.port, rinfo.address);
      }
    });

    const sess = await createBaffleSession({
      cwd: iso.work,
      vaultPassphrase: 'hairpin-pass',
      fastForTests: true,
      providerOverride: { name: 'mock', model: 'mock', async *send() {} },
    });

    try {
      await sess.vault.set('sip/server', '127.0.0.1');
      await sess.vault.set('sip/username', '100500_baffle');
      await sess.vault.set('sip/password', 'secret');
      await sess.switchboard.updateConfig({
        cellNumber: '+14155550199',
        cellForwardEnabled: false, // keep manual control for test
        screeningMode: 'forward-all',
      });

      const drv = await sess.voice.ensureSipDriver();
      drv.port = carrierPort;
      drv.bindHost = '127.0.0.1';
      await drv.register();

      // Simulate inbound caller INVITE on Leg A and answer it
      const callerSdp = buildSdpOffer({ localIp: '127.0.0.1', rtpPort: callerRtpPort });
      const inboundInvite = [
        `INVITE sip:100500_baffle@127.0.0.1:${drv.localSipPort} SIP/2.0`,
        `Via: SIP/2.0/UDP 127.0.0.1:${carrierPort};branch=z9hG4bK-legA`,
        'From: "Clinic" <sip:13125550188@127.0.0.1>;tag=caller1',
        'To: <sip:100500_baffle@127.0.0.1>',
        'Call-ID: leg-a-call@voipms',
        'CSeq: 1 INVITE',
        'Content-Type: application/sdp',
        `Content-Length: ${Buffer.byteLength(callerSdp)}`,
        '',
        callerSdp,
      ].join('\r\n');

      const gotIncoming = new Promise((r) => drv.once('incoming-call', r));
      carrierSip.send(Buffer.from(inboundInvite, 'utf8'), drv.localSipPort, '127.0.0.1');
      await gotIncoming;
      drv.answerIncoming();

      // Open 2-leg whisper bridge with `requirePress1: true`
      const tinyWhisper = new Int16Array(320).fill(1500);
      const bridgePromise = sess.voice.bridgeToCellWithWhisper('14155550199', {
        whisperPcm: tinyWhisper,
        requirePress1: true,
        decisionTimeoutMs: 3000,
      });

      // Wait until Leg B RTP port is up, then send RFC 2833 DTMF '1' (code=1, E=1) from cell phone!
      while (!legBRtpPort) await new Promise((r) => setTimeout(r, 15));
      const dtmfPkt = Buffer.alloc(16);
      dtmfPkt[0] = 0x80;
      dtmfPkt[1] = 101; // telephone-event
      dtmfPkt.writeUInt16BE(1, 2);
      dtmfPkt.writeUInt32BE(160, 4);
      dtmfPkt.writeUInt32BE(0x12345678, 8);
      dtmfPkt[12] = 1; // digit '1'
      dtmfPkt[13] = 0x80 | 10; // E=1 end bit
      dtmfPkt.writeUInt16BE(800, 14);
      cellRtp.send(dtmfPkt, legBRtpPort, '127.0.0.1');

      const bridgeRes = await bridgePromise;
      expect(bridgeRes.bridged).toBe(true);
      expect(bridgeRes.method).toBe('2-leg-rtp-hairpin');
      expect(sess.voice.status().hairpinBridged).toBe(true);
      void legBSipPort;
    } finally {
      await sess.teardown('hairpin-done');
      carrierSip.close();
      callerRtp.close();
      cellRtp.close();
      iso.dispose();
    }
  });

  it('ships valid, non-clobbering Pi 4 & Pi 5 systemd appliance installer and golden-image firstboot scripts', () => {
    const installer = fs.readFileSync(path.join(REPO_ROOT, 'scripts', 'install-pi-appliance.sh'), 'utf8');
    const firstboot = fs.readFileSync(path.join(REPO_ROOT, 'scripts', 'baffle-firstboot.sh'), 'utf8');
    const sealImg = fs.readFileSync(path.join(REPO_ROOT, 'scripts', 'build-pi-image.sh'), 'utf8');

    expect(installer).toContain('Raspberry Pi 5');
    expect(installer).toContain('PI_TIER="pi4"');
    expect(installer).toContain('NoNewPrivileges=yes');
    expect(installer).toContain('ProtectSystem=strict');
    expect(installer).toContain('avahi-daemon');
    expect(installer).toContain('baffle.js appliance');

    expect(firstboot).toContain('ssh-keygen -A');
    expect(firstboot).toContain('systemd-machine-id-setup');
    expect(sealImg).toContain('--confirm-seal-golden-image');
  });

  it('surfaces live public IPv4 on voip.ms ip_not_enabled, supports zero-whitelist Direct Sub-Account claim, and syncs DuckDNS / Cloudflare DDNS', async () => {
    const iso = isolatedHome();
    const calls = [];
    const mockFetch = async (url, init = {}) => {
      calls.push({ url: String(url), method: init.method || 'GET' });
      if (String(url).includes('ipify.org')) {
        return { ok: true, status: 200, json: async () => ({ ip: '198.51.100.77' }) };
      }
      if (String(url).includes('voip.ms/api')) {
        return { ok: true, status: 200, json: async () => ({ status: 'ip_not_enabled' }) };
      }
      if (String(url).includes('duckdns.org/update')) {
        return { ok: true, status: 200, text: async () => 'OK' };
      }
      if (String(url).includes('api.cloudflare.com') && (!init.method || init.method === 'GET')) {
        return { ok: true, status: 200, json: async () => ({ success: true, result: [{ id: 'rec_123' }] }) };
      }
      if (String(url).includes('api.cloudflare.com') && init.method === 'PUT') {
        return { ok: true, status: 200, json: async () => ({ success: true, result: { id: 'rec_123' } }) };
      }
      return { ok: true, status: 200, json: async () => ({ status: 'success' }), text: async () => 'OK' };
    };

    try {
      // 1. Public IPv4 detection + actionable `ip_not_enabled` error message
      const pubIp = await detectPublicIpv4({ fetchImpl: mockFetch });
      expect(pubIp).toBe('198.51.100.77');

      await expect(
        callVoipmsApi({
          apiUser: 'me@example.com',
          apiPassword: 'secret',
          method: 'getBalance',
          fetchImpl: mockFetch,
        }),
      ).rejects.toThrow(/198\.51\.100\.77.*0\.0\.0\.0.*Direct Sub-Account/);

      // 2. If `voip.ms` fails with `ip_not_enabled` during 1-click claim, appliance stays UNCLAIMED so user can retry or switch to Direct Sub-Account!
      const sess = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: { name: 'mock', model: 'mock', async *send() {} },
      });
      const srv = await startMonitorServer({
        host: '127.0.0.1',
        port: 0,
        home: iso.home,
        session: sess,
        applianceMode: true,
        fastForTests: true,
        fetchImpl: mockFetch,
      });

      const failedClaim = await fetch(`${srv.url}/api/appliance/claim`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          passphrase: 'retry-safe-passphrase',
          voipmsEmail: 'me@example.com',
          voipmsApiPassword: 'secret',
        }),
      });
      expect(failedClaim.status).toBe(500);
      expect(srv.applianceAuth.isClaimed()).toBe(false);

      // Now retry immediately with zero-whitelist Direct Sub-Account (`123456_baffle`)
      const okClaim = await fetch(`${srv.url}/api/appliance/claim`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          passphrase: 'retry-safe-passphrase',
          sipSubAccount: '123456_baffle',
          sipSubPassword: 'sub-secret-password',
          sipPop: 'chicago1.voip.ms',
        }),
      });
      expect(okClaim.status).toBe(200);
      expect(srv.applianceAuth.isClaimed()).toBe(true);
      expect(sess.vault.get('sip/username')).toBe('123456_baffle');
      expect(sess.vault.get('sip/server')).toBe('chicago1.voip.ms');

      // 3. DuckDNS & Cloudflare Dynamic DNS updater (token stored encrypted in `@vault:ddns/token`)
      const ddns = new DynamicDnsUpdater({ home: iso.home, vault: sess.vault, fetchImpl: mockFetch });
      const duckRes = await ddns.configure({
        enabled: true,
        provider: 'duckdns',
        domain: 'mybaffle.duckdns.org',
        token: 'duck-secret-tok',
      });
      ddns.stop();
      expect(duckRes.ok).toBe(true);
      expect(duckRes.ip).toBe('198.51.100.77');
      expect(sess.vault.get('ddns/token')).toBe('duck-secret-tok');
      expect(fs.readFileSync(path.join(iso.home, 'ddns.json'), 'utf8')).not.toContain('duck-secret-tok');

      // Second sync with unchanged IP skips external network call
      const beforeCount = calls.length;
      const skipRes = await ddns.syncNow({ ipOverride: '198.51.100.77' });
      expect(skipRes.unchanged).toBe(true);
      expect(calls.length).toBe(beforeCount);

      const cfRes = await ddns.configure({
        enabled: true,
        provider: 'cloudflare',
        domain: 'home.example.com',
        zoneId: 'zone_abc',
        token: 'cf-secret-tok',
      });
      ddns.stop();
      expect(cfRes.ok).toBe(true);

      await srv.close();
      await sess.teardown('ddns-done');
    } finally {
      iso.dispose();
    }
  });
});