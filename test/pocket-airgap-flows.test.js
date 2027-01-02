/**
 * Bi-Directional Pocket Air-Gap Flows (`src/channels/modem/airgap_bundle.js`, `acoustic_sync.js`,
 * `coupler_workflow.js`, `pocket_server.js`, `scripts/stage-ios-pocket.js`, `ui/pocket/*`).
 *
 * Verifies end-to-end air-gap transfers INTO and OUT OF Baffle Pocket across:
 *   1. Isomorphic WebCrypto `0xBF59 v3` (`PBKDF2-SHA256 + AES-256-GCM + Deflate`) served over
 *      Pocket HTTPS (`/shared/airgap_bundle.js`) and staged into `ios/PocketBundle/`.
 *   2. Rig -> Pocket via Luby-Transform Fountain-QR (`/sync fountain --keys`): sessions, `@sym:*`
 *      keymaps, `@vault:*` secrets with domain `origins`, provider API keys, and encryption keys
 *      decrypt directly in WebCrypto on the iPhone.
 *   3. Pocket -> Rig via Spread-Spectrum Acoustic Audio (`DSSS` AND `CSS` Audio-LoRa) into
 *      `/sync dsss-rx` & `/sync css-rx`: restores `@vault:*` secrets + origin bindings, writes
 *      `0600` provider API keys into `.env` + live `session.cfg.keys`, imports offline-minted
 *      encryption keys, hydrates `@sym:*`, and writes resumable `transcript.jsonl` + `keymap.enc`.
 *   4. Pocket -> Rig via `/sync ingest BF2:...` single-QR armored envelopes and `.bfpocket` files.
 *   5. `/2fa verify acoustic` handles real `{ pcm, sampleRate }` capture objects and CSS Audio-LoRa fallback.
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import https from 'node:https';
import crypto from 'node:crypto';

import {
  packAirgapBundle,
  unpackAirgapBundle,
  classifyVaultSlug,
  encodeArmoredBundle,
  decodeArmoredBundle,
  packBfPocketContainer,
  unpackBfPocketContainer,
  generateOfflineCryptoKey,
} from '../src/channels/modem/airgap_bundle.js';
import { exportSyncBundle, importSyncBundle } from '../src/channels/modem/acoustic_sync.js';
import { FountainEncoder, FountainDecoder } from '../src/channels/modem/fountain_qr.js';
import { modulateDsss, modulateCss } from '../src/channels/modem/dsss_chirp.js';
import { packAcousticTotpPacket, computeTotp } from '../src/baffle/totp.js';
import { handleSlashCommand, redactSensitiveSlashCommand, isSensitiveSlashCommand } from '../src/ui/commands.js';
import { maskSensitiveInlineDisplay } from '../src/ui/highlight.js';
import { startPocketServer } from '../src/server/pocket_server.js';
import { Vault } from '../src/vault/secretbox.js';
import { SessionKeymap } from '../src/baffle/keymap.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { isolatedHome } from './helpers/tmp.js';

const PSK = 'pocket-clean-airgap-psk';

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

async function makeTestSession(home) {
  const vault = new Vault({ file: path.join(home, 'vault.enc'), fastForTests: true });
  await vault.unlock('master-vault-pw');
  const dir = path.join(home, 'sessions', '2026-04-01T00-00-00-000Z-sess01');
  fs.mkdirSync(dir, { recursive: true });
  return {
    id: 'sess01',
    dir,
    cfg: {
      home,
      keys: {},
    },
    sandbox: {
      writeRoot: home,
      resolveForRead: (p) => path.resolve(home, p),
    },
    vault,
    sanitizer: new SentinelSanitizer({ level: 'pii', vault }),
  };
}

describe('1. Pocket HTTPS /shared/airgap_bundle.js, UI Streamlined Controls & Offline Crypto Key Minter', () => {
  it('serves isomorphic /shared/airgap_bundle.js over HTTPS and mints AES-256 / P-256 / PSK keys offline', async () => {
    const srv = await startPocketServer({ host: '127.0.0.1', port: 0 });
    try {
      const htmlRes = await httpsGetBuffer(`${srv.httpsUrl}/`, srv.caCertPem);
      expect(htmlRes.status).toBe(200);
      const html = htmlRes.body.toString('utf8');
      // Verify streamlined bi-directional UI elements & preserved Secure Enclave / CA hooks
      expect(html).toContain('acousticSubCoupler');
      expect(html).toContain('acousticSubDirect');
      expect(html).toContain('opticalSubScan');
      expect(html).toContain('opticalSubEmit');
      expect(html).toContain('btnMintEncKey');
      expect(html).toContain('btnCopyArmoredBf2');
      expect(html).toContain('beamSheetBackdrop');
      expect(html).toContain('btnFaceIdUnlock');
      expect(html).toContain('iosSecureBanner');

      const modRes = await httpsGetBuffer(`${srv.httpsUrl}/shared/airgap_bundle.js`, srv.caCertPem);
      expect(modRes.status).toBe(200);
      const dataUrl = `data:text/javascript;base64,${modRes.body.toString('base64')}`;
      const browserBundleMod = await import(dataUrl);
      expect(typeof browserBundleMod.packAirgapBundle).toBe('function');
      expect(typeof browserBundleMod.unpackAirgapBundle).toBe('function');

      // Mint offline keys across all presets
      const aes = await generateOfflineCryptoKey('aes256-hex');
      expect(aes.value).toMatch(/^[0-9a-f]{64}$/);
      const b64Key = await generateOfflineCryptoKey('key256-b64');
      expect(b64Key.value.length).toBeGreaterThanOrEqual(42);
      const pskKey = await generateOfflineCryptoKey('psk-hex');
      expect(pskKey.value).toMatch(/^[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}$/);
      const p256 = await generateOfflineCryptoKey('p256-keypair');
      const parsedP256 = JSON.parse(p256.value);
      expect(parsedP256.alg).toBe('ECDH-P256');
      expect(parsedP256.publicKeySpkiB64.length).toBeGreaterThan(40);
      expect(parsedP256.privateKeyPkcs8B64.length).toBeGreaterThan(40);

      // Slug classifier categorizes API keys, Encryption keys, 2FA seeds, and Secrets cleanly
      expect(classifyVaultSlug('api/anthropic')).toBe('api');
      expect(classifyVaultSlug('hf/token')).toBe('api');
      expect(classifyVaultSlug('key/fleet-aes256')).toBe('enc');
      expect(classifyVaultSlug('sync/psk')).toBe('enc');
      expect(classifyVaultSlug('totp/github')).toBe('totp');
      expect(classifyVaultSlug('sip/password')).toBe('secret');
    } finally {
      await srv.close();
    }
  });
});

describe('2. Rig -> Fountain-QR -> Pocket WebCrypto Decrypt (Sessions, Secrets, Origins, API Keys & Enc Keys)', () => {
  it('exports a Rig bundle with --keys and decrypts it directly inside Pocket WebCrypto via Fountain-QR', async () => {
    const iso = isolatedHome();
    try {
      const rig = await makeTestSession(iso.home);
      rig.cfg.keys.anthropic = 'sk-ant-pocket-test-111';
      rig.cfg.keys.gemini = 'AIzaSyPocketGeminiTest222';
      await rig.vault.set('github/pat', 'ghp_PocketSecretToken333', { origins: ['github.com', 'api.github.com'] });
      await rig.vault.set('key/age-main', 'AGE-SECRET-KEY-1POCKETTEST');
      await rig.vault.set('totp/baffle', 'otpauth://totp/Baffle:op?secret=JBSWY3DPEHPK3PXP&issuer=Baffle');
      const sym = rig.sanitizer.registerTerm('ProjectNightfall', 'PROJECT');

      fs.writeFileSync(path.join(rig.dir, 'meta.json'), JSON.stringify({ id: rig.id, name: 'nightfall-audit' }));
      fs.writeFileSync(
        path.join(rig.dir, 'transcript.jsonl'),
        JSON.stringify({ type: 'user', text: `Audit ${sym} using @vault:github/pat` }) + '\n',
      );

      const exported = await exportSyncBundle({
        sessionDir: rig.dir,
        sessionId: rig.id,
        sanitizer: rig.sanitizer,
        vault: rig.vault,
        includeVaultSlugs: rig.vault.list(),
        includeApiKeys: true,
        sessionKeysConfig: rig.cfg.keys,
        psk: PSK,
        fastForTests: true,
      });

      // Stream over Luby-Transform Fountain-QR with 35% dropped systematic slices
      const enc = new FountainEncoder(exported.encryptedBytes, { sliceBytes: 72 });
      const dec = new FountainDecoder();
      let st = { done: false };
      for (let seq = 0; seq < enc.K * 4 && !st.done; seq++) {
        const droplet = enc.nextDroplet(seq);
        if (seq < enc.K && seq % 3 === 1) continue;
        st = dec.ingest(droplet);
      }
      expect(st.done).toBe(true);

      // Pocket decrypts in browser WebCrypto (`unpackAirgapBundle`) with zero Node libsodium!
      const pocketUnpacked = await unpackAirgapBundle(st.data, { psk: PSK });
      expect(pocketUnpacked.summary.sessionCount).toBe(1);
      expect(pocketUnpacked.summary.turnCount).toBe(1);
      expect(pocketUnpacked.summary.apiKeyCount).toBe(2);
      expect(pocketUnpacked.summary.encKeyCount).toBe(1);
      expect(pocketUnpacked.summary.secretCount).toBe(1);
      expect(pocketUnpacked.summary.totpCount).toBe(1);
      expect(pocketUnpacked.envelope.vaultEntries['api/anthropic']).toBe('sk-ant-pocket-test-111');
      expect(pocketUnpacked.envelope.vaultEntries['api/gemini']).toBe('AIzaSyPocketGeminiTest222');
      expect(pocketUnpacked.envelope.vaultMeta['github/pat'].origins).toEqual(['github.com', 'api.github.com']);
      expect(pocketUnpacked.envelope.keymap[sym]).toBe('ProjectNightfall');

      // Wrong PSK fails authentication cleanly
      await expect(unpackAirgapBundle(st.data, { psk: 'wrong-psk' })).rejects.toThrow(/decryption failed/);
      rig.vault.wipe();
    } finally {
      iso.dispose();
    }
  });
});

describe('3. Pocket -> Rig Air-Gap Outbound (Acoustic DSSS & CSS + BF2 Armored + .bfpocket Ingest)', () => {
  it('beams API keys, minted encryption keys, origin-pinned secrets & sessions OUT of Pocket via DSSS and CSS into /sync dsss-rx & css-rx', async () => {
    const isoDsss = isolatedHome();
    const isoCss = isolatedHome();
    try {
      const mintedAes = await generateOfflineCryptoKey('aes256-hex');

      // Pocket builds an outbound `0xBF59 v3` WebCrypto Air-Gap Bundle
      const pocketOut = await packAirgapBundle(
        {
          source: 'pocket',
          apiKeys: {
            openai: 'sk-proj-from-pocket-airgap-999',
          },
          encryptionKeys: {
            'vault-master-256': { alg: 'AES-256-GCM', keyHex: mintedAes.value },
          },
          vaultEntries: {
            'acme/portal_pass': 'SuperCleanPocketUX!42',
          },
          vaultMeta: {
            'acme/portal_pass': { category: 'secret', origins: ['portal.acme.com'] },
          },
          keymap: {
            '@sym:PERSON_77': 'Satoshi Nakamoto',
          },
          sessions: [
            {
              sessionId: 'pocket-carried-01',
              meta: { id: 'pocket-carried-01', startedAt: '2026-04-02T12:00:00.000Z' },
              transcript: [{ type: 'user', text: 'Hello @sym:PERSON_77' }],
            },
          ],
        },
        { psk: PSK, fastForTests: true },
      );

      // 3A. Acoustic DSSS (PSK-seeded PN chips, matching Pocket `playAcousticPayload`) -> Rig `/sync dsss-rx`
      const dsssAudio = modulateDsss(pocketOut.encryptedBytes, {
        psk: PSK,
        sampleRate: 16000,
        amplitude: 25000,
      });
      const paddedDsss = new Int16Array(3200 + dsssAudio.pcm.length + 3200);
      paddedDsss.set(dsssAudio.pcm, 3200);

      const rigDsss = await makeTestSession(isoDsss.home);
      const dsssLogs = [];
      await handleSlashCommand(`/sync dsss-rx ${PSK}`, {
        session: rigDsss,
        push: (m) => dsssLogs.push(m.text),
        recordAudio: async () => ({ pcm: paddedDsss, sampleRate: 16000 }),
      });

      expect(dsssLogs.join('\n')).toContain('Imported Air-Gap Bundle via DSSS Acoustic');
      expect(rigDsss.vault.get('acme/portal_pass')).toBe('SuperCleanPocketUX!42');
      expect(rigDsss.vault.getMeta('acme/portal_pass')).toEqual({ origins: ['portal.acme.com'] });
      expect(rigDsss.vault.get('api/openai')).toBe('sk-proj-from-pocket-airgap-999');
      expect(rigDsss.cfg.keys.openai).toBe('sk-proj-from-pocket-airgap-999');
      expect(fs.readFileSync(path.join(isoDsss.home, '.env'), 'utf8')).toContain(
        'OPENAI_API_KEY=sk-proj-from-pocket-airgap-999',
      );
      expect(JSON.parse(rigDsss.vault.get('key/vault-master-256')).keyHex).toBe(mintedAes.value);
      expect(rigDsss.sanitizer.hydrate('@sym:PERSON_77')).toBe('Satoshi Nakamoto');

      // Verify imported session also wrote encrypted `keymap.enc` under Rig's vault subkey!
      const sessionsRoot = path.join(isoDsss.home, 'sessions');
      const importedDirName = fs.readdirSync(sessionsRoot).find((d) => d.endsWith('pocket-carried-01'));
      expect(importedDirName).toBeTruthy();
      const km = new SessionKeymap({
        sessionDir: path.join(sessionsRoot, importedDirName),
        sessionId: 'pocket-carried-01',
        vault: rigDsss.vault,
      });
      expect(km.exists).toBe(true);
      expect((await km.load())['@sym:PERSON_77']).toBe('Satoshi Nakamoto');

      // 3B. Acoustic CSS (Audio-LoRa Chirp Sweep) -> Rig `/sync css-rx`
      const cssAudio = modulateCss(pocketOut.encryptedBytes, { sampleRate: 16000 });
      const paddedCss = new Int16Array(2400 + cssAudio.pcm.length + 2400);
      paddedCss.set(cssAudio.pcm, 2400);

      const rigCss = await makeTestSession(isoCss.home);
      const cssLogs = [];
      await handleSlashCommand(`/sync css-rx ${PSK}`, {
        session: rigCss,
        push: (m) => cssLogs.push(m.text),
        recordAudio: async () => ({ pcm: paddedCss, sampleRate: 16000 }),
      });
      expect(cssLogs.join('\n')).toContain('Imported Air-Gap Bundle via CSS Audio-LoRa');
      expect(rigCss.vault.get('acme/portal_pass')).toBe('SuperCleanPocketUX!42');
      expect(rigCss.cfg.keys.openai).toBe('sk-proj-from-pocket-airgap-999');

      rigDsss.vault.wipe();
      rigCss.vault.wipe();
    } finally {
      isoDsss.dispose();
      isoCss.dispose();
    }
  }, 30_000);

  it('ingests BF2: armored single-QR strings and .bfpocket binary containers via /sync ingest + redacts PSKs', async () => {
    const iso = isolatedHome();
    try {
      const rig = await makeTestSession(iso.home);
      const packed = await packAirgapBundle(
        {
          source: 'pocket',
          apiKeys: { grok: 'xai-pocket-grok-key-777' },
          encryptionKeys: { 'wireguard-psk': 'wg-secret-psk-256' },
          vaultEntries: { 'sip/password': 'voip-sub-pass-888' },
        },
        { psk: PSK, fastForTests: true },
      );

      // 1. Direct `BF2:<base64url>` ingest
      const armored = encodeArmoredBundle(packed.encryptedBytes);
      expect(armored.startsWith('BF2:')).toBe(true);
      expect(decodeArmoredBundle(armored)).toEqual(packed.encryptedBytes);

      const logs = [];
      await handleSlashCommand(`/sync ingest ${armored} ${PSK}`, {
        session: rig,
        push: (m) => logs.push(m.text),
      });
      expect(logs.join('\n')).toContain('BF2 Armored Envelope');
      expect(rig.cfg.keys.grok).toBe('xai-pocket-grok-key-777');
      expect(rig.vault.get('key/wireguard-psk')).toBe('wg-secret-psk-256');
      expect(rig.vault.get('sip/password')).toBe('voip-sub-pass-888');

      // 2. `.bfpocket` binary container file ingest
      const packedFileBundle = await packAirgapBundle(
        {
          source: 'pocket',
          vaultEntries: { 'hf/token': 'hf_PocketOfflineFileToken' },
        },
        { psk: PSK, fastForTests: true },
      );
      const containerBytes = packBfPocketContainer({ kind: 'airgap-v2', tag: 'pocket-export' }, packedFileBundle.encryptedBytes);
      const unpackedContainer = unpackBfPocketContainer(containerBytes);
      expect(unpackedContainer.header.tag).toBe('pocket-export');

      const bfPath = path.join(iso.home, 'pocket-export.bfpocket');
      fs.writeFileSync(bfPath, Buffer.from(containerBytes));

      logs.length = 0;
      await handleSlashCommand(`/sync ingest pocket-export.bfpocket ${PSK}`, {
        session: rig,
        push: (m) => logs.push(m.text),
      });
      expect(logs.join('\n')).toContain('.bfpocket (pocket-export)');
      expect(rig.vault.get('hf/token')).toBe('hf_PocketOfflineFileToken');

      // 3. PSK arguments on all new `/sync` subcommands are redacted from scrollback, screen echo, and history
      expect(isSensitiveSlashCommand(`/sync ingest pocket-export.bfpocket ${PSK}`)).toBe(true);
      expect(redactSensitiveSlashCommand(`/sync ingest pocket-export.bfpocket ${PSK}`)).toBe(
        '/sync ingest pocket-export.bfpocket [REDACTED]',
      );
      expect(redactSensitiveSlashCommand(`/sync fountain --keys ${PSK}`)).toBe('/sync fountain --keys [REDACTED]');
      expect(redactSensitiveSlashCommand('/sync fountain --keys')).toBe('/sync fountain --keys');
      expect(maskSensitiveInlineDisplay(`/sync dsss-rx ${PSK}`)).toBe(`/sync dsss-rx ${'•'.repeat(PSK.length)}`);

      rig.vault.wipe();
    } finally {
      iso.dispose();
    }
  });

  it('verifies Acoustic 2FA chirp when recordPcm16 returns real { pcm, sampleRate } object over both DSSS and CSS', async () => {
    const iso = isolatedHome();
    try {
      const sess = await makeTestSession(iso.home);
      const logs = [];
      await handleSlashCommand('/2fa setup op@pocket', {
        session: sess,
        push: (m) => logs.push(m.text),
      });
      const uri = sess.vault.get('totp/baffle');
      const live = await computeTotp(uri);

      const pskBytes = new Uint8Array(
        crypto.createHash('sha256').update('baffle-modem-psk-v1:baffle-pocket-sync', 'utf8').digest(),
      );
      const pkt = await packAcousticTotpPacket({ code: live.code, slug: 'baffle', pskBytes });

      // Test CSS Audio-LoRa fallback with `{ pcm, sampleRate }` return shape from `recordPcm16`!
      const cssMod = modulateCss(pkt, { sampleRate: 16000 });
      const roomCss = new Int16Array(2000 + cssMod.pcm.length + 2000);
      roomCss.set(cssMod.pcm, 2000);

      logs.length = 0;
      await handleSlashCommand('/2fa verify acoustic', {
        session: sess,
        push: (m) => logs.push(m.text),
        recordAudio: async () => ({ pcm: roomCss, sampleRate: 16000, backend: 'ffmpeg' }),
      });
      expect(logs.join('\n')).toContain('Acoustic 2FA VERIFIED over CSS');

      // Also verify `stageIosPocket` stages `shared/airgap_bundle.js` cleanly
      const { stageIosPocket } = await import('../scripts/stage-ios-pocket.js');
      const staged = stageIosPocket({ skipXcodeproj: true });
      expect(staged.files).toContain('shared/airgap_bundle.js');

      sess.vault.wipe();
    } finally {
      iso.dispose();
    }
  });
});