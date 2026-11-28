/**
 * Cross-System Session & Keyring Courier (`src/channels/modem/acoustic_sync.js`).
 *
 * Implements the three sync transports between desktop/Pi `baffle` REPLs and the offline
 * iPhone "Baffle Pocket" PWA (`baffle.md` §4.5):
 *
 *   1. `fountain` — Animated TUI Luby-Transform Fountain-QR (`BF1:...` droplets rendered with
 *      Unicode `▀▄█` half-blocks right inside your terminal, even over SSH!):
 *      - Compresses (`deflateRaw`) + encrypts (`XChaCha20-Poly1305` / `AES-256-GCM`) a portable
 *        bundle containing sentinel-redacted `transcript.jsonl`, `meta.json`, encrypted
 *        `keymap.enc`, and selected `@vault:*` keys.
 *      - Any `~K + 2` QR frames scanned by the iPhone camera reconstructs the full archive!
 *
 *   2. `dsss` / `css` — PSK-Seeded Spread-Spectrum Acoustic Beam (`< 0 dB` stealth hiss or
 *      LoRa-style Chirp Spread Spectrum):
 *      - Beams compact keyring / `keymap.enc` unlock bundles (`< 2 KB`) directly across the
 *        room between iPhone speaker/mic and PC/Mac/Pi mic/speaker with ZERO network contact!
 *
 *   3. `coupler` — Two-Stage "1-Second Acoustic Key + Ephemeral LAN Pull" (`0xBF59` ticket):
 *      - Chirps a 1-time random 256-bit symmetric session-bundle key + ephemeral LAN URL over
 *        spread-spectrum audio (or single QR); iPhone pulls the bulk ciphertext in `< 100 ms`
 *        using a key that NEVER crossed Wi-Fi/LAN!
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { aeadEncrypt, aeadDecrypt, deriveKey } from '../../vault/secretbox.js';
import { FountainEncoder, FountainDecoder, encodeQrMatrix, renderQrUnicodeHalfBlocks } from './fountain_qr.js';
import { modulateDsss, demodulateDsss, modulateCss, demodulateCss } from './dsss_chirp.js';
import { modulateFrame, demodulateFrame } from './dsp_wasm.js';
import { normalizePsk } from './frame.js';

export const SYNC_BUNDLE_MAGIC = 'BAFFLE_SYNC_V1';
export const COUPLER_TICKET_MAGIC_HI = 0xbf;
export const COUPLER_TICKET_MAGIC_LO = 0x59;

/**
 * Pack a compact **62-byte binary Acoustic Coupler Ticket (`0xBF59`)** that chirps across
 * room air in **~2.2 seconds** via PSK-seeded DSSS (`modulateDsss`) or Audio-LoRa CSS (`modulateCss`)!
 *
 * Wire layout (`62 bytes` total -> `512 bits` -> `~3.8s` at 125 bps DSSS or CSS!):
 *   [Magic:      0xBF, 0x59 (2 B)]
 *   [Direction:  uint8      (1 B)  1 = host->phone (`pickup`), 2 = phone->host (`dropoff`)]
 *   [Port:       uint16 BE  (2 B)  ephemeral LAN HTTP coupler port]
 *   [IPv4:       4 B              host LAN / WireGuard IPv4]
 *   [DropId:     8 B              64-bit random one-time drop token -> hex `16 chars`]
 *   [OneTimeKey: 32 B             256-bit random AES-256-GCM archive key — NEVER crosses Wi-Fi/LAN!]
 *   [SessionCnt: uint16 BE  (2 B)  number of bundled sessions]
 *   [HMAC-88:    11 B             HMAC-SHA256 truncated to 88 bits under shared Acoustic PSK]
 *
 * Security property:
 *   - LAN / Wi-Fi only ever sees opaque AES-256-GCM ciphertext (`0xBF5A`) on a burn-on-first-read URL.
 *   - The 256-bit decryption key (`oneTimeKey`) travels **strictly over room audio** (spread-spectrum
 *     DSSS PN chips seeded by your PSK) and is stored in your iPhone's Pocket RAM/Vault while you
 *     walk to the other machine and press **Acoustic Sync**!
 */
export function packCouplerTicket({ direction = 1, ip = '127.0.0.1', port, dropIdHex, oneTimeKey, sessionCount = 0, psk }) {
  const keyBuf = Buffer.from(oneTimeKey);
  if (keyBuf.length !== 32) throw new Error('Coupler ticket requires 32-byte oneTimeKey');
  const dropBuf = Buffer.from(String(dropIdHex || ''), 'hex');
  if (dropBuf.length !== 8) throw new Error('Coupler ticket requires 16-hex-char (8-byte) dropIdHex');
  const octets = String(ip).split('.').map((n) => Number(n) & 0xff);
  if (octets.length !== 4) throw new Error(`Invalid IPv4 "${ip}" for compact coupler ticket`);

  const out = Buffer.alloc(62);
  out[0] = COUPLER_TICKET_MAGIC_HI;
  out[1] = COUPLER_TICKET_MAGIC_LO;
  out[2] = direction & 0xff;
  out.writeUInt16BE(port & 0xffff, 3);
  out[5] = octets[0];
  out[6] = octets[1];
  out[7] = octets[2];
  out[8] = octets[3];
  dropBuf.copy(out, 9);
  keyBuf.copy(out, 17);
  out.writeUInt16BE(Math.min(65535, sessionCount) & 0xffff, 49);

  const pskKey = normalizePsk(psk);
  const mac = crypto.createHmac('sha256', pskKey).update(out.subarray(0, 51)).digest();
  pskKey.fill(0);
  mac.copy(out, 51, 0, 11);
  return new Uint8Array(out);
}

/**
 * Verify HMAC under `psk` and unpack a `62-byte` `0xBF59` Acoustic Coupler Ticket.
 */
export function unpackCouplerTicket(rawBytes, { psk }) {
  const buf = Buffer.from(rawBytes);
  if (buf.length !== 62 || buf[0] !== COUPLER_TICKET_MAGIC_HI || buf[1] !== COUPLER_TICKET_MAGIC_LO) {
    throw new Error('Invalid 0xBF59 Acoustic Coupler Ticket');
  }
  const pskKey = normalizePsk(psk);
  const expected = crypto.createHmac('sha256', pskKey).update(buf.subarray(0, 51)).digest().subarray(0, 11);
  pskKey.fill(0);
  if (!crypto.timingSafeEqual(expected, buf.subarray(51, 62))) {
    throw new Error('Coupler Ticket HMAC failed (wrong Acoustic PSK)');
  }
  const direction = buf[2];
  const port = buf.readUInt16BE(3);
  const ip = `${buf[5]}.${buf[6]}.${buf[7]}.${buf[8]}`;
  const dropIdHex = buf.subarray(9, 17).toString('hex');
  const oneTimeKey = Buffer.from(buf.subarray(17, 49));
  const sessionCount = buf.readUInt16BE(49);
  return {
    direction,
    ip,
    port,
    dropIdHex,
    url: `http://${ip}:${port}/api/coupler/${dropIdHex}`,
    oneTimeKey,
    sessionCount,
  };
}

/**
 * Package a session directory (and optional unlocked `@sym:*` keymap / `@vault:*` entries)
 * into a compressed, AEAD-encrypted binary `Uint8Array` ready for Fountain-QR or Acoustic beam.
 *
 * @param {{
 *   sessionDir?: string|null,
 *   sessionId?: string,
 *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
 *   vault?: import('../../vault/secretbox.js').Vault|null,
 *   includeVaultSlugs?: string[],
 *   psk: string|Buffer,
 *   compactOnly?: boolean
 * }} opts
 * @returns {Promise<{encryptedBytes: Uint8Array, plainByteLen: number, summary: object}>}
 */
export async function exportSyncBundle(opts) {
  if (!opts?.psk) throw new Error('exportSyncBundle requires a sync PSK / passphrase');

  const meta =
    opts.sessionDir && fs.existsSync(path.join(opts.sessionDir, 'meta.json'))
      ? JSON.parse(fs.readFileSync(path.join(opts.sessionDir, 'meta.json'), 'utf8'))
      : { id: opts.sessionId || 'live', startedAt: new Date().toISOString() };

  let transcriptLines = [];
  if (!opts.compactOnly && opts.sessionDir) {
    const tf = path.join(opts.sessionDir, 'transcript.jsonl');
    if (fs.existsSync(tf)) {
      const allLines = fs.readFileSync(tf, 'utf8').split('\n').filter(Boolean);
      const maxTurns = opts.maxTranscriptTurns || 0;
      const selected = maxTurns > 0 ? allLines.slice(-maxTurns) : allLines;
      transcriptLines = selected.map((l) => JSON.parse(l));
    }
  }

  const keymap = opts.sanitizer ? opts.sanitizer.exportMap() : {};
  const vaultEntries = {};
  if (opts.vault?.unlocked && Array.isArray(opts.includeVaultSlugs)) {
    for (const slug of opts.includeVaultSlugs) {
      if (opts.vault.has(slug)) {
        vaultEntries[slug] = opts.vault.get(slug);
      }
    }
  }

  const envelope = {
    magic: SYNC_BUNDLE_MAGIC,
    exportedAt: new Date().toISOString(),
    hostPlatform: process.platform,
    sessionId: meta.id || opts.sessionId || 'ephemeral',
    meta,
    keymap,
    vaultEntries,
    transcript: transcriptLines,
  };

  const jsonBuf = Buffer.from(JSON.stringify(envelope), 'utf8');
  const compressed = zlib.deflateRawSync(jsonBuf, { level: 9 });

  const salt = crypto.randomBytes(16);
  const key = Buffer.isBuffer(opts.psk) && opts.psk.length === 32
    ? Buffer.from(opts.psk)
    : (await deriveKey(String(opts.psk), salt, { fastForTests: Boolean(opts.fastForTests) })).key;

  try {
    const box = await aeadEncrypt(compressed, key, SYNC_BUNDLE_MAGIC);
    const cipherByte = box.cipher === 'xchacha20-poly1305' ? 1 : 2;
    const nonceBuf = Buffer.from(box.nonce, 'base64');
    const ctBuf = Buffer.from(box.ciphertext, 'base64');

    // Binary wire format: [0xBF, 0x59, cipherByte, salt(16B), nonce(24|12B), ciphertext+tag]
    const out = Buffer.concat([
      Buffer.from([0xbf, 0x59, cipherByte]),
      salt,
      nonceBuf,
      ctBuf,
    ]);

    return {
      encryptedBytes: new Uint8Array(out),
      plainByteLen: jsonBuf.length,
      summary: {
        sessionId: envelope.sessionId,
        turns: transcriptLines.length,
        symbols: Object.keys(keymap).length,
        vaultKeys: Object.keys(vaultEntries).length,
        encryptedBytes: out.length,
      },
    };
  } finally {
    key.fill(0);
  }
}

/**
 * Decrypt and restore a sync bundle produced by `exportSyncBundle` (or beamed from iPhone Pocket!).
 */
export async function importSyncBundle(encryptedBytes, { psk, homeDir = null, vault = null, sanitizer = null, fastForTests = false } = {}) {
  const buf = Buffer.from(encryptedBytes);
  if (buf.length < 3 + 16 + 12 + 16 || buf[0] !== 0xbf || buf[1] !== 0x59) {
    throw new Error('Invalid 0xBF59 Baffle Sync Bundle header');
  }
  const cipherByte = buf[2];
  const cipher = cipherByte === 1 ? 'xchacha20-poly1305' : cipherByte === 2 ? 'aes-256-gcm' : null;
  if (!cipher) throw new Error(`Unknown sync cipher id ${cipherByte}`);
  const nonceLen = cipherByte === 1 ? 24 : 12;

  const salt = buf.subarray(3, 19);
  const nonce = buf.subarray(19, 19 + nonceLen);
  const ct = buf.subarray(19 + nonceLen);

  const key = Buffer.isBuffer(psk) && psk.length === 32
    ? Buffer.from(psk)
    : (await deriveKey(String(psk), salt, { fastForTests })).key;

  let compressed;
  try {
    compressed = await aeadDecrypt(
      {
        cipher,
        nonce: nonce.toString('base64'),
        ciphertext: ct.toString('base64'),
      },
      key,
      SYNC_BUNDLE_MAGIC,
    );
  } finally {
    key.fill(0);
  }

  const jsonStr = zlib.inflateRawSync(compressed).toString('utf8');
  const envelope = JSON.parse(jsonStr);
  if (envelope.magic !== SYNC_BUNDLE_MAGIC) {
    throw new Error('Decrypted sync bundle magic mismatch');
  }

  // Hydrate live sanitizer if provided
  if (sanitizer && envelope.keymap) {
    sanitizer.loadMap(envelope.keymap);
  }

  // Import vault entries if vault is unlocked
  let importedVaultCount = 0;
  if (vault?.unlocked && envelope.vaultEntries) {
    for (const [slug, val] of Object.entries(envelope.vaultEntries)) {
      await vault.set(slug, val);
      importedVaultCount++;
    }
  }

  // Optionally write session directory to `~/.baffle/sessions/` for `baffle --resume <id>`
  let savedDir = null;
  if (homeDir && envelope.sessionId) {
    const stamp = (envelope.meta?.startedAt || new Date().toISOString()).replace(/[:.]/g, '-');
    savedDir = path.join(homeDir, 'sessions', `${stamp}-${envelope.sessionId}`);
    fs.mkdirSync(savedDir, { recursive: true });
    fs.writeFileSync(path.join(savedDir, 'meta.json'), JSON.stringify(envelope.meta, null, 2) + '\n');
    if (Array.isArray(envelope.transcript) && envelope.transcript.length > 0) {
      const lines = envelope.transcript.map((e) => JSON.stringify(e)).join('\n') + '\n';
      fs.writeFileSync(path.join(savedDir, 'transcript.jsonl'), lines);
    }
  }

  return {
    envelope,
    importedSymbols: Object.keys(envelope.keymap || {}).length,
    importedVaultCount,
    savedDir,
  };
}

/**
 * Create a TUI Fountain-QR frame generator for an encrypted sync bundle.
 */
export function createFountainQrStream(encryptedBytes, { sliceBytes = 54, invertForDarkTerminal = false } = {}) {
  const encoder = new FountainEncoder(encryptedBytes, { sliceBytes });
  return {
    K: encoder.K,
    totalBytes: encoder.totalBytes,
    tag: encoder.tag,
    nextFrame() {
      const droplet = encoder.nextDroplet();
      const qr = encodeQrMatrix(droplet);
      const ascii = renderQrUnicodeHalfBlocks(qr, { quiet: 4, invertForDarkTerminal });
      return {
        seq: encoder.seq - 1,
        K: encoder.K,
        droplet,
        qrSize: qr.size,
        ascii,
      };
    },
  };
}

/**
 * Modulate an encrypted sync bundle onto audio (`dsss`, `css`, or `acoustic-fsk`).
 */
export function encodeAcousticSyncAudio(encryptedBytes, { mode = 'dsss', psk, sampleRate = 16000 } = {}) {
  if (mode === 'dsss') {
    return modulateDsss(encryptedBytes, { psk: normalizePsk(psk), sampleRate });
  }
  if (mode === 'css') {
    return modulateCss(encryptedBytes, { sampleRate });
  }
  if (mode === 'acoustic-fsk') {
    return modulateFrame(Buffer.from(encryptedBytes), { profile: 'acoustic-fsk', sampleRate });
  }
  throw new Error(`Unsupported acoustic sync mode "${mode}" (expected dsss | css | acoustic-fsk)`);
}

export function decodeAcousticSyncAudio(pcm, { mode = 'dsss', psk, sampleRate = 16000 } = {}) {
  if (mode === 'dsss') {
    return demodulateDsss(pcm, { psk: normalizePsk(psk), sampleRate }).payload;
  }
  if (mode === 'css') {
    return demodulateCss(pcm, { sampleRate }).payload;
  }
  if (mode === 'acoustic-fsk') {
    return new Uint8Array(demodulateFrame(pcm, { profile: 'acoustic-fsk', sampleRate }));
  }
  throw new Error(`Unsupported acoustic sync mode "${mode}"`);
}

export { FountainDecoder };