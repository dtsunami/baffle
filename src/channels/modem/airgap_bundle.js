/**
 * Isomorphic Air-Gap Bundle & Keyring Codec (`src/channels/modem/airgap_bundle.js`).
 *
 * Pure ES module with ZERO Node-only dependencies — runs identically in:
 *   - Desktop / Raspberry Pi Node 22 (`baffle` TUI, CLI, Web GUI)
 *   - Offline iPhone Safari PWA & Native SwiftUI WKWebView (`/shared/airgap_bundle.js`)
 *
 * Encrypts & authenticates bi-directional air-gap transfers (INTO and OUT OF Baffle Pocket)
 * across all four physical transports:
 *   1. Spread-Spectrum Acoustic Audio (`DSSS` stealth hiss & `CSS` Audio-LoRa)
 *   2. Animated Luby-Transform Fountain-QR (`BF1:...` rateless optical droplets)
 *   3. Single-QR / Clipboard Armored Envelopes (`BF2:<base64url>`)
 *   4. Portable Offline `.bfpocket` Binary Files (`"BFPK"` container)
 *
 * First-class payload categories inside `BAFFLE_SYNC_V2`:
 *   - `sessions`       : Sentinel-redacted transcripts (`transcript`, `meta`, `@sym:*` `keymap`)
 *   - `vaultEntries`   : `@vault:<slug>` secrets + `vaultMeta` (bound browser `origins`, categories)
 *   - `apiKeys`        : Provider credentials (`anthropic`, `openai`, `gemini`, `openrouter`, `grok`, etc.)
 *   - `encryptionKeys` : Symmetric / asymmetric keys (`AES-256`, `X25519`, `P-256`, `PSK`, `Age`, etc.)
 *   - `keymap`         : Global/active session `@sym:* -> realValue` decoder ring
 *
 * Wire format (`0xBF, 0x59, 0x03`):
 *   [0xBF, 0x59, 0x03 (cipherByte=WebCrypto-PBKDF2-AES256GCM), flags (1B)]
 *   [salt (16B)] [iv (12B)] [AES-256-GCM ciphertext + 16B auth tag]
 *
 *   flags bitmask:
 *     0x01 = payload is RFC 1950 `deflate` compressed before encryption
 *     0x02 = fast KDF (2,000 PBKDF2 iterations for unit tests; 0 = 210,000 production iterations)
 */

export const AIRGAP_BUNDLE_MAGIC = 'BAFFLE_SYNC_V2';
export const AIRGAP_CIPHER_WEBCRYPTO = 0x03;
export const AIRGAP_FLAG_DEFLATE = 0x01;
export const AIRGAP_FLAG_FAST_KDF = 0x02;
export const AIRGAP_PBKDF2_ITERS = 210_000;
export const AIRGAP_PBKDF2_ITERS_FAST = 2_000;

export const PROVIDER_KEY_SLUGS = Object.freeze({
  anthropic: 'api/anthropic',
  openai: 'api/openai',
  gemini: 'api/gemini',
  openrouter: 'api/openrouter',
  grok: 'api/grok',
});

export const SLUG_TO_PROVIDER = Object.freeze(
  Object.fromEntries(Object.entries(PROVIDER_KEY_SLUGS).map(([prov, slug]) => [slug, prov])),
);

export const PROVIDER_LABELS = Object.freeze({
  anthropic: 'Anthropic',
  openai: 'OpenAI',
  gemini: 'Google Gemini',
  openrouter: 'OpenRouter',
  grok: 'xAI Grok',
  huggingface: 'HuggingFace',
  modal: 'Modal Labs',
});

function getSubtle() {
  const c = globalThis.crypto;
  if (!c?.subtle) {
    throw new Error('WebCrypto (crypto.subtle) unavailable — open Baffle Pocket over HTTPS');
  }
  return c;
}

export function bytesToBase64(u8) {
  const bytes = u8 instanceof Uint8Array ? u8 : new Uint8Array(u8);
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  let bin = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

export function base64ToBytes(b64) {
  const clean = String(b64 || '').trim();
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(clean, 'base64'));
  }
  const bin = atob(clean);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function bytesToBase64Url(u8) {
  return bytesToBase64(u8).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function base64UrlToBytes(str) {
  const norm = String(str || '').trim().replace(/-/g, '+').replace(/_/g, '/');
  const padded = norm + '='.repeat((4 - (norm.length % 4)) % 4);
  return base64ToBytes(padded);
}

export function bytesToHex(u8) {
  return Array.from(u8, (b) => b.toString(16).padStart(2, '0')).join('');
}

export function hexToBytes(hex) {
  const clean = String(hex || '').trim();
  if (clean.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(clean)) {
    throw new Error('Invalid hex string');
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

/**
 * Classify a `@vault:<slug>` entry into one of the four Pocket Vault categories:
 *   - `'totp'`   : RFC 6238 2FA seed (`totp/*`)
 *   - `'api'`    : Cloud / model provider API token (`api/*`, `hf/token`, `modal/*`, `voipms/api_*`)
 *   - `'enc'`    : Cryptographic / PSK / tunnel key (`key/*`, `enc/*`, `sync/psk`, `modem/psk*`, `ssh/*`, `age/*`)
 *   - `'secret'` : General password, credential, webhook, or custom secret
 */
export function classifyVaultSlug(slug, meta = null) {
  const s = String(slug || '').trim().replace(/^@vault:/, '').toLowerCase();
  if (s.startsWith('totp/')) return 'totp';
  if (meta?.category && ['api', 'enc', 'secret', 'totp'].includes(meta.category)) {
    return meta.category;
  }
  if (
    s.startsWith('api/') ||
    s === 'hf/token' ||
    s.startsWith('hf/') ||
    s.startsWith('modal/') ||
    s.startsWith('voipms/api_') ||
    s.endsWith('/api_key') ||
    s.endsWith('/apikey') ||
    s.endsWith('/token')
  ) {
    return 'api';
  }
  if (
    s.startsWith('key/') ||
    s.startsWith('keys/') ||
    s.startsWith('enc/') ||
    s.startsWith('crypto/') ||
    s === 'sync/psk' ||
    s.startsWith('modem/psk') ||
    s.startsWith('ssh/') ||
    s.startsWith('age/') ||
    s.startsWith('wireguard/') ||
    s.endsWith('_psk') ||
    s.endsWith('/psk')
  ) {
    return 'enc';
  }
  return 'secret';
}

/**
 * Check whether raw bytes represent a 62-byte `0xBF59` Acoustic Coupler Ticket (`direction` 1 or 2)
 * as opposed to an encrypted `0xBF59` Sync / Air-Gap Bundle.
 */
export function isCouplerTicketBytes(u8) {
  if (!(u8 instanceof Uint8Array) || u8.length !== 62) return false;
  return u8[0] === 0xbf && u8[1] === 0x59 && (u8[2] === 1 || u8[2] === 2);
}

/**
 * Check whether raw bytes represent a `0xBF59` Sync / Air-Gap Bundle (`cipherByte` 1, 2, or 3).
 */
export function isAirgapBundleBytes(u8) {
  if (!(u8 instanceof Uint8Array) || u8.length < 35) return false;
  if (u8[0] !== 0xbf || u8[1] !== 0x59) return false;
  if (u8[2] === AIRGAP_CIPHER_WEBCRYPTO) return u8.length >= 48;
  if (isCouplerTicketBytes(u8)) return false;
  return u8[2] === 1 || u8[2] === 2;
}

/**
 * Check whether raw bytes represent a `0xBF5A` Multi-Harness Fleet Coupler Archive.
 */
export function isFleetArchiveBytes(u8) {
  return u8 instanceof Uint8Array && u8.length >= 31 && u8[0] === 0xbf && u8[1] === 0x5a && u8[2] === 0x02;
}

async function compressDeflate(u8) {
  if (typeof CompressionStream === 'undefined') return null;
  try {
    const cs = new CompressionStream('deflate');
    const writer = cs.writable.getWriter();
    writer.write(u8);
    writer.close();
    const out = await new Response(cs.readable).arrayBuffer();
    return new Uint8Array(out);
  } catch {
    return null;
  }
}

async function decompressDeflate(u8) {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('DecompressionStream unavailable in this runtime');
  }
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  writer.write(u8);
  writer.close();
  const out = await new Response(ds.readable).arrayBuffer();
  return new Uint8Array(out);
}

async function deriveAirgapAesKey(psk, salt, iterations) {
  const c = getSubtle();
  if (psk instanceof Uint8Array && psk.length === 32) {
    return c.subtle.importKey('raw', psk, { name: 'AES-GCM' }, false, ['encrypt', 'decrypt']);
  }
  const rawPass = typeof psk === 'string' ? psk : new TextDecoder().decode(psk);
  if (!rawPass) throw new Error('Air-gap sync PSK / passphrase is required');
  const baseKey = await c.subtle.importKey(
    'raw',
    new TextEncoder().encode(rawPass),
    'PBKDF2',
    false,
    ['deriveKey'],
  );
  return c.subtle.deriveKey(
    { name: 'PBKDF2', salt, iterations, hash: 'SHA-256' },
    baseKey,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt'],
  );
}

/**
 * Summarize counts across all air-gap asset types in a decoded `BAFFLE_SYNC_V2` (or `V1`) envelope.
 */
export function summarizeAirgapEnvelope(env = {}) {
  const vaultEntries = env.vaultEntries && typeof env.vaultEntries === 'object' ? env.vaultEntries : {};
  const vaultMeta = env.vaultMeta && typeof env.vaultMeta === 'object' ? env.vaultMeta : {};
  const explicitApi = env.apiKeys && typeof env.apiKeys === 'object' ? Object.keys(env.apiKeys) : [];
  const explicitEnc =
    env.encryptionKeys && typeof env.encryptionKeys === 'object' ? Object.keys(env.encryptionKeys) : [];

  const apiSet = new Set(explicitApi.map((p) => PROVIDER_KEY_SLUGS[p.toLowerCase()] || `api/${p.toLowerCase()}`));
  const encSet = new Set(explicitEnc.map((k) => (k.startsWith('key/') ? k : `key/${k}`)));
  let secretCount = 0;
  let totpCount = 0;

  for (const slug of Object.keys(vaultEntries)) {
    const kind = classifyVaultSlug(slug, vaultMeta[slug]);
    if (kind === 'api') apiSet.add(slug);
    else if (kind === 'enc') encSet.add(slug);
    else if (kind === 'totp') totpCount++;
    else secretCount++;
  }

  const sessions = Array.isArray(env.sessions) && env.sessions.length > 0
    ? env.sessions
    : Array.isArray(env.transcript) && (env.transcript.length > 0 || env.sessionId)
      ? [{ sessionId: env.sessionId || 'session', meta: env.meta || {}, transcript: env.transcript }]
      : [];

  const turnCount = sessions.reduce(
    (acc, s) => acc + (Array.isArray(s.transcript) ? s.transcript.length : Number(s.turns || 0)),
    0,
  );
  const symbolCount = Object.keys(env.keymap || {}).length;

  return {
    source: env.source || 'rig',
    exportedAt: env.exportedAt || null,
    sessionCount: sessions.length,
    turnCount,
    symbolCount,
    apiKeyCount: apiSet.size,
    encKeyCount: encSet.size,
    secretCount,
    totpCount,
    totalVaultItems: apiSet.size + encSet.size + secretCount + totpCount,
  };
}

/**
 * Normalize, compress, and encrypt an Air-Gap Bundle into a WebCrypto `AES-256-GCM` `Uint8Array`
 * (`[0xBF, 0x59, 0x03, flags, salt(16B), iv(12B), ciphertext+tag]`).
 *
 * @param {{
 *   source?: 'rig'|'pocket',
 *   hostPlatform?: string,
 *   sessionId?: string,
 *   meta?: object,
 *   transcript?: any[],
 *   sessions?: Array<{sessionId: string, name?: string, harness?: string, meta?: object, transcript?: any[], keymap?: object}>,
 *   keymap?: Record<string, string>,
 *   vaultEntries?: Record<string, string>,
 *   vaultMeta?: Record<string, object>,
 *   apiKeys?: Record<string, string>,
 *   encryptionKeys?: Record<string, string|object>,
 * }} input
 * @param {{ psk: string|Uint8Array, fastForTests?: boolean, compress?: boolean }} opts
 */
export async function packAirgapBundle(input = {}, opts = {}) {
  const c = getSubtle();
  if (!opts?.psk) throw new Error('packAirgapBundle requires a sync PSK / passphrase');

  const vaultEntries = { ...(input.vaultEntries || {}) };
  const vaultMeta = { ...(input.vaultMeta || {}) };
  const apiKeys = {};
  const encryptionKeys = {};

  // Fold explicit `apiKeys` into both `envelope.apiKeys` and canonical `vaultEntries['api/<prov>']`
  for (const [provRaw, val] of Object.entries(input.apiKeys || {})) {
    if (!val) continue;
    const prov = String(provRaw).trim().toLowerCase();
    apiKeys[prov] = String(val);
    const slug = PROVIDER_KEY_SLUGS[prov] || `api/${prov.replace(/[^a-z0-9_.-]/g, '-')}`;
    if (!vaultEntries[slug]) vaultEntries[slug] = String(val);
    vaultMeta[slug] = { ...(vaultMeta[slug] || {}), category: 'api' };
  }

  // Extract any `api/*` entries already in `vaultEntries` into `apiKeys` for seamless host `.env` apply
  for (const [slug, val] of Object.entries(vaultEntries)) {
    const mappedProv = SLUG_TO_PROVIDER[slug];
    if (mappedProv && val && !apiKeys[mappedProv]) {
      apiKeys[mappedProv] = String(val);
    }
  }

  // Fold explicit `encryptionKeys` into both `envelope.encryptionKeys` and `vaultEntries['key/<name>']`
  for (const [nameRaw, val] of Object.entries(input.encryptionKeys || {})) {
    if (!val) continue;
    const cleanName = String(nameRaw)
      .trim()
      .replace(/^@vault:/, '')
      .replace(/^key\//, '');
    const serialized = typeof val === 'string' ? val : JSON.stringify(val);
    encryptionKeys[cleanName] = val;
    const slug = `key/${cleanName}`;
    if (!vaultEntries[slug]) vaultEntries[slug] = serialized;
    vaultMeta[slug] = {
      ...(vaultMeta[slug] || {}),
      category: 'enc',
      ...(typeof val === 'object' && val.alg ? { alg: val.alg } : {}),
    };
  }

  const sessions = Array.isArray(input.sessions) ? [...input.sessions] : [];
  if (sessions.length === 0 && (Array.isArray(input.transcript) && input.transcript.length > 0 || input.sessionId)) {
    sessions.push({
      sessionId: input.sessionId || input.meta?.id || 'ephemeral',
      name: input.meta?.name || '',
      harness: 'baffle',
      meta: input.meta || { id: input.sessionId || 'ephemeral' },
      transcript: input.transcript || [],
    });
  }
  const primary = sessions[0] || null;

  const envelope = {
    magic: AIRGAP_BUNDLE_MAGIC,
    v: 2,
    exportedAt: new Date().toISOString(),
    source: input.source || 'pocket',
    hostPlatform: input.hostPlatform || (typeof navigator !== 'undefined' ? 'ios-web' : 'node'),
    sessionId: input.sessionId || primary?.sessionId || null,
    meta: input.meta || primary?.meta || null,
    transcript: input.transcript || primary?.transcript || [],
    sessions,
    keymap: input.keymap || {},
    vaultEntries,
    ...(Object.keys(vaultMeta).length ? { vaultMeta } : {}),
    ...(Object.keys(apiKeys).length ? { apiKeys } : {}),
    ...(Object.keys(encryptionKeys).length ? { encryptionKeys } : {}),
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(envelope));
  let payloadToEncrypt = jsonBytes;
  let flags = 0;

  if (opts.compress !== false) {
    const deflated = await compressDeflate(jsonBytes);
    if (deflated && deflated.length < jsonBytes.length) {
      payloadToEncrypt = deflated;
      flags |= AIRGAP_FLAG_DEFLATE;
    }
  }
  if (opts.fastForTests) {
    flags |= AIRGAP_FLAG_FAST_KDF;
  }

  const salt = c.getRandomValues(new Uint8Array(16));
  const iv = c.getRandomValues(new Uint8Array(12));
  const iters = opts.fastForTests ? AIRGAP_PBKDF2_ITERS_FAST : AIRGAP_PBKDF2_ITERS;
  const aesKey = await deriveAirgapAesKey(opts.psk, salt, iters);
  const aad = new TextEncoder().encode(AIRGAP_BUNDLE_MAGIC);

  const ctBuf = await c.subtle.encrypt(
    { name: 'AES-GCM', iv, additionalData: aad },
    aesKey,
    payloadToEncrypt,
  );
  const ct = new Uint8Array(ctBuf);

  const out = new Uint8Array(4 + 16 + 12 + ct.length);
  out[0] = 0xbf;
  out[1] = 0x59;
  out[2] = AIRGAP_CIPHER_WEBCRYPTO;
  out[3] = flags;
  out.set(salt, 4);
  out.set(iv, 20);
  out.set(ct, 32);

  const summary = summarizeAirgapEnvelope(envelope);
  return {
    encryptedBytes: out,
    plainByteLen: jsonBytes.length,
    summary: {
      ...summary,
      sessionId: envelope.sessionId,
      turns: summary.turnCount,
      symbols: summary.symbolCount,
      vaultKeys: Object.keys(vaultEntries).length,
      encryptedBytes: out.length,
    },
  };
}

/**
 * Decrypt and verify a `0xBF, 0x59, 0x03` WebCrypto Air-Gap Bundle.
 *
 * @param {Uint8Array} rawBytes
 * @param {{ psk: string|Uint8Array }} opts
 */
export async function unpackAirgapBundle(rawBytes, opts = {}) {
  const buf = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  if (buf.length < 48 || buf[0] !== 0xbf || buf[1] !== 0x59 || buf[2] !== AIRGAP_CIPHER_WEBCRYPTO) {
    throw new Error('Invalid 0xBF59 v3 Air-Gap Bundle header');
  }
  if (!opts?.psk) throw new Error('Sync PSK / passphrase required to decrypt Air-Gap Bundle');

  const c = getSubtle();
  const flags = buf[3];
  const salt = buf.subarray(4, 20);
  const iv = buf.subarray(20, 32);
  const ct = buf.subarray(32);

  const iters = (flags & AIRGAP_FLAG_FAST_KDF) !== 0 ? AIRGAP_PBKDF2_ITERS_FAST : AIRGAP_PBKDF2_ITERS;
  const aesKey = await deriveAirgapAesKey(opts.psk, salt, iters);
  const aad = new TextEncoder().encode(AIRGAP_BUNDLE_MAGIC);

  let decrypted;
  try {
    const ptBuf = await c.subtle.decrypt({ name: 'AES-GCM', iv, additionalData: aad }, aesKey, ct);
    decrypted = new Uint8Array(ptBuf);
  } catch {
    throw new Error('Air-Gap Bundle decryption failed (wrong PSK / passphrase or tampered payload)');
  }

  const jsonBytes = (flags & AIRGAP_FLAG_DEFLATE) !== 0 ? await decompressDeflate(decrypted) : decrypted;
  const envelope = JSON.parse(new TextDecoder().decode(jsonBytes));
  if (envelope.magic !== AIRGAP_BUNDLE_MAGIC && envelope.magic !== 'BAFFLE_SYNC_V1') {
    throw new Error('Decrypted Air-Gap Bundle magic mismatch');
  }

  return {
    envelope,
    summary: summarizeAirgapEnvelope(envelope),
  };
}

/**
 * Encode encrypted air-gap bundle bytes into a copy-pasteable / single-QR `BF2:<base64url>` string.
 */
export function encodeArmoredBundle(encryptedBytes) {
  return `BF2:${bytesToBase64Url(encryptedBytes)}`;
}

/**
 * Decode a `BF2:<base64url>` armored string into raw encrypted `Uint8Array` bytes (or `null` if not `BF2:`).
 */
export function decodeArmoredBundle(text) {
  const s = String(text || '').trim();
  if (!s.startsWith('BF2:')) return null;
  const body = s.slice(4).trim();
  if (!body) throw new Error('Empty BF2 armored bundle');
  return base64UrlToBytes(body);
}

/**
 * Pack a binary `.bfpocket` container (`"BFPK"` 4B magic + u32 BE JSON header length + JSON header + payloadBytes).
 * Supports both:
 *   - `kind: 'airgap-v2'` (`0xBF59 v3` PSK-encrypted secrets/API keys/encryption keys/sessions)
 *   - `kind: 'coupler-fleet'` (`0xBF5A` one-time-key encrypted multi-harness fleet archive)
 */
export function packBfPocketContainer(headerObj, payloadBytes) {
  const bytes = payloadBytes instanceof Uint8Array ? payloadBytes : new Uint8Array(payloadBytes);
  const hdrBytes = new TextEncoder().encode(
    JSON.stringify({
      v: 2,
      exportedAt: new Date().toISOString(),
      ...headerObj,
    }),
  );
  const out = new Uint8Array(8 + hdrBytes.length + bytes.length);
  out.set([0x42, 0x46, 0x50, 0x4b], 0); // "BFPK"
  out[4] = (hdrBytes.length >>> 24) & 0xff;
  out[5] = (hdrBytes.length >>> 16) & 0xff;
  out[6] = (hdrBytes.length >>> 8) & 0xff;
  out[7] = hdrBytes.length & 0xff;
  out.set(hdrBytes, 8);
  out.set(bytes, 8 + hdrBytes.length);
  return out;
}

/**
 * Unpack a `.bfpocket` binary container into `{ header, payloadBytes }`.
 */
export function unpackBfPocketContainer(fileBytes) {
  const buf = fileBytes instanceof Uint8Array ? fileBytes : new Uint8Array(fileBytes);
  if (buf.length < 16 || buf[0] !== 0x42 || buf[1] !== 0x46 || buf[2] !== 0x50 || buf[3] !== 0x4b) {
    throw new Error('Not a valid .bfpocket bundle file (missing BFPK magic)');
  }
  const hdrLen = ((buf[4] << 24) >>> 0) + (buf[5] << 16) + (buf[6] << 8) + buf[7];
  if (hdrLen <= 0 || 8 + hdrLen > buf.length) {
    throw new Error('Corrupted .bfpocket header length');
  }
  const header = JSON.parse(new TextDecoder().decode(buf.subarray(8, 8 + hdrLen)));
  const payloadBytes = buf.slice(8 + hdrLen);
  return { header, payloadBytes };
}

/**
 * Mint fresh high-entropy cryptographic key material offline in hardware CSPRNG / WebCrypto.
 *
 * @param {'aes256-hex'|'key256-b64'|'psk-hex'|'p256-keypair'} preset
 * @returns {Promise<{ alg: string, value: string, publicKey?: string, labelHint: string }>}
 */
export async function generateOfflineCryptoKey(preset = 'aes256-hex') {
  const c = getSubtle();
  if (preset === 'p256-keypair') {
    const kp = await c.subtle.generateKey({ name: 'ECDH', namedCurve: 'P-256' }, true, ['deriveBits']);
    const pubSpki = new Uint8Array(await c.subtle.exportKey('spki', kp.publicKey));
    const privPkcs8 = new Uint8Array(await c.subtle.exportKey('pkcs8', kp.privateKey));
    const pubB64 = bytesToBase64(pubSpki);
    const privB64 = bytesToBase64(privPkcs8);
    return {
      alg: 'ECDH-P256',
      value: JSON.stringify({ alg: 'ECDH-P256', publicKeySpkiB64: pubB64, privateKeyPkcs8B64: privB64 }),
      publicKey: pubB64,
      labelHint: 'p256-identity',
    };
  }
  const raw = c.getRandomValues(new Uint8Array(32));
  if (preset === 'key256-b64') {
    return {
      alg: '256-bit-Base64',
      value: bytesToBase64Url(raw),
      labelHint: 'master-256b64',
    };
  }
  if (preset === 'psk-hex') {
    const pskBytes = c.getRandomValues(new Uint8Array(16));
    const hex = bytesToHex(pskBytes);
    return {
      alg: 'Acoustic-PSK-128',
      value: `${hex.slice(0, 8)}-${hex.slice(8, 16)}-${hex.slice(16, 24)}-${hex.slice(24, 32)}`,
      labelHint: 'acoustic-psk',
    };
  }
  return {
    alg: 'AES-256-GCM',
    value: bytesToHex(raw),
    labelHint: 'aes256-key',
  };
}