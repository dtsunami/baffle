/**
 * Sovereign Zero-Dep TOTP / HOTP (RFC 6238 / RFC 4226), `otpauth://` URI Parser,
 * Acoustic 2FA Packet (`0xBF2F`) & SMS Verification-Code Extractor (`src/baffle/totp.js`).
 *
 * Isomorphic Pure ES Module:
 *   Uses `globalThis.crypto.subtle` + `globalThis.crypto.getRandomValues` ONLY (zero `node:crypto`
 *   import) so the EXACT same file runs in Node 22+ (Windows / macOS / Raspberry Pi) AND inside
 *   the offline iPhone "Baffle Pocket" Safari PWA (`/shared/totp.js`) with Airplane Mode ON!
 *
 * Anti-Friction Design:
 *   1. Standard RFC 6238 TOTP (`SHA-1`, `SHA-256`, `SHA-512`, 6–8 digits, 30s/60s period) +
 *      `nextCode` lookahead so an operator is never burned by a code expiring in the last 5 seconds.
 *   2. Constant-time `verifyTotp` with `window = 1` clock-drift tolerance AND `lastAcceptedStep`
 *      replay rejection (prevents re-using a captured 6-digit code in the same 30s window).
 *   3. Compact 24-byte `0xBF2F` HMAC-authenticated Acoustic 2FA frame so Baffle Pocket on iPhone
 *      can beam a 2FA code across room air via DSSS/CSS spread-spectrum audio (zero 6-digit typing).
 *   4. High-precision SMS OTP extractor (`extractSmsVerificationCodes`) for SIM-swap-proof `voip.ms`
 *      DID text messages.
 */

const BASE32_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567';
const ACOUSTIC_2FA_MAGIC_HI = 0xbf;
const ACOUSTIC_2FA_MAGIC_LO = 0x2f;

function getWebCrypto() {
  const c = globalThis.crypto;
  if (!c || !c.subtle) {
    throw new Error('WebCrypto (crypto.subtle) is required for TOTP');
  }
  return c;
}

/**
 * Encode a `Uint8Array` into RFC 4648 Base32 (unpadded uppercase, standard for `otpauth://`).
 * @param {Uint8Array} bytes
 * @returns {string}
 */
export function encodeBase32(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let bits = 0;
  let value = 0;
  let out = '';
  for (let i = 0; i < u8.length; i++) {
    value = (value << 8) | u8[i];
    bits += 8;
    while (bits >= 5) {
      out += BASE32_ALPHABET[(value >>> (bits - 5)) & 31];
      bits -= 5;
    }
  }
  if (bits > 0) {
    out += BASE32_ALPHABET[(value << (5 - bits)) & 31];
  }
  return out;
}

/**
 * Decode an RFC 4648 Base32 secret string (tolerates spaces, hyphens, lowercase, and `=` padding).
 * @param {string} input
 * @returns {Uint8Array}
 */
export function decodeBase32(input) {
  const clean = String(input || '')
    .toUpperCase()
    .replace(/[\s\-=]+/g, '');
  if (!clean) {
    throw new Error('Empty Base32 TOTP secret');
  }
  let bits = 0;
  let value = 0;
  const out = [];
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    const idx = BASE32_ALPHABET.indexOf(ch);
    if (idx === -1) {
      throw new Error(`Invalid Base32 character "${ch}" at position ${i}`);
    }
    value = (value << 5) | idx;
    bits += 5;
    if (bits >= 8) {
      out.push((value >>> (bits - 8)) & 0xff);
      bits -= 8;
    }
  }
  return new Uint8Array(out);
}

/**
 * Generate a cryptographically random TOTP seed (default 160-bit / 20 bytes per RFC 6238).
 * @param {number} [byteLength=20]
 * @returns {{ bytes: Uint8Array, base32: string }}
 */
export function generateTotpSecret(byteLength = 20) {
  const c = getWebCrypto();
  const bytes = new Uint8Array(Math.max(10, Math.min(64, byteLength)));
  c.getRandomValues(bytes);
  return { bytes, base32: encodeBase32(bytes) };
}

function normalizeHashName(algo) {
  const up = String(algo || 'SHA1').toUpperCase().replace(/[^A-Z0-9]/g, '');
  if (up === 'SHA256') return { webCrypto: 'SHA-256', uri: 'SHA256' };
  if (up === 'SHA512') return { webCrypto: 'SHA-512', uri: 'SHA512' };
  return { webCrypto: 'SHA-1', uri: 'SHA1' };
}

/**
 * Build a standard `otpauth://totp/...` URI compatible with Baffle Pocket, iOS Passwords,
 * Raivo, Ente Auth, Aegis, and Google Authenticator.
 */
export function buildOtpAuthUri({
  secret,
  account = 'operator',
  issuer = 'Baffle',
  digits = 6,
  period = 30,
  algorithm = 'SHA1',
}) {
  const secretB32 =
    secret instanceof Uint8Array
      ? encodeBase32(secret)
      : encodeBase32(decodeBase32(String(secret || '')));
  const cleanIssuer = String(issuer || 'Baffle').trim() || 'Baffle';
  const cleanAccount = String(account || 'operator').trim() || 'operator';
  const normAlg = normalizeHashName(algorithm).uri;
  const d = digits === 8 ? 8 : 6;
  const p = Math.max(10, Math.min(120, Math.trunc(Number(period) || 30)));

  const label = `${encodeURIComponent(cleanIssuer)}:${encodeURIComponent(cleanAccount)}`;
  const qs = new URLSearchParams({
    secret: secretB32,
    issuer: cleanIssuer,
    algorithm: normAlg,
    digits: String(d),
    period: String(p),
  });
  return `otpauth://totp/${label}?${qs.toString()}`;
}

/**
 * Parse either a full `otpauth://totp/...` URI OR a raw Base32 secret into a normalized profile.
 */
export function parseOtpAuthUri(uriOrSecret, fallbackLabel = 'account') {
  const raw = String(uriOrSecret || '').trim();
  if (!raw) throw new Error('Missing otpauth:// URI or Base32 secret');

  if (!/^otpauth:\/\//i.test(raw)) {
    const bytes = decodeBase32(raw);
    const slug = sanitizeTotpSlug(fallbackLabel);
    return {
      type: 'totp',
      issuer: '',
      account: fallbackLabel,
      label: fallbackLabel,
      slug,
      secret: encodeBase32(bytes),
      digits: 6,
      period: 30,
      algorithm: 'SHA1',
    };
  }

  let parsed;
  try {
    parsed = new URL(raw);
  } catch {
    throw new Error('Malformed otpauth:// URI');
  }
  const hostType = (parsed.hostname || parsed.host || '').toLowerCase();
  // Safari vs Node URL parsing for custom scheme `otpauth://totp/Label`:
  let pathPart = parsed.pathname || '';
  let otpType = hostType;
  if (!otpType && pathPart.startsWith('//')) {
    const stripped = pathPart.replace(/^\/+/, '');
    const slashIdx = stripped.indexOf('/');
    otpType = (slashIdx >= 0 ? stripped.slice(0, slashIdx) : stripped).toLowerCase();
    pathPart = slashIdx >= 0 ? stripped.slice(slashIdx + 1) : '';
  } else {
    pathPart = pathPart.replace(/^\/+/, '');
  }
  if (otpType && otpType !== 'totp' && otpType !== 'hotp') {
    throw new Error(`Unsupported otpauth type "${otpType}"`);
  }

  const secretParam = parsed.searchParams.get('secret') || '';
  const secretBytes = decodeBase32(secretParam);
  const decodedLabel = decodeURIComponent(pathPart || fallbackLabel).trim();
  let issuer = (parsed.searchParams.get('issuer') || '').trim();
  let account = decodedLabel;
  if (decodedLabel.includes(':')) {
    const [lhs, ...rhs] = decodedLabel.split(':');
    if (!issuer) issuer = lhs.trim();
    account = rhs.join(':').trim() || lhs.trim();
  }
  const digitsRaw = Number(parsed.searchParams.get('digits') || 6);
  const digits = digitsRaw === 8 ? 8 : 6;
  const period = Math.max(10, Math.min(120, Math.trunc(Number(parsed.searchParams.get('period') || 30))));
  const algorithm = normalizeHashName(parsed.searchParams.get('algorithm') || 'SHA1').uri;
  const displayLabel = issuer && account && issuer !== account ? `${issuer} (${account})` : issuer || account || fallbackLabel;
  const slug = sanitizeTotpSlug(issuer && account ? `${issuer}-${account}` : displayLabel);

  return {
    type: otpType || 'totp',
    issuer,
    account,
    label: displayLabel,
    slug,
    secret: encodeBase32(secretBytes),
    digits,
    period,
    algorithm,
  };
}

export function sanitizeTotpSlug(label) {
  return (
    String(label || 'account')
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 48) || 'account'
  );
}

/**
 * Serialize a TOTP profile into a compact `@vault:totp/<slug>` value (canonical `otpauth://` URI
 * so both Baffle CLI and Baffle Pocket iPhone PWA preserve issuer, digits, period & hash algorithm).
 */
export function serializeVaultTotpEntry(profileOrSecret, fallbackLabel = 'account') {
  const p = typeof profileOrSecret === 'string'
    ? parseOtpAuthUri(profileOrSecret, fallbackLabel)
    : profileOrSecret;
  return buildOtpAuthUri({
    secret: p.secret,
    issuer: p.issuer || 'Baffle',
    account: p.account || fallbackLabel,
    digits: p.digits || 6,
    period: p.period || 30,
    algorithm: p.algorithm || 'SHA1',
  });
}

/**
 * RFC 4226 HOTP dynamic truncation over WebCrypto HMAC.
 */
export async function computeHotp(
  secretBytesOrBase32,
  counter,
  { digits = 6, algorithm = 'SHA1' } = {},
) {
  const c = getWebCrypto();
  const keyBytes =
    secretBytesOrBase32 instanceof Uint8Array
      ? secretBytesOrBase32
      : decodeBase32(String(secretBytesOrBase32 || ''));
  const normAlg = normalizeHashName(algorithm);

  const counterBuf = new Uint8Array(8);
  let ctr = BigInt(counter);
  for (let i = 7; i >= 0; i--) {
    counterBuf[i] = Number(ctr & 0xffn);
    ctr >>= 8n;
  }

  const cryptoKey = await c.subtle.importKey(
    'raw',
    keyBytes,
    { name: 'HMAC', hash: { name: normAlg.webCrypto } },
    false,
    ['sign'],
  );
  const mac = new Uint8Array(await c.subtle.sign('HMAC', cryptoKey, counterBuf));
  const offset = mac[mac.length - 1] & 0x0f;
  const binCode =
    ((mac[offset] & 0x7f) << 24) |
    ((mac[offset + 1] & 0xff) << 16) |
    ((mac[offset + 2] & 0xff) << 8) |
    (mac[offset + 3] & 0xff);

  const d = digits === 8 ? 8 : 6;
  const mod = d === 8 ? 100_000_000 : 1_000_000;
  return String(binCode % mod).padStart(d, '0');
}

/**
 * Compute RFC 6238 TOTP code + next-window lookahead code & countdown metadata.
 */
export async function computeTotp(
  secretOrUri,
  { nowMs = Date.now(), digits, period, algorithm, includeNext = true } = {},
) {
  let secretBytes;
  let effDigits = digits || 6;
  let effPeriod = period || 30;
  let effAlg = algorithm || 'SHA1';

  if (secretOrUri instanceof Uint8Array) {
    secretBytes = secretOrUri;
  } else {
    const s = String(secretOrUri || '').trim();
    if (/^otpauth:\/\//i.test(s)) {
      const parsed = parseOtpAuthUri(s);
      secretBytes = decodeBase32(parsed.secret);
      effDigits = digits || parsed.digits;
      effPeriod = period || parsed.period;
      effAlg = algorithm || parsed.algorithm;
    } else {
      secretBytes = decodeBase32(s);
    }
  }

  const nowSec = Math.floor(nowMs / 1000);
  const step = Math.floor(nowSec / effPeriod);
  const elapsedInStep = (nowMs / 1000) - step * effPeriod;
  const remainingSec = Math.max(1, effPeriod - (nowSec % effPeriod));
  const progress = Math.min(1, Math.max(0, 1 - elapsedInStep / effPeriod));

  const code = await computeHotp(secretBytes, step, { digits: effDigits, algorithm: effAlg });
  const nextCode = includeNext
    ? await computeHotp(secretBytes, step + 1, { digits: effDigits, algorithm: effAlg })
    : null;

  return {
    code,
    nextCode,
    step,
    period: effPeriod,
    digits: effDigits,
    algorithm: normalizeHashName(effAlg).uri,
    remainingSec,
    progress,
  };
}

function constantTimeStringEqual(a, b) {
  const sa = String(a || '');
  const sb = String(b || '');
  if (sa.length !== sb.length) return false;
  let diff = 0;
  for (let i = 0; i < sa.length; i++) {
    diff |= sa.charCodeAt(i) ^ sb.charCodeAt(i);
  }
  return diff === 0;
}

/**
 * Verify a candidate 6- or 8-digit TOTP code with `±window` step tolerance and anti-replay check.
 */
export async function verifyTotp(
  secretOrUri,
  candidateCode,
  { nowMs = Date.now(), window = 1, digits, period, algorithm, lastAcceptedStep = null } = {},
) {
  const cleanCode = String(candidateCode || '').replace(/[\s\-]+/g, '');
  if (!/^\d{6,8}$/.test(cleanCode)) {
    return { ok: false, reason: 'invalid_format' };
  }

  let secretBytes;
  let effDigits = digits || 6;
  let effPeriod = period || 30;
  let effAlg = algorithm || 'SHA1';

  if (secretOrUri instanceof Uint8Array) {
    secretBytes = secretOrUri;
  } else {
    const s = String(secretOrUri || '').trim();
    if (/^otpauth:\/\//i.test(s)) {
      const parsed = parseOtpAuthUri(s);
      secretBytes = decodeBase32(parsed.secret);
      effDigits = digits || parsed.digits;
      effPeriod = period || parsed.period;
      effAlg = algorithm || parsed.algorithm;
    } else {
      secretBytes = decodeBase32(s);
    }
  }

  const baseStep = Math.floor(Math.floor(nowMs / 1000) / effPeriod);
  const w = Math.max(0, Math.min(3, Math.trunc(Number(window) ?? 1)));

  // Check offset 0 first, then -1, +1, ...
  const offsets = [0];
  for (let d = 1; d <= w; d++) offsets.push(-d, d);

  for (const off of offsets) {
    const step = baseStep + off;
    const expected = await computeHotp(secretBytes, step, {
      digits: effDigits,
      algorithm: effAlg,
    });
    if (constantTimeStringEqual(cleanCode, expected)) {
      if (typeof lastAcceptedStep === 'number' && step <= lastAcceptedStep) {
        return { ok: false, reason: 'replayed_step', step };
      }
      return { ok: true, step, offset: off };
    }
  }

  return { ok: false, reason: 'mismatch' };
}

/**
 * Pack a compact **24-byte Acoustic 2FA Chirp Packet (`0xBF2F`)** for 1-tap iPhone -> Rig beaming:
 *   [Magic:    0xBF, 0x2F (2 B)]
 *   [Flags:    uint8      (1 B)  bit0 = 8-digit code]
 *   [CodeU32:  uint32 BE  (4 B)  numeric 6- or 8-digit OTP]
 *   [EpochSec: uint32 BE  (4 B)  unix seconds (replay & freshness window)]
 *   [SlugHash: 5 B               truncated SHA-256 of target account slug]
 *   [HMAC-64:  8 B               HMAC-SHA256 truncated to 64 bits under shared Acoustic PSK]
 */
export async function packAcousticTotpPacket({
  code,
  slug = 'baffle',
  nowMs = Date.now(),
  pskBytes,
}) {
  const c = getWebCrypto();
  const clean = String(code || '').replace(/\D+/g, '');
  if (clean.length !== 6 && clean.length !== 8) {
    throw new Error('Acoustic 2FA packet requires a 6- or 8-digit numeric code');
  }
  if (!(pskBytes instanceof Uint8Array) || pskBytes.length < 16) {
    throw new Error('Acoustic 2FA packet requires >=16-byte PSK key');
  }

  const out = new Uint8Array(24);
  const dv = new DataView(out.buffer);
  out[0] = ACOUSTIC_2FA_MAGIC_HI;
  out[1] = ACOUSTIC_2FA_MAGIC_LO;
  out[2] = clean.length === 8 ? 1 : 0;
  dv.setUint32(3, Number(clean) >>> 0, false);
  dv.setUint32(7, Math.floor(nowMs / 1000) >>> 0, false);

  const slugDigest = new Uint8Array(
    await c.subtle.digest('SHA-256', new TextEncoder().encode(sanitizeTotpSlug(slug))),
  );
  out.set(slugDigest.subarray(0, 5), 11);

  const hmacKey = await c.subtle.importKey(
    'raw',
    pskBytes,
    { name: 'HMAC', hash: { name: 'SHA-256' } },
    false,
    ['sign'],
  );
  const sig = new Uint8Array(await c.subtle.sign('HMAC', hmacKey, out.subarray(0, 16)));
  out.set(sig.subarray(0, 8), 16);
  return out;
}

/**
 * Verify HMAC + timestamp freshness and unpack a 24-byte `0xBF2F` Acoustic 2FA Chirp Packet.
 */
export async function unpackAcousticTotpPacket(
  rawBytes,
  { pskBytes, nowMs = Date.now(), maxSkewSec = 90 } = {},
) {
  const c = getWebCrypto();
  const u8 = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  if (u8.length !== 24 || u8[0] !== ACOUSTIC_2FA_MAGIC_HI || u8[1] !== ACOUSTIC_2FA_MAGIC_LO) {
    throw new Error('Invalid 0xBF2F Acoustic 2FA packet');
  }
  if (!(pskBytes instanceof Uint8Array) || pskBytes.length < 16) {
    throw new Error('unpackAcousticTotpPacket requires >=16-byte PSK key');
  }

  const hmacKey = await c.subtle.importKey(
    'raw',
    pskBytes,
    { name: 'HMAC', hash: { name: 'SHA-256' } },
    false,
    ['sign'],
  );
  const expected = new Uint8Array(await c.subtle.sign('HMAC', hmacKey, u8.subarray(0, 16)));
  let diff = 0;
  for (let i = 0; i < 8; i++) diff |= expected[i] ^ u8[16 + i];
  if (diff !== 0) {
    throw new Error('Acoustic 2FA HMAC failed (wrong Acoustic PSK)');
  }

  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const digits = (u8[2] & 1) === 1 ? 8 : 6;
  const codeNum = dv.getUint32(3, false);
  const epochSec = dv.getUint32(7, false);
  const nowSec = Math.floor(nowMs / 1000);
  if (Math.abs(nowSec - epochSec) > maxSkewSec) {
    throw new Error(`Acoustic 2FA packet expired (skew ${Math.abs(nowSec - epochSec)}s > ${maxSkewSec}s)`);
  }

  const slugTagHex = Array.from(u8.subarray(11, 16), (b) => b.toString(16).padStart(2, '0')).join('');
  return {
    code: String(codeNum).padStart(digits, '0'),
    digits,
    epochSec,
    slugTagHex,
  };
}

const OTP_CONTEXT_RE =
  /\b(code|otp|2fa|mfa|verify|verification|passcode|pin|security|confirm|confirmation|authentication|login|sign[\s-]?in|one[\s-]?time)\b/i;

/**
 * Extract 2FA / OTP verification codes from inbound SMS text messages (`voip.ms` DID SMS catcher).
 *
 * Handles:
 *   - `G-482910 is your Google verification code.` -> `482910`
 *   - `Your GitHub authentication code is 819-204.` -> `819204`
 *   - `[Signal] Verification code: 391827` -> `391827`
 *   - `492817` (standalone 4–8 digit short-code SMS) -> `492817`
 *   - Rejects years (`2025`, `2026`), dollar amounts (`$1500`), and 10-digit phone numbers!
 */
export function extractSmsVerificationCodes(messageText) {
  const text = String(messageText || '').trim();
  if (!text) return { primaryCode: null, codes: [], hasOtpContext: false, senderHint: '' };

  // Extract optional `[Brand]` or `Brand:` prefix hint
  let senderHint = '';
  const bracketBrand = /^\[([A-Za-z0-9 ._-]{2,24})\]/.exec(text);
  const colonBrand = /^([A-Za-z0-9][A-Za-z0-9 ._&-]{1,20}):\s/.exec(text);
  if (bracketBrand) senderHint = bracketBrand[1].trim();
  else if (colonBrand && !/^(code|otp|your|info|alert)$/i.test(colonBrand[1].trim())) {
    senderHint = colonBrand[1].trim();
  }

  // Standalone numeric text message (`482910` or `482-910`)
  const bareMatch = /^(?:[A-Z]{1,3}-)?(\d{3}[\s-]?\d{3,4}|\d{4,8})$/.exec(text);
  if (bareMatch) {
    const clean = bareMatch[1].replace(/[\s-]+/g, '');
    return {
      primaryCode: clean,
      codes: [clean],
      hasOtpContext: true,
      senderHint,
    };
  }

  const hasOtpContext = OTP_CONTEXT_RE.test(text);
  const candidates = [];

  // 1. Prefixed codes like `G-482910` or `B-193842`
  for (const m of text.matchAll(/\b[A-Z]{1,3}-(\d{5,8})\b/g)) {
    candidates.push({ code: m[1], score: 100, index: m.index || 0 });
  }

  // 2. Hyphenated 6-digit codes (`819-204`) when OTP context is present
  if (hasOtpContext) {
    for (const m of text.matchAll(/(?<![\d+-])(\d{3}-\d{3})(?![\d-])/g)) {
      candidates.push({ code: m[1].replace('-', ''), score: 90, index: m.index || 0 });
    }
  }

  // 3. Plain 4–8 digit tokens (allow sentence-ending period `604918.`, reject decimals `12.3456` / `$1500` / phones)
  for (const m of text.matchAll(/(?<!\d\.|[$€£+/\d-])\b(\d{4,8})\b(?!\.\d|[/\d%-])/g)) {
    const tok = m[1];
    const idx = m.index || 0;
    const before = text.slice(Math.max(0, idx - 28), idx).toLowerCase();
    const after = text.slice(idx + tok.length, idx + tok.length + 20).toLowerCase();

    // Filter obvious non-OTP numbers (years, durations like "15 minutes", ports/addresses)
    if (tok.length === 4 && /^20[2-3]\d$/.test(tok) && !/code\s*(?:is|:)\s*$/.test(before)) {
      continue;
    }
    if (/^\s*(?:min|mins|minute|minutes|sec|seconds|hr|hours|days)\b/.test(after)) {
      continue;
    }
    if (!hasOtpContext && tok.length < 6) {
      continue;
    }

    let score = tok.length >= 6 ? 75 : 55;
    if (/(?:code|otp|pin|passcode|is|:)\s*$/.test(before)) score += 25;
    if (/^\s*(?:is your|to verify|for\b)/.test(after)) score += 20;
    candidates.push({ code: tok, score, index: idx });
  }

  candidates.sort((a, b) => b.score - a.score || a.index - b.index);
  const seen = new Set();
  const codes = [];
  for (const c of candidates) {
    if (!seen.has(c.code)) {
      seen.add(c.code);
      codes.push(c.code);
    }
  }

  return {
    primaryCode: codes[0] || null,
    codes,
    hasOtpContext,
    senderHint,
  };
}

export function formatTotpCodeDisplay(code) {
  const s = String(code || '');
  if (s.length === 6) return `${s.slice(0, 3)} ${s.slice(3)}`;
  if (s.length === 8) return `${s.slice(0, 4)} ${s.slice(4)}`;
  return s;
}