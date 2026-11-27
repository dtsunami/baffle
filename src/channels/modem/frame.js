/**
 * `BaffleModemFrame v1` (`0xBF01`) — Pre-Shared Key XChaCha20-Poly1305 + Deflate + RS(255,223) FEC
 * + Anti-Replay Sliding Window (`baffle.md` §4.3).
 *
 * Wire layout (before RS(255,223) outer FEC):
 *   [Magic+Ver: 0xBF, 0x01 (2 B)]
 *   [KeySlot:   uint8      (1 B)]
 *   [CipherId:  uint8      (1 B)  1 = XChaCha20-Poly1305 (24B nonce), 2 = AES-256-GCM (12B nonce)]
 *   [Nonce:     24 or 12 B      ]
 *   [Ciphertext + 16B Poly1305/GCM Auth Tag]
 *
 * Plaintext inside Ciphertext (Deflate-compressed):
 *   [payload_type: uint8 (1=TEXT, 2=JSON, 3=CODEC2_VOICE, 4=CMD)]
 *   [timestamp_s:  uint32 BE (epoch seconds)]
 *   [seq:          uint32 BE (monotonic sequence)]
 *   [body:         bytes]
 */
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { aeadEncrypt, aeadDecrypt } from '../../vault/secretbox.js';
import { rsEncode, rsDecode } from './rs_fec.js';

export const MAGIC_HI = 0xbf;
export const MAGIC_LO = 0x01;

export const PAYLOAD_TYPES = {
  TEXT: 1,
  JSON: 2,
  CODEC2_VOICE: 3,
  CMD: 4,
};

const PAYLOAD_NAMES = Object.fromEntries(
  Object.entries(PAYLOAD_TYPES).map(([k, v]) => [v, k]),
);

/** Derive a 32-byte symmetric PSK from either a 64-char hex key, 32-byte Buffer, or passphrase string. */
export function normalizePsk(psk) {
  if (Buffer.isBuffer(psk) && psk.length === 32) return Buffer.from(psk);
  const s = String(psk || '').trim();
  if (!s) throw new Error('Modem PSK must not be empty');
  if (/^[0-9a-fA-F]{64}$/.test(s)) return Buffer.from(s, 'hex');
  return crypto.createHash('sha256').update(`baffle-modem-psk-v1:${s}`).digest();
}

/**
 * Sliding anti-replay tracker per `keySlot`. Rejects duplicate `(timestamp_s, seq)` tuples
 * or frames outside `maxSkewSec` (default ±300s).
 */
export class ReplayWindow {
  constructor({ maxSkewSec = 300, maxSeen = 512 } = {}) {
    this.maxSkewSec = maxSkewSec;
    this.maxSeen = maxSeen;
    this.seen = new Set();
  }

  checkAndRecord({ keySlot, timestampSec, seq, nowSec = Math.floor(Date.now() / 1000) }) {
    if (Math.abs(nowSec - timestampSec) > this.maxSkewSec) {
      throw new Error(
        `Modem frame rejected by replay window: timestamp skew ${Math.abs(nowSec - timestampSec)}s > ${this.maxSkewSec}s`,
      );
    }
    const id = `${keySlot}:${timestampSec}:${seq}`;
    if (this.seen.has(id)) {
      throw new Error(`Modem frame rejected: duplicate replay seq=${seq} ts=${timestampSec}`);
    }
    this.seen.add(id);
    if (this.seen.size > this.maxSeen) {
      const oldest = this.seen.values().next().value;
      this.seen.delete(oldest);
    }
  }
}

/**
 * Pack, compress, AEAD-authenticate (`XChaCha20-Poly1305`), and Reed-Solomon `(255,223)` encode
 * a `BaffleModemFrame v1`.
 *
 * @param {{
 *   payload: Buffer|Uint8Array|string|object,
 *   type?: 'TEXT'|'JSON'|'CODEC2_VOICE'|'CMD'|number,
 *   psk: string|Buffer,
 *   keySlot?: number,
 *   seq?: number,
 *   timestampSec?: number
 * }} opts
 * @returns {Promise<Buffer>} RS-protected wire frame bytes
 */
export async function packModemFrame(opts) {
  const key = normalizePsk(opts.psk);
  const keySlot = (opts.keySlot ?? 0) & 0xff;
  const seq = (opts.seq ?? crypto.randomInt(1, 0x7fffffff)) >>> 0;
  const timestampSec = (opts.timestampSec ?? Math.floor(Date.now() / 1000)) >>> 0;

  let typeCode;
  let bodyBuf;
  if (typeof opts.type === 'number') {
    typeCode = opts.type;
  } else if (opts.type && PAYLOAD_TYPES[opts.type]) {
    typeCode = PAYLOAD_TYPES[opts.type];
  } else if (Buffer.isBuffer(opts.payload) || opts.payload instanceof Uint8Array) {
    typeCode = PAYLOAD_TYPES.CODEC2_VOICE;
  } else if (typeof opts.payload === 'object' && opts.payload !== null) {
    typeCode = PAYLOAD_TYPES.JSON;
  } else {
    typeCode = PAYLOAD_TYPES.TEXT;
  }

  if (Buffer.isBuffer(opts.payload) || opts.payload instanceof Uint8Array) {
    bodyBuf = Buffer.from(opts.payload);
  } else if (typeof opts.payload === 'string') {
    bodyBuf = Buffer.from(opts.payload, 'utf8');
  } else {
    bodyBuf = Buffer.from(JSON.stringify(opts.payload), 'utf8');
  }

  if (bodyBuf.length > 2048) {
    throw new Error(`Modem frame body (${bodyBuf.length} B) exceeds 2048-byte burst limit`);
  }

  const inner = Buffer.alloc(1 + 4 + 4 + bodyBuf.length);
  inner.writeUInt8(typeCode, 0);
  inner.writeUInt32BE(timestampSec, 1);
  inner.writeUInt32BE(seq, 5);
  bodyBuf.copy(inner, 9);

  const compressed = zlib.deflateRawSync(inner, { level: 9 });
  const aad = Buffer.from([MAGIC_HI, MAGIC_LO, keySlot]);

  try {
    const box = await aeadEncrypt(compressed, key, aad);
    const cipherId = box.cipher === 'xchacha20-poly1305' ? 1 : 2;
    const nonceBuf = Buffer.from(box.nonce, 'base64');
    const ctBuf = Buffer.from(box.ciphertext, 'base64');

    const header = Buffer.from([MAGIC_HI, MAGIC_LO, keySlot, cipherId]);
    const rawFrame = Buffer.concat([header, nonceBuf, ctBuf]);
    return rsEncode(rawFrame);
  } finally {
    key.fill(0);
  }
}

/**
 * Reed-Solomon decode, verify `0xBF01` magic + AEAD authentication tag, check optional
 * `ReplayWindow`, and inflate payload.
 *
 * @param {Buffer|Uint8Array} encodedBytes
 * @param {{
 *   psk: string|Buffer|((keySlot: number) => string|Buffer),
 *   replayWindow?: ReplayWindow|null,
 *   nowSec?: number
 * }} opts
 */
export async function unpackModemFrame(encodedBytes, opts) {
  const { data: rawFrame, corrected } = rsDecode(encodedBytes);
  if (rawFrame.length < 4 + 12 + 16) {
    throw new Error('Modem frame too short');
  }
  if (rawFrame[0] !== MAGIC_HI || rawFrame[1] !== MAGIC_LO) {
    throw new Error(
      `Invalid BaffleModemFrame magic: 0x${rawFrame.subarray(0, 2).toString('hex')} (expected 0xbf01)`,
    );
  }
  const keySlot = rawFrame[2];
  const cipherId = rawFrame[3];
  const cipher = cipherId === 1 ? 'xchacha20-poly1305' : cipherId === 2 ? 'aes-256-gcm' : null;
  if (!cipher) throw new Error(`Unknown modem frame cipherId=${cipherId}`);

  const nonceLen = cipherId === 1 ? 24 : 12;
  if (rawFrame.length < 4 + nonceLen + 16) {
    throw new Error('Truncated modem frame ciphertext');
  }

  const nonceBuf = rawFrame.subarray(4, 4 + nonceLen);
  const ctBuf = rawFrame.subarray(4 + nonceLen);
  const aad = Buffer.from([MAGIC_HI, MAGIC_LO, keySlot]);

  const rawKey = typeof opts.psk === 'function' ? opts.psk(keySlot) : opts.psk;
  const key = normalizePsk(rawKey);

  let compressed;
  try {
    compressed = await aeadDecrypt(
      {
        cipher,
        nonce: nonceBuf.toString('base64'),
        ciphertext: ctBuf.toString('base64'),
      },
      key,
      aad,
    );
  } finally {
    key.fill(0);
  }

  const inner = zlib.inflateRawSync(compressed);
  if (inner.length < 9) throw new Error('Truncated inner modem envelope');

  const typeCode = inner.readUInt8(0);
  const timestampSec = inner.readUInt32BE(1);
  const seq = inner.readUInt32BE(5);
  const body = inner.subarray(9);

  if (opts.replayWindow) {
    opts.replayWindow.checkAndRecord({
      keySlot,
      timestampSec,
      seq,
      ...(opts.nowSec != null ? { nowSec: opts.nowSec } : {}),
    });
  }

  const typeName = PAYLOAD_NAMES[typeCode] || 'UNKNOWN';
  let parsed = body;
  if (typeCode === PAYLOAD_TYPES.TEXT) {
    parsed = body.toString('utf8');
  } else if (typeCode === PAYLOAD_TYPES.JSON || typeCode === PAYLOAD_TYPES.CMD) {
    parsed = JSON.parse(body.toString('utf8'));
  }

  return {
    keySlot,
    cipher,
    type: typeName,
    typeCode,
    timestampSec,
    seq,
    rsCorrectedBytes: corrected,
    body,
    payload: parsed,
  };
}