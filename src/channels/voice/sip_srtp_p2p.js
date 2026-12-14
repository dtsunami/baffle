/**
 * Pure-JS P2P Encrypted SRTP-Class Audio & `bf_ops` Data Channel (`sip_srtp_p2p.js`).
 *
 * Completes `baffle.md` §4.4 / §7 (`channels/voice/sip_srtp_p2p.js`) without any native `node-gyp`
 * or C++ WebRTC compilation:
 *   - Layers RFC 3550 / RFC 3711-style 12-byte media headers (`seq`, `timestamp`, `ssrc`, `codec`)
 *     + 64-packet sliding anti-replay window + jitter & packet-loss telemetry on top of
 *     `EncryptedP2pSession`'s mutual X25519 + HKDF + XChaCha20-Poly1305 UDP tunnel.
 *   - Supports 3 zero-native-build audio profiles over the direct P2P hole-punched link:
 *       1. `'pcm16-16k'`  — Studio wideband 16 kHz PCM16 (20ms = 320 samples)
 *       2. `'ulaw-8k'`    — Carrier-compatible 8 kHz G.711 u-law (20ms = 160 bytes)
 *       3. `'voicedrop'`  — Low-bitrate parametric `encodeVoiceDrop` (`dsp_wasm.js`, ~1.5 kbps)
 *   - Multiplexes authenticated `bf_ops` / chat JSON payloads on the same encrypted socket and
 *     tracks human 2-word ZRTP-style SAS verification (`"COBALT FALCON"`).
 */
import crypto from 'node:crypto';
import { EventEmitter } from 'node:events';
import { pcm16ToUlaw, ulawToPcm16, encodeVoiceDrop, decodeVoiceDrop } from '../modem/dsp_wasm.js';

export const P2P_CODEC_IDS = Object.freeze({
  PCM16_16K: 1,
  ULAW_8K: 2,
  VOICEDROP: 3,
});

const CODEC_BY_NAME = {
  'pcm16-16k': P2P_CODEC_IDS.PCM16_16K,
  'ulaw-8k': P2P_CODEC_IDS.ULAW_8K,
  voicedrop: P2P_CODEC_IDS.VOICEDROP,
};

/**
 * 64-packet sliding bitmask anti-replay window (RFC 3711 §3.3.2 / RFC 6479).
 */
export class ReplayWindow64 {
  constructor() {
    this.highestSeq = -1;
    this.bitmap = 0n;
  }

  checkAndAccept(seq) {
    if (!Number.isInteger(seq) || seq < 0) return false;
    if (this.highestSeq === -1) {
      this.highestSeq = seq;
      this.bitmap = 1n;
      return true;
    }
    const diff = seq - this.highestSeq;
    if (diff > 0) {
      if (diff >= 64) {
        this.bitmap = 1n;
      } else {
        this.bitmap = ((this.bitmap << BigInt(diff)) | 1n) & ((1n << 64n) - 1n);
      }
      this.highestSeq = seq;
      return true;
    }
    const age = -diff;
    if (age >= 64) return false; // Too old
    const bit = 1n << BigInt(age);
    if ((this.bitmap & bit) !== 0n) return false; // Replay!
    this.bitmap |= bit;
    return true;
  }
}

/**
 * Pack a 12-byte SRTP-style media frame header + encoded audio payload:
 *   `[0] version=1` `[1] codecId` `[2..5] uint32 seq` `[6..9] uint32 timestamp` `[10..11] uint16 sampleRate/100`
 */
export function packSrtpMediaFrame({ codecId, seq, timestamp, sampleRate, payload }) {
  const hdr = Buffer.alloc(12);
  hdr[0] = 1;
  hdr[1] = codecId & 0xff;
  hdr.writeUInt32BE(seq >>> 0, 2);
  hdr.writeUInt32BE(timestamp >>> 0, 6);
  hdr.writeUInt16BE(Math.round((sampleRate || 16000) / 100), 10);
  return Buffer.concat([hdr, Buffer.from(payload)]);
}

export function unpackSrtpMediaFrame(buf) {
  const b = Buffer.from(buf);
  if (b.length < 12 || b[0] !== 1) {
    throw new Error('Malformed SRTP P2P media frame');
  }
  return {
    codecId: b[1],
    seq: b.readUInt32BE(2),
    timestamp: b.readUInt32BE(6),
    sampleRate: b.readUInt16BE(10) * 100,
    payload: b.subarray(12),
  };
}

export class SrtpP2pVoiceChannel extends EventEmitter {
  /**
   * @param {{
   *   p2pSession: import('../modem/rendezvous.js').EncryptedP2pSession,
   *   codec?: 'pcm16-16k'|'ulaw-8k'|'voicedrop'
   * }} opts
   */
  constructor({ p2pSession, codec = 'pcm16-16k' }) {
    super();
    if (!p2pSession) throw new Error('SrtpP2pVoiceChannel requires an EncryptedP2pSession');
    this.p2p = p2pSession;
    this.codec = CODEC_BY_NAME[codec] ? codec : 'pcm16-16k';
    this.ssrc = crypto.randomInt(1, 0x7fffffff);
    this.txSeq = 0;
    this.txTimestamp = 0;
    this.rxReplay = new ReplayWindow64();
    this.sasVerified = false;
    this.stats = {
      txFrames: 0,
      rxFrames: 0,
      replaysDropped: 0,
      lostFrames: 0,
      jitterMs: 0,
      txControlMsgs: 0,
      rxControlMsgs: 0,
    };
    this.#lastRxSeq = -1;
    this.#lastTransitMs = null;

    this.#onMessage = (msg) => {
      if (msg && msg.__baffleSrtpMedia && typeof msg.b64 === 'string') {
        this.#handleMediaPacket(Buffer.from(msg.b64, 'base64'));
        return;
      }
      if (msg && msg.__baffleSasConfirm) {
        this.emit('peer-sas-verified', { sas: this.p2p.sas });
        return;
      }
      this.stats.rxControlMsgs++;
      this.emit('control', msg);
    };

    this.#onRawVoice = (pcm16) => {
      this.stats.rxFrames++;
      this.emit('audio-rx', { pcm: pcm16, sampleRate: 16000, codec: 'raw-pcm16' });
    };

    this.p2p.on('message', this.#onMessage);
    this.p2p.on('voice-pcm', this.#onRawVoice);
  }

  #lastRxSeq;
  #lastTransitMs;
  #onMessage;
  #onRawVoice;

  get sas() {
    return this.p2p.sas;
  }

  get peer() {
    return `${this.p2p.peerIp}:${this.p2p.peerPort}`;
  }

  async markSasVerified() {
    this.sasVerified = true;
    await this.p2p.sendJson({ __baffleSasConfirm: true, ts: Date.now() });
    this.emit('sas-verified', { sas: this.sas, peer: this.peer });
    return { sas: this.sas, verified: true };
  }

  /**
   * Encode & transmit `Int16Array` PCM audio in 20ms authenticated SRTP-AEAD frames.
   */
  async sendAudio(pcm16, { sampleRate = 16000, codec = this.codec } = {}) {
    const codecId = CODEC_BY_NAME[codec] || P2P_CODEC_IDS.PCM16_16K;

    if (codecId === P2P_CODEC_IDS.VOICEDROP) {
      const encoded = encodeVoiceDrop(pcm16);
      const seq = this.txSeq++;
      const frame = packSrtpMediaFrame({
        codecId,
        seq,
        timestamp: this.txTimestamp,
        sampleRate,
        payload: encoded,
      });
      this.txTimestamp = (this.txTimestamp + pcm16.length) >>> 0;
      this.stats.txFrames++;
      await this.p2p.sendJson({ __baffleSrtpMedia: 1, b64: frame.toString('base64') });
      return { frames: 1, codec: 'voicedrop', bytes: frame.length };
    }

    const frameSamples = Math.max(160, Math.round(sampleRate * 0.02));
    let sent = 0;
    for (let off = 0; off < pcm16.length; off += frameSamples) {
      const slice = pcm16.subarray(off, Math.min(off + frameSamples, pcm16.length));
      let payload;
      if (codecId === P2P_CODEC_IDS.ULAW_8K) {
        payload = pcm16ToUlaw(slice);
      } else {
        payload = Buffer.alloc(slice.length * 2);
        for (let i = 0; i < slice.length; i++) payload.writeInt16LE(slice[i], i * 2);
      }
      const seq = this.txSeq++;
      const frame = packSrtpMediaFrame({
        codecId,
        seq,
        timestamp: this.txTimestamp,
        sampleRate,
        payload,
      });
      this.txTimestamp = (this.txTimestamp + slice.length) >>> 0;
      this.stats.txFrames++;
      sent++;
      await this.p2p.sendJson({ __baffleSrtpMedia: 1, b64: frame.toString('base64') });
    }
    return { frames: sent, codec };
  }

  async sendControl(obj) {
    this.stats.txControlMsgs++;
    await this.p2p.sendJson(obj);
  }

  #handleMediaPacket(buf) {
    let parsed;
    try {
      parsed = unpackSrtpMediaFrame(buf);
    } catch {
      return;
    }

    if (!this.rxReplay.checkAndAccept(parsed.seq)) {
      this.stats.replaysDropped++;
      return;
    }

    if (this.#lastRxSeq >= 0 && parsed.seq > this.#lastRxSeq + 1) {
      this.stats.lostFrames += parsed.seq - this.#lastRxSeq - 1;
    }
    if (parsed.seq > this.#lastRxSeq) this.#lastRxSeq = parsed.seq;

    // RFC 3550 §6.4.1 interarrival jitter estimate
    const arrivalMs = performance.now();
    const pktMs = (parsed.timestamp / Math.max(8000, parsed.sampleRate)) * 1000;
    const transit = arrivalMs - pktMs;
    if (this.#lastTransitMs !== null) {
      const d = Math.abs(transit - this.#lastTransitMs);
      this.stats.jitterMs = +(this.stats.jitterMs + (d - this.stats.jitterMs) / 16).toFixed(2);
    }
    this.#lastTransitMs = transit;

    let pcm;
    if (parsed.codecId === P2P_CODEC_IDS.ULAW_8K) {
      pcm = ulawToPcm16(parsed.payload);
    } else if (parsed.codecId === P2P_CODEC_IDS.VOICEDROP) {
      pcm = decodeVoiceDrop(parsed.payload);
    } else {
      const n = Math.floor(parsed.payload.length / 2);
      pcm = new Int16Array(n);
      for (let i = 0; i < n; i++) pcm[i] = parsed.payload.readInt16LE(i * 2);
    }

    this.stats.rxFrames++;
    this.emit('audio-rx', {
      pcm,
      sampleRate: parsed.sampleRate,
      seq: parsed.seq,
      codecId: parsed.codecId,
    });
  }

  status() {
    return {
      connected: !this.p2p.closed,
      peer: this.peer,
      sas: this.sas,
      sasVerified: this.sasVerified,
      codec: this.codec,
      stats: { ...this.stats },
    };
  }

  close() {
    this.p2p.off('message', this.#onMessage);
    this.p2p.off('voice-pcm', this.#onRawVoice);
    this.p2p.close();
  }
}