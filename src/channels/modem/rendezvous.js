/**
 * "Speakerphone-to-SRTP" Cellular Call Acoustic Rendezvous & P2P Encrypted Voice/Data Tunnel
 * (`src/channels/modem/rendezvous.js` — `baffle.md` §4.4).
 *
 * Flow:
 *   1. Two operators are on a standard cellular phone call on speakerphone.
 *   2. Both `baffle` instances discover their external UDP `IP:Port` via RFC 5389 STUN
 *      (`stun.cloudflare.com:3478` / `stun.l.google.com:19302`) and open an ephemeral UDP socket.
 *   3. `packRendezvousTicket` packs a compact **64-byte binary ticket** (`0xBF52` + Ephemeral
 *      X25519 PubKey + External IPv4:Port + HMAC-SHA256-96 under shared PSK) + RS(255,223) FEC
 *      and modulates it with **Voiced-Formant FSK** (`modulateVoicedFormantFsk`) — synthesized
 *      from 2 vowel formant harmonics (`F1 + F2` on a `125 Hz` glottal pitch pulse) so iPhone
 *      neural "Voice Isolation" AND cellular AMR-WB/EVS CELP vocoders pass it cleanly as speech!
 *   4. Once both peers exchange tickets (~3.5s each way, half-duplex), they compute X25519 ECDH
 *      + HKDF session keys, verify a 2-word ZRTP-style Short Authentication String (`SAS`),
 *      UDP hole-punch directly P2P, and stream XChaCha20-Poly1305 encrypted `bf_ops` + voice!
 */

import dgram from 'node:dgram';
import crypto from 'node:crypto';
import { EventEmitter } from 'node:events';
import { generateX25519Keypair, aeadEncrypt, aeadDecrypt } from '../../vault/secretbox.js';
import { rsEncode, rsDecode } from './rs_fec.js';
import { crc16Ccitt, normalizePsk } from './frame_helpers.js';

export const RENDEZVOUS_MAGIC_HI = 0xbf;
export const RENDEZVOUS_MAGIC_LO = 0x52;

const SAS_ADJ = [
  'AMBER', 'ARCTIC', 'BASALT', 'BRONZE', 'CARBON', 'CEDAR', 'COBALT', 'COPPER',
  'CORAL', 'CRIMSON', 'GRANITE', 'INDIGO', 'IRON', 'JADE', 'ONYX', 'QUARTZ',
];
const SAS_NOUN = [
  'ANCHOR', 'BADGER', 'BEACON', 'CONDOR', 'FALCON', 'FORGE', 'HARBOR', 'KESTREL',
  'LANTERN', 'LYNX', 'MERLIN', 'OSPREY', 'OTTER', 'RAVEN', 'SIGNAL', 'VECTOR',
];

/**
 * Derive a 2-word human-verifiable Short Authentication String (SAS) from both ephemeral
 * X25519 public keys (sorted canonically so Alice and Bob see the exact same 2 words!).
 */
export function computeSasWords(pubKeyA, pubKeyB) {
  const a = Buffer.from(pubKeyA);
  const b = Buffer.from(pubKeyB);
  const ordered = Buffer.compare(a, b) <= 0 ? Buffer.concat([a, b]) : Buffer.concat([b, a]);
  const digest = crypto.createHash('sha256').update('baffle-sas-v1:').update(ordered).digest();
  return `${SAS_ADJ[digest[0] & 0x0f]} ${SAS_NOUN[digest[1] & 0x0f]}`;
}

/**
 * RFC 5389 STUN Binding Request to discover public external UDP `ip` & `port` on `sock`.
 */
export function discoverStunEndpoint(
  sock,
  { stunHost = 'stun.cloudflare.com', stunPort = 3478, timeoutMs = 2000 } = {},
) {
  return new Promise((resolve) => {
    const txId = crypto.randomBytes(12);
    const req = Buffer.alloc(20);
    req.writeUInt16BE(0x0001, 0); // Binding Request
    req.writeUInt16BE(0x0000, 2); // Length 0
    req.writeUInt32BE(0x2112a442, 4); // Magic Cookie
    txId.copy(req, 8);

    let done = false;
    const finish = (val) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      sock.off('message', onMsg);
      resolve(val);
    };

    const onMsg = (msg) => {
      if (msg.length < 20 || msg.readUInt32BE(4) !== 0x2112a442) return;
      if (!msg.subarray(8, 20).equals(txId)) return;
      let off = 20;
      while (off + 4 <= msg.length) {
        const attrType = msg.readUInt16BE(off);
        const attrLen = msg.readUInt16BE(off + 2);
        const val = msg.subarray(off + 4, off + 4 + attrLen);
        // XOR-MAPPED-ADDRESS (0x0020) for IPv4 (family 0x01)
        if (attrType === 0x0020 && val.length >= 8 && val[1] === 0x01) {
          const port = val.readUInt16BE(2) ^ 0x2112;
          const ipInt = (val.readUInt32BE(4) ^ 0x2112a442) >>> 0;
          const ip = `${(ipInt >>> 24) & 255}.${(ipInt >>> 16) & 255}.${(ipInt >>> 8) & 255}.${ipInt & 255}`;
          return finish({ ip, port, viaStun: true });
        }
        off += 4 + attrLen + ((4 - (attrLen % 4)) % 4);
      }
    };

    const timer = setTimeout(() => {
      const local = sock.address();
      finish({ ip: '127.0.0.1', port: local.port, viaStun: false });
    }, timeoutMs);

    sock.on('message', onMsg);
    sock.send(req, stunPort, stunHost, (err) => {
      if (err) {
        const local = sock.address();
        finish({ ip: '127.0.0.1', port: local.port, viaStun: false });
      }
    });
  });
}

/**
 * Pack a 52-byte binary Rendezvous Ticket + RS(255,223) parity (`86 bytes` total on air):
 *   [Magic: 0xBF, 0x52 (2B)]
 *   [Role:  uint8 (1=initiator, 2=responder)]
 *   [Reserved: uint8 (0)]
 *   [X25519 Ephemeral PubKey: 32B]
 *   [IPv4:  4B]
 *   [Port:  uint16 BE (2B)]
 *   [HMAC-SHA256-80 under PSK: 10B]
 */
export function packRendezvousTicket({ publicKey, ip, port, role = 1, psk }) {
  const pub = Buffer.from(publicKey);
  if (pub.length !== 32) throw new Error('Rendezvous ticket requires 32-byte X25519 public key');
  const octets = String(ip || '127.0.0.1').split('.').map((x) => Number(x) & 0xff);
  if (octets.length !== 4) throw new Error(`Invalid IPv4 "${ip}" for compact rendezvous ticket`);

  const raw = Buffer.alloc(52);
  raw[0] = RENDEZVOUS_MAGIC_HI;
  raw[1] = RENDEZVOUS_MAGIC_LO;
  raw[2] = role & 0xff;
  raw[3] = 0;
  pub.copy(raw, 4);
  raw[36] = octets[0];
  raw[37] = octets[1];
  raw[38] = octets[2];
  raw[39] = octets[3];
  raw.writeUInt16BE(port & 0xffff, 40);

  const key = normalizePsk(psk);
  const mac = crypto.createHmac('sha256', key).update(raw.subarray(0, 42)).digest();
  key.fill(0);
  mac.copy(raw, 42, 0, 10);

  return rsEncode(raw);
}

export function unpackRendezvousTicket(encodedBytes, { psk }) {
  const { data: raw, corrected } = rsDecode(encodedBytes);
  if (raw.length < 52 || raw[0] !== RENDEZVOUS_MAGIC_HI || raw[1] !== RENDEZVOUS_MAGIC_LO) {
    throw new Error('Invalid 0xBF52 Rendezvous Ticket');
  }
  const key = normalizePsk(psk);
  const expectedMac = crypto.createHmac('sha256', key).update(raw.subarray(0, 42)).digest().subarray(0, 10);
  key.fill(0);
  if (!crypto.timingSafeEqual(expectedMac, raw.subarray(42, 52))) {
    throw new Error('Rendezvous Ticket HMAC authentication failed (wrong PSK or MITM)');
  }
  const role = raw[2];
  const publicKey = Buffer.from(raw.subarray(4, 36));
  const ip = `${raw[36]}.${raw[37]}.${raw[38]}.${raw[39]}`;
  const port = raw.readUInt16BE(40);
  return { role, publicKey, ip, port, rsCorrectedBytes: corrected };
}

// ============================================================================
// Voiced-Formant FSK (`80..125 bps` vowel-harmonic speech-mimic modulation)
// Survives iOS/Android speakerphone Voice-Isolation + cellular AMR-WB/EVS CELP!
// ============================================================================
// 8 distinct F1+F2 vowel-formant chords (all exact integer multiples of F0 = 125 Hz so every
// 32ms symbol looks like a natural human voiced vowel with harmonic pitch structure!)
const FORMANT_CHORDS = [
  [500, 1250], // /u/-like
  [500, 1750], // /i/-ish
  [625, 1375], // /o/-like
  [625, 1875], // /e/-like
  [750, 1250], // /a/-back
  [750, 1625], // /ae/-front
  [875, 1500], // /ah/-open
  [875, 2000], // bright vowel
];

export function modulateVoicedFormantFsk(ticketBytes, { sampleRate = 16000 } = {}) {
  const src = Buffer.from(ticketBytes);
  const crc = crc16Ccitt(src);
  const framed = Buffer.alloc(4 + src.length);
  framed.writeUInt16BE(src.length, 0);
  src.copy(framed, 2);
  framed.writeUInt16BE(crc, 2 + src.length);

  // Convert to 3-bit octals (8-ary Voiced Formant FSK)
  const bits = [];
  for (let i = 0; i < framed.length; i++) {
    for (let k = 7; k >= 0; k--) bits.push((framed[i] >> k) & 1);
  }
  while (bits.length % 3 !== 0) bits.push(0);
  const nDataSyms = bits.length / 3;
  // 4-symbol known vowel sync cadence `[0, 7, 2, 5]`
  const syncSyms = [0, 7, 2, 5];
  const allSyms = [...syncSyms];
  for (let i = 0; i < nDataSyms; i++) {
    allSyms.push((bits[i * 3] << 2) | (bits[i * 3 + 1] << 1) | bits[i * 3 + 2]);
  }

  const sps = Math.round(sampleRate * 0.032); // 32ms per 3-bit vowel = 93.75 bps (~3.1s for 86B ticket!)
  // Insert brief 80ms "syllable breath" every 28 symbols (~0.9s) so phone VAD/Voice Isolation never flags steady tone!
  const breathEvery = 28;
  const breathSamples = Math.round(sampleRate * 0.064);
  const numBreaths = Math.floor((allSyms.length - 1) / breathEvery);
  const pcm = new Int16Array(allSyms.length * sps + numBreaths * breathSamples);

  let writePos = 0;
  for (let i = 0; i < allSyms.length; i++) {
    if (i > 0 && i % breathEvery === 0) {
      writePos += breathSamples; // natural syllable pause
    }
    const [f1, f2] = FORMANT_CHORDS[allSyms[i]];
    const f0 = 125; // Human male/alto fundamental glottal pitch!
    for (let s = 0; s < sps; s++) {
      const env = 0.5 * (1 - Math.cos((2 * Math.PI * s) / (sps - 1)));
      const t = s / sampleRate;
      const sig =
        0.22 * Math.sin(2 * Math.PI * f0 * t) +
        0.44 * Math.sin(2 * Math.PI * f1 * t) +
        0.34 * Math.sin(2 * Math.PI * f2 * t);
      pcm[writePos++] = Math.round(sig * 26000 * env);
    }
  }
  return { pcm, sampleRate, durationMs: Math.round((pcm.length / sampleRate) * 1000) };
}

function goertzel(pcm, offset, len, freq, sampleRate) {
  const w = (2 * Math.PI * freq) / sampleRate;
  const coeff = 2 * Math.cos(w);
  let s0 = 0, s1 = 0, s2 = 0;
  for (let i = 0; i < len; i++) {
    s0 = pcm[offset + i] / 32768 + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  return s1 * s1 + s2 * s2 - coeff * s1 * s2;
}

export function demodulateVoicedFormantFsk(pcm, { sampleRate = 16000 } = {}) {
  const sps = Math.round(sampleRate * 0.032);
  const breathEvery = 28;
  const breathSamples = Math.round(sampleRate * 0.064);
  const step = Math.max(1, Math.floor(sps / 16));

  const classifyChord = (off) => {
    let best = 0;
    let bestScore = -1;
    for (let k = 0; k < 8; k++) {
      const [f1, f2] = FORMANT_CHORDS[k];
      const score = goertzel(pcm, off, sps, f1, sampleRate) + goertzel(pcm, off, sps, f2, sampleRate);
      if (score > bestScore) {
        bestScore = score;
        best = k;
      }
    }
    return { idx: best, score: bestScore };
  };

  // Scan for `[0, 7, 2, 5]` sync cadence
  let bestOrigin = -1;
  let bestSyncPower = -1;
  for (let off = 0; off <= pcm.length - 20 * sps; off += step) {
    const c0 = classifyChord(off);
    if (c0.idx !== 0) continue;
    const c1 = classifyChord(off + sps);
    if (c1.idx !== 7) continue;
    const c2 = classifyChord(off + 2 * sps);
    if (c2.idx !== 2) continue;
    const c3 = classifyChord(off + 3 * sps);
    if (c3.idx !== 5) continue;
    const pwr = c0.score + c1.score + c2.score + c3.score;
    if (pwr > bestSyncPower) {
      bestSyncPower = pwr;
      bestOrigin = off;
    }
  }
  if (bestOrigin < 0) throw new Error('Voiced-Formant FSK sync cadence not detected');

  // Read symbols accounting for deterministic syllable breath pauses every 28 total symbols
  const syms = [];
  for (let i = 0; ; i++) {
    const pausesBefore = Math.floor(i / breathEvery);
    const symOffset = bestOrigin + i * sps + pausesBefore * breathSamples;
    if (symOffset + sps > pcm.length) break;
    if (i >= 4) syms.push(classifyChord(symOffset).idx);
  }

  const bits = new Uint8Array(syms.length * 3);
  for (let i = 0; i < syms.length; i++) {
    bits[i * 3] = (syms[i] >> 2) & 1;
    bits[i * 3 + 1] = (syms[i] >> 1) & 1;
    bits[i * 3 + 2] = syms[i] & 1;
  }
  const maxBytes = Math.floor(bits.length / 8);
  const bytes = Buffer.alloc(maxBytes);
  for (let i = 0; i < maxBytes; i++) {
    let v = 0;
    for (let k = 0; k < 8; k++) v = (v << 1) | bits[i * 8 + k];
    bytes[i] = v;
  }
  if (bytes.length < 6) throw new Error('Truncated Voiced-Formant FSK frame');
  const len = bytes.readUInt16BE(0);
  if (len <= 0 || len > 512 || bytes.length < 4 + len) {
    throw new Error(`Invalid Voiced-Formant FSK length ${len}`);
  }
  const payload = bytes.subarray(2, 2 + len);
  return payload;
}

/**
 * Direct P2P Encrypted UDP Voice & `bf_ops` Session spawned once both sides exchange
 * `RendezvousTicket`s over speakerphone!
 */
/**
 * Parse `"host:port"` UDP relay endpoint string for symmetric-CGNAT fallback.
 */
export function parseRelayEndpoint(raw = '') {
  const clean = String(raw || '').trim();
  if (!clean) return null;
  const idx = clean.lastIndexOf(':');
  if (idx <= 0) return null;
  const host = clean.slice(0, idx).trim();
  const port = Number(clean.slice(idx + 1));
  if (!host || !Number.isInteger(port) || port < 1 || port > 65535) return null;
  return { host, port };
}

/**
 * Zero-Knowledge Encrypted UDP Packet Relay (`startEphemeralP2pRelayServer`).
 *
 * Bridges two peers behind strict symmetric CGNAT (carrier LTE/5G <-> carrier LTE/5G) when
 * direct STUN UDP hole-punching is blocked. Forwards opaque `[0xBF, 0x53, roomTag(16B), 0xBF99...]`
 * datagrams between the two endpoints registered on `roomTag` without ever holding `txKey`/`rxKey`
 * (which remain derived solely from the speakerphone Voiced-Formant FSK X25519 exchange!).
 */
export async function startEphemeralP2pRelayServer({
  host = '0.0.0.0',
  port = 0,
  roomTtlMs = 30 * 60 * 1000,
} = {}) {
  const sock = dgram.createSocket('udp4');
  /** @type {Map<string, { peers: { address: string, port: number, seenAt: number }[] }>} */
  const rooms = new Map();

  sock.on('message', (pkt, rinfo) => {
    if (pkt.length < 22 || pkt[0] !== 0xbf || pkt[1] !== 0x53) return;
    const roomHex = pkt.subarray(2, 18).toString('hex');
    const inner = pkt.subarray(18);
    if (inner.length < 4 || inner[0] !== 0xbf || inner[1] !== 0x99) return;

    const now = Date.now();
    let room = rooms.get(roomHex);
    if (!room) {
      room = { peers: [] };
      rooms.set(roomHex, room);
    }
    room.peers = room.peers.filter((p) => now - p.seenAt < roomTtlMs);
    const existing = room.peers.find((p) => p.address === rinfo.address && p.port === rinfo.port);
    if (existing) {
      existing.seenAt = now;
    } else if (room.peers.length < 2) {
      room.peers.push({ address: rinfo.address, port: rinfo.port, seenAt: now });
    }

    for (const peer of room.peers) {
      if (peer.address !== rinfo.address || peer.port !== rinfo.port) {
        sock.send(inner, peer.port, peer.address);
      }
    }
  });

  await new Promise((resolve) => sock.bind(port, host, resolve));
  const addr = sock.address();
  return {
    host: addr.address,
    port: addr.port,
    endpoint: `${addr.address === '0.0.0.0' ? '127.0.0.1' : addr.address}:${addr.port}`,
    activeRooms: () => rooms.size,
    close: () =>
      new Promise((resolve) => {
        rooms.clear();
        try {
          sock.close(() => resolve());
        } catch {
          resolve();
        }
      }),
  };
}

export class EncryptedP2pSession extends EventEmitter {
  constructor({ sock, txKey, rxKey, peerIp, peerPort, sas, relay = null, roomTag = null }) {
    super();
    this.sock = sock;
    this.txKey = Buffer.from(txKey);
    this.rxKey = Buffer.from(rxKey);
    this.peerIp = peerIp;
    this.peerPort = peerPort;
    this.sas = sas;
    this.relay = relay; // optional `{ host, port }` zero-knowledge CGNAT relay
    this.roomTag = roomTag ? Buffer.from(roomTag) : null; // 16-byte deterministic room tag
    this.viaRelay = false;
    this.seq = 0;
    this.closed = false;

    this.#onMessage = async (pkt, rinfo) => {
      if (this.closed || pkt.length < 30 || pkt[0] !== 0xbf || pkt[1] !== 0x99) return;
      try {
        const cipher = pkt[2] === 1 ? 'xchacha20-poly1305' : 'aes-256-gcm';
        const nLen = pkt[2] === 1 ? 24 : 12;
        const pt = await aeadDecrypt(
          {
            cipher,
            nonce: pkt.subarray(4, 4 + nLen).toString('base64'),
            ciphertext: pkt.subarray(4 + nLen).toString('base64'),
          },
          this.rxKey,
          pkt.subarray(0, 4),
        );
        const fromRelay =
          Boolean(this.relay) && rinfo.address === this.relay.host && rinfo.port === this.relay.port;
        if (fromRelay) {
          this.viaRelay = true;
        } else {
          // Update peer NAT binding if Symmetric NAT roamed port on direct path
          this.peerIp = rinfo.address;
          this.peerPort = rinfo.port;
        }
        const kind = pkt[3];
        if (kind === 1) this.emit('punch-ack');
        else if (kind === 2) this.emit('message', JSON.parse(pt.toString('utf8')));
        else if (kind === 3) this.emit('voice-pcm', new Int16Array(pt.buffer, pt.byteOffset, pt.byteLength / 2));
      } catch {
        /* ignore unauthenticated UDP noise */
      }
    };
    this.sock.on('message', this.#onMessage);
  }

  #onMessage;

  async #sendPacket(kind, payloadBuf, { useRelay = this.viaRelay } = {}) {
    if (this.closed) return;
    const box = await aeadEncrypt(payloadBuf, this.txKey, Buffer.from([0xbf, 0x99, 0, kind]));
    const cipherByte = box.cipher === 'xchacha20-poly1305' ? 1 : 2;
    // Re-encrypt with exact 4-byte header AAD
    const hdr = Buffer.from([0xbf, 0x99, cipherByte, kind]);
    const finalBox = await aeadEncrypt(payloadBuf, this.txKey, hdr);
    const pkt = Buffer.concat([
      hdr,
      Buffer.from(finalBox.nonce, 'base64'),
      Buffer.from(finalBox.ciphertext, 'base64'),
    ]);
    if (useRelay && this.relay && this.roomTag) {
      const relayPkt = Buffer.concat([Buffer.from([0xbf, 0x53]), this.roomTag, pkt]);
      await new Promise((res, rej) =>
        this.sock.send(relayPkt, this.relay.port, this.relay.host, (e) => (e ? rej(e) : res())),
      );
      return;
    }
    await new Promise((res, rej) =>
      this.sock.send(pkt, this.peerPort, this.peerIp, (e) => (e ? rej(e) : res())),
    );
  }

  /**
   * Fire simultaneous UDP hole-punch keepalives and await authenticated peer confirmation.
   * If direct UDP hole-punching times out and a zero-knowledge `relay` (`BAFFLE_P2P_RELAY`) is
   * configured, automatically falls back to E2EE relay forwarding!
   */
  async punchNat({ timeoutMs = 4000 } = {}) {
    const attempt = (useRelay, budgetMs) =>
      new Promise((resolve, reject) => {
        let connected = false;
        const onAck = () => {
          if (connected) return;
          connected = true;
          clearInterval(iv);
          clearTimeout(to);
          this.viaRelay = useRelay || this.viaRelay;
          this.#sendPacket(1, Buffer.from('PUNCH_OK'), { useRelay: this.viaRelay }).catch(() => {});
          resolve({
            connected: true,
            viaRelay: this.viaRelay,
            peer: this.viaRelay && this.relay ? `relay:${this.relay.host}:${this.relay.port}` : `${this.peerIp}:${this.peerPort}`,
            sas: this.sas,
          });
        };
        this.once('punch-ack', onAck);
        const iv = setInterval(() => {
          this.#sendPacket(1, Buffer.from('PUNCH'), { useRelay }).catch(() => {});
        }, 120);
        this.#sendPacket(1, Buffer.from('PUNCH'), { useRelay }).catch(() => {});
        const to = setTimeout(() => {
          clearInterval(iv);
          this.off('punch-ack', onAck);
          reject(new Error('UDP hole-punch timed out (both peers may be behind strict symmetric CGNAT)'));
        }, budgetMs);
      });

    if (!this.relay || !this.roomTag) {
      return attempt(false, timeoutMs);
    }
    const directMs = Math.max(250, Math.floor(timeoutMs * 0.55));
    const relayMs = Math.max(250, timeoutMs - directMs);
    try {
      return await attempt(false, directMs);
    } catch {
      return await attempt(true, relayMs);
    }
  }

  async sendJson(obj) {
    await this.#sendPacket(2, Buffer.from(JSON.stringify(obj), 'utf8'));
  }

  async sendVoicePcm(pcm16) {
    await this.#sendPacket(3, Buffer.from(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength));
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.sock.off('message', this.#onMessage);
    this.txKey.fill(0);
    this.rxKey.fill(0);
    try {
      this.sock.close();
    } catch {
      /* closed */
    }
  }
}

/**
 * Establish mutual X25519 ECDH session keys + 2-word SAS from our ephemeral keypair and
 * a verified peer `RendezvousTicket`.
 */
export async function completeRendezvousCrypto({
  ownKeypair,
  peerTicket,
  isInitiator,
  relayEndpoint = process.env.BAFFLE_P2P_RELAY || '',
}) {
  const peerPubKeyObj = crypto.createPublicKey({
    key: Buffer.concat([Buffer.from('302a300506032b656e032100', 'hex'), peerTicket.publicKey]),
    format: 'der',
    type: 'spki',
  });
  const ownPrivKeyObj = crypto.createPrivateKey({
    key: Buffer.concat([Buffer.from('302e020100300506032b656e04220420', 'hex'), ownKeypair.privateKey]),
    format: 'der',
    type: 'pkcs8',
  });
  const shared = crypto.diffieHellman({ privateKey: ownPrivKeyObj, publicKey: peerPubKeyObj });
  const kInitToResp = Buffer.from(
    crypto.hkdfSync('sha256', shared, Buffer.alloc(16), Buffer.from('baffle-p2p-i2r-v1'), 32),
  );
  const kRespToInit = Buffer.from(
    crypto.hkdfSync('sha256', shared, Buffer.alloc(16), Buffer.from('baffle-p2p-r2i-v1'), 32),
  );
  const roomTag = Buffer.from(
    crypto.hkdfSync('sha256', shared, Buffer.alloc(16), Buffer.from('baffle-p2p-relay-room-v1'), 16),
  );
  shared.fill(0);

  const sas = computeSasWords(ownKeypair.publicKey, peerTicket.publicKey);
  const relay = parseRelayEndpoint(relayEndpoint);
  const sock = dgram.createSocket('udp4');
  await new Promise((r) => sock.bind(0, r));

  return new EncryptedP2pSession({
    sock,
    txKey: isInitiator ? kInitToResp : kRespToInit,
    rxKey: isInitiator ? kRespToInit : kInitToResp,
    peerIp: peerTicket.ip,
    peerPort: peerTicket.port,
    sas,
    relay,
    roomTag,
  });
}