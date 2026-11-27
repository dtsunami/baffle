/**
 * Optional `orata` Raspberry Pi Asterisk 22 `AudioSocket` (`:9092`) Bridge (`asterisk_audiosocket.js`).
 *
 * Implements Asterisk's binary `AudioSocket` TCP framing protocol:
 *   `[type: uint8] [length: uint16 BE] [payload: length bytes]`
 *     - `0x00` = Terminate / Hangup
 *     - `0x01` = 16-byte binary UUID (sent first on channel connect)
 *     - `0x03` = DTMF single ASCII digit
 *     - `0x10` = `8 kHz` 16-bit signed linear mono PCM (`slin`, 320 bytes = 20ms)
 *     - `0xff` = Error frame
 *
 * When paired with your `orata` Pi over LAN / WireGuard, `baffle` listens or connects on
 * `127.0.0.1:9092` (via SSH tunnel or WireGuard IP) and shares the household trunk cleanly.
 */
import net from 'node:net';
import crypto from 'node:crypto';
import { EventEmitter } from 'node:events';

export const AUDIOSOCKET_TYPES = {
  HANGUP: 0x00,
  UUID: 0x01,
  DTMF: 0x03,
  PCM_8K_SLIN: 0x10,
  ERROR: 0xff,
};

export function packAudioSocketFrame(type, payload = Buffer.alloc(0)) {
  const buf = Buffer.from(payload);
  const hdr = Buffer.alloc(3);
  hdr.writeUInt8(type, 0);
  hdr.writeUInt16BE(buf.length, 1);
  return Buffer.concat([hdr, buf]);
}

export class AsteriskAudioSocketBridge extends EventEmitter {
  constructor({ host = '127.0.0.1', port = 9092 } = {}) {
    super();
    this.host = host;
    this.port = port;
    this.server = null;
    this.activeSocket = null;
    this.activeUuid = null;
  }

  /**
   * Listen for Asterisk `AudioSocket(${UUID},${HOST}:9092)` dialplan connections.
   */
  async listen() {
    if (this.server) return this.server.address();
    this.server = net.createServer((sock) => this.#attachSocket(sock));
    await new Promise((resolve, reject) => {
      this.server.once('error', reject);
      this.server.listen(this.port, this.host, () => resolve());
    });
    return this.server.address();
  }

  #attachSocket(sock) {
    this.activeSocket = sock;
    let rxBuf = Buffer.alloc(0);

    sock.on('data', (chunk) => {
      rxBuf = Buffer.concat([rxBuf, chunk]);
      while (rxBuf.length >= 3) {
        const type = rxBuf.readUInt8(0);
        const len = rxBuf.readUInt16BE(1);
        if (rxBuf.length < 3 + len) break;
        const payload = rxBuf.subarray(3, 3 + len);
        rxBuf = rxBuf.subarray(3 + len);

        if (type === AUDIOSOCKET_TYPES.UUID && payload.length === 16) {
          this.activeUuid = payload.toString('hex');
          this.emit('call-up', { callId: this.activeUuid, transport: 'asterisk-audiosocket' });
        } else if (type === AUDIOSOCKET_TYPES.PCM_8K_SLIN) {
          const samples = Math.floor(payload.length / 2);
          const pcm = new Int16Array(samples);
          for (let i = 0; i < samples; i++) pcm[i] = payload.readInt16LE(i * 2);
          this.emit('audio-rx', pcm);
        } else if (type === AUDIOSOCKET_TYPES.DTMF && payload.length >= 1) {
          this.emit('dtmf-rx', payload.toString('ascii', 0, 1));
        } else if (type === AUDIOSOCKET_TYPES.HANGUP) {
          this.emit('hangup', { callId: this.activeUuid, by: 'remote' });
          sock.end();
        }
      }
    });

    sock.on('close', () => {
      if (this.activeSocket === sock) {
        this.activeSocket = null;
        this.activeUuid = null;
      }
    });
  }

  sendPcm8k(pcm8k) {
    if (!this.activeSocket) throw new Error('No active Asterisk AudioSocket connection');
    // Slice into 20ms = 160 samples = 320-byte slin frames
    let frames = 0;
    for (let off = 0; off < pcm8k.length; off += 160) {
      const count = Math.min(160, pcm8k.length - off);
      const bytes = Buffer.alloc(320, 0);
      for (let i = 0; i < count; i++) bytes.writeInt16LE(pcm8k[off + i], i * 2);
      this.activeSocket.write(packAudioSocketFrame(AUDIOSOCKET_TYPES.PCM_8K_SLIN, bytes));
      frames++;
    }
    return { queuedFrames: frames, uuid: this.activeUuid || crypto.randomUUID() };
  }

  async hangup() {
    if (!this.activeSocket) return { hungUp: false };
    this.activeSocket.write(packAudioSocketFrame(AUDIOSOCKET_TYPES.HANGUP));
    this.activeSocket.end();
    this.activeSocket = null;
    return { hungUp: true };
  }

  async close() {
    await this.hangup().catch(() => {});
    if (this.server) {
      const srv = this.server;
      this.server = null;
      await new Promise((r) => srv.close(() => r()));
    }
  }
}