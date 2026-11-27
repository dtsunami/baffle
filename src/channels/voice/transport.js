/**
 * Unified Cross-Platform Voice & Acoustic Switchboard (`src/channels/voice/transport.js`).
 *
 * Bridges:
 *   - `SipDirectTransport` (default on Windows, macOS, and standalone Linux -> direct `voip.ms`!)
 *   - `AsteriskAudioSocketBridge` (optional when paired with `orata` Raspberry Pi `:9092`)
 *   - Local Headset / Bluetooth Takeover (`/sip takeover` plays incoming `8 kHz` call audio
 *     through `audio/devices.js` so the human operator can jump in once hold music ends!)
 *   - In-call Encrypted Modem TX/RX (`modem.send` over `dest: "sip:active"`).
 */
import { EventEmitter } from 'node:events';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { SipDirectTransport } from './sip_direct.js';
import { AsteriskAudioSocketBridge } from './asterisk_audiosocket.js';
import { classifyCallAudio } from './ivr_hold.js';
import { playPcm16, wavBufferToPcm16, hasBinary } from '../../audio/devices.js';
import { DEFAULT_MANDATE } from '../../harness/policy.js';

/**
 * Synthesize `8 kHz` mono 16-bit PCM speech locally with zero cloud leakage using OS TTS
 * (`espeak-ng` on Linux/Pi, `say` on macOS, `System.Speech.Synthesis` on Windows) — or a clean
 * audible chime fallback if headless without TTS voices.
 */
export function synthesizeSpeech8k(text) {
  const tmpWav = path.join(os.tmpdir(), `baffle-tts-${crypto.randomBytes(5).toString('hex')}.wav`);
  try {
    if (process.platform === 'win32') {
      const safe = String(text).replace(/'/g, "''");
      const ps = [
        'Add-Type -AssemblyName System.Speech;',
        '$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;',
        '$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(8000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono);',
        `$s.SetOutputToWaveFile('${tmpWav.replace(/'/g, "''")}', $fmt);`,
        `$s.Speak('${safe}');`,
        '$s.Dispose();',
      ].join(' ');
      execFileSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', ps], {
        stdio: 'ignore',
        timeout: 12_000,
        windowsHide: true,
      });
      if (fs.existsSync(tmpWav)) {
        return wavBufferToPcm16(fs.readFileSync(tmpWav)).pcm;
      }
    } else if (process.platform === 'darwin' && hasBinary('say')) {
      execFileSync('say', ['-o', tmpWav, '--data-format=LEI16@8000', String(text)], {
        stdio: 'ignore',
        timeout: 12_000,
      });
      if (fs.existsSync(tmpWav)) {
        return wavBufferToPcm16(fs.readFileSync(tmpWav)).pcm;
      }
    } else if (hasBinary('espeak-ng')) {
      execFileSync('espeak-ng', ['-w', tmpWav, String(text)], { stdio: 'ignore', timeout: 10_000 });
      if (fs.existsSync(tmpWav)) {
        const parsed = wavBufferToPcm16(fs.readFileSync(tmpWav));
        return resampleLinear(parsed.pcm, parsed.sampleRate, 8000);
      }
    }
  } catch {
    /* fallback below */
  } finally {
    try {
      if (fs.existsSync(tmpWav)) fs.unlinkSync(tmpWav);
    } catch {
      /* cleaned */
    }
  }

  // Deterministic 440/660Hz notification cadence if no OS TTS engine is installed
  const pcm = new Int16Array(4000); // 500ms @ 8kHz
  for (let i = 0; i < pcm.length; i++) {
    const f = i < 2000 ? 440 : 660;
    pcm[i] = Math.round(Math.sin((2 * Math.PI * f * i) / 8000) * 12000);
  }
  return pcm;
}

function resampleLinear(pcm, fromRate, toRate) {
  if (fromRate === toRate) return pcm;
  const ratio = fromRate / toRate;
  const outLen = Math.floor(pcm.length / ratio);
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    out[i] = pcm[Math.min(pcm.length - 1, Math.floor(i * ratio))];
  }
  return out;
}

export class VoiceManager extends EventEmitter {
  /**
   * @param {{
   *   vault?: import('../../vault/secretbox.js').Vault|null,
   *   audit?: import('../../harness/audit.js').AuditChain|null,
   *   mandate?: object
   * }} [opts]
   */
  constructor(opts = {}) {
    super();
    this.vault = opts.vault || null;
    this.audit = opts.audit || null;
    this.mandate = opts.mandate || DEFAULT_MANDATE;
    /** @type {SipDirectTransport|AsteriskAudioSocketBridge|null} */
    this.driver = null;
    this.mode = 'none'; // 'none' | 'sip-direct' | 'asterisk-bridge'
    this.operatorTakeover = false;
    this.takeoverBuffer = [];
  }

  /**
   * Resolve SIP credentials from `@vault:sip/*` first (zero plaintext on disk!), falling back
   * to explicit config/env if supplied.
   */
  resolveSipCredentials(cfg = {}) {
    let server = cfg.sipServer || (this.vault?.has('sip/server') ? this.vault.get('sip/server') : '');
    let username = cfg.sipUser || (this.vault?.has('sip/username') ? this.vault.get('sip/username') : '');
    let password = cfg.sipPassword || (this.vault?.has('sip/password') ? this.vault.get('sip/password') : '');
    let callerId = cfg.sipCallerId || (this.vault?.has('sip/callerid') ? this.vault.get('sip/callerid') : username);
    return { server, username, password, callerId };
  }

  async ensureSipDriver(cfg = {}) {
    if (this.driver && this.mode === 'sip-direct') return this.driver;
    const creds = this.resolveSipCredentials(cfg);
    if (!creds.server || !creds.username || !creds.password) {
      throw new Error(
        'SIP line not configured yet — run `/sip setup` for 1-step automated voip.ms setup!',
      );
    }
    const sip = new SipDirectTransport({
      server: creds.server,
      username: creds.username,
      password: creds.password,
      callerId: creds.callerId,
    });
    this.#wireDriver(sip, 'sip-direct');
    this.driver = sip;
    this.mode = 'sip-direct';
    return sip;
  }

  async startAsteriskBridge({ host = '127.0.0.1', port = 9092 } = {}) {
    if (this.driver) await this.close();
    const bridge = new AsteriskAudioSocketBridge({ host, port });
    this.#wireDriver(bridge, 'asterisk-bridge');
    const addr = await bridge.listen();
    this.driver = bridge;
    this.mode = 'asterisk-bridge';
    return addr;
  }

  #wireDriver(drv, mode) {
    drv.on('incoming-call', (ev) => this.emit('incoming-call', ev));
    drv.on('call-up', (ev) => this.emit('call-up', { ...ev, mode }));
    drv.on('hangup', (ev) => {
      this.operatorTakeover = false;
      this.emit('hangup', ev);
    });
    drv.on('dtmf-rx', (d) => this.emit('dtmf-rx', d));
    drv.on('audio-rx', (pcm) => {
      if (this.operatorTakeover) {
        this.takeoverBuffer.push(pcm);
        if (this.takeoverBuffer.length >= 25) {
          // Play 500ms chunks to local headset/speaker
          const chunk = concatInt16(this.takeoverBuffer.splice(0, this.takeoverBuffer.length));
          playPcm16(chunk, { sampleRate: 8000 }).catch(() => {});
        }
      }
    });
  }

  async listenInbound(cfg = {}) {
    const sip = await this.ensureSipDriver(cfg);
    const res = await sip.register();
    this.audit?.append('voice.register', { server: res.server, expires: res.expires });
    return res;
  }

  async call(destination, cfg = {}, { skipDisclosure = false } = {}) {
    const sip = await this.ensureSipDriver(cfg);
    const info = await sip.dial(destination);
    this.audit?.append('voice.call', { destination, callId: info.callId });

    // Mandatory fiduciary synthetic-voice & recording disclosure at call open (§4.1 / policy.js)
    // Skipped for `4443` / `*43` carrier echo self-test so user hears clean echo immediately.
    if (this.mandate.requireDisclosure && !skipDisclosure && destination !== '14443' && destination !== '4443' && destination !== '*43') {
      const discPcm = synthesizeSpeech8k(this.mandate.disclosureText);
      sip.sendPcm8k(discPcm);
      this.audit?.append('voice.disclosure', { callId: info.callId, text: this.mandate.disclosureText });
    }
    return info;
  }

  say(text) {
    if (!this.driver) throw new Error('No active voice call');
    const pcm = synthesizeSpeech8k(text);
    const out = this.driver.sendPcm8k(pcm);
    this.audit?.append('voice.say', { text, durationMs: out.durationMs });
    return out;
  }

  dtmf(digits) {
    if (!this.driver || typeof this.driver.sendDtmf !== 'function') {
      throw new Error('No active SIP call supporting DTMF');
    }
    const out = this.driver.sendDtmf(digits);
    this.audit?.append('voice.dtmf', { digits });
    return out;
  }

  async listenAndClassify(durationMs = 2000) {
    if (!this.driver || typeof this.driver.capturePcm8k !== 'function') {
      throw new Error('No active SIP call');
    }
    const pcm = await this.driver.capturePcm8k(durationMs);
    const analysis = classifyCallAudio(pcm);
    return { ...analysis, samples: pcm.length, durationMs, pcm };
  }

  setTakeover(enabled = true) {
    this.operatorTakeover = Boolean(enabled);
    this.takeoverBuffer = [];
    this.audit?.append('voice.takeover', { enabled: this.operatorTakeover });
    return { takeover: this.operatorTakeover };
  }

  status() {
    if (!this.driver) return { mode: 'none', registered: false, call: null, takeover: false };
    return {
      mode: this.mode,
      server: this.driver.server || this.driver.host || null,
      username: this.driver.username || null,
      registered: Boolean(this.driver.registered),
      call: this.driver.call
        ? {
            callId: this.driver.call.callId,
            state: this.driver.call.state,
            direction: this.driver.call.direction,
            destination: this.driver.call.destination || null,
            durationSec: Math.round((Date.now() - this.driver.call.startedAt) / 1000),
          }
        : null,
      takeover: this.operatorTakeover,
    };
  }

  async hangup() {
    this.operatorTakeover = false;
    if (!this.driver) return { hungUp: false };
    const res = await this.driver.hangup();
    this.audit?.append('voice.hangup', res);
    return res;
  }

  async close() {
    this.operatorTakeover = false;
    if (this.driver) {
      const d = this.driver;
      this.driver = null;
      this.mode = 'none';
      await d.close().catch(() => {});
    }
  }
}

function concatInt16(arrays) {
  const total = arrays.reduce((s, a) => s + a.length, 0);
  const out = new Int16Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}