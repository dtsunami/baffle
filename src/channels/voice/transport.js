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
import { classifyCallAudio, IvrTreeCache } from './ivr_hold.js';
import { vetoAgentUtterance, transcribePcm8k } from './tts_stt.js';
import { AdversarialSwitchboard } from './switchboard.js';
import { playPcm16, wavBufferToPcm16, hasBinary } from '../../audio/devices.js';
import { recordPcm16 } from '../../audio/capture.js';
import { DEFAULT_MANDATE } from '../../harness/policy.js';

export function detectLocalPiperConfig() {
  const binCand = process.env.BAFFLE_PIPER_BIN || '/opt/baffle/piper/piper';
  const bin = fs.existsSync(binCand)
    ? binCand
    : hasBinary('piper', { args: ['--help'] })
      ? 'piper'
      : '';
  if (!bin) return null;
  for (const m of [
    process.env.BAFFLE_PIPER_MODEL || '',
    '/var/lib/baffle/models/piper/en_US-lessac-low.onnx',
    path.join(os.homedir(), '.baffle', 'models', 'piper', 'en_US-lessac-low.onnx'),
  ]) {
    if (m && fs.existsSync(m)) return { bin, model: m };
  }
  return null;
}

/**
 * Synthesize `8 kHz` mono 16-bit PCM speech locally with zero cloud leakage using local neural
 * `piper` (when configured on Pi 5 / Linux) or OS TTS (`espeak-ng` on Linux/Pi, `say` on macOS,
 * `System.Speech.Synthesis` on Windows) — or a clean audible chime fallback if headless.
 */
export function synthesizeSpeech8k(text) {
  const tmpWav = path.join(os.tmpdir(), `baffle-tts-${crypto.randomBytes(5).toString('hex')}.wav`);
  try {
    const piperCfg = detectLocalPiperConfig();
    if (piperCfg) {
      execFileSync(piperCfg.bin, ['--model', piperCfg.model, '--output_file', tmpWav], {
        input: String(text),
        encoding: 'utf8',
        stdio: ['pipe', 'ignore', 'ignore'],
        timeout: 12_000,
        windowsHide: true,
      });
      if (fs.existsSync(tmpWav)) {
        const parsed = wavBufferToPcm16(fs.readFileSync(tmpWav));
        return resampleLinear(parsed.pcm, parsed.sampleRate, 8000);
      }
    } else if (process.platform === 'win32') {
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
    } else if (process.platform === 'darwin' && hasBinary('say', { args: ['-v', '?'] })) {
      execFileSync('say', ['-o', tmpWav, '--file-format=WAVE', '--data-format=LEI16@8000', String(text)], {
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

function extractSipCaller(fromHeader = '') {
  const nameMatch = /^"([^"]+)"/.exec(String(fromHeader).trim());
  const uriMatch = /sip:([^@>;]+)/i.exec(String(fromHeader));
  return {
    callerName: nameMatch ? nameMatch[1] : '',
    number: uriMatch ? uriMatch[1] : String(fromHeader),
  };
}

export class VoiceManager extends EventEmitter {
  /**
   * @param {{
   *   home?: string,
   *   vault?: import('../../vault/secretbox.js').Vault|null,
   *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
   *   audit?: import('../../harness/audit.js').AuditChain|null,
   *   mandate?: object,
   *   switchboard?: AdversarialSwitchboard|null,
   *   transcriber?: Function|null
   * }} [opts]
   */
  constructor(opts = {}) {
    super();
    this.home = opts.home || path.join(os.homedir(), '.baffle');
    this.vault = opts.vault || null;
    this.sanitizer = opts.sanitizer || null;
    this.audit = opts.audit || null;
    this.mandate = opts.mandate || DEFAULT_MANDATE;
    this.transcriber = opts.transcriber || null;
    this.switchboard =
      opts.switchboard ||
      new AdversarialSwitchboard({
        home: this.home,
        sanitizer: this.sanitizer,
        vault: this.vault,
        audit: this.audit,
      });
    this.ivrCache = this.switchboard.ivrCache || new IvrTreeCache({ file: path.join(this.home, 'ivr_cache.json') });

    /** @type {SipDirectTransport|AsteriskAudioSocketBridge|null} */
    this.driver = null;
    this.mode = 'none'; // 'none' | 'sip-direct' | 'asterisk-bridge'
    this.operatorTakeover = false;
    this.micUplinkActive = false;
    this.takeoverBuffer = [];
    this.activeThreadId = null;
    this.hairpinLeg = null;
    this.#hairpinUnwire = null;
    this.#wasOnHold = false;
    this.#micAbort = null;
  }

  #hairpinUnwire;
  #wasOnHold;
  #micAbort;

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
        'SIP line not configured yet — run `/sip setup` or open `/sip.html` for 1-step automated voip.ms setup!',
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

  async startAsteriskBridge({ host, port } = {}) {
    if (this.driver) await this.close();
    const effHost = host || this.switchboard?.config.asteriskHost || '127.0.0.1';
    const effPort = port ?? this.switchboard?.config.asteriskAudioSocketPort ?? 9092;
    const bridge = new AsteriskAudioSocketBridge({ host: effHost, port: effPort });
    this.#wireDriver(bridge, 'asterisk-bridge');
    const addr = await bridge.listen();
    this.driver = bridge;
    this.mode = 'asterisk-bridge';
    this.audit?.append('voice.asterisk_bridge', { host: effHost, port: addr.port || effPort });
    return addr;
  }

  #wireDriver(drv, mode) {
    drv.on('incoming-call', (ev) => {
      this.emit('incoming-call', ev);
      void this.#handleAdversarialInbound(drv, ev).catch((err) => {
        this.emit('shield-error', { error: err.message });
      });
    });
    drv.on('call-up', (ev) => this.emit('call-up', { ...ev, mode }));
    drv.on('forwarded', (ev) => this.emit('forwarded', ev));
    drv.on('hangup', (ev) => {
      this.#stopMicLoop();
      this.operatorTakeover = false;
      this.#wasOnHold = false;
      if (this.activeThreadId) {
        try {
          this.switchboard?.appendThreadEvent(this.activeThreadId, {
            type: 'call.hangup',
            status: 'completed',
            detail: `Call ended (by=${ev?.by || 'unknown'})`,
          });
        } catch {
          /* ignore */
        }
        this.activeThreadId = null;
      }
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

  /**
   * Run incoming SIP INVITEs through `AdversarialSwitchboard` (`blocklist` -> `vip`/`allowlist` ->
   * DTMF/AI Screener -> `302` / `REFER` forward to user cell phone + `ntfy` push + Thread log).
   */
  async #handleAdversarialInbound(drv, ev) {
    if (!this.switchboard) return;
    const { callerName, number } = extractSipCaller(ev.from);
    const verdict = await this.switchboard.evaluateInboundCall({
      from: number,
      callerName,
      callId: ev.callId,
      source: 'sip-direct',
    });
    this.activeThreadId = verdict.threadId;
    this.emit('inbound-verdict', verdict);

    if (verdict.action === 'reject-pre-answer' || verdict.action === 'reject') {
      if (typeof drv.rejectIncoming === 'function') {
        drv.rejectIncoming({ status: 603, reason: 'Decline' });
      } else {
        await drv.hangup();
      }
      return;
    }

    const cellTarget = this.switchboard.getResolvedCellNumber();
    if (verdict.action === 'forward-to-cell' && cellTarget && typeof drv.redirectIncoming === 'function') {
      drv.redirectIncoming(cellTarget);
      return;
    }

    if (verdict.action === 'challenge' && typeof drv.answerIncoming === 'function') {
      drv.answerIncoming();
      const promptPcm = synthesizeSpeech8k(verdict.promptText);
      drv.sendPcm8k(promptPcm);

      if (verdict.challenge === 'dtmf-press-1') {
        const digit = await new Promise((resolve) => {
          const to = setTimeout(() => {
            drv.off('dtmf-rx', onD);
            resolve(null);
          }, 7000);
          const onD = (d) => {
            clearTimeout(to);
            drv.off('dtmf-rx', onD);
            resolve(d);
          };
          drv.on('dtmf-rx', onD);
        });
        if (digit === '1') {
          await this.switchboard.evaluateInboundCall({
            from: number,
            callerName,
            callId: ev.callId,
            dtmfDigit: '1',
            source: 'sip-direct',
          });
          if (cellTarget && typeof drv.transferActiveCall === 'function') {
            drv.transferActiveCall(cellTarget);
          }
        } else {
          this.switchboard.appendThreadEvent(verdict.threadId, {
            type: 'shield.gate-failed',
            status: 'rejected',
            detail: `Caller failed press-1 gate (digit=${digit || 'timeout'})`,
          });
          await drv.hangup();
        }
      } else if (verdict.challenge === 'ai-voice-screen') {
        const sttRes = await this.listenAndClassify(4000, { forceTranscribe: true });
        if (sttRes.transcript || sttRes.state === 'speech') {
          await this.switchboard.evaluateInboundCall({
            from: number,
            callerName,
            callId: ev.callId,
            screeningTranscript: sttRes.transcript || '[caller spoke — audio verified]',
            source: 'sip-direct',
          });
          if (cellTarget && typeof drv.transferActiveCall === 'function') {
            drv.transferActiveCall(cellTarget);
          }
        }
      }
    }
  }

  async listenInbound(cfg = {}) {
    const sip = await this.ensureSipDriver(cfg);
    const res = await sip.register();
    this.audit?.append('voice.register', { server: res.server, expires: res.expires });
    return res;
  }

  async call(destination, cfg = {}, { skipDisclosure = false, intent = 'default', replayIvr = true } = {}) {
    const sip = await this.ensureSipDriver(cfg);
    const info = await sip.dial(destination);
    this.#wasOnHold = false;
    this.audit?.append('voice.call', { destination, callId: info.callId });

    if (this.switchboard) {
      const thr = this.switchboard.createThread({
        kind: 'outbound-call',
        remote: destination,
        subject: `Outbound call → ${destination}`,
        source: this.mode,
        callId: info.callId,
        status: 'in-call',
        disposition: intent,
      });
      this.activeThreadId = thr.id;
    }

    // Mandatory fiduciary synthetic-voice & recording disclosure at call open (§4.1 / policy.js)
    // Skipped for `4443` / `*43` carrier echo self-test so user hears clean echo immediately.
    let disclosurePlayed = false;
    if (this.mandate.requireDisclosure && !skipDisclosure && destination !== '14443' && destination !== '4443' && destination !== '*43') {
      const discPcm = synthesizeSpeech8k(this.mandate.disclosureText);
      sip.sendPcm8k(discPcm);
      disclosurePlayed = true;
      this.audit?.append('voice.disclosure', { callId: info.callId, text: this.mandate.disclosureText });
      if (this.activeThreadId) {
        this.switchboard?.appendThreadEvent(this.activeThreadId, {
          type: 'voice.disclosure',
          detail: this.mandate.disclosureText,
        });
      }
    }

    // Replay cached DTMF IVR tree if known for `(destination, intent)`!
    let cachedDtmfSent = null;
    if (replayIvr && this.ivrCache) {
      const cached = this.ivrCache.getRoute(destination, intent);
      if (cached?.dtmf) {
        sip.sendDtmf(cached.dtmf);
        cachedDtmfSent = cached.dtmf;
        if (this.activeThreadId) {
          this.switchboard?.appendThreadEvent(this.activeThreadId, {
            type: 'ivr.cached_replay',
            detail: `Replayed cached IVR DTMF sequence "${cached.dtmf}" (${cached.notes || intent})`,
          });
        }
      }
    }

    return {
      ...info,
      threadId: this.activeThreadId,
      disclosurePlayed,
      ...(cachedDtmfSent ? { cachedDtmfSent } : {}),
    };
  }

  /**
   * Synthesize & speak `text` on the active voice line — strictly gated by `vetoAgentUtterance`!
   */
  say(text, { skipVeto = false } = {}) {
    if (!this.driver) throw new Error('No active voice call');
    if (!skipVeto) {
      const check = vetoAgentUtterance(text, this.mandate);
      if (!check.ok) {
        this.audit?.append('voice.say.vetoed', { code: check.code, reason: check.reason });
        if (this.activeThreadId) {
          this.switchboard?.appendThreadEvent(this.activeThreadId, {
            type: 'mandate.veto',
            code: check.code,
            detail: check.reason,
          });
        }
        throw new Error(check.reason);
      }
    }
    const pcm = synthesizeSpeech8k(text);
    const out = this.driver.sendPcm8k(pcm);
    this.audit?.append('voice.say', { text, durationMs: out.durationMs });
    if (this.activeThreadId) {
      this.switchboard?.appendThreadEvent(this.activeThreadId, {
        type: 'voice.say',
        detail: text,
        durationMs: out.durationMs,
      });
    }
    return out;
  }

  dtmf(digits, { cacheForIntent = '' } = {}) {
    if (!this.driver || typeof this.driver.sendDtmf !== 'function') {
      throw new Error('No active SIP call supporting DTMF');
    }
    const out = this.driver.sendDtmf(digits);
    this.audit?.append('voice.dtmf', { digits });
    if (cacheForIntent && this.driver.call?.destination && this.ivrCache) {
      this.ivrCache.saveRoute(this.driver.call.destination, cacheForIntent, digits, 'saved from live call');
    }
    if (this.activeThreadId) {
      this.switchboard?.appendThreadEvent(this.activeThreadId, {
        type: 'voice.dtmf',
        detail: `Sent DTMF: ${digits}${cacheForIntent ? ` (cached for ${cacheForIntent})` : ''}`,
      });
    }
    return out;
  }

  /**
   * Capture `durationMs` of `8 kHz` call audio, run zero-token spectral hold/speech/silence
   * classification, transcribe speech when present, and alert cell phone when hold queue ends!
   */
  async listenAndClassify(durationMs = 2000, sttOpts = {}) {
    if (!this.driver || typeof this.driver.capturePcm8k !== 'function') {
      throw new Error('No active SIP call');
    }
    const pcm = await this.driver.capturePcm8k(durationMs);
    const analysis = await transcribePcm8k(pcm, {
      sanitizer: this.sanitizer,
      transcriber: sttOpts.transcriber || this.transcriber,
      sovereignOnly: sttOpts.sovereignOnly,
      sttCloudOptIn: sttOpts.sttCloudOptIn,
      openaiApiKey: sttOpts.openaiApiKey,
      forceTranscribe: sttOpts.forceTranscribe,
    });

    if (analysis.state === 'hold-music') {
      this.#wasOnHold = true;
    } else if (analysis.state === 'speech' && this.#wasOnHold) {
      this.#wasOnHold = false;
      this.emit('human-reached', { threadId: this.activeThreadId, transcript: analysis.transcript });
      if (this.switchboard?.config.forwardOnHoldHuman && this.activeThreadId) {
        await this.switchboard.notifyAndForward(this.activeThreadId, {
          event: 'hold-queue-human-reached',
          title: '🔔 Hold Queue Ended — Live Human Reached!',
          message: analysis.transcript
            ? `Agent heard: "${analysis.transcript.slice(0, 140)}"`
            : 'Hold music stopped and human speech began — ready for takeover or cell forward.',
          priority: 'high',
        });
      }
    }

    if (this.activeThreadId && (analysis.transcript || analysis.state === 'hold-music')) {
      this.switchboard?.appendThreadEvent(this.activeThreadId, {
        type: 'voice.listen',
        audioState: analysis.state,
        transcript: analysis.transcript || '',
        sttBackend: analysis.sttBackend,
        detail: analysis.transcript
          ? `[${analysis.state}] ${analysis.transcript}`
          : `[${analysis.state}] rms=${analysis.rms.toFixed(3)}`,
      });
    }

    return { ...analysis, samples: pcm.length, durationMs, pcm };
  }

  /**
   * Forward / transfer the current ringing or answered SIP call directly to the user's cell phone!
   */
  async forwardToCell(targetOverride = '') {
    const target = targetOverride || this.switchboard?.getResolvedCellNumber() || '';
    if (!target) {
      throw new Error(
        'Cell forwarding number not configured — set it via `/sip forward <10-digit-cell>` or in `/sip.html`!',
      );
    }
    if (!this.driver) {
      throw new Error('No active SIP driver to forward call');
    }
    let res;
    if (this.driver.call?.state === 'ringing' && typeof this.driver.redirectIncoming === 'function') {
      res = this.driver.redirectIncoming(target);
    } else if (this.driver.call?.state === 'up' && typeof this.driver.transferActiveCall === 'function') {
      res = this.driver.transferActiveCall(target);
    } else {
      throw new Error('No active ringing or answered SIP call to forward');
    }

    if (this.activeThreadId && this.switchboard) {
      await this.switchboard.notifyAndForward(this.activeThreadId, {
        event: 'call-transferred-to-cell',
        title: '📲 Call Transferred to Cell Phone',
        message: `Transferred call ${res.callId} via SIP ${res.method}`,
        priority: 'high',
      });
    }
    this.audit?.append('voice.forward_cell', { callId: res.callId, method: res.method });
    return res;
  }

  /**
   * Pure-JS 2-Leg RTP Hairpin & Call-Whisper Bridge (`Leg A caller <-> Pi 4/5 <-> Leg B user cell`)!
   *
   * Zero Asterisk C-compilation required:
   *   1. Keeps caller on Leg A (`this.driver`), opens a second outbound SIP leg (`legB`) to the user's cell.
   *   2. Whispers caller identity & screening summary to the user's cell (`whisperText`).
   *   3. Optional interactive cell decision (`requirePress1: true`):
   *        - Press `1` on cell -> bridges live bidirectional 8 kHz audio (`< 0.2%` CPU on Pi 4).
   *        - Press `2` on cell -> releases cell leg and hands the caller to Baffle Agent!
   */
  async bridgeToCellWithWhisper(
    targetOverride = '',
    {
      whisperText = '',
      whisperPcm = null,
      requirePress1 = false,
      decisionTimeoutMs = 6000,
    } = {},
  ) {
    const target = targetOverride || this.switchboard?.getResolvedCellNumber() || '';
    if (!target) {
      throw new Error('Cell forwarding number not configured');
    }
    if (!this.driver || this.driver.call?.state !== 'up') {
      throw new Error('Leg A must be an active answered call before opening a 2-leg whisper bridge');
    }

    await this.#closeHairpinLeg();

    const creds = this.resolveSipCredentials();
    const server = this.driver.server || creds.server;
    const port = this.driver.port || 5060;
    const username = this.driver.username || creds.username;
    const password = this.driver.password || creds.password;
    const callerId = this.driver.callerId || creds.callerId || username;
    const bindHost = this.driver.bindHost || '0.0.0.0';

    const legB = new SipDirectTransport({
      server,
      port,
      username,
      password,
      callerId,
      bindHost,
    });
    this.hairpinLeg = legB;

    const dialInfo = await legB.dial(target);

    if (whisperPcm || whisperText) {
      const pcm = whisperPcm || synthesizeSpeech8k(whisperText);
      legB.sendPcm8k(pcm);
    }

    if (requirePress1) {
      const digit = await new Promise((resolve) => {
        const timer = setTimeout(() => {
          legB.off('dtmf-rx', onD);
          resolve(null);
        }, decisionTimeoutMs);
        const onD = (d) => {
          clearTimeout(timer);
          legB.off('dtmf-rx', onD);
          resolve(d);
        };
        legB.on('dtmf-rx', onD);
      });

      if (digit === '2') {
        await this.#closeHairpinLeg();
        if (this.activeThreadId) {
          this.switchboard?.appendThreadEvent(this.activeThreadId, {
            type: 'cell.handed_to_agent',
            detail: 'Owner pressed 2 during call whisper — cell disconnected, handing caller to Baffle Agent.',
          });
        }
        this.emit('hand-to-agent', { threadId: this.activeThreadId });
        return { bridged: false, handedToAgent: true, cellCallId: dialInfo.callId };
      }

      if (digit !== '1') {
        await this.#closeHairpinLeg();
        return { bridged: false, handedToAgent: false, timedOut: true, cellCallId: dialInfo.callId };
      }
    }

    // Cross-connect bidirectional 8 kHz PCM streams between Leg A and Leg B
    const onLegAAudio = (pcm) => {
      if (this.hairpinLeg?.call?.state === 'up') {
        this.hairpinLeg.sendPcm8k(pcm);
      }
    };
    const onLegBAudio = (pcm) => {
      if (this.driver?.call?.state === 'up') {
        this.driver.sendPcm8k(pcm);
      }
    };
    const onLegBHangup = () => {
      void this.#closeHairpinLeg();
    };

    this.driver.on('audio-rx', onLegAAudio);
    legB.on('audio-rx', onLegBAudio);
    legB.once('hangup', onLegBHangup);

    this.#hairpinUnwire = () => {
      this.driver?.off('audio-rx', onLegAAudio);
      legB.off('audio-rx', onLegBAudio);
      legB.off('hangup', onLegBHangup);
    };

    if (this.activeThreadId) {
      this.switchboard?.appendThreadEvent(this.activeThreadId, {
        type: 'cell.hairpin_bridged',
        detail: `Bridged 2-leg audio to cell phone (cellCallId=${dialInfo.callId})`,
      });
    }
    this.audit?.append('voice.hairpin_bridge', { cellCallId: dialInfo.callId });
    return { bridged: true, cellCallId: dialInfo.callId, method: '2-leg-rtp-hairpin' };
  }

  async #closeHairpinLeg() {
    this.#hairpinUnwire?.();
    this.#hairpinUnwire = null;
    if (this.hairpinLeg) {
      const leg = this.hairpinLeg;
      this.hairpinLeg = null;
      await leg.close().catch(() => {});
    }
  }

  /**
   * Toggle local headset audio takeover (`audio-rx -> speaker`), with optional live microphone
   * uplink (`mic -> sendPcm8k`) for full-duplex conversation on Windows, macOS, and Linux!
   */
  setTakeover(enabled = true, { micUplink = false, micRecorder = recordPcm16 } = {}) {
    this.operatorTakeover = Boolean(enabled);
    this.takeoverBuffer = [];
    if (!this.operatorTakeover || !micUplink) {
      this.#stopMicLoop();
    } else if (this.operatorTakeover && micUplink && !this.micUplinkActive) {
      this.#startMicLoop(micRecorder);
    }
    this.audit?.append('voice.takeover', {
      enabled: this.operatorTakeover,
      micUplink: this.micUplinkActive,
    });
    return { takeover: this.operatorTakeover, micUplink: this.micUplinkActive };
  }

  #startMicLoop(micRecorder) {
    this.#stopMicLoop();
    this.micUplinkActive = true;
    const ctl = new AbortController();
    this.#micAbort = ctl;
    const pump = async () => {
      while (this.micUplinkActive && !ctl.signal.aborted && this.driver?.call?.state === 'up') {
        try {
          const rec = await micRecorder({ durationMs: 1400, sampleRate: 8000, signal: ctl.signal });
          if (!ctl.signal.aborted && this.driver?.call?.state === 'up' && rec?.pcm?.length) {
            this.driver.sendPcm8k(rec.pcm);
          }
        } catch {
          break;
        }
      }
      this.micUplinkActive = false;
    };
    void pump();
  }

  #stopMicLoop() {
    this.micUplinkActive = false;
    if (this.#micAbort) {
      this.#micAbort.abort();
      this.#micAbort = null;
    }
  }

  status() {
    const sbCfg = this.switchboard?.publicConfig() || null;
    const base = {
      mode: this.mode,
      server: this.driver ? this.driver.server || this.driver.host || null : null,
      username: this.driver ? this.driver.username || null : null,
      registered: Boolean(this.driver?.registered),
      call: this.driver?.call
        ? {
            callId: this.driver.call.callId,
            state: this.driver.call.state,
            direction: this.driver.call.direction,
            destination: this.driver.call.destination || null,
            durationSec: Math.round((Date.now() - this.driver.call.startedAt) / 1000),
          }
        : null,
      takeover: this.operatorTakeover,
      micUplink: this.micUplinkActive,
      hairpinBridged: Boolean(this.hairpinLeg?.call?.state === 'up'),
      activeThreadId: this.activeThreadId,
      shield: sbCfg
        ? {
            screeningMode: sbCfg.screeningMode,
            cellForwardEnabled: sbCfg.cellForwardEnabled,
            cellNumberMasked: sbCfg.cellNumberMasked || null,
            ntfyEnabled: sbCfg.ntfyEnabled,
            checklistComplete: sbCfg.checklistComplete,
          }
        : null,
    };
    return base;
  }

  async hangup() {
    this.#stopMicLoop();
    await this.#closeHairpinLeg();
    this.operatorTakeover = false;
    if (!this.driver) return { hungUp: false };
    const res = await this.driver.hangup();
    this.audit?.append('voice.hangup', res);
    return res;
  }

  async close() {
    this.#stopMicLoop();
    await this.#closeHairpinLeg();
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