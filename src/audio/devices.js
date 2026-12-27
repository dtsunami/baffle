/**
 * Cross-Platform OS Audio & Bluetooth Device Abstraction (`src/audio/devices.js`).
 *
 * Zero `node-gyp`! Uses FFmpeg (`dshow` / PowerShell CoreAudio on Windows, `avfoundation` on
 * macOS, `pulse` / `alsa` on Linux / Raspberry Pi) + `ffplay` / OS native wave playback to
 * route 16-bit signed mono PCM directly to/from any paired Bluetooth speaker (`DCR010`,
 * AirPods, headset) or local mic.
 */
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';

/** @type {Map<string, boolean>} */
const _binaryProbeCache = new Map();

/**
 * Probe whether an executable is runnable, retrying once on timeout, and memoizing positive hits
 * so `playPcm16` / `recordPcm16` never burn 200-3000ms spawning `ffplay -version` inside a
 * tight acoustic RX window!
 *
 * Why the retry: a cold FIRST spawn on Windows (Defender scanning a fresh WinGet package)
 * can exceed the 3 s budget while every subsequent spawn finishes in ~40 ms. That produced a
 * false `ffplay=no` from `baffle doctor` on a machine where playback worked perfectly, so a
 * timeout is now treated as "unknown, try again" rather than as "absent".
 */
export function hasBinary(
  bin,
  { args = ['-version'], timeoutMs = 3000, noCache = false, allowHelpExit = false } = {},
) {
  const key = `${bin}:${args.join(' ')}:${allowHelpExit ? 'h' : '0'}`;
  if (!noCache && _binaryProbeCache.get(key) === true) return true;
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      execFileSync(bin, args, { stdio: 'ignore', timeout: timeoutMs, windowsHide: true });
      _binaryProbeCache.set(key, true);
      return true;
    } catch (err) {
      // Tools like macOS `/usr/bin/afplay -h` print help and exit 255 with no zero-exit flag.
      if (allowHelpExit && typeof err?.status === 'number' && !err?.code && !err?.signal) {
        _binaryProbeCache.set(key, true);
        return true;
      }
      // ENOENT / EACCES: genuinely not present — no point retrying.
      if (err?.code !== 'ETIMEDOUT' && err?.signal !== 'SIGTERM') return false;
      // Timeout on the last attempt: report absent rather than hanging a doctor run.
      if (attempt === 2) return false;
    }
  }
  return false;
}

/**
 * Build a standard RIFF WAVE Buffer from 16-bit signed mono PCM samples (`Int16Array`).
 */
export function pcm16ToWavBuffer(pcm16, sampleRate = 16000) {
  const dataBytes = pcm16.length * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16); // PCM chunk size
  buf.writeUInt16LE(1, 20);  // format = 1 (PCM)
  buf.writeUInt16LE(1, 22);  // channels = 1 (mono)
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28); // byte rate
  buf.writeUInt16LE(2, 32);  // block align
  buf.writeUInt16LE(16, 34); // bits per sample
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < pcm16.length; i++) {
    buf.writeInt16LE(pcm16[i], 44 + i * 2);
  }
  return buf;
}

/**
 * Parse a 16-bit mono WAV Buffer back into `{pcm: Int16Array, sampleRate: number}`.
 */
export function wavBufferToPcm16(wavBuf) {
  const buf = Buffer.from(wavBuf);
  if (buf.length < 44 || buf.toString('ascii', 0, 4) !== 'RIFF') {
    throw new Error('Invalid RIFF WAV buffer');
  }
  const sampleRate = buf.readUInt32LE(24);
  let offset = 12;
  while (offset + 8 <= buf.length) {
    const id = buf.toString('ascii', offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    if (id === 'data') {
      const dataStart = offset + 8;
      const samples = Math.floor(Math.min(size, buf.length - dataStart) / 2);
      const pcm = new Int16Array(samples);
      for (let i = 0; i < samples; i++) {
        pcm[i] = buf.readInt16LE(dataStart + i * 2);
      }
      return { pcm, sampleRate };
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error('WAV buffer missing data chunk');
}

let _cachedWinDshowDevs = null;

/**
 * Score a Windows DirectShow audio input name so real physical microphones (`Microphone Array`,
 * `USB Microphone`, `Headset Microphone`) ALWAYS rank ahead of silent virtual loopback/mixer traps
 * (`Stereo Mix`, `VB-Audio`, `Steam Streaming`, `NVIDIA Broadcast`, `Virtual Audio`)!
 */
export function rankAudioInputName(name) {
  const s = String(name || '').toLowerCase();
  let score = 0;
  if (/stereo\s*mix|what\s*u\s*hear|loopback|vb-audio|cable\s*output|voicemeeter|virtual|steam\s*streaming|oculus|line\s*in/i.test(s)) {
    score -= 100;
  }
  // Virtual / camera-companion DirectShow wrappers (`OBSBOT Tiny ... Audio`, `NVIDIA Broadcast`) can
  // stall DirectShow graph start when the camera stream is idle, whereas native hardware USB/motherboard
  // audio endpoints (`Realtek`, `Microphone Array`, `Headset`, `Saffire`, `Scarlett`, `Yeti`, `Rode`) open immediately!
  if (/obsbot|nvidia\s*broadcast|elgato\s*virtual/i.test(s)) {
    score -= 35;
  }
  if (/array|headset|yeti|rode|shure|realtek|intel\s*smart\s*sound/i.test(s)) {
    score += 25;
  }
  if (/microphone|mic\b|usb\s*audio/i.test(s)) {
    score += 40;
  }
  if (/apple|focusrite|scarlett|saffire|logitech/i.test(s)) {
    score += 15;
  }
  return score;
}

/**
 * Enumerate OS audio input/output devices across Windows (`dshow` + WASAPI), macOS (`avfoundation`),
 * and Linux/Pi (`pactl` / `aplay -l`). Memoizes Windows DirectShow enumeration so `recordPcm16`
 * opens the mic with zero pre-spawn delay!
 */
export function listAudioDevices({ refresh = false } = {}) {
  const platform = process.platform;
  const devices = [
    { id: 'default', kind: 'both', name: 'System Default Audio / Paired Bluetooth Output', platform },
    { id: 'bt:default', kind: 'output', name: 'Default Paired Bluetooth / System Speaker', platform },
  ];

  try {
    if (platform === 'win32') {
      if (!refresh && _cachedWinDshowDevs) {
        devices.push(..._cachedWinDshowDevs);
      } else if (hasBinary('ffmpeg')) {
        const res = spawnSyncStderr('ffmpeg', ['-hide_banner', '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy']);
        const matches = res.matchAll(/"([^"]+)"\s+\((audio)\)/gi);
        const found = [];
        for (const m of matches) {
          found.push({ id: `dshow:${m[1]}`, kind: 'input', name: m[1], platform });
        }
        found.sort((a, b) => rankAudioInputName(b.name) - rankAudioInputName(a.name));
        if (found.length > 0) _cachedWinDshowDevs = found;
        devices.push(...found);
      }
    } else if (platform === 'darwin') {
      if (hasBinary('ffmpeg')) {
        const res = spawnSyncStderr('ffmpeg', ['-hide_banner', '-f', 'avfoundation', '-list_devices', 'true', '-i', '']);
        let inAudio = false;
        for (const line of res.split('\n')) {
          if (line.includes('AVFoundation audio devices')) inAudio = true;
          else if (inAudio) {
            const m = /\]\s+\[(\d+)\]\s+(.+)$/.exec(line.trim()) || /^\[(\d+)\]\s+(.+)$/.exec(line.trim());
            if (m) devices.push({ id: `avf:${m[1]}`, kind: 'input', name: m[2], platform });
          }
        }
      }
    } else {
      // Linux / Raspberry Pi OS (PipeWire / PulseAudio / ALSA)
      try {
        const sinks = execFileSync('pactl', ['list', 'short', 'sinks'], { encoding: 'utf8', timeout: 2000 });
        for (const line of sinks.split('\n').filter(Boolean)) {
          const parts = line.split('\t');
          if (parts[1]) devices.push({ id: `pulse:${parts[1]}`, kind: 'output', name: parts[1], platform });
        }
      } catch {
        /* fall through to ALSA */
      }
    }
  } catch {
    /* keep default fallback entries */
  }

  return devices;
}

/**
 * FFmpeg 8/9+ exits `0` on `-list_devices true -f dshow -i dummy` while still printing the
 * DirectShow device table to `stderr`! Using `spawnSync` (instead of `execFileSync` try/catch)
 * captures `stderr` regardless of whether FFmpeg exits `0` or `1`!
 */
function spawnSyncStderr(bin, args) {
  const res = spawnSync(bin, args, {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 4000,
    windowsHide: true,
  });
  return String(res?.stderr || '') + (res?.stdout ? '\n' + String(res.stdout) : '');
}

/**
 * Build a clean 48 kHz 2-channel stereo RIFF WAVE Buffer using a 24-tap windowed-sinc (`fc = 7.2 kHz`)
 * polyphase upsampler (`16 kHz -> 48 kHz` exact 3x integer ratio, duplicated identically onto `FL` + `FR`).
 *
 * Why this fixes BOTH problems we hit on Windows USB interfaces (`Saffire 6USB2.0` 4ch @ 44.1 kHz):
 *   1. Stereo (`channels = 2`, `FL = FR`) plays out of main monitors/headphones on 4-channel ASIO/WASAPI
 *      interfaces instead of routing mono (`FC`) to unplugged rear RCA channel #3!
 *   2. Feeding pre-filtered 48 kHz stereo via `ffplay` WASAPI avoids WinMM `Media.SoundPlayer`'s
 *      unfiltered `16000 -> 44100 Hz` linear-interpolation alias distortion (`magicDist=8/32` at `-26dBFS`)
 *      AND launches in ~60ms instead of PowerShell's ~800ms cold startup!
 */
export function pcm16ToStereo48kWavBuffer(pcm16, srcRate = 16000) {
  if (srcRate !== 16000) {
    // Generic stereo duplicate at `srcRate`
    const n = pcm16.length;
    const dataBytes = n * 4;
    const buf = Buffer.alloc(44 + dataBytes);
    buf.write('RIFF', 0);
    buf.writeUInt32LE(36 + dataBytes, 4);
    buf.write('WAVE', 8);
    buf.write('fmt ', 12);
    buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(1, 20);
    buf.writeUInt16LE(2, 22);
    buf.writeUInt32LE(srcRate, 24);
    buf.writeUInt32LE(srcRate * 4, 28);
    buf.writeUInt16LE(4, 32);
    buf.writeUInt16LE(16, 34);
    buf.write('data', 36);
    buf.writeUInt32LE(dataBytes, 40);
    for (let i = 0; i < n; i++) {
      const s = pcm16[i];
      buf.writeInt16LE(s, 44 + i * 4);
      buf.writeInt16LE(s, 46 + i * 4);
    }
    return buf;
  }

  // Exact 3x polyphase Hann-windowed sinc (`L = 3`, `8` input taps per phase, cutoff `0.9 * Nyquist_16k`)
  const nIn = pcm16.length;
  const nOut = nIn * 3;
  const halfTaps = 6;
  const phases = [0, 1 / 3, 2 / 3].map((frac) => {
    const coeffs = new Float32Array(halfTaps * 2);
    let sum = 0;
    for (let k = -halfTaps + 1, idx = 0; k <= halfTaps; k++, idx++) {
      const x = k - frac;
      const sinc = Math.abs(x) < 1e-7 ? 1 : Math.sin(Math.PI * 0.92 * x) / (Math.PI * 0.92 * x);
      const win = 0.5 + 0.5 * Math.cos((Math.PI * x) / halfTaps);
      const w = sinc * win;
      coeffs[idx] = w;
      sum += w;
    }
    for (let i = 0; i < coeffs.length; i++) coeffs[i] /= sum;
    return coeffs;
  });

  const dstRate = 48000;
  const dataBytes = nOut * 4; // 2 channels * 2 bytes
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22); // Stereo FL + FR!
  buf.writeUInt32LE(dstRate, 24);
  buf.writeUInt32LE(dstRate * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);

  let byteOff = 44;
  for (let i = 0; i < nIn; i++) {
    for (let p = 0; p < 3; p++) {
      const c = phases[p];
      let acc = 0;
      for (let k = -halfTaps + 1, idx = 0; k <= halfTaps; k++, idx++) {
        let srcIdx = i - k;
        if (srcIdx < 0) srcIdx = 0;
        else if (srcIdx >= nIn) srcIdx = nIn - 1;
        acc += pcm16[srcIdx] * c[idx];
      }
      const s = Math.max(-32768, Math.min(32767, Math.round(acc)));
      buf.writeInt16LE(s, byteOff);
      buf.writeInt16LE(s, byteOff + 2);
      byteOff += 4;
    }
  }
  return buf;
}

export async function playPcm16(pcm16, { sampleRate = 16000, device = 'default', signal } = {}) {
  // Write bandlimited 48 kHz FL+FR stereo WAV so multi-channel interfaces (`Saffire 6USB2.0`, `Scarlett`)
  // play out of main monitors/headphones AND avoid WinMM 16k->44.1k linear resampling distortion!
  const wav = pcm16ToStereo48kWavBuffer(pcm16, sampleRate);
  const tmpFile = path.join(os.tmpdir(), `baffle-audio-${crypto.randomBytes(6).toString('hex')}.wav`);
  fs.writeFileSync(tmpFile, wav, { mode: 0o600 });
  const durationMs = Math.round((pcm16.length / sampleRate) * 1000);

  try {
    if (hasBinary('ffplay')) {
      try {
        // Default SDL2 WASAPI backend plays 48 kHz FL+FR stereo cleanly across 2.0 and 4.0 USB interfaces
        // (`ch:2 -> ch:4 chl:4.0`). Note: `SDL_AUDIODRIVER=directsound` fails silently (`exit 0` in <200ms
        // with `CreateSoundBuffer: Unsupported audio format 0x88780064`) on 4-channel Focusrite/USB interfaces!
        const t0 = Date.now();
        await runPlayer('ffplay', ['-nodisp', '-autoexit', '-loglevel', 'error', tmpFile], signal);
        const elapsed = Date.now() - t0;
        if (!signal?.aborted && durationMs >= 500 && elapsed < durationMs * 0.4) {
          throw new Error(`ffplay exited prematurely (${elapsed}ms < ${durationMs}ms)`);
        }
        return {
          played: true,
          backend: process.platform === 'win32' ? 'ffplay-wasapi-stereo48k' : 'ffplay-stereo48k',
          device,
          durationMs,
        };
      } catch (ffErr) {
        if (signal?.aborted || process.platform !== 'win32') throw ffErr;
        // Fall through to Windows SoundPlayer if ffplay audio device open failed
      }
    }
    if (process.platform === 'win32') {
      const psCmd = `(New-Object Media.SoundPlayer '${tmpFile.replace(/'/g, "''")}').PlaySync()`;
      await runPlayer('powershell', ['-NoProfile', '-NonInteractive', '-Command', psCmd], signal);
      return { played: true, backend: 'win-soundplayer-stereo48k', device, durationMs };
    }
    if (process.platform === 'darwin') {
      await runPlayer('afplay', [tmpFile], signal);
      return { played: true, backend: 'afplay', device, durationMs };
    }
    if (process.platform === 'linux') {
      await runPlayer('aplay', ['-q', tmpFile], signal);
      return { played: true, backend: 'aplay', device, durationMs };
    }
    throw new Error('No audio playback helper found (install ffmpeg/ffplay)');
  } finally {
    try {
      fs.unlinkSync(tmpFile);
    } catch {
      /* unlinked */
    }
  }
}

function runPlayer(bin, args, signal, env = process.env) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true, env });
    let stderr = '';
    child.stderr?.on('data', (d) => {
      stderr += d.toString();
    });
    const onAbort = () => child.kill('SIGTERM');
    signal?.addEventListener('abort', onAbort, { once: true });
    child.on('error', (err) => {
      signal?.removeEventListener('abort', onAbort);
      reject(err);
    });
    child.on('close', (code) => {
      signal?.removeEventListener('abort', onAbort);
      if (signal?.aborted) {
        resolve();
      } else if (code === 0 && !/audio open failed|Failed to open file/i.test(stderr)) {
        resolve();
      } else {
        const detail = stderr.trim().slice(-240);
        reject(new Error(`${bin} failed (code ${code})${detail ? `: ${detail}` : ''}`));
      }
    });
  });
}