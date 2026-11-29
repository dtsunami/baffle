/**
 * Cross-Platform OS Audio & Bluetooth Device Abstraction (`src/audio/devices.js`).
 *
 * Zero `node-gyp`! Uses FFmpeg (`dshow` / PowerShell CoreAudio on Windows, `avfoundation` on
 * macOS, `pulse` / `alsa` on Linux / Raspberry Pi) + `ffplay` / OS native wave playback to
 * route 16-bit signed mono PCM directly to/from any paired Bluetooth speaker (`DCR010`,
 * AirPods, headset) or local mic.
 */
import { spawn, execFileSync } from 'node:child_process';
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
export function hasBinary(bin, { args = ['-version'], timeoutMs = 3000, noCache = false } = {}) {
  const key = `${bin}:${args.join(' ')}`;
  if (!noCache && _binaryProbeCache.get(key) === true) return true;
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      execFileSync(bin, args, { stdio: 'ignore', timeout: timeoutMs, windowsHide: true });
      _binaryProbeCache.set(key, true);
      return true;
    } catch (err) {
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
  if (/microphone|mic\b|array|headset|webcam|usb\s*audio/i.test(s)) {
    score += 40;
  }
  if (/realtek|intel\s*smart\s*sound|apple|rode|yeti|shure|focusrite|scarlett|logitech/i.test(s)) {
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
        const res = spawnSyncStderr('ffmpeg', ['-hide_banner', '-f', 'avfoundation', '-list_devices', 'true', '-i', '""']);
        let inAudio = false;
        for (const line of res.split('\n')) {
          if (line.includes('AVFoundation audio devices')) inAudio = true;
          else if (inAudio) {
            const m = /\[(\d+)\]\s+(.+)$/.exec(line.trim());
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

function spawnSyncStderr(bin, args) {
  try {
    execFileSync(bin, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 4000, windowsHide: true });
    return '';
  } catch (err) {
    return String(err?.stderr || '');
  }
}

/**
 * Play 16-bit mono PCM out of the OS speaker / paired Bluetooth device (`bt:default`, etc.).
 * Writes an ephemeral WAV in `os.tmpdir()` and unlinks it immediately on completion (ephemeral invariant).
 */
export async function playPcm16(pcm16, { sampleRate = 16000, device = 'default', signal } = {}) {
  const wav = pcm16ToWavBuffer(pcm16, sampleRate);
  const tmpFile = path.join(os.tmpdir(), `baffle-audio-${crypto.randomBytes(6).toString('hex')}.wav`);
  fs.writeFileSync(tmpFile, wav, { mode: 0o600 });

  try {
    if (hasBinary('ffplay')) {
      await runPlayer('ffplay', ['-nodisp', '-autoexit', '-loglevel', 'quiet', tmpFile], signal);
      return { played: true, backend: 'ffplay', device, durationMs: Math.round((pcm16.length / sampleRate) * 1000) };
    }
    if (process.platform === 'darwin') {
      await runPlayer('afplay', [tmpFile], signal);
      return { played: true, backend: 'afplay', device, durationMs: Math.round((pcm16.length / sampleRate) * 1000) };
    }
    if (process.platform === 'linux') {
      await runPlayer('aplay', ['-q', tmpFile], signal);
      return { played: true, backend: 'aplay', device, durationMs: Math.round((pcm16.length / sampleRate) * 1000) };
    }
    if (process.platform === 'win32') {
      // Built-in Windows SoundPlayer fallback if ffplay isn't in PATH
      const psCmd = `(New-Object Media.SoundPlayer '${tmpFile.replace(/'/g, "''")}').PlaySync()`;
      await runPlayer('powershell', ['-NoProfile', '-NonInteractive', '-Command', psCmd], signal);
      return { played: true, backend: 'win-soundplayer', device, durationMs: Math.round((pcm16.length / sampleRate) * 1000) };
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

function runPlayer(bin, args, signal) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: 'ignore', windowsHide: true });
    const onAbort = () => child.kill('SIGTERM');
    signal?.addEventListener('abort', onAbort, { once: true });
    child.on('error', (err) => {
      signal?.removeEventListener('abort', onAbort);
      reject(err);
    });
    child.on('close', (code) => {
      signal?.removeEventListener('abort', onAbort);
      if (code === 0 || signal?.aborted) resolve();
      else reject(new Error(`${bin} exited with code ${code}`));
    });
  });
}