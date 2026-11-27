/**
 * Cross-Platform Microphone PCM16 Capture (`src/audio/capture.js`).
 *
 * Captures `16 kHz` (or `8 kHz`) signed 16-bit mono PCM for a bounded `durationMs`
 * across Windows (`dshow`), macOS (`avfoundation`), and Linux/Raspberry Pi (`pulse` / `alsa`)
 * using FFmpeg / `arecord` into an ephemeral `os.tmpdir()` WAV that is immediately unlinked.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { hasBinary, listAudioDevices, wavBufferToPcm16 } from './devices.js';

/**
 * Record `durationMs` of 16-bit mono PCM from the microphone.
 *
 * @param {{durationMs?: number, sampleRate?: number, device?: string, signal?: AbortSignal}} [opts]
 * @returns {Promise<{pcm: Int16Array, sampleRate: number, backend: string}>}
 */
export async function recordPcm16(opts = {}) {
  const durationSec = Math.max(0.5, (opts.durationMs || 4000) / 1000);
  const sampleRate = opts.sampleRate || 16000;
  const tmpFile = path.join(os.tmpdir(), `baffle-rec-${crypto.randomBytes(6).toString('hex')}.wav`);

  try {
    if (process.platform === 'linux' && hasBinary('arecord') && !hasBinary('ffmpeg')) {
      await runRecorder(
        'arecord',
        ['-q', '-f', 'S16_LE', '-c', '1', '-r', String(sampleRate), '-d', String(Math.ceil(durationSec)), tmpFile],
        opts.signal,
      );
      const parsed = wavBufferToPcm16(fs.readFileSync(tmpFile));
      return { pcm: parsed.pcm, sampleRate: parsed.sampleRate, backend: 'arecord' };
    }

    if (!hasBinary('ffmpeg')) {
      throw new Error('Microphone capture requires `ffmpeg` on PATH');
    }

    let inputArgs;
    if (process.platform === 'win32') {
      const devs = listAudioDevices().filter((d) => d.id.startsWith('dshow:'));
      const chosen = opts.device?.startsWith('dshow:')
        ? opts.device.slice(6)
        : devs[0]?.name;
      if (!chosen) {
        throw new Error('No DirectShow microphone detected on Windows');
      }
      inputArgs = ['-f', 'dshow', '-i', `audio=${chosen}`];
    } else if (process.platform === 'darwin') {
      const idx = opts.device?.startsWith('avf:') ? opts.device.slice(4) : '0';
      inputArgs = ['-f', 'avfoundation', '-i', `:${idx}`];
    } else {
      inputArgs = ['-f', 'pulse', '-i', opts.device?.startsWith('pulse:') ? opts.device.slice(6) : 'default'];
    }

    const args = [
      '-hide_banner',
      '-loglevel',
      'error',
      ...inputArgs,
      '-t',
      durationSec.toFixed(2),
      '-ac',
      '1',
      '-ar',
      String(sampleRate),
      '-c:a',
      'pcm_s16le',
      '-y',
      tmpFile,
    ];
    await runRecorder('ffmpeg', args, opts.signal);
    const parsed = wavBufferToPcm16(fs.readFileSync(tmpFile));
    return { pcm: parsed.pcm, sampleRate: parsed.sampleRate, backend: 'ffmpeg' };
  } finally {
    try {
      if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);
    } catch {
      /* cleaned */
    }
  }
}

function runRecorder(bin, args, signal) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
    let stderr = '';
    child.stderr.on('data', (d) => {
      stderr += d.toString();
    });
    const onAbort = () => child.kill('SIGTERM');
    signal?.addEventListener('abort', onAbort, { once: true });
    child.on('error', (e) => {
      signal?.removeEventListener('abort', onAbort);
      reject(e);
    });
    child.on('close', (code) => {
      signal?.removeEventListener('abort', onAbort);
      if (code === 0 || signal?.aborted) resolve();
      else reject(new Error(`${bin} capture failed (${code}): ${stderr.trim()}`));
    });
  });
}