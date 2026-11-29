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
    let chosenDeviceLabel = 'default';
    if (process.platform === 'win32') {
      const devs = listAudioDevices().filter((d) => d.id.startsWith('dshow:'));
      const chosen = opts.device?.startsWith('dshow:')
        ? opts.device.slice(6)
        : devs[0]?.name;
      if (!chosen) {
        throw new Error('No DirectShow microphone detected on Windows');
      }
      chosenDeviceLabel = `dshow:${chosen}`;
      inputArgs = ['-f', 'dshow', '-audio_buffer_size', '50', '-i', `audio=${chosen}`];
    } else if (process.platform === 'darwin') {
      const idx = opts.device?.startsWith('avf:') ? opts.device.slice(4) : '0';
      chosenDeviceLabel = `avf:${idx}`;
      inputArgs = ['-f', 'avfoundation', '-i', `:${idx}`];
    } else {
      const pDev = opts.device?.startsWith('pulse:') ? opts.device.slice(6) : 'default';
      chosenDeviceLabel = `pulse:${pDev}`;
      inputArgs = ['-f', 'pulse', '-i', pDev];
    }

    // Use `-loglevel info` so FFmpeg emits `Press [q] to stop` the exact millisecond the hardware
    // DirectShow / AVFoundation / PulseAudio ADC begins capturing samples (`opts.onCaptureLive`)!
    const args = [
      '-hide_banner',
      '-loglevel',
      'info',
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
    await runRecorder('ffmpeg', args, opts.signal, opts.onCaptureLive);
    const parsed = wavBufferToPcm16(fs.readFileSync(tmpFile));
    return { pcm: parsed.pcm, sampleRate: parsed.sampleRate, backend: 'ffmpeg', device: chosenDeviceLabel };
  } finally {
    try {
      if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);
    } catch {
      /* cleaned */
    }
  }
}

function runRecorder(bin, args, signal, onCaptureLive) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
    let stderr = '';
    let notifiedLive = false;
    const fireLive = () => {
      if (notifiedLive) return;
      notifiedLive = true;
      try {
        onCaptureLive?.();
      } catch {
        /* ignore */
      }
    };
    // Safety fallback for `arecord` (`-q` emits no stderr until completion)
    const fallbackTimer = onCaptureLive ? setTimeout(fireLive, 450) : null;

    child.stderr.on('data', (d) => {
      const chunk = d.toString();
      stderr += chunk;
      if (!notifiedLive && /Press \[q\]|Output #0|Stream mapping/i.test(stderr)) {
        if (fallbackTimer) clearTimeout(fallbackTimer);
        fireLive();
      }
    });
    const onAbort = () => child.kill('SIGTERM');
    signal?.addEventListener('abort', onAbort, { once: true });
    child.on('error', (e) => {
      if (fallbackTimer) clearTimeout(fallbackTimer);
      signal?.removeEventListener('abort', onAbort);
      reject(e);
    });
    child.on('close', (code) => {
      if (fallbackTimer) clearTimeout(fallbackTimer);
      signal?.removeEventListener('abort', onAbort);
      if (code === 0 || signal?.aborted) resolve();
      else reject(new Error(`${bin} capture failed (${code}): ${stderr.slice(-400).trim()}`));
    });
  });
}