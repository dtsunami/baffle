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
    /** @type {string[]} */
    let winCandidates = [];
    if (process.platform === 'win32') {
      const devs = listAudioDevices().filter((d) => d.id.startsWith('dshow:'));
      winCandidates = opts.device?.startsWith('dshow:')
        ? [opts.device.slice(6)]
        : devs.map((d) => d.name);
      if (!winCandidates.length) {
        throw new Error('No DirectShow microphone detected on Windows');
      }
      chosenDeviceLabel = `dshow:${winCandidates[0]}`;
      inputArgs = ['-f', 'dshow', '-audio_buffer_size', '50', '-i', `audio=${winCandidates[0]}`];
    } else if (process.platform === 'darwin') {
      const idx = opts.device?.startsWith('avf:') ? opts.device.slice(4) : '0';
      chosenDeviceLabel = `avf:${idx}`;
      inputArgs = ['-f', 'avfoundation', '-i', `:${idx}`];
    } else {
      const pDev = opts.device?.startsWith('pulse:') ? opts.device.slice(6) : 'default';
      chosenDeviceLabel = `pulse:${pDev}`;
      inputArgs = ['-f', 'pulse', '-i', pDev];
    }

    // On Windows DirectShow, if the top-ranked microphone hangs on graph open (e.g. an idle webcam
    // virtual audio driver like `OBSBOT Tiny 3 Lite Audio` that never emits `Output #0`), automatically
    // fall over within 2.2s to the next hardware microphone (`Microphone (Realtek)` / `Saffire`)!
    if (process.platform === 'win32' && winCandidates.length > 0) {
      let lastErr = null;
      for (let idx = 0; idx < winCandidates.length; idx++) {
        const devName = winCandidates[idx];
        chosenDeviceLabel = `dshow:${devName}`;
        const args = [
          '-hide_banner',
          '-loglevel',
          'info',
          '-f',
          'dshow',
          '-audio_buffer_size',
          '50',
          '-i',
          `audio=${devName}`,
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
        try {
          await runRecorder('ffmpeg', args, opts.signal, opts.onCaptureLive, {
            openTimeoutMs: winCandidates.length > 1 ? 2200 : 6000,
            maxWallMs: Math.round(durationSec * 1000) + 5000,
          });
          if (fs.existsSync(tmpFile) && fs.statSync(tmpFile).size > 44) {
            const parsed = wavBufferToPcm16(fs.readFileSync(tmpFile));
            return { pcm: parsed.pcm, sampleRate: parsed.sampleRate, backend: 'ffmpeg', device: chosenDeviceLabel };
          }
        } catch (err) {
          lastErr = err;
          if (opts.signal?.aborted) throw err;
        }
      }
      throw lastErr || new Error('All DirectShow microphones failed to capture');
    }

    // Use `-loglevel info` so FFmpeg emits `Press [q] to stop` the exact millisecond the hardware
    // AVFoundation / PulseAudio ADC begins capturing samples (`opts.onCaptureLive`)!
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
    await runRecorder('ffmpeg', args, opts.signal, opts.onCaptureLive, {
      maxWallMs: Math.round(durationSec * 1000) + 6000,
    });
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

function runRecorder(bin, args, signal, onCaptureLive, { openTimeoutMs = 0, maxWallMs = 0 } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
    let stderr = '';
    let streamOpened = false;
    let notifiedLive = false;
    let timedOutReason = null;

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
    const fallbackTimer = onCaptureLive && bin === 'arecord' ? setTimeout(fireLive, 350) : null;

    // Guard 1: If a DirectShow virtual mic hangs before `Output #0` / `Press [q]`, kill & fail over!
    const openTimer =
      openTimeoutMs > 0
        ? setTimeout(() => {
            if (!streamOpened) {
              timedOutReason = `${bin} device open timed out after ${openTimeoutMs}ms`;
              child.kill('SIGKILL');
            }
          }, openTimeoutMs)
        : null;

    // Guard 2: Hard wall-clock cap so a frozen driver can never hang `baffle` indefinitely!
    const wallTimer =
      maxWallMs > 0
        ? setTimeout(() => {
            timedOutReason = `${bin} capture exceeded ${maxWallMs}ms wall limit`;
            child.kill('SIGKILL');
          }, maxWallMs)
        : null;

    const clearTimers = () => {
      if (fallbackTimer) clearTimeout(fallbackTimer);
      if (openTimer) clearTimeout(openTimer);
      if (wallTimer) clearTimeout(wallTimer);
    };

    child.stderr.on('data', (d) => {
      const chunk = d.toString();
      stderr += chunk;
      if (!streamOpened && /Press \[q\]|Output #0|Stream mapping/i.test(stderr)) {
        streamOpened = true;
        if (openTimer) clearTimeout(openTimer);
        fireLive();
      }
    });
    const onAbort = () => child.kill('SIGTERM');
    signal?.addEventListener('abort', onAbort, { once: true });
    child.on('error', (e) => {
      clearTimers();
      signal?.removeEventListener('abort', onAbort);
      reject(e);
    });
    child.on('close', (code) => {
      clearTimers();
      signal?.removeEventListener('abort', onAbort);
      if (timedOutReason) {
        reject(new Error(timedOutReason));
      } else if (code === 0 || signal?.aborted) {
        resolve();
      } else {
        reject(new Error(`${bin} capture failed (${code}): ${stderr.slice(-400).trim()}`));
      }
    });
  });
}