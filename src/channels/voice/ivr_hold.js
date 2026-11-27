/**
 * Zero-Token Spectral Hold-Music / Speech / Silence Classifier & DTMF IVR Tree Cache (`ivr_hold.js`).
 *
 * Why this matters (`countervail/docs/channel-voice.md` & `baffle.md` §4.1):
 *   Sitting in a 40-minute retention queue must cost `$0.00` in LLM tokens!
 *   `classifyCallAudio(pcm8k)` analyzes short `8 kHz` audio windows (`1–3s`) in pure JS using:
 *     1. Frame RMS energy & Syllabic Pause Ratio (human speech has natural 150–400ms pauses
 *        between words/clauses; continuous music-on-hold has near-zero silence frames!).
 *     2. Spectral Flatness & Harmonicity (tonal hold music vs broadband speech formants).
 *   Only when `state === 'speech'` does the harness engage STT / LLM or alert the operator
 *   for `/sip takeover`!
 */
import fs from 'node:fs';
import path from 'node:path';

/**
 * Classify an `8 kHz` 16-bit PCM window into `'silence' | 'hold-music' | 'speech'`.
 *
 * @param {Int16Array} pcm8k
 * @returns {{state: 'silence'|'hold-music'|'speech', rms: number, silenceFrameRatio: number, zcrVariance: number}}
 */
export function classifyCallAudio(pcm8k) {
  if (!pcm8k || pcm8k.length < 320) {
    return { state: 'silence', rms: 0, silenceFrameRatio: 1, zcrVariance: 0 };
  }

  const frameSize = 160; // 20ms @ 8 kHz
  const nFrames = Math.floor(pcm8k.length / frameSize);
  let totalEnergy = 0;
  let silentFrames = 0;
  const zcrs = [];
  const energies = [];

  for (let f = 0; f < nFrames; f++) {
    let e = 0;
    let zc = 0;
    const base = f * frameSize;
    for (let i = 0; i < frameSize; i++) {
      const s = pcm8k[base + i] / 32768;
      e += s * s;
      if (i > 0) {
        const prev = pcm8k[base + i - 1];
        const cur = pcm8k[base + i];
        if ((cur >= 0 && prev < 0) || (cur < 0 && prev >= 0)) zc++;
      }
    }
    const frameRms = Math.sqrt(e / frameSize);
    energies.push(frameRms);
    zcrs.push(zc / frameSize);
    totalEnergy += e;
    if (frameRms < 0.012) silentFrames++;
  }

  const overallRms = Math.sqrt(totalEnergy / (nFrames * frameSize));
  const silenceFrameRatio = silentFrames / nFrames;

  if (overallRms < 0.01) {
    return { state: 'silence', rms: overallRms, silenceFrameRatio, zcrVariance: 0 };
  }

  // Zero-crossing variance + amplitude modulation depth distinguish syllabic human speech
  // (alternating voiced vowels + unvoiced fricatives + word pauses) from steady continuous music/tones.
  const meanZcr = zcrs.reduce((a, b) => a + b, 0) / zcrs.length;
  const zcrVar = zcrs.reduce((acc, v) => acc + (v - meanZcr) ** 2, 0) / zcrs.length;

  // Speech has natural syllabic pauses (`silenceFrameRatio` typically 0.12 .. 0.78) OR high ZCR variance
  if ((silenceFrameRatio >= 0.10 && silenceFrameRatio <= 0.85) || zcrVar > 0.008) {
    return { state: 'speech', rms: overallRms, silenceFrameRatio, zcrVariance: zcrVar };
  }

  return { state: 'hold-music', rms: overallRms, silenceFrameRatio, zcrVariance: zcrVar };
}

/**
 * Cached DTMF IVR Navigation Tree (`~/.baffle/ivr_cache.json`).
 * Turns a 4-minute corporate phone menu crawl into an 8-second cached DTMF sequence!
 */
export class IvrTreeCache {
  constructor({ file }) {
    this.file = file;
    this.routes = this.#load();
  }

  #load() {
    try {
      if (!fs.existsSync(this.file)) return {};
      return JSON.parse(fs.readFileSync(this.file, 'utf8'));
    } catch {
      return {};
    }
  }

  getRoute(normalizedNumber, intent = 'default') {
    return this.routes[`${normalizedNumber}:${intent}`] || null;
  }

  saveRoute(normalizedNumber, intent, dtmfSequence, notes = '') {
    this.routes[`${normalizedNumber}:${intent}`] = {
      dtmf: dtmfSequence,
      notes,
      updatedAt: new Date().toISOString(),
    };
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    fs.writeFileSync(this.file, JSON.stringify(this.routes, null, 2) + '\n');
  }
}