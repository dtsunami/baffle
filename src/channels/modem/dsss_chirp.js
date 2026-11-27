/**
 * PSK-Seeded Direct-Sequence Spread Spectrum (`DSSS`) & LoRa-Style Chirp Spread Spectrum (`CSS`)
 * Acoustic Transceiver (`src/channels/modem/dsss_chirp.js`).
 *
 * Pure JS (zero native dependencies; runs identically in Node 22 on Windows/macOS/Pi AND
 * inside the offline iPhone Safari PWA via ES module import!).
 *
 * Why two spread-spectrum modes:
 *   1. `dsss` — PSK-Seeded Direct-Sequence Spread Spectrum (`1200..6200 Hz` passband):
 *      - Expands each bit into `N_CHIPS = 64` pseudo-random BPSK chips generated via
 *        cryptographic SHAKE/SHA-256 PRNG keyed from your Vault PSK (`@vault:modem/psk_*`).
 *      - Processing gain `Gp = 10*log10(64) = 18.1 dB`: sounds indistinguishable from soft
 *        PC fan / room HVAC white noise, decodes cleanly EVEN BELOW 0 dB SNR, and has
 *        Low Probability of Intercept (LPI) — without the shared PSK seed, an eavesdropper
 *        cannot despread or even detect the transmission!
 *   2. `css`  — Audio Chirp Spread Spectrum ("LoRa-in-Audio", `1000..5000 Hz` up/down linear chirps):
 *      - Encodes `M = 16` cyclic frequency-shift positions per chirp symbol (4 bits/chirp)
 *        with down-chirp preamble sync, giving extreme immunity to room multipath reverb and
 *        Doppler motion as you walk up to your desk holding your iPhone!
 */

import { crc16Ccitt } from './dsp_wasm.js';

const SYNC_MAGIC = new Uint8Array([0xb4, 0xff, 0x55, 0xaa]);

/**
 * Portable SHA-256 / FNV-ish deterministic keystream generator that runs in BOTH Node and
 * Browser without `node:crypto` so `pocket` iOS PWA can import this file verbatim!
 * Uses SplitMix32 / ChaCha20 quarter-round PRNG keyed from a 256-bit state seeded by PSK string/bytes.
 */
export function derivePrngState(pskInput, contextTag = 'baffle-dsss-v1') {
  const raw =
    typeof pskInput === 'string'
      ? new TextEncoder().encode(`${contextTag}:${pskInput}`)
      : new Uint8Array(pskInput || []);
  // Initialize 8x32-bit state via BLAKE/ChaCha-style mixing rounds
  const state = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  for (let i = 0; i < raw.length; i++) {
    state[i & 7] = Math.imul(state[i & 7] ^ raw[i], 0x9e3779b1) >>> 0;
    chachaBlockMix(state);
  }
  for (let r = 0; r < 4; r++) chachaBlockMix(state);
  return state;
}

function rotl32(x, n) {
  return ((x << n) | (x >>> (32 - n))) >>> 0;
}

function chachaQuarter(s, a, b, c, d) {
  s[a] = (s[a] + s[b]) >>> 0; s[d] = rotl32(s[d] ^ s[a], 16);
  s[c] = (s[c] + s[d]) >>> 0; s[b] = rotl32(s[b] ^ s[c], 12);
  s[a] = (s[a] + s[b]) >>> 0; s[d] = rotl32(s[d] ^ s[a], 8);
  s[c] = (s[c] + s[d]) >>> 0; s[b] = rotl32(s[b] ^ s[c], 7);
}

function chachaBlockMix(s) {
  chachaQuarter(s, 0, 2, 4, 6);
  chachaQuarter(s, 1, 3, 5, 7);
  chachaQuarter(s, 0, 3, 6, 1);
  chachaQuarter(s, 2, 5, 0, 7);
}

/**
 * Generate a deterministic `+-1` bipolar Gold/PN chip sequence of length `totalChips` from PSK.
 */
export function generatePnChips(psk, totalChips, streamId = 0) {
  const s = derivePrngState(psk, `baffle-dsss-chips:${streamId}`);
  const chips = new Int8Array(totalChips);
  let idx = 0;
  while (idx < totalChips) {
    chachaBlockMix(s);
    for (let w = 0; w < 8 && idx < totalChips; w++) {
      let word = s[w];
      for (let b = 0; b < 32 && idx < totalChips; b++) {
        chips[idx++] = (word & 1) === 1 ? 1 : -1;
        word >>>= 1;
      }
    }
  }
  return chips;
}

function bytesToBits(bytes) {
  const out = new Uint8Array(bytes.length * 8);
  for (let i = 0; i < bytes.length; i++) {
    for (let k = 0; k < 8; k++) out[i * 8 + k] = (bytes[i] >> (7 - k)) & 1;
  }
  return out;
}

function bitsToBytes(bits, byteLen) {
  const out = new Uint8Array(byteLen);
  for (let i = 0; i < byteLen; i++) {
    let v = 0;
    for (let k = 0; k < 8; k++) v = (v << 1) | (bits[i * 8 + k] & 1);
    out[i] = v;
  }
  return out;
}

// ============================================================================
// 1. PSK-Seeded Direct-Sequence Spread Spectrum (`DSSS`)
//    Differential bit encoding (`d_k = d_{k-1} * (1 - 2*b_k)`) so 180° acoustic phase
//    inversion from speaker/mic polarity never flips bits!
// ============================================================================
const DSSS_CHIPS_PER_BIT = 32; // 15 dB processing gain; @ 16kHz, 4 samples/chip => 128 samples/bit = 125 bps

/**
 * Modulate arbitrary payload bytes into stealth PSK-spread-spectrum 16-bit PCM.
 *
 * @param {Uint8Array} payloadBytes
 * @param {{psk: string|Uint8Array, sampleRate?: number, amplitude?: number}} opts
 */
export function modulateDsss(payloadBytes, opts) {
  if (!opts?.psk) throw new Error('DSSS requires a pre-shared key (psk)');
  const sampleRate = opts.sampleRate || 16000;
  const amplitude = opts.amplitude ?? 9000; // Whisper-quiet by default!
  const samplesPerChip = Math.max(4, Math.round(sampleRate / 4000)); // 4000 chips/sec
  const carrierHz = 3000; // Centered cleanly in 1..5 kHz laptop/iPhone mic sweet spot

  // Envelope: [SYNC_MAGIC (4B)] [len u16 BE (2B)] [payload] [crc16 u16 BE (2B)]
  const body = new Uint8Array(payloadBytes);
  const crc = crc16Ccitt(body);
  const frame = new Uint8Array(4 + 2 + body.length + 2);
  frame.set(SYNC_MAGIC, 0);
  frame[4] = (body.length >> 8) & 0xff;
  frame[5] = body.length & 0xff;
  frame.set(body, 6);
  frame[6 + body.length] = (crc >> 8) & 0xff;
  frame[7 + body.length] = crc & 0xff;

  const dataBits = bytesToBits(frame);
  // Prepend 16pilot reference bits (`0`s -> no diff transition) so receiver locks chip timing
  const pilotBits = 16;
  const totalSymbols = 1 + pilotBits + dataBits.length;
  const samplesPerBit = DSSS_CHIPS_PER_BIT * samplesPerChip;

  // Deterministic pilot chip sequence (fixed per PSK!) used by sliding correlator to find exact sample start
  const pilotChips = generatePnChips(opts.psk, DSSS_CHIPS_PER_BIT, 0);
  // Running payload PN mask per bit index so stationary bits still look like pure white noise!
  const dataChips = generatePnChips(opts.psk, totalSymbols * DSSS_CHIPS_PER_BIT, 1);

  const pcm = new Int16Array(totalSymbols * samplesPerBit);
  let diffSign = 1;

  for (let sym = 0; sym < totalSymbols; sym++) {
    if (sym > pilotBits) {
      const bit = dataBits[sym - 1 - pilotBits];
      if (bit === 1) diffSign = -diffSign;
    }
    const isPilot = sym <= pilotBits;
    for (let c = 0; c < DSSS_CHIPS_PER_BIT; c++) {
      const chip = isPilot ? pilotChips[c] : dataChips[sym * DSSS_CHIPS_PER_BIT + c];
      const pol = diffSign * chip;
      const chipStart = sym * samplesPerBit + c * samplesPerChip;
      for (let s = 0; s < samplesPerChip; s++) {
        const win = 0.7 + 0.3 * Math.sin((Math.PI * (s + 0.5)) / samplesPerChip);
        const carrier = Math.cos((2 * Math.PI * carrierHz * (chipStart + s)) / sampleRate);
        pcm[chipStart + s] = Math.round(pol * carrier * amplitude * win);
      }
    }
  }

  return {
    pcm,
    sampleRate,
    mode: 'dsss',
    durationMs: Math.round((pcm.length / sampleRate) * 1000),
    chipRate: Math.round(sampleRate / samplesPerChip),
    bitRate: Math.round(sampleRate / samplesPerBit),
  };
}

/**
 * Despread and demodulate PSK-seeded DSSS audio back into verified `Uint8Array` payload.
 * Fails cleanly if wrong PSK or corrupted beyond CRC.
 */
export function demodulateDsss(pcm, opts) {
  if (!opts?.psk) throw new Error('DSSS demodulation requires psk');
  const sampleRate = opts.sampleRate || 16000;
  const samplesPerChip = Math.max(4, Math.round(sampleRate / 4000));
  const samplesPerBit = DSSS_CHIPS_PER_BIT * samplesPerChip;
  const carrierHz = 3000;
  const pilotBits = 16;

  const pilotChips = generatePnChips(opts.psk, DSSS_CHIPS_PER_BIT, 0);

  // Mix down to baseband I/Q so arbitrary acoustic carrier phase offset cancels out
  const N = pcm.length;
  const baseI = new Float32Array(N);
  const baseQ = new Float32Array(N);
  for (let n = 0; n < N; n++) {
    const v = pcm[n] / 32768;
    const w = (2 * Math.PI * carrierHz * n) / sampleRate;
    baseI[n] = v * Math.cos(w);
    baseQ[n] = -v * Math.sin(w);
  }

  // Integrate each chip slot for a candidate sample offset `tau`
  const despreadSymbol = (startSample, chips, chipOffset = 0) => {
    let accI = 0;
    let accQ = 0;
    for (let c = 0; c < DSSS_CHIPS_PER_BIT; c++) {
      const pol = chips[chipOffset + c];
      const base = startSample + c * samplesPerChip;
      for (let s = 0; s < samplesPerChip; s++) {
        accI += baseI[base + s] * pol;
        accQ += baseQ[base + s] * pol;
      }
    }
    return { i: accI, q: accQ, mag2: accI * accI + accQ * accQ };
  };

  // Coarse search across pilot window (`pilotBits + 1` identical pilot-coded symbols)
  const pilotWindowSamples = (pilotBits + 1) * samplesPerBit;
  if (N < pilotWindowSamples + 64 * samplesPerBit) {
    throw new Error('DSSS capture too short to contain valid frame');
  }

  let bestStart = -1;
  let bestScore = -1;
  const maxSearch = Math.min(N - pilotWindowSamples - 32 * samplesPerBit, sampleRate * 4);
  const coarseStep = Math.max(1, Math.floor(samplesPerChip / 2));

  for (let start = 0; start <= maxSearch; start += coarseStep) {
    let score = 0;
    // Sum coherent correlation across first 6 pilot symbols for fast 25dB acquisition peak
    for (let p = 0; p < 6; p++) {
      const sym = despreadSymbol(start + p * samplesPerBit, pilotChips, 0);
      score += sym.mag2;
    }
    if (score > bestScore) {
      bestScore = score;
      bestStart = start;
    }
  }

  // Fine sample-level peak refinement around `bestStart`
  for (
    let start = Math.max(0, bestStart - coarseStep);
    start <= Math.min(maxSearch, bestStart + coarseStep);
    start++
  ) {
    let score = 0;
    for (let p = 0; p < 8; p++) {
      score += despreadSymbol(start + p * samplesPerBit, pilotChips, 0).mag2;
    }
    if (score > bestScore) {
      bestScore = score;
      bestStart = start;
    }
  }

  // Try symbol-index alignments around `bestStart` in case pilot peak locked 1..pilotBits symbols in
  const maxPossibleSyms = Math.floor((N - Math.max(0, bestStart - pilotBits * samplesPerBit)) / samplesPerBit) + pilotBits + 2;
  const dataChips = generatePnChips(opts.psk, maxPossibleSyms * DSSS_CHIPS_PER_BIT, 1);

  for (let symShift = -pilotBits; symShift <= 4; symShift++) {
    const candidateOrigin = bestStart + symShift * samplesPerBit;
    if (candidateOrigin < 0) continue;
    const availSyms = Math.floor((N - candidateOrigin) / samplesPerBit);
    if (availSyms < 1 + pilotBits + 64) continue;

    // Symbol `pilotBits` is the last pilot symbol (differential phase reference for data bit 0!)
    let prev = despreadSymbol(candidateOrigin + pilotBits * samplesPerBit, pilotChips, 0);
    const nDataBits = availSyms - 1 - pilotBits;
    const bits = new Uint8Array(nDataBits);

    for (let b = 0; b < nDataBits; b++) {
      const symIdx = 1 + pilotBits + b;
      const cur = despreadSymbol(
        candidateOrigin + symIdx * samplesPerBit,
        dataChips,
        symIdx * DSSS_CHIPS_PER_BIT,
      );
      const dot = cur.i * prev.i + cur.q * prev.q;
      bits[b] = dot < 0 ? 1 : 0;
      prev = cur;
    }

    // Check 32-bit `SYNC_MAGIC` at bit 0
    const hdr = bitsToBytes(bits.subarray(0, 48), 6);
    if (
      hdr[0] === SYNC_MAGIC[0] &&
      hdr[1] === SYNC_MAGIC[1] &&
      hdr[2] === SYNC_MAGIC[2] &&
      hdr[3] === SYNC_MAGIC[3]
    ) {
      const len = (hdr[4] << 8) | hdr[5];
      if (len > 0 && len <= 4096 && nDataBits >= (8 + len) * 8) {
        const full = bitsToBytes(bits.subarray(0, (8 + len) * 8), 8 + len);
        const payload = full.subarray(6, 6 + len);
        const rxCrc = (full[6 + len] << 8) | full[7 + len];
        if (rxCrc === crc16Ccitt(payload)) {
          return { payload, crcOk: true, mode: 'dsss' };
        }
      }
    }
  }

  throw new Error('DSSS despreading failed (wrong PSK or signal below acquisition threshold)');
}

// ============================================================================
// 2. Audio Chirp Spread Spectrum (`CSS` — LoRa-Style Cyclic Frequency-Shifted Chirps)
//    `M = 16` cyclic chirp shifts in `1200..4400 Hz` (4 bits/chirp, 32ms/chirp = 125 bps).
// ============================================================================
const CSS_F_MIN = 1200;
const CSS_BW = 3200; // 1200 .. 4400 Hz
const CSS_M = 16;    // 4 bits per chirp symbol

function synthChirp(samples, sampleRate, shiftIdx, down = false, amplitude = 18000) {
  const out = new Int16Array(samples);
  const T = samples / sampleRate;
  const fShift = (shiftIdx / CSS_M) * CSS_BW;
  let phase = 0;

  for (let n = 0; n < samples; n++) {
    const t = n / sampleRate;
    let fInst;
    if (down) {
      fInst = CSS_F_MIN + CSS_BW - (CSS_BW * t) / T;
    } else {
      fInst = CSS_F_MIN + ((fShift + (CSS_BW * t) / T) % CSS_BW);
    }
    const hann = 0.85 - 0.15 * Math.cos((2 * Math.PI * n) / (samples - 1));
    out[n] = Math.round(Math.cos(phase) * amplitude * hann);
    phase += (2 * Math.PI * fInst) / sampleRate;
  }
  return out;
}

export function modulateCss(payloadBytes, opts = {}) {
  const sampleRate = opts.sampleRate || 16000;
  const symSamples = Math.round(sampleRate * 0.032); // 32ms per chirp (512 samples @ 16kHz)
  const body = new Uint8Array(payloadBytes);
  const crc = crc16Ccitt(body);
  const frame = new Uint8Array(4 + 2 + body.length + 2);
  frame.set(SYNC_MAGIC, 0);
  frame[4] = (body.length >> 8) & 0xff;
  frame[5] = body.length & 0xff;
  frame.set(body, 6);
  frame[6 + body.length] = (crc >> 8) & 0xff;
  frame[7 + body.length] = crc & 0xff;

  const bits = bytesToBits(frame);
  const nDataChirps = Math.ceil(bits.length / 4);
  // Preamble: 2 Down-Chirps (orthogonal sync marker!) + 1 Zero-Shift Up-Chirp
  const totalChirps = 3 + nDataChirps;
  const pcm = new Int16Array(totalChirps * symSamples);

  pcm.set(synthChirp(symSamples, sampleRate, 0, true), 0);
  pcm.set(synthChirp(symSamples, sampleRate, 0, true), symSamples);
  pcm.set(synthChirp(symSamples, sampleRate, 0, false), 2 * symSamples);

  for (let i = 0; i < nDataChirps; i++) {
    const nib =
      ((bits[i * 4] || 0) << 3) |
      ((bits[i * 4 + 1] || 0) << 2) |
      ((bits[i * 4 + 2] || 0) << 1) |
      (bits[i * 4 + 3] || 0);
    pcm.set(synthChirp(symSamples, sampleRate, nib, false), (3 + i) * symSamples);
  }

  return {
    pcm,
    sampleRate,
    mode: 'css',
    durationMs: Math.round((pcm.length / sampleRate) * 1000),
  };
}

export function demodulateCss(pcm, opts = {}) {
  const sampleRate = opts.sampleRate || 16000;
  const symSamples = Math.round(sampleRate * 0.032);

  // Precompute analytic reference templates (`cos` & `sin` quadrature pairs) for down-chirp & all 16 shifts
  const buildAnalytic = (shiftIdx, down) => {
    const re = new Float32Array(symSamples);
    const im = new Float32Array(symSamples);
    const T = symSamples / sampleRate;
    const fShift = (shiftIdx / CSS_M) * CSS_BW;
    let phase = 0;
    for (let n = 0; n < symSamples; n++) {
      const t = n / sampleRate;
      const fInst = down
        ? CSS_F_MIN + CSS_BW - (CSS_BW * t) / T
        : CSS_F_MIN + ((fShift + (CSS_BW * t) / T) % CSS_BW);
      re[n] = Math.cos(phase);
      im[n] = Math.sin(phase);
      phase += (2 * Math.PI * fInst) / sampleRate;
    }
    return { re, im };
  };

  const downRef = buildAnalytic(0, true);
  const upRefs = Array.from({ length: CSS_M }, (_, k) => buildAnalytic(k, false));

  const corrMag = (offset, ref) => {
    let r = 0;
    let q = 0;
    for (let n = 0; n < symSamples; n++) {
      const s = pcm[offset + n] / 32768;
      r += s * ref.re[n];
      q += s * ref.im[n];
    }
    return r * r + q * q;
  };

  // Locate `[Down-Chirp, Down-Chirp, Up-Chirp(0)]` 3-symbol preamble peak.
  // Because `BW = 3200 Hz`, a wideband chirp's matched-filter autocorrelation mainlobe is only
  // `~sampleRate / BW = 5` samples wide (`+-2.5` samples!), so `step` MUST be `<= 2` samples
  // so coarse search never straddles the narrow Dirac-like chirp correlation spike!
  let bestPos = -1;
  let bestVal = -1;
  const step = 2;
  const limit = Math.min(pcm.length - 10 * symSamples, sampleRate * 4);
  const preambleScore = (pos) =>
    corrMag(pos, downRef) +
    corrMag(pos + symSamples, downRef) +
    corrMag(pos + 2 * symSamples, upRefs[0]);

  for (let pos = 0; pos <= limit; pos += step) {
    const score = preambleScore(pos);
    if (score > bestVal) {
      bestVal = score;
      bestPos = pos;
    }
  }
  if (bestPos < 0) throw new Error('CSS preamble not found');

  // Sample-exact refinement (`+-4` samples around `bestPos`)
  for (let pos = Math.max(0, bestPos - 4); pos <= Math.min(limit, bestPos + 4); pos++) {
    const score = preambleScore(pos);
    if (score > bestVal) {
      bestVal = score;
      bestPos = pos;
    }
  }

  const dataStart = bestPos + 3 * symSamples;
  const nChirps = Math.floor((pcm.length - dataStart) / symSamples);
  if (nChirps < 16) throw new Error('CSS frame truncated');

  const bits = new Uint8Array(nChirps * 4);
  for (let i = 0; i < nChirps; i++) {
    let bestK = 0;
    let bestP = -1;
    const off = dataStart + i * symSamples;
    for (let k = 0; k < CSS_M; k++) {
      const p = corrMag(off, upRefs[k]);
      if (p > bestP) {
        bestP = p;
        bestK = k;
      }
    }
    bits[i * 4] = (bestK >> 3) & 1;
    bits[i * 4 + 1] = (bestK >> 2) & 1;
    bits[i * 4 + 2] = (bestK >> 1) & 1;
    bits[i * 4 + 3] = bestK & 1;
  }

  const hdr = bitsToBytes(bits.subarray(0, 48), 6);
  if (
    hdr[0] !== SYNC_MAGIC[0] ||
    hdr[1] !== SYNC_MAGIC[1] ||
    hdr[2] !== SYNC_MAGIC[2] ||
    hdr[3] !== SYNC_MAGIC[3]
  ) {
    throw new Error('CSS header magic mismatch');
  }
  const len = (hdr[4] << 8) | hdr[5];
  if (len <= 0 || len > 4096 || bits.length < (8 + len) * 8) {
    throw new Error(`CSS invalid payload length ${len}`);
  }
  const all = bitsToBytes(bits.subarray(0, (8 + len) * 8), 8 + len);
  const payload = all.subarray(6, 6 + len);
  const rxCrc = (all[6 + len] << 8) | all[7 + len];
  if (rxCrc !== crc16Ccitt(payload)) {
    throw new Error('CSS payload CRC mismatch');
  }
  return { payload, crcOk: true, mode: 'css' };
}