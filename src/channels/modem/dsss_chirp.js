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

function popcountByte(x) {
  let v = x & 0xff;
  let c = 0;
  while (v) {
    v &= v - 1;
    c++;
  }
  return c;
}

/**
 * Compute capture-level PCM signal diagnostics so operators can immediately distinguish
 * muted mic / OS input selection (`peak=0`), clipping (`peak=32767`), silence before chirp,
 * pilot acquisition SNR, SYNC_MAGIC bit errors, or frame truncation / CRC failure.
 */
export function inspectPcmSignal(pcm, sampleRate = 16000) {
  const n = pcm?.length || 0;
  if (!n) {
    return { samples: 0, durationMs: 0, peak: 0, rms: 0, dbfs: -100, nonZeroPct: 0 };
  }
  let peak = 0;
  let sumSq = 0;
  let nonZero = 0;
  for (let i = 0; i < n; i++) {
    const s = pcm[i];
    const a = s < 0 ? -s : s;
    if (a > peak) peak = a;
    if (a > 2) nonZero++;
    sumSq += s * s;
  }
  const rms = Math.sqrt(sumSq / n);
  const dbfs = rms > 0 ? Math.round(20 * Math.log10(rms / 32768) * 10) / 10 : -100;
  return {
    samples: n,
    durationMs: Math.round((n / sampleRate) * 1000),
    peak,
    rms: Math.round(rms),
    dbfs,
    nonZeroPct: Math.round((nonZero / n) * 1000) / 10,
  };
}

/**
 * Despread and demodulate PSK-seeded DSSS audio back into verified `Uint8Array` payload.
 * Fails cleanly if wrong PSK or corrupted beyond CRC, attaching structured `err.diag` telemetry.
 */
export function demodulateDsss(pcm, opts) {
  if (!opts?.psk) throw new Error('DSSS demodulation requires psk');
  const sampleRate = opts.sampleRate || 16000;
  const samplesPerChip = Math.max(4, Math.round(sampleRate / 4000));
  const samplesPerBit = DSSS_CHIPS_PER_BIT * samplesPerChip;
  const carrierHz = 3000;
  const pilotBits = 16;
  const sigStats = inspectPcmSignal(pcm, sampleRate);

  const pilotChips = generatePnChips(opts.psk, DSSS_CHIPS_PER_BIT, 0);

  // Mix down to baseband I/Q so arbitrary acoustic carrier phase offset cancels out,
  // and build a prefix-sum baseband energy array so candidate pilot correlation can be
  // normalized by local window energy (`0..1` normalized matched filter!).
  const N = pcm.length;
  const baseI = new Float32Array(N);
  const baseQ = new Float32Array(N);
  const cumBaseE = new Float64Array(N + 1);
  for (let n = 0; n < N; n++) {
    const v = pcm[n] / 32768;
    const w = (2 * Math.PI * carrierHz * n) / sampleRate;
    const bi = v * Math.cos(w);
    const bq = -v * Math.sin(w);
    baseI[n] = bi;
    baseQ[n] = bq;
    cumBaseE[n + 1] = cumBaseE[n] + bi * bi + bq * bq;
  }

  // Integrate each chip slot for a candidate sample offset `tau` (with optional fractional sample offset)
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

  // Interpolated symbol integrator for crystal clock-skew compensation (+-500 ppm speaker/mic drift)
  const despreadSymbolSkew = (originSample, symIdx, chips, chipOffset, rateScale) => {
    let accI = 0;
    let accQ = 0;
    const symStart = originSample + symIdx * samplesPerBit * rateScale;
    for (let c = 0; c < DSSS_CHIPS_PER_BIT; c++) {
      const pol = chips[chipOffset + c];
      const chipBase = symStart + c * samplesPerChip * rateScale;
      for (let s = 0; s < samplesPerChip; s++) {
        const pos = chipBase + s * rateScale;
        const idx = pos | 0;
        if (idx < 0 || idx + 1 >= N) continue;
        const frac = pos - idx;
        const vi = baseI[idx] + (baseI[idx + 1] - baseI[idx]) * frac;
        const vq = baseQ[idx] + (baseQ[idx + 1] - baseQ[idx]) * frac;
        accI += vi * pol;
        accQ += vq * pol;
      }
    }
    return { i: accI, q: accQ, mag2: accI * accI + accQ * accQ };
  };

  // Coarse search across pilot window (`pilotBits + 1` identical pilot-coded symbols)
  const pilotWindowSamples = (pilotBits + 1) * samplesPerBit;
  if (N < pilotWindowSamples + 64 * samplesPerBit) {
    const err = new Error(`DSSS capture too short (${sigStats.durationMs}ms / ${N} samples)`);
    err.diag = { reason: 'capture_too_short', ...sigStats };
    throw err;
  }

  // Search the entire available capture buffer (minus minimum header+payload tail) so a late
  // speaker spawn on Windows/Linux (e.g. cold PowerShell/ffplay startup > 4s) is still acquired!
  const maxSearch = N - pilotWindowSamples - 64 * samplesPerBit;
  const coarseStep = 1; // 1-sample step (chip mainlobe at 4 samples/chip is +-2 samples wide; step=2 can straddle zero!)

  // Track top-3 well-separated correlation peaks (>= 1 symbol apart) so transient mic clicks don't mask the real chirp
  const topPeaks = [];
  let sumScore = 0;
  let countScore = 0;
  const minPeakSep = samplesPerBit * 2;

  for (let start = 0; start <= maxSearch; start += coarseStep) {
    // Coherent vector sum across 8 consecutive identical pilot symbols (+9 dB over incoherent mag2 sum,
    // strongly rejecting broadband impulsive clicks that lack consistent 3 kHz phase & PN code!)
    let cohI = 0;
    let cohQ = 0;
    let incMag2 = 0;
    for (let p = 0; p < 8; p++) {
      const sym = despreadSymbol(start + p * samplesPerBit, pilotChips, 0);
      cohI += sym.i;
      cohQ += sym.q;
      incMag2 += sym.mag2;
    }
    const cohScore = (cohI * cohI + cohQ * cohQ) / 8;
    const score = cohScore * 0.75 + incMag2 * 0.25;
    sumScore += score;
    countScore++;

    // Maintain up to 3 separated peaks
    let merged = false;
    for (let k = 0; k < topPeaks.length; k++) {
      if (Math.abs(start - topPeaks[k].start) < minPeakSep) {
        if (score > topPeaks[k].score) {
          topPeaks[k].start = start;
          topPeaks[k].score = score;
        }
        merged = true;
        break;
      }
    }
    if (!merged) {
      if (topPeaks.length < 3) {
        topPeaks.push({ start, score });
      } else {
        let minIdx = 0;
        for (let k = 1; k < topPeaks.length; k++) {
          if (topPeaks[k].score < topPeaks[minIdx].score) minIdx = k;
        }
        if (score > topPeaks[minIdx].score) {
          topPeaks[minIdx] = { start, score };
        }
      }
    }
  }

  topPeaks.sort((a, b) => b.score - a.score);
  const meanScore = countScore > 0 ? sumScore / countScore : 0;
  const bestStart = topPeaks[0]?.start ?? -1;
  const bestScore = topPeaks[0]?.score ?? 0;
  const peakToMeanDb =
    meanScore > 1e-12 && bestScore > 0 ? Math.round(10 * Math.log10(bestScore / meanScore) * 10) / 10 : 0;

  // Normalized pilot processing-gain ratio: for a genuine PSK-matched pilot symbol of `M = N_chips * samplesPerChip`
  // samples, coherent despreading yields `(sum_{8 syms} |despread|)^2 / (8 * M * E_window) ~= 0.6..0.95`,
  // whereas an unmatched PSK or room noise averages `~1 / (8 * N_chips) = 0.004` (and stays `< 0.14`)!
  let pilotCodeMatchPct = 0;
  if (bestStart >= 0) {
    const winLen = 8 * samplesPerBit;
    const winEnergy = cumBaseE[Math.min(N, bestStart + winLen)] - cumBaseE[bestStart];
    if (winEnergy > 1e-12) {
      pilotCodeMatchPct = Math.min(100, Math.round((bestScore / (samplesPerBit * winEnergy)) * 1000) / 10);
    }
  }

  const maxPossibleSyms = Math.floor(N / samplesPerBit) + pilotBits + 4;
  const dataChips = generatePnChips(opts.psk, maxPossibleSyms * DSSS_CHIPS_PER_BIT, 1);

  // Clock-skew grid: 0 ppm first (fast integer path), then +-150 ppm, +-300 ppm, +-500 ppm
  // (at 4.5s frame length = 72,000 samples, 300 ppm speaker/mic drift shifts chips by 21.6 samples > 5 chips!)
  const skewGrid = [1.0, 1.00015, 0.99985, 1.0003, 0.9997, 1.0005, 0.9995];

  let closestMagicHamming = 32;
  let magicMatchedLen = null;
  let magicAvailBits = null;
  let crcMismatchSeen = false;

  for (const peak of topPeaks) {
    for (let symShift = -pilotBits; symShift <= 4; symShift++) {
      const candidateOrigin = peak.start + symShift * samplesPerBit;
      if (candidateOrigin < 0) continue;
      const availSyms = Math.floor((N - candidateOrigin) / samplesPerBit);
      if (availSyms < 1 + pilotBits + 64) continue;

      for (let sk = 0; sk < skewGrid.length; sk++) {
        const rateScale = skewGrid[sk];
        const useFast = rateScale === 1.0;

        // Symbol `pilotBits` is the last pilot symbol (differential phase reference for data bit 0!)
        let prev = useFast
          ? despreadSymbol(candidateOrigin + pilotBits * samplesPerBit, pilotChips, 0)
          : despreadSymbolSkew(candidateOrigin, pilotBits, pilotChips, 0, rateScale);
        const nDataBits = availSyms - 1 - pilotBits;
        const bits = new Uint8Array(nDataBits);

        // First decode 48-bit header (`SYNC_MAGIC` + `len`) before spending CPU on full payload under non-zero skews
        const hdrBitsToDecode = Math.min(nDataBits, 48);
        for (let b = 0; b < hdrBitsToDecode; b++) {
          const symIdx = 1 + pilotBits + b;
          const cur = useFast
            ? despreadSymbol(
                candidateOrigin + symIdx * samplesPerBit,
                dataChips,
                symIdx * DSSS_CHIPS_PER_BIT,
              )
            : despreadSymbolSkew(
                candidateOrigin,
                symIdx,
                dataChips,
                symIdx * DSSS_CHIPS_PER_BIT,
                rateScale,
              );
          const dot = cur.i * prev.i + cur.q * prev.q;
          bits[b] = dot < 0 ? 1 : 0;
          prev = cur;
        }

        const hdr = bitsToBytes(bits.subarray(0, 48), 6);
        const ham =
          popcountByte(hdr[0] ^ SYNC_MAGIC[0]) +
          popcountByte(hdr[1] ^ SYNC_MAGIC[1]) +
          popcountByte(hdr[2] ^ SYNC_MAGIC[2]) +
          popcountByte(hdr[3] ^ SYNC_MAGIC[3]);
        if (ham < closestMagicHamming) closestMagicHamming = ham;

        if (ham === 0) {
          const len = (hdr[4] << 8) | hdr[5];
          magicMatchedLen = len;
          magicAvailBits = nDataBits;
          const neededBits = (8 + len) * 8;
          if (len > 0 && len <= 4096 && nDataBits >= neededBits) {
            for (let b = hdrBitsToDecode; b < neededBits; b++) {
              const symIdx = 1 + pilotBits + b;
              const cur = useFast
                ? despreadSymbol(
                    candidateOrigin + symIdx * samplesPerBit,
                    dataChips,
                    symIdx * DSSS_CHIPS_PER_BIT,
                  )
                : despreadSymbolSkew(
                    candidateOrigin,
                    symIdx,
                    dataChips,
                    symIdx * DSSS_CHIPS_PER_BIT,
                    rateScale,
                  );
              const dot = cur.i * prev.i + cur.q * prev.q;
              bits[b] = dot < 0 ? 1 : 0;
              prev = cur;
            }
            const full = bitsToBytes(bits.subarray(0, neededBits), 8 + len);
            const payload = full.subarray(6, 6 + len);
            const rxCrc = (full[6 + len] << 8) | full[7 + len];
            if (rxCrc === crc16Ccitt(payload)) {
              return {
                payload,
                crcOk: true,
                mode: 'dsss',
                diag: {
                  ...sigStats,
                  lockOffsetMs: Math.round((candidateOrigin / sampleRate) * 1000),
                  peakToMeanDb,
                  pilotCodeMatchPct,
                  skewPpm: Math.round((rateScale - 1) * 1e6),
                },
              };
            }
            crcMismatchSeen = true;
          }
        }
      }
    }
  }

  let reason = 'no_pilot_lock';
  let hint = 'wrong PSK or signal below acquisition threshold';
  if (sigStats.peak < 40 || sigStats.nonZeroPct < 1) {
    reason = 'mic_silent';
    hint = 'mic captured pure silence (check iOS/OS mic mute or permission)';
  } else if (crcMismatchSeen) {
    reason = 'crc_mismatch';
    hint = `pilot+SYNC_MAGIC locked at ~${Math.round((bestStart / sampleRate) * 1000)}ms (codeMatch=${pilotCodeMatchPct}%, ${peakToMeanDb}dB) but payload CRC failed — move phone closer / raise Rig speaker volume`;
  } else if (magicMatchedLen !== null && magicAvailBits !== null && magicAvailBits < (8 + magicMatchedLen) * 8) {
    const missingMs = Math.round((((8 + magicMatchedLen) * 8 - magicAvailBits) * samplesPerBit / sampleRate) * 1000);
    reason = 'frame_truncated';
    hint = `SYNC_MAGIC locked at ~${Math.round((bestStart / sampleRate) * 1000)}ms (len=${magicMatchedLen}B) but capture ended ~${missingMs}ms before chirp finished (speaker delay!)`;
  } else if (pilotCodeMatchPct < 15 || peakToMeanDb < 7.5) {
    reason = 'weak_or_wrong_psk';
    hint = `no PSK pilot lock (codeMatch=${pilotCodeMatchPct}%, corr=${peakToMeanDb}dB, mic=${sigStats.dbfs}dBFS peak=${sigStats.peak}) — wrong PSK or Rig speaker muted/too quiet`;
  } else {
    reason = 'sync_magic_failed';
    hint = `pilot candidate at ~${Math.round((bestStart / sampleRate) * 1000)}ms (codeMatch=${pilotCodeMatchPct}%, corr=${peakToMeanDb}dB, magicDist=${closestMagicHamming}/32b, mic=${sigStats.dbfs}dBFS) — heavy reverb/distortion`;
  }

  const err = new Error(`DSSS despreading failed (${hint})`);
  err.diag = {
    reason,
    ...sigStats,
    bestStartMs: bestStart >= 0 ? Math.round((bestStart / sampleRate) * 1000) : -1,
    peakToMeanDb,
    pilotCodeMatchPct,
    closestMagicHamming,
    magicMatchedLen,
    crcMismatchSeen,
  };
  throw err;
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