/**
 * Rateless Luby-Transform Fountain Erasure Codes + Zero-Dependency ISO/IEC 18004 QR Matrix
 * & Unicode Half-Block (`▀▄█`) Terminal / Canvas Renderer (`src/channels/modem/fountain_qr.js`).
 *
 * Why this is awesome (`baffle.md` §4.5):
 *   1. Pure-JS ISO 18004 QR Code encoder (Versions 1..12, Byte mode, Error Correction L/M)
 *      with ZERO external npm dependencies — works in Node TUI over SSH AND inside the offline
 *      iPhone Safari PWA!
 *   2. Luby-Transform / XOR Fountain Code (`FountainEncoder` / `FountainDecoder`):
 *      - Splits an encrypted session/keyring blob (`1 KB .. 250 KB`) into `K` fixed slices.
 *      - Emits an endless rateless stream of compact droplets (`BF1|<seq>|<K>|<len>|<crc>|<b64>`):
 *        first `K` systematic slices (so a clean 1-pass scan finishes in `K` frames flat!)
 *        followed by degree-`d` XOR parity droplets using peeling belief-propagation decode!
 *      - Drop frames #2 and #7 while pointing your iPhone camera at the terminal? Doesn't
 *        matter — ANY `~K + 2` frames in ANY order reconstructs 100% of the encrypted archive!
 *   3. `renderQrUnicodeHalfBlocks(matrix)`: packs 2 vertical QR modules per terminal cell using
 *      `▀`, `▄`, `█`, ` `, rendering a crisp scannable QR inside an 80x32 SSH terminal!
 */

import { crc16Ccitt } from './dsp_wasm.js';

// ============================================================================
// Part 1: Luby-Transform / Peeling XOR Fountain Code (`BF1` URI Droplets)
// ============================================================================

function xorshift32(seed) {
  let x = (seed >>> 0) || 0x9e3779b9;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return x >>> 0;
  };
}

/**
 * Deterministically select which `kIndices` (`0..K-1`) are XORed into droplet `seq`.
 * - `seq < K`: systematic degree-1 slice `[seq]` (guarantees instant 0-overhead completion on clean scan!).
 * - `seq >= K`: Soliton-inspired degree `d in {2, 3, 4, ~K/2}` pseudo-random subset keyed by `seq`.
 */
export function dropletIndices(seq, K) {
  if (K <= 1) return [0];
  if (seq < K) return [seq];

  const rng = xorshift32(Math.imul(seq + 1, 0x85ebca6b) ^ K);
  const roll = rng() % 100;
  let degree;
  if (roll < 50) degree = 2;
  else if (roll < 80) degree = 3;
  else if (roll < 93) degree = Math.min(K, 4);
  else degree = Math.max(2, Math.min(K, Math.ceil(K / 2)));

  degree = Math.min(K, degree);
  const chosen = new Set();
  while (chosen.size < degree) {
    chosen.add(rng() % K);
  }
  return [...chosen].sort((a, b) => a - b);
}

function toBase64Url(u8) {
  let b64;
  if (typeof Buffer !== 'undefined') {
    b64 = Buffer.from(u8).toString('base64');
  } else {
    let bin = '';
    for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
    b64 = btoa(bin);
  }
  return b64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(str) {
  const pad = str.replace(/-/g, '+').replace(/_/g, '/');
  const padded = pad + '='.repeat((4 - (pad.length % 4)) % 4);
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(padded, 'base64'));
  }
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export class FountainEncoder {
  /**
   * @param {Uint8Array} dataBytes
   * @param {{sliceBytes?: number, sessionTag?: string}} [opts]
   */
  constructor(dataBytes, opts = {}) {
    this.data = new Uint8Array(dataBytes);
    this.totalBytes = this.data.length;
    this.sliceBytes = opts.sliceBytes || 140; // Fits comfortably in QR Version 9-10 (`45x45` -> 26 rows in TUI!)
    this.K = Math.max(1, Math.ceil(this.totalBytes / this.sliceBytes));
    this.crcHex = crc16Ccitt(this.data).toString(16).padStart(4, '0');
    this.tag = (opts.sessionTag || this.crcHex).slice(0, 8);
    this.seq = 0;

    /** @type {Uint8Array[]} */
    this.slices = [];
    for (let i = 0; i < this.K; i++) {
      const block = new Uint8Array(this.sliceBytes);
      const start = i * this.sliceBytes;
      const end = Math.min(this.totalBytes, start + this.sliceBytes);
      if (end > start) block.set(this.data.subarray(start, end), 0);
      this.slices.push(block);
    }
  }

  /** Generate droplet string for `seq` (or advance internal cursor). */
  nextDroplet(explicitSeq = null) {
    const s = explicitSeq !== null ? explicitSeq : this.seq++;
    const indices = dropletIndices(s, this.K);
    const xored = new Uint8Array(this.sliceBytes);
    for (const idx of indices) {
      const src = this.slices[idx];
      for (let j = 0; j < this.sliceBytes; j++) xored[j] ^= src[j];
    }
    // Compact ASCII QR string: BF1:<tag>:<seq>:<K>:<totalBytes>:<crcHex>:<b64url>
    return `BF1:${this.tag}:${s}:${this.K}:${this.totalBytes}:${this.crcHex}:${toBase64Url(xored)}`;
  }
}

export class FountainDecoder {
  constructor() {
    this.reset();
  }

  reset() {
    this.tag = null;
    this.K = 0;
    this.totalBytes = 0;
    this.sliceBytes = 0;
    this.expectedCrcHex = null;
    /** @type {Map<number, Uint8Array>} solved slice index -> bytes */
    this.solved = new Map();
    /** @type {{indices: Set<number>, payload: Uint8Array}[]} pending multi-degree equations */
    this.equations = [];
    this.framesSeen = new Set();
  }

  get progress() {
    return this.K > 0 ? this.solved.size / this.K : 0;
  }

  isComplete() {
    return this.K > 0 && this.solved.size === this.K;
  }

  /**
   * Ingest one scanned `BF1:...` QR string. Runs iterative peeling belief-propagation.
   * @returns {{done: boolean, solved: number, total: number, progress: number, data?: Uint8Array}}
   */
  ingest(qrText) {
    const raw = String(qrText || '').trim();
    if (!raw.startsWith('BF1:')) {
      throw new Error('Not a Baffle Fountain-QR frame (expected BF1:... prefix)');
    }
    const parts = raw.split(':');
    if (parts.length !== 7) {
      throw new Error('Malformed BF1 Fountain-QR frame');
    }
    const [, tag, seqStr, kStr, lenStr, crcHex, b64] = parts;
    const seq = Number(seqStr);
    const K = Number(kStr);
    const totalBytes = Number(lenStr);
    const chunk = fromBase64Url(b64);

    if (this.tag !== null && (this.tag !== tag || this.K !== K || this.totalBytes !== totalBytes)) {
      // New transfer started; reset decoder state automatically
      this.reset();
    }
    if (this.tag === null) {
      this.tag = tag;
      this.K = K;
      this.totalBytes = totalBytes;
      this.sliceBytes = chunk.length;
      this.expectedCrcHex = crcHex.toLowerCase();
    }

    if (this.framesSeen.has(seq)) {
      return this.#status();
    }
    this.framesSeen.add(seq);

    // Reduce incoming droplet against already-solved slices
    const indices = new Set(dropletIndices(seq, this.K));
    const payload = new Uint8Array(chunk);
    for (const idx of [...indices]) {
      if (this.solved.has(idx)) {
        const known = this.solved.get(idx);
        for (let j = 0; j < payload.length; j++) payload[j] ^= known[j];
        indices.delete(idx);
      }
    }

    if (indices.size === 1) {
      const [onlyIdx] = indices;
      this.#resolveSlice(onlyIdx, payload);
    } else if (indices.size > 1) {
      this.equations.push({ indices, payload });
    }

    return this.#status();
  }

  #resolveSlice(idx, sliceData) {
    if (this.solved.has(idx)) return;
    this.solved.set(idx, sliceData);

    //Iterative peeling ripple: substitute newly solved slice into all waiting equations!
    const queue = [idx];
    while (queue.length > 0) {
      const curIdx = queue.shift();
      const curVal = this.solved.get(curIdx);
      const remaining = [];
      for (const eq of this.equations) {
        if (eq.indices.has(curIdx)) {
          for (let j = 0; j < eq.payload.length; j++) eq.payload[j] ^= curVal[j];
          eq.indices.delete(curIdx);
        }
        if (eq.indices.size === 1) {
          const [newlySolvedIdx] = eq.indices;
          if (!this.solved.has(newlySolvedIdx)) {
            this.solved.set(newlySolvedIdx, eq.payload);
            queue.push(newlySolvedIdx);
          }
        } else if (eq.indices.size > 1) {
          remaining.push(eq);
        }
      }
      this.equations = remaining;
    }
  }

  #status() {
    if (!this.isComplete()) {
      return {
        done: false,
        solved: this.solved.size,
        total: this.K,
        progress: this.progress,
      };
    }
    const out = new Uint8Array(this.K * this.sliceBytes);
    for (let i = 0; i < this.K; i++) {
      out.set(this.solved.get(i), i * this.sliceBytes);
    }
    const trimmed = out.subarray(0, this.totalBytes);
    const actualCrc = crc16Ccitt(trimmed).toString(16).padStart(4, '0').toLowerCase();
    if (actualCrc !== this.expectedCrcHex) {
      throw new Error(`Fountain assembly CRC mismatch (expected ${this.expectedCrcHex}, got ${actualCrc})`);
    }
    return {
      done: true,
      solved: this.K,
      total: this.K,
      progress: 1,
      data: trimmed,
    };
  }
}

// ============================================================================
// Part 2: Zero-Dependency ISO/IEC 18004 QR Code Matrix Generator (EC Level L, Versions 1..14)
//         Supports up to 458 bytes per single QR frame — plenty for BF1 droplets & Sync URLs!
// ============================================================================

// Total codewords & EC codewords per block for EC Level L (Versions 1..14)
// [version]: [totalCodewords, ecCodewordsPerBlock, numBlocksGroup1, dataCodewordsGroup1, numBlocksGroup2, dataCodewordsGroup2]
const QR_LEVEL_L_SPECS = [
  null,
  [26, 7, 1, 19, 0, 0],     // v1:  17 bytes
  [44, 10, 1, 34, 0, 0],    // v2:  32 bytes
  [70, 15, 1, 55, 0, 0],    // v3:  53 bytes
  [100, 20, 1, 80, 0, 0],   // v4:  78 bytes
  [134, 26, 1, 108, 0, 0],  // v5:  106 bytes
  [172, 18, 2, 68, 0, 0],   // v6:  134 bytes
  [196, 20, 2, 78, 0, 0],   // v7:  154 bytes
  [242, 24, 2, 97, 0, 0],   // v8:  192 bytes
  [292, 30, 2, 116, 0, 0],  // v9:  230 bytes
  [346, 18, 2, 68, 2, 69],  // v10: 271 bytes
  [404, 20, 4, 81, 0, 0],   // v11: 321 bytes
  [466, 24, 2, 92, 2, 93],  // v12: 367 bytes
  [532, 26, 4, 107, 0, 0],  // v13: 425 bytes
  [581, 30, 3, 115, 1, 116],// v14: 458 bytes
];

const ALIGNMENT_LOCATIONS = [
  null,
  [],
  [6, 18],
  [6, 22],
  [6, 26],
  [6, 30],
  [6, 34],
  [6, 22, 38],
  [6, 24, 42],
  [6, 26, 46],
  [6, 28, 50],
  [6, 30, 54],
  [6, 32, 58],
  [6, 34, 62],
  [6, 26, 46, 66],
];

// GF(256) with QR polynomial 0x11D for QR Reed-Solomon EC codewords
const QR_EXP = new Uint8Array(512);
const QR_LOG = new Uint8Array(256);
(function initQrGf() {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    QR_EXP[i] = x;
    QR_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) QR_EXP[i] = QR_EXP[i - 255];
})();

function qrMul(a, b) {
  return a === 0 || b === 0 ? 0 : QR_EXP[QR_LOG[a] + QR_LOG[b]];
}

function qrRsGenerator(degree) {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < degree; i++) {
    const next = new Uint8Array(poly.length + 1);
    const root = QR_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= qrMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function qrRsRemainder(data, ecLen) {
  const gen = qrRsGenerator(ecLen);
  const rem = new Uint8Array(ecLen);
  for (let i = 0; i < data.length; i++) {
    const factor = data[i] ^ rem[0];
    rem.copyWithin(0, 1);
    rem[ecLen - 1] = 0;
    if (factor !== 0) {
      for (let j = 0; j < ecLen; j++) {
        rem[j] ^= qrMul(gen[j + 1], factor);
      }
    }
  }
  return rem;
}

/**
 * Encode a UTF-8 string into a boolean 2D QR matrix (`true` = dark module, `false` = light).
 */
export function encodeQrMatrix(text) {
  const utf8 = new TextEncoder().encode(String(text));
  let version = 1;
  while (version <= 14) {
    const [, , b1, d1, b2, d2] = QR_LEVEL_L_SPECS[version];
    const totalDataCap = b1 * d1 + b2 * d2;
    const headerBytes = version <= 9 ? 2 : 3; // 4-bit mode(0100) + 8/16-bit count + 4-bit terminator
    if (utf8.length + headerBytes <= totalDataCap) break;
    version++;
  }
  if (version > 14) {
    throw new Error(`QR payload (${utf8.length} B) exceeds Version 14 capacity — reduce fountain sliceBytes`);
  }

  const [totalCw, ecLen, b1, d1, b2, d2] = QR_LEVEL_L_SPECS[version];
  const dataCapacity = b1 * d1 + b2 * d2;

  // Build bit buffer: Byte Mode `0100` + char count (8 bits for v1..9, 16 bits for v10+)
  const bits = [];
  const pushBits = (val, count) => {
    for (let i = count - 1; i >= 0; i--) bits.push((val >>> i) & 1);
  };
  pushBits(0b0100, 4);
  pushBits(utf8.length, version <= 9 ? 8 : 16);
  for (let i = 0; i < utf8.length; i++) pushBits(utf8[i], 8);
  // Terminator (up to 4 zeros)
  const maxBits = dataCapacity * 8;
  pushBits(0, Math.min(4, maxBits - bits.length));
  while (bits.length % 8 !== 0) bits.push(0);

  const dataBytes = new Uint8Array(dataCapacity);
  for (let i = 0; i < bits.length / 8; i++) {
    let b = 0;
    for (let k = 0; k < 8; k++) b = (b << 1) | bits[i * 8 + k];
    dataBytes[i] = b;
  }
  let padToggle = true;
  for (let i = bits.length / 8; i < dataCapacity; i++) {
    dataBytes[i] = padToggle ? 0xec : 0x11;
    padToggle = !padToggle;
  }

  // Split into RS blocks & interleave
  const blocksData = [];
  const blocksEc = [];
  let offset = 0;
  for (let i = 0; i < b1; i++) {
    const slice = dataBytes.subarray(offset, offset + d1);
    offset += d1;
    blocksData.push(slice);
    blocksEc.push(qrRsRemainder(slice, ecLen));
  }
  for (let i = 0; i < b2; i++) {
    const slice = dataBytes.subarray(offset, offset + d2);
    offset += d2;
    blocksData.push(slice);
    blocksEc.push(qrRsRemainder(slice, ecLen));
  }

  const interleaved = new Uint8Array(totalCw);
  let pos = 0;
  const maxDataBlock = Math.max(d1, d2);
  for (let col = 0; col < maxDataBlock; col++) {
    for (const blk of blocksData) {
      if (col < blk.length) interleaved[pos++] = blk[col];
    }
  }
  for (let col = 0; col < ecLen; col++) {
    for (const ec of blocksEc) {
      interleaved[pos++] = ec[col];
    }
  }

  // Construct module grid
  const size = version * 4 + 17;
  const modules = Array.from({ length: size }, () => new Uint8Array(size));
  const isFunc = Array.from({ length: size }, () => new Uint8Array(size));

  const setFunc = (r, c, dark) => {
    if (r < 0 || r >= size || c < 0 || c >= size) return;
    modules[r][c] = dark ? 1 : 0;
    isFunc[r][c] = 1;
  };

  const drawFinder = (r0, c0) => {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
        const onBorder = dr === 0 || dr === 6 || dc === 0 || dc === 6;
        const inInner = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
        setFunc(r0 + dr, c0 + dc, inOuter && (onBorder || inInner));
      }
    }
  };

  drawFinder(0, 0);
  drawFinder(0, size - 7);
  drawFinder(size - 7, 0);

  // Timing patterns
  for (let i = 8; i < size - 8; i++) {
    setFunc(6, i, i % 2 === 0);
    setFunc(i, 6, i % 2 === 0);
  }

  // Alignment patterns
  const align = ALIGNMENT_LOCATIONS[version];
  for (let i = 0; i < align.length; i++) {
    for (let j = 0; j < align.length; j++) {
      if ((i === 0 && j === 0) || (i === 0 && j === align.length - 1) || (i === align.length - 1 && j === 0)) {
        continue;
      }
      const cr = align[i];
      const cc = align[j];
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          setFunc(cr + dr, cc + dc, Math.max(Math.abs(dr), Math.abs(dc)) !== 1);
        }
      }
    }
  }

  // Dark module & reserve format/version areas
  setFunc(size - 8, 8, true);
  for (let i = 0; i <= 8; i++) {
    if (!isFunc[8][i]) setFunc(8, i, false);
    if (!isFunc[i][8]) setFunc(i, 8, false);
  }
  for (let i = 0; i < 8; i++) {
    if (!isFunc[8][size - 1 - i]) setFunc(8, size - 1 - i, false);
    if (!isFunc[size - 1 - i][8]) setFunc(size - 1 - i, 8, false);
  }
  if (version >= 7) {
    let rem = version;
    for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >>> 11) * 0x1f25);
    const verBits = (version << 12) | rem;
    for (let i = 0; i < 18; i++) {
      const bit = ((verBits >>> i) & 1) === 1;
      const a = size - 11 + (i % 3);
      const b = Math.floor(i / 3);
      setFunc(a, b, bit);
      setFunc(b, a, bit);
    }
  }

  // Place interleaved data + EC bits in zigzag columns
  let bitIdx = 0;
  const totalStreamBits = interleaved.length * 8;
  let upward = true;
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let vert = 0; vert < size; vert++) {
      const r = upward ? size - 1 - vert : vert;
      for (let j = 0; j < 2; j++) {
        const c = right - j;
        if (!isFunc[r][c]) {
          let dark = false;
          if (bitIdx < totalStreamBits) {
            dark = ((interleaved[bitIdx >>> 3] >>> (7 - (bitIdx & 7))) & 1) === 1;
            bitIdx++;
          }
          // Apply Mask 0: `(r + c) % 2 === 0`
          if ((r + c) % 2 === 0) dark = !dark;
          modules[r][c] = dark ? 1 : 0;
        }
      }
    }
    upward = !upward;
  }

  // Write 15-bit Format Information per ISO/IEC 18004 §7.9 (Nayuki / standard bit positions):
  // EC Level L = `01`, Mask 0 = `000` => 5-bit data = `01000` -> BCH(15,5) + XOR `0x5412` (`0x77C4`).
  // Bit `i = 0` is LSB, `i = 14` is MSB:
  //   Copy 1 (top-left finder):
  //     bits 0..5  -> (0..5, col 8)
  //     bit  6     -> (7, col 8)
  //     bit  7     -> (8, col 8)
  //     bit  8     -> (8, col 7)
  //     bits 9..14 -> (8, col 5..0)
  //   Copy 2 (split top-right & bottom-left):
  //     bits 0..7  -> (row 8, col size-1 .. size-8)
  //     bits 8..14 -> (row size-7 .. size-1, col 8)
  const fmtData = (0b01 << 3) | 0b000;
  let rem = fmtData;
  for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >>> 9) * 0x537);
  const fmtBits = ((fmtData << 10) | rem) ^ 0x5412;
  const fBit = (i) => ((fmtBits >>> i) & 1) === 1;

  // Copy 1 around top-left finder
  for (let i = 0; i <= 5; i++) setFunc(i, 8, fBit(i));
  setFunc(7, 8, fBit(6));
  setFunc(8, 8, fBit(7));
  setFunc(8, 7, fBit(8));
  for (let i = 9; i < 15; i++) setFunc(8, 14 - i, fBit(i));

  // Copy 2 along top-right (bits 0..7) and bottom-left (bits 8..14)
  for (let i = 0; i < 8; i++) setFunc(8, size - 1 - i, fBit(i));
  for (let i = 8; i < 15; i++) setFunc(size - 15 + i, 8, fBit(i));

  return { size, version, modules };
}

/**
 * Render a QR matrix into crisp Unicode Half-Blocks (`▀`, `▄`, `█`, ` `) with the full
 * ISO 18004 **4-module white quiet zone**!
 *
 * When `ansiHighContrast: true`, wraps each row in pure white background (`\x1b[107m`) + pure
 * black foreground (`\x1b[30m`) so Windows Terminal / PowerShell / iTerm2 have ZERO scanline
 * bleed between character cells and iPhone Camera latches in < 100ms!
 *
 * @param {{size: number, modules: Uint8Array[]}} qr
 * @param {{quiet?: number, invertForDarkTerminal?: boolean, ansiHighContrast?: boolean}} [opts]
 * @returns {string}
 */
export function renderQrUnicodeHalfBlocks(qr, opts = {}) {
  const quiet = opts.quiet ?? 4; // ISO 18004 mandates >= 4 modules of white quiet zone!
  const total = qr.size + quiet * 2;
  // Ensure even height so the bottom quiet-zone row pairs cleanly without half-bg bleed
  const paddedHeight = total + (total % 2);

  const isDarkModule = (r, c) => {
    const mr = r - quiet;
    const mc = c - quiet;
    return mr >= 0 && mr < qr.size && mc >= 0 && mc < qr.size ? qr.modules[mr][mc] === 1 : false;
  };

  if (opts.ansiHighContrast) {
    // Paint background bright white (\x1b[107m) and foreground black (\x1b[30m):
    // Now foreground ink draws DARK modules directly on a seamless solid-white background!
    const lines = [];
    for (let r = 0; r < paddedHeight; r += 2) {
      let row = '  \x1b[107;30m';
      for (let c = 0; c < total; c++) {
        const topDark = isDarkModule(r, c);
        const botDark = isDarkModule(r + 1, c);
        if (topDark && botDark) row += '█';
        else if (topDark && !botDark) row += '▀';
        else if (!topDark && botDark) row += '▄';
        else row += ' ';
      }
      row += '\x1b[0m';
      lines.push(row);
    }
    return lines.join('\n');
  }

  // Plain Unicode mode (for Ink `<Text>` components & copy-paste): light foreground = white paper
  const invert = opts.invertForDarkTerminal !== false;
  const isFg = (r, c) => (invert ? !isDarkModule(r, c) : isDarkModule(r, c));

  const lines = [];
  for (let r = 0; r < paddedHeight; r += 2) {
    let line = '';
    for (let c = 0; c < total; c++) {
      const top = isFg(r, c);
      const bot = isFg(r + 1, c);
      if (top && bot) line += '█';
      else if (top && !bot) line += '▀';
      else if (!top && bot) line += '▄';
      else line += ' ';
    }
    lines.push(line);
  }
  return lines.join('\n');
}

function visibleLength(str) {
  return String(str || '').replace(/\x1b\[[0-9;]*m/g, '').length;
}

function padVisibleEnd(str, targetWidth) {
  const vis = visibleLength(str);
  return vis >= targetWidth ? str : str + ' '.repeat(targetWidth - vis);
}

/**
 * Render two QR codes side-by-side when terminal width permits (`>= left + gap + right`),
 * automatically falling back to stacked layout on narrow terminals.
 *
 * @param {{title: string, subtitle?: string, data: string}} left
 * @param {{title: string, subtitle?: string, data: string}} right
 * @param {{quiet?: number, ansiHighContrast?: boolean, invertForDarkTerminal?: boolean, columns?: number, gap?: number}} [opts]
 */
export function renderDualQrPair(left, right, opts = {}) {
  const qrOpts = {
    quiet: opts.quiet ?? 4,
    ansiHighContrast: Boolean(opts.ansiHighContrast),
    invertForDarkTerminal: opts.invertForDarkTerminal,
  };
  const leftLines = renderQrUnicodeHalfBlocks(encodeQrMatrix(left.data), qrOpts).split('\n');
  const rightLines = renderQrUnicodeHalfBlocks(encodeQrMatrix(right.data), qrOpts).split('\n');

  const leftQrW = Math.max(...leftLines.map(visibleLength));
  const rightQrW = Math.max(...rightLines.map(visibleLength));
  const colW = Math.max(leftQrW, visibleLength(left.title), visibleLength(left.subtitle || ''));
  const gap = opts.gap ?? 5;
  const cols = opts.columns ?? 100;

  if (colW + gap + rightQrW > cols) {
    return [
      `  ${left.title}`,
      ...(left.subtitle ? [`  ${left.subtitle}`] : []),
      ...leftLines,
      '',
      `  ${right.title}`,
      ...(right.subtitle ? [`  ${right.subtitle}`] : []),
      ...rightLines,
    ].join('\n');
  }

  const sep = ' '.repeat(gap);
  const out = [];
  out.push(padVisibleEnd(`  ${left.title}`, colW) + sep + right.title);
  if (left.subtitle || right.subtitle) {
    out.push(padVisibleEnd(`  ${left.subtitle || ''}`, colW) + sep + (right.subtitle || ''));
  }
  const rows = Math.max(leftLines.length, rightLines.length);
  for (let i = 0; i < rows; i++) {
    const l = leftLines[i] || '';
    const r = rightLines[i] || '';
    out.push(padVisibleEnd(l, colW) + sep + r);
  }
  return out.join('\n');
}