/**
 * Pure-JS Reed-Solomon `(255, 223)` Forward Error Correction over GF(2^8).
 *
 * Primitive polynomial: x^8 + x^4 + x^3 + x^2 + 1 (`0x11D`), generator root alpha = 2.
 * Corrects up to `t = 16` arbitrary corrupted bytes per 255-byte codeword block (or bursts
 * of up to 128 consecutive corrupted bits!) across noisy PSTN G.711, Bluetooth A2DP, or
 * room acoustic links — with zero native build dependencies.
 */

const PRIM = 0x11d;
const N = 255;
const NSYM = 32; // 255 - 223 = 32 parity bytes => corrects up to 16 symbol errors per block
const K = N - NSYM; // 223 data bytes per block

const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);

(function initTables() {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= PRIM;
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

function gfMul(a, b) {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function gfDiv(a, b) {
  if (b === 0) throw new Error('GF(2^8) division by zero');
  if (a === 0) return 0;
  return GF_EXP[(GF_LOG[a] + 255 - GF_LOG[b]) % 255];
}

function gfPow(x, power) {
  return GF_EXP[(GF_LOG[x] * power) % 255];
}

function gfInv(x) {
  if (x === 0) throw new Error('GF(2^8) inverse of zero');
  return GF_EXP[255 - GF_LOG[x]];
}

function polyScale(p, x) {
  const out = new Uint8Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = gfMul(p[i], x);
  return out;
}

function polyAdd(p, q) {
  const out = new Uint8Array(Math.max(p.length, q.length));
  for (let i = 0; i < p.length; i++) out[i + out.length - p.length] = p[i];
  for (let i = 0; i < q.length; i++) out[i + out.length - q.length] ^= q[i];
  return out;
}

function polyMul(p, q) {
  const out = new Uint8Array(p.length + q.length - 1);
  for (let j = 0; j < q.length; j++) {
    for (let i = 0; i < p.length; i++) {
      out[i + j] ^= gfMul(p[i], q[j]);
    }
  }
  return out;
}

function polyEval(p, x) {
  let y = p[0];
  for (let i = 1; i < p.length; i++) {
    y = gfMul(y, x) ^ p[i];
  }
  return y;
}

const GEN_POLY = (function buildGenerator() {
  let g = new Uint8Array([1]);
  for (let i = 0; i < NSYM; i++) {
    g = polyMul(g, new Uint8Array([1, gfPow(2, i)]));
  }
  return g;
})();

/** Encode up to 223 bytes into `msg.length + 32` bytes (shortened RS(255,223)). */
export function rsEncodeBlock(msg) {
  if (msg.length > K) throw new Error(`RS block exceeds ${K} bytes`);
  const out = new Uint8Array(msg.length + NSYM);
  out.set(msg, 0);
  for (let i = 0; i < msg.length; i++) {
    const coef = out[i];
    if (coef !== 0) {
      for (let j = 1; j < GEN_POLY.length; j++) {
        out[i + j] ^= gfMul(GEN_POLY[j], coef);
      }
    }
  }
  // Restore systematic message prefix
  out.set(msg, 0);
  return out;
}

function calcSyndromes(msg) {
  const synd = new Uint8Array(NSYM + 1);
  synd[0] = 0;
  for (let i = 0; i < NSYM; i++) {
    synd[i + 1] = polyEval(msg, gfPow(2, i));
  }
  return synd;
}

function findErrorLocator(synd) {
  let errLoc = new Uint8Array([1]);
  let oldLoc = new Uint8Array([1]);

  for (let i = 0; i < NSYM; i++) {
    const k = i + 1;
    let delta = synd[k];
    for (let j = 1; j < errLoc.length; j++) {
      delta ^= gfMul(errLoc[errLoc.length - 1 - j], synd[k - j]);
    }
    const shiftedOld = new Uint8Array(oldLoc.length + 1);
    shiftedOld.set(oldLoc, 0);
    oldLoc = shiftedOld;

    if (delta !== 0) {
      if (oldLoc.length > errLoc.length) {
        const newLoc = polyScale(oldLoc, delta);
        oldLoc = polyScale(errLoc, gfInv(delta));
        errLoc = newLoc;
      }
      errLoc = polyAdd(errLoc, polyScale(oldLoc, delta));
    }
  }

  let leadingZeros = 0;
  while (leadingZeros < errLoc.length - 1 && errLoc[leadingZeros] === 0) leadingZeros++;
  errLoc = errLoc.subarray(leadingZeros);

  const errs = errLoc.length - 1;
  if (errs * 2 > NSYM) {
    throw new Error(`Too many Reed-Solomon symbol errors (${errs} > ${NSYM / 2})`);
  }
  return errLoc;
}

/**
 * Chien root search for `errLoc` (`Lambda(x) = 1 + L_1 x + ... + L_v x^v`, stored high-degree first
 * `[L_v, ..., L_1, 1]`), where error at array index `pos` (`degree d = nmess - 1 - pos`) corresponds
 * to root `x = X_pos^{-1} = 2^{-d} = 2^{(255 - d) % 255}`.
 */
function findErrors(errLoc, nmess) {
  const errs = errLoc.length - 1;
  const errPos = [];
  for (let pos = 0; pos < nmess; pos++) {
    const deg = nmess - 1 - pos;
    const xInv = gfPow(2, (255 - (deg % 255)) % 255);
    if (polyEval(errLoc, xInv) === 0) {
      errPos.push(pos);
    }
  }
  if (errPos.length !== errs) {
    throw new Error('Reed-Solomon Chien search could not locate all corrupted symbols');
  }
  return errPos;
}

/**
 * Forney error-value formula for generator `g(x) = prod_{i=0}^{NSYM-1} (x - 2^i)` (`fcr = 0`):
 *   - `S(x) = S_0 + S_1 x + ... + S_{NSYM-1} x^{NSYM-1}`
 *   - `Lambda(x) = prod_k (1 - X_k x)` where `X_k = 2^{deg_k}` (`deg_k = msg.length - 1 - errPos[k]`)
 *   - `Omega(x) = (S(x) * Lambda(x)) mod x^{NSYM}`
 *   - Since `fcr = 0`: `e_k = X_k * Omega(X_k^{-1}) / Lambda'(X_k^{-1})`, and over GF(2^8)
 *     `X_k^{-1} * Lambda'(X_k^{-1}) = prod_{j != k} (1 + X_j * X_k^{-1})`, so
 *     `e_k = Omega(X_k^{-1}) / prod_{j != k} (1 ^ (X_j * X_k^{-1}))`!
 */
function correctErrata(msgIn, synd, errPos) {
  const msg = new Uint8Array(msgIn);
  const coefPos = errPos.map((p) => msg.length - 1 - p);

  // Lambda(x) in high-to-low degree order `[L_v, ..., L_1, 1]`: prod (X_k * x + 1)
  let eLoc = new Uint8Array([1]);
  for (const deg of coefPos) {
    const Xk = gfPow(2, deg);
    eLoc = polyMul(eLoc, new Uint8Array([Xk, 1]));
  }

  // S(x) in high-to-low degree order `[synd[NSYM], ..., synd[1]]` = `S_{NSYM-1} x^{NSYM-1} + ... + S_0`
  const syndPoly = new Uint8Array(NSYM);
  for (let i = 0; i < NSYM; i++) syndPoly[i] = synd[NSYM - i];

  // Omega(x) = (S(x) * Lambda(x)) mod x^{NSYM} -> keep lowest `NSYM` terms (rightmost `NSYM` elements!)
  const prod = polyMul(syndPoly, eLoc);
  const omega = prod.length >= NSYM ? prod.subarray(prod.length - NSYM) : prod;

  const X = coefPos.map((d) => gfPow(2, d));
  for (let i = 0; i < X.length; i++) {
    const XiInv = gfInv(X[i]);
    let denom = 1;
    for (let j = 0; j < X.length; j++) {
      if (j !== i) {
        denom = gfMul(denom, 1 ^ gfMul(X[j], XiInv));
      }
    }
    if (denom === 0) throw new Error('RS Forney zero denominator');
    const num = polyEval(omega, XiInv);
    const magnitude = gfDiv(num, denom);
    msg[errPos[i]] ^= magnitude;
  }
  return msg;
}

/**
 * Decode a single shortened RS(255,223) block, returning `{data: Uint8Array, corrected: number}`.
 */
export function rsDecodeBlock(codeword) {
  if (codeword.length <= NSYM || codeword.length > N) {
    throw new Error(`Invalid RS codeword length ${codeword.length}`);
  }
  const synd = calcSyndromes(codeword);
  let hasError = false;
  for (let i = 1; i <= NSYM; i++) {
    if (synd[i] !== 0) {
      hasError = true;
      break;
    }
  }
  if (!hasError) {
    return { data: codeword.subarray(0, codeword.length - NSYM), corrected: 0 };
  }

  const errLoc = findErrorLocator(synd);
  const errPos = findErrors(errLoc, codeword.length);
  const fixed = correctErrata(codeword, synd, errPos);
  const check = calcSyndromes(fixed);
  for (let i = 1; i <= NSYM; i++) {
    if (check[i] !== 0) throw new Error('RS post-correction syndrome check failed');
  }
  return {
    data: fixed.subarray(0, fixed.length - NSYM),
    corrected: errPos.length,
  };
}

/**
 * Multi-block RS(255,223) encode for arbitrary payload lengths (`0..4096` bytes).
 * Prepends a 2-byte big-endian length header inside the protected stream.
 */
export function rsEncode(payload) {
  const src = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const framed = new Uint8Array(2 + src.length);
  framed[0] = (src.length >> 8) & 0xff;
  framed[1] = src.length & 0xff;
  framed.set(src, 2);

  const blocks = [];
  let totalLen = 0;
  for (let off = 0; off < framed.length; off += K) {
    const slice = framed.subarray(off, Math.min(off + K, framed.length));
    const blk = rsEncodeBlock(slice);
    blocks.push(blk);
    totalLen += blk.length;
  }
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const b of blocks) {
    out.set(b, pos);
    pos += b.length;
  }
  return typeof Buffer !== 'undefined' ? Buffer.from(out.buffer, out.byteOffset, out.byteLength) : out;
}

/**
 * Multi-block RS(255,223) decode, returning `{data: Uint8Array|Buffer, corrected: number}`.
 * Portable across Node and Browser (no hard `Buffer` dependency).
 */
export function rsDecode(encoded) {
  const buf = encoded instanceof Uint8Array ? encoded : new Uint8Array(encoded);
  const chunks = [];
  let totalLen = 0;
  let totalCorrected = 0;
  let off = 0;
  while (off < buf.length) {
    const blkLen = Math.min(N, buf.length - off);
    const { data, corrected } = rsDecodeBlock(buf.subarray(off, off + blkLen));
    const copy = new Uint8Array(data);
    chunks.push(copy);
    totalLen += copy.length;
    totalCorrected += corrected;
    off += blkLen;
  }
  const joined = new Uint8Array(totalLen);
  let pos = 0;
  for (const c of chunks) {
    joined.set(c, pos);
    pos += c.length;
  }
  if (joined.length < 2) throw new Error('RS decoded payload too short');
  const expectedLen = (joined[0] << 8) | joined[1];
  if (2 + expectedLen > joined.length) {
    throw new Error(`RS length header mismatch (${expectedLen} > ${joined.length - 2})`);
  }
  const slice = joined.subarray(2, 2 + expectedLen);
  return {
    data: typeof Buffer !== 'undefined' ? Buffer.from(slice.buffer, slice.byteOffset, slice.byteLength) : slice,
    corrected: totalCorrected,
  };
}