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

function findErrors(errLocReversed, nmess) {
  const errs = errLocReversed.length - 1;
  const errPos = [];
  for (let i = 0; i < nmess; i++) {
    if (polyEval(errLocReversed, gfPow(2, i)) === 0) {
      errPos.push(nmess - 1 - i);
    }
  }
  if (errPos.length !== errs) {
    throw new Error('Reed-Solomon Chien search could not locate all corrupted symbols');
  }
  return errPos;
}

function correctErrata(msgIn, synd, errPos) {
  const msg = new Uint8Array(msgIn);
  const coefPos = errPos.map((p) => msg.length - 1 - p);

  // Errata locator polynomial: prod(1 - X * 2^coefPos[i])
  let eLoc = new Uint8Array([1]);
  for (const pos of coefPos) {
    const x = gfPow(2, pos);
    eLoc = polyMul(eLoc, new Uint8Array([x, 1]));
  }

  // Syndrome polynomial reversed: [synd[NSYM], ..., synd[1]]
  const syndRev = new Uint8Array(NSYM);
  for (let i = 0; i < NSYM; i++) syndRev[i] = synd[NSYM - i];

  // Errata evaluator Omega(X) = (S(X) * Lambda(X)) mod X^(NSYM)
  const prod = polyMul(syndRev, eLoc);
  const omega = prod.subarray(prod.length - NSYM);

  const X = coefPos.map((c) => gfPow(2, c));
  for (let i = 0; i < X.length; i++) {
    const XiInv = gfInv(X[i]);
    let errLocPrime = 1;
    for (let j = 0; j < X.length; j++) {
      if (j !== i) {
        errLocPrime = gfMul(errLocPrime, 1 ^ gfMul(XiInv, X[j]));
      }
    }
    if (errLocPrime === 0) throw new Error('RS Forney zero denominator');
    const y = polyEval(omega, XiInv);
    const magnitude = gfDiv(gfMul(X[i], y), errLocPrime);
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
  const errLocRev = new Uint8Array(errLoc.length);
  for (let i = 0; i < errLoc.length; i++) errLocRev[i] = errLoc[errLoc.length - 1 - i];

  const errPos = findErrors(errLocRev, codeword.length);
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
  const src = Buffer.from(payload);
  const framed = Buffer.alloc(2 + src.length);
  framed.writeUInt16BE(src.length, 0);
  src.copy(framed, 2);

  const chunks = [];
  for (let off = 0; off < framed.length; off += K) {
    const slice = framed.subarray(off, Math.min(off + K, framed.length));
    chunks.push(Buffer.from(rsEncodeBlock(slice)));
  }
  return Buffer.concat(chunks);
}

/**
 * Multi-block RS(255,223) decode, returning `{data: Buffer, corrected: number}`.
 */
export function rsDecode(encoded) {
  const buf = Buffer.from(encoded);
  const chunks = [];
  let totalCorrected = 0;
  let off = 0;
  while (off < buf.length) {
    const blkLen = Math.min(N, buf.length - off);
    const { data, corrected } = rsDecodeBlock(buf.subarray(off, off + blkLen));
    chunks.push(Buffer.from(data));
    totalCorrected += corrected;
    off += blkLen;
  }
  const joined = Buffer.concat(chunks);
  if (joined.length < 2) throw new Error('RS decoded payload too short');
  const expectedLen = joined.readUInt16BE(0);
  if (2 + expectedLen > joined.length) {
    throw new Error(`RS length header mismatch (${expectedLen} > ${joined.length - 2})`);
  }
  return {
    data: joined.subarray(2, 2 + expectedLen),
    corrected: totalCorrected,
  };
}