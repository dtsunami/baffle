/**
 * Phone Unlock Broker — 10-second P-256 sealed-challenge vault unlock.
 *
 * Flow:
 *   1. Rig creates a one-time challenge (ephemeral P-256 keypair, 10s TTL).
 *   2. Phone scans the QR, authenticates with Face ID / Touch ID / device passcode
 *      (native Secure Enclave shell) or types the passphrase (PWA fallback).
 *   3. Phone seals the passphrase to the rig public key (ECDH P-256 + HKDF-SHA256
 *      + AES-256-GCM) and POSTs the envelope. The passphrase is never sent in
 *      plaintext and never touches transcript / LLM context / shell history.
 *   4. Rig decrypts in RAM, calls Vault.unlock(), zeroes the buffer, and grants a
 *      timed reveal/admin window (default 10 minutes).
 */
import crypto from 'node:crypto';

export const PHONE_UNLOCK_TTL_MS = 10_000;
export const PHONE_UNLOCK_REVEAL_MS = 600_000;
export const PHONE_UNLOCK_ADMIN_MS = 600_000;
const HKDF_INFO = 'baffle-phone-unlock-v1';

function rawPublicKeyBytes(publicKey) {
  const der = publicKey.export({ type: 'spki', format: 'der' });
  return Buffer.from(der.subarray(der.length - 65)); // uncompressed P-256 point
}

function importPublicKey(b64) {
  return crypto.createPublicKey({ key: Buffer.from(String(b64 || ''), 'base64'), format: 'der', type: 'spki' });
}

function deriveAesKey(shared, salt) {
  return Buffer.from(crypto.hkdfSync('sha256', shared, salt, Buffer.from(HKDF_INFO), 32));
}

export function generateP256Keypair() {
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'P-256' });
  return {
    publicKey,
    privateKey,
    publicKeyB64: publicKey.export({ type: 'spki', format: 'der' }).toString('base64'),
  };
}

export async function sealToP256PublicKeyBrowser(plaintext, publicKeyB64) {
  const spki = Uint8Array.from(typeof Buffer !== 'undefined' ? Buffer.from(publicKeyB64, 'base64') : Uint8Array.from(atob(publicKeyB64), (c) => c.charCodeAt(0)));
  const recipient = await crypto.subtle.importKey('spki', spki, { name: 'ECDH', namedCurve: 'P-256' }, false, []);
  const eph = await crypto.subtle.generateKey({ name: 'ECDH', namedCurve: 'P-256' }, true, ['deriveBits']);
  const shared = new Uint8Array(await crypto.subtle.deriveBits({ name: 'ECDH', public: recipient }, eph.privateKey, 256));
  const ephPubRaw = new Uint8Array(await crypto.subtle.exportKey('raw', eph.publicKey));
  const key = await crypto.subtle.importKey('raw', shared, 'HKDF', false, ['deriveKey']);
  const aesKey = await crypto.subtle.deriveKey(
    { name: 'HKDF', hash: 'SHA-256', salt: ephPubRaw, info: new TextEncoder().encode(HKDF_INFO) },
    key,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt'],
  );
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ct = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, aesKey, new TextEncoder().encode(String(plaintext))));
  const ephPubDer = new Uint8Array(await crypto.subtle.exportKey('spki', eph.publicKey));
  const b64 = (u8) => {
    let s = '';
    for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode(...u8.subarray(i, i + 8192));
    return btoa(s);
  };
  return { scheme: 'p256-hkdf-aesgcm', ephPub: b64(ephPubDer), iv: b64(iv), ct: b64(ct) };
}

export function sealToP256PublicKey(plaintext, publicKeyB64) {
  const recipient = importPublicKey(publicKeyB64);
  const eph = crypto.generateKeyPairSync('ec', { namedCurve: 'P-256' });
  const shared = crypto.diffieHellman({ privateKey: eph.privateKey, publicKey: recipient });
  const key = deriveAesKey(shared, rawPublicKeyBytes(eph.publicKey));
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv('aes-256-gcm', key, iv);
  const ct = Buffer.concat([cipher.update(Buffer.from(String(plaintext), 'utf8')), cipher.final(), cipher.getAuthTag()]);
  key.fill(0);
  shared.fill(0);
  return {
    scheme: 'p256-hkdf-aesgcm',
    ephPub: eph.publicKey.export({ type: 'spki', format: 'der' }).toString('base64'),
    iv: iv.toString('base64'),
    ct: ct.toString('base64'),
  };
}

export function openP256Sealed(envelope, privateKey) {
  if (!envelope || envelope.scheme !== 'p256-hkdf-aesgcm') {
    throw new Error('Unsupported phone-unlock envelope scheme');
  }
  const ephPub = importPublicKey(envelope.ephPub);
  const shared = crypto.diffieHellman({ privateKey, publicKey: ephPub });
  const key = deriveAesKey(shared, rawPublicKeyBytes(ephPub));
  const ct = Buffer.from(envelope.ct, 'base64');
  const decipher = crypto.createDecipheriv('aes-256-gcm', key, Buffer.from(envelope.iv, 'base64'));
  decipher.setAuthTag(ct.subarray(ct.length - 16));
  try {
    return Buffer.concat([decipher.update(ct.subarray(0, ct.length - 16)), decipher.final()]).toString('utf8');
  } finally {
    key.fill(0);
    shared.fill(0);
  }
}

export class PhoneUnlockBroker {
  constructor({ ttlMs = PHONE_UNLOCK_TTL_MS, maxPending = 5 } = {}) {
    this.ttlMs = ttlMs;
    this.maxPending = maxPending;
    this.challenges = new Map();
  }

  prune() {
    const now = Date.now();
    for (const [id, c] of this.challenges) {
      if (c.status === 'pending' && c.expiresAt <= now) {
        c.privateKey = null;
        this.challenges.delete(id);
      } else if (c.status === 'consumed' && now - c.consumedAt > 60_000) {
        this.challenges.delete(id);
      }
    }
  }

  createChallenge({ revealMs = PHONE_UNLOCK_REVEAL_MS, adminMs = PHONE_UNLOCK_ADMIN_MS, source = 'tui' } = {}) {
    this.prune();
    const pending = [...this.challenges.values()].filter((c) => c.status === 'pending').length;
    if (pending >= this.maxPending) throw new Error('Too many pending phone-unlock challenges — wait for one to expire');
    const kp = generateP256Keypair();
    const id = crypto.randomBytes(16).toString('hex');
    const challenge = {
      id,
      privateKey: kp.privateKey,
      publicKeyB64: kp.publicKeyB64,
      expiresAt: Date.now() + this.ttlMs,
      revealMs,
      adminMs,
      source,
      status: 'pending',
      result: null,
      createdAt: Date.now(),
      consumedAt: 0,
    };
    this.challenges.set(id, challenge);
    return { id, publicKey: kp.publicKeyB64, expiresAt: challenge.expiresAt, ttlMs: this.ttlMs, revealMs, adminMs, source };
  }

  getChallenge(id) {
    this.prune();
    const c = this.challenges.get(String(id || ''));
    if (!c) return null;
    return { id: c.id, publicKey: c.publicKeyB64, expiresAt: c.expiresAt, status: c.status, revealMs: c.revealMs, adminMs: c.adminMs, source: c.source };
  }

  submitUnlock(id, envelope) {
    this.prune();
    const c = this.challenges.get(String(id || ''));
    if (!c || c.status !== 'pending' || c.expiresAt <= Date.now() || !c.privateKey) {
      return { ok: false, error: 'Invalid or expired unlock challenge' };
    }
    let passphrase;
    try {
      passphrase = openP256Sealed(envelope, c.privateKey);
    } catch {
      return { ok: false, error: 'Invalid or expired unlock challenge' };
    }
    if (!passphrase) return { ok: false, error: 'Invalid or expired unlock challenge' };
    c.status = 'consumed';
    c.consumedAt = Date.now();
    c.result = { passphrase, revealMs: c.revealMs, adminMs: c.adminMs, source: c.source };
    c.privateKey = null;
    return { ok: true };
  }

  async waitForUnlock(id, timeoutMs = this.ttlMs + 2000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const c = this.challenges.get(String(id || ''));
      if (c?.status === 'consumed' && c.result) {
        const r = c.result;
        c.result = null;
        return r;
      }
      if (!c || c.expiresAt <= Date.now()) throw new Error('Phone unlock challenge expired — retry');
      await new Promise((r) => setTimeout(r, 50));
    }
    throw new Error('Timed out waiting for phone unlock');
  }

  dispose() {
    for (const c of this.challenges.values()) c.privateKey = null;
    this.challenges.clear();
  }
}

export function buildUnlockQrPayload(challenge, baseUrl) {
  const base = String(baseUrl || '').replace(/\/+$/, '');
  return JSON.stringify({
    v: 1,
    type: 'baffle-unlock',
    id: challenge.id,
    pub: challenge.publicKey,
    exp: challenge.expiresAt,
    url: base ? base + '/api/vault/phone-unlock/' + challenge.id + '/submit' : '/api/vault/phone-unlock/' + challenge.id + '/submit',
  });
}

export function parseUnlockQrPayload(text) {
  const raw = String(text || '').trim();
  if (!raw) return null;
  if (raw.startsWith('baffle://unlock')) {
    try {
      const u = new URL(raw);
      const p = u.searchParams;
      if (p.get('v') !== '1' || !p.get('id') || !p.get('pub') || !p.get('url')) return null;
      return { v: 1, type: 'baffle-unlock', id: p.get('id'), pub: p.get('pub'), exp: Number(p.get('exp') || 0), url: p.get('url') };
    } catch { return null; }
  }
  try {
    const p = JSON.parse(raw);
    if (p?.v !== 1 || p?.type !== 'baffle-unlock' || !p.id || !p.pub || !p.url) return null;
    return { v: 1, type: 'baffle-unlock', id: String(p.id), pub: String(p.pub), exp: Number(p.exp || 0), url: String(p.url) };
  } catch { return null; }
}

export function grantReveal(session, { revealMs = PHONE_UNLOCK_REVEAL_MS, adminMs = PHONE_UNLOCK_ADMIN_MS } = {}) {
  if (!session) return { revealUntil: 0, adminUntil: 0 };
  session.revealUntil = Date.now() + revealMs;
  session.adminUntil = Date.now() + adminMs;
  return { revealUntil: session.revealUntil, adminUntil: session.adminUntil };
}

export function isRevealActive(session) {
  return Boolean(session?.vault?.unlocked && session.revealUntil > Date.now());
}

export function isAdminActive(session) {
  return Boolean(session?.vault?.unlocked && session.adminUntil > Date.now());
}

export function clearReveal(session) {
  if (session) { session.revealUntil = 0; session.adminUntil = 0; }
}

export function startPhoneUnlock(session, { baseUrl = '', source = 'tui', revealMs, adminMs } = {}) {
  if (!session?.phoneUnlock) throw new Error('Phone unlock broker is not attached to this session');
  const challenge = session.phoneUnlock.createChallenge({ revealMs, adminMs, source });
  return { ...challenge, qrPayload: buildUnlockQrPayload(challenge, baseUrl) };
}

export async function completePhoneUnlock(session, id, timeoutMs) {
  if (!session?.phoneUnlock) throw new Error('Phone unlock broker is not attached to this session');
  const result = await session.phoneUnlock.waitForUnlock(id, timeoutMs);
  try {
    const info = await session.vault.unlock(result.passphrase);
    grantReveal(session, { revealMs: result.revealMs, adminMs: result.adminMs });
    return info;
  } catch (err) {
    clearReveal(session);
    throw err;
  }
}
