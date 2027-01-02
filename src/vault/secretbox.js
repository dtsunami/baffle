/**
 * Argon2id + XChaCha20-Poly1305 Vault & X25519 Ephemeral Sealed Boxes.
 *
 * Uses `libsodium-wrappers-sumo` (pure WASM, zero node-gyp) when installed, with a
 * built-in Node 22 `crypto.scryptSync` + `aes-256-gcm` / X25519 fallback if run before
 * `npm install` completes, while preferring WASM Argon2id + XChaCha20-Poly1305 in production.
 *
 * Ephemeral lifecycle invariant:
 *   `wipe()` zeroes in-RAM master key buffers and clears the unlocked secret map on exit.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { createRequire } from 'node:module';

let _sodium = null;
let _sodiumLoaded = false;

export async function getSodium() {
  if (_sodiumLoaded) return _sodium;
  _sodiumLoaded = true;
  // `libsodium-wrappers-sumo` has a broken ESM wrapper (`./libsodium-sumo.mjs` missing in npm dist),
  // whereas CommonJS `createRequire(import.meta.url)('libsodium-wrappers-sumo')` loads 100% cleanly!
  try {
    const req = createRequire(import.meta.url);
    const cjs = req('libsodium-wrappers-sumo');
    const s = cjs.default || cjs;
    await s.ready;
    _sodium = s;
    return _sodium;
  } catch {
    /* try ESM fallback below */
  }
  try {
    const mod = await import('libsodium-wrappers-sumo');
    const s = mod.default || mod;
    await s.ready;
    _sodium = s;
  } catch {
    _sodium = null;
  }
  return _sodium;
}

const VAULT_VERSION = 1;

/**
 * Derive a 32-byte key from passphrase + 16-byte salt.
 * Uses WASM Argon2id (`crypto_pwhash`) when sodium is available; falls back to Node scrypt.
 *
 * @param {string} passphrase
 * @param {Uint8Array} salt 16 bytes
 * @param {{fastForTests?: boolean}} [opts]
 * @returns {Promise<{key: Buffer, kdf: 'argon2id'|'scrypt'}>}
 */
export async function deriveKey(passphrase, salt, opts = {}) {
  const sodium = await getSodium();
  if (sodium && typeof sodium.crypto_pwhash === 'function') {
    const opslimit = opts.fastForTests
      ? sodium.crypto_pwhash_OPSLIMIT_MIN
      : sodium.crypto_pwhash_OPSLIMIT_INTERACTIVE;
    const memlimit = opts.fastForTests
      ? sodium.crypto_pwhash_MEMLIMIT_MIN
      : sodium.crypto_pwhash_MEMLIMIT_INTERACTIVE;
    const derived = sodium.crypto_pwhash(
      32,
      passphrase,
      salt,
      opslimit,
      memlimit,
      sodium.crypto_pwhash_ALG_ARGON2ID13,
    );
    return { key: Buffer.from(derived), kdf: 'argon2id' };
  }
  const N = opts.fastForTests ? 1024 : 16384;
  const key = crypto.scryptSync(passphrase, Buffer.from(salt), 32, { N, r: 8, p: 1 });
  return { key, kdf: 'scrypt' };
}

/**
 * AEAD encrypt bytes with a 32-byte key.
 * Uses XChaCha20-Poly1305 (`crypto_aead_xchacha20poly1305_ietf_encrypt`) via libsodium WASM,
 * or AES-256-GCM fallback.
 *
 * @param {Uint8Array|Buffer|string} plaintext
 * @param {Buffer|Uint8Array} key 32 bytes
 * @param {Uint8Array|string|null} [aad]
 * @returns {Promise<{cipher: 'xchacha20-poly1305'|'aes-256-gcm', nonce: string, ciphertext: string}>}
 */
export async function aeadEncrypt(plaintext, key, aad = null) {
  const sodium = await getSodium();
  const ptBuf = typeof plaintext === 'string' ? Buffer.from(plaintext, 'utf8') : Buffer.from(plaintext);
  const aadBuf = aad == null ? null : typeof aad === 'string' ? Buffer.from(aad, 'utf8') : Buffer.from(aad);

  if (sodium && typeof sodium.crypto_aead_xchacha20poly1305_ietf_encrypt === 'function') {
    const nonce = crypto.randomBytes(24);
    const ct = sodium.crypto_aead_xchacha20poly1305_ietf_encrypt(ptBuf, aadBuf, null, nonce, key);
    return {
      cipher: 'xchacha20-poly1305',
      nonce: Buffer.from(nonce).toString('base64'),
      ciphertext: Buffer.from(ct).toString('base64'),
    };
  }

  const nonce = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv('aes-256-gcm', Buffer.from(key), nonce);
  if (aadBuf) cipher.setAAD(aadBuf);
  const enc = Buffer.concat([cipher.update(ptBuf), cipher.final()]);
  const tag = cipher.getAuthTag();
  return {
    cipher: 'aes-256-gcm',
    nonce: nonce.toString('base64'),
    ciphertext: Buffer.concat([enc, tag]).toString('base64'),
  };
}

/**
 * AEAD decrypt envelope returned by `aeadEncrypt`.
 *
 * @param {{cipher: string, nonce: string, ciphertext: string}} box
 * @param {Buffer|Uint8Array} key 32 bytes
 * @param {Uint8Array|string|null} [aad]
 * @returns {Promise<Buffer>}
 */
export async function aeadDecrypt(box, key, aad = null) {
  const sodium = await getSodium();
  const nonce = Buffer.from(box.nonce, 'base64');
  const ct = Buffer.from(box.ciphertext, 'base64');
  const aadBuf = aad == null ? null : typeof aad === 'string' ? Buffer.from(aad, 'utf8') : Buffer.from(aad);

  if (box.cipher === 'xchacha20-poly1305') {
    if (!sodium || typeof sodium.crypto_aead_xchacha20poly1305_ietf_decrypt !== 'function') {
      throw new Error('libsodium-wrappers-sumo is required to decrypt xchacha20-poly1305 envelopes');
    }
    try {
      const pt = sodium.crypto_aead_xchacha20poly1305_ietf_decrypt(null, ct, aadBuf, nonce, key);
      return Buffer.from(pt);
    } catch {
      throw new Error('Vault decryption failed (invalid passphrase or tampered ciphertext)');
    }
  }

  if (box.cipher === 'aes-256-gcm') {
    if (ct.length < 16) throw new Error('Truncated ciphertext');
    const body = ct.subarray(0, ct.length - 16);
    const tag = ct.subarray(ct.length - 16);
    const decipher = crypto.createDecipheriv('aes-256-gcm', Buffer.from(key), nonce);
    if (aadBuf) decipher.setAAD(aadBuf);
    decipher.setAuthTag(tag);
    try {
      return Buffer.concat([decipher.update(body), decipher.final()]);
    } catch {
      throw new Error('Vault decryption failed (invalid passphrase or tampered ciphertext)');
    }
  }

  throw new Error(`Unsupported cipher "${box.cipher}"`);
}

/**
 * Generate an ephemeral X25519 keypair in RAM (for Modal E2EE worker tunnels).
 */
export async function generateX25519Keypair() {
  const sodium = await getSodium();
  if (sodium && typeof sodium.crypto_box_keypair === 'function') {
    const kp = sodium.crypto_box_keypair();
    return {
      publicKey: Buffer.from(kp.publicKey),
      privateKey: Buffer.from(kp.privateKey),
    };
  }
  const { publicKey, privateKey } = crypto.generateKeyPairSync('x25519');
  const pubDer = publicKey.export({ type: 'spki', format: 'der' });
  const privDer = privateKey.export({ type: 'pkcs8', format: 'der' });
  return {
    publicKey: Buffer.from(pubDer.subarray(pubDer.length - 32)),
    privateKey: Buffer.from(privDer.subarray(privDer.length - 32)),
  };
}

/**
 * Seal a payload to an ephemeral X25519 public key (`crypto_box_seal` when sodium is loaded,
 * or ephemeral X25519 ECDH + HKDF-SHA256 + AEAD).
 */
export async function sealToPublicKey(plaintext, recipientPublicKey) {
  const sodium = await getSodium();
  const ptBuf = typeof plaintext === 'string' ? Buffer.from(plaintext, 'utf8') : Buffer.from(plaintext);
  const pubBuf = Buffer.from(recipientPublicKey);
  if (sodium && typeof sodium.crypto_box_seal === 'function') {
    const sealed = sodium.crypto_box_seal(ptBuf, pubBuf);
    return { scheme: 'libsodium-seal', payload: Buffer.from(sealed).toString('base64') };
  }
  // Ephemeral X25519 ECDH fallback
  const eph = crypto.generateKeyPairSync('x25519');
  const peerPubKey = crypto.createPublicKey({
    key: Buffer.concat([Buffer.from('302a300506032b656e032100', 'hex'), pubBuf]),
    format: 'der',
    type: 'spki',
  });
  const shared = crypto.diffieHellman({ privateKey: eph.privateKey, publicKey: peerPubKey });
  const ephPubDer = eph.publicKey.export({ type: 'spki', format: 'der' });
  const ephPubRaw = Buffer.from(ephPubDer.subarray(ephPubDer.length - 32));
  const symKey = Buffer.from(crypto.hkdfSync('sha256', shared, pubBuf, Buffer.from('baffle-e2ee-v1'), 32));
  const box = await aeadEncrypt(ptBuf, symKey);
  symKey.fill(0);
  shared.fill(0);
  return {
    scheme: 'x25519-hkdf-aead',
    ephPub: ephPubRaw.toString('base64'),
    ...box,
  };
}

export async function openSealed(envelope, publicKey, privateKey) {
  const sodium = await getSodium();
  if (envelope.scheme === 'libsodium-seal') {
    if (!sodium) throw new Error('libsodium required to open libsodium-seal');
    const pt = sodium.crypto_box_seal_open(
      Buffer.from(envelope.payload, 'base64'),
      Buffer.from(publicKey),
      Buffer.from(privateKey),
    );
    return Buffer.from(pt);
  }
  if (envelope.scheme === 'x25519-hkdf-aead') {
    const ephPubRaw = Buffer.from(envelope.ephPub, 'base64');
    const peerPub = crypto.createPublicKey({
      key: Buffer.concat([Buffer.from('302a300506032b656e032100', 'hex'), ephPubRaw]),
      format: 'der',
      type: 'spki',
    });
    const ownPriv = crypto.createPrivateKey({
      key: Buffer.concat([Buffer.from('302e020100300506032b656e04220420', 'hex'), Buffer.from(privateKey)]),
      format: 'der',
      type: 'pkcs8',
    });
    const shared = crypto.diffieHellman({ privateKey: ownPriv, publicKey: peerPub });
    const symKey = Buffer.from(
      crypto.hkdfSync('sha256', shared, Buffer.from(publicKey), Buffer.from('baffle-e2ee-v1'), 32),
    );
    try {
      return await aeadDecrypt(envelope, symKey);
    } finally {
      symKey.fill(0);
      shared.fill(0);
    }
  }
  throw new Error(`Unknown sealed scheme: ${envelope.scheme}`);
}

/**
 * Local encrypted Vault (`~/.baffle/vault.enc`).
 *
 * Stores secrets addressed as `@vault:<slug>` (e.g. `@vault:voipms/sub_password`,
 * `@vault:modem/psk_home`, `@vault:acme/password`).
 * Secrets live ONLY in `vault.enc` on disk and in RAM while unlocked — never in
 * `transcript.jsonl`, `keymap.enc`, or outbound LLM context.
 */
export class Vault {
  /**
   * @param {{file: string, fastForTests?: boolean}} opts
   */
  constructor({ file, fastForTests = false }) {
    this.file = file;
    this.fastForTests = fastForTests;
    /** @type {Buffer|null} 32-byte derived key in RAM while unlocked */
    this.#masterKey = null;
    /** @type {Buffer|null} 16-byte salt */
    this.#salt = null;
    /** @type {'argon2id'|'scrypt'|null} */
    this.#kdf = null;
    /** @type {Map<string, string>} slug -> secret value */
    this.#entries = new Map();
    /** @type {Map<string, {origins?: string[]}>} slug -> optional policy metadata */
    this.#meta = new Map();
  }

  #masterKey;
  #salt;
  #kdf;
  #entries;
  #meta;

  get exists() {
    return fs.existsSync(this.file);
  }

  get unlocked() {
    return this.#masterKey !== null;
  }

  /** Expose a derived subkey for per-session `keymap.enc` encryption without exposing masterKey. */
  deriveSubkey(contextLabel) {
    if (!this.#masterKey) throw new Error('Vault is locked — unlock with /vault unlock first');
    return Buffer.from(
      crypto.hkdfSync('sha256', this.#masterKey, Buffer.alloc(16), Buffer.from(String(contextLabel)), 32),
    );
  }

  /**
   * Unlock existing `vault.enc` or initialize a new one in RAM (persisted on first save/init).
   */
  async unlock(passphrase) {
    if (!passphrase || typeof passphrase !== 'string') {
      throw new Error('Vault passphrase must be a non-empty string');
    }
    if (!this.exists) {
      this.#salt = crypto.randomBytes(16);
      const { key, kdf } = await deriveKey(passphrase, this.#salt, { fastForTests: this.fastForTests });
      this.#masterKey = key;
      this.#kdf = kdf;
      this.#entries.clear();
      this.#meta.clear();
      await this.#save();
      return { created: true, count: 0, kdf };
    }

    const raw = JSON.parse(fs.readFileSync(this.file, 'utf8'));
    if (raw.version !== VAULT_VERSION) {
      throw new Error(`Unsupported vault version: ${raw.version}`);
    }
    const salt = Buffer.from(raw.salt, 'base64');
    const { key, kdf } = await deriveKey(passphrase, salt, { fastForTests: this.fastForTests });
    const pt = await aeadDecrypt(raw.box, key, 'baffle-vault-v1');
    let parsed;
    try {
      parsed = JSON.parse(pt.toString('utf8'));
    } finally {
      pt.fill(0);
    }
    this.#masterKey = key;
    this.#salt = salt;
    this.#kdf = kdf;
    this.#entries = new Map(Object.entries(parsed.entries || {}));
    this.#meta = new Map(
      Object.entries(parsed.meta || {}).filter(([, v]) => v && typeof v === 'object' && !Array.isArray(v)),
    );
    return { created: false, count: this.#entries.size, kdf };
  }

  async set(slug, value, meta = undefined) {
    if (!this.unlocked) throw new Error('Vault is locked — run `/vault unlock` first');
    const clean = normalizeSlug(slug);
    this.#entries.set(clean, String(value));
    if (meta && typeof meta === 'object') {
      const origins = Array.isArray(meta.origins)
        ? [...new Set(meta.origins.map(normalizeOriginHost).filter(Boolean))]
        : undefined;
      if (origins && origins.length) this.#meta.set(clean, { origins });
      else this.#meta.delete(clean);
    }
    await this.#save();
  }

  async bindOrigins(slug, originsInput) {
    if (!this.unlocked) throw new Error('Vault is locked — run `/vault unlock` first');
    const clean = normalizeSlug(slug);
    if (!this.#entries.has(clean)) {
      throw new Error(`Vault entry "@vault:${clean}" not found`);
    }
    const rawList = Array.isArray(originsInput)
      ? originsInput
      : String(originsInput || '')
          .split(/[\s,]+/)
          .filter(Boolean);
    const origins = [...new Set(rawList.map(normalizeOriginHost).filter(Boolean))];
    if (!origins.length) {
      this.#meta.delete(clean);
    } else {
      this.#meta.set(clean, { ...(this.#meta.get(clean) || {}), origins });
    }
    await this.#save();
    return origins;
  }

  getMeta(slug) {
    if (!this.unlocked) return null;
    try {
      const clean = normalizeSlug(slug);
      return this.#meta.get(clean) || null;
    } catch {
      return null;
    }
  }

  async delete(slug) {
    if (!this.unlocked) throw new Error('Vault is locked — run `/vault unlock` first');
    const clean = normalizeSlug(slug);
    const existed = this.#entries.delete(clean);
    this.#meta.delete(clean);
    if (existed) await this.#save();
    return existed;
  }

  get(slug) {
    if (!this.unlocked) throw new Error(`Vault is locked (needed @vault:${slug})`);
    const clean = normalizeSlug(slug);
    if (!this.#entries.has(clean)) {
      throw new Error(`Vault entry "@vault:${clean}" not found`);
    }
    return this.#entries.get(clean);
  }

  has(slug) {
    if (!this.unlocked) return false;
    return this.#entries.has(normalizeSlug(slug));
  }

  list() {
    if (!this.unlocked) return [];
    return [...this.#entries.keys()].sort();
  }

  /** Sorted [slug, value] pairs (unlocked only) for timed reveal/admin views. */
  entries() {
    if (!this.unlocked) return [];
    return [...this.#entries.entries()].sort(([a], [b]) => a.localeCompare(b));
  }

  /**
   * Return `[slug, secretValue]` pairs sorted longest-secret-first so `sanitizer.js`
   * can scrub any accidental literal secret occurrences into `@vault:<slug>`.
   */
  secretPairsForScrubbing() {
    if (!this.unlocked) return [];
    return [...this.#entries.entries()]
      .filter(([, val]) => val && val.length >= 4)
      .sort((a, b) => b[1].length - a[1].length);
  }

  /**
   * Resolve `@vault:<slug>` handles inside a string (used in `executor.js` right at execution).
   * When `preserveMissing` is true, literal placeholder/doc handles that do not exist in `vault.enc`
   * (or regex fragments like `/@vault:/g`) pass through verbatim instead of throwing.
   * Any slug present in `skipSlugs` (e.g. pre-existing literal `@vault:*` placeholders in source files)
   * also passes through verbatim so editing repo files never leaks unlocked secrets onto disk.
   */
  hydrateString(input, { preserveMissing = false, skipSlugs = null } = {}) {
    if (typeof input !== 'string' || !input.includes('@vault:')) return input;
    return input.replace(/@vault:([A-Za-z0-9_./-]+)/g, (full, slug) => {
      if (skipSlugs && skipSlugs.has(slug)) return full;
      if (preserveMissing) {
        if (!this.unlocked || !this.has(slug)) return full;
      }
      return this.get(slug);
    });
  }

  async #save() {
    const dir = path.dirname(this.file);
    fs.mkdirSync(dir, { recursive: true });
    const metaObj = Object.fromEntries(this.#meta);
    const payload = JSON.stringify({
      entries: Object.fromEntries(this.#entries),
      ...(Object.keys(metaObj).length ? { meta: metaObj } : {}),
    });
    const box = await aeadEncrypt(payload, this.#masterKey, 'baffle-vault-v1');
    const doc = {
      version: VAULT_VERSION,
      kdf: this.#kdf,
      salt: this.#salt.toString('base64'),
      box,
      updatedAt: new Date().toISOString(),
    };
    const tmp = `${this.file}.${crypto.randomBytes(4).toString('hex')}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(doc, null, 2) + '\n', { mode: 0o600 });
    fs.renameSync(tmp, this.file);
  }

  /**
   * Zero master key bytes and wipe decrypted entries from RAM (called on REPL exit / SIGINT).
   */
  wipe() {
    if (this.#masterKey) {
      this.#masterKey.fill(0);
      this.#masterKey = null;
    }
    if (this.#salt) {
      this.#salt.fill(0);
      this.#salt = null;
    }
    this.#entries.clear();
    this.#meta.clear();
  }
}

export function normalizeOriginHost(raw) {
  const trimmed = String(raw || '').trim().toLowerCase();
  if (!trimmed) return '';
  const unstarred = trimmed.replace(/^\*\./, '');
  if (/^https?:\/\//i.test(unstarred)) {
    try {
      return new URL(unstarred).hostname.toLowerCase().replace(/\.$/, '');
    } catch {
      return '';
    }
  }
  return unstarred.split('/')[0].split(':')[0].replace(/\.$/, '');
}

export function normalizeSlug(slug) {
  const s = String(slug || '').trim().replace(/^@vault:/, '');
  if (!/^[A-Za-z0-9_./-]+$/.test(s)) {
    throw new Error(`Invalid vault slug "${slug}" — use letters, digits, /, _, ., -`);
  }
  return s;
}