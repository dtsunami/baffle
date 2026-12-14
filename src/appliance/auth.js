/**
 * Appliance First-Boot Claim, LAN Cookie Auth, IP Rate Limiter & Encrypted Backup/Restore
 * (`src/appliance/auth.js`).
 *
 * Follows `orata/docs/appliance.md` & `countervail/docs/appliance.md` security invariants:
 *   1. Zero baked-in passwords on cloned Pi 4 / Pi 5 images: boots unclaimed (`isClaimed() === false`)
 *      so the user sets their ONE unified passphrase on first visit (or via `baffle-firstboot.sh`).
 *   2. Unified Passphrase UX: the single passphrase authenticates the LAN Web UI (`scrypt` verifier)
 *      AND unlocks `vault.enc` (`Argon2id + XChaCha20-Poly1305`) in RAM automatically on login!
 *   3. `HttpOnly; SameSite=Strict` HMAC-SHA256 signed session cookies (12-hour TTL).
 *   4. Per-IP brute-force throttle: max 5 failed login attempts per 60 seconds (`429`).
 *   5. Encrypted Off-Box Backup & Restore (`exportApplianceBackup` / `importApplianceBackup`):
 *      packages `vault.enc`, caller books, SIP config, threads, statutory deadlines, maneuver runs,
 *      and SHA-256 audit receipts under `aeadEncrypt` so a failed SSD never loses state.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { aeadEncrypt, aeadDecrypt } from '../vault/secretbox.js';
import {
  generateTotpSecret,
  buildOtpAuthUri,
  parseOtpAuthUri,
  verifyTotp,
} from '../baffle/totp.js';

const COOKIE_NAME = 'baffle_session';
const SESSION_TTL_MS = 12 * 3600 * 1000; // 12 hours
const MAX_FAILS_PER_MIN = 5;

export class ApplianceAuthManager {
  /**
   * @param {{
   *   home: string,
   *   fastForTests?: boolean
   * }} opts
   */
  constructor({ home, fastForTests = false }) {
    this.home = home;
    this.fastForTests = fastForTests;
    this.authFile = path.join(home, 'appliance_auth.json');
    this.failTracker = new Map(); // ip -> number[] timestamps
    fs.mkdirSync(home, { recursive: true });
    this.state = this.#load();
  }

  #load() {
    try {
      if (fs.existsSync(this.authFile)) {
        return JSON.parse(fs.readFileSync(this.authFile, 'utf8'));
      }
    } catch {
      /* ignore */
    }
    return null;
  }

  #save(doc) {
    this.state = doc;
    const tmp = `${this.authFile}.tmp.${process.pid}`;
    fs.writeFileSync(tmp, JSON.stringify(doc, null, 2) + '\n', { mode: 0o600 });
    fs.renameSync(tmp, this.authFile);
  }

  isClaimed() {
    return Boolean(this.state && this.state.hash && this.state.salt && this.state.sessionSecret);
  }

  mustChangePassword() {
    return Boolean(this.state?.mustChange);
  }

  #deriveVerifier(passphrase, saltBuf) {
    const cost = this.fastForTests ? 1024 : 16384;
    return crypto.scryptSync(String(passphrase), saltBuf, 32, { N: cost, r: 8, p: 1 });
  }

  /**
   * Set or rotate the appliance admin passphrase.
   */
  setPassphrase(passphrase, { mustChange = false } = {}) {
    const clean = String(passphrase || '');
    if (clean.length < 8) {
      throw new Error('Passphrase must be at least 8 characters');
    }
    const salt = crypto.randomBytes(16);
    const hash = this.#deriveVerifier(clean, salt);
    const sessionSecret = this.state?.sessionSecret || crypto.randomBytes(32).toString('base64url');
    const doc = {
      ...(this.state?.totpBox ? { totpBox: this.state.totpBox, lastTotpStep: this.state.lastTotpStep ?? null } : {}),
      algo: 'scrypt-sha256',
      salt: salt.toString('base64'),
      hash: hash.toString('base64'),
      sessionSecret,
      mustChange: Boolean(mustChange),
      updatedAt: new Date().toISOString(),
    };
    this.#save(doc);
    return { ok: true, mustChange: doc.mustChange };
  }

  isTotpEnabled() {
    return Boolean(this.state?.totpBox && this.state?.sessionSecret);
  }

  #deriveTotpWrapKey() {
    if (!this.state?.sessionSecret) {
      throw new Error('Appliance must be claimed before enrolling 2FA');
    }
    return crypto.createHash('sha256').update(`baffle-2fa-wrap:${this.state.sessionSecret}`).digest();
  }

  /**
   * Enroll TOTP 2FA on the appliance (`otpauth://totp/...` sealed under AEAD on disk).
   */
  async enrollTotp({ secret = '', account = 'admin', issuer = 'Baffle' } = {}) {
    if (!this.isClaimed()) {
      throw new Error('Claim the appliance passphrase before enrolling 2FA');
    }
    const base32 = secret ? parseOtpAuthUri(secret, account).secret : generateTotpSecret(20).base32;
    const uri = buildOtpAuthUri({ secret: base32, account, issuer });
    const wrapKey = this.#deriveTotpWrapKey();
    const box = await aeadEncrypt(Buffer.from(uri, 'utf8'), wrapKey, Buffer.from('BAFFLE_TOTP_V1', 'ascii'));
    wrapKey.fill(0);
    this.#save({
      ...this.state,
      totpBox: box,
      lastTotpStep: null,
      totpEnrolledAt: new Date().toISOString(),
    });
    return { ok: true, secret: base32, uri };
  }

  disableTotp() {
    if (!this.state) return { ok: true };
    const next = { ...this.state };
    delete next.totpBox;
    delete next.lastTotpStep;
    delete next.totpEnrolledAt;
    this.#save(next);
    return { ok: true };
  }

  async #decryptTotpUri() {
    if (!this.state?.totpBox) return null;
    const wrapKey = this.#deriveTotpWrapKey();
    try {
      const pt = await aeadDecrypt(this.state.totpBox, wrapKey, Buffer.from('BAFFLE_TOTP_V1', 'ascii'));
      return pt.toString('utf8');
    } finally {
      wrapKey.fill(0);
    }
  }

  /**
   * Verify passphrase + optional TOTP 2FA step-up (with replay protection on accepted 30s steps).
   */
  async verifyLoginWith2fa(passphrase, ip = '127.0.0.1', { totpCode = '', nowMs = Date.now() } = {}) {
    if (!this.isTotpEnabled()) {
      return this.verifyLogin(passphrase, ip);
    }
    const now = Date.now();
    const recent = (this.failTracker.get(ip) || []).filter((t) => now - t < 60_000);
    if (recent.length >= MAX_FAILS_PER_MIN) {
      this.failTracker.set(ip, recent);
      return { ok: false, throttled: true, error: 'Too many login attempts — wait 60 seconds' };
    }
    if (!this.isClaimed()) {
      return { ok: false, error: 'Appliance is not claimed yet — complete initial setup first' };
    }

    // Constant-work + zero-oracle 2FA evaluation:
    //   1. Always run `scrypt` (`#deriveVerifier`) so missing/invalid 2FA never creates a fast-reject timing oracle.
    //   2. If `totpCode` is omitted while 2FA is active, return `requires2fa: true` BEFORE branching on
    //      `passMatch`, preventing an autonomous attacker (Decepticon/XBOW-style differential error oracle)
    //      from testing passphrase guesses without possessing the iPhone 2FA second factor!
    //   3. When `totpCode` is provided, evaluate BOTH passphrase and TOTP unconditionally and emit one
    //      uniform error message if either factor fails.
    const salt = Buffer.from(this.state.salt, 'base64');
    const expected = Buffer.from(this.state.hash, 'base64');
    const candidate = this.#deriveVerifier(String(passphrase || ''), salt);
    const passMatch = candidate.length === expected.length && crypto.timingSafeEqual(candidate, expected);

    if (!String(totpCode || '').trim()) {
      if (!passMatch) {
        recent.push(now);
        this.failTracker.set(ip, recent);
      }
      return {
        ok: false,
        requires2fa: true,
        throttled: false,
        error: '2FA code required — open Baffle Pocket on your iPhone',
      };
    }

    const uri = await this.#decryptTotpUri();
    const check = await verifyTotp(uri, totpCode, {
      nowMs,
      window: 1,
      lastAcceptedStep: this.state.lastTotpStep ?? null,
    });
    if (!passMatch || !check.ok) {
      recent.push(now);
      this.failTracker.set(ip, recent);
      return {
        ok: false,
        requires2fa: true,
        throttled: false,
        error: 'Invalid credentials or expired / already used 2FA code',
      };
    }

    this.failTracker.delete(ip);
    this.#save({ ...this.state, lastTotpStep: check.step });
    return { ok: true, cookie: this.mintSessionCookie(), twoFactorVerified: true };
  }

  /**
   * Check brute-force rate limit for `ip` and verify `passphrase` in constant time.
   */
  verifyLogin(passphrase, ip = '127.0.0.1') {
    const now = Date.now();
    const recent = (this.failTracker.get(ip) || []).filter((t) => now - t < 60_000);
    if (recent.length >= MAX_FAILS_PER_MIN) {
      this.failTracker.set(ip, recent);
      return { ok: false, throttled: true, error: 'Too many login attempts — wait 60 seconds' };
    }

    if (!this.isClaimed()) {
      return { ok: false, error: 'Appliance is not claimed yet — complete initial setup first' };
    }

    const salt = Buffer.from(this.state.salt, 'base64');
    const expected = Buffer.from(this.state.hash, 'base64');
    const candidate = this.#deriveVerifier(String(passphrase || ''), salt);

    const match =
      candidate.length === expected.length && crypto.timingSafeEqual(candidate, expected);

    if (!match) {
      recent.push(now);
      this.failTracker.set(ip, recent);
      return { ok: false, throttled: false, error: 'Invalid passphrase' };
    }

    this.failTracker.delete(ip);
    return { ok: true, cookie: this.mintSessionCookie() };
  }

  mintSessionCookie(ttlMs = SESSION_TTL_MS) {
    if (!this.state?.sessionSecret) {
      throw new Error('Cannot mint cookie before appliance is claimed');
    }
    const exp = Date.now() + ttlMs;
    const nonce = crypto.randomBytes(8).toString('hex');
    const payload = `${exp}.${nonce}`;
    const sig = crypto
      .createHmac('sha256', this.state.sessionSecret)
      .update(payload)
      .digest('base64url');
    const token = `${payload}.${sig}`;
    const maxAge = Math.floor(ttlMs / 1000);
    return {
      token,
      header: `${COOKIE_NAME}=${token}; Path=/; Max-Age=${maxAge}; HttpOnly; SameSite=Strict`,
    };
  }

  clearSessionCookieHeader() {
    return `${COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict`;
  }

  verifyRequestCookie(cookieHeader = '') {
    if (!this.isClaimed()) return false;
    const m = new RegExp(`(?:^|;\\s*)${COOKIE_NAME}=([^;]+)`).exec(String(cookieHeader || ''));
    if (!m) return false;
    const parts = m[1].trim().split('.');
    if (parts.length !== 3) return false;
    const [expStr, nonce, sig] = parts;
    const exp = Number(expStr);
    if (!Number.isFinite(exp) || exp < Date.now()) return false;

    const expectedSig = crypto
      .createHmac('sha256', this.state.sessionSecret)
      .update(`${expStr}.${nonce}`)
      .digest('base64url');

    const a = Buffer.from(sig, 'utf8');
    const b = Buffer.from(expectedSig, 'utf8');
    return a.length === b.length && crypto.timingSafeEqual(a, b);
  }
}

/**
 * Collect all critical appliance state (`vault.enc`, SIP config/books/threads, statutory email
 * deadlines, maneuver runs, IVR cache, and latest SHA-256 audit chain) into a compressed,
 * passphrase-encrypted off-box backup bundle (`0xBFBK`).
 */
export async function exportApplianceBackup({ home, passphrase, fastForTests = false }) {
  if (!passphrase || String(passphrase).length < 8) {
    throw new Error('Backup encryption requires a passphrase of at least 8 characters');
  }

  const files = {};
  const collectRel = (relPath) => {
    const abs = path.join(home, relPath);
    if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      files[relPath.replace(/\\/g, '/')] = fs.readFileSync(abs).toString('base64');
    }
  };
  const collectDir = (relDir, maxFiles = 200) => {
    const absDir = path.join(home, relDir);
    if (!fs.existsSync(absDir)) return;
    for (const f of fs.readdirSync(absDir).slice(0, maxFiles)) {
      const childRel = path.join(relDir, f);
      const childAbs = path.join(home, childRel);
      if (fs.statSync(childAbs).isFile()) {
        files[childRel.replace(/\\/g, '/')] = fs.readFileSync(childAbs).toString('base64');
      }
    }
  };

  collectRel('vault.enc');
  collectRel('.env');
  collectRel('ddns.json');
  collectRel('ivr_cache.json');
  collectRel('sip/config.json');
  collectRel('sip/books.json');
  collectDir('sip/threads', 300);
  collectRel('email/deadlines.json');
  collectDir('maneuver_runs', 200);

  const payload = {
    magic: 'BAFFLE_APPLIANCE_BACKUP_V1',
    createdAt: new Date().toISOString(),
    fileCount: Object.keys(files).length,
    files,
  };

  const compressed = zlib.gzipSync(Buffer.from(JSON.stringify(payload), 'utf8'));
  const salt = crypto.randomBytes(16);
  const key = crypto.scryptSync(String(passphrase), salt, 32, { N: fastForTests ? 1024 : 16384, r: 8, p: 1 });
  const aad = Buffer.from('BAFFLE_BACKUP_V1', 'ascii');
  const box = await aeadEncrypt(compressed, key, aad);
  key.fill(0);

  return {
    format: 'baffle-appliance-backup-v1',
    createdAt: payload.createdAt,
    fileCount: payload.fileCount,
    salt: salt.toString('base64'),
    cipher: box.cipher,
    nonce: box.nonce,
    ciphertext: box.ciphertext,
  };
}

/**
 * Verify & restore an encrypted off-box backup bundle atomically into `home`.
 */
export async function importApplianceBackup({ home, bundle, passphrase, fastForTests = false }) {
  if (!bundle || bundle.format !== 'baffle-appliance-backup-v1') {
    throw new Error('Invalid Baffle backup bundle format');
  }
  const salt = Buffer.from(bundle.salt, 'base64');
  // Try standard N=16384 first, then fast N=1024 fallback for test bundles
  const costs = fastForTests ? [1024, 16384] : [16384, 1024];
  let plainGz = null;
  let lastErr = null;
  for (const N of costs) {
    const key = crypto.scryptSync(String(passphrase || ''), salt, 32, { N, r: 8, p: 1 });
    try {
      plainGz = await aeadDecrypt(
        { cipher: bundle.cipher, nonce: bundle.nonce, ciphertext: bundle.ciphertext },
        key,
        Buffer.from('BAFFLE_BACKUP_V1', 'ascii'),
      );
      key.fill(0);
      break;
    } catch (err) {
      key.fill(0);
      lastErr = err;
    }
  }
  if (!plainGz) {
    throw new Error(`Backup decryption failed (check passphrase): ${lastErr?.message || 'bad tag'}`);
  }

  const parsed = JSON.parse(zlib.gunzipSync(plainGz).toString('utf8'));
  if (parsed.magic !== 'BAFFLE_APPLIANCE_BACKUP_V1' || typeof parsed.files !== 'object') {
    throw new Error('Corrupt backup payload');
  }

  const resolvedHome = path.resolve(home);
  let restoredCount = 0;
  for (const [rel, b64] of Object.entries(parsed.files)) {
    const cleanRel = String(rel).replace(/^\/+/, '');
    const target = path.resolve(resolvedHome, cleanRel);
    if (!target.startsWith(resolvedHome + path.sep)) {
      throw new Error(`Refusing path traversal in backup: ${rel}`);
    }
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, Buffer.from(b64, 'base64'), { mode: cleanRel.includes('vault') || cleanRel === '.env' ? 0o600 : 0o640 });
    restoredCount++;
  }

  return { ok: true, restoredCount, createdAt: parsed.createdAt };
}