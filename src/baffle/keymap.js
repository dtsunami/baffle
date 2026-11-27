/**
 * Per-Session Encrypted Decoder Keyring (`keymap.enc`).
 *
 * Saves the `@sym:* -> realValue` bijective table inside `~/.baffle/sessions/<id>/keymap.enc`
 * encrypted with an HKDF subkey derived from the unlocked `Vault` master key (or an explicit
 * session passphrase).
 *
 * Result:
 *   - `transcript.jsonl` and `meta.json` on disk contain ONLY `@sym:*` and `@vault:*` sentinels.
 *   - `baffle --resume <id>` + vault unlock restores `SentinelSanitizer` state seamlessly.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { aeadEncrypt, aeadDecrypt, deriveKey } from '../vault/secretbox.js';

const KEYMAP_VERSION = 1;

export class SessionKeymap {
  /**
   * @param {{sessionDir: string, sessionId: string, vault?: import('../vault/secretbox.js').Vault|null}} opts
   */
  constructor({ sessionDir, sessionId, vault = null }) {
    this.file = path.join(sessionDir, 'keymap.enc');
    this.sessionId = sessionId;
    this.vault = vault;
  }

  get exists() {
    return fs.existsSync(this.file);
  }

  /**
   * Persist the sanitizer's `@sym:*` table encrypted under the unlocked vault subkey.
   * If the vault is locked, nothing is written in plaintext (returns `false`).
   */
  async save(mapObj) {
    if (!this.vault || !this.vault.unlocked) return false;
    const entries = mapObj || {};
    if (Object.keys(entries).length === 0 && !this.exists) return false;

    const subkey = this.vault.deriveSubkey(`baffle-keymap:${this.sessionId}`);
    try {
      const box = await aeadEncrypt(
        JSON.stringify(entries),
        subkey,
        `baffle-keymap-aad:${this.sessionId}`,
      );
      const doc = {
        version: KEYMAP_VERSION,
        sessionId: this.sessionId,
        mode: 'vault-subkey',
        count: Object.keys(entries).length,
        box,
        updatedAt: new Date().toISOString(),
      };
      fs.mkdirSync(path.dirname(this.file), { recursive: true });
      const tmp = `${this.file}.${crypto.randomBytes(4).toString('hex')}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(doc, null, 2) + '\n', { mode: 0o600 });
      fs.renameSync(tmp, this.file);
      return true;
    } finally {
      subkey.fill(0);
    }
  }

  /**
   * Save with a standalone passphrase if no vault is configured.
   */
  async saveWithPassphrase(mapObj, passphrase, { fastForTests = false } = {}) {
    const salt = crypto.randomBytes(16);
    const { key, kdf } = await deriveKey(passphrase, salt, { fastForTests });
    try {
      const box = await aeadEncrypt(
        JSON.stringify(mapObj || {}),
        key,
        `baffle-keymap-aad:${this.sessionId}`,
      );
      const doc = {
        version: KEYMAP_VERSION,
        sessionId: this.sessionId,
        mode: 'passphrase',
        kdf,
        salt: salt.toString('base64'),
        count: Object.keys(mapObj || {}).length,
        box,
        updatedAt: new Date().toISOString(),
      };
      fs.mkdirSync(path.dirname(this.file), { recursive: true });
      fs.writeFileSync(this.file, JSON.stringify(doc, null, 2) + '\n', { mode: 0o600 });
      return true;
    } finally {
      key.fill(0);
    }
  }

  /**
   * Load and decrypt `keymap.enc` using the unlocked vault (or explicit passphrase).
   */
  async load({ passphrase = null, fastForTests = false } = {}) {
    if (!this.exists) return {};
    const doc = JSON.parse(fs.readFileSync(this.file, 'utf8'));
    if (doc.version !== KEYMAP_VERSION) {
      throw new Error(`Unsupported keymap version: ${doc.version}`);
    }

    if (doc.mode === 'vault-subkey') {
      if (!this.vault || !this.vault.unlocked) {
        throw new Error('Vault is locked — unlock vault to hydrate session keymap.enc');
      }
      const subkey = this.vault.deriveSubkey(`baffle-keymap:${doc.sessionId || this.sessionId}`);
      try {
        const pt = await aeadDecrypt(
          doc.box,
          subkey,
          `baffle-keymap-aad:${doc.sessionId || this.sessionId}`,
        );
        try {
          return JSON.parse(pt.toString('utf8'));
        } finally {
          pt.fill(0);
        }
      } finally {
        subkey.fill(0);
      }
    }

    if (doc.mode === 'passphrase') {
      if (!passphrase) throw new Error('Passphrase required to unlock session keymap.enc');
      const salt = Buffer.from(doc.salt, 'base64');
      const { key } = await deriveKey(passphrase, salt, { fastForTests });
      try {
        const pt = await aeadDecrypt(
          doc.box,
          key,
          `baffle-keymap-aad:${doc.sessionId || this.sessionId}`,
        );
        try {
          return JSON.parse(pt.toString('utf8'));
        } finally {
          pt.fill(0);
        }
      } finally {
        key.fill(0);
      }
    }

    throw new Error(`Unknown keymap mode: ${doc.mode}`);
  }
}