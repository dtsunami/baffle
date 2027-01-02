/**
 * Vault, decoder keyring and receipt chain
 * (`src/vault/secretbox.js`, `src/baffle/keymap.js`, `src/harness/audit.js`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { Vault, normalizeSlug } from '../src/vault/secretbox.js';
import { SessionKeymap } from '../src/baffle/keymap.js';
import { AuditChain } from '../src/harness/audit.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { isolatedHome } from './helpers/tmp.js';

const AT = '@';
const SYM = `${AT}sym:`;
const EMAIL = ['ada', 'example.com'].join(AT);

const newVault = (home, file = 'vault.enc') =>
  new Vault({ file: path.join(home, file), fastForTests: true });

describe('vault', () => {
  it('initializes, stores, lists and deletes entries', async () => {
    const iso = isolatedHome();
    try {
      const vault = newVault(iso.home);
      expect(vault.exists).toBe(false);
      expect(await vault.unlock('correct horse')).toMatchObject({ created: true });
      expect(vault.exists).toBe(true);
      expect(vault.unlocked).toBe(true);

      await vault.set('sip/password', 'sekret');
      await vault.set('hf/token', 'token-value');
      expect(vault.get('sip/password')).toBe('sekret');
      expect(vault.has('hf/token')).toBe(true);
      expect(vault.list()).toEqual(['hf/token', 'sip/password']);
      expect(await vault.delete('hf/token')).toBe(true);
      expect(await vault.delete('hf/token')).toBe(false);

      vault.wipe();
      expect(vault.unlocked).toBe(false);
    } finally {
      iso.dispose();
    }
  });

  it('reopens with the right passphrase and rejects the wrong one', async () => {
    const iso = isolatedHome();
    try {
      const a = newVault(iso.home);
      await a.unlock('right-pass');
      await a.set('modem/psk', 'psk-value');
      a.wipe();

      await expect(newVault(iso.home).unlock('wrong-pass')).rejects.toThrow();

      const right = newVault(iso.home);
      expect(await right.unlock('right-pass')).toMatchObject({ created: false, count: 1 });
      expect(right.get('modem/psk')).toBe('psk-value');
      right.wipe();
    } finally {
      iso.dispose();
    }
  });

  it('refuses operations while locked', async () => {
    const iso = isolatedHome();
    try {
      const vault = newVault(iso.home);
      await expect(vault.set('a/b', 'x')).rejects.toThrow(/locked/);
      expect(() => vault.get('a/b')).toThrow(/locked/);
      expect(() => vault.deriveSubkey('ctx')).toThrow(/locked/);
      expect(vault.list()).toEqual([]);
      expect(vault.has('a/b')).toBe(false);
    } finally {
      iso.dispose();
    }
  });

  it('rejects empty passphrases and unsupported vault versions', async () => {
    const iso = isolatedHome();
    try {
      await expect(newVault(iso.home).unlock('')).rejects.toThrow(/non-empty/);
      fs.writeFileSync(
        path.join(iso.home, 'vault.enc'),
        JSON.stringify({ version: 99, salt: '', box: {} }),
      );
      await expect(newVault(iso.home).unlock('pw')).rejects.toThrow(/Unsupported vault version/);
    } finally {
      iso.dispose();
    }
  });

  it('strips the @vault: prefix, trims, and rejects unsafe characters', () => {
    const AT = '@';
    expect(normalizeSlug(` ${AT}vault:sip/password `)).toBe('sip/password');
    expect(normalizeSlug('hf/token')).toBe('hf/token');
    expect(() => normalizeSlug('bad slug!')).toThrow(/Invalid vault slug/);
  });

  it('persists optional per-slug origin bindings encrypted inside vault.enc and prompts screen-redacted on bare /vault unlock & /vault set', async () => {
    const { handleSlashCommand, redactSensitiveSlashCommand, isSensitiveSlashCommand } = await import(
      '../src/ui/commands.js'
    );
    const { maskSensitiveInlineDisplay } = await import('../src/ui/highlight.js');
    const { PromptHistory } = await import('../src/session/history.js');

    const iso = isolatedHome();
    try {
      const vault = newVault(iso.home);
      const sanitizer = new SentinelSanitizer({ level: 'pii', vault });
      const hist = new PromptHistory({ home: iso.home, cwd: iso.work });
      const session = { vault, sanitizer, cfg: { home: iso.home }, sandbox: { writeRoot: iso.work }, history: hist };
      const msgs = [];
      let pendingPrompt = null;

      // 1. Bare `/vault unlock` triggers screen-redacted `promptMaskedSecret` instead of echoing passphrase
      await handleSlashCommand('/vault unlock', {
        session,
        push: (m) => msgs.push(m.text),
        promptMaskedSecret: (req) => {
          pendingPrompt = req;
        },
        exit: () => {},
      });
      expect(pendingPrompt?.kind).toBe('vault-unlock');
      await pendingPrompt.onSubmit('screen-safe-passphrase');
      expect(vault.unlocked).toBe(true);

      // 2. Bare `/vault set acme/pass` triggers screen-redacted `promptMaskedSecret`
      pendingPrompt = null;
      await handleSlashCommand('/vault set acme/pass', {
        session,
        push: (m) => msgs.push(m.text),
        promptMaskedSecret: (req) => {
          pendingPrompt = req;
        },
        exit: () => {},
      });
      expect(pendingPrompt?.kind).toBe('vault-set');
      expect(pendingPrompt?.slug).toBe('acme/pass');
      await pendingPrompt.onSubmit('TopSecretAcme99!');
      expect(vault.get('acme/pass')).toBe('TopSecretAcme99!');

      // 3. `/vault bind` pins browser origin metadata and survives lock/unlock round-trip
      await handleSlashCommand('/vault bind acme/pass https://portal.acme.com/login *.acme.org', {
        session,
        push: (m) => msgs.push(m.text),
        exit: () => {},
      });
      expect(vault.getMeta('acme/pass')).toEqual({ origins: ['portal.acme.com', 'acme.org'] });

      vault.wipe();
      expect(vault.getMeta('acme/pass')).toBeNull();

      const reopened = newVault(iso.home);
      await reopened.unlock('screen-safe-passphrase');
      expect(reopened.getMeta('acme/pass')).toEqual({ origins: ['portal.acme.com', 'acme.org'] });
      reopened.wipe();

      // 4. Redaction helpers & PromptHistory block passphrases/secrets from scrollback, screencap, and history.jsonl
      expect(isSensitiveSlashCommand('/vault unlock my-secret-pass')).toBe(true);
      expect(redactSensitiveSlashCommand('/vault unlock my-secret-pass')).toBe('/vault unlock [REDACTED]');
      expect(redactSensitiveSlashCommand('/vault unlock')).toBe('/vault unlock');
      expect(redactSensitiveSlashCommand('/vault unlock phone')).toBe('/vault unlock phone');
      expect(redactSensitiveSlashCommand('/vault set acme/pass hunter2')).toBe('/vault set acme/pass [REDACTED]');
      expect(redactSensitiveSlashCommand('/sip setup api me@x.com ApiPass123 +14155550199')).toBe(
        '/sip setup api me@x.com [REDACTED] +14155550199',
      );
      expect(maskSensitiveInlineDisplay('/vault unlock hunter2')).toBe('/vault unlock •••••••');
      expect(maskSensitiveInlineDisplay('/vault unlock phone')).toBe('/vault unlock phone');
      expect(maskSensitiveInlineDisplay('/vault set hf/token hf_12345')).toBe('/vault set hf/token ••••••••');
      expect(hist.add('/vault unlock leaked-pass')).toBeNull();
      expect(hist.add('/vault set a/b leaked-val')).toBeNull();
    } finally {
      iso.dispose();
    }
  });
});

describe('session keymap (keymap.enc)', () => {
  it('writes nothing in plaintext while the vault is locked', async () => {
    const iso = isolatedHome();
    try {
      const km = new SessionKeymap({
        sessionDir: iso.work,
        sessionId: 'abc',
        vault: newVault(iso.home),
      });
      expect(await km.save({ [`${SYM}EMAIL_01`]: EMAIL })).toBe(false);
      expect(km.exists).toBe(false);
    } finally {
      iso.dispose();
    }
  });

  it('round-trips the sentinel map under the vault subkey', async () => {
    const iso = isolatedHome();
    try {
      const vault = newVault(iso.home);
      await vault.unlock('pw');
      const map = { [`${SYM}EMAIL_01`]: EMAIL, [`${SYM}ACCT_01`]: ['1234', '5678'].join('-') };

      const km = new SessionKeymap({ sessionDir: iso.work, sessionId: 'abc', vault });
      expect(await km.save(map)).toBe(true);
      expect(km.exists).toBe(true);

      const raw = fs.readFileSync(path.join(iso.work, 'keymap.enc'), 'utf8');
      expect(raw).not.toContain(EMAIL);
      expect(await km.load()).toEqual(map);

      vault.wipe();
      await expect(
        new SessionKeymap({ sessionDir: iso.work, sessionId: 'abc', vault }).load(),
      ).rejects.toThrow(/Vault is locked/);
    } finally {
      iso.dispose();
    }
  });

  it('supports a standalone passphrase keyring', async () => {
    const iso = isolatedHome();
    try {
      const km = new SessionKeymap({ sessionDir: iso.work, sessionId: 'xyz', vault: null });
      const map = { [`${SYM}PERSON_01`]: 'Ada Lovelace' };
      expect(await km.saveWithPassphrase(map, 'ring-pass', { fastForTests: true })).toBe(true);
      expect(await km.load({ passphrase: 'ring-pass', fastForTests: true })).toEqual(map);
      await expect(km.load({ fastForTests: true })).rejects.toThrow(/Passphrase required/);
    } finally {
      iso.dispose();
    }
  });
});

describe('audit chain', () => {
  it('appends sentinel-scrubbed links and verifies them', () => {
    const iso = isolatedHome();
    try {
      const sanitizer = new SentinelSanitizer({ level: 'pii' });
      const audit = new AuditChain({ sessionDir: iso.work, sanitizer });
      audit.append('op', { op: 'write', note: `mail ${EMAIL}` });
      audit.append('voice.disclosure', { to: 'toll-free' });

      const raw = fs.readFileSync(path.join(iso.work, 'receipts', 'chain.jsonl'), 'utf8');
      expect(raw).not.toContain(EMAIL);
      expect(raw).toContain(`${SYM}EMAIL_01`);

      const res = audit.verify();
      expect(res.ok).toBe(true);
      expect(res.count).toBe(2);
      expect(res.headHash).toHaveLength(64);
    } finally {
      iso.dispose();
    }
  });

  it('detects a tampered link', () => {
    const iso = isolatedHome();
    try {
      const audit = new AuditChain({ sessionDir: iso.work });
      audit.append('op', { op: 'read', path: 'a.js' });
      audit.append('op', { op: 'read', path: 'b.js' });

      const chainFile = path.join(iso.work, 'receipts', 'chain.jsonl');
      const lines = fs.readFileSync(chainFile, 'utf8').split('\n').filter(Boolean);
      const rec = JSON.parse(lines[0]);
      rec.payload.path = 'tampered.js';
      lines[0] = JSON.stringify(rec);
      fs.writeFileSync(chainFile, lines.join('\n') + '\n');

      const res = new AuditChain({ sessionDir: iso.work }).verify();
      expect(res.ok).toBe(false);
      expect(res.brokenAt).toBe(1);
      expect(res.reason).toMatch(/hash mismatch/);
    } finally {
      iso.dispose();
    }
  });

  it('reports an empty chain as valid', () => {
    const iso = isolatedHome();
    try {
      expect(new AuditChain({ sessionDir: iso.work }).verify()).toEqual({
        ok: true,
        count: 0,
        headHash: '0'.repeat(64),
      });
    } finally {
      iso.dispose();
    }
  });
});