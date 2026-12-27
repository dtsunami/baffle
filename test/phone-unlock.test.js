/**
 * Phone Unlock Broker — P-256 sealed challenge, reveal/admin windows, monitor endpoints.
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { Vault } from '../src/vault/secretbox.js';
import {
  PhoneUnlockBroker,
  sealToP256PublicKey,
  openP256Sealed,
  buildUnlockQrPayload,
  parseUnlockQrPayload,
  grantReveal,
  isRevealActive,
  isAdminActive,
  clearReveal,
  startPhoneUnlock,
  completePhoneUnlock,
} from '../src/vault/phone_unlock.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { isolatedHome } from './helpers/tmp.js';

describe('phone unlock broker', () => {
  it('seals and opens P-256 envelopes', () => {
    const broker = new PhoneUnlockBroker();
    const ch = broker.createChallenge();
    const env = sealToP256PublicKey('correct horse', ch.publicKey);
    expect(openP256Sealed(env, broker.challenges.get(ch.id).privateKey)).toBe('correct horse');
    broker.dispose();
  });

  it('rejects expired and replayed challenges', async () => {
    const broker = new PhoneUnlockBroker({ ttlMs: 50 });
    const ch = broker.createChallenge();
    await new Promise((r) => setTimeout(r, 80));
    expect(broker.submitUnlock(ch.id, sealToP256PublicKey('pw', ch.publicKey)).ok).toBe(false);
    const ch2 = broker.createChallenge();
    expect(broker.submitUnlock(ch2.id, sealToP256PublicKey('pw', ch2.publicKey)).ok).toBe(true);
    expect(broker.submitUnlock(ch2.id, sealToP256PublicKey('pw', ch2.publicKey)).ok).toBe(false);
    broker.dispose();
  });

  it('round-trips QR payloads', () => {
    const broker = new PhoneUnlockBroker();
    const ch = broker.createChallenge();
    const payload = buildUnlockQrPayload(ch, 'https://rig.local:45959');
    const parsed = parseUnlockQrPayload(payload);
    expect(parsed.id).toBe(ch.id);
    expect(parsed.pub).toBe(ch.publicKey);
    expect(parsed.url).toContain('/api/vault/phone-unlock/' + ch.id + '/submit');
    broker.dispose();
  });

  it('unlocks a real vault and grants timed reveal/admin windows', async () => {
    const iso = isolatedHome();
    try {
      const vault = new Vault({ file: path.join(iso.home, 'vault.enc'), fastForTests: true });
      await vault.unlock('phone-pass');
      await vault.set('sip/password', 'sekret');
      vault.wipe();
      const session = { vault, phoneUnlock: new PhoneUnlockBroker() };
      const ch = startPhoneUnlock(session, { baseUrl: 'https://rig.local:45959' });
      const done = completePhoneUnlock(session, ch.id);
      expect(session.phoneUnlock.submitUnlock(ch.id, sealToP256PublicKey('phone-pass', ch.publicKey)).ok).toBe(true);
      const info = await done;
      expect(info.count).toBe(1);
      expect(vault.get('sip/password')).toBe('sekret');
      expect(isRevealActive(session)).toBe(true);
      expect(isAdminActive(session)).toBe(true);
      clearReveal(session);
      expect(isRevealActive(session)).toBe(false);
      session.phoneUnlock.dispose();
    } finally {
      iso.dispose();
    }
  });

  it('exposes reveal-gated secrets and admin-gated backup via monitor server', async () => {
    const iso = isolatedHome();
    let sess = null;
    let mon = null;
    try {
      sess = await createBaffleSession({ cwd: iso.work, fastForTests: true, vaultPassphrase: 'gui-pass' });
      await sess.vault.set('sip/password', 'gui-sekret');
      mon = await startMonitorServer({ host: '127.0.0.1', port: 0, home: iso.home, session: sess });
      const auth = mon.authHeaders;
      const slugs = await (await fetch(mon.url + '/api/vault/secrets', { headers: auth })).json();
      expect(slugs.slugs).toContain('sip/password');
      expect(slugs.reveal).toBe(false);
      const denied = await fetch(mon.url + '/api/vault/secrets?reveal=1', { headers: auth });
      expect(denied.status).toBe(403);
      const adminDenied = await fetch(mon.url + '/api/appliance/backup/export', {
        method: 'POST', headers: { 'content-type': 'application/json', ...auth },
        body: JSON.stringify({ passphrase: 'backup-pass' }),
      });
      expect(adminDenied.status).toBe(403);
      grantReveal(sess, { revealMs: 60_000, adminMs: 60_000 });
      const revealed = await (await fetch(mon.url + '/api/vault/secrets?reveal=1', { headers: auth })).json();
      expect(revealed.entries).toContainEqual(['sip/password', 'gui-sekret']);
      const state = await (await fetch(mon.url + '/api/agent/state', { headers: auth })).json();
      expect(state.revealActive).toBe(true);
      expect(state.adminActive).toBe(true);
      const prior = await (await fetch(mon.url + '/api/sessions/' + sess.id + '/transcript?reveal=1', { headers: auth })).json();
      expect(prior.ok).toBe(true);
      expect(Array.isArray(prior.transcript)).toBe(true);
    } finally {
      await mon?.close();
      await sess?.teardown('test');
      iso.dispose();
    }
  });
});
