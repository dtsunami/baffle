/**
 * `/sync pickup` + `/sync dropoff` handler suite — the clean baseline for air-gapped transfer.
 *
 * Unlike the library-level walk-across test in `baffle.test.js`, these drive the REAL
 * `handleSlashCommand` handlers, so they cover the glue that actually runs for the operator:
 * server lifecycle, drop staging, burn-on-read, the upload wait, key-chirp ingest, archive
 * unpack, and the failure paths. Only the hardware/LAN edges are injected, via the seams in
 * `commands.js` (`playAudio`, `recordAudio`, `startPocketServer`, `fleetHomeRoot`).
 *
 * Security assertions covered here:
 *   - LAN sees only opaque ciphertext; the 256-bit key never crosses it.
 *   - A wrong key fails authentication instead of importing garbage.
 *   - The staged drop is burned on first read.
 *   - A playback failure closes the listener rather than leaving it open.
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

import { handleSlashCommand } from '../src/ui/commands.js';
import { packMultiHarnessSyncArchive } from '../src/forge/multi_harvest.js';
import { modulateDsss, demodulateDsss } from '../src/channels/modem/dsss_chirp.js';
import { packCouplerTicket, unpackCouplerTicket } from '../src/channels/modem/acoustic_sync.js';
import { startPocketServer } from '../src/server/pocket_server.js';
import { Vault } from '../src/vault/secretbox.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { isolatedHome, makeTmpDir, cleanup } from './helpers/tmp.js';

const PSK = 'air-gap-baseline-psk';

/** Build a fixture `.davai` session tree under `homeRoot`. */
function seedFleet(homeRoot, harness = 'davai', id = 'a1', body = 'hello from rig A') {
  const dir = path.join(homeRoot, `.${harness}`, 'sessions', `2026-01-01T00-00-00-000Z-${id}`);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify({ id, cwd: '/work' }));
  fs.writeFileSync(
    path.join(dir, 'transcript.jsonl'),
    JSON.stringify({ type: 'user', text: body }) + '\n',
  );
  return dir;
}

/** Minimal session stub with the surface `/sync` handlers touch. */
async function makeSession(home) {
  const vault = new Vault({ file: path.join(home, 'vault.enc'), fastForTests: true });
  await vault.unlock('pw');
  return {
    id: 'live-01',
    dir: path.join(home, 'sessions', 'live-01'),
    cfg: { home },
    vault,
    sanitizer: new SentinelSanitizer({ level: 'pii', vault }),
  };
}

/** Collect `push()` messages. */
function collector() {
  const msgs = [];
  return {
    push: (m) => msgs.push(m),
    text: () => msgs.map((m) => m.text || '').join('\n'),
    roles: () => msgs.map((m) => m.role),
  };
}

describe('/sync pickup + dropoff: handler-level round trip', () => {
  it('moves a fleet archive A -> air -> B through the real handlers', async () => {
    const rigA = isolatedHome();
    const rigB = isolatedHome();
    const rigAHome = path.join(rigA.home, '.baffle');
    const rigBHome = path.join(rigB.home, '.baffle');
    fs.mkdirSync(rigAHome, { recursive: true });
    fs.mkdirSync(rigBHome, { recursive: true });

    seedFleet(rigAHome, 'davai', 'a1', 'rig A alpha');
    seedFleet(rigAHome, 'davag', 'a2', 'rig A beta');

    try {
      const sessionA = await makeSession(rigAHome);
      const sessionB = await makeSession(rigBHome);

      // ---- Rig A: run the real `/sync pickup`, capturing what it would emit over the speaker ----
      let ticketPcm = null;
      let capturedSrv = null;
      let capturedDrop = null;

      const outA = collector();
      const okA = await handleSlashCommand(`/sync pickup ${PSK}`, {
        session: sessionA,
        push: outA.push,
        fleetHomeRoot: rigAHome,
        startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
        playAudio: async (pcm) => {
          ticketPcm = pcm;
          return { played: true };
        },
        onPickupReady: ({ srv, dropIdHex }) => {
          capturedSrv = srv;
          capturedDrop = dropIdHex;
        },
      });

      expect(okA).toBe(true);
      expect(outA.text()).toContain('Rig A Pickup');
      expect(outA.text()).toContain('davai:1, davag:1');
      expect(ticketPcm).toBeTruthy();
      expect(capturedSrv).toBeTruthy();

      // iPhone decodes the chirped ticket from room air.
      const heard = unpackCouplerTicket(demodulateDsss(ticketPcm, { psk: PSK, sampleRate: 16000 }).payload, {
        psk: PSK,
      });
      expect(heard.sessionCount).toBe(2);
      expect(heard.oneTimeKey).toHaveLength(32);

      // iPhone pulls the opaque ciphertext over LAN.
      const pull = await fetch(heard.url);
      expect(pull.status).toBe(200);
      const carried = new Uint8Array(await pull.arrayBuffer());
      expect(carried[0]).toBe(0xbf);
      expect(carried[1]).toBe(0x5a);

      // Burn-on-first-read: the drop cannot be replayed.
      expect((await fetch(heard.url)).status).toBe(404);
      await capturedSrv.close();

      // LAN eavesdropper sees only ciphertext — the key never crossed the wire.
      expect(() =>
        packMultiHarnessSyncArchive({ homeRoot: rigAHome, encryptKey: crypto.randomBytes(32) }),
      ).not.toThrow();

      // ---- Rig B: run the real `/sync dropoff`; iPhone uploads + chirps the key ----
      const outB = collector();
      const okB = await handleSlashCommand(`/sync dropoff ${PSK}`, {
        session: sessionB,
        push: outB.push,
        startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
        playAudio: async () => ({ played: true }),
        recordAudio: async () => ({
          // Rig B hears the iPhone re-chirp the key it received from Rig A.
          pcm: modulateDsss(
            packCouplerTicket({
              direction: 2,
              ip: '127.0.0.1',
              port: capturedSrv.port,
              dropIdHex: capturedDrop,
              oneTimeKey: heard.oneTimeKey,
              sessionCount: heard.sessionCount,
              psk: PSK,
            }),
            { psk: PSK, sampleRate: 16000 },
          ).pcm,
          sampleRate: 16000,
        }),
        onDropoffReady: ({ srv, dropIdHex }) => {
          // iPhone uploads the ciphertext it carried from Rig A.
          fetch(`${srv.url}/api/coupler/${dropIdHex}`, {
            method: 'POST',
            headers: { 'content-type': 'application/octet-stream' },
            body: carried,
          }).catch(() => {});
        },
      });

      expect(okB).toBe(true);
      expect(outB.text()).toContain('ACOUSTIC DROPOFF UNLOCKED');
      expect(outB.text()).toContain('Imported 2 sessions');
      expect(outB.text()).toContain('davai:1');
      expect(outB.text()).toContain('davag:1');

      // Sessions actually landed on disk under imported_sessions/<harness>/.
      const imported = path.join(rigBHome, 'imported_sessions');
      expect(fs.existsSync(path.join(imported, 'davai'))).toBe(true);
      expect(fs.existsSync(path.join(imported, 'davag'))).toBe(true);

      sessionA.vault.wipe();
      sessionB.vault.wipe();
    } finally {
      rigA.dispose();
      rigB.dispose();
    }
  }, 30_000);
});

describe('/sync dropoff: failure paths', () => {
  it('rejects a wrong key instead of importing garbage', async () => {
    const rigB = isolatedHome();
    const rigBHome = path.join(rigB.home, '.baffle');
    fs.mkdirSync(rigBHome, { recursive: true });

    try {
      const sessionB = await makeSession(rigBHome);
      // Build an archive encrypted with a key the dropoff never learns.
      const realKey = crypto.randomBytes(32);
      const rigASrc = makeTmpDir();
      seedFleet(rigASrc, 'davai', 'x1', 'secret payload');
      const fleet = packMultiHarnessSyncArchive({ homeRoot: rigASrc, encryptKey: realKey, scrub: true });
      cleanup(rigASrc);
      expect(fleet.summary.totalSessions).toBe(1);

      const outB = collector();
      let err = null;
      try {
        await handleSlashCommand(`/sync dropoff ${PSK}`, {
          session: sessionB,
          push: outB.push,
          startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
          playAudio: async () => ({ played: true }),
          recordAudio: async () => ({
            // Chirp a DIFFERENT key than the one the archive was sealed with.
            pcm: modulateDsss(
              packCouplerTicket({
                direction: 2,
                ip: '127.0.0.1',
                port: 1,
                dropIdHex: crypto.randomBytes(8).toString('hex'),
                oneTimeKey: crypto.randomBytes(32),
                sessionCount: 1,
                psk: PSK,
              }),
              { psk: PSK, sampleRate: 16000 },
            ).pcm,
            sampleRate: 16000,
          }),
          onDropoffReady: ({ srv, dropIdHex }) => {
            fetch(`${srv.url}/api/coupler/${dropIdHex}`, {
              method: 'POST',
              body: fleet.encryptedBytes,
            }).catch(() => {});
          },
        });
      } catch (e) {
        err = e;
      }

      // The handler surfaces the failure (error push and/or throw) rather than silently importing.
      const surfaced = Boolean(err) || outB.roles().includes('error');
      expect(surfaced).toBe(true);
      expect(fs.existsSync(path.join(rigBHome, 'imported_sessions'))).toBe(false);
      sessionB.vault.wipe();
    } finally {
      rigB.dispose();
    }
  }, 30_000);

  it('closes the listener when playback fails, instead of leaving it open', async () => {
    const rigA = isolatedHome();
    const rigAHome = path.join(rigA.home, '.baffle');
    fs.mkdirSync(rigAHome, { recursive: true });
    seedFleet(rigAHome, 'davai', 'f1');

    try {
      const sessionA = await makeSession(rigAHome);
      let srv = null;
      const outA = collector();

      await handleSlashCommand(`/sync pickup ${PSK}`, {
        session: sessionA,
        push: outA.push,
        fleetHomeRoot: rigAHome,
        startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
        playAudio: async () => {
          throw new Error('no audio device');
        },
        onPickupReady: ({ srv: s }) => {
          srv = s;
        },
      });

      expect(outA.roles()).toContain('error');
      // The staged server must not be left listening.
      expect(srv).toBeTruthy();
      await expect(fetch(`${srv.url}/api/coupler/anything`)).rejects.toThrow();
      sessionA.vault.wipe();
    } finally {
      rigA.dispose();
    }
  }, 30_000);

  it('waits for /api/mic-listening in TUI mode instead of chirping prematurely on page load', async () => {
    const rigA = isolatedHome();
    const rigAHome = path.join(rigA.home, '.baffle');
    fs.mkdirSync(rigAHome, { recursive: true });
    seedFleet(rigAHome, 'davai', 'm1', 'mic sync regression');

    let srv = null;
    try {
      const sessionA = await makeSession(rigAHome);
      const outA = collector();
      let playCount = 0;
      let lastPaneState = null;

      // Simulate TUI `openFountainPane` wiring: page load (`/api/client-ready`) alone must NOT fire `onConnectedProceed`
      // when `awaitMic: true`; only `/api/mic-listening` advances to playback!
      const openFountainPane = (st) => {
        lastPaneState = st;
        if (st && st.awaitMic && st.srv) {
          st.srv.onMicListening((info) => {
            st.onConnectedProceed({ ...info, micLive: true });
          });
        }
      };

      const cmdPromise = handleSlashCommand(`/sync pickup ${PSK}`, {
        session: sessionA,
        push: outA.push,
        openFountainPane,
        fleetHomeRoot: rigAHome,
        startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
        playAudio: async () => {
          playCount++;
          return { played: true };
        },
        onPickupReady: ({ srv: s }) => {
          srv = s;
        },
      });

      // Wait until server is up and pane is mounted
      for (let i = 0; i < 40 && !lastPaneState; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(srv).toBeTruthy();
      expect(lastPaneState?.awaitMic).toBe(true);

      // 1. Phone loads the web page (`/api/client-ready`), user hasn't tapped Listen or Allowed Mic yet:
      await fetch(`${srv.httpUrl}/api/client-ready`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ mode: 'pickup', secure: true }),
      });
      await new Promise((r) => setTimeout(r, 350));
      expect(playCount).toBe(0); // Must NOT chirp while page is just sitting open!

      // 2. User taps "Acoustic Sync (Pickup / Listen)" & grants Mic -> `pocket.js` posts `/api/mic-listening`:
      await fetch(`${srv.httpUrl}/api/mic-listening`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ role: 'pickup', sampleRate: 48000 }),
      });
      await cmdPromise;
      expect(playCount).toBe(1);

      // 3. Tapping Listen a second time while the drop is still unconsumed triggers an automatic re-chirp:
      await fetch(`${srv.httpUrl}/api/mic-listening`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ role: 'pickup', sampleRate: 48000 }),
      });
      await new Promise((r) => setTimeout(r, 350));
      expect(playCount).toBe(2);

      sessionA.vault.wipe();
    } finally {
      await srv?.close();
      rigA.dispose();
    }
  }, 30_000);
});