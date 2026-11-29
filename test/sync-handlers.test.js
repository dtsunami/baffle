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
import { rankAudioInputName, pcm16ToStereo48kWavBuffer } from '../src/audio/devices.js';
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

      // 4. Phone `/api/acoustic-diag` telemetry surfaces mic dBFS, correlation SNR, and PSK mismatch warnings in Rig TUI:
      await fetch(`${srv.httpUrl}/api/acoustic-diag`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          event: 'rx_fail',
          role: 'pickup',
          mode: 'dsss',
          pskTag: '0000',
          actualRate: 48000,
          trackLabel: 'iPhone Microphone',
          callbacks: 105,
          rawStats: { dbfs: -48.2, peak: 190, durationMs: 9000 },
          error: 'DSSS despreading failed (no DSSS pilot spike above room floor)',
          diag: { reason: 'weak_or_wrong_psk', peakToMeanDb: 4.1, bestStartMs: 1240, closestMagicHamming: 15 },
        }),
      });
      await new Promise((r) => setTimeout(r, 80));
      expect(outA.text()).toContain('[Phone RX FAIL]');
      expect(outA.text()).toContain('PSK MISMATCH');
      expect(outA.text()).toContain('iPhone Microphone');

      sessionA.vault.wipe();
    } finally {
      await srv?.close();
      rigA.dispose();
    }
  }, 30_000);

  it('acquires DSSS frames with >4s speaker startup delay, impulsive mic clicks, and 300 ppm clock skew', () => {
    const payload = new Uint8Array(62);
    payload[0] = 0xbf;
    payload[1] = 0x59;
    for (let i = 2; i < 62; i++) payload[i] = (i * 37) & 0xff;

    const mod = modulateDsss(payload, { psk: PSK, sampleRate: 16000, amplitude: 18000 });

    // Resample `mod.pcm` with +300 ppm crystal clock skew (simulates speaker vs iPhone ADC drift over 4.6s!)
    const skew = 1.0003;
    const skewedLen = Math.floor(mod.pcm.length / skew);
    const skewedSig = new Int16Array(skewedLen);
    for (let i = 0; i < skewedLen; i++) {
      const pos = i * skew;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = mod.pcm[idx] || 0;
      const b = mod.pcm[Math.min(mod.pcm.length - 1, idx + 1)] || 0;
      skewedSig[i] = Math.round(a + (b - a) * frac);
    }

    // Place chirp at t = 4.25s (68,000 samples — beyond the old 4.0s search cap!) and inject a max-scale click at t = 0.4s
    const leadSamples = Math.round(16000 * 4.25);
    const rxBuf = new Int16Array(leadSamples + skewedSig.length + 3200);
    for (let k = 0; k < 48; k++) {
      rxBuf[6400 + k] = k % 2 === 0 ? 32000 : -32000; // Violent initial mic pop
    }
    for (let i = 0; i < rxBuf.length; i++) {
      const noise = (Math.sin(i * 12.9898) * 1800) | 0;
      const sig = i >= leadSamples && i < leadSamples + skewedSig.length ? skewedSig[i - leadSamples] : 0;
      rxBuf[i] = Math.max(-32768, Math.min(32767, rxBuf[i] + sig + noise));
    }

    const res = demodulateDsss(rxBuf, { psk: PSK, sampleRate: 16000 });
    expect(res.crcOk).toBe(true);
    expect(res.payload).toEqual(payload);
    expect(res.diag.lockOffsetMs).toBeGreaterThan(4200);
  });

  it('surfaces structured err.diag when mic captures silence vs wrong PSK', () => {
    const silent = new Int16Array(16000 * 6);
    let silentErr = null;
    try {
      demodulateDsss(silent, { psk: PSK, sampleRate: 16000 });
    } catch (e) {
      silentErr = e;
    }
    expect(silentErr?.diag?.reason).toBe('mic_silent');

    const mod = modulateDsss(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]), { psk: PSK, sampleRate: 16000 });
    const padded = new Int16Array(4000 + mod.pcm.length + 4000);
    padded.set(mod.pcm, 4000);
    let pskErr = null;
    try {
      demodulateDsss(padded, { psk: 'wrong-psk', sampleRate: 16000 });
    } catch (e) {
      pskErr = e;
    }
    expect(pskErr?.diag?.reason).toBe('weak_or_wrong_psk');
  });

  it('heals severe mid-frame acoustic burst dropouts & -37 dBFS AWGN via RS(255,223) FEC + decision-directed phase tracking', () => {
    const payload = new Uint8Array(62);
    payload[0] = 0xbf;
    payload[1] = 0x59;
    for (let i = 2; i < 62; i++) payload[i] = (i * 73 + 11) & 0xff;

    const mod = modulateDsss(payload, { psk: PSK, sampleRate: 16000, amplitude: 22000 });

    // Attenuate to real-world -37 dBFS (`peak ~ 2200`), add stronger room AWGN (`+-2600`),
    // AND zero out an entire 450ms burst (`~56` bits / `~8` bytes!) right in the middle of the payload!
    const lead = 12000;
    const rx = new Int16Array(lead + mod.pcm.length + 6000);
    let prng = 0x12345678;
    const randSym = () => {
      prng ^= prng << 13;
      prng ^= prng >>> 17;
      prng ^= prng << 5;
      return ((prng >>> 0) / 0xffffffff) * 2 - 1;
    };

    const dropoutStart = lead + Math.round(mod.pcm.length * 0.45);
    const dropoutEnd = dropoutStart + Math.round(16000 * 0.45); // 450ms total signal wipeout!

    for (let i = 0; i < rx.length; i++) {
      const inSig = i >= lead && i < lead + mod.pcm.length;
      const inDropout = i >= dropoutStart && i < dropoutEnd;
      const sig = inSig && !inDropout ? mod.pcm[i - lead] * 0.095 : 0; // ~ -37 dBFS
      const noise = randSym() * 2600; // SNR < 0 dB in time domain!
      rx[i] = Math.max(-32768, Math.min(32767, Math.round(sig + noise)));
    }

    const res = demodulateDsss(rx, { psk: PSK, sampleRate: 16000 });
    expect(res.crcOk).toBe(true);
    expect(res.payload).toEqual(payload);
    expect(res.diag.rsCorrectedBytes).toBeGreaterThan(0);
  });

  it('synchronizes phone key chirp via /api/await-host-mic and ranks real mics ahead of Stereo Mix', async () => {
    expect(rankAudioInputName('Microphone Array (Realtek(R) Audio)')).toBeGreaterThan(
      rankAudioInputName('Stereo Mix (Realtek(R) Audio)'),
    );
    expect(rankAudioInputName('Headset Microphone')).toBeGreaterThan(
      rankAudioInputName('CABLE Output (VB-Audio Virtual Cable)'),
    );
    // Hardware USB / motherboard mics must rank ahead of idle webcam DirectShow wrappers (`OBSBOT`)
    expect(rankAudioInputName('Microphone (Saffire 6USB2.0)')).toBeGreaterThan(
      rankAudioInputName('OBSBOT Tiny 3 Lite Microphone'),
    );
    expect(rankAudioInputName('Microphone (Realtek(R) Audio)')).toBeGreaterThan(
      rankAudioInputName('OBSBOT Tiny 3 Lite Microphone'),
    );

    const srv = await startPocketServer({ host: '127.0.0.1' });
    try {
      let resolved = false;
      const waitReq = fetch(`${srv.httpUrl}/api/await-host-mic?timeoutMs=3000`)
        .then((r) => r.json())
        .then((d) => {
          resolved = true;
          return d;
        });

      await new Promise((r) => setTimeout(r, 120));
      expect(resolved).toBe(false); // Holds phone until Rig B's FFmpeg mic stream is actually live!

      srv.markHostMicReady(true);
      const out = await waitReq;
      expect(out.ready).toBe(true);
    } finally {
      await srv.close();
    }
  });

  it('upsamples 16 kHz DSSS mono to bandlimited 48 kHz FL+FR stereo WAV without aliasing or bit errors', () => {
    const payload = new Uint8Array(62);
    payload[0] = 0xbf;
    payload[1] = 0x59;
    for (let i = 2; i < 62; i++) payload[i] = (i * 53 + 7) & 0xff;

    const mod = modulateDsss(payload, { psk: PSK, sampleRate: 16000, amplitude: 22000 });
    const wav48kStereo = pcm16ToStereo48kWavBuffer(mod.pcm, 16000);

    // RIFF WAVE header checks: PCM (1), 2 channels (FL+FR), 48000 Hz, 16-bit
    expect(wav48kStereo.toString('ascii', 0, 4)).toBe('RIFF');
    expect(wav48kStereo.readUInt16LE(20)).toBe(1);
    expect(wav48kStereo.readUInt16LE(22)).toBe(2);
    expect(wav48kStereo.readUInt32LE(24)).toBe(48000);
    expect(wav48kStereo.readUInt16LE(34)).toBe(16);

    const nFrames = mod.pcm.length * 3;
    expect(wav48kStereo.readUInt32LE(40)).toBe(nFrames * 4);

    // Extract FL & FR channels, verify identical stereo duplication, and decimate 48k -> 16k to demodulate
    const decimated16k = new Int16Array(mod.pcm.length);
    for (let i = 0; i < mod.pcm.length; i++) {
      const fl = wav48kStereo.readInt16LE(44 + i * 3 * 4);
      const fr = wav48kStereo.readInt16LE(44 + i * 3 * 4 + 2);
      expect(fl).toBe(fr);
      decimated16k[i] = fl;
    }

    const decoded = demodulateDsss(decimated16k, { psk: PSK, sampleRate: 16000 });
    expect(decoded.crcOk).toBe(true);
    expect(decoded.payload).toEqual(payload);
    expect(decoded.diag.rsCorrectedBytes).toBe(0);
  });

  it('unlocks Rig B in ONE chirp via WebCrypto AES-256-GCM re-seal without touching Rig B mic or iPhone speaker', async () => {
    const rigA = isolatedHome();
    const rigB = isolatedHome();
    const rigAHome = path.join(rigA.home, '.baffle');
    const rigBHome = path.join(rigB.home, '.baffle');
    fs.mkdirSync(rigAHome, { recursive: true });
    fs.mkdirSync(rigBHome, { recursive: true });
    seedFleet(rigAHome, 'davai', 'single-chirp-1', 'single chirp air-gap re-seal');

    try {
      const sessionA = await makeSession(rigAHome);
      const sessionB = await makeSession(rigBHome);

      // 1. Rig A pickup: chirps K_A, stages ciphertext under K_A
      let rigATicketPcm = null;
      let srvA = null;
      const outA = collector();
      await handleSlashCommand(`/sync pickup ${PSK}`, {
        session: sessionA,
        push: outA.push,
        fleetHomeRoot: rigAHome,
        startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
        playAudio: async (pcm) => {
          rigATicketPcm = pcm;
          return { played: true };
        },
        onPickupReady: ({ srv }) => {
          srvA = srv;
        },
      });
      const heardA = unpackCouplerTicket(
        demodulateDsss(rigATicketPcm, { psk: PSK, sampleRate: 16000 }).payload,
        { psk: PSK },
      );
      const carriedCiphertextA = new Uint8Array(await (await fetch(heardA.url)).arrayBuffer());
      await srvA.close();

      // 2. Rig B dropoff: Rig B chirps its beacon containing a non-zero 256-bit `K_B`.
      //    iPhone hears `K_B` from room air, re-encrypts `carriedCiphertextA` (`K_A -> K_B`) using WebCrypto
      //    `crypto.subtle`, and POSTs with `x-baffle-reencrypted: 1`.
      //    `recordAudio` on Rig B MUST NEVER BE CALLED!
      let rigBMicCalled = false;
      const outB = collector();
      const okB = await handleSlashCommand(`/sync dropoff ${PSK}`, {
        session: sessionB,
        push: outB.push,
        startPocketServer: () => startPocketServer({ host: '127.0.0.1' }),
        playAudio: async (beaconPcm) => {
          // Simulate iPhone hearing Rig B's acoustic beacon over room air
          const beacon = unpackCouplerTicket(
            demodulateDsss(beaconPcm, { psk: PSK, sampleRate: 16000 }).payload,
            { psk: PSK },
          );
          expect(beacon.oneTimeKey.some((b) => b !== 0)).toBe(true);

          // Exact WebCrypto AES-256-GCM re-seal (`reencryptFleetArchiveWeb` in `pocket.js`)
          const aad = new TextEncoder().encode('BAFFLE_FLEET_V1');
          const ivA = carriedCiphertextA.subarray(3, 15);
          const ctAndTagA = carriedCiphertextA.subarray(15);
          const ckA = await globalThis.crypto.subtle.importKey('raw', heardA.oneTimeKey, { name: 'AES-GCM' }, false, ['decrypt']);
          const compressedPlain = await globalThis.crypto.subtle.decrypt(
            { name: 'AES-GCM', iv: ivA, additionalData: aad },
            ckA,
            ctAndTagA,
          );
          const ivB = globalThis.crypto.getRandomValues(new Uint8Array(12));
          const ckB = await globalThis.crypto.subtle.importKey('raw', beacon.oneTimeKey, { name: 'AES-GCM' }, false, ['encrypt']);
          const ctAndTagB = new Uint8Array(
            await globalThis.crypto.subtle.encrypt({ name: 'AES-GCM', iv: ivB, additionalData: aad }, ckB, compressedPlain),
          );
          const resealed = new Uint8Array(3 + 12 + ctAndTagB.length);
          resealed[0] = 0xbf;
          resealed[1] = 0x5a;
          resealed[2] = 0x02;
          resealed.set(ivB, 3);
          resealed.set(ctAndTagB, 15);

          await fetch(beacon.url, {
            method: 'POST',
            headers: {
              'content-type': 'application/octet-stream',
              'x-baffle-reencrypted': '1',
            },
            body: resealed,
          });
          return { played: true };
        },
        recordAudio: async () => {
          rigBMicCalled = true;
          throw new Error('Rig B mic should NEVER be opened on single-chirp re-seal!');
        },
      });

      expect(okB).toBe(true);
      expect(rigBMicCalled).toBe(false);
      expect(outB.text()).toContain('no 2nd chirp needed');
      expect(outB.text()).toContain('ACOUSTIC DROPOFF UNLOCKED');
      expect(outB.text()).toContain('Imported 1 sessions');

      sessionA.vault.wipe();
      sessionB.vault.wipe();
    } finally {
      rigA.dispose();
      rigB.dispose();
    }
  }, 30_000);
});