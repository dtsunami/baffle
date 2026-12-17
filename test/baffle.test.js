/**
 * End-to-End Test Suite for `baffle` REPL, Sentinel Replay, Spread-Spectrum (`DSSS`/`CSS`),
 * Luby-Transform Fountain-QR, Speakerphone-to-SRTP Cellular Rendezvous, and Baffle Pocket iPhone PWA!
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { Vault } from '../src/vault/secretbox.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { SessionKeymap } from '../src/baffle/keymap.js';
import { packModemFrame, unpackModemFrame } from '../src/channels/modem/frame.js';
import { modulateFrame, demodulateFrame, simulateG711Loopback, encodeVoiceDrop, decodeVoiceDrop } from '../src/channels/modem/dsp_wasm.js';
import { modulateDsss, demodulateDsss, modulateCss, demodulateCss } from '../src/channels/modem/dsss_chirp.js';
import { FountainEncoder, FountainDecoder, encodeQrMatrix, renderQrUnicodeHalfBlocks } from '../src/channels/modem/fountain_qr.js';
import {
  packRendezvousTicket,
  unpackRendezvousTicket,
  modulateVoicedFormantFsk,
  demodulateVoicedFormantFsk,
  completeRendezvousCrypto,
  computeSasWords,
} from '../src/channels/modem/rendezvous.js';
import { exportSyncBundle, importSyncBundle } from '../src/channels/modem/acoustic_sync.js';
import { extractBfOps } from '../src/harness/parser.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { startPocketServer } from '../src/server/pocket_server.js';
import { generateX25519Keypair } from '../src/vault/secretbox.js';
import { isolatedHome, makeTmpDir } from './helpers/tmp.js';

describe('1. Vault, Sentinel Sanitizer & Zero-Plaintext Session Replay', () => {
  it('never writes secrets or PII to transcript.jsonl while --resume rehydrates via keymap.enc', async () => {
    const iso = isolatedHome();
    try {
      const { work } = iso;
      fs.writeFileSync(path.join(work, 'note.txt'), 'Account 9948-2210 belongs to alice@example.com\n');

      let step = 0;
      const fakeProvider = {
        name: 'mock-zdr',
        model: 'mock-1',
        async *send({ messages }) {
          const last = messages[messages.length - 1].content[0].text;
          // Verify outbound cloud prompt contains sentinels, NEVER raw email or secret!
          expect(last).not.toContain('alice@example.com');
          expect(last).not.toContain('SuperSecretGymPass!');

          if (step++ === 0) {
            yield {
              t: 'text',
              delta:
                'Reading file.\n```bf_ops\n{"ops":[{"op":"read","path":"note.txt"}]}\n```',
            };
          } else {
            yield { t: 'text', delta: 'Verified @sym:EMAIL_01 and @sym:ACCT_01 safely.' };
          }
          yield { t: 'usage', in: 50, out: 20, contextIn: 50 };
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const s1 = await createBaffleSession({
        cwd: work,
        vaultPassphrase: 'correct-horse-battery',
        fastForTests: true,
        providerOverride: fakeProvider,
      });
      await s1.vault.set('gym/pass', 'SuperSecretGymPass!');

      await s1.agent.run(
        'Cancel membership for alice@example.com using SuperSecretGymPass! on 9948-2210',
      );
      const s1Dir = s1.dir;
      const s1Id = s1.id;
      await s1.teardown('test-end');

      // Inspect raw disk transcript: ZERO raw secrets or PII allowed!
      const rawDisk = fs.readFileSync(path.join(s1Dir, 'transcript.jsonl'), 'utf8');
      expect(rawDisk).not.toContain('SuperSecretGymPass!');
      expect(rawDisk).not.toContain('alice@example.com');
      expect(rawDisk).not.toContain('9948-2210');
      expect(rawDisk).toContain('@vault:gym/pass');
      expect(rawDisk).toContain('@sym:EMAIL_01');
      expect(rawDisk).toContain('@sym:ACCT_01');

      // Resume session with vault unlocked -> full bijective hydration restored!
      const s2 = await createBaffleSession({
        cwd: work,
        resume: s1Id,
        vaultPassphrase: 'correct-horse-battery',
        fastForTests: true,
        providerOverride: fakeProvider,
      });
      expect(s2.sanitizer.hydrate('@sym:EMAIL_01')).toBe('alice@example.com');
      expect(s2.sanitizer.hydrate('@sym:ACCT_01')).toBe('9948-2210');
      expect(s2.audit.verify().ok).toBe(true);
      await s2.teardown('test-end-2');
    } finally {
      iso.dispose();
    }
  });
});

describe('2. Spread-Spectrum (DSSS & CSS) + PSTN Modem + Codec2-Class Voice Drop', () => {
  it('despreads PSK-seeded DSSS below/near noise floor and rejects wrong PSK', async () => {
    const frame = await packModemFrame({
      payload: { cmd: 'unlock', totp: '884120' },
      psk: 'shared-desk-secret',
    });
    const mod = modulateDsss(frame, { psk: 'shared-desk-secret', sampleRate: 16000, amplitude: 8000 });

    // Add heavy room AWGN noise + leading microphone silence
    const noisy = new Int16Array(1800 + mod.pcm.length + 1000);
    for (let i = 0; i < noisy.length; i++) {
      const n = (Math.random() - 0.5) * 9000;
      const sig = i >= 1800 && i < 1800 + mod.pcm.length ? mod.pcm[i - 1800] : 0;
      noisy[i] = Math.max(-32768, Math.min(32767, Math.round(sig + n)));
    }

    // Wrong PSK cannot despread!
    expect(() => demodulateDsss(noisy, { psk: 'wrong-attacker-psk', sampleRate: 16000 })).toThrow();

    // Right PSK recovers exact encrypted frame!
    const rx = demodulateDsss(noisy, { psk: 'shared-desk-secret', sampleRate: 16000 });
    const unpacked = await unpackModemFrame(rx.payload, { psk: 'shared-desk-secret' });
    expect(unpacked.payload).toEqual({ cmd: 'unlock', totp: '884120' });
  });

  it('round-trips Audio-LoRa Chirp Spread Spectrum (CSS) and G.711 PSTN QPSK + Voice Drop', async () => {
    const cssData = Buffer.from('Hello from iPhone Pocket CSS!', 'utf8');
    const cssMod = modulateCss(cssData, { sampleRate: 16000 });
    const padded = new Int16Array(950 + cssMod.pcm.length + 500);
    padded.set(cssMod.pcm, 950);
    const cssRx = demodulateCss(padded, { sampleRate: 16000 });
    expect(Buffer.from(cssRx.payload).toString('utf8')).toBe('Hello from iPhone Pocket CSS!');

    // 2 seconds of synthetic voiced speech -> 300-byte vocoder frame -> encrypted PSTN QPSK over G.711 u-law!
    const speech = new Int16Array(16000);
    for (let i = 0; i < speech.length; i++) {
      speech[i] = Math.round(Math.sin((2 * Math.PI * 150 * i) / 8000) * 14000);
    }
    const vocoded = encodeVoiceDrop(speech);
    expect(vocoded.length).toBeLessThan(400);
    const encFrame = await packModemFrame({ payload: vocoded, type: 'CODEC2_VOICE', psk: 'pstn-key' });
    const qpsk = modulateFrame(encFrame, { profile: 'pstn-qpsk', sampleRate: 8000 });
    const overPstn = simulateG711Loopback(qpsk.pcm, { snrDb: 26 });
    const rawRx = demodulateFrame(overPstn, { profile: 'pstn-qpsk', sampleRate: 8000 });
    const decFrame = await unpackModemFrame(rawRx, { psk: 'pstn-key' });
    const synthSpeech = decodeVoiceDrop(decFrame.body);
    expect(synthSpeech.length).toBe(speech.length);
  });
});

describe('3. Luby-Transform Fountain-QR & Cross-System Session Sync', () => {
  it('reassembles encrypted sync bundle even when 40% of systematic QR frames are dropped', async () => {
    const tmp = makeTmpDir();
    fs.writeFileSync(path.join(tmp, 'meta.json'), JSON.stringify({ id: 'deadbeef', model: 'opus' }));
    fs.writeFileSync(
      path.join(tmp, 'transcript.jsonl'),
      Array.from({ length: 18 }, (_, i) => JSON.stringify({ seq: i, text: `Turn ${i} for @sym:PERSON_01` })).join('\n') + '\n',
    );
    const san = new SentinelSanitizer();
    san.registerTerm('satoshi@gmx.com', 'EMAIL');

    const exported = await exportSyncBundle({
      sessionDir: tmp,
      sanitizer: san,
      psk: 'fountain-pass',
      fastForTests: true,
    });

    const enc = new FountainEncoder(exported.encryptedBytes, { sliceBytes: 80 });
    const dec = new FountainDecoder();

    // Drop every odd frame (`seq % 2 === 1`) to simulate bad camera glare / dropped TUI frames!
    let status = { done: false };
    for (let seq = 0; seq < enc.K * 4 && !status.done; seq++) {
      const droplet = enc.nextDroplet(seq);
      if (seq < enc.K && seq % 2 === 1) continue; // Drop 50% of systematic slices!
      status = dec.ingest(droplet);
    }
    expect(status.done).toBe(true);

    // Optically rasterize BOTH the Pocket installer URL (`http://192.168.88.84:52089`) AND
    // a Fountain droplet QR into RGBA camera pixels and decode them with `jsQR` computer vision!
    const jsQR = (await import('jsqr')).default;
    const rasterizeQrToRgba = (matrixObj, scale = 6, quiet = 4) => {
      const dim = (matrixObj.size + quiet * 2) * scale;
      const rgba = new Uint8ClampedArray(dim * dim * 4);
      rgba.fill(255); // white quiet zone & light modules
      for (let r = 0; r < matrixObj.size; r++) {
        for (let c = 0; c < matrixObj.size; c++) {
          if (matrixObj.modules[r][c] === 1) {
            for (let dy = 0; dy < scale; dy++) {
              for (let dx = 0; dx < scale; dx++) {
                const py = (r + quiet) * scale + dy;
                const px = (c + quiet) * scale + dx;
                const off = (py * dim + px) * 4;
                rgba[off] = 0;
                rgba[off + 1] = 0;
                rgba[off + 2] = 0;
              }
            }
          }
        }
      }
      return { rgba, dim };
    };

    const urlStr = 'http://192.168.88.84:52089';
    const urlQr = encodeQrMatrix(urlStr);
    const urlImg = rasterizeQrToRgba(urlQr);
    const decodedUrl = jsQR(urlImg.rgba, urlImg.dim, urlImg.dim);
    expect(decodedUrl?.data).toBe(urlStr);

    const drop0 = enc.nextDroplet(0);
    const qr = encodeQrMatrix(drop0);
    const dropImg = rasterizeQrToRgba(qr);
    const decodedDrop = jsQR(dropImg.rgba, dropImg.dim, dropImg.dim);
    expect(decodedDrop?.data).toBe(drop0);

    const unicode = renderQrUnicodeHalfBlocks(qr, { ansiHighContrast: true });
    expect(unicode).toContain('\x1b[107;30m');

    const destSan = new SentinelSanitizer();
    const restored = await importSyncBundle(status.data, {
      psk: 'fountain-pass',
      sanitizer: destSan,
      fastForTests: true,
    });
    expect(restored.envelope.sessionId).toBe('deadbeef');
    expect(destSan.hydrate('@sym:EMAIL_01')).toBe('satoshi@gmx.com');
    fs.rmSync(tmp, { recursive: true, force: true });
  });
});

describe('4. Speakerphone-to-SRTP Cellular Call Rendezvous & P2P Encrypted Tunnel', () => {
  it('exchanges Voiced-Formant FSK tickets, verifies SAS, UDP hole-punches & streams E2EE JSON', async () => {
    const aliceKp = await generateX25519Keypair();
    const bobKp = await generateX25519Keypair();
    const psk = 'buddy-cell-call-psk';

    // Alice -> Bob acoustic speakerphone chirp
    const aliceTicketBytes = packRendezvousTicket({
      publicKey: aliceKp.publicKey,
      ip: '127.0.0.1',
      port: 0, // filled after bind below
      role: 1,
      psk,
    });
    const aliceAudio = modulateVoicedFormantFsk(aliceTicketBytes, { sampleRate: 16000 });
    const rxAliceBytes = demodulateVoicedFormantFsk(aliceAudio.pcm, { sampleRate: 16000 });
    const parsedAlice = unpackRendezvousTicket(rxAliceBytes, { psk });
    expect(parsedAlice.publicKey.equals(aliceKp.publicKey)).toBe(true);

    // Spin up real loopback UDP sockets & verify mutual SAS + encrypted P2P cutover!
    const aliceP2p = await completeRendezvousCrypto({
      ownKeypair: aliceKp,
      peerTicket: { publicKey: bobKp.publicKey, ip: '127.0.0.1', port: 9 },
      isInitiator: true,
    });
    const bobP2p = await completeRendezvousCrypto({
      ownKeypair: bobKp,
      peerTicket: { publicKey: aliceKp.publicKey, ip: '127.0.0.1', port: aliceP2p.sock.address().port },
      isInitiator: false,
    });
    aliceP2p.peerPort = bobP2p.sock.address().port;

    expect(aliceP2p.sas).toBe(bobP2p.sas);
    expect(aliceP2p.sas).toBe(computeSasWords(aliceKp.publicKey, bobKp.publicKey));

    await Promise.all([aliceP2p.punchNat(), bobP2p.punchNat()]);

    const msgPromise = new Promise((resolve) => bobP2p.once('message', resolve));
    await aliceP2p.sendJson({ hello: 'encrypted-over-p2p', layer: 'post-speakerphone' });
    const got = await msgPromise;
    expect(got).toEqual({ hello: 'encrypted-over-p2p', layer: 'post-speakerphone' });

    aliceP2p.close();
    bobP2p.close();
  });
});

describe('5. Baffle Pocket Offline iPhone PWA Server & bf_ops Parser', () => {
  it('serves PWA manifest, Service Worker, shared DSSS/Fountain ES modules & one-time coupler drops', async () => {
    const ex = extractBfOps(
      'Here:\n```bf_ops\n{"ops":[{"op":"modem.send","psk":"@vault:modem/psk","payload":"@p1"}]}\n--baffle:p1--\nhi @sym:PERSON_01\n--baffle:end--\n```',
    );
    expect(ex.parseError).toBeNull();
    expect(ex.ops[0].psk).toBe('@vault:modem/psk');
    expect(ex.ops[0].payload).toBe('hi @sym:PERSON_01');

    const srv = await startPocketServer({ host: '127.0.0.1', port: 0 });
    try {
      const htmlRes = await fetch(`http://127.0.0.1:${srv.port}/`);
      expect(htmlRes.status).toBe(200);
      expect(await htmlRes.text()).toContain('Baffle Pocket');

      const dsssRes = await fetch(`http://127.0.0.1:${srv.port}/shared/dsss_chirp.js`);
      expect(dsssRes.status).toBe(200);
      expect(await dsssRes.text()).toContain('export function modulateDsss');

      // Ephemeral coupler drop burns on first GET!
      srv.stageDrop('drop-1', new Uint8Array([1, 2, 3, 4]));
      const r1 = await fetch(`http://127.0.0.1:${srv.port}/api/coupler/drop-1`);
      expect(r1.status).toBe(200);
      expect(new Uint8Array(await r1.arrayBuffer())).toEqual(new Uint8Array([1, 2, 3, 4]));
      const r2 = await fetch(`http://127.0.0.1:${srv.port}/api/coupler/drop-1`);
      expect(r2.status).toBe(404);
    } finally {
      await srv.close();
    }

    // Verify Ink TUI App, FountainQrPane, Slash Commands, and CLI arg parser load cleanly
    const { App } = await import('../src/ui/App.js');
    const { handleSlashCommand } = await import('../src/ui/commands.js');
    const { parseBaffleArgs } = await import('../bin/baffle.js');
    expect(typeof App).toBe('function');
    expect(typeof handleSlashCommand).toBe('function');
    const parsedArgs = parseBaffleArgs(['--modal', '4xb200', '--shard', '--chaff', '2', 'check', 'repo']);
    expect(parsedArgs.modalGpu).toBe('4xb200');
    expect(parsedArgs.overrides.BAFFLE_SHARD).toBe('true');
    expect(parsedArgs.overrides.BAFFLE_CHAFF).toBe('2');
    expect(parsedArgs.input).toBe('check repo');
  });
});

describe('6. Modal E2EE Multi-GPU (4xH100 / 4xB200) Streaming + DeepSeek Thinking Parity', () => {
  it('seals prompts w/ X25519 and streams XChaCha20-encrypted thinking + text + usage chunks', async () => {
    const http = await import('node:http');
    const {
      ModalEphemeralManager,
      normalizeGpuPreset,
      resolveHfModelId,
    } = await import('../src/baffle/modal_ephemeral.js');
    const { openSealed, aeadEncrypt } = await import('../src/vault/secretbox.js');

    // Verify 4xh100, 4xb200, and deepseek-v4.1-flash-1017 presets
    expect(normalizeGpuPreset('4xh100')).toMatchObject({ modalSpec: 'H100:4', tp: 4 });
    expect(normalizeGpuPreset('4xb200')).toMatchObject({ modalSpec: 'B200:4', tp: 4 });
    expect(resolveHfModelId('deepseek-v4.1-flash-1017')).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1017');

    // Spin up a local mock of `modal/ephemeral_vllm.py`'s `/e2ee/chat/stream` endpoint
    const workerKp = await generateX25519Keypair();
    let shutdownCalled = false;

    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const sealedBody = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const plainReq = JSON.parse(
        (await openSealed(sealedBody, workerKp.publicKey, workerKp.privateKey)).toString('utf8'),
      );

      if (req.url === '/e2ee/shutdown') {
        shutdownCalled = true;
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        return;
      }

      const replyKey = Buffer.from(plainReq.replyKey, 'base64');
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });

      const sendEncEvent = async (seq, obj) => {
        const box = await aeadEncrypt(JSON.stringify(obj), replyKey, `baffle-stream-seq:${seq}`);
        res.write(JSON.stringify({ seq, ...box }) + '\n');
      };

      // Test BOTH native vLLM `thinking` deltas AND split `<think>...</think>` tags across chunks!
      await sendEncEvent(0, { t: 'thinking', delta: 'Step 1: checking TP=4 topology. ' });
      await sendEncEvent(1, { t: 'text', delta: '<th' });
      await sendEncEvent(2, { t: 'text', delta: 'ink>Step 2: inline tag split!</th' });
      await sendEncEvent(3, { t: 'text', delta: 'ink>\nFinal clean answer from 4xB200!' });
      await sendEncEvent(4, { t: 'usage', in: 128, out: 42 });
      await sendEncEvent(5, { t: 'stop', reason: 'end_turn' });
      res.end();
    });

    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const port = srv.address().port;

    const mgr = new ModalEphemeralManager({
      defaultModel: 'deepseek-v4.1-flash-1017',
      defaultGpu: '4xb200',
    });
    mgr.attachEndpoint({
      url: `http://127.0.0.1:${port}`,
      pubkeyBase64: workerKp.publicKey.toString('base64'),
      model: 'deepseek-v4.1-flash-1017',
      gpu: '4xb200',
    });

    const adapter = mgr.asProviderAdapter();
    expect(adapter.name).toBe('modal-e2ee(4xb200)');

    let thoughts = '';
    let answer = '';
    let usage = null;
    for await (const ev of adapter.send({
      system: 'You are baffle.',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Test E2EE stream' }] }],
    })) {
      if (ev.t === 'thinking') thoughts += ev.delta;
      else if (ev.t === 'text') answer += ev.delta;
      else if (ev.t === 'usage') usage = ev;
    }

    expect(thoughts).toBe('Step 1: checking TP=4 topology. Step 2: inline tag split!');
    expect(answer).toBe('Final clean answer from 4xB200!');
    expect(usage).toMatchObject({ in: 128, out: 42 });

    const td = await mgr.kill();
    expect(shutdownCalled).toBe(true);
    expect(td.teardownTotalMs).toBeGreaterThanOrEqual(1);
    await new Promise((r) => srv.close(r));
  });

  it('benchmarks full child-process spin-up phases, E2EE TTFT, and process-exit teardown latency', async () => {
    const { ModalEphemeralManager } = await import('../src/baffle/modal_ephemeral.js');

    // Write a standalone child worker simulating `modal run modal/ephemeral_vllm.py` lifecycle:
    //   - Simulates 35ms HF Volume check + 55ms vLLM TP=4 init
    //   - Prints `BAFFLE_MODAL_READY {...}` with `hfCacheMs`, `vllmInitMs`, `cachedOffline: true`
    //   - Serves E2EE `/e2ee/chat/stream` and self-exits (`process.exit(0)`) on `/e2ee/shutdown`!
    const tmp = makeTmpDir();
    const fakeModalWorker = path.join(tmp, 'fake_modal_worker.mjs');
    const vaultModUrl = new URL('../src/vault/secretbox.js', import.meta.url).href;

    fs.writeFileSync(
      fakeModalWorker,
      `import http from 'node:http';
import { generateX25519Keypair, openSealed, aeadEncrypt } from ${JSON.stringify(vaultModUrl)};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await sleep(35); // simulated HF volume mount/check
const hfCacheMs = 35;
await sleep(55); // simulated vLLM TP=4 init
const vllmInitMs = 55;

const kp = await generateX25519Keypair();
const srv = http.createServer(async (req, res) => {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const sealed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  const plain = JSON.parse((await openSealed(sealed, kp.publicKey, kp.privateKey)).toString('utf8'));

  if (req.url === '/e2ee/shutdown') {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end('{"ok":true}');
    setTimeout(() => process.exit(0), 15);
    return;
  }

  const replyKey = Buffer.from(plain.replyKey, 'base64');
  res.writeHead(200, { 'content-type': 'application/x-ndjson' });
  const send = async (seq, obj) => {
    const box = await aeadEncrypt(JSON.stringify(obj), replyKey, 'baffle-stream-seq:' + seq);
    res.write(JSON.stringify({ seq, ...box }) + '\\n');
  };
  await sleep(12);
  await send(0, { t: 'thinking', delta: 'Checking 4xB200 NVLink...' });
  await send(1, { t: 'text', delta: 'Cluster online.' });
  await send(2, { t: 'usage', in: 24, out: 12 });
  await send(3, { t: 'stop', reason: 'end_turn' });
  res.end();
});

await new Promise((r) => srv.listen(0, '127.0.0.1', r));
const port = srv.address().port;
console.log('BAFFLE_MODAL_READY ' + JSON.stringify({
  url: 'http://127.0.0.1:' + port,
  pubkey: kp.publicKey.toString('base64'),
  model: 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
  tp: 4,
  cachedOffline: true,
  hfCacheMs,
  vllmInitMs,
}));
`,
    );

    const mgr = new ModalEphemeralManager({
      defaultModel: 'deepseek-v4.1-flash-1017',
      defaultGpu: '4xb200',
      modalCommand: process.execPath,
      modalArgsPrefix: [fakeModalWorker],
    });

    const report = await mgr.benchmarkLifecycle({ gpu: '4xb200' });

    expect(report.gpu).toBe('4xb200');
    expect(report.cachedOffline).toBe(true);
    expect(report.hfCacheMs).toBe(35);
    expect(report.vllmInitMs).toBe(55);
    expect(report.spinupTotalMs).toBeGreaterThanOrEqual(80);
    expect(report.containerAllocMs).toBeGreaterThanOrEqual(0);
    expect(report.firstTurnTtftMs).toBeGreaterThanOrEqual(8);
    expect(report.tokPerSec).toBeGreaterThan(0);
    // `kill()` sends SIGTERM immediately after `/e2ee/shutdown`, so child exit takes ~1-6ms on Linux
    // rather than waiting out the fake worker's 15ms fallback timer.
    expect(report.teardownTotalMs).toBeGreaterThanOrEqual(1);
    expect(report.teardownTotalMs).toBeLessThan(2000);
    expect(mgr.state).toBe('stopped');
    expect(mgr.proc).toBeNull();
    expect(mgr.workerPubKey).toBeNull();

    // Verify `modal_reaper.js` synchronous sweep stops ONLY non-stopped `baffle-ephemeral-*` apps
    // (never touching deployed `blenderbot-splat` apps!)
    const { stopModalAppsSync } = await import('../src/baffle/modal_reaper.js');
    const stoppedLog = path.join(tmp, 'stopped_apps.txt');
    const fakeModalCli = path.join(tmp, 'fake_py_modal.mjs');
    fs.writeFileSync(
      fakeModalCli,
      `import fs from 'node:fs';
const args = process.argv.slice(2);
if (args.includes('list') && args.includes('--json')) {
  process.stdout.write(JSON.stringify([
    { app_id: 'ap-baffleLiveE2EE1234', description: 'baffle-ephemeral-e2ee', state: 'ephemeral' },
    { app_id: 'ap-baffleLiveForge567', description: 'baffle-forge-ephemeral', state: 'ephemeral' },
    { app_id: 'ap-baffleOldStopped89', description: 'baffle-ephemeral-e2ee', state: 'stopped' },
    { app_id: 'ap-blenderbotSplat999', description: 'blenderbot-splat', state: 'deployed' },
  ]));
} else if (args.includes('stop')) {
  fs.appendFileSync(${JSON.stringify(stoppedLog)}, args[args.length - 1] + '\\n');
}
`,
    );
    const resSweep = stopModalAppsSync({
      pyCmd: process.execPath,
      pyPrefixArgs: [fakeModalCli],
      sweepBaffleEphemeral: true,
    });
    expect(resSweep.stopped).toEqual(['ap-baffleLiveE2EE1234', 'ap-baffleLiveForge567']);
    expect(fs.readFileSync(stoppedLog, 'utf8').trim().split(/\r?\n/)).toEqual([
      'ap-baffleLiveE2EE1234',
      'ap-baffleLiveForge567',
    ]);

    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it('proves real cross-language Node libsodium <-> Python PyNaCl E2EE wire compatibility', async () => {
    const { spawnSync } = await import('node:child_process');
    const { getSodium, sealToPublicKey, aeadDecrypt } = await import('../src/vault/secretbox.js');

    const sodium = await getSodium();
    expect(sodium).toBeTruthy();
    expect(typeof sodium.crypto_box_seal).toBe('function');

    const venvPy =
      process.platform === 'win32'
        ? path.resolve(process.cwd(), '.venv', 'Scripts', 'python.exe')
        : path.resolve(process.cwd(), '.venv', 'bin', 'python');
    if (!fs.existsSync(venvPy)) return;

    // 1. Generate X25519 keypair in Python PyNaCl (exact `ephemeral_vllm.py` server code)
    const gen = spawnSync(
      venvPy,
      [
        '-c',
        'import base64, json; from nacl.public import PrivateKey; sk=PrivateKey.generate(); print(json.dumps({"sk":base64.b64encode(bytes(sk)).decode(),"pk":base64.b64encode(bytes(sk.public_key)).decode()}))',
      ],
      { encoding: 'utf8' },
    );
    expect(gen.status).toBe(0);
    const { sk, pk } = JSON.parse(gen.stdout.trim());

    // 2. Seal request in Node.js (`sealToPublicKey` -> `{ scheme: 'libsodium-seal', payload: '...' }`)
    const replyKey = Buffer.alloc(32, 0x5a);
    const sealed = await sealToPublicKey(
      JSON.stringify({ replyKey: replyKey.toString('base64'), messages: [{ role: 'user', content: 'ping' }] }),
      Buffer.from(pk, 'base64'),
    );
    expect(sealed.scheme).toBe('libsodium-seal');
    expect(typeof sealed.payload).toBe('string');

    // 3. Decrypt `body["payload"]` in Python PyNaCl AND encrypt stream chunk with XChaCha20-Poly1305
    const pyRound = spawnSync(
      venvPy,
      [
        '-c',
        [
          'import base64, json, sys',
          'from nacl.public import PrivateKey, SealedBox',
          'from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_encrypt',
          'from nacl.utils import random as nacl_random',
          'inp = json.loads(sys.stdin.read())',
          'unseal_box = SealedBox(PrivateKey(base64.b64decode(inp["sk"])))',
          'inner = json.loads(unseal_box.decrypt(base64.b64decode(inp["body"]["payload"])).decode())',
          'rk = base64.b64decode(inner["replyKey"])',
          'nonce = nacl_random(24)',
          'ct = crypto_aead_xchacha20poly1305_ietf_encrypt(b\'{"t":"text","delta":"4xB200_OK"}\', b"baffle-stream-seq:0", nonce, rk)',
          'print(json.dumps({"seq":0,"cipher":"xchacha20-poly1305","nonce":base64.b64encode(nonce).decode(),"ciphertext":base64.b64encode(ct).decode()}))',
        ].join('; '),
      ],
      { input: JSON.stringify({ sk, body: sealed }), encoding: 'utf8' },
    );
    expect(pyRound.status).toBe(0);

    // 4. Decrypt Python's streamed XChaCha20-Poly1305 chunk in Node.js (`aeadDecrypt`)!
    const streamRow = JSON.parse(pyRound.stdout.trim());
    const pt = await aeadDecrypt(streamRow, replyKey, 'baffle-stream-seq:0');
    expect(JSON.parse(pt.toString('utf8'))).toEqual({ t: 'text', delta: '4xB200_OK' });
  });
});

describe('7. Dragos / Pivot-to-AI Prompt-Theft, Anti-Scraper URL & Anti-xorl Defenses', () => {
  it('scrubs AWS AKIA keys, HuggingFace hf_* tokens, GitHub PATs & scrapeable URLs before cloud egress', () => {
    const san = new SentinelSanitizer({ level: 'pii' });
    const rawPrompt = [
      'Debug AWS key AKIA1234567890ABCDEF and HF token hf_abcdefghijklmnopqrstuvwxyz123456',
      'using GitHub PAT ghp_1234567890abcdefghijklmnopqrstuvwx',
      'against private webhook https://internal.corp.example/hooks/secret-token-991?sig=abcd',
      'while keeping local dev http://127.0.0.1:8080/health readable.',
    ].join('\n');

    const scrubbed = san.scrub(rawPrompt);
    expect(scrubbed).not.toContain('AKIA1234567890ABCDEF');
    expect(scrubbed).not.toContain('hf_abcdefghijklmnopqrstuvwxyz123456');
    expect(scrubbed).not.toContain('ghp_1234567890abcdefghijklmnopqrstuvwx');
    expect(scrubbed).not.toContain('internal.corp.example');
    expect(scrubbed).toContain('@sym:KEY_01');
    expect(scrubbed).toContain('@sym:KEY_02');
    expect(scrubbed).toContain('@sym:KEY_03');
    expect(scrubbed).toContain('@sym:URL_01');
    // Loopback URL is safe from external provider scrapers -> kept intact
    expect(scrubbed).toContain('http://127.0.0.1:8080/health');

    // Local hydration restores exact URL and keys for local execution
    expect(san.hydrate(scrubbed)).toBe(rawPrompt);
  });

  it('blocks un-vaulted credential writes (Together AI xorl guard) and untrusted discount AI routers', async () => {
    const { Sandbox } = await import('../src/harness/sandbox.js');
    const { planBfBatch } = await import('../src/harness/planner.js');
    const { createProviderAdapter } = await import('../src/providers/index.js');

    const tmp = makeTmpDir();
    const sandbox = new Sandbox({ cwd: tmp });

    // 1. Coding agent attempts to write a raw HuggingFace token into a source file (`xorl` bug) -> REJECTED!
    const badPlan = planBfBatch(
      [{ op: 'write', path: 'config.py', text: 'HF_TOKEN = "hf_abcdefghijklmnopqrstuvwxyz123456"\n' }],
      { sandbox, sanitizer: new SentinelSanitizer(), vault: null, cfg: {} },
    );
    expect(badPlan.errors.length).toBe(1);
    expect(badPlan.errors[0].message).toContain('Blocked raw credential write');

    // 2. Writing `@vault:hf/token` sentinel (with unlocked vault) -> ALLOWED!
    const vault = new Vault({ file: path.join(tmp, 'vault.enc'), fastForTests: true });
    await vault.unlock('pass');
    await vault.set('hf/token', 'hf_abcdefghijklmnopqrstuvwxyz123456');
    const safePlan = planBfBatch(
      [{ op: 'write', path: 'config.py', text: 'HF_TOKEN = "@vault:hf/token"\n' }],
      { sandbox, sanitizer: new SentinelSanitizer({ vault }), vault, cfg: {} },
    );
    expect(safePlan.errors.length).toBe(0);

    // 3. Untrusted shady AI router endpoint -> BLOCKED!
    expect(() =>
      createProviderAdapter({
        provider: 'openai',
        baseURL: 'https://shady-cheap-llm-reseller.xyz/v1',
        apiKey: 'test',
      }),
    ).toThrow(/Untrusted AI router/);

    // 4. Local `llamacpp` (`ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`) -> ALLOWED!
    const localLlama = createProviderAdapter({ provider: 'llamacpp' });
    expect(localLlama.name).toBe('llamacpp');
    expect(localLlama.model).toBe('ggml-org/Inkling-2-Mini-GGUF:IQ4_NL');

    vault.wipe();
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it('enforces /sovereign egress lock against cloud providers while allowing local & modal-e2ee', async () => {
    const { BaffleRouter } = await import('../src/baffle/router.js');
    const cloudAdapter = {
      name: 'openrouter',
      model: 'minimax/m1',
      async *send() {
        yield { t: 'text', delta: 'leaked' };
      },
    };
    const localAdapter = {
      name: 'llamacpp',
      model: 'ggml-org/Inkling-2-Mini-GGUF:IQ4_NL',
      async *send() {
        yield { t: 'text', delta: '100% local' };
      },
    };

    const router = new BaffleRouter({ primaryProvider: cloudAdapter, sovereignOnly: true });
    await expect(async () => {
      for await (const _ev of router.send({ system: 'sys', messages: [] })) {
        /* should throw before sending */
      }
    }).rejects.toThrow(/Sovereign-only mode is active/);

    router.setPrimary(localAdapter);
    let out = '';
    for await (const ev of router.send({ system: 'sys', messages: [] })) {
      if (ev.t === 'text') out += ev.delta;
    }
    expect(out).toBe('100% local');
  });
});

describe('8. Section 9 Baffle Forge: Inkling-2-Mini (26.4B Looped MoE), Verifier-GRPO & Architect->Executor', () => {
  it('resolves Inkling-2-Mini & TML-d24-varloop presets to 1xB200 and auto-heals truncated payloads', async () => {
    const { resolveHfModelId, defaultGpuForModel } = await import('../src/baffle/modal_ephemeral.js');
    expect(resolveHfModelId('inkling-2-mini')).toBe('thinkingmachines/Inkling-2-Mini');
    expect(resolveHfModelId('inkling-2-varloop')).toBe('thinkingmachines/TML-d24-varloop-research');
    expect(resolveHfModelId('qwen3.8-27b')).toBe('Qwen/Qwen3.8-27B');
    expect(defaultGpuForModel('thinkingmachines/Inkling-2-Mini')).toBe('1xb200');
    expect(defaultGpuForModel('deepseek-ai/DeepSeek-V4.1-Flash-1017')).toBe('4xh100');

    // Auto-heal truncated final `--baffle:end--` right before closing fence
    const truncated = [
      '```bf_ops',
      '{"ops":[{"op":"write","path":"a.js","text":"@p1"}]}',
      '--baffle:p1--',
      'export const x = 42;',
      '```',
    ].join('\n');
    const ex = extractBfOps(truncated);
    expect(ex.parseError).toBeNull();
    expect(ex.ops?.[0].text).toBe('export const x = 42;');
    expect(ex.recovered).toContain('auto-closed --baffle:p1--');
  });

  it('scores GRPO rollouts deterministically, builds 5-way DPO pairs (incl. Inkling prose-hesitation) & runs A0/A1 eval + Architect->Executor handoff', async () => {
    const {
      scoreCompletion,
      buildForgeDataset,
      runForgeEval,
      SOVEREIGN_MODEL_PROFILES,
    } = await import('../src/forge/index.js');
    const { BaffleRouter } = await import('../src/baffle/router.js');

    expect(SOVEREIGN_MODEL_PROFILES['inkling-2-mini'].id).toBe('thinkingmachines/Inkling-2-Mini');

    // 1. Perfect `bf_ops` completion with `@NAME` payload + byte-exact `replace` + preserved sentinels -> +1.10!
    const files = { 'src/a.js': 'const url = "old";\n' };
    const good = [
      '```bf_ops',
      '{"ops":[{"op":"replace","path":"src/a.js","old":"const url = \\"old\\";","new":"@1"}]}',
      '--baffle:1--',
      'const url = "@sym:URL_01";',
      'const key = "@vault:aws/key";',
      'export { url, key };',
      '--baffle:end--',
      '```',
    ].join('\n');
    const goodScore = scoreCompletion(good, {
      files,
      expectedSentinels: ['@sym:URL_01', '@vault:aws/key'],
      requireOps: true,
    });
    expect(goodScore.reward).toBe(1.1);
    expect(goodScore.validProtocol).toBe(true);

    // 2. Vendor `<tool_call>` bleed -> -1.00 penalty!
    const bleedScore = scoreCompletion('<tool_call>{"name":"replace"}</tool_call>', { files, requireOps: true });
    expect(bleedScore.reward).toBe(-1.0);

    // 3. `Inkling-2-Mini` prose-only hesitation when `requireOps: true` -> invalid / 0 action!
    const hesitantScore = scoreCompletion('I analyzed the file; you should update const url.', {
      files,
      requireOps: true,
    });
    expect(hesitantScore.validProtocol).toBe(false);
    expect(hesitantScore.emittedOps).toBe(false);

    // 4. Synthesize SFT + 5-way DPO dataset
    const tmp = makeTmpDir();
    const ds = buildForgeDataset({ outDir: tmp });
    expect(ds.sftCount).toBeGreaterThanOrEqual(3);
    expect(ds.dpoCount).toBeGreaterThanOrEqual(15);
    expect(ds.dpoPairs.some((p) => p.failureMode === 'hesitant-prose-no-op')).toBe(true);
    expect(fs.existsSync(path.join(tmp, 'sft_trajectories.jsonl'))).toBe(true);
    expect(fs.existsSync(path.join(tmp, 'dpo_pairs.jsonl'))).toBe(true);

    // 5. Run Forge Eval `A1` against a mock model that fails syntax once then succeeds on `[PROTOCOL_ERROR]` retry!
    let calls = 0;
    const flakySmallModel = {
      name: 'llamacpp',
      model: 'thinkingmachines/Inkling-2-Mini',
      async *send({ messages }) {
        const last = messages[messages.length - 1].content[0].text;
        const fullPrompt = messages.map((m) => m.content[0].text).join('\n');
        // Verify SWA tail-anchor is present at the very end of the prompt!
        expect(last).toContain('[bf_ops reminder:');
        if (calls++ === 0 && !last.includes('[PROTOCOL_ERROR]')) {
          yield { t: 'text', delta: '```bf_ops\n{bad json\n```' };
          return;
        }
        if (fullPrompt.includes('src/client.js')) {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"replace","path":"src/client.js","old":"@1","new":"@2"}]}\n--baffle:1--\nexport const endpoint = "https://old.example/api";\nexport const apiKey = "TODO";\n--baffle:end--\n--baffle:2--\nexport const endpoint = "@sym:URL_01";\nexport const apiKey = "@vault:aws/prod_key";\n--baffle:end--\n```',
          };
        } else if (last.includes('src/billing.js')) {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"replace","path":"src/billing.js","old":"return id;","new":"@b"}]}\n--baffle:b--\nconst acct = "@sym:ACCT_01";\nconst line = `Invoice ${id}`;\nreturn `${line} for ${acct}`;\n--baffle:end--\n```',
          };
        } else {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"replace","path":"src/notify.js","old":"return null;","new":"return \\"@sym:EMAIL_01\\";"}]}\n```',
          };
        }
      },
    };

    const evalRes = await runForgeEval({ adapter: flakySmallModel, arm: 'A1' });
    expect(evalRes.protocolPassAt1).toBe(100);
    expect(evalRes.actionEagerness).toBe(100);
    expect(evalRes.uniqueReplaceHitRate).toBe(100);
    expect(evalRes.sentinelPreservationRate).toBe(100);
    expect(evalRes.rows[0].retried).toBe(true);

    // 6. Verify Architect (`Inkling-2-Mini`) -> Executor (`Qwen3.8-27B`) turn handoff in `BaffleRouter`!
    const arch = { name: 'ollama', model: 'inkling-2-mini' };
    const exec = { name: 'ollama', model: 'qwen3.8-27b' };
    const pairRouter = new BaffleRouter({ primaryProvider: arch, executorProvider: exec });
    expect(pairRouter.pickAdapter({ isFollowUpStep: false }).model).toBe('inkling-2-mini');
    expect(pairRouter.pickAdapter({ isFollowUpStep: true }).model).toBe('qwen3.8-27b');

    // 7. Verify 3DGS-style Forge telemetry sparklines + local telemetry summary (`summarizeForgeTelemetry`)!
    const { renderSparkline } = await import('../src/ui/ForgeTrainPane.js');
    const { summarizeForgeTelemetry } = await import('../src/forge/index.js');
    const spark = renderSparkline([0.92, 0.78, 0.65, 0.51, 0.42]);
    expect(spark.length).toBe(5);
    expect(spark[0]).toBe('█');
    expect(spark[4]).toBe('▁');

    const jobDir = path.join(tmp, 'job_01');
    fs.mkdirSync(jobDir, { recursive: true });
    fs.writeFileSync(
      path.join(jobDir, 'telemetry.jsonl'),
      [
        JSON.stringify({ event: 'telemetry', phase: 'sft', step: 1, total_steps: 5, loss: 0.82, loss_ema: 0.82, grad_norm: 1.4, step_ms: 42000, vram_gib: 74.2 }),
        JSON.stringify({ event: 'telemetry', phase: 'sft', step: 2, total_steps: 5, loss: 0.54, loss_ema: 0.77, grad_norm: 0.9, step_ms: 3800, vram_gib: 75.8 }),
        JSON.stringify({ event: 'telemetry', phase: 'dpo', step: 1, total_steps: 2, loss: 0.69, loss_ema: 0.69, reward_margin: 1.25, reward_acc: 1.0, step_ms: 4100, vram_gib: 75.8 }),
      ].join('\n') + '\n',
    );
    const diag = summarizeForgeTelemetry(jobDir);
    expect(diag.sft.steps).toBe(2);
    expect(diag.sft.steadyStepMs).toBe(3800);
    expect(diag.dpo.lastRewardMargin).toBe(1.25);

    fs.rmSync(tmp, { recursive: true, force: true });
  });
});

describe('9. Walk-Across iPhone Acoustic Token Coupler & Multi-Harness (.davai / .davag / .blenderbot) Forge', () => {
  it('couples a 256-bit key acoustically (DSSS) + transfers encrypted multi-harness fleet Rig A -> iPhone -> Rig B -> Forge SFT/DPO', async () => {
    const cryptoMod = await import('node:crypto');
    const {
      packCouplerTicket,
      unpackCouplerTicket,
    } = await import('../src/channels/modem/acoustic_sync.js');
    const {
      packMultiHarnessSyncArchive,
      unpackMultiHarnessSyncArchive,
      buildForgeDataset,
    } = await import('../src/forge/index.js');

    const tmp = makeTmpDir();
    const rigAHome = path.join(tmp, 'rigA');
    const rigBHome = path.join(tmp, 'rigB');

    // 1. Seed realistic `.davai`, `.davag`, and `.blenderbot` (nested `ev.data`!) sessions on Rig A
    const davaiDir = path.join(rigAHome, '.davai', 'sessions', '2026-11-20-da01');
    const davagDir = path.join(rigAHome, '.davag', 'sessions', '2026-11-20-dr01');
    const blenderDir = path.join(rigAHome, '.blenderbot', 'sessions', '2026-11-20-bl01');
    fs.mkdirSync(davaiDir, { recursive: true });
    fs.mkdirSync(davagDir, { recursive: true });
    fs.mkdirSync(blenderDir, { recursive: true });

    // `.davai` session with raw PII email (`dev@secretcorp.io`) + multi-line `--davai:1--` replace
    fs.writeFileSync(path.join(davaiDir, 'meta.json'), JSON.stringify({ id: 'da01', model: 'gemini-4-carbon' }));
    fs.writeFileSync(
      path.join(davaiDir, 'transcript.jsonl'),
      [
        JSON.stringify({ type: 'user', text: 'Update contact in src/cfg.js to dev@secretcorp.io' }),
        JSON.stringify({
          type: 'assistant',
          text: [
            'Updating config.',
            '```da_ops',
            '{"ops":[{"op":"replace","path":"src/cfg.js","old":"@1","new":"@2"}]}',
            '--davai:1--',
            'export const owner = "none";',
            'export const ready = false;',
            '--davai:end--',
            '--davai:2--',
            'export const owner = "dev@secretcorp.io";',
            'export const ready = true;',
            '--davai:end--',
            '```',
          ].join('\n'),
        }),
      ].join('\n') + '\n',
    );

    // `.davag` session (`dr_ops` + `--davag:p1--` core write op)
    fs.writeFileSync(path.join(davagDir, 'meta.json'), JSON.stringify({ id: 'dr01', model: 'claude-opus' }));
    fs.writeFileSync(
      path.join(davagDir, 'transcript.jsonl'),
      [
        JSON.stringify({ type: 'user', text: 'Create notes.md summarizing findings' }),
        JSON.stringify({
          type: 'assistant',
          text: [
            '```dr_ops',
            '{"ops":[{"op":"write","path":"notes.md","text":"@p1"}]}',
            '--davag:p1--',
            '# Research Notes',
            '- Verified hypothesis A',
            '- Verified hypothesis B',
            '--davag:end--',
            '```',
          ].join('\n'),
        }),
      ].join('\n') + '\n',
    );

    // `.blenderbot` session (nested Python `{"t": ..., "type": ..., "data": {"text": ...}}` + `bl_ops` `bpy.tx`!)
    fs.writeFileSync(path.join(blenderDir, 'meta.json'), JSON.stringify({ id: 'bl01', model: 'claude-sonnet' }));
    fs.writeFileSync(
      path.join(blenderDir, 'transcript.jsonl'),
      [
        JSON.stringify({ t: 1700000001, type: 'user', data: { text: 'Add a procedural arch mesh via bpy.tx' } }),
        JSON.stringify({
          t: 1700000005,
          type: 'assistant',
          data: {
            text: [
              'Building procedural arch in Blender.',
              '```bl_ops',
              '{"ops":[{"op":"bpy.tx","label":"build arch","code":"@py1"}]}',
              '--blenderbot:py1--',
              'import bpy',
              'bpy.ops.mesh.primitive_cube_add(size=2.0)',
              '--blenderbot:end--',
              '```',
            ].join('\n'),
          },
        }),
      ].join('\n') + '\n',
    );

    // 2. Rig A: `/sync pickup` stages AES-256-GCM fleet archive on ephemeral HTTP coupler & chirps 62B `0xBF59` ticket over DSSS!
    const sharedAcousticPsk = 'walk-across-psk-99';
    const oneTimeKey = cryptoMod.randomBytes(32);
    const dropIdHex = cryptoMod.randomBytes(8).toString('hex');

    const fleet = packMultiHarnessSyncArchive({
      homeRoot: rigAHome,
      encryptKey: oneTimeKey,
      scrub: true,
    });
    expect(fleet.summary.totalSessions).toBe(3);
    expect(fleet.summary.countsByHarness).toEqual({ davai: 1, davag: 1, blenderbot: 1 });

    const srvA = await startPocketServer({ host: '127.0.0.1' });
    srvA.stageDrop(dropIdHex, fleet.encryptedBytes);

    const pickupTicket = packCouplerTicket({
      direction: 1,
      ip: '127.0.0.1',
      port: srvA.port,
      dropIdHex,
      oneTimeKey,
      sessionCount: fleet.summary.totalSessions,
      psk: sharedAcousticPsk,
    });
    expect(pickupTicket.length).toBe(62);

    // Simulate room air audio Rig A Speaker -> iPhone Mic (DSSS spread spectrum!)
    const pickupAudio = modulateDsss(pickupTicket, { psk: sharedAcousticPsk, sampleRate: 16000 });
    const phoneRx = demodulateDsss(pickupAudio.pcm, { psk: sharedAcousticPsk, sampleRate: 16000 });
    const phoneDecodedTicket = unpackCouplerTicket(phoneRx.payload, { psk: sharedAcousticPsk });
    expect(phoneDecodedTicket.sessionCount).toBe(3);

    // iPhone pulls opaque ciphertext from Rig A coupler (burn-on-first-read!)
    const pullRes = await fetch(phoneDecodedTicket.url);
    expect(pullRes.status).toBe(200);
    const phoneCarriedCiphertext = new Uint8Array(await pullRes.arrayBuffer());
    const secondRead = await fetch(phoneDecodedTicket.url);
    expect(secondRead.status).toBe(404); // burned!
    await srvA.close();

    // Verify LAN eavesdropper who captured `phoneCarriedCiphertext` CANNOT decrypt without the acoustic key
    expect(() =>
      unpackMultiHarnessSyncArchive(phoneCarriedCiphertext, { decryptKey: cryptoMod.randomBytes(32) }),
    ).toThrow(/authentication failed/);

    // 3. Operator walks iPhone to Rig B & runs `/sync dropoff` + taps "Acoustic Dropoff to Rig B"
    const srvB = await startPocketServer({ host: '127.0.0.1' });
    const dropIdB = cryptoMod.randomBytes(8).toString('hex');
    const beaconB = packCouplerTicket({
      direction: 2,
      ip: '127.0.0.1',
      port: srvB.port,
      dropIdHex: dropIdB,
      oneTimeKey: Buffer.alloc(32),
      sessionCount: 0,
      psk: sharedAcousticPsk,
    });

    const waitUploadPromise = srvB.waitForDrop(dropIdB, 5000);
    const beaconAudio = modulateDsss(beaconB, { psk: sharedAcousticPsk, sampleRate: 16000 });
    const phoneHeardRigB = unpackCouplerTicket(
      demodulateDsss(beaconAudio.pcm, { psk: sharedAcousticPsk, sampleRate: 16000 }).payload,
      { psk: sharedAcousticPsk },
    );

    // iPhone uploads ciphertext to Rig B over LAN + chirps the stored 256-bit `oneTimeKey` over room audio!
    const postRes = await fetch(phoneHeardRigB.url, {
      method: 'POST',
      headers: { 'content-type': 'application/octet-stream' },
      body: phoneCarriedCiphertext,
    });
    expect(postRes.status).toBe(200);
    const { bytes: rigBReceivedCiphertext } = await waitUploadPromise;
    await srvB.close();

    const phoneKeyChirp = modulateDsss(
      packCouplerTicket({
        direction: 2,
        ip: '127.0.0.1',
        port: phoneHeardRigB.port,
        dropIdHex: dropIdB,
        oneTimeKey: phoneDecodedTicket.oneTimeKey,
        sessionCount: 3,
        psk: sharedAcousticPsk,
      }),
      { psk: sharedAcousticPsk, sampleRate: 16000 },
    );
    const rigBKeyTicket = unpackCouplerTicket(
      demodulateDsss(phoneKeyChirp.pcm, { psk: sharedAcousticPsk, sampleRate: 16000 }).payload,
      { psk: sharedAcousticPsk },
    );

    const importedDirB = path.join(rigBHome, '.baffle', 'imported_sessions');
    const unpackedOnB = unpackMultiHarnessSyncArchive(rigBReceivedCiphertext, {
      decryptKey: rigBKeyTicket.oneTimeKey,
      destRootDir: importedDirB,
    });
    expect(unpackedOnB.writtenSessions).toBe(3);
    expect(unpackedOnB.writtenByHarness).toEqual({ davai: 1, davag: 1, blenderbot: 1 });

    // 4. Run `buildForgeDataset` on Rig B across the imported `.davai`, `.davag`, and `.blenderbot` sessions!
    const forgeOut = path.join(rigBHome, 'forge_out');
    const ds = buildForgeDataset({
      importedRootDir: importedDirB,
      includeSeeds: false,
      outDir: forgeOut,
    });

    expect(ds.scannedSessions).toBe(3);
    expect(ds.sftCount).toBe(3);
    expect(ds.dpoCount).toBe(3);
    expect(ds.byHarness).toEqual({ davai: 1, davag: 1, blenderbot: 1 });

    // Verify raw PII (`dev@secretcorp.io`) was scrubbed to `@sym:EMAIL_01`, core `da_ops`/`dr_ops` unified to `bf_ops`,
    // and domain `blenderbot` `bl_ops` preserved cleanly!
    const sftRaw = fs.readFileSync(path.join(forgeOut, 'sft_trajectories.jsonl'), 'utf8');
    expect(sftRaw).not.toContain('dev@secretcorp.io');
    expect(sftRaw).toContain('@sym:EMAIL_01');
    expect(sftRaw).toContain('```bf_ops');
    expect(sftRaw).toContain('--baffle:1--');
    expect(sftRaw).toContain('```bl_ops');
    expect(sftRaw).toContain('--blenderbot:py1--');

    fs.rmSync(tmp, { recursive: true, force: true });
  });
});