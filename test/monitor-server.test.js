/**
 * `baffle --port [--host]` Local Static Studio & Live Telemetry Monitor tests (`monitor_server.js`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { parseBaffleArgs } from '../bin/baffle.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { isolatedHome } from './helpers/tmp.js';

describe('monitor_server & CLI --port / --host flags', () => {
  it('parses --port, --host, --web-key, and --no-web-auth cleanly in parseBaffleArgs', () => {
    const parsed = parseBaffleArgs([
      '--port',
      '45960',
      '--host',
      '0.0.0.0',
      '--web-key',
      'bfw_custom_test_key',
      '-m',
      'inkling-2-mini',
    ]);
    expect(parsed.port).toBe(45960);
    expect(parsed.host).toBe('0.0.0.0');
    expect(parsed.webKey).toBe('bfw_custom_test_key');
    expect(parsed.overrides.BAFFLE_MODEL).toBe('inkling-2-mini');

    const noAuth = parseBaffleArgs(['--web', '--no-web-auth']);
    expect(noAuth.port).toBe(45960);
    expect(noAuth.webKey).toBe(false);

    expect(() => parseBaffleArgs(['--port', '99999'])).toThrow(/Invalid --port/);
    expect(() => parseBaffleArgs(['--web-key'])).toThrow(/requires a non-empty token/);
  });

  it('enforces 256-bit ephemeral Web GUI key, cookie exchange, cross-origin CSRF lockdown, key rotation, and throttle', async () => {
    const iso = isolatedHome();
    let mon = null;
    try {
      // Refuses `--no-web-auth` when bound to non-loopback `0.0.0.0`
      await expect(
        startMonitorServer({ host: '0.0.0.0', port: 0, home: iso.home, webKey: false }),
      ).rejects.toThrow(/Refusing to start unauthenticated Web GUI on non-loopback host/);

      mon = await startMonitorServer({ host: '127.0.0.1', port: 0, home: iso.home });
      expect(mon.webAuthEnabled).toBe(true);
      expect(mon.webKey).toMatch(/^bfw_[A-Za-z0-9_-]{40,}$/);

      // Unauthenticated HTML & API requests are rejected with 401 + zero wildcard CORS
      const unauthHtml = await fetch(`${mon.url}/agent.html`);
      expect(unauthHtml.status).toBe(401);
      expect(unauthHtml.headers.get('access-control-allow-origin')).toBeNull();
      expect(await unauthHtml.text()).toContain('Access Key Required');

      const unauthApi = await fetch(`${mon.url}/api/monitor/status`);
      expect(unauthApi.status).toBe(401);

      // Cross-origin browser POST with mismatched Origin is blocked (`403`) even if key is present
      const csrfRes = await fetch(`${mon.url}/api/web/auth`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          origin: 'https://evil.example',
        },
        body: JSON.stringify({ key: mon.webKey }),
      });
      expect(csrfRes.status).toBe(403);

      // `POST /api/web/auth` mints an HttpOnly SameSite=Strict session cookie
      const loginRes = await fetch(`${mon.url}/api/web/auth`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ key: mon.webKey }),
      });
      expect(loginRes.status).toBe(200);
      const setCookie = loginRes.headers.get('set-cookie') || '';
      expect(setCookie).toContain('HttpOnly');
      expect(setCookie).toContain('SameSite=Strict');
      const cookiePair = setCookie.split(';')[0];

      const authedSt = await (
        await fetch(`${mon.url}/api/monitor/status`, { headers: { cookie: cookiePair } })
      ).json();
      expect(authedSt.ok).toBe(true);

      // Rotating the ephemeral key invalidates both the old key and existing session cookies
      const oldKey = mon.webKey;
      const nextKey = mon.rotateWebKey();
      expect(nextKey).not.toBe(oldKey);
      const staleCookieRes = await fetch(`${mon.url}/api/monitor/status`, {
        headers: { cookie: cookiePair },
      });
      expect(staleCookieRes.status).toBe(401);

      // Repeated bad keys trigger 429 brute-force throttle
      for (let i = 0; i < 8; i++) {
        const bad = await fetch(`${mon.url}/api/web/auth`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ key: `wrong_${i}` }),
        });
        expect(bad.status).toBe(401);
      }
      const throttled = await fetch(`${mon.url}/api/web/auth`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ key: 'wrong_again' }),
      });
      expect(throttled.status).toBe(429);
    } finally {
      await mon?.close();
      iso.dispose();
    }
  });

  it('serves /serve.html, /lab.html, /forge.html, SSE stream, Forge jobs, and live constraining probes', async () => {
    const iso = isolatedHome();
    let mon = null;
    let sess = null;
    try {
      // Seed a fake local Forge job to verify `/api/forge/jobs` + `/api/forge/jobs/:id`
      const fdir = path.join(iso.home, 'forge_jobs', 'inkling2_test_job');
      fs.mkdirSync(fdir, { recursive: true });
      fs.writeFileSync(
        path.join(fdir, 'meta.json'),
        JSON.stringify({ jobId: 'inkling2_test_job', adapterName: 'inkling2_26b_bf_ops_v1', sftSteps: 305, sftLoss: 0.4755 }),
      );
      fs.writeFileSync(
        path.join(fdir, 'telemetry.jsonl'),
        JSON.stringify({ event: 'telemetry', phase: 'sft', step: 305, loss: 0.47, loss_ema: 0.4755, step_ms: 11000 }) + '\n',
      );

      const mockProvider = {
        name: 'mock-gpu',
        model: 'thinkingmachines/Inkling-2-Mini',
        async *send() {
          yield { t: 'thinking', delta: 'checking ', itlMs: 18.2 };
          yield { t: 'text', delta: '```bf_ops\n{"ops":[{"op":"list","path":"src"}]}\n```', itlMs: 4.1 };
          yield { t: 'usage', in: 120, out: 14, contextIn: 120 };
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      sess = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: mockProvider,
      });

      mon = await startMonitorServer({
        host: '127.0.0.1',
        port: 0,
        home: iso.home,
        session: sess,
      });
      const authHdr = mon.authHeaders;

      // 1. Static HTML pages + Ripple-65B, Ergo & Chat Template Studio wired across GUIs
      for (const route of ['/', '/serve.html', '/lab.html', '/forge.html', '/template.html', '/inference.html']) {
        const r = await fetch(`${mon.url}${route}`, { headers: authHdr });
        expect(r.status).toBe(200);
        const html = await r.text();
        expect(html).toContain('<!DOCTYPE html>');
      }
      const tplApi = await (await fetch(`${mon.url}/api/forge/templates`, { headers: authHdr })).json();
      expect(tplApi.ok).toBe(true);
      expect(tplApi.templates['baffle-deepseek-v41'].source).toContain('<｜latest_reminder｜>');
      const serveHtml = await (await fetch(`${mon.url}/serve.html`, { headers: authHdr })).text();
      expect(serveHtml).toContain('ripple-65b');
      expect(serveHtml).toContain('ergo-4xb200');
      expect(serveHtml).toContain('--tool-call-parser ergo');
      const forgeHtml = await (await fetch(`${mon.url}/forge.html`, { headers: authHdr })).text();
      expect(forgeHtml).toContain('ripple65b_bf_ops_v1');
      expect(forgeHtml).toContain('base-runon-user-turn');
      expect(forgeHtml).toContain('--probe-every');

      // 2. Status & Forge job endpoints
      const st = await (await fetch(`${mon.url}/api/monitor/status`, { headers: authHdr })).json();
      expect(st.ok).toBe(true);
      expect(st.session.id).toBe(sess.id);

      const fj = await (await fetch(`${mon.url}/api/forge/jobs`, { headers: authHdr })).json();
      expect(fj.jobs.some((j) => j.jobId === 'inkling2_test_job')).toBe(true);
      const fjRaw = await (await fetch(`${mon.url}/api/forge/jobs/inkling2_test_job`, { headers: authHdr })).text();
      expect(fjRaw).toContain('"step":305');

      // 3. Seeded reference runs + live constraining probe execution & persistence
      const beforeRuns = await (await fetch(`${mon.url}/api/monitor/runs`, { headers: authHdr })).json();
      expect(beforeRuns.runs.length).toBeGreaterThanOrEqual(4);

      const probeRes = await (
        await fetch(`${mon.url}/api/monitor/probe`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', ...authHdr },
          body: JSON.stringify({ scenario: 'wall1-memory-floor' }),
        })
      ).json();
      expect(probeRes.ok).toBe(true);
      expect(probeRes.run.steps.length).toBe(2);

      // Verify persisted to disk & retrievable via `/api/monitor/runs/:id`
      const reloaded = await (
        await fetch(`${mon.url}/api/monitor/runs/${probeRes.run.runId}`, { headers: authHdr })
      ).json();
      expect(reloaded.ok).toBe(true);
      expect(reloaded.run.steps.length).toBe(2);

      // 4. SSE hello frame
      const sseAbort = new AbortController();
      const sseRes = await fetch(`${mon.url}/api/monitor/stream`, {
        headers: authHdr,
        signal: sseAbort.signal,
      });
      expect(sseRes.status).toBe(200);
      const reader = sseRes.body.getReader();
      const { value } = await reader.read();
      const text = new TextDecoder().decode(value);
      expect(text).toContain('"event":"hello"');
      sseAbort.abort();
    } finally {
      await mon?.close();
      await sess?.teardown('test');
      iso.dispose();
    }
  });

  it('attaches to active_modal_worker.json (e.g. ut-bench --web), pushes E2EE /api/modal/spec updates, and tracks sliding-window E[L]', async () => {
    const http = await import('node:http');
    const { generateX25519Keypair, openSealed, aeadEncrypt } = await import('../src/vault/secretbox.js');
    const { writeActiveModalWorkerFile, removeActiveModalWorkerFile } = await import('../src/baffle/modal_ephemeral.js');
    const { parseUtBenchArgs } = await import('../src/forge/ultraterminal.js');

    const utArgs = parseUtBenchArgs(['--suite', 'smoke5', '--web']);
    expect(utArgs.port).toBe(45960);
    const utPortArgs = parseUtBenchArgs(['--suite', 'smoke5', '--port', '45991']);
    expect(utPortArgs.port).toBe(45991);

    const iso = isolatedHome();
    const workerKp = await generateX25519Keypair();
    let lastSpecUpdates = null;
    let draftSteps = 100;
    let draftToks = 1500;
    let acceptedToks = 1120;

    const fakeModalWorker = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const pt = await openSealed(body, workerKp.publicKey, workerKp.privateKey);
      const inner = JSON.parse(pt.toString('utf8'));
      const replyKey = Buffer.from(inner.replyKey, 'base64');

      if (req.url === '/e2ee/spec_control') {
        lastSpecUpdates = inner.updates;
        draftSteps += 20;
        draftToks += 300;
        acceptedToks += inner.updates.temperature === 0 ? 285 : 190;
        const hw = {
          specDraftSteps: draftSteps,
          specDraftTokens: draftToks,
          specAcceptedTokens: acceptedToks,
          specAcceptRate: +(acceptedToks / draftToks).toFixed(3),
          specMeanAcceptLen: +(1 + acceptedToks / draftSteps).toFixed(2),
          specWindowAcceptRate: inner.updates.temperature === 0 ? 0.95 : 0.633,
          specWindowAcceptLen: inner.updates.temperature === 0 ? 15.25 : 10.5,
          specRegimeDraftSteps: 20,
          specRegimeAcceptRate: inner.updates.temperature === 0 ? 0.95 : 0.633,
          specRegimeAcceptLen: inner.updates.temperature === 0 ? 15.25 : 10.5,
          genWindowTokPerSec: 812.4,
          runningReqs: 24,
          specOverrides: { seq: 1, temperature: inner.updates.temperature, top_k: inner.updates.topK },
        };
        const ackBuf = Buffer.from(JSON.stringify({ ok: true, specOverrides: hw.specOverrides, hw }));
        const env = await aeadEncrypt(ackBuf, replyKey, 'baffle-spec-ctl:0', 0);
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(env));
        return;
      }

      if (req.url === '/e2ee/telemetry') {
        const hw = {
          specDraftSteps: draftSteps,
          specDraftTokens: draftToks,
          specAcceptedTokens: acceptedToks,
          specAcceptRate: +(acceptedToks / draftToks).toFixed(3),
          specMeanAcceptLen: +(1 + acceptedToks / draftSteps).toFixed(2),
          specWindowAcceptLen: 12.2,
          specWindowAcceptRate: 0.746,
          runningReqs: 24,
        };
        const env = await aeadEncrypt(Buffer.from(JSON.stringify(hw)), replyKey, 'baffle-telemetry:0', 0);
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(env));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise((r) => fakeModalWorker.listen(0, '127.0.0.1', r));
    const wPort = fakeModalWorker.address().port;
    const workerUrl = `http://127.0.0.1:${wPort}`;

    let mon = null;
    try {
      writeActiveModalWorkerFile(
        {
          url: workerUrl,
          pubkeyBase64: Buffer.from(workerKp.publicKey).toString('base64'),
          model: 'meta-models/Muse-Glimmer-1.5-30B',
          lora: 'muse_glimmer_30b_bf_ops_v3',
          servingMerged: true,
          speculative: 'dflash(k=15)',
          gpu: '1xb200',
          gpuLabel: '1x B200 (180 GiB)',
          maxModelLen: 262144,
          pid: process.pid,
        },
        iso.home,
      );

      // Start standalone monitor server (zero local session, simulating `ut-bench --web` or sidecar GUI)
      mon = await startMonitorServer({ host: '127.0.0.1', port: 0, home: iso.home });
      const authHdr = mon.authHeaders;

      const initSpec = await (await fetch(`${mon.url}/api/modal/spec`, { headers: authHdr })).json();
      expect(initSpec.ok).toBe(true);
      expect(initSpec.attached).toBe(true);
      expect(initSpec.externalWorker).toBe(true);
      expect(initSpec.modal.speculative).toBe('dflash(k=15)');
      expect(initSpec.hw.specWindowAcceptLen).toBe(12.2);

      // Push real-time Greedy T=0 speculation tweak from GUI -> E2EE Modal container
      const upd = await (
        await fetch(`${mon.url}/api/modal/spec`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', ...authHdr },
          body: JSON.stringify({ temperature: 0, topK: 1, topP: 1.0 }),
        })
      ).json();
      expect(upd.ok).toBe(true);
      expect(upd.remoteApplied).toBe(true);
      expect(lastSpecUpdates).toEqual({ temperature: 0, topK: 1, topP: 1.0 });
      expect(upd.specParams.effective.temperature).toBe(0);
      expect(upd.specParams.effective.topK).toBe(1);
      expect(upd.hw.specRegimeAcceptLen).toBe(15.25);
      expect(upd.markers.length).toBe(1);
      expect(upd.markers[0].label).toContain('T=0');
    } finally {
      removeActiveModalWorkerFile({ workerUrl }, iso.home);
      await mon?.close();
      await new Promise((r) => fakeModalWorker.close(() => r()));
      iso.dispose();
    }
  });

  it('redacts sensitive /vault slash commands from webEvents and supports screen-redacted /api/vault/unlock & /api/vault/set modals', async () => {
    const { EventEmitter } = await import('node:events');
    const iso = isolatedHome();
    let mon = null;
    let sess = null;
    try {
      sess = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: { name: 'mock', model: 'm', async *send() {} },
      });
      sess.webEvents = new EventEmitter();
      const tuiTranscriptEchoes = [];
      sess.webEvents.on('transcript', (ev) => tuiTranscriptEchoes.push(ev.text));

      mon = await startMonitorServer({
        host: '127.0.0.1',
        port: 0,
        home: iso.home,
        session: sess,
      });
      const headers = { 'content-type': 'application/json', ...mon.authHeaders };

      // 1. Bare `/vault unlock` from Web GUI returns `promptSecret` so `agent.html` opens `<input type="password">` modal
      const bareUnlock = await (
        await fetch(`${mon.url}/api/agent/send`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ text: '/vault unlock' }),
        })
      ).json();
      expect(bareUnlock.ok).toBe(true);
      expect(bareUnlock.promptSecret?.kind).toBe('vault-unlock');

      // 2. Submitting via `/api/vault/unlock` unlocks vault without leaking passphrase into `webEvents`
      const modalUnlock = await (
        await fetch(`${mon.url}/api/vault/unlock`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ passphrase: 'UltraSecretGuiPassphrase42!' }),
        })
      ).json();
      expect(modalUnlock.ok).toBe(true);
      expect(modalUnlock.vaultUnlocked).toBe(true);

      // 3. Even if an operator types `/vault set slug secret` inline in Web GUI, `webEvents` masks the secret!
      const inlineSet = await (
        await fetch(`${mon.url}/api/agent/send`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ text: '/vault set api/key SuperSensitiveInlineSecret999' }),
        })
      ).json();
      expect(inlineSet.ok).toBe(true);
      expect(sess.vault.get('api/key')).toBe('SuperSensitiveInlineSecret999');

      // 4. `/api/vault/set` modal endpoint stores secrets cleanly with zero secret echo
      const modalSet = await (
        await fetch(`${mon.url}/api/vault/set`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ slug: 'stripe/key', secret: 'ModalHiddenSecret888' }),
        })
      ).json();
      expect(modalSet.ok).toBe(true);
      expect(sess.vault.get('stripe/key')).toBe('ModalHiddenSecret888');

      const allEchoed = tuiTranscriptEchoes.join('\n');
      expect(allEchoed).not.toContain('UltraSecretGuiPassphrase42!');
      expect(allEchoed).not.toContain('SuperSensitiveInlineSecret999');
      expect(allEchoed).not.toContain('ModalHiddenSecret888');
      expect(allEchoed).toContain('[web /vault set api/key [REDACTED]]');
    } finally {
      await mon?.close();
      await sess?.teardown('test');
      iso.dispose();
    }
  });
});