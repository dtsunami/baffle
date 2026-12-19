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
  it('parses --port and --host cleanly in parseBaffleArgs', () => {
    const parsed = parseBaffleArgs(['--port', '45960', '--host', '0.0.0.0', '-m', 'inkling-2-mini']);
    expect(parsed.port).toBe(45960);
    expect(parsed.host).toBe('0.0.0.0');
    expect(parsed.overrides.BAFFLE_MODEL).toBe('inkling-2-mini');

    expect(() => parseBaffleArgs(['--port', '99999'])).toThrow(/Invalid --port/);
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

      // 1. Static HTML pages + Ripple-65B, Ergo & Chat Template Studio wired across GUIs
      for (const route of ['/', '/serve.html', '/lab.html', '/forge.html', '/template.html', '/inference.html']) {
        const r = await fetch(`${mon.url}${route}`);
        expect(r.status).toBe(200);
        const html = await r.text();
        expect(html).toContain('<!DOCTYPE html>');
      }
      const tplApi = await (await fetch(`${mon.url}/api/forge/templates`)).json();
      expect(tplApi.ok).toBe(true);
      expect(tplApi.templates['baffle-deepseek-v41'].source).toContain('<｜latest_reminder｜>');
      const serveHtml = await (await fetch(`${mon.url}/serve.html`)).text();
      expect(serveHtml).toContain('ripple-65b');
      expect(serveHtml).toContain('ergo-4xb200');
      expect(serveHtml).toContain('--tool-call-parser ergo');
      const forgeHtml = await (await fetch(`${mon.url}/forge.html`)).text();
      expect(forgeHtml).toContain('ripple65b_bf_ops_v1');
      expect(forgeHtml).toContain('base-runon-user-turn');
      expect(forgeHtml).toContain('--probe-every');

      // 2. Status & Forge job endpoints
      const st = await (await fetch(`${mon.url}/api/monitor/status`)).json();
      expect(st.ok).toBe(true);
      expect(st.session.id).toBe(sess.id);

      const fj = await (await fetch(`${mon.url}/api/forge/jobs`)).json();
      expect(fj.jobs.some((j) => j.jobId === 'inkling2_test_job')).toBe(true);
      const fjRaw = await (await fetch(`${mon.url}/api/forge/jobs/inkling2_test_job`)).text();
      expect(fjRaw).toContain('"step":305');

      // 3. Seeded reference runs + live constraining probe execution & persistence
      const beforeRuns = await (await fetch(`${mon.url}/api/monitor/runs`)).json();
      expect(beforeRuns.runs.length).toBeGreaterThanOrEqual(4);

      const probeRes = await (
        await fetch(`${mon.url}/api/monitor/probe`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ scenario: 'wall1-memory-floor' }),
        })
      ).json();
      expect(probeRes.ok).toBe(true);
      expect(probeRes.run.steps.length).toBe(2);

      // Verify persisted to disk & retrievable via `/api/monitor/runs/:id`
      const reloaded = await (await fetch(`${mon.url}/api/monitor/runs/${probeRes.run.runId}`)).json();
      expect(reloaded.ok).toBe(true);
      expect(reloaded.run.steps.length).toBe(2);

      // 4. SSE hello frame
      const sseAbort = new AbortController();
      const sseRes = await fetch(`${mon.url}/api/monitor/stream`, { signal: sseAbort.signal });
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
});