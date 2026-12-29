import { describe, it, expect } from 'vitest';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { isolatedHome } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HTML = fs.readFileSync(path.join(HERE, '..', 'agent.html'), 'utf8');

describe('agent.html Modal subpane', () => {
  it('ships a monitor tab + pane wired like throughput/context', () => {
    assert.ok(HTML.includes('data-tab="monitor"'));
    assert.ok(HTML.includes('id="pane-monitor"'));
    assert.ok(HTML.includes('id="mon-worker-badge"'));
    assert.ok(HTML.includes('id="mon-log-feed"'));
    assert.ok(HTML.includes('id="mon-forge-rows"'));
    assert.ok(HTML.includes('id="mon-sessions-rows"'));
    assert.ok(HTML.includes('id="mon-apply-engine"'));
    assert.ok(HTML.includes('id="lbl-mon-state"'));
  });

  it('reuses the shared SSE feed + /api/agent/state poll (no second EventSource)', () => {
    assert.equal((HTML.match(/new EventSource\(/g) || []).length, 1);
    assert.ok(HTML.includes("d.event === 'modal_log'"));
    assert.ok(HTML.includes("d.event === 'engine_params_updated'"));
    assert.ok(HTML.includes("d.event === 'hello'"));
    assert.ok(HTML.includes('monSyncFromState(st)'));
    assert.ok(HTML.includes("api('/api/modal/engine', body)"));
    assert.ok(HTML.includes("api('/api/monitor/status')"));
  });

  it('renders server data through escHtml, never raw interpolation', () => {
    const pane = HTML.slice(HTML.indexOf('id="pane-monitor"'), HTML.indexOf('</main>'));
    assert.ok(!/onclick=/.test(pane), 'monitor pane must not use inline handlers');
    assert.ok(HTML.includes('${escHtml(j.jobId'));
    assert.ok(HTML.includes('${escHtml(l.line)}'));
    assert.ok(HTML.includes('${escHtml(s.id'));
  });
});

describe('/api/agent/state monitor payload', () => {
  it('exposes modalLogs, forgeJobs, recentSessions, sqliteEnabled', async () => {
    const iso = isolatedHome();
    let mon = null;
    let sess = null;
    try {
      const fdir = path.join(iso.home, 'forge_jobs', 'inkling2_mon_job');
      fs.mkdirSync(fdir, { recursive: true });
      fs.writeFileSync(
        path.join(fdir, 'meta.json'),
        JSON.stringify({ jobId: 'inkling2_mon_job', adapterName: 'inkling2_26b_bf_ops_v1', sftSteps: 12, sftLoss: 0.9 }),
      );
      fs.writeFileSync(
        path.join(fdir, 'telemetry.jsonl'),
        JSON.stringify({ event: 'telemetry', phase: 'sft', step: 12, loss: 0.9, loss_ema: 0.9, step_ms: 1000 }) + '\n',
      );

      const mockProvider = {
        name: 'mock-gpu',
        model: 'thinkingmachines/Inkling-2-Mini',
        async *send() {
          yield { t: 'text', delta: 'ok', itlMs: 4.1 };
          yield { t: 'stop', reason: 'end_turn' };
        },
      };
      sess = await createBaffleSession({ cwd: iso.work, fastForTests: true, providerOverride: mockProvider });
      mon = await startMonitorServer({ host: '127.0.0.1', port: 0, home: iso.home, session: sess });

      const st = await (await fetch(`${mon.url}/api/agent/state`, { headers: mon.authHeaders })).json();
      expect(st.ok).toBe(true);
      expect(Array.isArray(st.monitor.modalLogs)).toBe(true);
      expect(Array.isArray(st.monitor.recentSessions)).toBe(true);
      expect(typeof st.monitor.sqliteEnabled).toBe('boolean');
      expect(st.monitor.forgeJobs.some((j) => j.jobId === 'inkling2_mon_job')).toBe(true);

      const html = await (await fetch(`${mon.url}/agent.html`, { headers: mon.authHeaders })).text();
      expect(html).toContain('id="pane-monitor"');
      expect(html).toContain('data-tab="monitor"');
    } finally {
      await mon?.close();
      iso.dispose();
    }
  });
});

describe('Modal logo in navigation pane + favicon routes', () => {
  it('shows /modal.svg in the activity rail, tab bar and Studio sidebar (no stale emoji)', () => {
    assert.ok(HTML.includes('<button class="rail-btn" data-view="monitor" title="Modal"><img class="rail-icon" src="/modal.svg" alt=""></button>'), 'rail icon');
    assert.ok(HTML.includes('<img class="tab-icon" src="/modal.svg" alt="">Modal'), 'tab icon');
    assert.ok(HTML.includes('<a class="side-row" href="monitor.html"><img class="side-icon" src="/modal.svg" alt=""> Modal</a>'), 'sidebar icon');
    assert.ok(!HTML.includes('data-view="monitor" title="Modal">📡'), 'no stale emoji rail icon');
    assert.ok(HTML.includes('<link rel="icon" type="image/svg+xml" href="/favicon.svg" />'), 'single favicon link');
    assert.ok(!HTML.includes('rel="alternate icon"'), 'no stale inline shield favicon');
  });

  it('serves /favicon.svg and /modal.svg as the same Modal logo bytes', async () => {
    const iso = isolatedHome();
    let mon = null;
    let sess = null;
    try {
      const mockProvider = {
        name: 'mock-gpu',
        model: 'thinkingmachines/Inkling-2-Mini',
        async *send() {
          yield { t: 'text', delta: 'ok', itlMs: 4.1 };
          yield { t: 'stop', reason: 'end_turn' };
        },
      };
      sess = await createBaffleSession({ cwd: iso.work, fastForTests: true, providerOverride: mockProvider });
      mon = await startMonitorServer({ host: '127.0.0.1', port: 0, home: iso.home, session: sess });
      const logo = fs.readFileSync(path.join(HERE, '..', 'modal.svg'), 'utf8');
      expect(await (await fetch(`${mon.url}/favicon.svg`)).text()).toBe(logo);
      expect(await (await fetch(`${mon.url}/modal.svg`)).text()).toBe(logo);
    } finally {
      await mon?.close();
      await sess?.teardown?.('test');
      iso.dispose();
    }
  });
});