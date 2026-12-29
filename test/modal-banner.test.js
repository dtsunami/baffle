import { describe, it, expect } from 'vitest';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ModalEphemeralManager, modalHourlyUsdForGpu } from '../src/baffle/modal_ephemeral.js';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { isolatedHome } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const AGENT_HTML = fs.readFileSync(path.join(HERE, '..', 'agent.html'), 'utf8');
const MONITOR_HTML = fs.readFileSync(path.join(HERE, '..', 'monitor.html'), 'utf8');

describe('Modal banner (agent.html + monitor.html)', () => {
  it('ships a transparent sticky banner with live/spawning, cost, cap, idle, queue and log controls', () => {
    for (const html of [AGENT_HTML, MONITOR_HTML]) {
      assert.ok(html.includes('id="modal-banner"'), 'banner element');
      assert.ok(html.includes('id="mb-title"'), 'state title');
      assert.ok(html.includes('id="mb-cost"'), 'session cost');
      assert.ok(html.includes('id="mb-queue"'), 'queue indicator');
      assert.ok(html.includes('id="mb-log"'), 'live log');
      assert.ok(html.includes('id="mb-btn-spawn"'), 'spawn button');
      assert.ok(html.includes('id="mb-btn-kill"'), 'kill button');
      assert.ok(html.includes('id="mb-cap"'), 'cost cap input');
      assert.ok(html.includes('id="mb-idle"'), 'idle timeout input');
      assert.ok(html.includes('backdrop-filter'), 'transparent overlay');
      assert.ok(html.includes('position: sticky') || html.includes('grid-area: banner'), 'sticky overlay or workbench grid banner');
      assert.ok(html.includes('modal_state'), 'modal_state SSE handling');
      assert.ok(html.includes('modal_queue'), 'modal_queue SSE handling');
      assert.ok(html.includes('baffle-modal-banner-log-v1'), 'browser-cached log ring');
      assert.ok(html.includes('/api/modal/spawn'), 'spawn endpoint');
      assert.ok(html.includes('/api/modal/kill'), 'kill endpoint');
      assert.ok(html.includes('/api/modal/config'), 'config endpoint');
    }
  });

  it('agent.html queues messages while spawning and clears the banner on ready', () => {
    assert.ok(AGENT_HTML.includes('r.queued'));
    assert.ok(AGENT_HTML.includes('will send automatically when the worker is ready'));
    assert.ok(AGENT_HTML.includes("d.state === 'ready'"));
    assert.ok(AGENT_HTML.includes('mbQueue = []'));
  });

  it('collapsed banner keeps accumulated cost and session time visible and is header-clickable', () => {
    for (const html of [AGENT_HTML, MONITOR_HTML]) {
      assert.ok(html.includes('id="mb-time"'), 'session time element');
      assert.ok(html.includes('id="mb-toggle"'), 'collapse toggle button');
      assert.ok(html.includes('sessionElapsedSec'), 'session elapsed rendering');
      assert.ok(html.includes("closest('.mb-actions')"), 'header click toggles, action clicks do not');
      const collapsedRules = html.split('\n').filter((l) => l.includes('.modal-banner.collapsed'));
      assert.ok(collapsedRules.length > 0, 'collapsed rules exist');
      for (const rule of collapsedRules) {
        assert.ok(!rule.includes('.mb-cost'), `collapsed rule must not hide cost: ${rule}`);
        assert.ok(!rule.includes('.mb-time'), `collapsed rule must not hide session time: ${rule}`);
      }
    }
  });
});

describe('ModalEphemeralManager cost / idle lifecycle', () => {
  it('reuses the existing Forge hourly tables for session cost', () => {
    expect(modalHourlyUsdForGpu('1xb200')).toBe(7.49);
    expect(modalHourlyUsdForGpu('4xb200')).toBe(29.96);
    expect(modalHourlyUsdForGpu('1xb300')).toBe(8.99);
    expect(modalHourlyUsdForGpu('B200:2')).toBe(14.98);
    expect(modalHourlyUsdForGpu('unknown-gpu')).toBe(7.49);
  });

  it('accrues session cost from spawn start and exposes cap/idle fields in status()', async () => {
    const mgr = new ModalEphemeralManager({ defaultModel: 'inkling-2-mini', defaultGpu: '1xb200', costCapUsd: 5, idleKillSec: 120 });
    const st = mgr.status();
    expect(st.costCapUsd).toBe(5);
    expect(st.idleKillSec).toBe(120);
    expect(st.hourlyUsd).toBe(7.49);
    expect(st.sessionCostUsd).toBe(0);
    expect(st.canRelaunch).toBe(true);
    mgr.spawnStartedAt = Date.now() - 3600_000;
    expect(mgr.sessionCostUsd()).toBeCloseTo(7.49, 2);
    expect(mgr.setCostCapUsd(2.5)).toBe(2.5);
    expect(mgr.setIdleKillSec(60)).toBe(60);
    expect(mgr.setCostCapUsd(0)).toBeNull();
  });

  it('exposes sessionElapsedSec that freezes at despawn so the collapsed banner keeps last session time', () => {
    const mgr = new ModalEphemeralManager({ defaultModel: 'inkling-2-mini', defaultGpu: '1xb200' });
    expect(mgr.status().sessionElapsedSec).toBe(0);
    mgr.spawnStartedAt = Date.now() - 90_000;
    expect(mgr.sessionElapsedSec()).toBeGreaterThanOrEqual(89);
    mgr._billableEndAt = Date.now();
    const frozen = mgr.sessionElapsedSec();
    expect(frozen).toBeGreaterThanOrEqual(89);
    expect(mgr.sessionElapsedSec()).toBe(frozen);
    expect(mgr.status().sessionElapsedSec).toBe(frozen);
  });

  it('emits modal_state on spawn and ready, and clears spawning on ready', async () => {
    const tmp = fs.mkdtempSync(path.join(process.env.TEMP || process.env.TMP || '.', 'baffle-mb-'));
    try {
      const fakeWorker = path.join(tmp, 'fake_worker.mjs');
      fs.writeFileSync(
        fakeWorker,
        `process.stdout.write('BAFFLE_MODAL_READY ' + JSON.stringify({ url: 'http://127.0.0.1:9', pubkey: Buffer.alloc(32, 3).toString('base64'), model: 'thinkingmachines/Inkling-2-Mini', lora: null, servingMerged: false, speculative: 'dflash(k=7)', maxModelLen: 65536, tp: 1, cachedOffline: true, hfCacheMs: 5, vllmInitMs: 10 }) + '\\n');\nsetTimeout(() => {}, 30000);\n`,
      );
      const mgr = new ModalEphemeralManager({
        defaultModel: 'inkling-2-mini',
        defaultGpu: '1xb200',
        modalCommand: process.execPath,
        modalArgsPrefix: [fakeWorker],
      });
      const states = [];
      mgr.onTelemetry((ev) => { if (ev.event === 'modal_state') states.push(ev.state); });
      const st = await mgr.spawn({ gpu: '1xb200', model: 'inkling-2-mini' });
      expect(st.state).toBe('ready');
      expect(states).toContain('spawning');
      expect(states).toContain('ready');
      expect(st.sessionCostUsd).toBeGreaterThanOrEqual(0);
      expect(st.hourlyUsd).toBe(7.49);
      await mgr.kill();
      expect(mgr.status().state).toBe('stopped');
      expect(mgr.status().canRelaunch).toBe(true);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('enforces idleKillSec and costCapUsd via watchdog without internal heartbeats resetting operator idle time', async () => {
    const mgr = new ModalEphemeralManager({
      defaultModel: 'inkling-2-mini',
      defaultGpu: '1xb200',
      idleKillSec: 2,
      idleWatchMs: 40,
    });
    mgr.state = 'ready';
    mgr.startedAt = Date.now() - 3000;
    mgr.spawnStartedAt = mgr.startedAt;
    mgr.lastActivityAt = Date.now() - 3000;
    let killed = 0;
    mgr.kill = async () => {
      killed++;
      mgr.state = 'stopped';
      mgr._stopIdleWatchdog();
      return {};
    };
    mgr._startIdleWatchdog();
    await new Promise((r) => setTimeout(r, 120));
    expect(killed).toBe(1);
    expect(mgr.despawnReason).toBe('idle');

    // Cost-cap watchdog also fires between turns when sessionCostUsd reaches costCapUsd
    const capMgr = new ModalEphemeralManager({
      defaultModel: 'inkling-2-mini',
      defaultGpu: '1xb200',
      costCapUsd: 0.01,
      idleKillSec: 900,
      idleWatchMs: 40,
    });
    capMgr.state = 'ready';
    capMgr.spawnStartedAt = Date.now() - 120_000; // > $0.01 @ $7.49/hr
    capMgr.lastActivityAt = Date.now();
    let capKilled = 0;
    capMgr.kill = async () => {
      capKilled++;
      capMgr.state = 'stopped';
      capMgr._stopIdleWatchdog();
      return {};
    };
    capMgr._startIdleWatchdog();
    await new Promise((r) => setTimeout(r, 120));
    expect(capKilled).toBe(1);
    expect(capMgr.despawnReason).toBe('cost-cap');
    expect(capMgr.costCapHit).toBe(true);
  });
});

describe('/api/modal/* endpoints + spawn queue', () => {
  it('exposes modalQueue in state, queues sends while spawning, and configures cap/idle', async () => {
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

      const st = await (await fetch(`${mon.url}/api/agent/state`, { headers: mon.authHeaders })).json();
      expect(st.ok).toBe(true);
      expect(Array.isArray(st.modalQueue)).toBe(true);

      const cfg = await (await fetch(`${mon.url}/api/modal/config`, {
        method: 'POST',
        headers: { ...mon.authHeaders, 'content-type': 'application/json' },
        body: JSON.stringify({ costCapUsd: 3.5, idleKillSec: 90 }),
      })).json();
      expect(cfg.ok).toBe(true);
      expect(cfg.modal.costCapUsd).toBe(3.5);
      expect(cfg.modal.idleKillSec).toBe(90);

      // Force spawning state without a real Modal child, then verify queueing.
      sess.modalManager.state = 'spawning';
      const queued = await (await fetch(`${mon.url}/api/agent/send`, {
        method: 'POST',
        headers: { ...mon.authHeaders, 'content-type': 'application/json' },
        body: JSON.stringify({ text: 'hello while spawning' }),
      })).json();
      expect(queued.ok).toBe(true);
      expect(queued.queued).toBe(true);
      expect(queued.queueLength).toBe(1);

      const st2 = await (await fetch(`${mon.url}/api/agent/state`, { headers: mon.authHeaders })).json();
      expect(st2.modalQueue).toHaveLength(1);
      expect(st2.modalQueue[0].text).toBe('hello while spawning');
      sess.modalManager.state = 'stopped';
    } finally {
      await mon?.close();
      await sess?.teardown?.('test');
      iso.dispose();
    }
  });
});