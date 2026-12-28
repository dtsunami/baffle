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

describe('agent.html sessions view + settings gear', () => {
  it('puts a VS Code-style gear at the bottom of the activity rail', () => {
    assert.ok(HTML.includes('id="btn-rail-settings"'), 'gear button');
    assert.ok(HTML.includes('data-view="settings"'), 'gear opens settings view');
    assert.ok(HTML.indexOf('id="btn-rail-settings"') > HTML.indexOf('id="btn-rail-collapse"'), 'gear below collapse, at rail bottom');
    assert.ok(HTML.includes('id="pane-settings"'), 'settings pane');
    assert.ok(HTML.includes('data-tab="settings"'), 'settings tab');
  });

  it('ships a dedicated sessions view with toggleable columns', () => {
    assert.ok(HTML.includes('id="pane-sessions"'), 'sessions pane');
    assert.ok(HTML.includes('id="sess-thead"'), 'sessions thead');
    assert.ok(HTML.includes('id="sess-rows"'), 'sessions tbody');
    assert.ok(HTML.includes('id="sess-search"'), 'sessions filter');
    assert.ok(HTML.includes('id="sess-sort"'), 'sessions sort');
    assert.ok(HTML.includes('id="sess-col-toggles"'), 'column toggles');
    assert.ok(HTML.includes('SESSION_COLUMNS'), 'column definitions');
    for (const key of ['turns', 'ops', 'avgTps', 'peakTps', 'inTokens', 'outTokens', 'avgTtftMs', 'updatedAt']) {
      assert.ok(HTML.includes("key: '" + key + "'"), 'column ' + key);
    }
  });

  it('moves header status bars and budgets into the Settings pane', () => {
    const settingsAt = HTML.indexOf('id="pane-settings"');
    for (const id of ['sel-think', 'sel-out', 'btn-act-now', 'btn-nudge', 'ctx-bar-fill', 'pill-route', 'pill-vault', 'pill-obf', 'btn-phone-unlock']) {
      assert.ok(HTML.indexOf('id="' + id + '"') > settingsAt, id + ' lives in Settings');
    }
    assert.ok(HTML.includes('class="modal-banner collapsed"'), 'modal banner collapsed by default');
  });

  it('makes the sidebar view-aware: current session, transcript outline, per-view sections', () => {
    assert.ok(HTML.includes('data-side="current"'), 'current session section');
    assert.ok(HTML.includes('id="side-current"'), 'current session card');
    assert.ok(HTML.includes('data-side="chat"'), 'transcript outline section');
    assert.ok(HTML.includes('id="chat-outline"'), 'chat outline');
    assert.ok(HTML.includes('id="chat-search"'), 'chat search');
    assert.ok(HTML.includes('data-side-cat="ops"'), 'sidebar category filters');
    assert.ok(HTML.includes('SIDE_MAP'), 'view-to-sidebar mapping');
    assert.ok(HTML.includes('function applySideView'), 'applySideView');
    assert.ok(HTML.includes('function renderChatOutline'), 'renderChatOutline');
    assert.ok(HTML.includes('function jumpToMsg'), 'jumpToMsg');
    assert.ok(HTML.includes('data-side="perf"'), 'throughput sidebar section');
    assert.ok(HTML.includes('data-side="artifacts"'), 'artifacts sidebar section');
    assert.ok(HTML.includes('data-side="settings"'), 'settings sidebar section');
    assert.ok(HTML.includes('.side-section { display: none; }'), 'only active sections render');
  });
});

describe('/api/agent/state session rollups', () => {
  it('rolls up turns, ops, tk/s and context from transcript.jsonl', async () => {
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
      const tf = path.join(sess.dir, 'transcript.jsonl');
      const ev = (o) => fs.appendFileSync(tf, JSON.stringify(o) + '\n');
      ev({ ts: '2026-01-01T00:00:01Z', type: 'assistant', turn: 1, provider: 'mock-gpu', model: 'thinkingmachines/Inkling-2-Mini', ttftMs: 100, durationMs: 1100, tps: 50, usage: { out: 50, contextIn: 1000 } });
      ev({ ts: '2026-01-01T00:00:02Z', type: 'assistant', turn: 2, provider: 'mock-gpu', model: 'thinkingmachines/Inkling-2-Mini', ttftMs: 200, durationMs: 1200, tps: 70, usage: { out: 70, contextIn: 2000 } });
      ev({ ts: '2026-01-01T00:00:03Z', type: 'ops-result', status: 'ok', results: [{ index: 0, op: 'read', ok: true }, { index: 1, op: 'tx', ok: true }], errors: [] });
      mon = await startMonitorServer({ host: '127.0.0.1', port: 0, home: iso.home, session: sess });
      const st = await (await fetch(`${mon.url}/api/agent/state`, { headers: mon.authHeaders })).json();
      expect(st.ok).toBe(true);
      const row = st.monitor.recentSessions.find((s) => s.id === sess.id);
      expect(row).toBeTruthy();
      expect(row.turns).toBe(2);
      expect(row.ops).toBe(2);
      expect(row.avgTps).toBe(60);
      expect(row.peakTps).toBe(70);
      expect(row.avgTtftMs).toBe(150);
      expect(row.outTokens).toBe(120);
      expect(row.inTokens).toBe(2000);
      expect(row.live).toBe(true);
      expect(row.updatedAt).toBe('2026-01-01T00:00:03Z');
    } finally {
      await mon?.close();
      await sess?.teardown?.('test');
      iso.dispose();
    }
  });
});