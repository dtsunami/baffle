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

describe('agent.html VS Code-style workbench', () => {
  it('ships activity rail, collapsible sidebar, file preview pane and collapsible modal banner', () => {
    assert.ok(HTML.includes('class="activity-rail"'), 'activity rail');
    assert.ok(HTML.includes('id="sidebar"'), 'sidebar');
    assert.ok(HTML.includes('id="side-body"'), 'sidebar body');
    assert.ok(HTML.includes('id="pane-files"'), 'file preview pane');
    assert.ok(HTML.includes('id="file-preview"'), 'file preview element');
    assert.ok(HTML.includes('id="mb-toggle"'), 'modal banner collapse toggle');
    assert.ok(HTML.includes('grid-area: banner'), 'banner is a grid row, not a sticky overlay');
    assert.ok(HTML.includes('no-sidebar'), 'sidebar collapse class');
    assert.ok(HTML.includes('class="approval-overlay"'), 'approval overlay');
    assert.ok(HTML.includes('role="alertdialog"'), 'approval overlay is modal');
    assert.ok(HTML.indexOf('id="approvals-mount"') > HTML.indexOf('</main>'), 'approval mount lives outside the panes');
    assert.ok(HTML.includes("mount.classList.add('open')"), 'approval overlay opens on pending approval');
    assert.ok(HTML.includes('/api/agent/files'), 'file browser API');
    assert.ok(HTML.includes('setViewFavicon'), 'per-view favicon');
    assert.ok(HTML.includes("e.key === 'b'"), 'Ctrl+B sidebar toggle');
    assert.ok(HTML.includes('function setSidebarCollapsed'), 'single sidebar collapse helper');
    assert.ok(HTML.includes('if (view === currentView)'), 'clicking active rail icon toggles sidebar collapse');
    assert.ok(HTML.includes('id="brand-toggle-sidebar"'), 'header shield/brand icon toggles sidebar collapse');
    assert.ok(HTML.includes('function setModalBannerCollapsed'), 'single model banner collapse helper');
    assert.ok(HTML.includes('function toggleModalBanner'), 'model banner toggle');
    assert.ok(HTML.includes('aria-expanded'), 'collapse buttons expose aria-expanded');
    assert.ok(HTML.includes('grid-template-columns 180ms'), 'sidebar collapse animates');
  });

  it('toggles sidebar collapse when clicking the active activity-rail icon or header icon, and switches views when clicking another icon', () => {
    const scriptMatch = /<script>([\s\S]*?)<\/script>/.exec(HTML);
    assert.ok(scriptMatch, 'agent.html script block');
    assert.ok(
      !HTML.includes('if (tabBtn) tabBtn.click()'),
      'switchView updates tabs directly without double-firing tabBtn.click()',
    );
    const appHtml = fs.readFileSync(path.join(HERE, '..', 'app.html'), 'utf8');
    assert.ok(
      appHtml.includes("if (view === S.view && view === 'inbox')") && appHtml.includes('toggleAppSidebar()'),
      'app.html active inbox rail icon also toggles sidebar collapse',
    );
  });

  it('keeps a single SSE feed and escapes sidebar file/session data', () => {
    assert.equal((HTML.match(/new EventSource\(/g) || []).length, 1);
    assert.ok(HTML.includes('${escHtml(e.name)}'), 'file names escaped');
    assert.ok(HTML.includes('${escHtml(s.id'), 'session ids escaped');
  });
});

describe('/api/agent/files (sandbox-jailed explorer)', () => {
  it('lists the workspace, previews files, hides .bfignore entries, and jails traversal', async () => {
    const iso = isolatedHome();
    let mon = null;
    let sess = null;
    try {
      fs.mkdirSync(path.join(iso.work, 'src'), { recursive: true });
      fs.writeFileSync(path.join(iso.work, 'src', 'hello.js'), 'export const hi = 1;\n');
      fs.writeFileSync(path.join(iso.work, 'README.md'), '# hi\n');
      fs.writeFileSync(path.join(iso.work, '.env'), 'SECRET=1\n');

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
      expect(st.workspace).toBeTruthy();

      const root = await (await fetch(`${mon.url}/api/agent/files`, { headers: mon.authHeaders })).json();
      expect(root.ok).toBe(true);
      expect(root.entries.some((e) => e.name === 'src' && e.type === 'dir')).toBe(true);
      expect(root.entries.some((e) => e.name === 'README.md')).toBe(true);
      expect(root.entries.some((e) => e.name === '.env')).toBe(false);

      const file = await (await fetch(`${mon.url}/api/agent/files?path=${encodeURIComponent('src/hello.js')}`, { headers: mon.authHeaders })).json();
      expect(file.ok).toBe(true);
      expect(file.text).toContain('export const hi');

      const traversal = await fetch(`${mon.url}/api/agent/files?path=${encodeURIComponent('../outside.txt')}`, { headers: mon.authHeaders });
      expect(traversal.status).toBe(400);

      const missing = await fetch(`${mon.url}/api/agent/files?path=${encodeURIComponent('nope.txt')}`, { headers: mon.authHeaders });
      expect(missing.status).toBe(404);
    } finally {
      await mon?.close();
      await sess?.teardown?.('test');
      iso.dispose();
    }
  });
});