import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const servePath = path.join(ROOT, 'serve.html');
const sv = fs.readFileSync(servePath, 'utf8');

const specStart = sv.indexOf('    <div class="card" id="live-spec-card">');
const synthStart = sv.indexOf('    <div class="card">\n      <h2>Synthesized Command Lines');
const lvStart = sv.indexOf('\nlet lvTrend = [];');
const oldProbeIdx = sv.indexOf('\n// Auto-detect `baffle --port` monitor API', lvStart);
const updIdx = sv.lastIndexOf('\nupdateAll();');
if (specStart < 0 || synthStart < 0 || lvStart < 0 || updIdx < 0) {
  throw new Error(`serve boundaries not found: spec=${specStart} synth=${synthStart} lv=${lvStart} upd=${updIdx}`);
}

let liveCards = sv.slice(specStart, synthStart);
let lvBlock = sv.slice(lvStart, oldProbeIdx > lvStart ? oldProbeIdx : updIdx);

// --- Add missing spec knobs (typicalP + reasoningEffort) to spec card HTML ---
const kpiMarker = '      <div class="kpi-grid" style="margin-bottom:10px;">';
const kpiIdx = liveCards.indexOf(kpiMarker);
if (kpiIdx < 0) throw new Error('spec kpi marker not found');
const newCtrls =
  '        <div class="ctrl">\n' +
  '          <label>Typical-P <b id="lv-lbl-typ">1.00</b></label>\n' +
  '          <input type="range" id="lv-typ" min="0.10" max="1.00" step="0.02" value="1.00" />\n' +
  '        </div>\n' +
  '        <div class="ctrl">\n' +
  '          <label>Reasoning Effort <b id="lv-lbl-eff">auto</b></label>\n' +
  '          <select id="lv-effort">\n' +
  '            <option value="auto">auto (model default)</option>\n' +
  '            <option value="none">none (:nocot)</option>\n' +
  '            <option value="low">low</option>\n' +
  '            <option value="medium">medium</option>\n' +
  '            <option value="high">high</option>\n' +
  '            <option value="xhigh">xhigh</option>\n' +
  '            <option value="minimal">minimal</option>\n' +
  '          </select>\n' +
  '        </div>\n';
liveCards = liveCards.slice(0, kpiIdx) + newCtrls + liveCards.slice(kpiIdx);

// --- Patch lv JS for typicalP + reasoningEffort ---
const repSync = "  setR('lv-rep', 'lv-lbl-rep', eff.repetitionPenalty ?? 1.0, (v) => Number(v).toFixed(2));";
if (!lvBlock.includes(repSync)) throw new Error('rep sync not found');
lvBlock = lvBlock.replace(
  repSync,
  repSync +
    "\n  setR('lv-typ', 'lv-lbl-typ', eff.typicalP, (v) => Number(v).toFixed(2));" +
    "\n  const effEl = document.getElementById('lv-effort');" +
    "\n  if (effEl && eff.reasoningEffort != null) effEl.value = eff.reasoningEffort;" +
    "\n  const effLb = document.getElementById('lv-lbl-eff');" +
    "\n  if (effLb && eff.reasoningEffort != null) effLb.textContent = eff.reasoningEffort;",
);
const pushBody = "      repetitionPenalty: Number(document.getElementById('lv-rep').value),";
if (!lvBlock.includes(pushBody)) throw new Error('push body not found');
lvBlock = lvBlock.replace(
  pushBody,
  pushBody +
    "\n      typicalP: Number(document.getElementById('lv-typ').value)," +
    "\n      reasoningEffort: document.getElementById('lv-effort')?.value || 'auto',",
);
const sliderArr = "   ['lv-rep', 'lv-lbl-rep', (v) => Number(v).toFixed(2)]].forEach";
if (!lvBlock.includes(sliderArr)) throw new Error('slider array not found');
lvBlock = lvBlock.replace(
  sliderArr,
  "   ['lv-rep', 'lv-lbl-rep', (v) => Number(v).toFixed(2)],\n   ['lv-typ', 'lv-lbl-typ', (v) => Number(v).toFixed(2)]].forEach",
);
const presetMarker = "  document.querySelectorAll('.live-preset-btn').forEach";
if (!lvBlock.includes(presetMarker)) throw new Error('preset marker not found');
lvBlock = lvBlock.replace(
  presetMarker,
  "  const effSel = document.getElementById('lv-effort');\n" +
    "  if (effSel) effSel.addEventListener('change', () => { const lb = document.getElementById('lv-lbl-eff'); if (lb) lb.textContent = effSel.value; lvPushSpec({ reasoningEffort: effSel.value }); });\n\n" +
    presetMarker,
);

// --- Slim probe for serve.html: forge jobs only (configurator LoRA detection) ---
const slimProbe =
  '\n// Configurator-only probe: populate Forge LoRA datalist from local jobs (no live telemetry).\n' +
  '(async function probeForgeJobs() {\n' +
  "  if (location.protocol === 'file:') return;\n" +
  '  try {\n' +
  "    const jobsRes = await fetch('/api/forge/jobs');\n" +
  '    if (!jobsRes.ok) return;\n' +
  '    const { jobs = [] } = await jobsRes.json();\n' +
  "    const dl = document.getElementById('lora-list');\n" +
  "    const seen = new Set(['inkling2_26b_bf_ops_v2', 'ripple65b_bf_ops_v1', 'ripple65b_think_v1', 'arex2_27b_bf_ops_v1', 'qwen38_27b_bf_ops_v1']);\n" +
  '    jobs.forEach((j) => {\n' +
  "      if (j.adapterName && !seen.has(j.adapterName)) { seen.add(j.adapterName); const opt = document.createElement('option'); opt.value = j.adapterName; dl.appendChild(opt); }\n" +
  '    });\n' +
  "    if (jobs.length) document.getElementById('lbl-lora-src').textContent = jobs.length + ' local runs found';\n" +
  '  } catch { /* static fallback */ }\n' +
  '})();';

let newServe = sv.slice(0, specStart) + sv.slice(synthStart, lvStart) + slimProbe + sv.slice(updIdx);
newServe = newServe.replace(
  'Static Mode (`baffle --port` not detected)',
  'Static Configurator (no live worker required)',
);

// --- Build monitor.html ---
const headEnd = sv.indexOf('</head>') + 7;
let head = sv.slice(0, headEnd);
head = head.replace(
  '<title>Baffle Serve — Ephemeral Modal Launchpad &amp; vLLM Command Synthesizer</title>',
  '<title>Modal — Live Modal Telemetry &amp; Speculation Control</title>',
);
head = head.replace(/<link rel="icon"[^>]*>/, '<link rel="icon" type="image/svg+xml" href="/modal.svg" />');
const headerHtml =
  '<body>\n\n<header>\n' +
  '  <div class="brand">\n' +
  '    <h1>Modal — Live Modal Telemetry</h1>\n' +
  '    <span class="badge">Live Worker · E2EE /e2ee/telemetry</span>\n' +
  '    <span class="badge offline" id="mon-badge">Waiting for live worker (`baffle --port`)</span>\n' +
  '  </div>\n' +
  '  <nav>\n' +
  '    <a href="agent.html">🤖 Agent GUI</a>\n' +
  '    <a href="app.html">🏠 Home App</a>\n' +
  '    <a href="serve.html">① Serve Configurator</a>\n' +
  '    <a href="monitor.html" class="current"><img class="nav-icon" src="/modal.svg" alt=""> Modal</a>\n' +
  '    <a href="lab.html">② Theory &amp; Hardware Replay Lab</a>\n' +
  '    <a href="forge.html">③ Forge LoRA Workbench</a>\n' +
  '    <a href="sip.html">④ SIP Shield &amp; Switchboard</a>\n' +
  '    <a href="template.html">⑤ Chat Templates</a>\n' +
  '  </nav>\n</header>\n\n<main style="grid-template-columns:1fr;max-width:1100px;">\n  <div>\n';

const monitorProbe =
  '\n// Monitor-only probe: fetch live status, seed trend/logs, bind engine controls.\n' +
  '(async function probeLocalMonitor() {\n' +
  "  if (location.protocol === 'file:') return;\n" +
  '  try {\n' +
  "    const stRes = await fetch('/api/monitor/status');\n" +
  '    if (!stRes.ok) return;\n' +
  '    const st = await stRes.json();\n' +
  "    const badge = document.getElementById('mon-badge');\n" +
  '    if (badge) {\n' +
  "      badge.className = 'badge live';\n" +
  "      const m = st.modal || {};\n" +
  "      badge.textContent = m.state === 'ready' ? '● Live Modal: ' + String(m.gpu || '').toUpperCase() + ' (' + (m.model || '') + ')' : '● Monitor Connected (' + location.host + ')';\n" +
  '    }\n' +
  '    initLiveSpecMonitor(st);\n' +
  "    if (Array.isArray(st.modalLogs)) st.modalLogs.forEach((l) => lvAppendLog(l.line));\n" +
  '    if (st.modal && st.modal.engineParams) lvSyncEngine(st.modal.engineParams, st.modal.maxModelLen);\n' +
  "    ['lv-util', 'lv-seqs', 'lv-batched', 'lv-ctx'].forEach((id) => {\n" +
  '      const el = document.getElementById(id);\n' +
  '      if (el) el.addEventListener(\'input\', () => {\n' +
  "        const lb = document.getElementById('lv-lbl-' + id.slice(3));\n" +
  "        if (lb) lb.textContent = id === 'lv-util' ? Number(el.value).toFixed(2) : id === 'lv-ctx' ? Number(el.value).toLocaleString() : el.value;\n" +
  '        clearTimeout(lvEngineDebounce);\n' +
  '        lvEngineDebounce = setTimeout(lvPushEngine, 250);\n' +
  '      });\n' +
  '    });\n' +
  "    ['lv-kvdt', 'lv-prefix-on', 'lv-eager'].forEach((id) => { const el = document.getElementById(id); if (el) el.addEventListener('change', lvPushEngine); });\n" +
  "    const applyBtn = document.getElementById('lv-apply-engine');\n" +
  '    if (applyBtn) applyBtn.addEventListener(\'click\', lvPushEngine);\n' +
  '  } catch { /* offline */ }\n' +
  '})();';

const monitorHtml =
  head + '\n' + headerHtml + liveCards + '  </div>\n</main>\n\n<script>\n' + lvBlock + monitorProbe + '\n</script>\n</body>\n</html>\n';

fs.writeFileSync(path.join(ROOT, 'monitor.html'), monitorHtml);
fs.writeFileSync(servePath, newServe);

// --- app.html: panel-card after serve panel ---
const appPath = path.join(ROOT, 'app.html');
const appT = fs.readFileSync(appPath, 'utf8');
if (!appT.includes('href="monitor.html"')) {
  const sIdx = appT.indexOf('href="serve.html"');
  const aEnd = appT.indexOf('</a>', sIdx);
  if (sIdx < 0 || aEnd < 0) throw new Error('app serve panel not found');
  const panel =
    '\n            <a href="monitor.html" style="text-decoration:none;color:inherit;">\n' +
    '              <div class="panel-card" style="margin:0;border-color:rgba(34,197,94,0.45);">\n' +
    '                <h2>📡 Live Modal Telemetry Monitor (`/monitor.html`)</h2>\n' +
    '                <p class="desc" style="margin:0;">Live E2EE GPU telemetry, speculation meta-params, engine params &amp; container logs.</p>\n' +
    '              </div>\n' +
    '            </a>';
  fs.writeFileSync(appPath, appT.slice(0, aEnd + 4) + panel + appT.slice(aEnd + 4));
}

// --- Verify ---
const checks = {
  serve_no_live_spec: !newServe.includes('live-spec-card'),
  serve_no_lvTrend: !newServe.includes('let lvTrend'),
  serve_no_initLive: !newServe.includes('initLiveSpecMonitor'),
  serve_no_api_modal: !newServe.includes('/api/modal'),
  serve_has_updateAll: newServe.includes('updateAll();'),
  serve_has_cmd: newServe.includes('id="cmd-baffle"'),
  serve_has_probeForgeJobs: newServe.includes('probeForgeJobs'),
  monitor_has_spec: monitorHtml.includes('id="live-spec-card"'),
  monitor_has_vllm: monitorHtml.includes('id="live-vllm-card"'),
  monitor_has_lvTrend: monitorHtml.includes('let lvTrend'),
  monitor_has_initLive: monitorHtml.includes('initLiveSpecMonitor'),
  monitor_has_typ: monitorHtml.includes('id="lv-typ"') && monitorHtml.includes('typicalP'),
  monitor_has_effort: monitorHtml.includes('id="lv-effort"') && monitorHtml.includes('reasoningEffort'),
  monitor_has_probe: monitorHtml.includes('probeLocalMonitor'),
};
const failed = Object.entries(checks).filter(([, v]) => !v).map(([k]) => k);
console.log(JSON.stringify({ monitorBytes: monitorHtml.length, serveBytes: newServe.length, liveCards: liveCards.length, lvBlock: lvBlock.length, checks, failed }, null, 2));
if (failed.length) process.exit(1);