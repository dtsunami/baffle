/**
 * Baffle Pocket — Offline iPhone Safari PWA Runtime (`src/ui/pocket/pocket.js`).
 *
 * Shares the EXACT pure-JS `dsss_chirp.js` (PSK-seeded Direct-Sequence Spread Spectrum +
 * Audio-LoRa Chirp Spread Spectrum) and `fountain_qr.js` (Luby-Transform rateless Fountain-QR)
 * modules with the desktop/Pi `baffle` CLI!
 *
 * Hardware hooks on iOS Safari:
 *   - Raw unprocessed microphone capture (`echoCancellation: false, noiseSuppression: false, autoGainControl: false`)
 *     so iOS DSP never strips DSSS chip noise or CSS chirps.
 *   - `AudioContext` 16 kHz / 48 kHz Float32 playback for acoustic key beaming.
 *   - `BarcodeDetector` (iOS 17+ WebKit native QR scanner) with canvas constellation renderer.
 *   - `crypto.subtle` (`PBKDF2-SHA256` 210,000 iterations + `AES-256-GCM`) local encrypted vault in `IndexedDB`.
 */
import { modulateDsss, demodulateDsss, modulateCss, demodulateCss, inspectPcmSignal, derivePrngState } from '/shared/dsss_chirp.js';
import { FountainEncoder, FountainDecoder, encodeQrMatrix } from '/shared/fountain_qr.js';
import jsQR from '/shared/jsqr.js';

// Register offline-forever Service Worker when running in a Secure Context (`https:` or `localhost`)
if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('/sw.js').catch(() => {});
}

// Surface 1-tap HTTPS upgrade + iOS CA helper if opened over plain LAN `http://`
if (!window.isSecureContext) {
  const banner = document.getElementById('iosSecureBanner');
  const httpsBtn = document.getElementById('btnOpenHttps');
  if (banner && httpsBtn) {
    httpsBtn.href = `https://${window.location.host}${window.location.pathname}`;
    banner.style.display = 'block';
  }
}

// ============================================================================
// 1. IndexedDB + WebCrypto Encrypted Pocket Store
// ============================================================================
const DB_NAME = 'baffle_pocket_db';
const DB_VER = 1;

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VER);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('kv')) db.createObjectStore('kv');
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('kv', 'readonly');
    const req = tx.objectStore('kv').get(key);
    req.onsuccess = () => resolve(req.result ?? null);
    req.onerror = () => reject(req.error);
  });
}

async function idbSet(key, val) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('kv', 'readwrite');
    tx.objectStore('kv').put(val, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function deriveAesKey(passphrase, saltBytes) {
  const baseKey = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(passphrase),
    'PBKDF2',
    false,
    ['deriveKey'],
  );
  return crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt: saltBytes, iterations: 210_000, hash: 'SHA-256' },
    baseKey,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt'],
  );
}

let ramKey = null;
let ramVaultEntries = {}; // slug -> secret
let carriedSessions = []; // [{sessionId, turns, symbols, rawBytesB64, importedAt}]

const logEl = document.getElementById('acousticLog');
function log(msg) {
  const ts = new Date().toLocaleTimeString();
  logEl.textContent = `[${ts}] ${msg}\n` + logEl.textContent.slice(0, 2400);
}

// ============================================================================
// 2. Tab Navigation, Deep-Link Mode (`?mode=...`) & Host Connection Beacon
// ============================================================================
function activateTab(tabId) {
  document.querySelectorAll('nav.tabbar button').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-pane').forEach((p) => {
    p.classList.toggle('active', p.id === tabId);
  });
}

document.querySelectorAll('nav.tabbar button').forEach((btn) => {
  btn.addEventListener('click', () => activateTab(btn.dataset.tab));
});

const urlMode = (new URLSearchParams(window.location.search).get('mode') || '').toLowerCase();
if (urlMode === 'fountain' || urlMode === 'qr') {
  activateTab('tab-optical');
} else if (urlMode === 'vault') {
  activateTab('tab-vault');
} else if (urlMode === 'pickup') {
  activateTab('tab-acoustic');
  const btn = document.getElementById('btnListenRx');
  btn?.focus?.();
  log('Connected to Rig A — tap "Acoustic Sync (Pickup / Listen)" above (& Allow Mic); Rig A will chirp as soon as your mic is live!');
} else if (urlMode === 'dropoff') {
  activateTab('tab-acoustic');
  const btn = document.getElementById('btnDropoffSync');
  btn?.focus?.();
  log('Connected to Rig B — tap "Acoustic Dropoff to Rig B" above (& Allow Mic); Rig B will chirp as soon as your mic is live!');
}

// Notify host `baffle` TUI that Pocket is open on the phone so `/sync` auto-transitions from
// the onboarding QR straight into the Fountain stream or Acoustic chirp! (No-op when offline.)
fetch('/api/client-ready', {
  method: 'POST',
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify({
    mode: urlMode || 'default',
    secure: Boolean(window.isSecureContext),
    ua: navigator.userAgent || '',
  }),
}).catch(() => {});

const specCanvas = document.getElementById('spectrumCanvas');
const specCtx = specCanvas.getContext('2d');
let ringPhase = 0;
let activeEnergy = 0.08;

function drawConstellationRing() {
  const w = specCanvas.width;
  const h = specCanvas.height;
  const cx = w / 2;
  const cy = h / 2;
  specCtx.fillStyle = '#05080d';
  specCtx.fillRect(0, 0, w, h);

  ringPhase += 0.025 + activeEnergy * 0.12;
  const dots = 96;
  for (let i = 0; i < dots; i++) {
    const a = (i / dots) * Math.PI * 2 + ringPhase * (i % 2 === 0 ? 1 : -0.7);
    const wave = Math.sin(a * 6 + ringPhase * 3) * (8 + activeEnergy * 28);
    const r = (i % 3 === 0 ? 96 : i % 3 === 1 ? 76 : 112) + wave;
    const x = cx + Math.cos(a) * r;
    const y = cy + Math.sin(a) * r;
    specCtx.fillStyle = i % 2 === 0 ? 'rgba(34,211,238,0.85)' : 'rgba(168,85,247,0.8)';
    specCtx.beginPath();
    specCtx.arc(x, y, i % 4 === 0 ? 2.6 : 1.7, 0, Math.PI * 2);
    specCtx.fill();
  }

  specCtx.fillStyle = '#e2e8f0';
  specCtx.font = '600 12px -apple-system, sans-serif';
  specCtx.textAlign = 'center';
  specCtx.fillText(activeEnergy > 0.2 ? 'TRANSCEIVING SPREAD SPECTRUM' : 'READY · AIR-GAP COUPLER', cx, cy + 4);
  activeEnergy = Math.max(0.08, activeEnergy * 0.95);
  requestAnimationFrame(drawConstellationRing);
}
requestAnimationFrame(drawConstellationRing);

// ============================================================================
// 3. Vault Unlock / Save / Wipe
// ============================================================================
const badge = document.getElementById('vaultBadge');
const vaultControls = document.getElementById('vaultControls');
const vaultList = document.getElementById('vaultList');
const sessionList = document.getElementById('sessionList');

function renderVaultList() {
  vaultList.innerHTML = '';
  for (const [slug, val] of Object.entries(ramVaultEntries)) {
    const li = document.createElement('li');
    li.innerHTML = `<span>@vault:${slug}</span><span style="color:var(--muted)">•••• (${val.length}c)</span>`;
    vaultList.appendChild(li);
  }
}

function renderSessionList() {
  sessionList.innerHTML = '';
  if (!carriedSessions.length) {
    sessionList.innerHTML = `<li style="color:var(--muted)">No carried sessions yet — scan a TUI Fountain-QR!</li>`;
    return;
  }
  for (const s of carriedSessions) {
    const li = document.createElement('li');
    const extra = s.sessionCount ? `${s.sessionCount} sess · ` : '';
    li.innerHTML = `<span>${s.tag}</span><span style="color:var(--cyan)">${extra}${s.bytes} B · ${s.importedAt}</span>`;
    sessionList.appendChild(li);
  }
  const cStat = document.getElementById('couplerStat');
  if (cStat) {
    const armed = carriedSessions.find((s) => s.oneTimeKeyHex);
    cStat.textContent = armed ? `Armed (${armed.sessionCount || 1} sess + Key)` : 'Idle';
  }
}

async function persistVault() {
  if (!ramKey) return;
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const pt = new TextEncoder().encode(JSON.stringify(ramVaultEntries));
  const ct = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, ramKey.key, pt);
  await idbSet('vault_v1', {
    salt: Array.from(ramKey.salt),
    iv: Array.from(iv),
    ct: Array.from(new Uint8Array(ct)),
  });
}

document.getElementById('btnUnlockVault').addEventListener('click', async () => {
  const pass = document.getElementById('vaultPass').value;
  if (!pass) return alert('Enter a passphrase');
  try {
    const existing = await idbGet('vault_v1');
    if (!existing) {
      const salt = crypto.getRandomValues(new Uint8Array(16));
      const key = await deriveAesKey(pass, salt);
      ramKey = { key, salt };
      ramVaultEntries = {};
      await persistVault();
      log('Initialized new encrypted Pocket Vault (AES-256-GCM + PBKDF2).');
    } else {
      const salt = new Uint8Array(existing.salt);
      const key = await deriveAesKey(pass, salt);
      const pt = await crypto.subtle.decrypt(
        { name: 'AES-GCM', iv: new Uint8Array(existing.iv) },
        key,
        new Uint8Array(existing.ct),
      );
      ramKey = { key, salt };
      ramVaultEntries = JSON.parse(new TextDecoder().decode(pt));
      log(`Unlocked Pocket Vault (${Object.keys(ramVaultEntries).length} entries).`);
    }
    carriedSessions = (await idbGet('sessions_v1')) || [];
    badge.textContent = 'Vault Unlocked';
    badge.classList.remove('locked');
    vaultControls.style.display = 'block';
    document.getElementById('vaultPass').value = '';
    renderVaultList();
    renderSessionList();
  } catch {
    alert('Wrong passphrase or corrupted vault');
  }
});

document.getElementById('btnSaveSecret').addEventListener('click', async () => {
  const slug = document.getElementById('newSlug').value.trim().replace(/^@vault:/, '');
  const secret = document.getElementById('newSecret').value;
  if (!slug || !secret) return;
  ramVaultEntries[slug] = secret;
  await persistVault();
  document.getElementById('newSlug').value = '';
  document.getElementById('newSecret').value = '';
  renderVaultList();
  log(`Saved @vault:${slug} to encrypted OPFS/IndexedDB store.`);
});

document.getElementById('btnLockVault').addEventListener('click', () => {
  ramKey = null;
  ramVaultEntries = {};
  badge.textContent = 'Vault Locked';
  badge.classList.add('locked');
  vaultControls.style.display = 'none';
  vaultList.innerHTML = '';
  log('Wiped decrypted keys from iPhone RAM.');
});

// ============================================================================
// 4. Acoustic Spread-Spectrum TX & RX + Two-Stage Walk-Across Coupler (`0xBF59`)
// ============================================================================
async function sha256PskBytes(pskText) {
  const txt = pskText.trim();
  if (/^[0-9a-fA-F]{64}$/.test(txt)) {
    const out = new Uint8Array(32);
    for (let i = 0; i < 32; i++) out[i] = parseInt(txt.slice(i * 2, i * 2 + 2), 16);
    return out;
  }
  const enc = new TextEncoder().encode(`baffle-modem-psk-v1:${txt}`);
  const hash = await crypto.subtle.digest('SHA-256', enc);
  return new Uint8Array(hash);
}

function bytesToHex(u8) {
  return Array.from(u8, (b) => b.toString(16).padStart(2, '0')).join('');
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function bytesToBase64(u8) {
  let bin = '';
  const step = 0x8000;
  for (let i = 0; i < u8.length; i += step) {
    bin += String.fromCharCode(...u8.subarray(i, i + step));
  }
  return btoa(bin);
}

function base64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function hmacSha256Trunc11(pskBytes, dataBytes) {
  const key = await crypto.subtle.importKey('raw', pskBytes, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const sig = new Uint8Array(await crypto.subtle.sign('HMAC', key, dataBytes));
  return sig.subarray(0, 11);
}

async function unpackCouplerTicketWeb(buf, pskBytes) {
  if (buf.length !== 62 || buf[0] !== 0xbf || buf[1] !== 0x59) return null;
  const expected = await hmacSha256Trunc11(pskBytes, buf.subarray(0, 51));
  for (let i = 0; i < 11; i++) {
    if (expected[i] !== buf[51 + i]) throw new Error('Coupler Ticket HMAC mismatch (wrong PSK)');
  }
  const direction = buf[2];
  const port = (buf[3] << 8) | buf[4];
  const ip = `${buf[5]}.${buf[6]}.${buf[7]}.${buf[8]}`;
  const dropIdHex = bytesToHex(buf.subarray(9, 17));
  const oneTimeKey = buf.subarray(17, 49);
  const sessionCount = (buf[49] << 8) | buf[50];
  // Match current page scheme (`https:` on iPhone PWA vs `http:` on localhost) so Safari never
  // blocks LAN coupler pulls/pushes as Mixed Content — `pocket_server.js` speaks both on the same port!
  const scheme = window.location?.protocol === 'https:' ? 'https' : 'http';
  return {
    direction,
    ip,
    port,
    dropIdHex,
    url: `${scheme}://${ip}:${port}/api/coupler/${dropIdHex}`,
    oneTimeKey,
    sessionCount,
  };
}

async function packCouplerTicketWeb({ direction = 2, ip = '0.0.0.0', port = 0, dropIdHex, oneTimeKey, sessionCount = 0, pskBytes }) {
  const out = new Uint8Array(62);
  out[0] = 0xbf;
  out[1] = 0x59;
  out[2] = direction & 0xff;
  out[3] = (port >> 8) & 0xff;
  out[4] = port & 0xff;
  const octs = ip.split('.').map((x) => Number(x) & 0xff);
  out[5] = octs[0] || 0;
  out[6] = octs[1] || 0;
  out[7] = octs[2] || 0;
  out[8] = octs[3] || 0;
  out.set(hexToBytes(dropIdHex), 9);
  out.set(oneTimeKey, 17);
  out[49] = (sessionCount >> 8) & 0xff;
  out[50] = sessionCount & 0xff;
  const mac = await hmacSha256Trunc11(pskBytes, out.subarray(0, 51));
  out.set(mac, 51);
  return out;
}

/**
 * Non-secret 4-hex-char fingerprint of PSK so Rig & Phone logs immediately catch PSK typos
 * (e.g. Rig unlocked vault has `@vault:sync/psk` while Phone still has default `baffle-pocket-sync`)
 * without ever revealing or transmitting the PSK!
 */
function pskFingerprint4(pskStr) {
  const st = derivePrngState(String(pskStr || '').trim(), 'baffle-psk-diag-v1');
  return (st[0] & 0xffff).toString(16).padStart(4, '0');
}

function postAcousticDiag(payload) {
  fetch('/api/acoustic-diag', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

/**
 * Downsample arbitrary browser `AudioContext` capture rate (48 kHz / 44.1 kHz on iOS Safari)
 * to 16 kHz WITH an anti-aliasing FIR low-pass prefilter (`fc < 8 kHz`).
 * Without anti-aliasing, ultrasonic room noise & speaker harmonics in `8..24 kHz` fold directly
 * onto the 3 kHz DSSS carrier (`16k - 13k = 3k`, `32k - 29k = 3k`) and crush despreading SNR!
 */
function resampleTo16k(pcm, srcRate) {
  if (!srcRate || srcRate === 16000) return pcm;
  const ratio = srcRate / 16000;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Int16Array(outLen);
  const halfSpan = Math.max(1, Math.ceil(ratio * 0.5));

  for (let i = 0; i < outLen; i++) {
    const center = i * ratio;
    if (ratio <= 1.05) {
      const idx = Math.floor(center);
      const frac = center - idx;
      const a = pcm[idx] || 0;
      const b = pcm[Math.min(pcm.length - 1, idx + 1)] || 0;
      out[i] = Math.round(a + (b - a) * frac);
    } else {
      const cIdx = Math.round(center);
      let acc = 0;
      let wSum = 0;
      const tapRadius = halfSpan * 2;
      for (let k = -tapRadius; k <= tapRadius; k++) {
        const j = cIdx + k;
        if (j < 0 || j >= pcm.length) continue;
        const dist = Math.abs(j - center) / ratio;
        if (dist >= 1.5) continue;
        const w = 1.5 - dist;
        acc += pcm[j] * w;
        wSum += w;
      }
      out[i] = wSum > 0 ? Math.max(-32768, Math.min(32767, Math.round(acc / wSum))) : 0;
    }
  }
  return out;
}

async function playAcousticPayload(payloadBytes, mode, pskStr) {
  const cleanPsk = String(pskStr || 'baffle-pocket-sync').trim();
  const mod =
    mode === 'dsss'
      ? modulateDsss(payloadBytes, { psk: cleanPsk, sampleRate: 16000, amplitude: 18000 })
      : modulateCss(payloadBytes, { sampleRate: 16000 });
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  let ctx;
  try {
    ctx = new AudioCtx({ sampleRate: 16000 });
  } catch {
    ctx = new AudioCtx();
  }
  if (ctx.state === 'suspended') await ctx.resume();
  const buf = ctx.createBuffer(1, mod.pcm.length, 16000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < mod.pcm.length; i++) ch[i] = mod.pcm[i] / 32768;
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  activeEnergy = 0.95;
  await new Promise((resolve) => {
    src.onended = () => {
      ctx.close().catch(() => {});
      resolve();
    };
    src.start();
  });
  return mod;
}

async function listenAcousticWindow(durationMs, mode, pskStr, { role = 'rx' } = {}) {
  const cleanPsk = String(pskStr || 'baffle-pocket-sync').trim();
  const pskTag = pskFingerprint4(cleanPsk);
  const couplerStatEl = document.getElementById('couplerStat');
  if (couplerStatEl) couplerStatEl.textContent = 'Requesting Mic…';

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 1,
    },
  });
  const track = stream.getAudioTracks()[0];
  const trackLabel = track?.label || 'default-mic';
  const trackSettings = track?.getSettings?.() || {};

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  let ctx;
  try {
    ctx = new AudioCtx({ sampleRate: 16000 });
  } catch {
    ctx = new AudioCtx();
  }
  if (ctx.state === 'suspended') await ctx.resume();

  const actualRate = ctx.sampleRate || 16000;
  const source = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  // Route ScriptProcessor through a 0-gain sink so live mic samples NEVER feed back out the phone speaker!
  const muteGain = ctx.createGain();
  muteGain.gain.value = 0;

  const chunks = [];
  activeEnergy = 0.85;

  let resolveFirstChunk;
  const firstChunkReady = new Promise((r) => {
    resolveFirstChunk = r;
  });
  let sawFirst = false;
  let nonZeroCallbacks = 0;

  proc.onaudioprocess = (e) => {
    const input = e.inputBuffer.getChannelData(0);
    const pcm = new Int16Array(input.length);
    let chunkPeak = 0;
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-32768, Math.min(32767, Math.round(input[i] * 32767)));
      pcm[i] = s;
      const a = s < 0 ? -s : s;
      if (a > chunkPeak) chunkPeak = a;
    }
    if (chunkPeak > 2) nonZeroCallbacks++;
    chunks.push(pcm);
    activeEnergy = Math.min(1, 0.35 + (chunkPeak / 16384) * 0.65);
    if (!sawFirst) {
      sawFirst = true;
      resolveFirstChunk();
    }
  };

  source.connect(proc);
  proc.connect(muteGain);
  muteGain.connect(ctx.destination);

  // Wait up to 2.5s for hardware ADC to stream its first PCM callback (post-permission modal!)
  await Promise.race([firstChunkReady, new Promise((r) => setTimeout(r, 2500))]);
  log(
    `Mic live (${actualRate}Hz, mic="${trackLabel}"${trackSettings.echoCancellation ? ', AEC=ON!' : ''}, psk#${pskTag}) — listening ${(durationMs / 1000).toFixed(1)}s…`,
  );
  if (couplerStatEl) couplerStatEl.textContent = `Listening (${(durationMs / 1000).toFixed(1)}s)…`;
  fetch('/api/mic-listening', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ role, sampleRate: actualRate, trackLabel, pskTag }),
  }).catch(() => {});

  const midCheckTimer = setTimeout(() => {
    let midPeak = 0;
    for (let i = Math.max(0, chunks.length - 8); i < chunks.length; i++) {
      const c = chunks[i];
      for (let j = 0; j < c.length; j++) {
        const a = c[j] < 0 ? -c[j] : c[j];
        if (a > midPeak) midPeak = a;
      }
    }
    const midDb = midPeak > 0 ? Math.round(20 * Math.log10(midPeak / 32768) * 10) / 10 : -100;
    if (couplerStatEl) couplerStatEl.textContent = `Listening (${midDb} dBFS)…`;
  }, 2500);

  await new Promise((r) => setTimeout(r, durationMs));
  clearTimeout(midCheckTimer);

  proc.disconnect();
  muteGain.disconnect();
  source.disconnect();
  stream.getTracks().forEach((t) => t.stop());
  await ctx.close();
  if (couplerStatEl) couplerStatEl.textContent = 'Decoding…';

  const total = chunks.reduce((s, c) => s + c.length, 0);
  const fullPcm = new Int16Array(total);
  let off = 0;
  for (const c of chunks) {
    fullPcm.set(c, off);
    off += c.length;
  }
  const rawStats = inspectPcmSignal(fullPcm, actualRate);
  const pcm16k = resampleTo16k(fullPcm, actualRate);

  try {
    const res =
      mode === 'dsss'
        ? demodulateDsss(pcm16k, { psk: cleanPsk, sampleRate: 16000 })
        : demodulateCss(pcm16k, { sampleRate: 16000 });
    const d = res.diag || {};
    log(
      `RX DSP lock: lock@${d.lockOffsetMs ?? '?'}ms · corr=${d.peakToMeanDb ?? '?'}dB · skew=${d.skewPpm ?? 0}ppm · fecFixed=${d.rsCorrectedBytes ?? 0}B · mic=${rawStats.dbfs}dBFS (peak=${rawStats.peak})`,
    );
    postAcousticDiag({
      event: 'rx_ok',
      role,
      mode,
      pskTag,
      actualRate,
      trackLabel,
      callbacks: chunks.length,
      nonZeroCallbacks,
      rawStats,
      diag: res.diag || null,
    });
    return res;
  } catch (err) {
    const d = err.diag || {};
    log(
      `RX diag: mic=${rawStats.dbfs}dBFS (peak=${rawStats.peak}, dur=${rawStats.durationMs}ms @ ${actualRate}Hz, cb=${chunks.length}) · ` +
        `codeMatch=${d.pilotCodeMatchPct ?? '?'}% · corr=${d.peakToMeanDb ?? '?'}dB @ ${d.bestStartMs ?? '?'}ms · magicDist=${d.closestMagicHamming ?? '?'}/32 · psk#${pskTag}`,
    );
    postAcousticDiag({
      event: 'rx_fail',
      role,
      mode,
      pskTag,
      actualRate,
      trackLabel,
      callbacks: chunks.length,
      nonZeroCallbacks,
      rawStats,
      error: err.message,
      diag: err.diag || null,
    });
    throw err;
  }
}

document.getElementById('btnChirpTx').addEventListener('click', async () => {
  try {
    const mode = document.getElementById('acousticMode').value;
    const pskStr = document.getElementById('acousticPsk').value || 'baffle-pocket-sync';

    const payloadObj = {
      t: 'pocket_keyring',
      ts: Math.floor(Date.now() / 1000),
      vault: ramVaultEntries,
    };
    const payloadBytes = new TextEncoder().encode(JSON.stringify(payloadObj));
    log(`Beaming ${payloadBytes.length}B keyring via ${mode.toUpperCase()}…`);
    const mod = await playAcousticPayload(payloadBytes, mode, pskStr);
    log(`✓ Keyring beamed (${mod.durationMs}ms).`);
  } catch (err) {
    log(`TX error: ${err.message}`);
  }
});

// Step 1 on Rig A: Listen for `0xBF59` Acoustic Coupler Pickup Ticket -> store 256-bit key in Phone + pull encrypted archive!
document.getElementById('btnListenRx').addEventListener('click', async () => {
  const couplerStatEl = document.getElementById('couplerStat');
  try {
    const mode = document.getElementById('acousticMode').value;
    const pskStr = document.getElementById('acousticPsk').value || 'baffle-pocket-sync';
    const pskBytes = await sha256PskBytes(pskStr);

    log(`Opening mic (allow permission if prompted) — Rig A will chirp once mic is live (10.5s window)…`);
    const res = await listenAcousticWindow(10500, mode, pskStr, { role: 'pickup' });

    // Check if this is a 62-byte `0xBF59` Two-Stage Acoustic Coupler Ticket!
    if (res.payload.length === 62 && res.payload[0] === 0xbf && res.payload[1] === 0x59) {
      const ticket = await unpackCouplerTicketWeb(res.payload, pskBytes);
      if (ticket.direction === 1) {
        log(`✓ Acoustic Key Captured! Pulling encrypted fleet archive (${ticket.sessionCount} sessions) from ${ticket.ip}:${ticket.port}…`);
        const httpRes = await fetch(ticket.url);
        if (!httpRes.ok) throw new Error(`Coupler HTTP ${httpRes.status}`);
        const encBuf = new Uint8Array(await httpRes.arrayBuffer());
        const entry = {
          tag: `fleet-${ticket.dropIdHex.slice(0, 8)}`,
          bytes: encBuf.length,
          sessionCount: ticket.sessionCount,
          dropIdHex: ticket.dropIdHex,
          oneTimeKeyHex: bytesToHex(ticket.oneTimeKey),
          rawBytesB64: bytesToBase64(encBuf),
          importedAt: new Date().toLocaleTimeString(),
        };
        carriedSessions = [entry, ...carriedSessions.slice(0, 9)];
        await idbSet('sessions_v1', carriedSessions);
        renderSessionList();
        if (couplerStatEl) couplerStatEl.textContent = `Armed (${ticket.sessionCount} sessions)`;
        log(`✓ ARMED! Stored ${ticket.sessionCount} encrypted sessions (${encBuf.length} B) + 256-bit key in Phone. Walk to Rig B & tap "Acoustic Dropoff"!`);
        return;
      }
    }

    if (couplerStatEl) couplerStatEl.textContent = 'Decoded';
    const text = new TextDecoder().decode(res.payload);
    log(`DECODED (${res.payload.length}B, CRC OK): ${text.slice(0, 180)}`);
  } catch (err) {
    if (couplerStatEl) couplerStatEl.textContent = 'Retry Listen';
    log(`Acoustic Sync RX note: ${err.message} (Tap "Acoustic Sync (Pickup / Listen)" again to trigger re-chirp)`);
  }
});

// Step 2 on Rig B: Walk up to Rig B running `/sync dropoff`, tap once:
//   1. Opens mic -> notifies `/api/mic-listening` -> listens 7.5s for Rig B's `0xBF59` beacon (`ip:port` + `dropIdHex`).
//   2. POSTs the carried AES-256-GCM ciphertext (`0xBF5A`) to Rig B's coupler over LAN/WireGuard in <100ms.
//   3. Chirps the stored 256-bit `oneTimeKey` over room audio into Rig B's mic so the key NEVER crosses Wi-Fi!
document.getElementById('btnDropoffSync').addEventListener('click', async () => {
  const couplerStatEl = document.getElementById('couplerStat');
  try {
    const armed = carriedSessions.find((s) => s.oneTimeKeyHex && s.rawBytesB64);
    if (!armed) {
      log('No armed fleet bundle in Pocket — run Acoustic Sync (Pickup) at Rig A first!');
      return;
    }
    const mode = document.getElementById('acousticMode').value;
    const pskStr = document.getElementById('acousticPsk').value || 'baffle-pocket-sync';
    const pskBytes = await sha256PskBytes(pskStr);

    log(`Opening mic — Rig B will chirp dropoff beacon once mic is live (10.5s window)…`);
    const rx = await listenAcousticWindow(10500, mode, pskStr, { role: 'dropoff' });
    const beacon = await unpackCouplerTicketWeb(rx.payload, pskBytes);
    if (!beacon || beacon.direction !== 2) {
      throw new Error('Did not hear a Rig B dropoff beacon (run `/sync dropoff` on Rig B)');
    }

    const encBytes = base64ToBytes(armed.rawBytesB64);
    log(`Heard Rig B (${beacon.ip}:${beacon.port})! Uploading ${encBytes.length}B ciphertext…`);
    const upRes = await fetch(beacon.url, {
      method: 'POST',
      headers: { 'content-type': 'application/octet-stream' },
      body: encBytes,
    });
    if (!upRes.ok) throw new Error(`Upload HTTP ${upRes.status}`);

    await new Promise((r) => setTimeout(r, 450)); // Let Rig B open its mic recorder cleanly
    const keyTicket = await packCouplerTicketWeb({
      direction: 2,
      ip: beacon.ip,
      port: beacon.port,
      dropIdHex: beacon.dropIdHex,
      oneTimeKey: hexToBytes(armed.oneTimeKeyHex),
      sessionCount: armed.sessionCount || 1,
      pskBytes,
    });
    if (couplerStatEl) couplerStatEl.textContent = 'Chirping Key…';
    log(`Chirping 256-bit decryption key over room audio to Rig B…`);
    await playAcousticPayload(keyTicket, mode, pskStr);
    if (couplerStatEl) couplerStatEl.textContent = 'Dropoff Complete';
    log(`✓ DROPOFF COMPLETE! ${armed.sessionCount || 1} sessions unlocked on Rig B.`);
  } catch (err) {
    if (couplerStatEl) couplerStatEl.textContent = 'Retry Dropoff';
    log(`Dropoff error: ${err.message}`);
  }
});

// ============================================================================
// 5. Fountain-QR Camera Scanner & Animated Emitter
// ============================================================================
const fountainDecoder = new FountainDecoder();
let scanStream = null;
let scanRaf = null;

const videoEl = document.getElementById('qrVideo');
const statEl = document.getElementById('fountainStat');
const progEl = document.getElementById('fountainProgress');
const diagEl = document.getElementById('fountainScanDiag');

// Wire `x-safari-http://<host>/ca.crt` so tapping from Chrome on iOS launches Safari's profile installer!
const safariCaEl = document.getElementById('linkSafariCa');
if (safariCaEl && window.location?.host) {
  safariCaEl.href = `x-safari-http://${window.location.host}/ca.crt`;
}

let scannedFrames = 0;
let matchedDroplets = 0;

async function handleScannedDroplet(text) {
  try {
    matchedDroplets++;
    const status = fountainDecoder.ingest(text);
    const pct = Math.round(status.progress * 100);
    statEl.textContent = `${status.solved} / ${status.total} slices (${pct}%)`;
    progEl.style.width = `${pct}%`;

    if (status.done && status.data) {
      const doneTag = fountainDecoder.tag;
      const doneLen = status.data.length;
      stopCameraScan();
      if (diagEl) {
        diagEl.textContent = `✓ 100% COMPLETE — ${doneLen} encrypted bytes reassembled & saved!`;
      }
      const b64 = btoa(String.fromCharCode(...status.data));
      const entry = {
        tag: `session-${doneTag}`,
        bytes: doneLen,
        rawBytesB64: b64,
        importedAt: new Date().toLocaleTimeString(),
      };
      carriedSessions = [entry, ...carriedSessions.slice(0, 19)];
      await idbSet('sessions_v1', carriedSessions);
      renderSessionList();
      log(`Fountain-QR transfer 100% COMPLETE (${doneLen} encrypted bytes stored)!`);
      fetch('/api/fountain-complete', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ tag: doneTag, bytes: doneLen }),
      }).catch(() => {});
      fountainDecoder.reset();
    }
  } catch (err) {
    log(`QR frame note: ${err.message}`);
  }
}

document.getElementById('btnIngestDroplet').addEventListener('click', () => {
  const val = document.getElementById('manualDroplet').value.trim();
  if (val) {
    handleScannedDroplet(val);
    document.getElementById('manualDroplet').value = '';
  }
});

function stopCameraScan() {
  if (scanRaf) cancelAnimationFrame(scanRaf);
  scanRaf = null;
  if (scanStream) {
    scanStream.getTracks().forEach((t) => t.stop());
    scanStream = null;
  }
  videoEl.style.display = 'none';
}

document.getElementById('btnScanStop').addEventListener('click', stopCameraScan);

async function resolveNativeQrDetector() {
  if (!('BarcodeDetector' in window)) return null;
  try {
    if (typeof window.BarcodeDetector.getSupportedFormats === 'function') {
      const fmts = await window.BarcodeDetector.getSupportedFormats();
      if (!fmts.includes('qr_code')) return null;
    }
    return new window.BarcodeDetector({ formats: ['qr_code'] });
  } catch {
    return null;
  }
}

const qrFrameCanvas = document.createElement('canvas');
const qrFrameCtx = qrFrameCanvas.getContext('2d', { willReadFrequently: true });

/**
 * Draw either a crisp center crop (high pixels-per-QR-module at normal desk distance) or full
 * frame onto `qrFrameCanvas` and decode with `jsQR`.
 */
function decodeSourceWithJsQr(sourceEl, srcW, srcH, centerCrop = false) {
  if (!srcW || !srcH || typeof jsQR !== 'function') return null;
  let sx = 0;
  let sy = 0;
  let sw = srcW;
  let sh = srcH;
  if (centerCrop) {
    const side = Math.round(Math.min(srcW, srcH) * 0.78);
    sx = Math.round((srcW - side) / 2);
    sy = Math.round((srcH - side) / 2);
    sw = side;
    sh = side;
  }
  const maxDim = 800;
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const w = Math.max(1, Math.round(sw * scale));
  const h = Math.max(1, Math.round(sh * scale));
  if (qrFrameCanvas.width !== w || qrFrameCanvas.height !== h) {
    qrFrameCanvas.width = w;
    qrFrameCanvas.height = h;
  }
  qrFrameCtx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, w, h);
  const img = qrFrameCtx.getImageData(0, 0, w, h);
  const hit = jsQR(img.data, w, h, { inversionAttempts: 'attemptBoth' });
  return hit?.data || null;
}

document.getElementById('btnScanStart').addEventListener('click', async () => {
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API unavailable — tap "Open HTTPS Now" above so iOS enables camera access.');
    }
    fountainDecoder.reset();
    scannedFrames = 0;
    matchedDroplets = 0;
    progEl.style.width = '0%';
    statEl.textContent = '0 / ? slices';

    scanStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 960 },
      },
    });
    videoEl.srcObject = scanStream;
    videoEl.style.display = 'block';
    await videoEl.play();

    let detector = await resolveNativeQrDetector();
    log(`Camera active — scanning Fountain-QR via jsQR${detector ? ' + BarcodeDetector' : ''}…`);

    let busyTick = false;
    const tick = async () => {
      if (!scanStream) return;
      if (!busyTick && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
        busyTick = true;
        scannedFrames++;
        try {
          let found = null;
          // Alternate sharp center-square crop (2/3 of frames) & full-frame (1/3 of frames)
          const useCenter = scannedFrames % 3 !== 0;
          const jsHit = decodeSourceWithJsQr(videoEl, videoEl.videoWidth, videoEl.videoHeight, useCenter);
          if (jsHit?.startsWith('BF1:')) {
            found = jsHit;
          } else if (detector) {
            try {
              const codes = await detector.detect(qrFrameCanvas);
              for (const c of codes) {
                if (c.rawValue?.startsWith('BF1:')) {
                  found = c.rawValue;
                  break;
                }
              }
            } catch {
              detector = null; // Disable broken WebKit BarcodeDetector instead of starving loop
            }
          }
          if (found) {
            await handleScannedDroplet(found);
          }
          if (diagEl && scanStream) {
            diagEl.textContent =
              `Cam ${videoEl.videoWidth}×${videoEl.videoHeight} · frames:${scannedFrames} · hits:${matchedDroplets}` +
              (fountainDecoder.K ? ` · solved:${fountainDecoder.solved.size}/${fountainDecoder.K}` : '');
          }
        } catch {
          /* next frame */
        } finally {
          busyTick = false;
        }
      }
      if (scanStream) scanRaf = requestAnimationFrame(tick);
    };
    scanRaf = requestAnimationFrame(tick);
  } catch (err) {
    if (diagEl) diagEl.textContent = `Camera error: ${err.message}`;
    log(`Camera error: ${err.message}`);
  }
});

// Single-shot photo QR fallback (works even without live getUserMedia stream!)
const qrPhotoInput = document.getElementById('qrPhotoInput');
document.getElementById('btnScanPhoto')?.addEventListener('click', () => qrPhotoInput?.click());
qrPhotoInput?.addEventListener('change', (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const img = new Image();
  const objUrl = URL.createObjectURL(file);
  img.onload = async () => {
    URL.revokeObjectURL(objUrl);
    const raw = decodeSourceWithJsQr(img, img.naturalWidth, img.naturalHeight);
    if (raw?.startsWith('BF1:')) {
      await handleScannedDroplet(raw);
    } else {
      log(raw ? `Decoded non-BF1 QR: ${raw.slice(0, 80)}` : 'No QR found in photo — move closer to terminal.');
    }
    qrPhotoInput.value = '';
  };
  img.src = objUrl;
});

// Animated Fountain-QR + Radial Sync Ring Emitter on `#opticalCanvas`
const optCanvas = document.getElementById('opticalCanvas');
const optCtx = optCanvas.getContext('2d');
let emitTimer = null;

function drawQrAndConstellation(qr, ringStep) {
  const w = optCanvas.width;
  const h = optCanvas.height;
  optCtx.fillStyle = '#05080d';
  optCtx.fillRect(0, 0, w, h);

  // Outer Apple-style radial color sync ring
  const cx = w / 2;
  const cy = h / 2;
  for (let i = 0; i < 64; i++) {
    const ang = (i / 64) * Math.PI * 2 + ringStep * 0.08;
    optCtx.fillStyle = i % 2 === 0 ? '#22d3ee' : '#a855f7';
    optCtx.beginPath();
    optCtx.arc(cx + Math.cos(ang) * 146, cy + Math.sin(ang) * 146, 2.2, 0, Math.PI * 2);
    optCtx.fill();
  }

  // Crisp centered ISO 18004 QR matrix inside white quiet zone
  const quiet = 3;
  const totalMods = qr.size + quiet * 2;
  const boxPx = 216;
  const cell = boxPx / totalMods;
  const x0 = (w - boxPx) / 2;
  const y0 = (h - boxPx) / 2;

  optCtx.fillStyle = '#ffffff';
  optCtx.fillRect(x0, y0, boxPx, boxPx);
  optCtx.fillStyle = '#000000';
  for (let r = 0; r < qr.size; r++) {
    for (let c = 0; c < qr.size; c++) {
      if (qr.modules[r][c] === 1) {
        optCtx.fillRect(x0 + (c + quiet) * cell, y0 + (r + quiet) * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
  }
}

document.getElementById('btnEmitFountain').addEventListener('click', () => {
  if (emitTimer) clearInterval(emitTimer);
  const latest = carriedSessions[0];
  const bytes = latest
    ? Uint8Array.from(atob(latest.rawBytesB64), (c) => c.charCodeAt(0))
    : new TextEncoder().encode(JSON.stringify({ t: 'pocket_vault_export', vault: ramVaultEntries }));

  const enc = new FountainEncoder(bytes, { sliceBytes: 110 });
  let step = 0;
  emitTimer = setInterval(() => {
    const droplet = enc.nextDroplet();
    const qr = encodeQrMatrix(droplet);
    drawQrAndConstellation(qr, step++);
  }, 90);
});

document.getElementById('btnStopEmit').addEventListener('click', () => {
  if (emitTimer) clearInterval(emitTimer);
  emitTimer = null;
});

// Initial load of carried sessions metadata
idbGet('sessions_v1').then((list) => {
  carriedSessions = list || [];
  renderSessionList();
});