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
import {
  parseOtpAuthUri,
  serializeVaultTotpEntry,
  sanitizeTotpSlug,
  computeTotp,
  packAcousticTotpPacket,
  extractSmsVerificationCodes,
  formatTotpCodeDisplay,
} from '/shared/totp.js';
import jsQR from '/shared/jsqr.js';
import { sealToP256PublicKeyBrowser, parseUnlockQrPayload } from '/shared/phone_unlock.js';

// Evict stale v6..v10 Service Workers if WebKit's `swcd` daemon cannot update (e.g. before Root CA
// trust is enabled), then register the offline-forever Service Worker in Secure Contexts.
if ('serviceWorker' in navigator && window.isSecureContext) {
  (async () => {
    try {
      const regs = await navigator.serviceWorker.getRegistrations();
      for (const r of regs) {
        try {
          await r.update();
        } catch {
          await r.unregister().catch(() => {});
        }
      }
      await navigator.serviceWorker.register('/sw.js');
    } catch {
      /* Service Worker activates once Local Root CA is trusted on iOS */
    }
  })();
}

// Rewrite every `/ca.crt` anchor to plain `http://<host>/ca.crt` (or `x-safari-http://` on Chrome iOS)
// so tapping "Install iOS CA (.crt)" bypasses `https:` Service Workers and untrusted TLS completely!
if (window.location?.host) {
  const isIosChrome = /CriOS/i.test(navigator.userAgent || '');
  const caHref = isIosChrome
    ? `x-safari-http://${window.location.host}/ca.crt`
    : `http://${window.location.host}/ca.crt`;
  document.querySelectorAll('a[href="/ca.crt"], #linkSafariCa, #btnInstallCaAcoustic').forEach((el) => {
    el.setAttribute('href', caHref);
  });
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
let activeListenAbort = null;
let acousticBusy = false;

const logEl = document.getElementById('acousticLog');
function log(msg) {
  if (!logEl) return;
  const ts = new Date().toLocaleTimeString();
  logEl.textContent = `[${ts}] ${msg}\n` + logEl.textContent.slice(0, 2400);
}

// ============================================================================
// 1b. Clean Checkmark Stepper + Instant Tactile Button State Controller
// ============================================================================
function setStepState(elId, state, customLabel) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.classList.remove('done', 'active', 'fail');
  const chk = el.querySelector('.chk');
  const defaultNum = elId === 'stepHttps' ? '1' : elId === 'stepPickup' ? '2' : elId === 'stepUpload' ? '3' : '4';
  if (state === 'done') {
    el.classList.add('done');
    if (chk) chk.textContent = '✓';
  } else if (state === 'active') {
    el.classList.add('active');
    if (chk) chk.textContent = '●';
  } else if (state === 'fail') {
    el.classList.add('fail');
    if (chk) chk.textContent = '!';
  } else if (chk) {
    chk.textContent = defaultNum;
  }
  if (customLabel) {
    const spans = el.querySelectorAll('span');
    if (spans[1]) spans[1].textContent = customLabel;
  }
}

function setHeroStatus(kind, title, sub) {
  const hero = document.getElementById('statusHero');
  const icon = document.getElementById('statusHeroIcon');
  const tEl = document.getElementById('statusHeroTitle');
  const sEl = document.getElementById('statusHeroSub');
  if (!hero) return;
  hero.classList.remove('ok', 'busy', 'err');
  if (kind === 'ok') {
    hero.classList.add('ok');
    if (icon) icon.textContent = '✓';
  } else if (kind === 'busy') {
    hero.classList.add('busy');
    if (icon) icon.textContent = '◎';
  } else if (kind === 'err') {
    hero.classList.add('err');
    if (icon) icon.textContent = '!';
  } else if (icon) {
    icon.textContent = '●';
  }
  if (tEl && title) tEl.textContent = title;
  if (sEl && sub !== undefined) sEl.textContent = sub;
}

function setAcousticBusy(isBusy, activeBtnId = null, canCancel = false) {
  acousticBusy = isBusy;
  const bPickup = document.getElementById('btnListenRx');
  const bDropoff = document.getElementById('btnDropoffSync');
  const cancelRow = document.getElementById('cancelListenRow');
  for (const b of [bPickup, bDropoff]) {
    if (!b) continue;
    b.disabled = isBusy;
    b.classList.toggle('pulse-busy', isBusy && b.id === activeBtnId);
  }
  if (cancelRow) cancelRow.style.display = isBusy && canCancel ? 'flex' : 'none';
  if (!isBusy) {
    refreshButtonLabels();
  }
}

function refreshButtonLabels() {
  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  const bPickup = document.getElementById('btnListenRx');
  const bDropoff = document.getElementById('btnDropoffSync');
  const saveBtn = document.getElementById('btnSaveCarryFile');
  if (window.isSecureContext) {
    setStepState('stepHttps', 'done', '✓ HTTPS Ready');
  } else {
    setStepState('stepHttps', 'fail', 'Tap Open HTTPS');
  }
  if (armed) {
    const kb = Math.max(1, Math.round((armed.bytes || 0) / 1024));
    setStepState('stepPickup', 'done', `✓ ${armed.sessionCount || 1} Sess (${kb}KB)`);
    if (bPickup) bPickup.textContent = '✓ Re-Pickup (Rig A)';
    if (bDropoff) bDropoff.textContent = `2 · Dropoff ${armed.sessionCount || 1} Sess → Rig B`;
    if (saveBtn) saveBtn.style.display = 'inline-flex';
  } else {
    if (bPickup) bPickup.textContent = '1 · Pickup from Rig A';
    if (bDropoff) bDropoff.textContent = '2 · Dropoff to Rig B';
  }
}

document.getElementById('btnCancelListen')?.addEventListener('click', () => {
  if (activeListenAbort) {
    activeListenAbort.abort();
    activeListenAbort = null;
  }
});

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
} else if (urlMode === '2fa' || urlMode === 'totp' || urlMode === 'otp') {
  activateTab('tab-2fa');
} else if (urlMode === 'vault') {
  activateTab('tab-vault');
} else if (urlMode === 'pickup') {
  activateTab('tab-acoustic');
  const btn = document.getElementById('btnListenRx');
  btn?.focus?.();
  log('Connected to Rig A — tap "1 · Pickup from Rig A" above (& Allow Mic); Rig A will chirp as soon as your mic is live!');
} else if (urlMode === 'dropoff') {
  activateTab('tab-acoustic');
  const btn = document.getElementById('btnDropoffSync');
  btn?.focus?.();
  log('Connected to Rig B — tap "2 · Dropoff to Rig B" above (& Allow Mic); Rig B will chirp as soon as your mic is live!');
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
  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  if (cStat) {
    cStat.textContent = armed ? `✓ Armed (${armed.sessionCount || 1} sessions)` : 'Ready';
  }
  refreshButtonLabels();
  if (armed && !acousticBusy) {
    setHeroStatus(
      'ok',
      `✓ Armed with ${armed.sessionCount || 1} Encrypted Sessions`,
      `Run /sync dropoff on Rig B, tap "2 · Dropoff" below, then press Space on Rig B.`,
    );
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
    carriedSessions = await loadCarriedSessions();
    badge.textContent = 'Vault Unlocked';
    badge.classList.remove('locked');
    vaultControls.style.display = 'block';
    document.getElementById('vaultPass').value = '';
    if (hasNativeSecureEnclaveBridge()) {
      callSecureEnclaveBridge('seal', { passphrase: pass }).catch(() => {});
    }
    renderVaultList();
    renderSessionList();
    syncTotpUnlockUi();
  } catch {
    alert('Wrong passphrase or corrupted vault');
  }
});

// Optional SwiftUI Companion Shell (`ios/BafflePocketApp.swift`) FaceID Secure Enclave bridge
const sePending = new Map();
function hasNativeSecureEnclaveBridge() {
  return Boolean(window.webkit?.messageHandlers?.baffleSecureEnclave?.postMessage);
}
window.__baffleSeResolve = (id, payload) => {
  const cb = sePending.get(id);
  if (cb) {
    sePending.delete(id);
    cb(payload || { ok: false });
  }
};
function callSecureEnclaveBridge(op, extra = {}) {
  if (!hasNativeSecureEnclaveBridge()) return Promise.resolve({ ok: false });
  const id = `se_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  return new Promise((resolve) => {
    const t = setTimeout(() => {
      sePending.delete(id);
      resolve({ ok: false, error: 'Secure Enclave timeout' });
    }, 15_000);
    sePending.set(id, (res) => {
      clearTimeout(t);
      resolve(res);
    });
    window.webkit.messageHandlers.baffleSecureEnclave.postMessage({ id, op, ...extra });
  });
}
if (hasNativeSecureEnclaveBridge()) {
  const faceBtn = document.getElementById('btnFaceIdUnlock');
  if (faceBtn) {
    callSecureEnclaveBridge('status').then((st) => {
      if (st?.ok) faceBtn.style.display = 'inline-flex';
    });
    faceBtn.addEventListener('click', async () => {
      const res = await callSecureEnclaveBridge('unwrap');
      if (res?.ok && res.passphrase) {
        const vp = document.getElementById('vaultPass');
        if (vp) {
          vp.value = res.passphrase;
          document.getElementById('btnUnlockVault')?.click();
        }
      } else if (res?.error) {
        log(`Face ID note: ${res.error}`);
      }
    });
  }
}

// ── Rig phone unlock: scan 10s challenge QR → Face ID/passcode → sealed POST ──
let unlockScanStream = null;
let unlockScanRaf = null;
let unlockScanBusy = false;

function stopUnlockScan() {
  if (unlockScanRaf) cancelAnimationFrame(unlockScanRaf);
  unlockScanRaf = null;
  if (unlockScanStream) {
    unlockScanStream.getTracks().forEach((t) => t.stop());
    unlockScanStream = null;
  }
  const v = document.getElementById('unlockQrVideo');
  if (v) v.style.display = 'none';
  const stopBtn = document.getElementById('btnStopUnlockScan');
  if (stopBtn) stopBtn.style.display = 'none';
}

async function submitUnlockChallenge(challenge) {
  const statusEl = document.getElementById('unlockScanStatus');
  const setStatus = (msg) => { if (statusEl) { statusEl.style.display = 'block'; statusEl.textContent = msg; } };
  let passphrase = '';
  if (hasNativeSecureEnclaveBridge()) {
    setStatus('🔐 Face ID / Touch ID / passcode…');
    const res = await callSecureEnclaveBridge('unwrap');
    if (!res?.ok || !res.passphrase) {
      setStatus(`✗ ${res?.error || 'Authentication cancelled'}`);
      return;
    }
    passphrase = res.passphrase;
  } else {
    const typed = prompt('Enter rig vault passphrase (PWA fallback — native app uses Face ID/passcode):');
    if (!typed) { setStatus('✗ Cancelled'); return; }
    passphrase = typed;
  }
  setStatus('🔒 Sealing passphrase to rig…');
  const envelope = await sealToP256PublicKeyBrowser(passphrase, challenge.pub);
  passphrase = '';
  const postEnvelope = (targetUrl) =>
    fetch(targetUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ envelope }),
    });
  try {
    let r;
    try {
      r = await postEnvelope(challenge.url);
    } catch (netErr) {
      // `pocket_server.js` multiplexes HTTPS + HTTP on the same port, and `envelope` is already E2EE
      // sealed to `challenge.pub` (P-256 ECDH + HKDF-SHA256 + AES-256-GCM). If the native iOS app has
      // not installed the rig's self-signed Root CA yet, fall back cleanly to HTTP on the same port.
      if (hasNativeSecureEnclaveBridge() && /^https:\/\//i.test(challenge.url)) {
        r = await postEnvelope(challenge.url.replace(/^https:\/\//i, 'http://'));
      } else {
        throw netErr;
      }
    }
    const data = await r.json().catch(() => ({}));
    if (!r.ok || !data.ok) {
      setStatus(`✗ ${data.error || 'Unlock failed — challenge may have expired'}`);
      return;
    }
    setStatus('✓ Rig vault unlocked (reveal/admin window active)');
    log('✓ Rig vault unlocked via phone challenge');
  } catch (err) {
    setStatus(`✗ ${err.message}`);
  }
}

document.getElementById('btnScanUnlockQr')?.addEventListener('click', async () => {
  const videoEl = document.getElementById('unlockQrVideo');
  const statusEl = document.getElementById('unlockScanStatus');
  const stopBtn = document.getElementById('btnStopUnlockScan');
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera API unavailable — open over HTTPS.');
    unlockScanStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } },
    });
    videoEl.srcObject = unlockScanStream;
    videoEl.style.display = 'block';
    if (stopBtn) stopBtn.style.display = 'inline-flex';
    await videoEl.play();
    const tick = async () => {
      if (!unlockScanStream) return;
      if (!unlockScanBusy && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
        unlockScanBusy = true;
        try {
          const raw = decodeSourceWithJsQr(videoEl, videoEl.videoWidth, videoEl.videoHeight, true);
          const challenge = raw ? parseUnlockQrPayload(raw) : null;
          if (challenge) {
            stopUnlockScan();
            await submitUnlockChallenge(challenge);
            return;
          }
        } catch { /* next frame */ } finally { unlockScanBusy = false; }
      }
      if (unlockScanStream) unlockScanRaf = requestAnimationFrame(tick);
    };
    unlockScanRaf = requestAnimationFrame(tick);
  } catch (err) {
    if (statusEl) { statusEl.style.display = 'block'; statusEl.textContent = `Camera error: ${err.message}`; }
  }
});
document.getElementById('btnStopUnlockScan')?.addEventListener('click', stopUnlockScan);

document.getElementById('btnSaveSecret').addEventListener('click', async () => {
  const slug = document.getElementById('newSlug').value.trim().replace(/^@vault:/, '');
  const secret = document.getElementById('newSecret').value;
  if (!slug || !secret) return;
  ramVaultEntries[slug] = secret;
  await persistVault();
  document.getElementById('newSlug').value = '';
  document.getElementById('newSecret').value = '';
  renderVaultList();
  syncTotpUnlockUi();
  log(`Saved @vault:${slug} to encrypted OPFS/IndexedDB store.`);
});

document.getElementById('btnLockVault').addEventListener('click', () => {
  ramKey = null;
  ramVaultEntries = {};
  badge.textContent = 'Vault Locked';
  badge.classList.add('locked');
  vaultControls.style.display = 'none';
  vaultList.innerHTML = '';
  syncTotpUnlockUi();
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

/**
 * Re-seal a `BAFFLE_FLEET_V1` (`0xBF5A`) AES-256-GCM archive from Rig A's acoustically beamed
 * `oneTimeKeyA` directly under Rig B's acoustically beamed `oneTimeKeyB` using iOS `crypto.subtle`!
 *
 * Why this eliminates the 2nd chirp on Dropoff WITHOUT sending any key over Wi-Fi/LAN:
 *   1. Rig A beamed `K_A` over room audio -> iPhone heard `K_A`.
 *   2. Rig B beamed `K_B` in its dropoff beacon over room audio -> iPhone heard `K_B`.
 *   3. iPhone decrypts with `K_A` and re-encrypts with `K_B` in RAM in ~40ms, then POSTs the
 *      re-sealed ciphertext (`x-baffle-reencrypted: 1`). Rig B already holds `K_B` in RAM and
 *      unlocks immediately — zero iPhone speaker chirp, zero Rig B microphone needed!
 */
async function reencryptFleetArchiveWeb(wireBytes, keyABytes, keyBBytes) {
  if (
    wireBytes.length < 3 + 12 + 16 ||
    wireBytes[0] !== 0xbf ||
    wireBytes[1] !== 0x5a ||
    wireBytes[2] !== 0x02
  ) {
    throw new Error('Invalid 0xBF5A fleet archive envelope');
  }
  const aad = new TextEncoder().encode('BAFFLE_FLEET_V1');
  const ivA = wireBytes.subarray(3, 15);
  const ctAndTagA = wireBytes.subarray(15); // WebCrypto AES-GCM expects ciphertext || 16B tag concatenated!

  const cryptoKeyA = await crypto.subtle.importKey('raw', keyABytes, { name: 'AES-GCM' }, false, ['decrypt']);
  const compressedPlain = await crypto.subtle.decrypt(
    { name: 'AES-GCM', iv: ivA, additionalData: aad },
    cryptoKeyA,
    ctAndTagA,
  );

  const ivB = crypto.getRandomValues(new Uint8Array(12));
  const cryptoKeyB = await crypto.subtle.importKey('raw', keyBBytes, { name: 'AES-GCM' }, false, ['encrypt']);
  const ctAndTagB = new Uint8Array(
    await crypto.subtle.encrypt({ name: 'AES-GCM', iv: ivB, additionalData: aad }, cryptoKeyB, compressedPlain),
  );

  const out = new Uint8Array(3 + 12 + ctAndTagB.length);
  out[0] = 0xbf;
  out[1] = 0x5a;
  out[2] = 0x02;
  out.set(ivB, 3);
  out.set(ctAndTagB, 15);
  return out;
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
      ? modulateDsss(payloadBytes, { psk: cleanPsk, sampleRate: 16000, amplitude: 25000 })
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
  const meterWrap = document.getElementById('listenMeterWrap');
  const meterText = document.getElementById('listenMeterText');
  const meterDb = document.getElementById('listenMeterDb');
  const meterFill = document.getElementById('listenMeterFill');

  if (couplerStatEl) couplerStatEl.textContent = 'Opening Mic…';
  setHeroStatus('busy', 'Opening iPhone Microphone…', 'Tap Allow if iOS asks for microphone access.');

  const abortCtrl = new AbortController();
  activeListenAbort = abortCtrl;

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
  let latestChunkPeak = 0;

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
    latestChunkPeak = chunkPeak;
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
  fetch('/api/mic-listening', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ role, sampleRate: actualRate, trackLabel, pskTag }),
  }).catch(() => {});

  const startedAt = Date.now();
  if (meterWrap) meterWrap.classList.add('visible');
  setHeroStatus(
    'busy',
    role === 'dropoff' ? 'Listening for Rig B Beacon…' : 'Listening for Rig A Chirp…',
    role === 'dropoff'
      ? 'Hold near Rig B speakers (press Space on Rig B if not chirping yet).'
      : 'Hold near Rig A speakers — auto-chirps now!',
  );

  const uiTimer = setInterval(() => {
    const elapsed = Date.now() - startedAt;
    const remSec = Math.max(0, (durationMs - elapsed) / 1000).toFixed(1);
    const db = latestChunkPeak > 0 ? Math.round(20 * Math.log10(latestChunkPeak / 32768) * 10) / 10 : -100;
    const pct = Math.max(4, Math.min(100, Math.round(((db + 65) / 60) * 100)));
    if (couplerStatEl) couplerStatEl.textContent = `Listening ${remSec}s`;
    if (meterText) meterText.textContent = `Mic Live · ${remSec}s left`;
    if (meterDb) meterDb.textContent = `${db} dBFS`;
    if (meterFill) meterFill.style.width = `${pct}%`;
  }, 150);

  await new Promise((resolve) => {
    const t = setTimeout(resolve, durationMs);
    abortCtrl.signal.addEventListener(
      'abort',
      () => {
        clearTimeout(t);
        resolve();
      },
      { once: true },
    );
  });
  clearInterval(uiTimer);
  if (meterWrap) meterWrap.classList.remove('visible');
  activeListenAbort = null;

  proc.disconnect();
  muteGain.disconnect();
  source.disconnect();
  stream.getTracks().forEach((t) => t.stop());
  await ctx.close();

  if (abortCtrl.signal.aborted) {
    throw new Error('Cancelled listening');
  }
  if (couplerStatEl) couplerStatEl.textContent = 'Decoding DSP…';
  setHeroStatus('busy', 'Decoding Spread-Spectrum Frame…', 'Running Reed-Solomon FEC + clock-skew search…');
  // Yield 1 animation frame so iOS paints "Decoding…" before synchronous DSP runs!
  await new Promise((r) => setTimeout(r, 20));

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

/**
 * Cross-Origin Transfer Helper (iOS Safari Origin Isolation Fix!):
 *
 * Each ephemeral `/sync` server listens on `https://<rig-ip>:<random-port>`, which browsers isolate
 * into its OWN IndexedDB origin! If the user scans Rig B's QR code (`https://<rigB-ip>:<portB>/?mode=dropoff`),
 * IndexedDB on Origin B cannot see `sessions_v1` saved on Origin A (`https://<rigA-ip>:<portA>`)!
 *
 * How we bridge Rig A -> Phone -> Rig B seamlessly while keeping the 256-bit key 100% off the network:
 *   1. Same browser tab (`window.name`): survives cross-origin navigation (`location.href` or typing URL)
 *      inside the same Safari/Chrome tab while NEVER sending a single byte in HTTP requests or Referer headers!
 *   2. Portable `.bfpocket` Encrypted Coupler File (`Download` / `Load Armed Bundle`): when iOS Camera QR
 *      opens a brand-new Safari tab on Rig B's origin, 1 tap loads the saved `.bfpocket` file from iPhone
 *      Files/Downloads (or shares between Home Screen PWA & Safari)!
 */
const WINDOW_CARRY_PREFIX = 'BAFFLE_CARRY_V1:';

function saveCrossTabCarry(metaOnlyEntry, rawBytes) {
  try {
    // Store binary Uint8Array directly in IndexedDB (avoids 33% base64 bloat on 11MB fleet archives!)
    // AND stash compact metadata + base64 in `window.name` if <= 16 MB so same-tab navigation carries it across ports!
    if (rawBytes && rawBytes.length <= 16 * 1024 * 1024) {
      const payload = { ...metaOnlyEntry, rawBytesB64: bytesToBase64(rawBytes) };
      window.name = WINDOW_CARRY_PREFIX + JSON.stringify(payload);
    }
  } catch {
    /* window.name quota exceeded; IDB + file export still available */
  }
}

async function loadCarriedSessions() {
  let list = [];
  try {
    list = (await idbGet('sessions_v1')) || [];
  } catch {
    list = [];
  }
  // Hydrate from `window.name` if user navigated the same tab from Rig A's `ip:port` to Rig B's `ip:port`!
  try {
    if (typeof window.name === 'string' && window.name.startsWith(WINDOW_CARRY_PREFIX)) {
      const carried = JSON.parse(window.name.slice(WINDOW_CARRY_PREFIX.length));
      if (carried?.dropIdHex && !list.some((x) => x.dropIdHex === carried.dropIdHex)) {
        list = [carried, ...list];
        await idbSet('sessions_v1', list).catch(() => {});
      }
    }
  } catch {
    /* ignore malformed window.name */
  }
  return list;
}

function getEntryBytes(entry) {
  if (entry.rawBytes instanceof Uint8Array) return entry.rawBytes;
  if (entry.rawBytes instanceof ArrayBuffer) return new Uint8Array(entry.rawBytes);
  if (ArrayBuffer.isView(entry.rawBytes)) {
    return new Uint8Array(entry.rawBytes.buffer, entry.rawBytes.byteOffset, entry.rawBytes.byteLength);
  }
  if (typeof entry.rawBytesB64 === 'string' && entry.rawBytesB64.length > 0) {
    return base64ToBytes(entry.rawBytesB64);
  }
  return null;
}

function downloadArmedBundleFile(entry, encBytes) {
  try {
    // `.bfpocket` binary format: [Magic "BFPK" 4B] [headerLen u32 BE] [JSON header (tag, sessionCount, dropIdHex, oneTimeKeyHex)] [encBytes]
    const hdrBytes = new TextEncoder().encode(
      JSON.stringify({
        v: 1,
        tag: entry.tag,
        sessionCount: entry.sessionCount || 1,
        dropIdHex: entry.dropIdHex,
        oneTimeKeyHex: entry.oneTimeKeyHex,
        importedAt: entry.importedAt,
      }),
    );
    const out = new Uint8Array(8 + hdrBytes.length + encBytes.length);
    out.set([0x42, 0x46, 0x50, 0x4b], 0); // "BFPK"
    out[4] = (hdrBytes.length >>> 24) & 0xff;
    out[5] = (hdrBytes.length >>> 16) & 0xff;
    out[6] = (hdrBytes.length >>> 8) & 0xff;
    out[7] = hdrBytes.length & 0xff;
    out.set(hdrBytes, 8);
    out.set(encBytes, 8 + hdrBytes.length);

    const blob = new Blob([out], { type: 'application/octet-stream' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${entry.tag || 'baffle-fleet'}.bfpocket`;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 2000);
  } catch (e) {
    log(`Bundle file save note: ${e.message}`);
  }
}

async function importArmedBundleFile(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  if (buf.length < 16 || buf[0] !== 0x42 || buf[1] !== 0x46 || buf[2] !== 0x50 || buf[3] !== 0x4b) {
    throw new Error('Not a valid .bfpocket bundle file');
  }
  const hdrLen = ((buf[4] << 24) >>> 0) + (buf[5] << 16) + (buf[6] << 8) + buf[7];
  if (8 + hdrLen > buf.length) throw new Error('Corrupted .bfpocket header');
  const hdr = JSON.parse(new TextDecoder().decode(buf.subarray(8, 8 + hdrLen)));
  const encBytes = buf.slice(8 + hdrLen);
  const entry = {
    tag: hdr.tag || `fleet-${String(hdr.dropIdHex || '').slice(0, 8)}`,
    bytes: encBytes.length,
    sessionCount: hdr.sessionCount || 1,
    dropIdHex: hdr.dropIdHex || '0000000000000000',
    oneTimeKeyHex: hdr.oneTimeKeyHex,
    rawBytes: encBytes,
    importedAt: hdr.importedAt || new Date().toLocaleTimeString(),
  };
  carriedSessions = [entry, ...carriedSessions.filter((s) => s.dropIdHex !== entry.dropIdHex).slice(0, 4)];
  await idbSet('sessions_v1', carriedSessions);
  saveCrossTabCarry({ ...entry, rawBytes: undefined }, encBytes);
  renderSessionList();
  return entry;
}

// Step 1 on Rig A: Listen for `0xBF59` Acoustic Coupler Pickup Ticket -> store 256-bit key in Phone + pull encrypted archive!
document.getElementById('btnListenRx').addEventListener('click', async () => {
  if (acousticBusy) return;
  const couplerStatEl = document.getElementById('couplerStat');
  const bPickup = document.getElementById('btnListenRx');
  setAcousticBusy(true, 'btnListenRx', true);
  if (bPickup) bPickup.textContent = '🎙 Listening (13s)…';
  setStepState('stepPickup', 'active', 'Listening Rig A…');

  try {
    const mode = document.getElementById('acousticMode').value;
    const pskStr = document.getElementById('acousticPsk').value || 'baffle-pocket-sync';
    const pskBytes = await sha256PskBytes(pskStr);

    log(`Opening mic — Rig A will chirp once mic is live (13.0s window)…`);
    const res = await listenAcousticWindow(13000, mode, pskStr, { role: 'pickup' });

    // Check if this is a 62-byte `0xBF59` Two-Stage Acoustic Coupler Ticket!
    if (res.payload.length === 62 && res.payload[0] === 0xbf && res.payload[1] === 0x59) {
      const ticket = await unpackCouplerTicketWeb(res.payload, pskBytes);
      if (ticket.direction === 1) {
        setAcousticBusy(true, 'btnListenRx', false);
        setHeroStatus('busy', `✓ Key Captured! Pulling ${ticket.sessionCount} Sessions…`, `Downloading encrypted archive from ${ticket.ip}:${ticket.port}…`);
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
          rawBytes: encBuf, // Native binary Uint8Array in IndexedDB (handles 10-50MB archives cleanly on iOS!)
          importedAt: new Date().toLocaleTimeString(),
        };
        carriedSessions = [entry, ...carriedSessions.slice(0, 4)];
        await idbSet('sessions_v1', carriedSessions);
        saveCrossTabCarry({ ...entry, rawBytes: undefined }, encBuf);
        renderSessionList();
        const kb = (encBuf.length / 1024).toFixed(1);
        setStepState('stepPickup', 'done', `✓ ${ticket.sessionCount} Sess (${Math.round(encBuf.length / 1024)}KB)`);
        setStepState('stepUpload', 'idle', 'Rig B Upload');
        setStepState('stepDropoff', 'idle', 'Rig B Key Chirp');
        setHeroStatus(
          'ok',
          `✓ Armed! ${ticket.sessionCount} Sessions (${kb} KB) + Key Saved`,
          `Stay on THIS tab -> run /sync dropoff on Rig B -> tap "2 · Dropoff" below!`,
        );
        if (couplerStatEl) couplerStatEl.textContent = `✓ Armed (${ticket.sessionCount} sessions)`;
        postAcousticDiag({
          event: 'pickup_armed',
          sessionCount: ticket.sessionCount,
          bytes: encBuf.length,
          dropIdHex: ticket.dropIdHex,
        });
        log(`✓ ARMED! Stored ${ticket.sessionCount} encrypted sessions (${kb} KB) + 256-bit key in Phone.`);
        return;
      }
      if (ticket.direction === 2) {
        throw new Error('Heard a Rig B Dropoff beacon! Tap "2 · Dropoff to Rig B" instead of Pickup.');
      }
    }

    if (couplerStatEl) couplerStatEl.textContent = '✓ Decoded';
    setStepState('stepPickup', 'done', '✓ Decoded');
    const text = new TextDecoder().decode(res.payload);
    setHeroStatus('ok', `✓ Decoded ${res.payload.length} Bytes`, text.slice(0, 90));
    log(`DECODED (${res.payload.length}B, CRC OK): ${text.slice(0, 180)}`);
  } catch (err) {
    const cancelled = /Cancelled/i.test(err.message || '');
    const hadArmed = carriedSessions.some((s) => s.oneTimeKeyHex && getEntryBytes(s));
    if (!hadArmed) setStepState('stepPickup', cancelled ? 'idle' : 'fail', cancelled ? 'Rig A Pickup' : 'Retry Pickup');
    if (couplerStatEl) couplerStatEl.textContent = cancelled ? 'Ready' : 'Tap to Retry';
    setHeroStatus(
      cancelled ? 'idle' : 'err',
      cancelled ? 'Listening Stopped' : 'Pickup Did Not Lock — Tap Step 1 Again',
      cancelled ? 'Tap 1 · Pickup or 2 · Dropoff when ready.' : err.message,
    );
    log(`Pickup note: ${err.message}`);
  } finally {
    setAcousticBusy(false);
  }
});

document.getElementById('btnSaveCarryFile')?.addEventListener('click', () => {
  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  if (!armed) return log('No armed bundle to save yet.');
  downloadArmedBundleFile(armed, getEntryBytes(armed));
  setHeroStatus('ok', `✓ Saved ${armed.tag}.bfpocket`, 'Open Rig B tab and tap "📂 Load .bfpocket" to import.');
  log(`Saved ${armed.tag}.bfpocket to iPhone Downloads — you can load it from any Rig B tab!`);
});

const carryFileInput = document.getElementById('carryFileInput');
document.getElementById('btnLoadCarryFile')?.addEventListener('click', () => carryFileInput?.click());
carryFileInput?.addEventListener('change', async (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  try {
    const entry = await importArmedBundleFile(file);
    setHeroStatus(
      'ok',
      `✓ Loaded ${entry.sessionCount} Sessions (${(entry.bytes / 1024).toFixed(0)} KB)`,
      'Tap "2 · Dropoff" below (and press Space on Rig B if needed)!',
    );
    log(`✓ Loaded armed bundle ${entry.tag} (${entry.sessionCount} sessions, ${(entry.bytes / 1024).toFixed(1)} KB)!`);
  } catch (err) {
    setHeroStatus('err', 'Could Not Load .bfpocket File', err.message);
    log(`Load bundle error: ${err.message}`);
  }
  carryFileInput.value = '';
});

// Step 2 on Rig B: Walk up to Rig B running `/sync dropoff`, tap once:
//   1. Opens mic -> notifies `/api/mic-listening` (if on Rig B's origin) -> listens 14.0s for Rig B's `0xBF59` beacon (`ip:port` + `dropIdHex`).
//   2. POSTs the carried AES-256-GCM ciphertext (`0xBF5A`) to Rig B's coupler over LAN/WireGuard.
//   3. Waits for Rig B's `/api/await-host-mic` barrier so Rig B's FFmpeg mic is LIVE, then chirps the 256-bit `oneTimeKey` over room audio!
document.getElementById('btnDropoffSync').addEventListener('click', async () => {
  if (acousticBusy) return;
  const couplerStatEl = document.getElementById('couplerStat');
  const bDropoff = document.getElementById('btnDropoffSync');

  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  if (!armed) {
    setStepState('stepPickup', 'fail', 'No Bundle Here');
    setHeroStatus(
      'err',
      'No Bundle in This Tab — Pick .bfpocket or Switch Tab',
      'Select your saved .bfpocket file, OR switch back to your Rig A browser tab!',
    );
    log(
      `No armed fleet bundle in THIS browser origin (${window.location.origin})!\n` +
        `  -> Switch back to your Rig A tab, OR load your saved .bfpocket file now.`,
    );
    postAcousticDiag({
      event: 'dropoff_no_bundle',
      origin: window.location.origin,
    });
    if (carryFileInput) carryFileInput.click();
    return;
  }

  setAcousticBusy(true, 'btnDropoffSync', true);
  if (bDropoff) bDropoff.textContent = '🎙 Listening for Rig B…';
  setStepState('stepUpload', 'active', 'Hearing Rig B…');

  try {
    const mode = document.getElementById('acousticMode').value;
    const pskStr = document.getElementById('acousticPsk').value || 'baffle-pocket-sync';
    const pskBytes = await sha256PskBytes(pskStr);

    log(`Opening mic (14.0s window) — press Space on Rig B if keeping Rig A's browser tab…`);
    // 14.0s window guarantees >= 1 full un-truncated 6.7s Rig B beacon even if Rig B repeats mid-window!
    const rx = await listenAcousticWindow(14000, mode, pskStr, { role: 'dropoff' });
    const beacon = await unpackCouplerTicketWeb(rx.payload, pskBytes);
    if (!beacon || beacon.direction !== 2) {
      throw new Error('Heard a Rig A Pickup chirp instead of Rig B Dropoff — run `/sync dropoff` on Rig B!');
    }

    setAcousticBusy(true, 'btnDropoffSync', false);
    const encBytes = getEntryBytes(armed);
    const baseRigBUrl = beacon.url.replace(/\/api\/coupler\/[^/]+$/, '');
    const mb = (encBytes.length / (1024 * 1024)).toFixed(1);

    // Check if Rig B included a non-zero 256-bit `oneTimeKeyB` in its acoustic beacon!
    // If so, we re-encrypt in RAM (`K_A -> K_B` via WebCrypto AES-256-GCM) and unlock Rig B in ONE chirp
    // without needing iPhone speaker playback or Rig B microphone capture!
    const hasBeaconKeyB = beacon.oneTimeKey && beacon.oneTimeKey.some((b) => b !== 0);
    let uploadPayload = encBytes;
    let reencrypted = false;
    if (hasBeaconKeyB) {
      setStepState('stepUpload', 'active', 'Sealing to Rig B…');
      setHeroStatus('busy', `✓ Heard Rig B Acoustic Key! Re-Sealing…`, `Re-encrypting ${mb} MB under Rig B's one-time acoustic key…`);
      uploadPayload = await reencryptFleetArchiveWeb(
        encBytes,
        hexToBytes(armed.oneTimeKeyHex),
        beacon.oneTimeKey,
      );
      reencrypted = true;
    }

    if (bDropoff) bDropoff.textContent = `⬆ Uploading ${mb} MB…`;
    setStepState('stepUpload', 'active', `Uploading ${mb}MB…`);
    setHeroStatus('busy', `✓ Heard Rig B (${beacon.ip})! Uploading…`, `Sending ${mb} MB AES-256-GCM ciphertext over LAN…`);
    log(`Heard Rig B (${beacon.ip}:${beacon.port})! Uploading ${(uploadPayload.length / 1024).toFixed(1)} KB ciphertext…`);

    let upRes;
    try {
      const headers = { 'content-type': 'application/octet-stream' };
      if (reencrypted) headers['x-baffle-reencrypted'] = '1';
      upRes = await fetch(beacon.url, {
        method: 'POST',
        headers,
        body: uploadPayload,
      });
    } catch (fetchErr) {
      // Cross-machine HTTPS fallback: if Rig B's Root CA isn't trusted on the iPhone yet, Safari blocks
      // `https://<rigB-ip>:45959` fetch with "Load failed". Recommend installing Rig B's CA or `.bfpocket`:
      throw new Error(
        `Safari blocked untrusted HTTPS upload to Rig B (${beacon.ip}:${beacon.port}). Either install Rig B's CA (http://${beacon.ip}:${beacon.port}/ca.crt), OR tap "💾 Save .bfpocket" -> scan Rig B's QR -> "📂 Load .bfpocket"!`,
      );
    }
    if (!upRes.ok) throw new Error(`Upload HTTP ${upRes.status}`);

    setStepState('stepUpload', 'done', `✓ Uploaded ${mb}MB`);

    // Single-chirp fast path: Rig B already holds `K_B` from its acoustic beacon and unlocks the moment POST lands!
    if (reencrypted) {
      setStepState('stepDropoff', 'done', '✓ Rig B Unlocked!');
      if (couplerStatEl) couplerStatEl.textContent = '✓ Dropoff Complete';
      setHeroStatus(
        'ok',
        `✓ Dropoff Complete! (${armed.sessionCount || 1} Sessions Unlocked on Rig B)`,
        'Single-chirp air-gap re-seal succeeded — zero iPhone speaker chirp needed!',
      );
      log(
        `✓ DROPOFF COMPLETE! Re-sealed ${armed.sessionCount || 1} sessions under Rig B's acoustic key & uploaded (${mb} MB). Check Rig B terminal for "ACOUSTIC DROPOFF UNLOCKED"!`,
      );
      postAcousticDiag({
        event: 'dropoff_complete',
        sessionCount: armed.sessionCount || 1,
        bytes: uploadPayload.length,
      });
      return;
    }

    // Legacy fallback (only if talking to an older Rig B whose beacon had an all-zero key):
    setStepState('stepDropoff', 'active', 'Awaiting Rig Mic…');
    if (couplerStatEl) couplerStatEl.textContent = 'Awaiting Rig B Mic…';
    setHeroStatus('busy', '✓ Ciphertext Uploaded! Opening Rig B Mic…', 'Hold iPhone speaker near Rig B mic (Silent switch OFF, volume 80%).');
    log(`Upload OK! Waiting for Rig B microphone to go live…`);
    try {
      await fetch(`${baseRigBUrl}/api/await-host-mic?timeoutMs=4000`);
    } catch {
      await new Promise((r) => setTimeout(r, 900));
    }
    await new Promise((r) => setTimeout(r, 200));

    const keyTicket = await packCouplerTicketWeb({
      direction: 2,
      ip: beacon.ip,
      port: beacon.port,
      dropIdHex: beacon.dropIdHex,
      oneTimeKey: hexToBytes(armed.oneTimeKeyHex),
      sessionCount: armed.sessionCount || 1,
      pskBytes,
    });
    if (bDropoff) bDropoff.textContent = '🔊 Chirping 256-bit Key…';
    setStepState('stepDropoff', 'active', '🔊 Chirping Key…');
    if (couplerStatEl) couplerStatEl.textContent = '🔊 Chirping Key…';
    setHeroStatus('busy', '🔊 Chirping 256-bit Key to Rig B…', 'Keep phone steady near Rig B microphone (~6.7s)…');
    log(`Rig B mic is LIVE — chirping 256-bit decryption key over room audio…`);
    await playAcousticPayload(keyTicket, mode, pskStr);

    setStepState('stepDropoff', 'done', '✓ Key Beamed!');
    if (couplerStatEl) couplerStatEl.textContent = '✓ Dropoff Complete';
    setHeroStatus(
      'ok',
      `✓ Dropoff Complete! (${armed.sessionCount || 1} Sessions Unlocked)`,
      'Check Rig B terminal for ✓ ACOUSTIC DROPOFF UNLOCKED (or tap Re-Chirp below if needed).',
    );
    log(`✓ Key chirped! Check Rig B terminal for "ACOUSTIC DROPOFF UNLOCKED".`);
    lastDropoffKeyArgs = { keyTicket, mode, pskStr, baseRigBUrl };
    const reRow = document.getElementById('rechirpRow');
    if (reRow) reRow.style.display = 'flex';
  } catch (err) {
    const cancelled = /Cancelled/i.test(err.message || '');
    setStepState('stepUpload', cancelled ? 'idle' : 'fail', cancelled ? 'Rig B Upload' : 'Retry Dropoff');
    if (couplerStatEl) couplerStatEl.textContent = cancelled ? '✓ Armed' : 'Tap 2 to Retry';
    setHeroStatus(
      cancelled ? 'ok' : 'err',
      cancelled ? 'Dropoff Paused (Bundle Still Armed)' : 'Dropoff Needs Retry — Tap Step 2',
      err.message,
    );
    log(`Dropoff error: ${err.message}`);
    postAcousticDiag({ event: 'dropoff_fail', error: err.message });
  } finally {
    setAcousticBusy(false);
  }
});

let lastDropoffKeyArgs = null;
document.getElementById('btnRechirpKey')?.addEventListener('click', async () => {
  if (!lastDropoffKeyArgs || acousticBusy) return;
  const reBtn = document.getElementById('btnRechirpKey');
  const { keyTicket, mode, pskStr, baseRigBUrl } = lastDropoffKeyArgs;
  setAcousticBusy(true);
  if (reBtn) {
    reBtn.disabled = true;
    reBtn.textContent = '🔊 Chirping Key…';
  }
  setStepState('stepDropoff', 'active', '🔊 Re-Chirping…');
  setHeroStatus('busy', '🔊 Re-Chirping 256-bit Key to Rig B…', 'Hold iPhone speaker near Rig B mic…');
  log(`Re-chirping 256-bit decryption key to Rig B…`);
  try {
    fetch(`${baseRigBUrl}/api/acoustic-diag`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ event: 'rechirp_key' }),
    }).catch(() => {});
    await new Promise((r) => setTimeout(r, 400));
    await playAcousticPayload(keyTicket, mode, pskStr);
    setStepState('stepDropoff', 'done', '✓ Key Re-Chirped');
    setHeroStatus('ok', '✓ 256-bit Key Re-Chirped!', 'Check Rig B terminal for ✓ ACOUSTIC DROPOFF UNLOCKED.');
    log(`✓ Key re-chirped!`);
  } finally {
    if (reBtn) {
      reBtn.disabled = false;
      reBtn.textContent = '🔊 Re-Chirp 256-bit Key to Rig B';
    }
    setAcousticBusy(false);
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

// (`/ca.crt` anchors including `#linkSafariCa` and `#btnInstallCaAcoustic` are rewritten at startup above.)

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
          } else if (jsHit && /^otpauth:\/\//i.test(jsHit)) {
            stopCameraScan();
            await importOtpAuthQrIntoPocket(jsHit);
            return;
          } else if (detector) {
            try {
              const codes = await detector.detect(qrFrameCanvas);
              for (const c of codes) {
                if (c.rawValue?.startsWith('BF1:')) {
                  found = c.rawValue;
                  break;
                }
                if (c.rawValue && /^otpauth:\/\//i.test(c.rawValue)) {
                  stopCameraScan();
                  await importOtpAuthQrIntoPocket(c.rawValue);
                  return;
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

// ============================================================================
// 6. Offline iPhone 2FA Authenticator (RFC 6238), Acoustic 2FA Chirp & SMS OTPs
// ============================================================================
let totpScanStream = null;
let totpScanRaf = null;
let cachedSms2fa = [];

function syncTotpUnlockUi() {
  const gate = document.getElementById('totpUnlockGate');
  const body = document.getElementById('totpUnlockedBody');
  const unlocked = Boolean(ramKey);
  if (gate) gate.style.display = unlocked ? 'none' : 'flex';
  if (body) body.style.display = unlocked ? 'block' : 'none';
  if (unlocked) {
    void renderTotpCards();
  }
}

document.getElementById('btnTotpQuickUnlock')?.addEventListener('click', () => {
  const qp = document.getElementById('totpQuickPass');
  const vp = document.getElementById('vaultPass');
  if (!qp?.value) return;
  if (vp) vp.value = qp.value;
  qp.value = '';
  document.getElementById('btnUnlockVault')?.click();
});

async function copyTextWithToast(text, btnEl, okLabel = '✓ Copied') {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  }
  if (btnEl) {
    const prev = btnEl.textContent;
    btnEl.textContent = okLabel;
    setTimeout(() => {
      btnEl.textContent = prev;
    }, 1200);
  }
}

async function chirpTotpCodeAcoustically(code, slug, btnEl) {
  if (acousticBusy) return;
  setAcousticBusy(true);
  const prev = btnEl?.textContent || '🔊 Chirp';
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = '🔊 Beaming…';
  }
  try {
    const pskStr = document.getElementById('acousticPsk')?.value || 'baffle-pocket-sync';
    const mode = document.getElementById('acousticMode')?.value || 'dsss';
    const pskBytes = await sha256PskBytes(pskStr);
    const pkt = await packAcousticTotpPacket({ code, slug, pskBytes });
    await playAcousticPayload(pkt, mode, pskStr);
    log(`🔊 Beamed 24B Acoustic 2FA packet (${slug}) over ${mode.toUpperCase()}!`);
    if (btnEl) btnEl.textContent = '✓ Sent';
    setTimeout(() => {
      if (btnEl) btnEl.textContent = prev;
    }, 1200);
  } catch (err) {
    log(`Acoustic 2FA chirp error: ${err.message}`);
    if (btnEl) btnEl.textContent = prev;
  } finally {
    if (btnEl) btnEl.disabled = false;
    setAcousticBusy(false);
  }
}

async function renderTotpCards() {
  const listEl = document.getElementById('totpCodeList');
  const clockEl = document.getElementById('totpClockBadge');
  if (!listEl || !ramKey) return;

  const totpEntries = Object.entries(ramVaultEntries)
    .filter(([slug]) => slug.startsWith('totp/'))
    .sort(([a], [b]) => a.localeCompare(b));

  const remGlobal = 30 - (Math.floor(Date.now() / 1000) % 30);
  if (clockEl) clockEl.textContent = `${remGlobal}s`;

  if (!totpEntries.length) {
    listEl.innerHTML =
      `<div style="color:var(--muted);font-size:12.5px;padding:8px 2px">` +
      `No 2FA seeds yet — run <code>/2fa setup</code> in Baffle and tap <b>📷 Scan 2FA QR</b> below (works 100% offline thereafter!).` +
      `</div>`;
    return;
  }

  const frag = document.createDocumentFragment();
  for (const [fullSlug, rawVal] of totpEntries) {
    const shortSlug = fullSlug.slice(5);
    try {
      const parsed = parseOtpAuthUri(rawVal, shortSlug);
      const live = await computeTotp(rawVal);
      const expiring = live.remainingSec <= 7;

      const card = document.createElement('div');
      card.className = 'totp-item';

      const head = document.createElement('div');
      head.className = 'totp-head';
      const titleSpan = document.createElement('span');
      titleSpan.textContent = parsed.label || shortSlug;
      const timerSpan = document.createElement('span');
      timerSpan.style.color = expiring ? 'var(--amber)' : 'var(--muted)';
      timerSpan.textContent = expiring
        ? `${live.remainingSec}s · next ${formatTotpCodeDisplay(live.nextCode)}`
        : `${live.remainingSec}s`;
      head.append(titleSpan, timerSpan);

      const main = document.createElement('div');
      main.className = 'totp-main';

      const digitsEl = document.createElement('div');
      digitsEl.className = `totp-digits${expiring ? ' expiring' : ''}`;
      digitsEl.textContent = formatTotpCodeDisplay(live.code);
      digitsEl.title = 'Tap to copy code';

      const actions = document.createElement('div');
      actions.className = 'totp-actions';

      const copyBtn = document.createElement('button');
      copyBtn.className = 'totp-mini-btn';
      copyBtn.textContent = 'Copy';
      const onCopy = () => copyTextWithToast(live.code, copyBtn);
      copyBtn.addEventListener('click', onCopy);
      digitsEl.addEventListener('click', onCopy);

      const chirpBtn = document.createElement('button');
      chirpBtn.className = 'totp-mini-btn chirp';
      chirpBtn.textContent = '🔊 Chirp';
      chirpBtn.addEventListener('click', () => chirpTotpCodeAcoustically(live.code, shortSlug, chirpBtn));

      actions.append(copyBtn, chirpBtn);
      main.append(digitsEl, actions);

      const track = document.createElement('div');
      track.className = 'totp-bar-track';
      const fill = document.createElement('div');
      fill.className = `totp-bar-fill${expiring ? ' expiring' : ''}`;
      fill.style.width = `${Math.round(live.progress * 100)}%`;
      track.appendChild(fill);

      card.append(head, main, track);
      frag.appendChild(card);
    } catch {
      /* skip malformed */
    }
  }
  listEl.innerHTML = '';
  listEl.appendChild(frag);
}

async function importOtpAuthQrIntoPocket(rawSecretOrUri, explicitLabel = '') {
  activateTab('tab-2fa');
  if (!ramKey) {
    alert('Unlock your Pocket Vault first so the 2FA seed is saved encrypted!');
    return false;
  }
  const parsed = parseOtpAuthUri(rawSecretOrUri, explicitLabel || 'account');
  const slug = sanitizeTotpSlug(explicitLabel || parsed.slug);
  const canonical = serializeVaultTotpEntry(
    {
      ...parsed,
      issuer: parsed.issuer || explicitLabel || 'Baffle',
      account: parsed.account || explicitLabel || slug,
    },
    slug,
  );
  ramVaultEntries[`totp/${slug}`] = canonical;
  await persistVault();
  renderVaultList();
  await renderTotpCards();
  log(`✓ Imported 2FA authenticator @vault:totp/${slug} (${parsed.label})!`);
  return true;
}

function stopTotpCamera() {
  if (totpScanRaf) cancelAnimationFrame(totpScanRaf);
  totpScanRaf = null;
  if (totpScanStream) {
    totpScanStream.getTracks().forEach((t) => t.stop());
    totpScanStream = null;
  }
  const vid = document.getElementById('totpQrVideo');
  const stopBtn = document.getElementById('btnStopTotpQr');
  if (vid) vid.style.display = 'none';
  if (stopBtn) stopBtn.style.display = 'none';
}

document.getElementById('btnStopTotpQr')?.addEventListener('click', () => stopTotpCamera());

document.getElementById('btnScanTotpQr')?.addEventListener('click', async () => {
  const vid = document.getElementById('totpQrVideo');
  const stEl = document.getElementById('totpScanStatus');
  const stopBtn = document.getElementById('btnStopTotpQr');
  try {
    stopTotpCamera();
    totpScanStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } },
    });
    vid.srcObject = totpScanStream;
    vid.style.display = 'block';
    if (stopBtn) stopBtn.style.display = 'inline-flex';
    if (stEl) {
      stEl.style.display = 'block';
      stEl.textContent = 'Point camera at /2fa setup terminal QR or any website 2FA QR…';
    }
    await vid.play();
    let detector = await resolveNativeQrDetector();
    let frameN = 0;
    const loop = async () => {
      if (!totpScanStream) return;
      frameN++;
      if (vid.readyState >= 2 && vid.videoWidth > 0) {
        let hit = decodeSourceWithJsQr(vid, vid.videoWidth, vid.videoHeight, frameN % 2 === 0);
        if (!hit && detector) {
          try {
            const codes = await detector.detect(qrFrameCanvas);
            hit = codes[0]?.rawValue || null;
          } catch {
            detector = null;
          }
        }
        if (hit && /^otpauth:\/\//i.test(hit)) {
          stopTotpCamera();
          if (stEl) stEl.textContent = '✓ 2FA QR captured & encrypted in Pocket Vault!';
          await importOtpAuthQrIntoPocket(hit);
          return;
        }
      }
      if (totpScanStream) totpScanRaf = requestAnimationFrame(loop);
    };
    totpScanRaf = requestAnimationFrame(loop);
  } catch (err) {
    if (stEl) {
      stEl.style.display = 'block';
      stEl.textContent = `Camera error: ${err.message}`;
    }
  }
});

const totpPhotoInput = document.getElementById('totpPhotoInput');
document.getElementById('btnPhotoTotpQr')?.addEventListener('click', () => totpPhotoInput?.click());
totpPhotoInput?.addEventListener('change', (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const img = new Image();
  const objUrl = URL.createObjectURL(file);
  img.onload = async () => {
    URL.revokeObjectURL(objUrl);
    const raw = decodeSourceWithJsQr(img, img.naturalWidth, img.naturalHeight);
    const stEl = document.getElementById('totpScanStatus');
    if (stEl) stEl.style.display = 'block';
    if (raw && /^otpauth:\/\//i.test(raw)) {
      if (stEl) stEl.textContent = '✓ Photo 2FA QR imported!';
      await importOtpAuthQrIntoPocket(raw);
    } else if (stEl) {
      stEl.textContent = raw ? `Not an otpauth:// QR: ${raw.slice(0, 48)}` : 'No QR detected in photo.';
    }
    totpPhotoInput.value = '';
  };
  img.src = objUrl;
});

document.getElementById('btnAddTotpManual')?.addEventListener('click', async () => {
  const lbl = document.getElementById('totpLabelInput')?.value.trim() || '';
  const sec = document.getElementById('totpSecretInput')?.value.trim() || '';
  if (!sec) return;
  try {
    const ok = await importOtpAuthQrIntoPocket(sec, lbl || 'account');
    if (ok) {
      document.getElementById('totpLabelInput').value = '';
      document.getElementById('totpSecretInput').value = '';
    }
  } catch (err) {
    alert(`Invalid TOTP secret: ${err.message}`);
  }
});

function renderSms2faCards() {
  const wrap = document.getElementById('sms2faList');
  if (!wrap) return;
  if (!cachedSms2fa.length) {
    wrap.innerHTML =
      `<div style="color:var(--muted);font-size:12px;padding:4px 2px">` +
      `No recent DID texts synced — tap <b>↻ Sync Rig</b> on LAN or paste any SMS below.` +
      `</div>`;
    return;
  }
  wrap.innerHTML = '';
  for (const m of cachedSms2fa.slice(0, 8)) {
    const card = document.createElement('div');
    card.className = 'totp-item';
    const head = document.createElement('div');
    head.className = 'totp-head';
    const who = document.createElement('span');
    who.textContent = m.senderHint ? `${m.senderHint} (${m.fromMasked || 'SMS'})` : m.fromMasked || 'SMS';
    const when = document.createElement('span');
    when.style.color = 'var(--muted)';
    when.textContent = String(m.date || '').slice(11, 19);
    head.append(who, when);

    const main = document.createElement('div');
    main.className = 'totp-main';
    const digits = document.createElement('div');
    digits.className = 'totp-digits';
    digits.style.fontSize = '22px';
    digits.textContent = m.primaryCode || '—';

    const copyBtn = document.createElement('button');
    copyBtn.className = 'totp-mini-btn';
    copyBtn.textContent = 'Copy';
    if (m.primaryCode) {
      copyBtn.addEventListener('click', () => copyTextWithToast(m.primaryCode, copyBtn));
      digits.addEventListener('click', () => copyTextWithToast(m.primaryCode, copyBtn));
    }
    main.append(digits, copyBtn);

    const body = document.createElement('div');
    body.style.fontSize = '11.5px';
    body.style.color = 'var(--muted)';
    body.textContent = m.messageScrubbed || '';
    card.append(head, main, body);
    wrap.appendChild(card);
  }
}

async function refreshSms2faFromHost() {
  try {
    const res = await fetch('/api/sms-2fa', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.messages)) {
      cachedSms2fa = data.messages;
      renderSms2faCards();
    }
  } catch {
    /* offline mode — keep cached list */
  }
}

document.getElementById('btnRefreshSms2fa')?.addEventListener('click', () => refreshSms2faFromHost());

document.getElementById('btnExtractSmsCode')?.addEventListener('click', async (ev) => {
  const inp = document.getElementById('smsExtractInput');
  const txt = inp?.value.trim() || '';
  if (!txt) return;
  const ex = extractSmsVerificationCodes(txt);
  if (!ex.primaryCode) {
    alert('No 4–8 digit verification code detected in pasted text.');
    return;
  }
  cachedSms2fa = [
    {
      senderHint: ex.senderHint || 'Extracted',
      fromMasked: 'Offline Paste',
      date: new Date().toISOString(),
      primaryCode: ex.primaryCode,
      messageScrubbed: txt.slice(0, 120),
    },
    ...cachedSms2fa,
  ];
  inp.value = '';
  renderSms2faCards();
  await copyTextWithToast(ex.primaryCode, ev.currentTarget, `✓ ${ex.primaryCode}`);
});

setInterval(() => {
  const pane = document.getElementById('tab-2fa');
  if (pane?.classList.contains('active') && ramKey) {
    void renderTotpCards();
  }
}, 1000);

syncTotpUnlockUi();
renderSms2faCards();
void refreshSms2faFromHost();

// Initial load of carried sessions metadata (including cross-port same-tab `window.name` hydration!)
loadCarriedSessions().then((list) => {
  carriedSessions = list || [];
  renderSessionList();
  if (carriedSessions.some((s) => s.oneTimeKeyHex && getEntryBytes(s))) {
    const saveBtn = document.getElementById('btnSaveCarryFile');
    if (saveBtn) saveBtn.style.display = 'inline-block';
  }
});