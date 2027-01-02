/**
 * Baffle Pocket — Offline iPhone Safari PWA & Native Secure Enclave Runtime (`src/ui/pocket/pocket.js`).
 *
 * Bi-directional Air-Gap Keyring & Session Courier:
 *   - Shares pure-JS `dsss_chirp.js` (PSK-seeded DSSS + Audio-LoRa CSS), `fountain_qr.js`
 *     (rateless Luby-Transform Fountain-QR), and `airgap_bundle.js` (`0xBF59 v3` WebCrypto
 *     PBKDF2-SHA256 + AES-256-GCM + Deflate) with the desktop/Pi `baffle` CLI.
 *   - Moves Sessions, `@sym` Keymaps, `@vault` Secrets, Provider API Keys, Encryption Keys,
 *     and RFC 6238 2FA TOTP seeds INTO and OUT OF Pocket via Acoustic Audio, Fountain-QR,
 *     `BF2:` Armored Envelopes, and `.bfpocket` files — 100% offline in Airplane Mode.
 */
import {
  modulateDsss,
  demodulateDsss,
  modulateCss,
  demodulateCss,
  inspectPcmSignal,
  derivePrngState,
} from '/shared/dsss_chirp.js';
import { FountainEncoder, FountainDecoder, encodeQrMatrix } from '/shared/fountain_qr.js';
import {
  AIRGAP_CIPHER_WEBCRYPTO,
  SLUG_TO_PROVIDER,
  PROVIDER_LABELS,
  classifyVaultSlug,
  isCouplerTicketBytes,
  isAirgapBundleBytes,
  packAirgapBundle,
  unpackAirgapBundle,
  encodeArmoredBundle,
  decodeArmoredBundle,
  packBfPocketContainer,
  unpackBfPocketContainer,
  generateOfflineCryptoKey,
  bytesToBase64,
  base64ToBytes,
  bytesToHex,
  hexToBytes,
} from '/shared/airgap_bundle.js';
import {
  parseOtpAuthUri,
  serializeVaultTotpEntry,
  sanitizeTotpSlug,
  computeTotp,
  packAcousticTotpPacket,
  extractSmsVerificationCodes,
  formatTotpCodeDisplay,
} from '/shared/totp.js';
import {
  condenseOverwhelm,
  extractWalkingJournalOffline,
  normalizeJournalPlan,
  toggleJournalTask,
  formatJournalMarkdown,
  renderPrintableJournalHtml,
} from '/shared/walking_journal.js';
import jsQR from '/shared/jsqr.js';
import { sealToP256PublicKeyBrowser, parseUnlockQrPayload } from '/shared/phone_unlock.js';

// Evict stale Service Workers if WebKit's `swcd` daemon cannot update before Root CA trust,
// then register the offline-forever Service Worker in Secure Contexts.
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
// 0. Tactile Toast, Logging & Shared PSK Controller
// ============================================================================
const logEl = document.getElementById('acousticLog');
let toastTimer = null;

function log(msg) {
  if (!logEl) return;
  const ts = new Date().toLocaleTimeString();
  logEl.textContent = `[${ts}] ${msg}\n` + logEl.textContent.slice(0, 2800);
}

function showToast(msg, kind = 'info') {
  const el = document.getElementById('pocketToast');
  if (!el) return;
  el.textContent = msg;
  el.classList.remove('ok', 'err');
  if (kind === 'ok') el.classList.add('ok');
  else if (kind === 'err') el.classList.add('err');
  el.classList.add('visible');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.classList.remove('visible');
  }, 2600);
}

function pskFingerprint4(pskStr) {
  const st = derivePrngState(String(pskStr || '').trim(), 'baffle-psk-diag-v1');
  return (st[0] & 0xffff).toString(16).padStart(4, '0');
}

function currentPsk() {
  return (document.getElementById('acousticPsk')?.value || 'baffle-pocket-sync').trim() || 'baffle-pocket-sync';
}

function currentAcousticMode() {
  return document.getElementById('acousticMode')?.value || 'dsss';
}

function refreshPskUi() {
  const tag = pskFingerprint4(currentPsk());
  const mode = currentAcousticMode().toUpperCase();
  const tagEl = document.getElementById('pskTagBadge');
  const sumEl = document.getElementById('radioModeSummary');
  if (tagEl) tagEl.textContent = `#${tag}`;
  if (sumEl) sumEl.textContent = `${mode} · psk#${tag}`;
}

document.getElementById('acousticPsk')?.addEventListener('input', refreshPskUi);
document.getElementById('acousticMode')?.addEventListener('change', () => {
  refreshPskUi();
  refreshOutboundScopeEstimate();
});
document.getElementById('btnPskPill')?.addEventListener('click', () => {
  const d = document.getElementById('pskDrawer');
  if (!d) return;
  d.style.display = d.style.display === 'none' ? 'block' : 'none';
});
document.getElementById('btnClosePskDrawer')?.addEventListener('click', () => {
  const d = document.getElementById('pskDrawer');
  if (d) d.style.display = 'none';
});
document.getElementById('btnUseVaultPsk')?.addEventListener('click', () => {
  if (ramVaultEntries['sync/psk']) {
    const inp = document.getElementById('acousticPsk');
    if (inp) inp.value = ramVaultEntries['sync/psk'];
    refreshPskUi();
    showToast('Loaded @vault:sync/psk into Air-Gap channel', 'ok');
  }
});

// ============================================================================
// 1. IndexedDB + WebCrypto Encrypted Pocket Store (v2 schema + v1 migration)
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
/** @type {Record<string, string>} slug -> secret value */
let ramVaultEntries = {};
/** @type {Record<string, { category?: string, origins?: string[], alg?: string, updatedAt?: string }>} */
let ramVaultMeta = {};
/** @type {Record<string, string>} @sym:* -> realValue */
let ramKeymap = {};
/** @type {Array<object>} */
let carriedSessions = [];
/** @type {{ envelope: object, summary: object, sourceLabel: string } | null} */
let pendingIncomingBundle = null;

let activeVaultFilter = 'all';
const revealedSlugs = new Set();
let activeListenAbort = null;
let acousticBusy = false;

// ============================================================================
// 1b. Stepper + Tactile Coupler State Controller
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
  const bDirectRx = document.getElementById('btnDirectAcousticRx');
  const bChirpTx = document.getElementById('btnChirpTx');
  const cancelRow = document.getElementById('cancelListenRow');
  const stopDirectBtn = document.getElementById('btnStopDirectRx');

  for (const b of [bPickup, bDropoff, bDirectRx, bChirpTx]) {
    if (!b) continue;
    b.disabled = isBusy;
    b.classList.toggle('pulse-busy', isBusy && b.id === activeBtnId);
  }
  if (cancelRow) cancelRow.style.display = isBusy && canCancel && activeBtnId !== 'btnDirectAcousticRx' ? 'flex' : 'none';
  if (stopDirectBtn) stopDirectBtn.style.display = isBusy && canCancel && activeBtnId === 'btnDirectAcousticRx' ? 'inline-flex' : 'none';
  if (!isBusy) {
    refreshButtonLabels();
  }
}

function refreshButtonLabels() {
  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  const bPickup = document.getElementById('btnListenRx');
  const bDropoff = document.getElementById('btnDropoffSync');
  const bDirectRx = document.getElementById('btnDirectAcousticRx');
  const saveBtn = document.getElementById('btnSaveCarryFile');
  const dotAcoustic = document.getElementById('badgeAcoustic');

  if (window.isSecureContext) {
    setStepState('stepHttps', 'done', '✓ HTTPS Ready');
  } else {
    setStepState('stepHttps', 'fail', 'Tap Open HTTPS');
  }
  if (bDirectRx) bDirectRx.textContent = '🎙 Listen for Acoustic Bundle (11s)';
  if (armed) {
    const kb = Math.max(1, Math.round((armed.bytes || 0) / 1024));
    setStepState('stepPickup', 'done', `✓ ${armed.sessionCount || 1} Sess (${kb}KB)`);
    if (bPickup) bPickup.textContent = '✓ Re-Pickup (Rig A)';
    if (bDropoff) bDropoff.textContent = `⬆ 2 · Dropoff ${armed.sessionCount || 1} Sess → Rig B`;
    if (saveBtn) saveBtn.style.display = 'inline-flex';
    if (dotAcoustic) dotAcoustic.style.display = 'inline-block';
  } else {
    if (bPickup) bPickup.textContent = '⬇ 1 · Pickup (Rig A)';
    if (bDropoff) bDropoff.textContent = '⬆ 2 · Dropoff (Rig B)';
    if (saveBtn) saveBtn.style.display = 'none';
    if (dotAcoustic) dotAcoustic.style.display = 'none';
  }
}

function abortActiveListen() {
  if (activeListenAbort) {
    activeListenAbort.abort();
    activeListenAbort = null;
  }
}
document.getElementById('btnCancelListen')?.addEventListener('click', abortActiveListen);
document.getElementById('btnStopDirectRx')?.addEventListener('click', abortActiveListen);

// ============================================================================
// 2. Tab Navigation, Sub-Flow Switchers & Deep-Link Mode (`?mode=...`)
// ============================================================================
function activateTab(tabId) {
  document.querySelectorAll('nav.tabbar button').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-pane').forEach((p) => {
    p.classList.toggle('active', p.id === tabId);
  });
  if (tabId === 'tab-optical') {
    refreshEmitSourceDropdown();
  }
}

function switchAcousticSub(sub) {
  document.querySelectorAll('[data-acoustic-sub]').forEach((b) => {
    b.classList.toggle('active', b.dataset.acousticSub === sub);
  });
  document.getElementById('acousticSubCoupler')?.classList.toggle('active', sub === 'coupler');
  document.getElementById('acousticSubDirect')?.classList.toggle('active', sub === 'direct');
  if (sub === 'direct') refreshOutboundScopeEstimate();
}

function switchOpticalSub(sub) {
  document.querySelectorAll('[data-optical-sub]').forEach((b) => {
    b.classList.toggle('active', b.dataset.opticalSub === sub);
  });
  document.getElementById('opticalSubScan')?.classList.toggle('active', sub === 'scan');
  document.getElementById('opticalSubEmit')?.classList.toggle('active', sub === 'emit');
  if (sub === 'emit') {
    stopCameraScan();
    refreshEmitSourceDropdown();
  }
}

document.querySelectorAll('nav.tabbar button').forEach((btn) => {
  btn.addEventListener('click', () => activateTab(btn.dataset.tab));
});
document.querySelectorAll('[data-acoustic-sub]').forEach((btn) => {
  btn.addEventListener('click', () => switchAcousticSub(btn.dataset.acousticSub));
});
document.querySelectorAll('[data-optical-sub]').forEach((btn) => {
  btn.addEventListener('click', () => switchOpticalSub(btn.dataset.opticalSub));
});
document.getElementById('vaultBadge')?.addEventListener('click', () => {
  activateTab('tab-vault');
  if (!ramKey) document.getElementById('vaultPass')?.focus();
});

// Scope chip toggles
document.querySelectorAll('.scope-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    chip.classList.toggle('active');
    refreshOutboundScopeEstimate();
  });
});

const urlMode = (new URLSearchParams(window.location.search).get('mode') || '').toLowerCase();
if (urlMode === 'walk' || urlMode === 'journal' || urlMode === 'overwhelm') {
  activateTab('tab-walk');
} else if (urlMode === 'fountain' || urlMode === 'qr') {
  activateTab('tab-optical');
  switchOpticalSub('scan');
} else if (urlMode === 'emit') {
  activateTab('tab-optical');
  switchOpticalSub('emit');
} else if (urlMode === '2fa' || urlMode === 'totp' || urlMode === 'otp') {
  activateTab('tab-2fa');
} else if (urlMode === 'vault') {
  activateTab('tab-vault');
} else if (urlMode === 'dsss' || urlMode === 'direct') {
  activateTab('tab-acoustic');
  switchAcousticSub('direct');
} else if (urlMode === 'pickup') {
  activateTab('tab-acoustic');
  switchAcousticSub('coupler');
  document.getElementById('btnListenRx')?.focus?.();
  log('Connected to Rig A — tap "1 · Pickup (Rig A)" (& Allow Mic); Rig A chirps once your mic is live.');
} else if (urlMode === 'dropoff') {
  activateTab('tab-acoustic');
  switchAcousticSub('coupler');
  document.getElementById('btnDropoffSync')?.focus?.();
  log('Connected to Rig B — tap "2 · Dropoff (Rig B)" (& Allow Mic); Rig B chirps once your mic is live.');
}

// Notify host `baffle` TUI that Pocket is open on the phone so `/sync` auto-transitions
fetch('/api/client-ready', {
  method: 'POST',
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify({
    mode: urlMode || 'default',
    secure: Boolean(window.isSecureContext),
    ua: navigator.userAgent || '',
  }),
}).catch(() => {});

// Spread-spectrum constellation visualizer
const specCanvas = document.getElementById('spectrumCanvas');
const specCtx = specCanvas?.getContext('2d');
let ringPhase = 0;
let activeEnergy = 0.08;

function drawConstellationRing() {
  if (!specCanvas || !specCtx) return;
  const w = specCanvas.width;
  const h = specCanvas.height;
  const cx = w / 2;
  const cy = h / 2;
  specCtx.fillStyle = '#05080d';
  specCtx.fillRect(0, 0, w, h);

  ringPhase += 0.025 + activeEnergy * 0.12;
  const dots = 72;
  for (let i = 0; i < dots; i++) {
    const a = (i / dots) * Math.PI * 2 + ringPhase * (i % 2 === 0 ? 1 : -0.7);
    const wave = Math.sin(a * 6 + ringPhase * 3) * (6 + activeEnergy * 22);
    const r = (i % 3 === 0 ? 54 : i % 3 === 1 ? 42 : 64) + wave;
    const x = cx + Math.cos(a) * r;
    const y = cy + Math.sin(a) * r;
    specCtx.fillStyle = i % 2 === 0 ? 'rgba(34,211,238,0.85)' : 'rgba(168,85,247,0.8)';
    specCtx.beginPath();
    specCtx.arc(x, y, i % 4 === 0 ? 2.3 : 1.5, 0, Math.PI * 2);
    specCtx.fill();
  }

  specCtx.fillStyle = '#e2e8f0';
  specCtx.font = '600 10.5px -apple-system, sans-serif';
  specCtx.textAlign = 'center';
  specCtx.fillText(activeEnergy > 0.2 ? 'TRANSCEIVING SPREAD SPECTRUM' : 'READY · AIR-GAP TRANSCEIVER', cx, cy + 4);
  activeEnergy = Math.max(0.08, activeEnergy * 0.95);
  requestAnimationFrame(drawConstellationRing);
}
requestAnimationFrame(drawConstellationRing);

// ============================================================================
// 3. Pocket Vault, API Keys, Offline Encryption Key Minter & Carried Sessions
// ============================================================================
const badge = document.getElementById('vaultBadge');
const vaultControls = document.getElementById('vaultControls');
const vaultList = document.getElementById('vaultList');
const sessionList = document.getElementById('sessionList');

function maskSecretPreview(slug, val, cat) {
  const s = String(val || '');
  if (revealedSlugs.has(slug)) {
    return s.length > 44 ? `${s.slice(0, 20)}…${s.slice(-14)} (${s.length}c)` : s;
  }
  if (cat === 'enc' && s.startsWith('{')) {
    try {
      const obj = JSON.parse(s);
      if (obj.publicKeySpkiB64) {
        return `${obj.alg || 'Keypair'} · pub ${obj.publicKeySpkiB64.slice(0, 12)}…`;
      }
    } catch {
      /* ignore */
    }
  }
  const head = s.length >= 10 && (cat === 'api' || cat === 'enc') ? `${s.slice(0, 4)}…` : '';
  return `${head}•••••• (${s.length}c)`;
}

function updateVaultBadgesAndCounts() {
  const allEntries = Object.keys(ramVaultEntries);
  const nonTotpCount = allEntries.filter((k) => !k.startsWith('totp/')).length;
  const totpCount = allEntries.length - nonTotpCount;
  const symCount = Object.keys(ramKeymap).length;

  const tabCountEl = document.getElementById('badgeVaultCount');
  if (tabCountEl) {
    if (ramKey && allEntries.length > 0) {
      tabCountEl.textContent = String(allEntries.length);
      tabCountEl.style.display = 'inline-block';
    } else {
      tabCountEl.style.display = 'none';
    }
  }

  const summaryBar = document.getElementById('vaultSummaryCounts');
  if (summaryBar) {
    const parts = [`${nonTotpCount} keys/secrets`];
    if (totpCount > 0) parts.push(`${totpCount} 2FA`);
    if (symCount > 0) parts.push(`${symCount} @sym`);
    summaryBar.textContent = parts.join(' · ');
  }

  const useVaultPskBtn = document.getElementById('btnUseVaultPsk');
  if (useVaultPskBtn) {
    useVaultPskBtn.style.display = ramKey && ramVaultEntries['sync/psk'] ? 'inline-flex' : 'none';
  }
  refreshOutboundScopeEstimate();
}

function renderVaultList() {
  if (!vaultList) return;
  updateVaultBadgesAndCounts();
  vaultList.innerHTML = '';

  const rows = Object.entries(ramVaultEntries)
    .filter(([slug]) => !slug.startsWith('totp/'))
    .map(([slug, val]) => {
      const meta = ramVaultMeta[slug] || {};
      const cat = classifyVaultSlug(slug, meta);
      return { slug, val, meta, cat };
    })
    .filter((item) => activeVaultFilter === 'all' || item.cat === activeVaultFilter)
    .sort((a, b) => a.cat.localeCompare(b.cat) || a.slug.localeCompare(b.slug));

  if (!rows.length) {
    const emptyLi = document.createElement('li');
    emptyLi.className = 'kv-item';
    emptyLi.style.color = 'var(--muted)';
    emptyLi.style.fontSize = '12px';
    emptyLi.textContent =
      activeVaultFilter === 'all'
        ? 'No keys or secrets yet — tap "+ Add / Mint Key" above, or scan /sync fountain --keys!'
        : `No ${activeVaultFilter.toUpperCase()} entries in Vault yet.`;
    vaultList.appendChild(emptyLi);
    return;
  }

  for (const { slug, val, meta, cat } of rows) {
    const li = document.createElement('li');
    li.className = 'kv-item';

    const top = document.createElement('div');
    top.className = 'kv-top';

    const titleGrp = document.createElement('div');
    titleGrp.className = 'kv-title-group';

    const catBadge = document.createElement('span');
    catBadge.className = `cat-badge ${cat}`;
    catBadge.textContent = cat === 'api' ? 'API' : cat === 'enc' ? 'ENC' : 'SECRET';

    const slugSpan = document.createElement('span');
    slugSpan.className = 'kv-slug';
    const provKey = SLUG_TO_PROVIDER[slug];
    slugSpan.textContent = provKey ? `${PROVIDER_LABELS[provKey] || provKey} (@vault:${slug})` : `@vault:${slug}`;

    titleGrp.append(catBadge, slugSpan);

    const metaTag = document.createElement('span');
    metaTag.className = 'mono-dim';
    if (meta.origins?.length) {
      metaTag.textContent = `📌 ${meta.origins.join(', ')}`;
    } else if (meta.alg) {
      metaTag.textContent = meta.alg;
    }

    top.append(titleGrp, metaTag);

    const bottom = document.createElement('div');
    bottom.className = 'kv-bottom';

    const previewSpan = document.createElement('span');
    previewSpan.className = 'kv-preview';
    previewSpan.textContent = maskSecretPreview(slug, val, cat);

    const actions = document.createElement('div');
    actions.className = 'kv-actions';

    const revealBtn = document.createElement('button');
    revealBtn.type = 'button';
    revealBtn.className = 'icon-btn';
    revealBtn.textContent = revealedSlugs.has(slug) ? 'Hide' : '👁';
    revealBtn.title = 'Toggle reveal';
    revealBtn.addEventListener('click', () => {
      if (revealedSlugs.has(slug)) revealedSlugs.delete(slug);
      else revealedSlugs.add(slug);
      renderVaultList();
    });

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'icon-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', () => copyTextWithToast(val, copyBtn));

    const beamBtn = document.createElement('button');
    beamBtn.type = 'button';
    beamBtn.className = 'icon-btn beam';
    beamBtn.textContent = '↗ Beam';
    beamBtn.title = 'Air-gap beam this single entry via Acoustic or Fountain-QR';
    beamBtn.addEventListener('click', () => openBeamSheet({ singleSlug: slug }));

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'icon-btn del';
    delBtn.textContent = '✕';
    delBtn.title = 'Delete from Pocket Vault';
    delBtn.addEventListener('click', async () => {
      delete ramVaultEntries[slug];
      delete ramVaultMeta[slug];
      revealedSlugs.delete(slug);
      await persistVault();
      renderVaultList();
      showToast(`Removed @vault:${slug}`, 'info');
    });

    actions.append(revealBtn, copyBtn, beamBtn, delBtn);
    bottom.append(previewSpan, actions);
    li.append(top, bottom);
    vaultList.appendChild(li);
  }
}

function renderSessionList() {
  if (!sessionList) return;
  sessionList.innerHTML = '';

  if (!carriedSessions.length) {
    const empty = document.createElement('li');
    empty.className = 'kv-item';
    empty.style.color = 'var(--muted)';
    empty.style.fontSize = '12px';
    empty.textContent = 'No carried sessions yet — run /sync pickup or /sync fountain on a rig!';
    sessionList.appendChild(empty);
  } else {
    carriedSessions.forEach((s, idx) => {
      const li = document.createElement('li');
      li.className = 'kv-item';

      const top = document.createElement('div');
      top.className = 'kv-top';

      const titleGrp = document.createElement('div');
      titleGrp.className = 'kv-title-group';
      const badgeEl = document.createElement('span');
      badgeEl.className = `cat-badge ${s.oneTimeKeyHex ? 'enc' : 'api'}`;
      badgeEl.textContent = s.oneTimeKeyHex ? 'FLEET' : 'BUNDLE';
      const tagSpan = document.createElement('span');
      tagSpan.className = 'kv-slug';
      tagSpan.textContent = s.tag || `bundle-${idx + 1}`;
      titleGrp.append(badgeEl, tagSpan);

      const whenSpan = document.createElement('span');
      whenSpan.className = 'mono-dim';
      whenSpan.textContent = s.importedAt || '';
      top.append(titleGrp, whenSpan);

      const bottom = document.createElement('div');
      bottom.className = 'kv-bottom';

      const details = [];
      if (s.sessionCount) details.push(`${s.sessionCount} sess`);
      if (s.turnCount) details.push(`${s.turnCount} turns`);
      if (s.symbolCount) details.push(`${s.symbolCount} @sym`);
      const kb = s.bytes >= 1024 ? `${(s.bytes / 1024).toFixed(1)} KB` : `${s.bytes || 0} B`;
      details.push(kb);

      const metaSpan = document.createElement('span');
      metaSpan.className = 'kv-preview';
      metaSpan.textContent = details.join(' · ');

      const actions = document.createElement('div');
      actions.className = 'kv-actions';

      const qrBtn = document.createElement('button');
      qrBtn.type = 'button';
      qrBtn.className = 'icon-btn beam';
      qrBtn.textContent = '💠 QR';
      qrBtn.addEventListener('click', () => {
        activateTab('tab-optical');
        switchOpticalSub('emit');
        refreshEmitSourceDropdown(`carried:${idx}`);
        startFountainEmission();
      });

      const saveBtn = document.createElement('button');
      saveBtn.type = 'button';
      saveBtn.className = 'icon-btn';
      saveBtn.textContent = '💾 File';
      saveBtn.addEventListener('click', () => {
        const bytes = getEntryBytes(s);
        if (!bytes) return showToast('No binary payload on entry', 'err');
        downloadBfPocketEntry(s, bytes);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'icon-btn del';
      delBtn.textContent = '✕';
      delBtn.addEventListener('click', async () => {
        carriedSessions.splice(idx, 1);
        await idbSet('sessions_v1', carriedSessions);
        renderSessionList();
      });

      actions.append(qrBtn, saveBtn, delBtn);
      bottom.append(metaSpan, actions);
      li.append(top, bottom);
      sessionList.appendChild(li);
    });
  }

  const cStat = document.getElementById('couplerStat');
  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  if (cStat) {
    cStat.textContent = armed ? `✓ Armed (${armed.sessionCount || 1} sess)` : 'Ready';
  }
  refreshButtonLabels();
  refreshEmitSourceDropdown();
  if (armed && !acousticBusy) {
    setHeroStatus(
      'ok',
      `✓ Armed with ${armed.sessionCount || 1} Encrypted Sessions`,
      'Run /sync dropoff on Rig B, then tap "2 · Dropoff" below.',
    );
  }
}

async function persistVault() {
  if (!ramKey) return;
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const payload = {
    v: 2,
    entries: ramVaultEntries,
    meta: ramVaultMeta,
    keymap: ramKeymap,
  };
  const pt = new TextEncoder().encode(JSON.stringify(payload));
  const ct = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, ramKey.key, pt);
  await idbSet('vault_v1', {
    salt: Array.from(ramKey.salt),
    iv: Array.from(iv),
    ct: Array.from(new Uint8Array(ct)),
  });
}

function setVaultUnlockedUiState(isUnlocked) {
  if (badge) {
    badge.textContent = isUnlocked ? 'Vault Unlocked' : 'Vault Locked';
    badge.classList.toggle('locked', !isUnlocked);
  }
  const lockedRow = document.getElementById('vaultLockedRow');
  const unlockedToolbar = document.getElementById('vaultUnlockedToolbar');
  if (lockedRow) lockedRow.style.display = isUnlocked ? 'none' : 'flex';
  if (unlockedToolbar) unlockedToolbar.style.display = isUnlocked ? 'block' : 'none';
  if (vaultControls) vaultControls.style.display = isUnlocked ? 'block' : 'none';
}

async function unlockPocketVaultWithPassphrase(pass) {
  if (!pass) {
    showToast('Enter your Vault passphrase', 'err');
    return false;
  }
  try {
    const existing = await idbGet('vault_v1');
    if (!existing) {
      const salt = crypto.getRandomValues(new Uint8Array(16));
      const key = await deriveAesKey(pass, salt);
      ramKey = { key, salt };
      ramVaultEntries = {};
      ramVaultMeta = {};
      ramKeymap = {};
      await persistVault();
      log('Initialized new encrypted Pocket Vault (AES-256-GCM + PBKDF2-SHA256).');
      showToast('Created & unlocked Pocket Vault', 'ok');
    } else {
      const salt = new Uint8Array(existing.salt);
      const key = await deriveAesKey(pass, salt);
      const pt = await crypto.subtle.decrypt(
        { name: 'AES-GCM', iv: new Uint8Array(existing.iv) },
        key,
        new Uint8Array(existing.ct),
      );
      const parsed = JSON.parse(new TextDecoder().decode(pt));
      ramKey = { key, salt };
      if (parsed && parsed.v === 2 && parsed.entries && typeof parsed.entries === 'object') {
        ramVaultEntries = { ...parsed.entries };
        ramVaultMeta = { ...(parsed.meta || {}) };
        ramKeymap = { ...(parsed.keymap || {}) };
      } else {
        // Transparent migration from v1 flat `{ slug: secret }` store
        ramVaultEntries = { ...(parsed || {}) };
        ramVaultMeta = {};
        ramKeymap = {};
      }
      log(`Unlocked Pocket Vault (${Object.keys(ramVaultEntries).length} entries).`);
      showToast(`Vault unlocked (${Object.keys(ramVaultEntries).length} entries)`, 'ok');
    }

    if (ramVaultEntries['sync/psk']) {
      const pskInp = document.getElementById('acousticPsk');
      if (pskInp && pskInp.value === 'baffle-pocket-sync') {
        pskInp.value = ramVaultEntries['sync/psk'];
        refreshPskUi();
      }
    }

    carriedSessions = await loadCarriedSessions();
    setVaultUnlockedUiState(true);
    const vp = document.getElementById('vaultPass');
    if (vp) vp.value = '';

    if (hasNativeSecureEnclaveBridge()) {
      callSecureEnclaveBridge('seal', { passphrase: pass }).catch(() => {});
    }

    // Auto-merge any staged air-gap bundle that arrived while Vault was locked!
    if (pendingIncomingBundle) {
      const staged = pendingIncomingBundle;
      pendingIncomingBundle = null;
      await mergeDecodedAirgapEnvelopeIntoVault(staged.envelope, staged.sourceLabel);
    }

    renderVaultList();
    renderSessionList();
    syncTotpUnlockUi();
    return true;
  } catch {
    showToast('Wrong passphrase or corrupted vault', 'err');
    return false;
  }
}

document.getElementById('btnUnlockVault')?.addEventListener('click', () => {
  const pass = document.getElementById('vaultPass')?.value || '';
  void unlockPocketVaultWithPassphrase(pass);
});
document.getElementById('vaultPass')?.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    void unlockPocketVaultWithPassphrase(e.currentTarget.value);
  }
});

// Vault Category Filter & Add / Mint Drawer Controls
document.querySelectorAll('#vaultCategoryFilter .f-pill').forEach((pill) => {
  pill.addEventListener('click', () => {
    activeVaultFilter = pill.dataset.vcat || 'all';
    document.querySelectorAll('#vaultCategoryFilter .f-pill').forEach((p) => {
      p.classList.toggle('active', p === pill);
    });
    renderVaultList();
  });
});

document.getElementById('btnToggleAddDrawer')?.addEventListener('click', () => {
  const d = document.getElementById('vaultAddDrawer');
  if (!d) return;
  d.style.display = d.style.display === 'none' ? 'block' : 'none';
});

document.querySelectorAll('#addKindTabs .seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const kind = btn.dataset.addKind;
    document.querySelectorAll('#addKindTabs .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.getElementById('addFormApi').style.display = kind === 'api' ? 'block' : 'none';
    document.getElementById('addFormEnc').style.display = kind === 'enc' ? 'block' : 'none';
    document.getElementById('addFormSecret').style.display = kind === 'secret' ? 'block' : 'none';
  });
});

document.getElementById('apiProviderSelect')?.addEventListener('change', (e) => {
  const customRow = document.getElementById('apiCustomSlugRow');
  if (customRow) customRow.style.display = e.target.value === 'custom' ? 'flex' : 'none';
});

document.getElementById('btnSaveApiKey')?.addEventListener('click', async () => {
  if (!ramKey) return showToast('Unlock Vault first', 'err');
  const sel = document.getElementById('apiProviderSelect')?.value || 'api/anthropic';
  const customSlug = document.getElementById('apiCustomSlug')?.value.trim().replace(/^@vault:/, '') || '';
  const slug = sel === 'custom' ? (customSlug.startsWith('api/') ? customSlug : `api/${customSlug}`) : sel;
  const val = document.getElementById('apiSecretInput')?.value.trim() || '';
  if (!slug || slug === 'api/' || !val) return showToast('Provide API provider & secret key', 'err');
  ramVaultEntries[slug] = val;
  ramVaultMeta[slug] = { ...(ramVaultMeta[slug] || {}), category: 'api', updatedAt: new Date().toISOString() };
  await persistVault();
  document.getElementById('apiSecretInput').value = '';
  if (document.getElementById('apiCustomSlug')) document.getElementById('apiCustomSlug').value = '';
  renderVaultList();
  showToast(`Saved @vault:${slug}`, 'ok');
  log(`Saved API key @vault:${slug} to encrypted Vault.`);
});

document.getElementById('btnMintEncKey')?.addEventListener('click', async () => {
  try {
    const preset = document.getElementById('encKeyPreset')?.value || 'aes256-hex';
    const minted = await generateOfflineCryptoKey(preset);
    const valInp = document.getElementById('encKeyValue');
    const nameInp = document.getElementById('encKeyName');
    if (valInp) valInp.value = minted.value;
    if (nameInp && !nameInp.value.trim()) {
      nameInp.value = `${minted.labelHint}-${Math.random().toString(16).slice(2, 6)}`;
    }
    showToast(`Minted ${minted.alg} offline in WebCrypto`, 'ok');
  } catch (err) {
    showToast(`Key mint error: ${err.message}`, 'err');
  }
});

document.getElementById('btnSaveEncKey')?.addEventListener('click', async () => {
  if (!ramKey) return showToast('Unlock Vault first', 'err');
  const rawName = document.getElementById('encKeyName')?.value.trim().replace(/^@vault:/, '').replace(/^key\//, '') || '';
  const val = document.getElementById('encKeyValue')?.value.trim() || '';
  const preset = document.getElementById('encKeyPreset')?.value || 'aes256-hex';
  if (!rawName || !val) return showToast('Enter key name & value (or tap ⚡ Mint)', 'err');
  const slug = rawName === 'sync/psk' || rawName.startsWith('modem/psk') ? rawName : `key/${rawName}`;
  const algLabel =
    preset === 'p256-keypair' ? 'ECDH-P256' : preset === 'psk-hex' ? 'PSK-128' : preset === 'key256-b64' ? '256b-B64' : 'AES-256';
  ramVaultEntries[slug] = val;
  ramVaultMeta[slug] = { category: 'enc', alg: algLabel, updatedAt: new Date().toISOString() };
  await persistVault();
  document.getElementById('encKeyName').value = '';
  document.getElementById('encKeyValue').value = '';
  renderVaultList();
  showToast(`Saved encryption key @vault:${slug}`, 'ok');
  log(`Saved encryption key @vault:${slug} (${algLabel}).`);
});

document.getElementById('btnSaveSecret')?.addEventListener('click', async () => {
  if (!ramKey) return showToast('Unlock Vault first', 'err');
  const slug = document.getElementById('newSlug')?.value.trim().replace(/^@vault:/, '') || '';
  const secret = document.getElementById('newSecret')?.value || '';
  const rawOrigins = document.getElementById('newOrigins')?.value.trim() || '';
  if (!slug || !secret) return showToast('Enter both slug and secret value', 'err');
  const origins = rawOrigins
    ? rawOrigins
        .split(/[\s,]+/)
        .map((o) => o.trim().toLowerCase().replace(/^\*\./, ''))
        .filter(Boolean)
    : [];
  ramVaultEntries[slug] = secret;
  ramVaultMeta[slug] = {
    category: classifyVaultSlug(slug),
    ...(origins.length ? { origins } : {}),
    updatedAt: new Date().toISOString(),
  };
  await persistVault();
  document.getElementById('newSlug').value = '';
  document.getElementById('newSecret').value = '';
  if (document.getElementById('newOrigins')) document.getElementById('newOrigins').value = '';
  renderVaultList();
  syncTotpUnlockUi();
  showToast(`Saved @vault:${slug}`, 'ok');
  log(`Saved @vault:${slug}${origins.length ? ` [pinned: ${origins.join(', ')}]` : ''} to encrypted Vault.`);
});

document.getElementById('btnLockVault')?.addEventListener('click', () => {
  ramKey = null;
  ramVaultEntries = {};
  ramVaultMeta = {};
  ramKeymap = {};
  revealedSlugs.clear();
  setVaultUnlockedUiState(false);
  if (vaultList) vaultList.innerHTML = '';
  updateVaultBadgesAndCounts();
  syncTotpUnlockUi();
  showToast('Wiped decrypted keys from RAM', 'info');
  log('Wiped decrypted keys from iPhone RAM.');
});

document.getElementById('btnBeamAllVault')?.addEventListener('click', () => {
  openBeamSheet({ singleSlug: null });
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
        await unlockPocketVaultWithPassphrase(res.passphrase);
      } else if (res?.error) {
        showToast(res.error, 'err');
        log(`Face ID note: ${res.error}`);
      }
    });
  }
}

// ── Rig Phone Unlock: scan 10s challenge QR → Face ID/passcode → sealed P-256 POST ──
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
  const setStatus = (msg) => {
    if (statusEl) {
      statusEl.style.display = 'block';
      statusEl.textContent = msg;
    }
  };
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
    const typed = prompt('Enter rig vault passphrase (sealed via P-256 ECDH to rig):');
    if (!typed) {
      setStatus('✗ Cancelled');
      return;
    }
    passphrase = typed;
  }
  setStatus('🔒 Sealing passphrase to rig P-256 challenge key…');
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
      if (hasNativeSecureEnclaveBridge() && /^https:\/\//i.test(challenge.url)) {
        r = await postEnvelope(challenge.url.replace(/^https:\/\//i, 'http://'));
      } else {
        throw netErr;
      }
    }
    const data = await r.json().catch(() => ({}));
    if (!r.ok || !data.ok) {
      setStatus(`✗ ${data.error || 'Unlock failed — challenge may have expired'}`);
      showToast(data.error || 'Rig unlock failed', 'err');
      return;
    }
    setStatus('✓ Rig vault unlocked (10m reveal/admin window active)');
    showToast('✓ Rig vault unlocked!', 'ok');
    log('✓ Rig vault unlocked via 10s P-256 phone challenge.');
  } catch (err) {
    setStatus(`✗ ${err.message}`);
    showToast(`Unlock error: ${err.message}`, 'err');
  }
}

document.getElementById('btnScanUnlockQr')?.addEventListener('click', async () => {
  const videoEl = document.getElementById('unlockQrVideo');
  const statusEl = document.getElementById('unlockScanStatus');
  const stopBtn = document.getElementById('btnStopUnlockScan');
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera API unavailable — open over HTTPS.');
    stopUnlockScan();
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
        } catch {
          /* next frame */
        } finally {
          unlockScanBusy = false;
        }
      }
      if (unlockScanStream) unlockScanRaf = requestAnimationFrame(tick);
    };
    unlockScanRaf = requestAnimationFrame(tick);
  } catch (err) {
    if (statusEl) {
      statusEl.style.display = 'block';
      statusEl.textContent = `Camera error: ${err.message}`;
    }
  }
});
document.getElementById('btnStopUnlockScan')?.addEventListener('click', stopUnlockScan);

// ============================================================================
// 4. Unified Air-Gap Ingest & Outbound Bundle Engine (INTO & OUT OF Pocket)
// ============================================================================
async function mergeDecodedAirgapEnvelopeIntoVault(envelope, sourceLabel = 'Air-Gap') {
  let importedApi = 0;
  let importedEnc = 0;
  let importedSecrets = 0;
  let importedTotp = 0;

  const incomingMeta = envelope.vaultMeta && typeof envelope.vaultMeta === 'object' ? envelope.vaultMeta : {};
  const incomingEntries = { ...(envelope.vaultEntries || {}) };

  for (const [prov, val] of Object.entries(envelope.apiKeys || {})) {
    if (!val) continue;
    const slug = `api/${String(prov).toLowerCase()}`;
    if (!incomingEntries[slug]) incomingEntries[slug] = String(val);
    incomingMeta[slug] = { ...(incomingMeta[slug] || {}), category: 'api' };
  }

  for (const [kName, val] of Object.entries(envelope.encryptionKeys || {})) {
    if (!val) continue;
    const clean = String(kName).replace(/^@vault:/, '').replace(/^key\//, '');
    const slug = `key/${clean}`;
    if (!incomingEntries[slug]) {
      incomingEntries[slug] = typeof val === 'string' ? val : JSON.stringify(val);
    }
    incomingMeta[slug] = { ...(incomingMeta[slug] || {}), category: 'enc' };
  }

  for (const [slug, val] of Object.entries(incomingEntries)) {
    ramVaultEntries[slug] = String(val);
    const meta = incomingMeta[slug] || {};
    const cat = classifyVaultSlug(slug, meta);
    ramVaultMeta[slug] = { ...(ramVaultMeta[slug] || {}), ...meta, category: cat, updatedAt: new Date().toISOString() };
    if (cat === 'api') importedApi++;
    else if (cat === 'enc') importedEnc++;
    else if (cat === 'totp') importedTotp++;
    else importedSecrets++;
  }

  let importedSyms = 0;
  if (envelope.keymap && typeof envelope.keymap === 'object') {
    for (const [sym, realVal] of Object.entries(envelope.keymap)) {
      ramKeymap[sym] = String(realVal);
      importedSyms++;
    }
  }

  await persistVault();
  renderVaultList();
  syncTotpUnlockUi();

  const parts = [];
  if (importedApi) parts.push(`${importedApi} API key${importedApi > 1 ? 's' : ''}`);
  if (importedEnc) parts.push(`${importedEnc} enc key${importedEnc > 1 ? 's' : ''}`);
  if (importedSecrets) parts.push(`${importedSecrets} secret${importedSecrets > 1 ? 's' : ''}`);
  if (importedTotp) parts.push(`${importedTotp} 2FA seed${importedTotp > 1 ? 's' : ''}`);
  if (importedSyms) parts.push(`${importedSyms} @sym`);

  const summaryMsg = parts.length
    ? `✓ Merged ${parts.join(', ')} into Pocket Vault (${sourceLabel})`
    : `✓ Verified bundle from ${sourceLabel}`;
  showToast(summaryMsg, 'ok');
  log(summaryMsg);
  renderIncomingBundleCard(null);
}

function renderIncomingBundleCard(info) {
  const box = document.getElementById('incomingBundleCard');
  if (!box) return;
  if (!info) {
    box.style.display = 'none';
    box.innerHTML = '';
    return;
  }
  box.style.display = 'block';
  const { summary, sourceLabel, lockedNeedsMerge, undecryptableNote } = info;
  const badges = [];
  if (summary?.sessionCount) badges.push(`${summary.sessionCount} session(s) (${summary.turnCount || 0} turns)`);
  if (summary?.apiKeyCount) badges.push(`${summary.apiKeyCount} API key(s)`);
  if (summary?.encKeyCount) badges.push(`${summary.encKeyCount} enc key(s)`);
  if (summary?.secretCount) badges.push(`${summary.secretCount} @vault secret(s)`);
  if (summary?.totpCount) badges.push(`${summary.totpCount} 2FA seed(s)`);
  if (summary?.symbolCount) badges.push(`${summary.symbolCount} @sym tokens`);

  box.innerHTML = '';
  const title = document.createElement('div');
  title.style.fontWeight = '700';
  title.style.color = undecryptableNote ? 'var(--amber)' : 'var(--green)';
  title.textContent = undecryptableNote
    ? `✓ Stored Encrypted Capsule (${sourceLabel})`
    : `✓ Air-Gap Bundle Received (${sourceLabel})`;
  box.appendChild(title);

  const detail = document.createElement('div');
  detail.style.color = 'var(--text)';
  detail.style.marginTop = '4px';
  detail.textContent = undecryptableNote || (badges.length ? badges.join(' · ') : 'Verified air-gap payload');
  box.appendChild(detail);

  if (lockedNeedsMerge) {
    const unlockPrompt = document.createElement('div');
    unlockPrompt.style.marginTop = '8px';
    const row = document.createElement('div');
    row.className = 'row';
    row.style.marginBottom = '0';
    const passInp = document.createElement('input');
    passInp.type = 'password';
    passInp.placeholder = 'Unlock Vault to save keys…';
    const mergeBtn = document.createElement('button');
    mergeBtn.type = 'button';
    mergeBtn.className = 'btn green';
    mergeBtn.style.flex = '0 0 132px';
    mergeBtn.style.minHeight = '38px';
    mergeBtn.textContent = 'Unlock & Save';
    mergeBtn.addEventListener('click', async () => {
      await unlockPocketVaultWithPassphrase(passInp.value);
    });
    row.append(passInp, mergeBtn);
    unlockPrompt.appendChild(row);
    box.appendChild(unlockPrompt);
  }
}

/**
 * Ingest an encrypted `0xBF59` bundle received via Fountain-QR, Direct Acoustic RX, `BF2:` paste, or `.bfpocket` file.
 */
async function ingestEncryptedAirgapBytes(rawBytes, { sourceLabel = 'Air-Gap', tagHint = '' } = {}) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);

  // Case 1: Isomorphic WebCrypto `0xBF59 v3` Air-Gap Bundle
  if (bytes.length >= 48 && bytes[0] === 0xbf && bytes[1] === 0x59 && bytes[2] === AIRGAP_CIPHER_WEBCRYPTO) {
    try {
      const { envelope, summary } = await unpackAirgapBundle(bytes, { psk: currentPsk() });
      const sessions = Array.isArray(envelope.sessions) ? envelope.sessions : [];
      if (sessions.length > 0 || (Array.isArray(envelope.transcript) && envelope.transcript.length > 0)) {
        const sid = envelope.sessionId || sessions[0]?.sessionId || tagHint || 'airgap';
        const entry = {
          tag: `session-${String(sid).slice(0, 12)}`,
          bytes: bytes.length,
          sessionCount: summary.sessionCount || 1,
          turnCount: summary.turnCount || 0,
          symbolCount: summary.symbolCount || 0,
          decodedSessions: sessions.length
            ? sessions
            : [{ sessionId: sid, meta: envelope.meta || { id: sid }, transcript: envelope.transcript || [] }],
          decodedKeymap: envelope.keymap || {},
          rawBytes: bytes,
          importedAt: new Date().toLocaleTimeString(),
        };
        carriedSessions = [entry, ...carriedSessions.filter((x) => x.tag !== entry.tag).slice(0, 18)];
        await idbSet('sessions_v1', carriedSessions);
        renderSessionList();
      }

      const hasVaultAssets = summary.totalVaultItems > 0 || summary.symbolCount > 0;
      if (hasVaultAssets) {
        if (ramKey) {
          await mergeDecodedAirgapEnvelopeIntoVault(envelope, sourceLabel);
          renderIncomingBundleCard({ summary, sourceLabel, lockedNeedsMerge: false });
        } else {
          pendingIncomingBundle = { envelope, summary, sourceLabel };
          renderIncomingBundleCard({ summary, sourceLabel, lockedNeedsMerge: true });
          showToast('Bundle decrypted! Unlock Vault to save keys.', 'info');
        }
      } else {
        renderIncomingBundleCard({ summary, sourceLabel, lockedNeedsMerge: false });
        showToast(`✓ Imported ${summary.sessionCount || 1} session(s) via ${sourceLabel}`, 'ok');
      }
      return { decrypted: true, summary };
    } catch (err) {
      // Wrong PSK on phone — still keep opaque capsule so operator can carry it or fix PSK!
      const fallbackTag = tagHint || bytesToHex(bytes.subarray(4, 8));
      const entry = {
        tag: `capsule-${fallbackTag}`,
        bytes: bytes.length,
        rawBytes: bytes,
        importedAt: new Date().toLocaleTimeString(),
      };
      carriedSessions = [entry, ...carriedSessions.slice(0, 18)];
      await idbSet('sessions_v1', carriedSessions);
      renderSessionList();
      renderIncomingBundleCard({
        sourceLabel,
        undecryptableNote: `Saved ${bytes.length} B encrypted capsule (tap PSK pill at top if you want to decrypt keys locally: ${err.message}).`,
      });
      showToast('Stored encrypted capsule (check PSK to decrypt locally)', 'info');
      return { decrypted: false };
    }
  }

  // Case 2: Legacy `0xBF59 v1/v2` (`XChaCha20-Poly1305`) opaque courier capsule
  if (isAirgapBundleBytes(bytes)) {
    const entry = {
      tag: `bundle-${tagHint || bytes.length}`,
      bytes: bytes.length,
      rawBytes: bytes,
      importedAt: new Date().toLocaleTimeString(),
    };
    carriedSessions = [entry, ...carriedSessions.slice(0, 18)];
    await idbSet('sessions_v1', carriedSessions);
    renderSessionList();
    renderIncomingBundleCard({
      sourceLabel,
      undecryptableNote: `Carried ${bytes.length} B encrypted Rig capsule — ready to re-emit via Fountain-QR or Save .bfpocket.`,
    });
    showToast(`Stored ${bytes.length} B encrypted capsule`, 'ok');
    return { decrypted: false };
  }

  // Case 3: Plain JSON keyring fallback
  try {
    const parsed = JSON.parse(new TextDecoder().decode(bytes));
    if (parsed?.vault && typeof parsed.vault === 'object') {
      if (!ramKey) {
        pendingIncomingBundle = {
          envelope: { vaultEntries: parsed.vault },
          summary: { totalVaultItems: Object.keys(parsed.vault).length },
          sourceLabel,
        };
        renderIncomingBundleCard({
          summary: { secretCount: Object.keys(parsed.vault).length },
          sourceLabel,
          lockedNeedsMerge: true,
        });
        return { decrypted: true };
      }
      await mergeDecodedAirgapEnvelopeIntoVault({ vaultEntries: parsed.vault }, sourceLabel);
      return { decrypted: true };
    }
  } catch {
    /* not JSON */
  }
  throw new Error('Unrecognized air-gap bundle header');
}

function getActiveScopes(containerId) {
  const scopes = new Set();
  document.querySelectorAll(`#${containerId} .scope-chip.active`).forEach((el) => {
    if (el.dataset.scope) scopes.add(el.dataset.scope);
  });
  return scopes;
}

/**
 * Assemble & encrypt a `0xBF59 v3` WebCrypto AES-256-GCM Air-Gap Bundle from Pocket's unlocked Vault
 * and/or carried sessions.
 */
async function buildOutboundAirgapBundle({
  scopes = new Set(['api', 'enc', 'secret', 'totp', 'sessions']),
  singleSlug = null,
  sourceMode = 'selected',
} = {}) {
  // If user explicitly picked a carried raw bundle from `#emitSourceSelect`, emit its exact bytes!
  if (!singleSlug && sourceMode.startsWith('carried:')) {
    const idx = Number(sourceMode.split(':')[1]);
    const picked = carriedSessions[idx];
    const raw = picked ? getEntryBytes(picked) : null;
    if (!raw) throw new Error('Selected session bundle has no binary payload');
    return {
      encryptedBytes: raw,
      label: picked.tag || `session-${idx + 1}`,
      itemCount: picked.sessionCount || 1,
    };
  }

  const vaultEntries = {};
  const vaultMeta = {};
  let count = 0;

  if (singleSlug) {
    if (!ramKey || !(singleSlug in ramVaultEntries)) {
      throw new Error('Unlock Pocket Vault first to beam this entry');
    }
    vaultEntries[singleSlug] = ramVaultEntries[singleSlug];
    if (ramVaultMeta[singleSlug]) vaultMeta[singleSlug] = ramVaultMeta[singleSlug];
    count = 1;
  } else if (ramKey) {
    for (const [slug, val] of Object.entries(ramVaultEntries)) {
      const meta = ramVaultMeta[slug] || {};
      const cat = classifyVaultSlug(slug, meta);
      if (scopes.has(cat)) {
        vaultEntries[slug] = val;
        if (Object.keys(meta).length) vaultMeta[slug] = meta;
        count++;
      }
    }
  }

  const sessions = [];
  let mergedKeymap = { ...ramKeymap };
  if (!singleSlug && scopes.has('sessions')) {
    for (const s of carriedSessions) {
      if (Array.isArray(s.decodedSessions) && s.decodedSessions.length > 0) {
        sessions.push(...s.decodedSessions);
        if (s.decodedKeymap) mergedKeymap = { ...mergedKeymap, ...s.decodedKeymap };
        count += s.decodedSessions.length;
      }
    }
  }

  // Fallback: if Vault is locked and no decoded sessions are selected, but there is an opaque carried session, emit it
  if (count === 0 && !singleSlug && scopes.has('sessions') && carriedSessions.length > 0) {
    const latestBytes = getEntryBytes(carriedSessions[0]);
    if (latestBytes) {
      return {
        encryptedBytes: latestBytes,
        label: carriedSessions[0].tag || 'carried-bundle',
        itemCount: carriedSessions[0].sessionCount || 1,
      };
    }
  }

  if (count === 0 && Object.keys(mergedKeymap).length === 0) {
    throw new Error(
      ramKey
        ? 'No matching keys/sessions in selected scope — add keys in Vault or toggle scope chips.'
        : 'Unlock Pocket Vault (or carry a session) before beaming out.',
    );
  }

  const packed = await packAirgapBundle(
    {
      source: 'pocket',
      sessions,
      keymap: mergedKeymap,
      vaultEntries,
      vaultMeta,
    },
    { psk: currentPsk() },
  );

  return {
    encryptedBytes: packed.encryptedBytes,
    label: singleSlug ? slugToFilename(singleSlug) : `pocket-airgap-${count}items`,
    itemCount: count,
    summary: packed.summary,
  };
}

function slugToFilename(slug) {
  return String(slug || 'key').replace(/[^a-zA-Z0-9_.-]+/g, '-');
}

function refreshOutboundScopeEstimate() {
  const badgeEl = document.getElementById('acousticEstBadge');
  if (!badgeEl) return;
  if (!ramKey) {
    badgeEl.textContent = 'Unlock Vault';
    return;
  }
  const scopes = getActiveScopes('acousticScopeChips');
  let selectedCount = 0;
  let approxChars = 48;
  for (const [slug, val] of Object.entries(ramVaultEntries)) {
    const cat = classifyVaultSlug(slug, ramVaultMeta[slug]);
    if (scopes.has(cat)) {
      selectedCount++;
      approxChars += slug.length + String(val).length + 12;
    }
  }
  const estSec = Math.max(1.8, Math.min(18, (approxChars * 0.72 * 8) / 125)).toFixed(1);
  badgeEl.textContent = selectedCount > 0 ? `${selectedCount} item(s) · ~${estSec}s` : '0 selected';
}

function refreshEmitSourceDropdown(selectValue = null) {
  const sel = document.getElementById('emitSourceSelect');
  if (!sel) return;
  const prev = selectValue || sel.value || 'selected';
  sel.innerHTML = '';

  const optDefault = document.createElement('option');
  optDefault.value = 'selected';
  optDefault.textContent = ramKey
    ? `Selected Vault & Sessions (${Object.keys(ramVaultEntries).length} vault)`
    : 'Selected Scope (Unlock Vault for Keys)';
  sel.appendChild(optDefault);

  carriedSessions.forEach((s, idx) => {
    const opt = document.createElement('option');
    opt.value = `carried:${idx}`;
    const kb = s.bytes >= 1024 ? `${(s.bytes / 1024).toFixed(1)}KB` : `${s.bytes || 0}B`;
    opt.textContent = `Carried: ${s.tag} (${kb})`;
    sel.appendChild(opt);
  });

  if ([...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

// Bottom Sheet Air-Gap Export Controller (for single-item or full-vault 1-tap beam)
let activeSheetTargetSlug = null;

function openBeamSheet({ singleSlug = null } = {}) {
  activeSheetTargetSlug = singleSlug;
  const backdrop = document.getElementById('beamSheetBackdrop');
  const titleEl = document.getElementById('beamSheetTitle');
  const descEl = document.getElementById('beamSheetDesc');
  if (!backdrop) return;
  const pskTag = pskFingerprint4(currentPsk());
  if (titleEl) {
    titleEl.textContent = singleSlug ? `Air-Gap Beam: @vault:${singleSlug}` : 'Air-Gap Export All Unlocked Keys';
  }
  if (descEl) {
    descEl.textContent = `Sealed with AES-256-GCM under PSK #${pskTag}. Choose outbound physics channel:`;
  }
  backdrop.style.display = 'flex';
}

function closeBeamSheet() {
  const backdrop = document.getElementById('beamSheetBackdrop');
  if (backdrop) backdrop.style.display = 'none';
}

document.getElementById('btnCloseBeamSheet')?.addEventListener('click', closeBeamSheet);
document.getElementById('beamSheetBackdrop')?.addEventListener('click', (e) => {
  if (e.target.id === 'beamSheetBackdrop') closeBeamSheet();
});

document.getElementById('btnSheetChirpAudio')?.addEventListener('click', async () => {
  const slug = activeSheetTargetSlug;
  closeBeamSheet();
  activateTab('tab-acoustic');
  switchAcousticSub('direct');
  await transmitDirectAcousticKeyring({ singleSlug: slug });
});

document.getElementById('btnSheetStreamQr')?.addEventListener('click', async () => {
  const slug = activeSheetTargetSlug;
  closeBeamSheet();
  activateTab('tab-optical');
  switchOpticalSub('emit');
  await startFountainEmission({ singleSlug: slug });
});

document.getElementById('btnSheetCopyBf2')?.addEventListener('click', async (ev) => {
  try {
    const built = await buildOutboundAirgapBundle({ singleSlug: activeSheetTargetSlug });
    const armored = encodeArmoredBundle(built.encryptedBytes);
    await copyTextWithToast(armored, ev.currentTarget, '✓ Copied BF2:');
    showToast(`Copied BF2: envelope (${built.encryptedBytes.length} B) — run /sync ingest on rig`, 'ok');
    closeBeamSheet();
  } catch (err) {
    showToast(err.message, 'err');
  }
});

document.getElementById('btnSheetSaveFile')?.addEventListener('click', async () => {
  try {
    const built = await buildOutboundAirgapBundle({ singleSlug: activeSheetTargetSlug });
    downloadAirgapBfPocket(built.label, built.encryptedBytes, built.summary);
    closeBeamSheet();
  } catch (err) {
    showToast(err.message, 'err');
  }
});

// ============================================================================
// 5. Acoustic Spread-Spectrum DSP + Walk-Across Coupler + Direct Keyring TX/RX
// ============================================================================
async function sha256PskBytes(pskText) {
  const txt = pskText.trim();
  if (/^[0-9a-fA-F]{64}$/.test(txt)) {
    return hexToBytes(txt);
  }
  const enc = new TextEncoder().encode(`baffle-modem-psk-v1:${txt}`);
  const hash = await crypto.subtle.digest('SHA-256', enc);
  return new Uint8Array(hash);
}

async function hmacSha256Trunc11(pskBytes, dataBytes) {
  const key = await crypto.subtle.importKey('raw', pskBytes, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const sig = new Uint8Array(await crypto.subtle.sign('HMAC', key, dataBytes));
  return sig.subarray(0, 11);
}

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
  const ctAndTagA = wireBytes.subarray(15);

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
  if (!isCouplerTicketBytes(buf)) return null;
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

function postAcousticDiag(payload) {
  fetch('/api/acoustic-diag', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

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
  const pskBytes = await sha256PskBytes(cleanPsk);
  const pskTag = pskFingerprint4(cleanPsk);
  const couplerStatEl = document.getElementById('couplerStat');
  const meterWrap = document.getElementById('listenMeterWrap');
  const meterText = document.getElementById('listenMeterText');
  const meterDb = document.getElementById('listenMeterDb');
  const meterFill = document.getElementById('listenMeterFill');

  if (couplerStatEl && role !== 'direct-rx') couplerStatEl.textContent = 'Opening Mic…';
  if (role !== 'direct-rx') {
    setHeroStatus('busy', 'Opening iPhone Microphone…', 'Tap Allow if iOS asks for microphone access.');
  }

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
  if (role !== 'direct-rx') {
    setHeroStatus(
      'busy',
      role === 'dropoff' ? 'Listening for Rig B Beacon…' : 'Listening for Rig A Chirp…',
      role === 'dropoff'
        ? 'Hold near Rig B speakers (press Space on Rig B if not chirping yet).'
        : 'Hold near Rig A speakers — auto-chirps now!',
    );
  }

  const directStatEl = document.getElementById('directRxStat');
  const uiTimer = setInterval(() => {
    const elapsed = Date.now() - startedAt;
    const remSec = Math.max(0, (durationMs - elapsed) / 1000).toFixed(1);
    const db = latestChunkPeak > 0 ? Math.round(20 * Math.log10(latestChunkPeak / 32768) * 10) / 10 : -100;
    const pct = Math.max(4, Math.min(100, Math.round(((db + 65) / 60) * 100)));
    if (role === 'direct-rx') {
      if (directStatEl) directStatEl.textContent = `Listening ${remSec}s (${db}dB)`;
    } else if (couplerStatEl) {
      couplerStatEl.textContent = `Listening ${remSec}s`;
    }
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
  if (role === 'direct-rx') {
    if (directStatEl) directStatEl.textContent = 'Decoding DSP…';
  } else {
    if (couplerStatEl) couplerStatEl.textContent = 'Decoding DSP…';
    setHeroStatus('busy', 'Decoding Spread-Spectrum Frame…', 'Running Reed-Solomon FEC + clock-skew search…');
  }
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
    let res;
    if (mode === 'dsss') {
      try {
        // Match Rig `/sync pickup|dropoff|dsss-tx` string PSK first, with SHA-256 `normalizePsk` fallback
        res = demodulateDsss(pcm16k, { psk: cleanPsk, sampleRate: 16000 });
      } catch (firstErr) {
        try {
          res = demodulateDsss(pcm16k, { psk: pskBytes, sampleRate: 16000 });
        } catch {
          throw firstErr;
        }
      }
    } else {
      res = demodulateCss(pcm16k, { sampleRate: 16000 });
    }
    const d = res.diag || {};
    log(
      `RX DSP lock: lock@${d.lockOffsetMs ?? '?'}ms · corr=${d.peakToMeanDb ?? '?'}dB · skew=${d.skewPpm ?? 0}ppm · fecFixed=${d.rsCorrectedBytes ?? 0}B · mic=${rawStats.dbfs}dBFS`,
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
      `RX diag: mic=${rawStats.dbfs}dBFS (peak=${rawStats.peak}, dur=${rawStats.durationMs}ms @ ${actualRate}Hz) · ` +
        `codeMatch=${d.pilotCodeMatchPct ?? '?'}% · corr=${d.peakToMeanDb ?? '?'}dB · psk#${pskTag}`,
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

// Direct Pure-Audio Keyring Receive INTO Pocket (`/sync dsss-tx [--keys]`)
document.getElementById('btnDirectAcousticRx')?.addEventListener('click', async () => {
  if (acousticBusy) return;
  const directStatEl = document.getElementById('directRxStat');
  setAcousticBusy(true, 'btnDirectAcousticRx', true);
  try {
    const mode = currentAcousticMode();
    const pskStr = currentPsk();
    showToast(`Listening 11s for ${mode.toUpperCase()} bundle…`, 'info');
    const res = await listenAcousticWindow(11000, mode, pskStr, { role: 'direct-rx' });
    if (isCouplerTicketBytes(res.payload)) {
      switchAcousticSub('coupler');
      showToast('Heard a Rig Coupler Ticket — use Coupler Pickup/Dropoff!', 'info');
      return;
    }
    await ingestEncryptedAirgapBytes(res.payload, { sourceLabel: `${mode.toUpperCase()} Audio` });
    if (directStatEl) directStatEl.textContent = '✓ Received!';
  } catch (err) {
    const cancelled = /Cancelled/i.test(err.message || '');
    if (directStatEl) directStatEl.textContent = cancelled ? 'Zero-Network' : 'Retry RX';
    if (!cancelled) showToast(`Acoustic RX: ${err.message}`, 'err');
  } finally {
    setAcousticBusy(false);
  }
});

// Direct Pure-Audio Keyring Beam OUT OF Pocket (`-> /sync dsss-rx` or `css-rx`)
async function transmitDirectAcousticKeyring({ singleSlug = null } = {}) {
  if (acousticBusy) return;
  setAcousticBusy(true, 'btnChirpTx', false);
  const btn = document.getElementById('btnChirpTx');
  const prevLabel = btn?.textContent || '🔊 Chirp Selected Keyring to Rig';
  try {
    const mode = currentAcousticMode();
    const pskStr = currentPsk();
    const scopes = getActiveScopes('acousticScopeChips');
    const built = await buildOutboundAirgapBundle({ scopes, singleSlug });

    if (built.encryptedBytes.length > 1400) {
      throw new Error(
        `Bundle is ${built.encryptedBytes.length} B — use Fountain-QR for large payloads (>1.4 KB) or uncheck large scopes.`,
      );
    }
    if (btn) btn.textContent = `🔊 Beaming ${built.encryptedBytes.length} B (${mode.toUpperCase()})…`;
    showToast(`Beaming ${built.encryptedBytes.length} B encrypted keyring…`, 'info');
    log(`Beaming ${built.encryptedBytes.length}B AES-256-GCM bundle via ${mode.toUpperCase()} (psk#${pskFingerprint4(pskStr)})…`);
    const mod = await playAcousticPayload(built.encryptedBytes, mode, pskStr);
    showToast(`✓ Beamed ${built.itemCount} item(s) (${(mod.durationMs / 1000).toFixed(1)}s)`, 'ok');
    log(`✓ Air-gap keyring beamed (${mod.durationMs}ms).`);
  } catch (err) {
    showToast(err.message, 'err');
    log(`TX error: ${err.message}`);
  } finally {
    if (btn) btn.textContent = prevLabel;
    setAcousticBusy(false);
  }
}

document.getElementById('btnChirpTx')?.addEventListener('click', () => {
  void transmitDirectAcousticKeyring({ singleSlug: null });
});

// ============================================================================
// 5b. Cross-Origin `.bfpocket` Container & Walk-Across Coupler (`0xBF59`)
// ============================================================================
const WINDOW_CARRY_PREFIX = 'BAFFLE_CARRY_V1:';

function saveCrossTabCarry(metaOnlyEntry, rawBytes) {
  try {
    if (rawBytes && rawBytes.length <= 16 * 1024 * 1024) {
      const payload = { ...metaOnlyEntry, rawBytesB64: bytesToBase64(rawBytes) };
      window.name = WINDOW_CARRY_PREFIX + JSON.stringify(payload);
    }
  } catch {
    /* window.name quota exceeded */
  }
}

async function loadCarriedSessions() {
  let list = [];
  try {
    list = (await idbGet('sessions_v1')) || [];
  } catch {
    list = [];
  }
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
  if (!entry) return null;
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

function triggerBlobDownload(bytes, filename) {
  const blob = new Blob([bytes], { type: 'application/octet-stream' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(a.href);
    a.remove();
  }, 2000);
}

function downloadBfPocketEntry(entry, encBytes) {
  try {
    const out = packBfPocketContainer(
      {
        kind: entry.oneTimeKeyHex ? 'coupler-fleet' : 'airgap-v2',
        tag: entry.tag,
        sessionCount: entry.sessionCount || 1,
        dropIdHex: entry.dropIdHex || undefined,
        oneTimeKeyHex: entry.oneTimeKeyHex || undefined,
        importedAt: entry.importedAt,
      },
      encBytes,
    );
    triggerBlobDownload(out, `${entry.tag || 'baffle-bundle'}.bfpocket`);
    showToast(`Saved ${entry.tag || 'baffle-bundle'}.bfpocket`, 'ok');
  } catch (e) {
    showToast(`Save error: ${e.message}`, 'err');
  }
}

function downloadAirgapBfPocket(label, encryptedBytes, summary = null) {
  const out = packBfPocketContainer(
    {
      kind: 'airgap-v2',
      tag: label,
      pskTag: pskFingerprint4(currentPsk()),
      summary,
    },
    encryptedBytes,
  );
  triggerBlobDownload(out, `${label}.bfpocket`);
  showToast(`Saved ${label}.bfpocket (${encryptedBytes.length} B)`, 'ok');
  log(`Exported encrypted ${label}.bfpocket — import on any rig with: /sync ingest ${label}.bfpocket`);
}

async function importAnyBfPocketFile(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  if (buf.length >= 16 && buf[0] === 0x42 && buf[1] === 0x46 && buf[2] === 0x50 && buf[3] === 0x4b) {
    const { header: hdr, payloadBytes: encBytes } = unpackBfPocketContainer(buf);
    if (hdr.oneTimeKeyHex || (encBytes[0] === 0xbf && encBytes[1] === 0x5a)) {
      const entry = {
        tag: hdr.tag || `fleet-${String(hdr.dropIdHex || '').slice(0, 8)}`,
        bytes: encBytes.length,
        sessionCount: hdr.sessionCount || 1,
        dropIdHex: hdr.dropIdHex || '0000000000000000',
        oneTimeKeyHex: hdr.oneTimeKeyHex,
        rawBytes: encBytes,
        importedAt: hdr.importedAt || new Date().toLocaleTimeString(),
      };
      carriedSessions = [entry, ...carriedSessions.filter((s) => s.dropIdHex !== entry.dropIdHex).slice(0, 8)];
      await idbSet('sessions_v1', carriedSessions);
      saveCrossTabCarry({ ...entry, rawBytes: undefined }, encBytes);
      renderSessionList();
      return { kind: 'fleet', entry };
    }
    await ingestEncryptedAirgapBytes(encBytes, { sourceLabel: file.name, tagHint: hdr.tag });
    return { kind: 'airgap', tag: hdr.tag || file.name };
  }
  // Also accept raw `BF2:...` text files or raw `0xBF59` binary bundles!
  const maybeText = new TextDecoder().decode(buf).trim();
  if (maybeText.startsWith('BF2:')) {
    await ingestEncryptedAirgapBytes(decodeArmoredBundle(maybeText), { sourceLabel: file.name });
    return { kind: 'airgap', tag: file.name };
  }
  if (isAirgapBundleBytes(buf)) {
    await ingestEncryptedAirgapBytes(buf, { sourceLabel: file.name });
    return { kind: 'airgap', tag: file.name };
  }
  throw new Error('Not a valid .bfpocket or BF2 air-gap bundle');
}

// Step 1 on Rig A: Listen for `0xBF59` Coupler Pickup Ticket (or direct `0xBF59 v3` air-gap bundle!)
document.getElementById('btnListenRx')?.addEventListener('click', async () => {
  if (acousticBusy) return;
  const couplerStatEl = document.getElementById('couplerStat');
  const bPickup = document.getElementById('btnListenRx');
  setAcousticBusy(true, 'btnListenRx', true);
  if (bPickup) bPickup.textContent = '🎙 Listening (13s)…';
  setStepState('stepPickup', 'active', 'Listening Rig A…');

  try {
    const mode = currentAcousticMode();
    const pskStr = currentPsk();
    const pskBytes = await sha256PskBytes(pskStr);

    log('Opening mic — Rig A will chirp once mic is live (13.0s window)…');
    const res = await listenAcousticWindow(13000, mode, pskStr, { role: 'pickup' });

    if (isCouplerTicketBytes(res.payload)) {
      const ticket = await unpackCouplerTicketWeb(res.payload, pskBytes);
      if (ticket.direction === 1) {
        setAcousticBusy(true, 'btnListenRx', false);
        setHeroStatus(
          'busy',
          `✓ Key Captured! Pulling ${ticket.sessionCount} Sessions…`,
          `Downloading encrypted archive from ${ticket.ip}:${ticket.port}…`,
        );
        const httpRes = await fetch(ticket.url);
        if (!httpRes.ok) throw new Error(`Coupler HTTP ${httpRes.status}`);
        const encBuf = new Uint8Array(await httpRes.arrayBuffer());
        const entry = {
          tag: `fleet-${ticket.dropIdHex.slice(0, 8)}`,
          bytes: encBuf.length,
          sessionCount: ticket.sessionCount,
          dropIdHex: ticket.dropIdHex,
          oneTimeKeyHex: bytesToHex(ticket.oneTimeKey),
          rawBytes: encBuf,
          importedAt: new Date().toLocaleTimeString(),
        };
        carriedSessions = [entry, ...carriedSessions.slice(0, 8)];
        await idbSet('sessions_v1', carriedSessions);
        saveCrossTabCarry({ ...entry, rawBytes: undefined }, encBuf);
        renderSessionList();
        const kb = (encBuf.length / 1024).toFixed(1);
        setStepState('stepPickup', 'done', `✓ ${ticket.sessionCount} Sess (${Math.round(encBuf.length / 1024)}KB)`);
        setStepState('stepUpload', 'idle', 'Rig B Upload');
        setStepState('stepDropoff', 'idle', 'Rig B Unlock');
        setHeroStatus(
          'ok',
          `✓ Armed! ${ticket.sessionCount} Sessions (${kb} KB) + Key`,
          'Run /sync dropoff on Rig B -> tap "2 · Dropoff" below!',
        );
        if (couplerStatEl) couplerStatEl.textContent = `✓ Armed (${ticket.sessionCount} sess)`;
        postAcousticDiag({
          event: 'pickup_armed',
          sessionCount: ticket.sessionCount,
          bytes: encBuf.length,
          dropIdHex: ticket.dropIdHex,
        });
        showToast(`✓ Armed ${ticket.sessionCount} sessions (${kb} KB)`, 'ok');
        return;
      }
      if (ticket.direction === 2) {
        throw new Error('Heard a Rig B Dropoff beacon! Tap "2 · Dropoff (Rig B)" instead.');
      }
    }

    // If Rig beamed a direct `0xBF59 v3` keyring bundle (`/sync dsss-tx`), ingest it seamlessly!
    if (isAirgapBundleBytes(res.payload)) {
      await ingestEncryptedAirgapBytes(res.payload, { sourceLabel: 'Acoustic Beam' });
      setStepState('stepPickup', 'done', '✓ Keyring Saved');
      setHeroStatus('ok', '✓ Received Air-Gap Keyring Bundle', 'Check Vault tab to inspect imported keys & secrets.');
      return;
    }

    if (couplerStatEl) couplerStatEl.textContent = '✓ Decoded';
    setStepState('stepPickup', 'done', '✓ Decoded');
    const text = new TextDecoder().decode(res.payload);
    setHeroStatus('ok', `✓ Decoded ${res.payload.length} Bytes`, text.slice(0, 90));
  } catch (err) {
    const cancelled = /Cancelled/i.test(err.message || '');
    const hadArmed = carriedSessions.some((s) => s.oneTimeKeyHex && getEntryBytes(s));
    if (!hadArmed) setStepState('stepPickup', cancelled ? 'idle' : 'fail', cancelled ? 'Rig A Pickup' : 'Retry Pickup');
    if (couplerStatEl) couplerStatEl.textContent = cancelled ? 'Ready' : 'Tap to Retry';
    setHeroStatus(
      cancelled ? 'idle' : 'err',
      cancelled ? 'Listening Stopped' : 'Pickup Did Not Lock — Tap Pickup Again',
      cancelled ? 'Tap 1 · Pickup or 2 · Dropoff when ready.' : err.message,
    );
    log(`Pickup note: ${err.message}`);
  } finally {
    setAcousticBusy(false);
  }
});

document.getElementById('btnSaveCarryFile')?.addEventListener('click', () => {
  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  if (!armed) return showToast('No armed bundle to save yet', 'err');
  downloadBfPocketEntry(armed, getEntryBytes(armed));
  setHeroStatus('ok', `✓ Saved ${armed.tag}.bfpocket`, 'Open Rig B tab and tap "📂 Load .bfpocket" to import.');
});

const carryFileInput = document.getElementById('carryFileInput');
document.getElementById('btnLoadCarryFile')?.addEventListener('click', () => carryFileInput?.click());
document.getElementById('btnImportSessionFile')?.addEventListener('click', () => carryFileInput?.click());
carryFileInput?.addEventListener('change', async (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  try {
    const imported = await importAnyBfPocketFile(file);
    if (imported.kind === 'fleet') {
      const entry = imported.entry;
      setHeroStatus(
        'ok',
        `✓ Loaded ${entry.sessionCount} Sessions (${(entry.bytes / 1024).toFixed(0)} KB)`,
        'Tap "2 · Dropoff" below (and press Space on Rig B if needed)!',
      );
      showToast(`Loaded ${entry.sessionCount} sessions`, 'ok');
    }
  } catch (err) {
    setHeroStatus('err', 'Could Not Load .bfpocket File', err.message);
    showToast(err.message, 'err');
  }
  carryFileInput.value = '';
});

// Step 2 on Rig B: Single-Chirp WebCrypto Re-Seal (`K_A -> K_B`) + Legacy 2-Chirp Fallback
let lastDropoffKeyArgs = null;

document.getElementById('btnDropoffSync')?.addEventListener('click', async () => {
  if (acousticBusy) return;
  const couplerStatEl = document.getElementById('couplerStat');
  const bDropoff = document.getElementById('btnDropoffSync');

  const armed = carriedSessions.find((s) => s.oneTimeKeyHex && getEntryBytes(s));
  if (!armed) {
    setStepState('stepPickup', 'fail', 'No Bundle Here');
    setHeroStatus(
      'err',
      'No Armed Fleet Bundle — Load .bfpocket or Switch Tab',
      'Select your saved .bfpocket file, OR switch back to your Rig A tab!',
    );
    postAcousticDiag({ event: 'dropoff_no_bundle', origin: window.location.origin });
    carryFileInput?.click();
    return;
  }

  setAcousticBusy(true, 'btnDropoffSync', true);
  if (bDropoff) bDropoff.textContent = '🎙 Listening for Rig B…';
  setStepState('stepUpload', 'active', 'Hearing Rig B…');

  try {
    const mode = currentAcousticMode();
    const pskStr = currentPsk();
    const pskBytes = await sha256PskBytes(pskStr);

    const rx = await listenAcousticWindow(14000, mode, pskStr, { role: 'dropoff' });
    const beacon = await unpackCouplerTicketWeb(rx.payload, pskBytes);
    if (!beacon || beacon.direction !== 2) {
      throw new Error('Heard a Rig A Pickup chirp instead of Rig B Dropoff — run `/sync dropoff` on Rig B!');
    }

    setAcousticBusy(true, 'btnDropoffSync', false);
    const encBytes = getEntryBytes(armed);
    const baseRigBUrl = beacon.url.replace(/\/api\/coupler\/[^/]+$/, '');
    const mb = (encBytes.length / (1024 * 1024)).toFixed(1);

    const hasBeaconKeyB = beacon.oneTimeKey && beacon.oneTimeKey.some((b) => b !== 0);
    let uploadPayload = encBytes;
    let reencrypted = false;
    if (hasBeaconKeyB) {
      setStepState('stepUpload', 'active', 'Sealing to Rig B…');
      setHeroStatus('busy', '✓ Heard Rig B Key! Re-Sealing…', `Re-encrypting ${mb} MB under Rig B's one-time acoustic key…`);
      uploadPayload = await reencryptFleetArchiveWeb(encBytes, hexToBytes(armed.oneTimeKeyHex), beacon.oneTimeKey);
      reencrypted = true;
    }

    if (bDropoff) bDropoff.textContent = `⬆ Uploading ${mb} MB…`;
    setStepState('stepUpload', 'active', `Uploading ${mb}MB…`);

    let upRes;
    try {
      const headers = { 'content-type': 'application/octet-stream' };
      if (reencrypted) headers['x-baffle-reencrypted'] = '1';
      upRes = await fetch(beacon.url, { method: 'POST', headers, body: uploadPayload });
    } catch {
      throw new Error(
        `Safari blocked untrusted HTTPS upload to Rig B (${beacon.ip}:${beacon.port}). Install Rig B's CA or tap "💾 Save .bfpocket" -> scan Rig B QR -> "📂 Load .bfpocket"!`,
      );
    }
    if (!upRes.ok) throw new Error(`Upload HTTP ${upRes.status}`);

    setStepState('stepUpload', 'done', `✓ Uploaded ${mb}MB`);

    if (reencrypted) {
      setStepState('stepDropoff', 'done', '✓ Rig B Unlocked!');
      if (couplerStatEl) couplerStatEl.textContent = '✓ Dropoff Complete';
      setHeroStatus(
        'ok',
        `✓ Dropoff Complete! (${armed.sessionCount || 1} Sessions Unlocked)`,
        'Single-chirp air-gap re-seal succeeded — zero phone speaker chirp needed!',
      );
      showToast(`✓ Unlocked ${armed.sessionCount || 1} sessions on Rig B!`, 'ok');
      postAcousticDiag({ event: 'dropoff_complete', sessionCount: armed.sessionCount || 1, bytes: uploadPayload.length });
      return;
    }

    setStepState('stepDropoff', 'active', 'Awaiting Rig Mic…');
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
    await playAcousticPayload(keyTicket, mode, pskStr);

    setStepState('stepDropoff', 'done', '✓ Key Beamed!');
    if (couplerStatEl) couplerStatEl.textContent = '✓ Dropoff Complete';
    setHeroStatus('ok', `✓ Dropoff Complete! (${armed.sessionCount || 1} Sessions)`, 'Check Rig B terminal for ✓ ACOUSTIC DROPOFF UNLOCKED.');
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
    postAcousticDiag({ event: 'dropoff_fail', error: err.message });
  } finally {
    setAcousticBusy(false);
  }
});

document.getElementById('btnRechirpKey')?.addEventListener('click', async () => {
  if (!lastDropoffKeyArgs || acousticBusy) return;
  const reBtn = document.getElementById('btnRechirpKey');
  const { keyTicket, mode, pskStr, baseRigBUrl } = lastDropoffKeyArgs;
  setAcousticBusy(true);
  if (reBtn) {
    reBtn.disabled = true;
    reBtn.textContent = '🔊 Chirping Key…';
  }
  try {
    fetch(`${baseRigBUrl}/api/acoustic-diag`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ event: 'rechirp_key' }),
    }).catch(() => {});
    await new Promise((r) => setTimeout(r, 400));
    await playAcousticPayload(keyTicket, mode, pskStr);
    setStepState('stepDropoff', 'done', '✓ Key Re-Chirped');
    showToast('✓ 256-bit Key Re-Chirped!', 'ok');
  } finally {
    if (reBtn) {
      reBtn.disabled = false;
      reBtn.textContent = '🔊 Re-Chirp 256-bit Key to Rig B';
    }
    setAcousticBusy(false);
  }
});

// ============================================================================
// 6. Universal Optical Scanner (Fountain BF1 + Single BF2 + Rig Unlock + 2FA)
//    & Fountain-QR / Single-QR / BF2 Emitter
// ============================================================================
const fountainDecoder = new FountainDecoder();
let scanStream = null;
let scanRaf = null;
let scannedFrames = 0;
let matchedDroplets = 0;

const videoEl = document.getElementById('qrVideo');
const viewfinderWrap = document.getElementById('qrViewfinderWrap');
const statEl = document.getElementById('fountainStat');
const progEl = document.getElementById('fountainProgress');
const diagEl = document.getElementById('fountainScanDiag');

async function handleUniversalOpticalPayload(rawText, sourceLabel = 'Optical QR') {
  const text = String(rawText || '').trim();
  if (!text) return false;

  // 1. Single-frame `BF2:<base64url>` Armored Air-Gap Bundle
  if (text.startsWith('BF2:')) {
    stopCameraScan();
    const encBytes = decodeArmoredBundle(text);
    if (progEl) progEl.style.width = '100%';
    if (statEl) statEl.textContent = `1 / 1 frame (100%)`;
    if (diagEl) diagEl.textContent = `✓ Instant BF2 Single-QR captured (${encBytes.length} B)!`;
    await ingestEncryptedAirgapBytes(encBytes, { sourceLabel });
    return true;
  }

  // 2. Rateless Luby-Transform `BF1:...` Fountain-QR Droplet
  if (text.startsWith('BF1:')) {
    matchedDroplets++;
    const status = fountainDecoder.ingest(text);
    const pct = Math.round(status.progress * 100);
    if (statEl) statEl.textContent = `${status.solved} / ${status.total} slices (${pct}%)`;
    if (progEl) progEl.style.width = `${pct}%`;

    if (status.done && status.data) {
      const doneTag = fountainDecoder.tag;
      const doneBytes = new Uint8Array(status.data);
      fountainDecoder.reset();
      stopCameraScan();
      if (diagEl) {
        diagEl.textContent = `✓ 100% COMPLETE — ${doneBytes.length} encrypted bytes reassembled!`;
      }
      fetch('/api/fountain-complete', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ tag: doneTag, bytes: doneBytes.length }),
      }).catch(() => {});
      await ingestEncryptedAirgapBytes(doneBytes, { sourceLabel: 'Fountain-QR', tagHint: doneTag });
      return true;
    }
    return false;
  }

  // 3. `otpauth://` 2FA Authenticator QR
  if (/^otpauth:\/\//i.test(text)) {
    stopCameraScan();
    await importOtpAuthQrIntoPocket(text);
    return true;
  }

  // 4. Rig 10s Phone Unlock Challenge QR (`baffle-unlock`)
  const unlockChallenge = parseUnlockQrPayload(text);
  if (unlockChallenge) {
    stopCameraScan();
    activateTab('tab-vault');
    await submitUnlockChallenge(unlockChallenge);
    return true;
  }

  return false;
}

document.getElementById('btnIngestDroplet')?.addEventListener('click', async () => {
  const inp = document.getElementById('manualDroplet');
  const val = inp?.value.trim() || '';
  if (!val) return;
  try {
    const handled = await handleUniversalOpticalPayload(val, 'Manual Paste');
    if (!handled && !val.startsWith('BF1:')) {
      showToast('Expected BF2:..., BF1:..., otpauth://, or unlock payload', 'err');
    }
    inp.value = '';
  } catch (err) {
    showToast(err.message, 'err');
  }
});

function stopCameraScan() {
  if (scanRaf) cancelAnimationFrame(scanRaf);
  scanRaf = null;
  if (scanStream) {
    scanStream.getTracks().forEach((t) => t.stop());
    scanStream = null;
  }
  if (viewfinderWrap) viewfinderWrap.style.display = 'none';
  const stopBtn = document.getElementById('btnScanStop');
  if (stopBtn) stopBtn.style.display = 'none';
}

document.getElementById('btnScanStop')?.addEventListener('click', stopCameraScan);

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

document.getElementById('btnScanStart')?.addEventListener('click', async () => {
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API unavailable — tap "Open HTTPS Now" above.');
    }
    stopCameraScan();
    fountainDecoder.reset();
    scannedFrames = 0;
    matchedDroplets = 0;
    if (progEl) progEl.style.width = '0%';
    if (statEl) statEl.textContent = '0 / ? slices';
    renderIncomingBundleCard(null);

    scanStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 } },
    });
    videoEl.srcObject = scanStream;
    if (viewfinderWrap) viewfinderWrap.style.display = 'block';
    const stopBtn = document.getElementById('btnScanStop');
    if (stopBtn) stopBtn.style.display = 'inline-flex';
    await videoEl.play();

    let detector = await resolveNativeQrDetector();
    log(`Camera active — scanning Optical Air-Gap via jsQR${detector ? ' + BarcodeDetector' : ''}…`);

    let busyTick = false;
    const tick = async () => {
      if (!scanStream) return;
      if (!busyTick && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
        busyTick = true;
        scannedFrames++;
        try {
          const useCenter = scannedFrames % 3 !== 0;
          let rawHit = decodeSourceWithJsQr(videoEl, videoEl.videoWidth, videoEl.videoHeight, useCenter);
          if (!rawHit && detector) {
            try {
              const codes = await detector.detect(qrFrameCanvas);
              rawHit = codes[0]?.rawValue || null;
            } catch {
              detector = null;
            }
          }
          if (rawHit) {
            const finished = await handleUniversalOpticalPayload(rawHit, 'Camera QR');
            if (finished) return;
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
    showToast(`Camera error: ${err.message}`, 'err');
  }
});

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
    if (raw) {
      await handleUniversalOpticalPayload(raw, 'Photo QR');
    } else {
      showToast('No QR found in photo — move closer', 'err');
    }
    qrPhotoInput.value = '';
  };
  img.src = objUrl;
});

// Optical Fountain-QR & Single-Frame `BF2:` Emitter
const optCanvas = document.getElementById('opticalCanvas');
const optCtx = optCanvas?.getContext('2d');
let emitTimer = null;

function drawQrAndConstellation(qr, ringStep) {
  if (!optCanvas || !optCtx) return;
  const w = optCanvas.width;
  const h = optCanvas.height;
  optCtx.fillStyle = '#05080d';
  optCtx.fillRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h / 2;
  for (let i = 0; i < 64; i++) {
    const ang = (i / 64) * Math.PI * 2 + ringStep * 0.08;
    optCtx.fillStyle = i % 2 === 0 ? '#22d3ee' : '#a855f7';
    optCtx.beginPath();
    optCtx.arc(cx + Math.cos(ang) * 148, cy + Math.sin(ang) * 148, 2.1, 0, Math.PI * 2);
    optCtx.fill();
  }

  const quiet = 4;
  const totalMods = qr.size + quiet * 2;
  const boxPx = 228;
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

function stopFountainEmission() {
  if (emitTimer) {
    clearInterval(emitTimer);
    emitTimer = null;
  }
}

async function startFountainEmission({ singleSlug = null } = {}) {
  stopFountainEmission();
  const captionEl = document.getElementById('emitFrameCaption');
  const metaBadge = document.getElementById('emitMetaBadge');
  try {
    const scopes = getActiveScopes('opticalScopeChips');
    const sourceMode = document.getElementById('emitSourceSelect')?.value || 'selected';
    const intervalMs = Number(document.getElementById('emitFpsSelect')?.value || 125);
    const built = await buildOutboundAirgapBundle({ scopes, singleSlug, sourceMode });
    const bytes = built.encryptedBytes;

    // Compact single-QR fast path when armored `BF2:` fits cleanly inside QR Version <= 11 (`<= 310` chars)!
    const armored = encodeArmoredBundle(bytes);
    if (armored.length <= 310) {
      const qr = encodeQrMatrix(armored);
      drawQrAndConstellation(qr, 0);
      if (metaBadge) metaBadge.textContent = `1 QR · ${bytes.length} B`;
      if (captionEl) {
        captionEl.textContent = `Instant Single-QR (BF2 · ${bytes.length} B · QR ${qr.size}×${qr.size}) — scan with another Pocket or copy BF2 below!`;
      }
      showToast(`Displaying instant single-frame QR (${bytes.length} B)`, 'ok');
      return;
    }

    const enc = new FountainEncoder(bytes, { sliceBytes: 105 });
    let step = 0;
    if (metaBadge) metaBadge.textContent = `${enc.K} slices · ${bytes.length} B`;
    const paintNext = () => {
      const droplet = enc.nextDroplet();
      const qr = encodeQrMatrix(droplet);
      drawQrAndConstellation(qr, step++);
      if (captionEl) {
        captionEl.textContent = `Streaming Droplet #${enc.seq - 1} · ${enc.K} slices (${bytes.length} B) · psk#${pskFingerprint4(currentPsk())}`;
      }
    };
    paintNext();
    emitTimer = setInterval(paintNext, intervalMs);
    showToast(`Streaming Fountain-QR (${enc.K} slices)`, 'ok');
  } catch (err) {
    showToast(err.message, 'err');
    if (captionEl) captionEl.textContent = `Note: ${err.message}`;
  }
}

document.getElementById('btnEmitFountain')?.addEventListener('click', () => {
  void startFountainEmission({ singleSlug: null });
});
document.getElementById('btnStopEmit')?.addEventListener('click', () => {
  stopFountainEmission();
  const captionEl = document.getElementById('emitFrameCaption');
  if (captionEl) captionEl.textContent = 'Paused optical stream.';
});
document.getElementById('btnCopyArmoredBf2')?.addEventListener('click', async (ev) => {
  try {
    const scopes = getActiveScopes('opticalScopeChips');
    const sourceMode = document.getElementById('emitSourceSelect')?.value || 'selected';
    const built = await buildOutboundAirgapBundle({ scopes, sourceMode });
    const armored = encodeArmoredBundle(built.encryptedBytes);
    await copyTextWithToast(armored, ev.currentTarget, '✓ Copied BF2:');
    showToast('Copied BF2: envelope — run /sync ingest BF2:... on rig', 'ok');
  } catch (err) {
    showToast(err.message, 'err');
  }
});
document.getElementById('btnExportAirgapFile')?.addEventListener('click', async () => {
  try {
    const scopes = getActiveScopes('opticalScopeChips');
    const sourceMode = document.getElementById('emitSourceSelect')?.value || 'selected';
    const built = await buildOutboundAirgapBundle({ scopes, sourceMode });
    downloadAirgapBfPocket(built.label, built.encryptedBytes, built.summary);
  } catch (err) {
    showToast(err.message, 'err');
  }
});

// ============================================================================
// 7. Offline iPhone 2FA Authenticator (RFC 6238), Acoustic 2FA Chirp & SMS OTPs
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
  if (!qp?.value) return;
  const val = qp.value;
  qp.value = '';
  void unlockPocketVaultWithPassphrase(val);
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
    const pskStr = currentPsk();
    const mode = currentAcousticMode();
    const pskBytes = await sha256PskBytes(pskStr);
    const pkt = await packAcousticTotpPacket({ code, slug, pskBytes });
    await playAcousticPayload(pkt, mode, pskStr);
    log(`🔊 Beamed 24B Acoustic 2FA packet (${slug}) over ${mode.toUpperCase()}!`);
    showToast(`🔊 Beamed 2FA code for ${slug}`, 'ok');
    if (btnEl) btnEl.textContent = '✓ Sent';
    setTimeout(() => {
      if (btnEl) btnEl.textContent = prev;
    }, 1200);
  } catch (err) {
    showToast(`2FA chirp error: ${err.message}`, 'err');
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
      `<div style="color:var(--muted);font-size:12.2px;padding:6px 2px">` +
      `No 2FA seeds yet — run <code>/2fa setup</code> in Baffle and tap <b>📷 Scan 2FA QR</b> below.` +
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

      const actions = document.createElement('div');
      actions.className = 'totp-actions';

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'totp-mini-btn';
      copyBtn.textContent = 'Copy';
      const onCopy = () => copyTextWithToast(live.code, copyBtn);
      copyBtn.addEventListener('click', onCopy);
      digitsEl.addEventListener('click', onCopy);

      const chirpBtn = document.createElement('button');
      chirpBtn.type = 'button';
      chirpBtn.className = 'totp-mini-btn chirp';
      chirpBtn.textContent = '🔊 Chirp';
      chirpBtn.addEventListener('click', () => chirpTotpCodeAcoustically(live.code, shortSlug, chirpBtn));

      const beamSeedBtn = document.createElement('button');
      beamSeedBtn.type = 'button';
      beamSeedBtn.className = 'totp-mini-btn';
      beamSeedBtn.textContent = '↗';
      beamSeedBtn.title = 'Air-gap export this 2FA seed';
      beamSeedBtn.addEventListener('click', () => openBeamSheet({ singleSlug: fullSlug }));

      actions.append(copyBtn, chirpBtn, beamSeedBtn);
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
    showToast('Unlock Pocket Vault first to encrypt 2FA seed!', 'err');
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
  ramVaultMeta[`totp/${slug}`] = { category: 'totp', updatedAt: new Date().toISOString() };
  await persistVault();
  renderVaultList();
  await renderTotpCards();
  showToast(`✓ Added 2FA seed (${parsed.label})`, 'ok');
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

document.getElementById('btnStopTotpQr')?.addEventListener('click', stopTotpCamera);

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
      stEl.textContent = 'Point camera at /2fa setup terminal QR or any service 2FA QR…';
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
    showToast(`Invalid TOTP secret: ${err.message}`, 'err');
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
    copyBtn.type = 'button';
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
    /* offline mode */
  }
}

document.getElementById('btnRefreshSms2fa')?.addEventListener('click', refreshSms2faFromHost);

document.getElementById('btnExtractSmsCode')?.addEventListener('click', async (ev) => {
  const inp = document.getElementById('smsExtractInput');
  const txt = inp?.value.trim() || '';
  if (!txt) return;
  const ex = extractSmsVerificationCodes(txt);
  if (!ex.primaryCode) {
    showToast('No 4–8 digit verification code detected', 'err');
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

// ============================================================================
// 6. Walking Journal -> `:overwhelm` -> Top-3 Physical Laser Printer (`tab-walk`)
// ============================================================================
let currentWalkPlan = null;
let walkRecording = false;
let walkMediaStream = null;
let walkMediaRecorder = null;
let walkAudioChunks = [];
let walkAudioCtx = null;
let walkAnalyser = null;
let walkWaveRaf = null;
let walkSpeechRec = null;
let walkFinalTranscript = '';
let walkClockTimer = null;
let walkStartedAt = 0;
let pendingWalkAudioBase64 = '';
let pendingWalkAudioMime = '';

function updateWalkWordCount() {
  const txt = (document.getElementById('walkTranscriptInput')?.value || '').trim();
  const words = txt ? txt.split(/\s+/).filter(Boolean).length : 0;
  const el = document.getElementById('walkWordCount');
  if (el) el.textContent = `${words} word${words === 1 ? '' : 's'}`;
}

document.getElementById('walkTranscriptInput')?.addEventListener('input', updateWalkWordCount);

function drawIdleWalkWaveform() {
  const canvas = document.getElementById('walkWaveCanvas');
  const ctx = canvas?.getContext('2d');
  if (!canvas || !ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = '#04080c';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.28)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(6, h / 2);
  ctx.lineTo(w - 6, h / 2);
  ctx.stroke();
}

function animateWalkWaveform() {
  const canvas = document.getElementById('walkWaveCanvas');
  const ctx = canvas?.getContext('2d');
  if (!canvas || !ctx || !walkAnalyser || !walkRecording) return;
  const w = canvas.width;
  const h = canvas.height;
  const bins = new Uint8Array(walkAnalyser.frequencyBinCount);
  walkAnalyser.getByteTimeDomainData(bins);

  ctx.fillStyle = '#04080c';
  ctx.fillRect(0, 0, w, h);

  const barCount = 44;
  const step = Math.max(1, Math.floor(bins.length / barCount));
  const barW = Math.max(3, Math.floor((w - 16) / barCount) - 2);
  for (let i = 0; i < barCount; i++) {
    let peak = 0;
    for (let j = 0; j < step; j++) {
      const v = Math.abs((bins[i * step + j] || 128) - 128) / 128;
      if (v > peak) peak = v;
    }
    const barH = Math.max(3, Math.min(h - 6, Math.round(peak * (h - 4) * 1.75)));
    const x = 8 + i * (barW + 2);
    const y = Math.round((h - barH) / 2);
    ctx.fillStyle = peak > 0.45 ? '#fde047' : '#34d399';
    ctx.fillRect(x, y, barW, barH);
  }
  walkWaveRaf = requestAnimationFrame(animateWalkWaveform);
}

function formatWalkClock(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(sec / 60)).padStart(2, '0');
  const ss = String(sec % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

async function blobToBase64(blob) {
  const buf = await blob.arrayBuffer();
  return bytesToBase64(new Uint8Array(buf));
}

async function startWalkRecording() {
  if (walkRecording) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    showToast('Microphone requires HTTPS (tap Open HTTPS or use native app)', 'err');
    return;
  }

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  walkMediaStream = stream;
  walkRecording = true;
  walkAudioChunks = [];
  pendingWalkAudioBase64 = '';
  pendingWalkAudioMime = '';

  // Live waveform visualizer
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (AudioCtx) {
    walkAudioCtx = new AudioCtx();
    if (walkAudioCtx.state === 'suspended') await walkAudioCtx.resume().catch(() => {});
    const src = walkAudioCtx.createMediaStreamSource(stream);
    walkAnalyser = walkAudioCtx.createAnalyser();
    walkAnalyser.fftSize = 256;
    src.connect(walkAnalyser);
  }

  // Record compressed audio memo (`audio/mp4` on iOS Safari or `audio/webm`) for local Rig Whisper STT
  if (typeof window.MediaRecorder === 'function') {
    const preferredMime = ['audio/mp4', 'audio/webm;codecs=opus', 'audio/webm', ''].find(
      (m) => !m || (window.MediaRecorder.isTypeSupported && window.MediaRecorder.isTypeSupported(m)),
    );
    walkMediaRecorder = preferredMime
      ? new window.MediaRecorder(stream, { mimeType: preferredMime })
      : new window.MediaRecorder(stream);
    pendingWalkAudioMime = walkMediaRecorder.mimeType || preferredMime || 'audio/mp4';
    walkMediaRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) walkAudioChunks.push(ev.data);
    };
    walkMediaRecorder.start(1000);
  }

  // Optional on-device iOS SpeechRecognition for live streaming transcript while walking offline!
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const textarea = document.getElementById('walkTranscriptInput');
  walkFinalTranscript = textarea?.value ? `${textarea.value.trim()} ` : '';
  if (SpeechRec) {
    try {
      const rec = new SpeechRec();
      rec.continuous = true;
      rec.interimResults = true;
      rec.lang = navigator.language || 'en-US';
      rec.onresult = (event) => {
        let interim = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const piece = event.results[i][0]?.transcript || '';
          if (event.results[i].isFinal) {
            walkFinalTranscript += `${piece.trim()} `;
          } else {
            interim += piece;
          }
        }
        if (textarea) {
          textarea.value = `${walkFinalTranscript}${interim}`.trim();
          updateWalkWordCount();
        }
      };
      rec.onerror = () => {
        /* keep MediaRecorder running even if iOS dictation pauses */
      };
      rec.onend = () => {
        if (walkRecording && walkSpeechRec === rec) {
          try {
            rec.start();
          } catch {
            /* ignore */
          }
        }
      };
      rec.start();
      walkSpeechRec = rec;
    } catch {
      walkSpeechRec = null;
    }
  }

  walkStartedAt = Date.now();
  const btn = document.getElementById('btnWalkRecord');
  const tag = document.getElementById('walkRecState');
  const clockEl = document.getElementById('walkClock');
  const metaEl = document.getElementById('walkAudioMeta');
  const trackLabel = stream.getAudioTracks()[0]?.label || 'iPhone Mic';

  if (btn) {
    btn.textContent = '⏹ Finish Walk & Distill';
    btn.classList.remove('green');
    btn.classList.add('danger');
  }
  if (tag) {
    tag.textContent = '● REC · WALKING JOURNAL';
    tag.classList.add('live');
  }
  if (metaEl) {
    metaEl.textContent = `${trackLabel}${walkSpeechRec ? ' · Live Dictation ON' : ' · Audio Memo'}`;
  }
  if (clockEl) clockEl.textContent = '00:00';
  walkClockTimer = setInterval(() => {
    if (clockEl) clockEl.textContent = formatWalkClock(Date.now() - walkStartedAt);
  }, 500);
  animateWalkWaveform();
}

async function stopWalkRecordingAndDistill() {
  if (!walkRecording) return;
  walkRecording = false;
  if (walkClockTimer) clearInterval(walkClockTimer);
  walkClockTimer = null;
  if (walkWaveRaf) cancelAnimationFrame(walkWaveRaf);
  walkWaveRaf = null;

  if (walkSpeechRec) {
    const sr = walkSpeechRec;
    walkSpeechRec = null;
    try {
      sr.stop();
    } catch {
      /* ignore */
    }
  }

  if (walkMediaRecorder && walkMediaRecorder.state !== 'inactive') {
    await new Promise((resolve) => {
      walkMediaRecorder.addEventListener('stop', resolve, { once: true });
      try {
        walkMediaRecorder.stop();
      } catch {
        resolve();
      }
    });
  }
  walkMediaRecorder = null;

  if (walkMediaStream) {
    walkMediaStream.getTracks().forEach((t) => t.stop());
    walkMediaStream = null;
  }
  if (walkAudioCtx) {
    walkAudioCtx.close().catch(() => {});
    walkAudioCtx = null;
    walkAnalyser = null;
  }
  drawIdleWalkWaveform();

  if (walkAudioChunks.length > 0) {
    const blob = new Blob(walkAudioChunks, { type: pendingWalkAudioMime || 'audio/mp4' });
    pendingWalkAudioBase64 = await blobToBase64(blob);
  }
  walkAudioChunks = [];

  const btn = document.getElementById('btnWalkRecord');
  const tag = document.getElementById('walkRecState');
  if (btn) {
    btn.textContent = '🎙 Start Morning Walk';
    btn.classList.remove('danger');
    btn.classList.add('green');
  }
  if (tag) {
    tag.textContent = ':record · SAVED';
    tag.classList.remove('live');
  }

  await distillCurrentWalkInput();
}

document.getElementById('btnWalkRecord')?.addEventListener('click', async () => {
  try {
    if (walkRecording) {
      await stopWalkRecordingAndDistill();
    } else {
      await startWalkRecording();
    }
  } catch (err) {
    showToast(`Mic error: ${err.message}`, 'err');
  }
});

const walkFileInput = document.getElementById('walkAudioFileInput');
document.getElementById('btnWalkImportAudio')?.addEventListener('click', () => walkFileInput?.click());
walkFileInput?.addEventListener('change', async (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  try {
    pendingWalkAudioMime = file.type || 'audio/mp4';
    pendingWalkAudioBase64 = await blobToBase64(file);
    const metaEl = document.getElementById('walkAudioMeta');
    if (metaEl) {
      metaEl.textContent = `Loaded ${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
    }
    showToast(`Loaded voice memo ${file.name} — distilling…`, 'ok');
    await distillCurrentWalkInput();
  } catch (err) {
    showToast(`Failed to read audio memo: ${err.message}`, 'err');
  } finally {
    walkFileInput.value = '';
  }
});

function renderWalkPlanUi(plan) {
  const norm = plan ? normalizeJournalPlan(plan) : null;
  currentWalkPlan = norm;

  const badgeWalk = document.getElementById('badgeWalk');
  const overwhelmCard = document.getElementById('walkOverwhelmCard');
  const overwhelmText = document.getElementById('walkOverwhelmText');
  const sourceBadge = document.getElementById('walkPlanSourceBadge');
  const planCard = document.getElementById('walkPlanCard');
  const bannerTitle = document.getElementById('walkBannerTitle');
  const ruleSub = document.getElementById('walkRuleSub');
  const scoreBadge = document.getElementById('walkScoreBadge');
  const topList = document.getElementById('walkTopThreeList');
  const secWrap = document.getElementById('walkSecondaryWrap');
  const secLockLbl = document.getElementById('walkSecLockLabel');
  const secCount = document.getElementById('walkSecCount');
  const secList = document.getElementById('walkSecondaryList');
  const unbWrap = document.getElementById('walkUnblocksWrap');
  const unbList = document.getElementById('walkUnblocksList');

  if (!norm || norm.topThree.length === 0) {
    if (badgeWalk) badgeWalk.style.display = 'none';
    if (planCard) planCard.classList.remove('all-done');
    if (bannerTitle) bannerTitle.textContent = 'Top three';
    if (scoreBadge) scoreBadge.textContent = '0/3';
    if (topList) {
      topList.innerHTML =
        `<div style="color:var(--muted);font-size:12.5px;padding:6px 2px">` +
        `Record a 10–15 min morning walk or ramble above, then tap <b>⚡ Distill Top 3</b>.` +
        `</div>`;
    }
    if (secWrap) secWrap.style.display = 'none';
    if (unbWrap) unbWrap.style.display = 'none';
    return;
  }

  if (badgeWalk) {
    badgeWalk.style.display = 'inline-block';
    badgeWalk.textContent = `${norm.topDoneCount}/${norm.topTotal}`;
  }

  if (norm.overwhelm && overwhelmCard && overwhelmText) {
    overwhelmCard.style.display = 'block';
    overwhelmText.textContent = norm.overwhelm;
    if (sourceBadge) sourceBadge.textContent = norm.source || 'local';
  }

  if (planCard) planCard.classList.toggle('all-done', Boolean(norm.topComplete));
  if (bannerTitle) {
    bannerTitle.textContent = norm.topComplete ? 'Dang, dude. I did all that.' : 'Top three';
  }
  if (ruleSub) {
    ruleSub.textContent = norm.topComplete
      ? 'Table stakes crushed — secondary backlog unlocked!'
      : "Finish all 3 table-stakes boxes first — or the day didn't day.";
  }
  if (scoreBadge) scoreBadge.textContent = `${norm.topDoneCount}/${norm.topTotal}`;

  if (topList) {
    topList.innerHTML = '';
    norm.topThree.forEach((item) => {
      const row = document.createElement('div');
      row.className = `walk-top-item${item.done ? ' done' : ''}`;
      const box = document.createElement('div');
      box.className = 'walk-big-box';
      box.textContent = item.done ? '✓' : '';
      const lbl = document.createElement('div');
      lbl.className = 'walk-top-label';
      lbl.textContent = item.text;
      row.append(box, lbl);
      row.addEventListener('click', () => handleWalkTaskToggle(item.id));
      topList.appendChild(row);
    });
  }

  if (secWrap && secList) {
    if (norm.secondary.length > 0) {
      secWrap.style.display = 'block';
      secWrap.classList.toggle('locked', !norm.secondaryUnlocked);
      if (secLockLbl) {
        secLockLbl.textContent = norm.secondaryUnlocked
          ? '✓ Secondary Backlog (Unlocked)'
          : `🔒 Locked until Top ${norm.topTotal} = ${norm.topTotal}/${norm.topTotal}`;
      }
      if (secCount) secCount.textContent = `${norm.secondary.length} item${norm.secondary.length === 1 ? '' : 's'}`;
      secList.innerHTML = '';
      norm.secondary.forEach((s) => {
        const row = document.createElement('div');
        row.className = `walk-sec-item${s.done ? ' done' : ''}`;
        const box = document.createElement('span');
        box.className = 'walk-sm-box';
        box.textContent = s.done ? '✓' : '';
        const txt = document.createElement('span');
        txt.textContent = s.text;
        row.append(box, txt);
        row.addEventListener('click', () => handleWalkTaskToggle(s.id));
        secList.appendChild(row);
      });
    } else {
      secWrap.style.display = 'none';
    }
  }

  if (unbWrap && unbList) {
    if (norm.unblocks.length > 0) {
      unbWrap.style.display = 'block';
      unbList.innerHTML = '';
      norm.unblocks.forEach((u) => {
        const li = document.createElement('li');
        li.textContent = u;
        unbList.appendChild(li);
      });
    } else {
      unbWrap.style.display = 'none';
    }
  }
}

async function handleWalkTaskToggle(itemId) {
  if (!currentWalkPlan) return;
  const res = toggleJournalTask(currentWalkPlan, itemId);
  if (!res.ok) {
    showToast(`🔒 ${res.reason}`, 'err');
    return;
  }
  renderWalkPlanUi(res.plan);
  await idbSet('walk_plan_v1', res.plan).catch(() => {});
  if (res.plan.topComplete && !currentWalkPlan?.topComplete) {
    showToast('✓ Dang, dude! Top 3 complete!', 'ok');
  }
  // Sync checkbox toggle back to Rig `today.md` if reachable on LAN/Tailscale
  fetch('/api/journal/check', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ itemId, plan: res.plan }),
  }).catch(() => {});
}

async function distillCurrentWalkInput() {
  const transcript = (document.getElementById('walkTranscriptInput')?.value || '').trim();
  const autoPrint = Boolean(document.getElementById('walkAutoPrintChk')?.checked);
  const printer = document.getElementById('walkPrinterSelect')?.value || '';
  const btn = document.getElementById('btnWalkDistill');

  if (!transcript && !pendingWalkAudioBase64) {
    showToast('Record a walk or type/paste notes first', 'err');
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = '⏳ Distilling…';
  }

  try {
    // 1. Try Rig Local / Ephemeral Modal LLM + Whisper STT + Laser Printer endpoint first
    let handledOnRig = false;
    try {
      const res = await fetch('/api/journal/walk', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          transcript,
          ...(pendingWalkAudioBase64
            ? { audioBase64: pendingWalkAudioBase64, mimeType: pendingWalkAudioMime || 'audio/mp4' }
            : {}),
          autoPrint,
          printer,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.ok && data.plan) {
        handledOnRig = true;
        pendingWalkAudioBase64 = '';
        if (!transcript && data.plan.transcript) {
          const ta = document.getElementById('walkTranscriptInput');
          if (ta) {
            ta.value = data.plan.transcript;
            updateWalkWordCount();
          }
        }
        renderWalkPlanUi(data.plan);
        await idbSet('walk_plan_v1', data.plan).catch(() => {});
        showToast(
          data.printed
            ? `✓ Top 3 distilled & printed on ${data.printer}!`
            : `✓ Top 3 distilled (${data.plan.source})`,
          'ok',
        );
      } else if (data.error && !transcript && pendingWalkAudioBase64) {
        showToast(data.error, 'err');
        return;
      }
    } catch {
      /* offline / away from home Wi-Fi -> fall back to on-device deterministic extractor! */
    }

    // 2. Pure offline on-device iPhone fallback (works mid-walk in Airplane Mode!)
    if (!handledOnRig) {
      if (!transcript) {
        showToast('Offline audio saved — connect to Rig Wi-Fi for Whisper STT or dictate live', 'info');
        return;
      }
      const offlinePlan = extractWalkingJournalOffline(transcript);
      renderWalkPlanUi(offlinePlan);
      await idbSet('walk_plan_v1', offlinePlan).catch(() => {});
      showToast('✓ Top 3 distilled offline on iPhone!', 'ok');
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = '⚡ Distill Top 3';
    }
  }
}

document.getElementById('btnWalkDistill')?.addEventListener('click', distillCurrentWalkInput);

document.getElementById('btnWalkOverwhelm')?.addEventListener('click', async () => {
  const txt = (document.getElementById('walkTranscriptInput')?.value || '').trim();
  if (!txt) {
    showToast('Enter or record text to shrink with :overwhelm', 'err');
    return;
  }
  let summary = '';
  let source = 'iphone-offline';
  try {
    const res = await fetch('/api/journal/overwhelm', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ text: txt }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok && data.ok && data.summary) {
      summary = data.summary;
      source = data.source || 'rig';
    }
  } catch {
    /* offline */
  }
  if (!summary) {
    summary = condenseOverwhelm(txt, { maxSentences: 2 });
  }
  const card = document.getElementById('walkOverwhelmCard');
  const body = document.getElementById('walkOverwhelmText');
  const badgeEl = document.getElementById('walkPlanSourceBadge');
  if (card && body) {
    card.style.display = 'block';
    body.textContent = summary;
    if (badgeEl) badgeEl.textContent = source;
  }
  showToast(':overwhelm shrunk to 2 sentences', 'ok');
});

document.getElementById('btnWalkRigPrint')?.addEventListener('click', async () => {
  if (!currentWalkPlan || !currentWalkPlan.topThree?.length) {
    showToast('Distill your Top 3 first', 'err');
    return;
  }
  const printer = document.getElementById('walkPrinterSelect')?.value || '';
  try {
    const res = await fetch('/api/journal/print', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ plan: currentWalkPlan, printer }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.ok) {
      showToast(data.error || 'Rig printer unavailable — try 📄 AirPrint', 'err');
      return;
    }
    showToast(`🖨 Printed Top-3 sheet on ${data.printer}!`, 'ok');
  } catch {
    showToast('Rig offline — tap 📄 AirPrint to print directly from iPhone', 'err');
  }
});

document.getElementById('btnWalkAirPrint')?.addEventListener('click', () => {
  if (!currentWalkPlan || !currentWalkPlan.topThree?.length) {
    showToast('Distill your Top 3 first', 'err');
    return;
  }
  const html = renderPrintableJournalHtml(currentWalkPlan, { autoPrint: true });
  const win = window.open('', '_blank');
  if (win) {
    win.document.open();
    win.document.write(html);
    win.document.close();
  } else {
    const frame = document.createElement('iframe');
    frame.style.position = 'fixed';
    frame.style.width = '0';
    frame.style.height = '0';
    frame.style.border = '0';
    document.body.appendChild(frame);
    frame.contentDocument?.open();
    frame.contentDocument?.write(html);
    frame.contentDocument?.close();
    setTimeout(() => {
      frame.contentWindow?.print();
      setTimeout(() => frame.remove(), 4000);
    }, 180);
  }
});

document.getElementById('btnWalkCopyMd')?.addEventListener('click', async (ev) => {
  if (!currentWalkPlan) {
    showToast('Distill your Top 3 first', 'err');
    return;
  }
  await copyTextWithToast(formatJournalMarkdown(currentWalkPlan), ev.currentTarget, '✓ Copied today.md');
});

async function refreshWalkRigStatus() {
  try {
    const res = await fetch('/api/journal/status', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    const routeBadge = document.getElementById('walkRouteBadge');
    if (routeBadge && data.router) {
      routeBadge.textContent = data.router;
    }
    const autoChk = document.getElementById('walkAutoPrintChk');
    if (autoChk && typeof data.autoPrint === 'boolean' && !autoChk.dataset.touched) {
      autoChk.checked = data.autoPrint;
    }
    const sel = document.getElementById('walkPrinterSelect');
    if (sel && Array.isArray(data.printers) && data.printers.length > 0) {
      const prev = sel.value || data.defaultPrinter || '';
      sel.innerHTML = '<option value="">Default Rig Printer</option>';
      for (const p of data.printers) {
        const opt = document.createElement('option');
        opt.value = p;
        opt.textContent = p;
        if (p === prev) opt.selected = true;
        sel.appendChild(opt);
      }
    }
    if (data.latestPlan && !currentWalkPlan) {
      renderWalkPlanUi(data.latestPlan);
    }
  } catch {
    /* offline mode */
  }
}

document.getElementById('walkAutoPrintChk')?.addEventListener('change', (ev) => {
  ev.currentTarget.dataset.touched = '1';
});

// Boot initialization
refreshPskUi();
syncTotpUnlockUi();
renderSms2faCards();
drawIdleWalkWaveform();
void refreshSms2faFromHost();
void refreshWalkRigStatus();

idbGet('walk_plan_v1')
  .then((savedPlan) => {
    if (savedPlan && !currentWalkPlan) renderWalkPlanUi(savedPlan);
    else if (!currentWalkPlan) renderWalkPlanUi(null);
  })
  .catch(() => renderWalkPlanUi(null));

loadCarriedSessions().then((list) => {
  carriedSessions = list || [];
  renderSessionList();
});