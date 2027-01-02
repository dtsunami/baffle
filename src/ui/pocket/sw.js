/**
 * Baffle Pocket Offline-Forever Service Worker (`sw.js`).
 *
 * Pre-caches the entire HTML/CSS/JS shell + shared DSSS/CSS spread-spectrum, Air-Gap Bundle
 * codec, Phone Unlock P-256 ECDH, TOTP, & Luby-Transform Fountain-QR modules on first load
 * so once added to the iPhone Home Screen, Baffle Pocket boots and operates 100% offline
 * with Airplane Mode ON!
 */
const CACHE_NAME = 'baffle-pocket-v15';
const ASSETS = [
  '/',
  '/index.html',
  '/pocket.css',
  '/pocket.js',
  '/manifest.json',
  '/icon.svg',
  '/shared/dsp_crc.js',
  '/shared/rs_fec.js',
  '/shared/dsss_chirp.js',
  '/shared/fountain_qr.js',
  '/shared/airgap_bundle.js',
  '/shared/phone_unlock.js',
  '/shared/totp.js',
  '/shared/walking_journal.js',
  '/shared/jsqr.js',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS)).then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;
  // Never intercept coupler/telemetry API calls or iOS Configuration Profile (.crt) downloads:
  // iOS Safari blocks profile installation via FetchEvent.respondWith, and WebKit's swcd daemon
  // rejects untrusted TLS fetches with "FetchEvent.respondWith received an error, load failed".
  if (url.pathname.startsWith('/api/') || url.pathname.endsWith('.crt')) return;

  event.respondWith(
    (async () => {
      const cached =
        (await caches.match(event.request, { ignoreSearch: true })) ||
        (event.request.mode === 'navigate' ? await caches.match('/index.html') : null);
      try {
        const fresh = await fetch(event.request);
        if (fresh && fresh.ok) {
          const cache = await caches.open(CACHE_NAME);
          cache.put(event.request, fresh.clone()).catch(() => {});
        }
        return fresh;
      } catch {
        if (cached) return cached;
        return new Response('Offline', {
          status: 503,
          headers: { 'content-type': 'text/plain; charset=utf-8' },
        });
      }
    })(),
  );
});