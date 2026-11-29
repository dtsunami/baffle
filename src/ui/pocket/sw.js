/**
 * Baffle Pocket Offline-Forever Service Worker (`sw.js`).
 *
 * Pre-caches the entire HTML/CSS/JS shell + shared DSSS/CSS spread-spectrum & Luby-Transform
 * Fountain-QR modules on first load so once added to the iPhone Home Screen, Baffle Pocket
 * boots and operates 100% offline with Airplane Mode ON!
 */
const CACHE_NAME = 'baffle-pocket-v8';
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
  const url = new URL(event.request.url);
  if (url.pathname.startsWith('/api/')) return; // Never cache one-time coupler drops
  event.respondWith(
    caches.match(event.request).then((cached) => cached || fetch(event.request)),
  );
});