// Lets Cloudline open without a connection. The page puts the copies in place
// (see the script at the end of index.html); this only hands them out.
const HOME = new URL('./', self.location).href;
const kept = url => caches.match(url, { ignoreSearch: true, ignoreVary: true });

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const { method, mode, url } = e.request;
  if (method !== 'GET' || !url.startsWith(HOME)) return;
  if (mode === 'navigate') { if (url.split(/[?#]/)[0] === HOME) e.respondWith(page(url)); }
  else if (/^v\d+\//.test(url.slice(HOME.length))) e.respondWith(file(e.request));
});

// The page: the newest from the site, or the kept copy if there is no connection or it is slow to answer.
async function page(url) {
  const copy = await kept(HOME);
  if (!copy) return fetch(url);
  try {
    const fresh = await Promise.race([fetch(url, { cache: 'no-cache' }), new Promise((_, late) => setTimeout(late, 4000))]);
    return fresh.redirected || fresh.status >= 500 ? copy : fresh;
  } catch { return copy; }
}

// The game's files never change within a version, so a kept copy is always right.
async function file(request) {
  const copy = await kept(request.url);
  if (copy) return copy;
  try { return await fetch(request); } catch (e) {
    // The picture setting was changed with no connection: the same surface in the other size will do.
    const twin = await kept(request.url.replace(/\/([st])(\d\d[an]\.jpg)$/, (_, size, rest) => (size === 's' ? '/t' : '/s') + rest));
    if (twin) return twin;
    throw e;
  }
}
