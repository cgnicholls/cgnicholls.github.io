// Lets Cloudline open without a connection. The page says which files to put aside (see the script at the end of
// index.html); this fetches them, away from the page so that nothing on it stutters, and hands them out from then on.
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
  try {
    const got = await fetch(request), at = request.url.match(/\/(v\d+)\/assets\/(?:r|home)\//); // riders with their hair and clothes, and the stable, are kept as they are first seen
    if (got.ok && at) { const twin = got.clone(); caches.open('cloudline-' + at[1]).then(c => c.put(request.url, twin)).catch(() => { }); }
    return got;
  } catch (e) {
    // The picture setting was changed with no connection: the same surface in the other size will do.
    const twin = await kept(request.url.replace(/\/([st])(\d\d[an]\.jpg)$/, (_, size, rest) => (size === 's' ? '/t' : '/s') + rest));
    if (twin) return twin;
    throw e;
  }
}

// From the page: { version, files } puts those files aside; { version, done } keeps the page itself, last of all, so that a page is
// only ever kept with all of its files, and then clears older versions away.
self.addEventListener('message', e => {
  const reply = e.ports[0], work = e.data.done ? finish(e.data.version) : keep(e.data.version, e.data.files);
  e.waitUntil(work.then(() => reply.postMessage('ok'), () => reply.postMessage('failed')));
});
async function keep(version, files) {
  const copy = await caches.open('cloudline-' + version);
  await Promise.all(files.map(async url => { if (!await copy.match(url)) await copy.add(url); }));
}
async function finish(version) {
  const name = 'cloudline-' + version, copy = await caches.open(name), fresh = await fetch(HOME, { cache: 'no-cache' });
  if (!fresh.ok || !(await fresh.clone().text()).includes(version + '/js/main.js')) return; // a newer version is out: it will be kept when it is opened
  await copy.put(HOME, fresh);
  for (const k of await caches.keys()) if (k.startsWith('cloudline-') && k !== name) await caches.delete(k);
}
