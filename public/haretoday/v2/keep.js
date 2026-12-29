// Once the game has arrived, have a copy put aside on this device (by sw.js), so that it opens quickly next time and without a connection.
// Only the music that has been played is kept. Nothing is asked for while someone is playing.
const V = 'v2', HOME = new URL('../', import.meta.url).href;
const wait = ms => new Promise(done => setTimeout(done, ms));
const idle = async () => { while (['run', 'dead', 'between'].includes(hareToday.mode)) await wait(2000); };
const used = () => [...new Set(performance.getEntriesByType('resource').map(e => e.name).filter(u => u.startsWith(HOME + V + '/')))];
addEventListener('beforeinstallprompt', e => e.preventDefault()); // no pop-up over the game; "Install" stays in the browser's menu

async function keep() {
  const reg = await navigator.serviceWorker.register(HOME + 'sw.js', { updateViaCache: 'none' }), next = reg.installing || reg.waiting;
  if (next) await new Promise(done => { const look = () => next.state === 'activated' && done(); next.addEventListener('statechange', look); look(); });
  const ask = m => new Promise((done, no) => { const c = new MessageChannel(); setTimeout(no, 60000); c.port1.onmessage = e => e.data === 'ok' ? done() : no(); reg.active.postMessage({ version: V, ...m }, [c.port2]); });
  for (let files = used(); files.length; files = files.slice(8)) { await idle(); await ask({ files: files.slice(0, 8) }); }
  await ask({ done: true });
}
if ('serviceWorker' in navigator && 'caches' in window) wait(2500).then(idle).then(keep).catch(() => { /* no room or not allowed: the game then needs a connection each time */ });
