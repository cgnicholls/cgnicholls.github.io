// Saving for the copy on the website. The website itself holds nobody's progress.
// A guest's sums last until the page is closed. After logging in, progress lives on a separate, password-checked
// server, with a working copy in this browser that is wiped on logging out.
import { TEST, testing } from './testing.js';
import { merge, fresh } from './learn.js'; import { fresh as look } from './look.js';
const HOME = 'ferry-home-v1', VISIT = TEST ? 'ferry-testing-v1' : 'ferry-visit-v1', AT = TEST ? '' : (document.querySelector('meta[name=saves]')?.content || '').trim().replace(/\/$/, ''), $ = i => document.getElementById(i);
let token = null, revs = {}, sent = {}, get, news, forced, busy = false, again = false, joined = false, online = false;
const pack = k => JSON.stringify({ ...k, log: k.log.slice(-1500) }), good = id => /^k[a-z0-9]{1,23}$/.test(id);
export { TEST, testing };
export const server = !!AT, guest = () => !token;
const all_ = k => TEST ? { ...k, open: 99 } : k, visitor = () => ({ who: 'guest', kids: { guest: all_(fresh('Guest')), little: { ...all_(fresh('Guest', 'more')), ...(TEST && { look: all_(look()) }) } }, gone: {} }); // one for each game
export function read() {
  if (AT) try { const h = JSON.parse(localStorage.getItem(HOME)); if (h?.token) { token = h.token; revs = h.revs || {}; return h.all; } } catch {}
  let v; try { v = JSON.parse(sessionStorage.getItem(VISIT)); } catch {} return v?.kids?.guest && v.kids.little ? v : visitor();
}
export function write(all) { if (token) localStorage.setItem(HOME, JSON.stringify({ token, revs, all })); else sessionStorage.setItem(VISIT, JSON.stringify(all)); }
export const note = ok => TEST ? 'You are testing. Nothing is saved or sent anywhere.' : token ? (online ? 'You are logged in. Progress is saved to your own server, and is there on any device where you log in.' : 'You are logged in, but the server can’t be reached. Progress is safe on this device and will be sent when it can be.') : `You are playing as a guest. Nothing is sent anywhere, and these sums are forgotten when you close the page.${ok ? '' : ' This browser is not letting the game save at all.'}`;
const ask = async (method, p, b) => { const r = await fetch(AT + p, { method, headers: { ...(token && { authorization: 'Bearer ' + token }), ...(b && { 'content-type': 'application/json' }) }, body: b && JSON.stringify(b), credentials: 'omit', cache: 'no-store', referrerPolicy: 'no-referrer' }); return { code: r.status, ...(await r.json().catch(() => ({}))) }; };
const swap = to => { const all = get(); all.who = to.who; all.kids = to.kids; all.gone = {}; };
/** `getAll` gives the live record; `onNews` runs when something newer has arrived; `goHome` when the player has changed. */
export function join(getAll, onNews, goHome) {
  get = getAll; news = onNews; forced = goHome; if (!AT) return; joined = true; pull();
  addEventListener('visibilitychange', () => { if (!document.hidden) pull(); }); addEventListener('online', () => pull());
  $('logF').onsubmit = async e => { e.preventDefault(); const pw = $('logP').value, b = $('logF').querySelector('.go'); if (!pw) return $('logP').focus(); b.disabled = true; $('logT').textContent = 'Checking…';
    try { const r = await ask('POST', '/login', { password: pw }); if (r.token) { token = r.token; revs = {}; sent = {}; swap({ who: null, kids: {} }); try { sessionStorage.removeItem(VISIT); } catch {} $('logP').value = ''; $('logT').textContent = ''; document.activeElement?.blur(); await pull(); news(); forced(); } else { $('logT').textContent = r.code === 401 ? 'That isn’t the password. Try again.' : r.error || 'Logging in isn’t working just now. Try again later.'; $('logP').select(); } }
    catch { $('logT').textContent = 'The server can’t be reached. Check the internet connection and try again.'; } b.disabled = false; };
}
// ---------- the harbour is the way in ----------
/** Who the harbour says is playing. Without that, the page goes to the harbour instead. */
export const now = (() => { try { return JSON.parse(sessionStorage.getItem('harbour-now')); } catch { return null; } })(), hub = !!document.querySelector('meta[name=saves]')?.content, toHarbour = () => { location.href = '../../harbour/'; return true; };
let tried = false;
/** Make her the player here. A child who is new to this game gets a record as soon as we know that the server has none. */
export function adopt(all) {
  if (!now) return; if (!token) { all.who = now.side === 'big' ? 'guest' : 'little'; return; } const n = now.name.toLowerCase(), id = Object.keys(all.kids).find(i => all.kids[i].name.trim().toLowerCase() === n); if (id) { all.who = id; return; } all.who = null; if (!n || !tried) return;
  const k = 'k' + Date.now().toString(36); all.kids[k] = fresh(now.name, now.side === 'big' ? 'ten' : 'more'); all.who = k;
}
export function openLogin() { $('logP').value = ''; $('logT').textContent = ''; }
function out() { for (const i of ['gBody', 'names', 'endL', 'rows', 'whoB', 'lampL']) $(i).textContent = ''; // leave no trace in the page either
  token = null; revs = {}; sent = {}; online = false; try { localStorage.removeItem(HOME); } catch {} swap(visitor()); if (now) return toHarbour(); forced(); }
let tries; const later = () => { clearTimeout(tries); tries = setTimeout(pull, 6000); };
/** Forget this device's login and everything it held. */
export async function logout() { try { await push(); await ask('POST', '/logout'); } catch {} out(); }
/** Fold newer progress into the record that is being played with, rather than swapping it, so that a game in progress never writes to an old copy. */
const plain = x => x && typeof x === 'object' && !Array.isArray(x);
export function graft(a, b) { if (a === b) return a; for (const k of Object.keys(a)) if (!(k in b)) delete a[k]; for (const k of Object.keys(b)) if (plain(a[k]) && plain(b[k])) graft(a[k], b[k]); else if (Array.isArray(a[k]) && Array.isArray(b[k])) { const n = [...b[k]]; a[k].length = 0; for (const x of n) a[k].push(x); } else a[k] = b[k]; return a; }
export async function pull() {
  if (!token) return; const mine = token; let r; try { r = await ask('GET', '/saves/ferry'); } catch { online = false; tried = true; news(); later(); return; } if (token !== mine) return; if (r.code === 401) return out(); if (!r.saves) { online = false; return; }
  online = true; const all = get(); let fresh_ = !tried; tried = true; all.gone ??= {};
  for (const { id, rev, json } of r.saves) { if (!good(id)) continue; revs[id] = rev;
    if (json === null) { sent[id] = null; all.gone[id] = 1; if (all.kids[id]) { delete all.kids[id]; fresh_ = true; } continue; }
    sent[id] = json; if (all.gone[id]) continue;
    try { const far = JSON.parse(json), was = all.kids[id], now = was ? merge(was, far) : far; if (!was || pack(now) !== pack(was)) { if (was) graft(was, now); else all.kids[id] = now; fresh_ = true; } } catch {} }
  if (!all.kids[all.who]) { const last = k => k.log.at(-1)?.[0] || 0; all.who = Object.keys(all.kids).sort((a, b) => last(all.kids[b]) - last(all.kids[a]))[0] || null; fresh_ = true; }
  if (fresh_) news(); await push();
}
/** Send whatever has changed, one at a time. If another device saved first, fold its news in and try again. */
export async function push() {
  if (!token || !joined || !online) return; if (busy) { again = true; return; } busy = true; let stale = false; const mine = token;
  try { const all = get();
    for (const id of Object.keys(all.gone || {})) if (good(id) && sent[id]) { const r = await ask('DELETE', '/saves/ferry/' + id); if (r.code === 401) { busy = false; return out(); } if (r.rev) { revs[id] = r.rev; sent[id] = null; } }
    for (const [id, k] of Object.entries(all.kids)) { if (!good(id)) continue; const json = pack(k); if (json === sent[id]) continue; const r = await ask('PUT', '/saves/ferry/' + id, { rev: revs[id] || 0, json }); if (token !== mine) break; if (r.code === 401) { busy = false; return out(); } if (r.code === 409) stale = true; else if (r.rev) { revs[id] = r.rev; sent[id] = json; } } }
  catch { online = false; later(); }
  busy = false; if (token) try { write(get()); } catch {} if (stale) setTimeout(pull, 300); else if (again) { again = false; setTimeout(push, 400); }
}

/** Her treasures live in the harbour's record, so Ferry reads and changes that one. */
const HARBOUR = () => TEST ? [sessionStorage, 'harbour-testing-v1'] : token ? [localStorage, 'harbour-home-v1'] : [sessionStorage, 'harbour-visit-v1'];
export function harbour(f) { try { const [S, K] = HARBOUR(), h = JSON.parse(S.getItem(K)), all = token ? h.all : h, n = now?.name.toLowerCase(), k = token ? Object.values(all.kids).find(k => k.name.trim().toLowerCase() === n) : all.kids.guest; if (!k) return null; if (f) { f(k); k.at = Date.now(); S.setItem(K, JSON.stringify(h)); } return k; } catch { return null; } }
