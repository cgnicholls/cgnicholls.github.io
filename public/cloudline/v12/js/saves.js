// Keeping what each rider has earned. The website itself holds nobody's things: a guest's stars stay in this browser, and are sent nowhere.
// After the family has logged in, each rider's stars and outfit live on a separate, password-checked server, the one that Ferry, Harbour
// Shop and The Harbour use, with a working copy in this browser that is wiped on logging out.
import { fresh, merge, clean, tidyName } from './outfit.js';
const HOME = 'cloudline-home-v1', GUEST = 'cloudline.guest', LEFT = 'cloudline.left', DEVICE = 'cloudline.device', GAME = 'cloudline', FAMILY = ['ferry', 'shop', 'harbour'], AT = (document.querySelector('meta[name=saves]')?.content || '').trim().replace(/\/$/, '');
const get = k => { try { return localStorage.getItem(k); } catch { return null; } }, set = (k, v) => { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); return true; } catch { return false; } }, read = k => { try { return JSON.parse(get(k)); } catch { return null; } }, good = id => /^k[a-z0-9]{1,23}$/.test(id), pack = r => JSON.stringify(r);
let home = null, guest = fresh(''), device = 'd0', sent = {}, busy = false, again = false, online = false, wait = 0, pushing = 0, news = () => { };
const token = () => home?.token;
export const server = !!AT, inside = () => !!home, reached = () => online, who = () => home ? home.all.who : null, me = () => (home && home.all.kids[home.all.who]) || guest;
const keep = () => home ? set(HOME, JSON.stringify(home)) : set(GUEST, JSON.stringify(guest));
export const peek = () => { const h = read(HOME), r = h?.all?.kids?.[h.all.who] || read(GUEST); return r ? clean(r) : fresh(''); }; // who will be playing, before anything else has started
export function start(onNews, old) {
  news = onNews; device = get(DEVICE); if (!/^[a-z0-9]{8}$/.test(device || '')) { device = Array.from(crypto.getRandomValues(new Uint8Array(8)), b => 'abcdefghijklmnopqrstuvwxyz0123456789'[b % 36]).join(''); set(DEVICE, device); }
  const g = read(GUEST); guest = g ? clean(g) : Object.assign(fresh(''), old); guest.name = ''; if (!AT) return;
  const h = read(HOME); if (h?.token && h.all) { home = { token: h.token, lent: h.lent || null, revs: h.revs || {}, all: { who: h.all.who || null, kids: {}, gone: h.all.gone || {}, names: h.all.names || {} } }; for (const [id, k] of Object.entries(h.all.kids || {})) if (good(id)) home.all.kids[id] = clean(k); if (home.lent && read(home.lent + '-home-v1')?.token !== home.token) wipe(false); }
  if (!home && !get(LEFT)) for (const f of FAMILY) { const t = read(f + '-home-v1')?.token; if (typeof t === 'string' && t) { home = blank(t, f); keep(); break; } } // the family has already logged in on this device, in one of the other games
  if (home) { pull(); names(); } addEventListener('visibilitychange', () => { if (!home) return; if (document.hidden) push(); else pull(); }); addEventListener('online', () => pull());
}
const blank = (token, lent = null) => ({ token, lent, revs: {}, all: { who: null, kids: {}, gone: {}, names: {} } });
const ask = async (method, p, b, more) => { const r = await fetch(AT + p, { method, headers: { ...(token() && { authorization: 'Bearer ' + token() }), ...(b && { 'content-type': 'application/json' }) }, body: b && JSON.stringify(b), credentials: 'omit', cache: 'no-store', referrerPolicy: 'no-referrer', ...more }); return { code: r.status, ...(await r.json().catch(() => ({}))) }; };
// --- riders ----------------------------------------------------------------------------------------------------------------------------
const low = n => String(n).toLowerCase(); // each game numbers its children in its own way: it is the name that says who is who
export function riders() { if (!home) return []; const { kids, names } = home.all, mine = new Set(Object.values(kids).map(k => low(k.name))), known = new Set(Object.values(names).map(low)); return [...Object.keys(kids), ...Object.keys(names).filter(id => !kids[id] && !mine.has(low(names[id])))].sort().map(id => ({ id, name: kids[id]?.name || names[id], r: kids[id] || null, here: !known.has(low(kids[id]?.name || names[id])) })).filter(k => k.name); }
export function pick(id) { if (!home) return; if (id && !home.all.kids[id]) { if (!home.all.names[id]) return; home.all.kids[id] = fresh(home.all.names[id]); } home.all.who = id; keep(); soon(); }
export function add(name) { name = tidyName(name); if (!home || !name) return null; let n = Date.now(); while (home.all.kids['k' + n.toString(36)]) n++; const id = 'k' + n.toString(36); home.all.kids[id] = fresh(name); home.all.who = id; keep(); soon(); return id; }
export function remove(id) { if (!home || !home.all.kids[id]) return; delete home.all.kids[id]; home.all.gone[id] = 1; if (home.all.who === id) home.all.who = null; keep(); soon(); }
// stars and things from before anyone logged in, on this device: they can be brought along by a rider who is just starting
export const spare = () => home && (Object.values(guest.got).some(n => n > 0) || Object.values(guest.xp).some(n => n > 0) || guest.own.length > 0);
export function bring() { if (!home?.all.kids[home.all.who]) return; const r = me(), g = guest; for (const [k, n] of Object.entries(g.got)) r.got[k] = (r.got[k] || 0) + n; for (const [k, n] of Object.entries(g.xp)) r.xp[k] = (r.xp[k] || 0) + n; r.own = [...new Set([...r.own, ...g.own])].sort(); r.wears = { ...g.wears, ...r.wears }; r.dress = { ...g.dress, ...r.dress }; r.uni ||= g.uni; r.rider ||= g.rider; r.seen = Math.max(r.seen, g.seen); r.at = Date.now(); for (const k of ['best', 'bestKids', 'runs']) r[k] = Math.max(r[k], g[k]); guest = fresh(''); set(GUEST, JSON.stringify(guest)); keep(); soon(); }
// change something about whoever is riding
export function change(fn) { const r = me(); fn(r); const ok = keep(); if (home) soon(); return ok; }
export const earn = (n, way = 0) => change(r => { r.got[device] = (r.got[device] || 0) + n; if (way) r.xp[device] = (r.xp[device] || 0) + way; });
// --- logging in and out ----------------------------------------------------------------------------------------------------------------
export async function login(password) {
  try { const r = await ask('POST', '/login', { password }); if (!r.token) return r.code === 401 ? 'That isn’t the password. Try again.' : r.error || 'Logging in isn’t working just now. Try again later.'; home = blank(r.token); sent = {}; set(LEFT, null); keep(); await Promise.all([pull(), names()]); return ''; }
  catch { return 'The server can’t be reached. Check the internet connection and try again.'; }
}
function wipe(tell = true) { home = null; sent = {}; online = false; set(HOME, null); if (tell) news('out'); }
// Forget this device's login and everything it held. A login lent by another game goes on there
export async function logout() { if (!home) return; try { await push(); if (home && !home.lent) await ask('POST', '/logout'); } catch { /* it lapses by itself in time */ } set(LEFT, '1'); wipe(); }
export const lent = () => home?.lent || null;
// --- to and from the server ---------------------------------------------------------------------------------------------------------------
const later = () => { clearTimeout(wait); wait = setTimeout(pull, 8000); }, soon = () => { clearTimeout(pushing); pushing = setTimeout(push, 900); };
export async function pull() {
  if (!home) return; const mine = token(); let r; try { r = await ask('GET', '/saves/' + GAME); } catch { online = false; later(); return; } if (token() !== mine) return; if (r.code === 401) return wipe(); if (!r.saves) { online = false; return; }
  online = true; const all = home.all; let changed = false;
  for (const { id, rev, json } of r.saves) {
    if (!good(id)) continue; home.revs[id] = rev; if (json === null) { sent[id] = null; if (all.kids[id]) { delete all.kids[id]; if (all.who === id) all.who = null; changed = true; } delete all.gone[id]; continue; }
    sent[id] = json; if (all.gone[id]) continue; try { const far = clean(JSON.parse(json)), was = all.kids[id], now = was ? merge(was, far) : far; if (!was || pack(now) !== pack(clean(was))) { if (was) { for (const k of Object.keys(was)) delete was[k]; Object.assign(was, now); } else all.kids[id] = now; changed = true; } } catch { /* not ours: leave it alone */ }
  }
  keep(); if (changed) news('in'); await push();
}
// the names of the children who play the other games, so that nobody has to type them again. Nothing else is looked at or kept
async function names() {
  const mine = token(), lists = await Promise.all(FAMILY.map(async g => { try { return (await ask('GET', '/saves/' + g)).saves || []; } catch { return []; /* they can still be typed */ } })), found = {}, seen = new Set();
  for (const { id, json } of lists.flat()) if (good(id) && json) try { const n = tidyName(JSON.parse(json).name); if (n && !seen.has(low(n))) { seen.add(low(n)); found[id] = n; } } catch { /* not a child's record */ }
  if (token() !== mine || !seen.size) return; const was = JSON.stringify(home.all.names); home.all.names = found; if (JSON.stringify(found) !== was) { keep(); news('names'); }
}
// send whatever has changed, one rider at a time. If another device saved first, fold its news in and try again
export async function push() {
  if (!home || !online) return; if (busy) { again = true; return; } busy = true; let stale = false; const mine = token(), quit = document.hidden ? { keepalive: true } : {};
  try {
    for (const id of Object.keys(home.all.gone)) if (good(id)) { if (!sent[id]) { delete home.all.gone[id]; continue; } const r = await ask('DELETE', `/saves/${GAME}/${id}`, undefined, quit); if (token() !== mine) { busy = false; return; } if (r.code === 401) { busy = false; return wipe(); } if (r.rev) { home.revs[id] = r.rev; sent[id] = null; delete home.all.gone[id]; } }
    for (const [id, k] of Object.entries(home.all.kids)) { if (!good(id)) continue; const json = pack(clean(k)); if (json === sent[id]) continue; const r = await ask('PUT', `/saves/${GAME}/${id}`, { rev: home.revs[id] || 0, json }, quit); if (token() !== mine) { busy = false; return; } if (r.code === 401) { busy = false; return wipe(); } if (r.code === 409) stale = true; else if (r.rev) { home.revs[id] = r.rev; sent[id] = json; } }
  } catch { online = false; later(); }
  busy = false; if (home) keep(); if (stale) setTimeout(pull, 300); else if (again) { again = false; setTimeout(push, 400); }
}
