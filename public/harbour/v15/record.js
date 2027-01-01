// What each child has done in the harbour games. No drawing here.
import { both } from './gift.js';
export const ROUNDS = 6, GAPS = [1, 3, 7, 16, 35];
export const fresh = (name, side) => ({ v: 1, name, at: 0, games: {}, ...(side && { side }) }); // side: 'little' (ages 3 to 5) or 'big' (5 to 8)
export const dayOf = (d = new Date()) => Math.round(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5);
export const of = (k, id) => k.games[id] ??= { level: 0, open: 0, lv: {}, items: {}, log: [], trips: 0 };
const lvOf = (g, i) => g.lv[i] ??= { last: [] }, sum = a => a.reduce((x, y) => x + y, 0);
const shuffle = (a, r = Math.random) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
/** Six rounds: one or two old ones that are due, then new and shaky ones first. `make(level)` gives a question with a key. */
export function plan(g, game, day = dayOf(), rnd = Math.random) {
  if (game.plan) return game.plan(g, day, rnd);
  const got = new Map(), n = game.rounds || ROUNDS, add = (lv, tries) => { for (let i = 0; i < tries; i++) { const q = game.make(lv, rnd); if (q && !got.has(q.key)) got.set(q.key, { ...q, lv }); } }; add(g.level, 60); if (g.level) add(g.level - 1, 14); if (got.size < n) for (let l = g.level - 1; l >= 0; l--) add(l, 40);
  const score = q => { const h = g.items[q.key], s = !h ? 1 + rnd() : h[1] ? rnd() * .8 : h[4] <= day ? .6 + rnd() * .8 : 2.5 + rnd(); return s + (q.lv < g.level ? 1.15 : 0); }, best = [...got.values()].map(q => [score(q), q]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  const kinds = {}, out = []; for (const cap of [Math.ceil(n / 2), n]) for (const q of best) { if (out.length >= n || out.includes(q)) continue; const k = q.kind || q.key; if ((kinds[k] || 0) >= cap) continue; kinds[k] = (kinds[k] || 0) + 1; out.push(q); }
  let r = out; for (let t = 0; t < 30; t++) { r = shuffle(out, rnd); if (r.every((q, i) => !i || !q.kind || q.kind !== r[i - 1].kind)) break; } return r;
}
/** items keep [times met, missed last time, day, box, due, lamp] */
export function record(g, q, ok, ms, given, day = dayOf(), at = Date.now()) {
  const h = g.items[q.key] ??= [0, 0, 0, 0, 0, 0], l = lvOf(g, q.lv ?? g.level), out = { lamp: false }; h[0]++; h[1] = ok ? 0 : 1; if (ok && !h[3]) { h[3] = 1; h[4] = day + 1; } else if (ok && day >= h[4]) { h[3] = Math.min(5, h[3] + 1); h[4] = day + GAPS[h[3] - 1]; if (!h[5]) { h[5] = day; out.lamp = true; } } else if (!ok) { h[3] = 0; h[4] = day; } h[2] = day;
  l.last.push(ok ? 1 : 0); if (l.last.length > 14) l.last.shift(); g.log.push([at, q.key, ok ? 1 : 0, Math.round(ms || 0), String(given ?? '').slice(0, 40)]); if (g.log.length > 260) g.log.splice(0, 60); return out;
}
/** Five of the last six right opens the next level, unless a game asks for more: `need` is [right, out of]. */
export function finish(g, levels, need = [5, 6]) { g.trips++; const l = lvOf(g, g.level), last = l.last.slice(-need[1]); if (!l.done && sum(last) >= need[0]) { l.done = 1; if (g.level < levels - 1) { g.level++; g.open = Math.max(g.open, g.level); return { passed: true, next: true }; } return { passed: true }; } return {}; }
export const lamps = k => Object.values(k.games).reduce((n, g) => n + Object.values(g.items).filter(h => h[5]).length, 0);
export function merge(a, b) {
  const [n, o] = (b.at || 0) > (a.at || 0) ? [b, a] : [a, b], games = {};
  for (const id of new Set([...Object.keys(n.games), ...Object.keys(o.games)])) { const x = n.games[id], y = o.games[id]; if (!x || !y) { games[id] = x || y; continue; } const lx = x.log.at(-1)?.[0] || 0, ly = y.log.at(-1)?.[0] || 0, [p, q] = ly > lx ? [y, x] : [x, y], seen = new Set(), log = [...p.log, ...q.log].sort((u, v) => u[0] - v[0]).filter(l => { const k = l[0] + l[1]; return !seen.has(k) && seen.add(k); }).slice(-260), items = { ...q.items }, lv = { ...q.lv }; for (const [k, h] of Object.entries(p.items)) { const w = items[k], m = w && w[0] > h[0] ? [...w] : [...h]; m[5] = w ? h[5] && w[5] ? Math.min(h[5], w[5]) : h[5] || w[5] : h[5]; items[k] = m; } for (const [k, l] of Object.entries(p.lv)) lv[k] = lv[k]?.done ? { ...l, done: 1 } : l; games[id] = { ...p, log, items, lv, open: Math.max(x.open, y.open), trips: Math.max(x.trips, y.trips) }; }
  const wins = both(n, o), gems = { ...o.gems, ...n.gems }; for (const k in gems) { const x = n.gems?.[k], y = o.gems?.[k], num = v => typeof v === 'number'; gems[k] = !x ? y : !y ? x : num(x) && num(y) ? Math.max(x, y) : num(x) ? x : num(y) ? y : x < y ? x : y; } // a number is from before `wins`; otherwise it names the game that won it
  for (const [k, g] of Object.entries(games)) { const u = n.games[k]?.reads, v = o.games[k]?.reads; if (u && v) { const seen = new Set(); g.reads = [...u, ...v].sort((x, y) => x[0] - y[0]).filter(r => !seen.has(r[0]) && seen.add(r[0])).slice(-120); } }
  return { ...n, side: n.side || o.side, at: Math.max(a.at || 0, b.at || 0), games, ...(Object.keys(gems).length && { gems }), ...(Object.keys(wins).length && { wins }) };
}
