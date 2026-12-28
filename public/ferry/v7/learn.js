// What to ask, how much help to give, and what she knows. No drawing here, so it can be tested on its own.
//
// Every sum is met in three ways, with the help fading as she gets surer:
//   0 steps  the make-ten method, one small question at a time
//   1 look   the ferries are in view and she gives the whole answer
//   2 mist   the ferries are hidden and she works it out in her head
// The mist is a treat to be earned, not the usual thing. A sum is only misty once she has got it right twice with
// the ferries in view, a trip never starts or ends with mist, and a new captain's first trip has none.
// A sum she gets right in the mist comes back on later days (1, 3, 7, 16 and 35 days on). Remembering it on a
// later day lights a harbour lamp, and a lit lamp never goes out.
const R = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
const add = (a, b) => ({ key: `${a}+${b}`, kind: 'add', a, b, ans: a + b }), sub = (a, b) => ({ key: `${a}-${b}`, kind: 'sub', a, b, ans: a - b });
const bond = a => ({ key: `${a}+?`, kind: 'bond', a, b: 10 - a, ans: 10 - a }), teen = b => ({ key: `10+${b}`, kind: 'teen', a: 10, b, ans: 10 + b });
const cross = (as, bs) => as.flatMap(a => bs.filter(b => a + b > 10).map(b => add(a, b))), back = (ts, bs) => ts.flatMap(t => bs.filter(b => t - b < 10).map(b => sub(t, b)));
export const LEVELS = [
  { id: 'fill', name: 'Fill the boat', about: 'Pairs that make 10', facts: R(1, 9).map(bond) },
  { id: 'teen', name: 'Ten and some more', about: '10 + 3 = 13', facts: R(1, 9).map(teen) },
  { id: 'nine', name: 'Nine on board', about: '9 + 5: one more fills it', facts: cross([9], R(2, 9)) },
  { id: 'eight', name: 'Eight on board', about: '8 + 5: two more fill it', facts: cross([8], R(3, 9)) },
  { id: 'seven', name: 'Seven and six on board', about: '7 + 5, 6 + 8', facts: cross([7, 6], R(4, 9)) },
  { id: 'adding', name: 'All the adding', about: 'Any two numbers past 10', facts: cross(R(4, 9), R(2, 9)) },
  { id: 'near', name: 'Nearly all here', about: '13 − 9: count up through 10', facts: back(R(11, 15), [9, 8]) },
  { id: 'half', name: 'Half of them here', about: '13 − 5', facts: back(R(11, 15), [7, 6, 5, 4]) },
  { id: 'big', name: 'Big bookings', about: '16 − 7', facts: back(R(16, 18), [9, 8, 7]) },
  { id: 'both', name: 'Coming and going', about: 'Adding and taking away, mixed', facts: [...cross(R(5, 9), R(3, 9)), ...back(R(11, 18), R(4, 9))] }];
export const FACTS = Object.fromEntries(LEVELS.flatMap(l => l.facts).map(f => [f.key, f]));
export const FRIENDS = ['rabbit', 'fox', 'bear', 'penguin', 'duck', 'panda', 'cat', 'koala'];
/** How many of a trip's eight sums may be misty: none at first, then one, two, and never more than three. */
export const mistIn = trips => trips < 1 ? 0 : trips < 3 ? 1 : trips < 10 ? 2 : 3;
export const LIFT = 14; // seconds before the mist clears by itself
const SPOTS = [[], [4], [3, 5], [2, 4, 6]];
export const TRIP = 8, GAPS = [1, 3, 7, 16, 35], QUICK = 5000;
export const today = (d = new Date()) => Math.round(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5);
export const fresh = (name, mode) => ({ v: 1, name, ...(mode && { mode }), level: 0, open: 0, lv: {}, facts: {}, log: [], trips: 0 });
const lvOf = (s, i) => s.lv[i] ??= { sup: i < 2 ? 1 : 0, streak: 0, slip: 0, mist: [] }, factOf = (s, k) => s.facts[k] ??= { box: 0, due: 0, lamp: 0, seen: 0, miss: 0, last: 0 };
const shuffle = (a, r) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };

const ready = f => f && !f.miss && (f.clear >= 2 || (f.box > 0 && !(f.ms > LIFT * 1000)));
export function planTrip(s, day = today(), rnd = Math.random) {
  const L = LEVELS[s.level], mine = new Set(L.facts.map(f => f.key));
  const due = shuffle(Object.keys(s.facts).filter(k => FACTS[k] && s.facts[k].box > 0 && s.facts[k].due <= day), rnd).sort((a, b) => s.facts[a].box - s.facts[b].box).slice(0, 2);
  const score = f => { const x = s.facts[f.key]; return !x || !x.seen ? 1 + rnd() : (x.box ? 3 : 0) - Math.min(x.miss, 2) + rnd() * 1.5; };
  const pool = L.facts.filter(f => !due.includes(f.key)).map(f => [score(f), f.key]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  const now = []; for (let i = 0; now.length < TRIP - due.length; i++) now.push(pool[i % pool.length]);
  const q = shuffle(now, rnd); due.forEach((k, i) => q.splice(i * 3, 0, k)); // begin with something she knows
  for (let i = 1; i < q.length; i++) if (q[i] === q[i - 1]) { const j = q.findIndex((k, n) => k !== q[i] && q[n - 1] !== q[i] && q[n + 1] !== q[i]); if (j >= 0) [q[i], q[j]] = [q[j], q[i]]; }
  // choose which are misty: up to one or two from other days first, then sums from this crossing
  const max = mistIn(s.trips), can = q.filter((k, i) => q.indexOf(k) === i && ready(s.facts[k])), old = can.filter(k => due.includes(k)).slice(0, Math.ceil(max / 2)), misty = [...old, ...can.filter(k => !due.includes(k))].slice(0, max);
  if (misty.length < max) misty.push(...can.filter(k => due.includes(k) && !misty.includes(k)).slice(0, max - misty.length));
  const spots = SPOTS[misty.length], rest = [...q]; for (const k of misty) rest.splice(rest.indexOf(k), 1); misty.forEach((k, i) => rest.splice(spots[i], 0, k));
  for (let n = 0; n < 9; n++) for (let i = 1; i < rest.length; i++) if (rest[i] === rest[i - 1]) { const at = spots.includes(i) ? i - 1 : i, j = rest.findIndex((k, n) => !spots.includes(n) && k !== rest[at] && rest[n - 1] !== rest[at] && rest[n + 1] !== rest[at] && rest[at - 1] !== k && rest[at + 1] !== k); if (j >= 0) [rest[at], rest[j]] = [rest[j], rest[at]]; }
  return rest.map((key, i) => ({ key, review: due.includes(key), mine: mine.has(key), mist: spots.includes(i) }));
}
export function supportFor(s, item) {
  const f = s.facts[item.key], easy = ['bond', 'teen'].includes(FACTS[item.key].kind); if (item.mist && !f?.miss) return 2;
  return f?.miss > 1 && !easy ? 0 : item.review || easy ? 1 : Math.min(1, lvOf(s, s.level).sup);
}
/** Record a first answer. Returns what changed, so the game can show it. */
export function record(s, item, sup, ok, ms, given, day = today(), at = Date.now()) {
  const f = factOf(s, item.key), L = lvOf(s, s.level), out = { lamp: false, hung: false, helpDown: false, helpUp: false };
  f.seen++; f.last = day; f.miss = ok ? Math.max(0, f.miss - 1) : f.miss + 1; f.ms = ok && sup === 2 ? Math.round(f.ms ? f.ms * .6 + ms * .4 : ms) : f.ms;
  if (sup === 1) f.clear = ok ? (f.clear || 0) + 1 : 0; else if (sup === 2 && !ok) f.clear = 0;
  if (sup === 2) {
    if (ok && !f.box) { f.box = 1; f.due = day + GAPS[0]; out.hung = !f.lamp; }
    else if (ok && day >= f.due) { f.box = Math.min(GAPS.length, f.box + 1); f.due = day + GAPS[f.box - 1]; if (!f.lamp) { f.lamp = day; out.lamp = true; } }
    else if (!ok && f.box) { f.box = 1; f.due = day + 1; }
  }
  if (!item.review) {
    if (ok) { L.slip = 0; if (++L.streak >= 3 && L.sup < 1) { L.sup++; L.streak = 0; out.helpDown = true; } }
    else { L.streak = 0; if (++L.slip >= 2 && L.sup > (s.level < 2 ? 1 : 0)) { L.sup--; L.slip = 0; out.helpUp = true; } }
    if (sup) { (L.last ??= []).push(ok ? 1 : 0); if (L.last.length > TRIP) L.last.shift(); }
    if (sup === 2) { L.mist.push(ok ? 1 : 0); if (L.mist.length > 4) L.mist.splice(0, L.mist.length - 4); }
  }
  s.log.push([at, item.key, sup, ok ? 1 : 0, Math.round(ms), given]); if (s.log.length > 4000) s.log.splice(0, 500);
  return out;
}
/** After a trip: seven of her last eight right, and three right out of her last four in the mist, opens the next crossing. */
export function finishTrip(s) {
  s.trips++; const L = lvOf(s, s.level), sum = a => (a || []).reduce((x, y) => x + y, 0), pass = sum(L.last) >= TRIP - 1 && sum(L.mist) >= 3;
  if (pass && !L.done) { L.done = 1; const from = friends(s).length; if (s.level < LEVELS.length - 1) { s.open = Math.max(s.open, s.level + 1); s.level++; } return { passed: true, friend: friends(s)[from] || null }; }
  return { passed: false };
}
/** Fold together two records of the same child from two devices, losing nothing either one knew. */
export function merge(a, b) {
  const seen = new Set(), log = [...a.log, ...b.log].sort((x, y) => x[0] - y[0]).filter(l => { const k = l[0] + l[1]; return !seen.has(k) && seen.add(k); }).slice(-4000), last = x => x.log.at(-1)?.[0] || 0, n = last(b) > last(a) ? b : a, o = n === a ? b : a;
  const facts = { ...o.facts }, lv = { ...o.lv };
  for (const [k, f] of Object.entries(n.facts)) { const g = facts[k], w = g && g.seen > f.seen ? g : f; facts[k] = { ...w, lamp: f.lamp && g?.lamp ? Math.min(f.lamp, g.lamp) : f.lamp || g?.lamp || 0 }; }
  for (const [k, l] of Object.entries(n.lv)) lv[k] = lv[k]?.done ? { ...l, done: 1 } : l;
  const look = a.look && b.look ? merge(a.look, b.look) : a.look || b.look, end = x => Math.max(last(x), x.look ? last(x.look) : 0), play = (end(b) > end(a) ? b : a).play;
  return { ...n, ...(look && { look }), ...(play && { play }), facts, lv, log, open: Math.max(a.open, b.open), trips: Math.max(a.trips, b.trips) };
}
const both = (s, k) => [...Object.values(s[k]), ...Object.values(s.look?.[k] || {})]; // a little captain has two games
export const friends = s => FRIENDS.slice(0, Math.min(FRIENDS.length, 3 + both(s, 'lv').filter(l => l.done).length));
export const lamps = s => both(s, 'facts').filter(f => f.lamp).length, hung = s => both(s, 'facts').filter(f => f.box || f.lamp).length;
export const progress = (s, i) => { const L = s.lv[i]; if (!L) return 0; if (L.done) return 1; const sum = a => (a || []).reduce((x, y) => x + y, 0); return Math.min(.95, (L.sup ? .2 : 0) + sum(L.last) * .05 + Math.min(3, sum(L.mist)) * .12); };
/** The make-ten steps for a sum. */
export function steps(f) {
  if (f.kind === 'add') return [{ ask: 'fill', ans: 10 - f.a }, { ask: 'left', ans: f.b - (10 - f.a) }, { ask: 'all', ans: f.ans }];
  if (f.kind === 'sub') return [{ ask: 'first', ans: 10 - f.b }, { ask: 'second', ans: f.a - 10 }, { ask: 'come', ans: f.ans }];
  return [{ ask: f.kind === 'bond' ? 'fill' : 'all', ans: f.ans }];
}
export const status = (s, k) => { const f = s.facts[k]; if (!f || !f.seen) return 'new'; if (f.miss > 0) return 'shaky'; if (!f.box) return 'learning'; return f.ms > QUICK ? 'slow' : f.lamp ? 'known' : 'today'; };
export function advice(s) {
  const by = st => Object.keys(s.facts).filter(k => FACTS[k] && status(s, k) === st), out = [], pretty = a => a.slice(0, 6).map(show).join(', ');
  const shaky = by('shaky'), slow = by('slow'), wrong = s.log.filter(l => !l[3] && l[2] > 0);
  if (shaky.length) out.push(['Shaky', `${pretty(shaky)}. Try these with cubes and two ten-frames: fill the first ten, then see what is left.`]);
  if (slow.length) out.push(['Right but slow', `${pretty(slow)}. She may be counting on. Ask "how many to make ten?" before the answer.`]);
  const off = wrong.filter(l => Math.abs(l[5] - FACTS[l[1]]?.ans) === 1).length; if (wrong.length >= 5 && off / wrong.length > .5) out.push(['One out', 'More than half of her slips are one too many or one too few. That usually means counting the starting number. Practise counting on from ten: "ten… eleven, twelve, thirteen".']);
  if (!out.length) out.push(['Nothing worrying', s.log.length < 16 ? 'Play a couple of trips and this page will start to say what to work on.' : 'No sum is shaky at the moment. Keep to a trip or two a day so the older ones come back.']);
  return out;
}
export const show = k => { const f = FACTS[k]; return f.kind === 'bond' ? `${f.a} + ? = 10` : f.kind === 'sub' ? `${f.a} − ${f.b}` : `${f.a} + ${f.b}`; };
