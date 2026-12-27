// One more and one less, for a child who isn't reading yet. Same shape as learn.js, so the game can use either.
//
// Each question is met in three ways:
//   0 see   the friends are counted, one hops on or off, then "How many now?"
//   1 say   she taps how many there will be, then it happens
//   2 head  no ferry in sight: "What is one more than four?" It sails in afterwards to show her
// "Head" is rare, and never in the first three trips. Getting one right again on a later day lights a harbour lamp.
const R = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i), more = a => ({ key: `m${a}`, kind: 'more', a, ans: a + 1 }), less = a => ({ key: `l${a}`, kind: 'less', a, ans: a - 1 });
export const LEVELS = [
  { name: 'One more', about: 'up to 5', facts: R(1, 4).map(more) },
  { name: 'One less', about: 'up to 5', facts: R(2, 5).map(less) },
  { name: 'More or less?', about: 'up to 5', facts: [...R(1, 4).map(more), ...R(2, 5).map(less)] },
  { name: 'One more, bigger', about: 'up to 10', facts: R(4, 9).map(more) },
  { name: 'One less, bigger', about: 'up to 10', facts: R(5, 10).map(less) },
  { name: 'All of them', about: 'up to 10', facts: [...R(1, 9).map(more), ...R(2, 10).map(less)] },
];
export const FACTS = Object.fromEntries(LEVELS.flatMap(l => l.facts).map(f => [f.key, f]));
export const TRIP = 6, GAPS = [1, 3, 7, 16, 35], QUICK = 7000, LIFT = 12;
export const headIn = trips => trips < 3 ? 0 : trips < 8 ? 1 : 2;
const SPOTS = [[], [3], [2, 4]], today = (d = new Date()) => Math.round(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5);
const lvOf = (s, i) => s.lv[i] ??= { sup: 0, streak: 0, slip: 0, mist: [], last: [] }, factOf = (s, k) => s.facts[k] ??= { box: 0, due: 0, lamp: 0, seen: 0, miss: 0, last: 0, clear: 0 };
const shuffle = (a, r) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
export function planTrip(s, day = today(), rnd = Math.random) {
  const L = LEVELS[s.level], due = shuffle(Object.keys(s.facts).filter(k => FACTS[k] && s.facts[k].box > 0 && s.facts[k].due <= day), rnd).slice(0, 2);
  const score = k => { const x = s.facts[k]; return !x?.seen ? rnd() : 1 + (x.box ? 1 : 0) - Math.min(x.miss, 2) + rnd() * 1.5; }, pool = L.facts.map(f => f.key).filter(k => !due.includes(k)).map(k => [score(k), k]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  // try orders until no question comes twice running, easiest first
  let q; for (let t = 0; t < 60; t++) { q = shuffle([...due, ...R(0, TRIP - due.length - 1).map(i => pool[i % pool.length])], rnd); if (q.every((k, i) => k !== q[i - 1])) break; }
  const can = [...new Set(q)].filter(k => { const f = s.facts[k]; return f && !f.miss && f.clear >= 2; }).slice(0, headIn(s.trips)), spots = SPOTS[can.length];
  can.forEach((k, i) => { const at = q.indexOf(k), to = spots[i], r = [...q]; [r[at], r[to]] = [r[to], r[at]]; if (r.every((x, n) => x !== r[n - 1])) q = r; });
  const head = new Set(can.map(k => q.indexOf(k)).filter(i => i > 0 && i < TRIP - 1));
  return q.map((key, i) => ({ key, review: due.includes(key), mist: head.has(i) && !head.has(i - 1) }));
}
export const supportFor = (s, item) => item.mist && !s.facts[item.key]?.miss ? 2 : (s.facts[item.key]?.miss > 1) ? 0 : item.review ? 1 : Math.min(1, lvOf(s, s.level).sup);
export function record(s, item, sup, ok, ms, given, day = today(), at = Date.now()) {
  const f = factOf(s, item.key), L = lvOf(s, s.level), out = { lamp: false, hung: false }; f.seen++; f.last = day; f.miss = ok ? Math.max(0, f.miss - 1) : f.miss + 1;
  if (sup) { f.clear = ok ? f.clear + 1 : 0; if (ok) f.ms = Math.round(f.ms ? f.ms * .6 + ms * .4 : ms);
    if (ok && !f.box) { f.box = 1; f.due = day + 1; out.hung = !f.lamp; } else if (ok && day >= f.due) { f.box = Math.min(GAPS.length, f.box + 1); f.due = day + GAPS[f.box - 1]; if (!f.lamp) { f.lamp = day; out.lamp = true; } } else if (!ok && f.box) { f.box = 1; f.due = day + 1; } }
  if (!item.review) { if (ok) { L.slip = 0; if (++L.streak >= 3 && L.sup < 1) { L.sup = 1; L.streak = 0; } } else { L.streak = 0; if (++L.slip >= 2 && L.sup) { L.sup = 0; L.slip = 0; } } if (sup) { L.last.push(ok ? 1 : 0); if (L.last.length > TRIP) L.last.shift(); } }
  s.log.push([at, item.key, sup, ok ? 1 : 0, Math.round(ms), given]); if (s.log.length > 4000) s.log.splice(0, 500); return out;
}
const sum = a => (a || []).reduce((x, y) => x + y, 0);
/** Five of her last six right, answering before it happens, opens the next crossing. */
export function finishTrip(s, friends) { s.trips++; const L = lvOf(s, s.level); if (sum(L.last) < TRIP - 1 || L.done) return { passed: false }; const n = friends(s).length; L.done = 1; if (s.level < LEVELS.length - 1) { s.open = Math.max(s.open, s.level + 1); s.level++; } return { passed: true, friend: friends(s)[n] || null }; }
export const progress = (s, i) => { const L = s.lv[i]; return !L ? 0 : L.done ? 1 : Math.min(.95, (L.sup ? .25 : 0) + sum(L.last) * .14); };
export const status = (s, k) => { const f = s.facts[k]; return !f?.seen ? 'new' : f.miss ? 'shaky' : !f.box ? 'learning' : f.ms > QUICK ? 'slow' : f.lamp ? 'known' : 'today'; };
export const show = k => { const f = FACTS[k]; return `one ${f.kind} than ${f.a}`; };
/** Three numbers to choose from. The right one is not always in the same place, and the usual slips are there too. */
export function choices(f, rnd = Math.random) { const { a, ans } = f, sets = (f.kind === 'more' ? [[a - 1, a, ans], [a, ans, ans + 1]] : [[ans - 1, ans, a], [ans, a, a + 1]]).filter(t => t[0] > 0 && t[2] <= 10); return sets[rnd() * sets.length | 0]; }
export function advice(s) {
  const by = st => Object.keys(s.facts).filter(k => FACTS[k] && status(s, k) === st).slice(0, 5).map(show).join(', '), cap = t => t[0].toUpperCase() + t.slice(1), out = [], wrong = s.log.filter(l => !l[3] && FACTS[l[1]]), same = wrong.filter(l => l[5] === FACTS[l[1]].a).length, flip = wrong.filter(l => l[5] === 2 * FACTS[l[1]].a - FACTS[l[1]].ans).length;
  if (by('shaky')) out.push(['Shaky', `${cap(by('shaky'))}. Try it with toys on a sofa: count them, add or take one, and ask before counting again.`]);
  if (wrong.length > 3 && flip / wrong.length > .4) out.push(['Mixing up more and less', 'She often goes the other way. Act out both words away from the screen: "one more blueberry", "one less blueberry".']);
  if (wrong.length > 3 && same / wrong.length > .4) out.push(['Saying the starting number', 'She often gives the number she began with. Pause after "one more is coming" and let her say what will change.']);
  if (by('slow')) out.push(['Right but slow', `${cap(by('slow'))}. She may be counting them all again. Counting forwards and backwards on the stairs helps.`]);
  if (!out.length) out.push(['Nothing worrying', s.log.length < 12 ? 'Play a couple of trips and this page will start to say what to work on.' : 'Nothing is shaky at the moment. One or two short trips a day is plenty.']); return out;
}
