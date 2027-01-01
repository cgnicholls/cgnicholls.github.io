// Quick look: seeing how many without counting (subitising). Same shape as more.js, so the game can use either.
//
// The ferry has a blind. It goes up, she sees who is aboard, it comes down, and she taps how many she saw.
//   0 long    a look of four seconds: time to count if she wants to
//   1 quick   two seconds
//   2 blink   just over one second: too short to count, so she has to see it
// She can always have another peek; that counts as a long look. The same number turns up in different patterns, moved
// along and turned round, so that she learns the number and not the picture.
const R = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i), row = (r, ...c) => c.map(x => [r, x]);
const P = { // seats as [row, place]: row 0 is the back
  '1a': row(0, 2), '2a': row(0, 1, 2), '2b': [...row(0, 2), ...row(1, 2)], '2c': row(0, 0, 4), '3a': row(0, 1, 2, 3), '3b': [...row(0, 1, 3), ...row(1, 2)], '3c': [...row(0, 2), ...row(1, 1, 3)], '3d': [...row(0, 0, 3), ...row(1, 4)],
  '4a': [...row(0, 1, 2), ...row(1, 1, 2)], '4b': row(0, 0, 1, 2, 3), '4c': [...row(0, 1, 2, 3), ...row(1, 2)], '4d': [...row(0, 0, 4), ...row(1, 0, 4)], '5a': row(0, 0, 1, 2, 3, 4), '5b': [...row(0, 1, 2, 3), ...row(1, 1, 2)], '5c': [...row(0, 1, 3), ...row(1, 0, 2, 4)], '5d': [...row(0, 0, 1, 2, 3), ...row(1, 2)],
  ...Object.fromEntries(R(1, 5).map(k => [5 + k + 'f', [...row(0, 0, 1, 2, 3, 4), ...row(1, ...R(0, k - 1))]])), '6g': [...row(0, 1, 2, 3), ...row(1, 1, 2, 3)], '6h': [...row(0, 0, 1, 2, 3), ...row(1, 1, 2)], '7g': [...row(0, 0, 1, 2, 3), ...row(1, 0, 1, 2)], '7h': [...row(0, 1, 2, 3), ...row(1, 0, 1, 2, 3)], '8g': [...row(0, 0, 1, 2, 3), ...row(1, 0, 1, 2, 3)] };
export const FACTS = Object.fromEntries(Object.entries(P).map(([k, seats]) => ['s' + k, { key: 's' + k, kind: 'look', seats, ans: seats.length, parts: [0, 1].map(r => seats.filter(s => s[0] === r).length) }]));
const L = (name, about, keys, tiles, o) => ({ name, about, facts: keys.split(' ').map(k => FACTS['s' + k]), tiles, ...o });
export const LEVELS = [
  L('One, two, three', 'up to 3', '1a 2a 2b 3a 3b 3c', [1, 2, 3]), L('And four', 'up to 4', '2a 2b 3a 3b 3c 4a 4b 4c', [1, 2, 3, 4]), L('And five', 'up to 5', '3a 3b 4a 4b 4c 5a 5b 5c 5d', [1, 2, 3, 4, 5]),
  L('All mixed up', 'spread out, different friends', '2c 3c 3d 4a 4c 4d 5b 5c 5d', [1, 2, 3, 4, 5], { mixed: 1 }), L('Five and some more', '6 to 10: a full row, and the rest', '6f 7f 8f 9f 10f', [6, 7, 8, 9, 10], { rows: 1 }), L('Two groups', '3 and 3, 4 and 3', '5b 6g 6h 7g 7h 8g 6f 7f', [4, 5, 6, 7, 8], { rows: 1 })];
export const TRIP = 8, GAPS = [1, 3, 7, 16, 35], QUICK = 6000, VIEW = [4, 2.1, 1.15];
const today = (d = new Date()) => Math.round(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5), sum = a => (a || []).reduce((x, y) => x + y, 0), lvOf = (s, i) => s.lv[i] ??= { sup: 0, streak: 0, slip: 0, last: [] };
const shuffle = (a, r) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
export const fresh = () => ({ level: 0, open: 0, lv: {}, facts: {}, log: [], trips: 0 });
export function planTrip(s, day = today(), rnd = Math.random) {
  const due = shuffle(Object.keys(s.facts).filter(k => FACTS[k] && s.facts[k].box > 0 && s.facts[k].due <= day), rnd).slice(0, 2), score = k => { const x = s.facts[k]; return !x?.seen ? rnd() : 1 + (x.box ? 1 : 0) - Math.min(x.miss, 2) + rnd() * 1.5; };
  const pool = LEVELS[s.level].facts.map(f => f.key).filter(k => !due.includes(k)).map(k => [score(k), k]).sort((a, b) => a[0] - b[0]).map(x => x[1]); let q; for (let t = 0; t < 200; t++) { q = shuffle([...due, ...R(0, TRIP - due.length - 1).map(i => pool[i % pool.length])], rnd); if (q.every((k, i) => k !== q[i - 1] && (t > 120 || FACTS[k].ans !== FACTS[q[i - 1]]?.ans))) break; }
  return q.map(key => ({ key, review: due.includes(key) }));
}
export const supportFor = (s, item) => s.facts[item.key]?.miss > 1 ? 0 : item.review ? Math.max(1, lvOf(s, s.level).sup) : lvOf(s, s.level).sup;
export const tilesFor = (s, f) => { const t = LEVELS[s.level].tiles; return t.includes(f.ans) ? t : f.ans <= 5 ? [1, 2, 3, 4, 5] : [6, 7, 8, 9, 10]; };
/** Where they sit this time: the same pattern, moved along, turned round or both. */
export function seatsFor(f, rnd = Math.random) { const c = f.seats.map(s => s[1]), lo = Math.min(...c), hi = Math.max(...c), d = Math.floor(rnd() * (5 - hi + lo)) - lo, flip = rnd() < .5; return f.seats.map(([r, x]) => { const y = x + d; return r * 5 + (flip ? 4 - y : y); }); }
export function record(s, item, sup, ok, ms, given, day = today(), at = Date.now()) {
  const f = s.facts[item.key] ??= { box: 0, due: 0, lamp: 0, seen: 0, miss: 0, last: 0 }, l = lvOf(s, s.level), out = { lamp: false, hung: false }; f.seen++; f.last = day; f.miss = ok ? Math.max(0, f.miss - 1) : f.miss + 1;
  if (sup) { if (ok) f.ms = Math.round(f.ms ? f.ms * .6 + ms * .4 : ms); if (ok && !f.box) { f.box = 1; f.due = day + 1; out.hung = !f.lamp; } else if (ok && day >= f.due) { f.box = Math.min(GAPS.length, f.box + 1); f.due = day + GAPS[f.box - 1]; if (!f.lamp) { f.lamp = day; out.lamp = true; } } else if (!ok && f.box) { f.box = 1; f.due = day + 1; } }
  if (!item.review) { if (ok) { l.slip = 0; if (++l.streak >= 3 && l.sup < 2) { l.sup++; l.streak = 0; } } else { l.streak = 0; if (++l.slip >= 2 && l.sup) { l.sup--; l.slip = 0; } } } if (sup) { l.last.push(ok ? 1 : 0); if (l.last.length > TRIP) l.last.shift(); }
  s.log.push([at, item.key, sup, ok ? 1 : 0, Math.round(ms), given]); if (s.log.length > 1200) s.log.splice(0, 200); return out;
}
/** Seven of her last eight quick looks right opens the next crossing. */
export function finishTrip(s, friends) { s.trips++; const l = lvOf(s, s.level); if (sum(l.last) < TRIP - 1 || l.done) return { passed: false }; const n = friends().length; l.done = 1; if (s.level < LEVELS.length - 1) { s.open = Math.max(s.open, s.level + 1); s.level++; } return { passed: true, friend: friends()[n] || null }; }
export const progress = (s, i) => { const l = s.lv[i]; return !l ? 0 : l.done ? 1 : Math.min(.95, l.sup * .1 + sum(l.last) * .09); };
export const status = (s, k) => { const f = s.facts[k]; return !f?.seen ? 'new' : f.miss ? 'shaky' : !f.box ? 'learning' : f.ms > QUICK ? 'slow' : f.lamp ? 'known' : 'today'; };
const W = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'], Cap = t => t[0].toUpperCase() + t.slice(1);
/** What is said when the blind goes up again: the parts she could have seen. */
export const why = f => f.parts[1] && f.ans > 2 ? [`w${f.parts[0]}.${f.parts[1]}`, `${Cap(W[f.parts[0]])} and ${W[f.parts[1]]} make ${W[f.ans]}.`] : [`saw${f.ans}`, f.ans === 1 ? 'There was one.' : `There were ${W[f.ans]} of them.`];
export const LINES = Object.fromEntries([...Object.values(FACTS).map(why), ...R(1, 10).map(n => [`saw${n}`, n === 1 ? 'There was one.' : `There were ${W[n]} of them.`]), ['ready', 'Get ready to look!'], ['howsee', 'How many did you see?'], ['nocount', 'The blind goes up, and then it comes down. No need to count. Just look!'], ['peek', 'Here is another look.']]);
export function advice(s) {
  const out = [], bad = s.log.filter(l => !l[3] && FACTS[l[1]]), shaky = [...new Set(Object.keys(s.facts).filter(k => FACTS[k] && s.facts[k].miss > 0).map(k => FACTS[k].ans))].sort((a, b) => a - b), near = bad.filter(l => Math.abs(l[5] - FACTS[l[1]].ans) === 1).length;
  if (shaky.length) out.push(['Shaky', `${shaky.map(n => Cap(W[n])).join(', ')}. Hide that many raisins under a cup, lift it for two seconds, and ask how many. Then ask “how did you see it?”`]); if (bad.length > 4 && near / bad.length > .7) out.push(['Usually only one out', 'She is getting a good feel for it. Dice and dominoes are the best practice.']);
  if (!out.length) out.push(['Nothing worrying', s.log.length < 16 ? 'Play a couple of trips and this page will start to say what to work on.' : 'Nothing is shaky at the moment. One short trip a day is plenty.']); return out;
}
