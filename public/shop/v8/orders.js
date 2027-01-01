// What the customers ask for, and what the shop remembers about the child behind the counter.
// Everything a customer says is written here, so the voice can be recorded from the same list the game plays.
//
// Seven skills, each with its own difficulty that goes up after two right first time and down after two misses:
//   count   the right number of one thing        look    colour and size        riddle  clues and odd ones out
//   pair    two things in one order               more    more, less, the same   where   between and next to
//   memory  three things, or things in order
import * as Till from './till.js';
import { both, LINES as DECO } from './goods.js';
const T = (one, many, d) => ({ one, many, ...d });
export const ITEMS = {
  apple_red: T('red apple', 'red apples', { food: 1, fruit: 1, col: 'red' }), apple_green: T('green apple', 'green apples', { food: 1, fruit: 1, col: 'green' }),
  lemon: T('lemon', 'lemons', { food: 1, fruit: 1, col: 'yellow' }), banana: T('banana', 'bananas', { food: 1, fruit: 1, col: 'yellow' }), egg: T('egg', 'eggs', { food: 1 }), carrot: T('carrot', 'carrots', { food: 1, col: 'orange' }),
  ball: T('ball', 'balls', { toy: 1 }), duck: T('rubber duck', 'rubber ducks', { toy: 1, col: 'yellow' }), hat: T('hat', 'hats', {}),
  ball_s: T('little ball', 'little balls', { toy: 1, twin: 'ball' }), cake: T('cake', 'cakes', { food: 1 }), shell: T('shell', 'shells', {}), duck_s: T('little rubber duck', 'little rubber ducks', { toy: 1, col: 'yellow', twin: 'duck' }), croissant: T('croissant', 'croissants', { food: 1 }), bucket: T('bucket', 'buckets', {}),
};
export const START = 9, STOCK = Object.keys(ITEMS), stock = s => s.mode === 'till' ? STOCK : STOCK.slice(0, Math.min(STOCK.length, START + s.visits));
export const FRIENDS = ['rabbit', 'bear', 'cat', 'penguin', 'fox', 'panda', 'duck', 'koala'], friends = s => s.mode === 'till' ? Till.friends(s) : FRIENDS.slice(0, Math.min(8, 4 + Math.max(0, s.visits - (STOCK.length - START))));
const W = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'], cap = t => t[0].toUpperCase() + t.slice(1);
const np = (n, k) => n > 1 ? `${W[n]} ${ITEMS[k].many}` : `${/^[aeiou]/.test(ITEMS[k].one) ? 'an' : 'a'} ${ITEMS[k].one}`, list = a => a.length < 3 ? a.join(' and ') : `${a.slice(0, -1).join(', ')} and ${a.at(-1)}`;
let seed = 7; const R = () => (seed = (seed * 16807) % 2147483647) / 2147483647, from = a => a[R() * a.length | 0];
const ways = [t => `Please may I have ${t}?`, t => `I would like ${t}, please.`, t => `Could I have ${t}, please?`, t => `${cap(t)}, please.`]; let w = 0; const ask = t => ways[w++ % 4](t);
const B = []; export const BANK = B; const add = o => { if (!B.some(x => x.id === o.id)) B.push(o); };
const PLAIN = STOCK.filter(k => !ITEMS[k].twin), wants = m => Object.entries(m).map(([k, n]) => np(n, k)), key = m => Object.entries(m).map(([k, n]) => k + n).join('.');
// one thing, counted
for (const [lv, ns] of [[0, [1, 2, 3]], [1, [4, 5, 6]]]) for (const k of PLAIN) for (const n of ns) if (!(k === 'cake' || k === 'bucket' || k === 'hat') || n < 5) add({ id: `count.${k}${n}`, skill: 'count', lv, want: { [k]: n }, say: ask(np(n, k)) });
for (const k of ['egg', 'lemon', 'apple_red', 'apple_green', 'carrot']) for (const n of [7, 8, 9, 10]) add({ id: `count.${k}${n}`, skill: 'count', lv: 2, want: { [k]: n }, say: ask(np(n, k)) });
// two things
const two = (lv, tries, ns, most) => { for (let i = 0; i < tries; i++) { const a = from(PLAIN), b = from(PLAIN), m = from(ns), n = from(ns); if (a === b || m + n > most || (ITEMS[a].twin || a).slice(0, 5) === b.slice(0, 5)) continue; const q = { [a]: m, [b]: n }; add({ id: 'pair.' + key(q), skill: 'pair', lv, want: q, say: ask(list(wants(q))) }); } };
two(0, 26, [1], 2); two(1, 34, [1, 2, 2, 3], 5); two(2, 40, [2, 3, 4, 5], 7);
// colour and size: the other colour or size is always there to catch a hurried ear
const twin = { apple_red: 'apple_green', apple_green: 'apple_red', ball: 'ball_s', ball_s: 'ball', duck: 'duck_s', duck_s: 'duck' }, big = { ball: 'big ball', duck: 'big rubber duck' };
const nq = (n, k) => { const o = big[k] || ITEMS[k].one; return n > 1 ? `${W[n]} ${o}s` : `a ${o}`; };
for (const k in twin) for (const n of [1, 2, 3]) add({ id: `look.${k}${n}`, skill: 'look', lv: 0, want: { [k]: n }, near: [twin[k]], say: ask(nq(n, k)) });
for (const [a, m, b, n] of [['apple_red', 1, 'apple_green', 2], ['apple_red', 2, 'apple_green', 1], ['apple_red', 3, 'apple_green', 2], ['ball', 1, 'ball_s', 1], ['ball', 1, 'ball_s', 3], ['ball', 2, 'ball_s', 1], ['duck', 1, 'duck_s', 2], ['duck', 2, 'duck_s', 2], ['duck_s', 3, 'duck', 1]]) add({ id: `look.${a}${m}.${b}${n}`, skill: 'look', lv: 1, want: { [a]: m, [b]: n }, near: [], say: ask(`${nq(m, a)} and ${nq(n, b)}`) });
// here more than one basket can be right: `rule` checks it, `want` is one good answer to show
const total = b => Object.values(b).reduce((x, y) => x + y, 0), all = (b, f) => Object.keys(b).every(k => f(ITEMS[k], k)), sel = (b, f) => Object.entries(b).filter(([k]) => f(ITEMS[k], k)).reduce((x, [, n]) => x + n, 0);
add({ id: 'look.yellow2', skill: 'look', lv: 2, want: { lemon: 1, banana: 1 }, rule: b => total(b) === 2 && all(b, i => i.col === 'yellow'), say: 'I would like two yellow things, please.' });
add({ id: 'look.mix3', skill: 'look', lv: 2, want: { apple_red: 1, apple_green: 2 }, rule: b => total(b) === 3 && !!b.apple_red && !!b.apple_green && all(b, (i, k) => /apple/.test(k)), say: 'I would like three apples, please. Some red, and some green.' });
add({ id: 'look.mix4', skill: 'look', lv: 2, want: { apple_red: 2, apple_green: 2 }, rule: b => total(b) === 4 && !!b.apple_red && !!b.apple_green && all(b, (i, k) => /apple/.test(k)), say: 'Could I have four apples, please? Some red, and some green.' });
add({ id: 'look.notred', skill: 'look', lv: 2, want: { apple_green: 1 }, near: ['apple_red'], say: 'I would like an apple, please, but not a red one.' });
add({ id: 'look.notgreen2', skill: 'look', lv: 2, want: { apple_red: 2 }, near: ['apple_green'], say: 'I would like two apples, please, but not green ones.' });
add({ id: 'look.notbig', skill: 'look', lv: 2, want: { ball_s: 1 }, near: ['ball'], say: 'I would like a ball, please, but not a big one.' });
add({ id: 'look.toys2', skill: 'look', lv: 2, want: { ball: 1, duck: 1 }, rule: b => total(b) === 2 && all(b, i => i.toy), say: 'Please may I have two toys?' });
add({ id: 'look.fruit3', skill: 'look', lv: 2, want: { apple_red: 1, lemon: 1, banana: 1 }, rule: b => total(b) === 3 && Object.keys(b).length === 3 && all(b, i => i.fruit), say: 'I would like three different fruits, please.' });
add({ id: 'look.redyellow', skill: 'look', lv: 2, want: { apple_red: 1, banana: 1 }, rule: b => total(b) === 2 && sel(b, i => i.col === 'red') === 1 && sel(b, i => i.col === 'yellow') === 1, say: 'I would like one red thing and one yellow thing, please.' });
// clues. `also` lists other things that would fit, which are kept off the counter
const clue = (lv, id, ans, say, why, also = '') => add({ id: 'riddle.' + id, skill: 'riddle', lv, one: [ans], also: also.split(' ').filter(Boolean), say, why });
clue(0, 'wear', 'hat', 'I would like something I can wear, please.', 'You wear a hat on your head.'); clue(0, 'bath', 'duck', 'I would like a toy for my bath, please.', 'A rubber duck floats in the bath.', 'ball ball_s duck_s bucket');
clue(0, 'bounce', 'ball', 'I would like something that bounces, please.', 'A ball bounces.', 'ball_s'); clue(0, 'long', 'banana', 'I would like a long yellow fruit, please.', 'A banana is long and yellow.'); clue(0, 'orange', 'carrot', 'I would like something orange and crunchy, please.', 'A carrot is orange and crunchy.');
clue(0, 'candles', 'cake', 'It is my birthday! What can I put my candles on?', 'We put candles on a birthday cake.'); clue(0, 'water', 'bucket', 'I would like something to carry water in, please.', 'A bucket holds water.', 'shell'); clue(0, 'redfruit', 'apple_red', 'I would like a red fruit, please.', 'A red apple is a red fruit.');
clue(1, 'sour', 'lemon', 'It is yellow, and it tastes very sour. What is it?', 'A lemon is yellow and sour.'); clue(1, 'peel', 'banana', 'You peel it before you eat it, and monkeys love it. What is it?', 'We peel a banana before we eat it.', 'lemon egg'); clue(1, 'hen', 'egg', 'It was laid by a hen. What is it?', 'A hen lays eggs.');
clue(1, 'ground', 'carrot', 'It grows under the ground, and rabbits love it. What is it?', 'A carrot grows under the ground.'); clue(1, 'crack', 'egg', 'Be careful! If you drop it, it will crack. What is it?', 'An egg cracks if you drop it.', 'shell'); clue(1, 'tree', 'apple_green', 'It grows on a tree, and it is green. What is it?', 'A green apple grows on a tree.');
clue(1, 'moon', 'croissant', 'The baker made it, and it is curved like the moon. What is it?', 'A croissant is curved like the moon.', 'banana'); clue(1, 'sea', 'shell', 'I found it on the beach. Hold it to your ear, and you can hear the sea. What is it?', 'You can hear the sea in a shell.'); clue(1, 'sun', 'hat', 'It keeps the sun off my face. What is it?', 'A hat keeps the sun off your face.'); clue(1, 'sand', 'bucket', 'It has a handle, and I fill it with sand. What is it?', 'You can fill a bucket with sand.');
clue(2, 'fruitnot', 'apple_green', 'It is a fruit, but it is not red, and it is not yellow. What is it?', 'A green apple is a fruit. It is not red or yellow.'); clue(2, 'toynot', 'duck', 'It is a toy, but it does not bounce. What is it?', 'A rubber duck is a toy, and it does not bounce.', 'duck_s'); clue(2, 'yellownot', 'duck', 'It is yellow, but you cannot eat it. What is it?', 'A rubber duck is yellow, and you cannot eat it.', 'duck_s');
clue(2, 'roundnot', 'ball', 'It is round like an orange, but you cannot eat it. What is it?', 'A ball is round, and you cannot eat it.', 'ball_s'); clue(2, 'twocol', 'ball', 'It is red and white, and you can throw it. What is it?', 'The ball is red and white, and you can throw it.', 'ball_s cake');
const odd = (lv, id, pool, ans, say, why) => add({ id: 'riddle.' + id, skill: 'riddle', lv, one: ans.split(' '), pool: pool.split(' '), say, why });
odd(1, 'notfood', 'apple_red lemon banana egg carrot croissant cake', 'ball duck hat shell bucket', 'One of these is not food. Which one?', 'All the others are food.'); odd(1, 'food', 'ball duck hat shell bucket', 'egg carrot cake croissant', 'Only one of these is food. Which one?', 'You can eat that one. You cannot eat the others.');
odd(2, 'notfruit', 'apple_red apple_green lemon banana', 'egg carrot croissant', 'One of these is not a fruit. Which one?', 'All the others are fruit.'); odd(2, 'notyellow', 'lemon banana duck', 'carrot apple_red apple_green', 'One of these is not yellow. Which one?', 'All the others are yellow.'); odd(2, 'nottoy', 'ball duck ball_s duck_s', 'egg hat lemon', 'One of these is not a toy. Which one?', 'All the others are toys.');
// more, less and the same: the numbers are fresh each time
for (const k of ['egg', 'lemon', 'apple_red', 'apple_green']) { const { one, many } = ITEMS[k]; add({ id: `more.most.${k}`, skill: 'more', lv: 0, cmp: 1, k, say: `Look at both of these. Which one has more ${many}?` }); add({ id: `more.least.${k}`, skill: 'more', lv: 0, cmp: -1, k, say: `Look at both of these. Which one has less ${many}?`.replace('less', 'fewer') });
  add({ id: `more.same.${k}`, skill: 'more', lv: 1, than: 0, k, say: `My friend has these ${many}. I would like the same number, please.` }); add({ id: `more.plus.${k}`, skill: 'more', lv: 1, than: 1, k, say: `My friend has these ${many}. I would like one more than that, please.` });
  add({ id: `more.minus.${k}`, skill: 'more', lv: 2, than: -1, k, say: `My friend has these ${many}. I would like one less than that, please.` }); add({ id: `more.two.${k}`, skill: 'more', lv: 2, than: 2, k, say: `My friend has these ${many}. I would like two more than that, please.` }); }
// where: `row` fixes the order of the crates
for (let i = 0; i < 60 && B.filter(b => b.skill === 'where' && !b.lv).length < 12; i++) { const [a, x, b] = [from(PLAIN), from(PLAIN), from(PLAIN)]; if (new Set([a, x, b]).size === 3) add({ id: `where.in.${a}.${x}.${b}`, skill: 'where', lv: 0, one: [x], row: [a, x, b], say: `What is in between the ${ITEMS[a].many} and the ${ITEMS[b].many}? I would like one of those, please.` }); }
for (let i = 0; i < 60 && B.filter(b => b.skill === 'where' && b.lv).length < 12; i++) { const [a, x, b] = [from(PLAIN), from(PLAIN), from(PLAIN)]; if (new Set([a, x, b]).size === 3) add({ id: `where.by.${a}.${b}.${x}`, skill: 'where', lv: 1, one: [x], row: [a, b, x], say: `I would like something from next to the ${ITEMS[b].many}, please, but not the ${ITEMS[a].many}.` }); }
// memory
const three = (lv, tries, f) => { for (let i = 0; i < tries; i++) { const q = [from(PLAIN), from(PLAIN), from(PLAIN)]; if (new Set(q.map(k => k.slice(0, 5))).size === 3) f(q, lv); } };
three(0, 20, (q, lv) => { const m = Object.fromEntries(q.map(k => [k, 1])); add({ id: 'memory.' + q.join('.'), skill: 'memory', lv, want: m, say: ask(list(wants(m))) }); });
three(1, 20, (q, lv) => add({ id: 'memory.first.' + q.join('.'), skill: 'memory', lv, want: Object.fromEntries(q.map(k => [k, 1])), order: q, say: `First ${np(1, q[0])}, then ${np(1, q[1])}, and last of all ${np(1, q[2])}, please.` }));
three(2, 22, (q, lv) => { const m = Object.fromEntries(q.map(k => [k, from([1, 2, 2, 3])])); if (total(m) > 4 && total(m) < 8) add({ id: 'memory.' + key(m), skill: 'memory', lv, want: m, say: ask(list(wants(m))) }); });
export const byId = Object.fromEntries(B.map(b => [b.id, b]));

// everything else that is said
export const LINES = { count: 'Let’s count them.', again: 'Have another look.', nearly: 'Nearly! Listen again.', most: 'That is too many. Tap one to put it back.', few: 'I need some more, please.', extra: 'I did not ask for that. Tap it to put it back.', missing: 'I still need something else, please.', inorder: 'You found them all! Now try them in the right order.', bell: 'Ring the bell when it is ready.', glow: 'It is this one.', pic: 'Here is a picture to help.',
  ta0: 'Thank you!', ta1: 'Lovely, thank you!', ta2: 'Just what I wanted!', ta3: 'Perfect. Thank you!', ta4: 'You are a good listener. Thank you!', hello: 'Welcome to the harbour shop!', end: 'The shop is closed for today. Well done, shopkeeper!', friend: 'A new customer has found your shop!', lamp: 'You remembered! A harbour light comes on.' };
for (let n = 1; n <= 10; n++) { LINES['n' + n] = cap(W[n]) + '.'; LINES['made' + n] = n > 1 ? `There are ${W[n]} in there.` : 'There is one in there.'; LINES['want' + n] = n > 1 ? `I wanted ${W[n]} of them.` : 'I wanted just one of them.'; LINES['friend' + n] = `My friend has ${W[n]}.`; }
for (const k of STOCK) LINES['is.' + k] = `That is ${big[k] ? 'a ' + big[k] : np(1, k)}.`; for (const k of STOCK.slice(START)) LINES['new.' + k] = `Hooray! We have ${ITEMS[k].many} in the shop now.`;
for (let a = 1; a < 8; a++) for (let b = a + 1; b < 9; b++) if (b - a < 4) { LINES[`gt${b}.${a}`] = `${cap(W[b])} is more than ${W[a]}.`; LINES[`lt${a}.${b}`] = `${cap(W[a])} is fewer than ${W[b]}.`; }
for (const b of B) { LINES[b.id] = b.say; if (b.why) LINES[b.id + '.why'] = b.why; }

Object.assign(LINES, Till.LINES, DECO);
// ---------- the child's record ----------
export const SKILLS = { count: ['Counting out', ['1 to 3', '4 to 6', '7 to 10']], look: ['Colour and size', ['one kind', 'two kinds together', '“but not”, “some of each”']], riddle: ['Clues and odd ones out', ['simple clues', 'riddles', 'clues with “not”']], pair: ['Two things at once', ['one of each', 'up to 3 of each', 'up to 5 of each']], more: ['More, less, the same', ['which has more', 'the same, one more', 'one less, two more']], where: ['Between and next to', ['in between', 'next to, but not']], memory: ['Remembering three things', ['three things', 'in the right order', 'three things with numbers']] };
export const VISIT = 6; const from0 = { count: 0, look: 0, riddle: 0, pair: 0, more: 1, where: 2, memory: 2 }, FIRST = ['count', 'look', 'riddle', 'pair', 'count', 'riddle'];
const today = (d = new Date()) => Math.round(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5), sk = (s, k) => s.skills[k] ??= { lv: 0, up: 0, down: 0, seen: 0, last: [] };
export const fresh = (name, mode) => mode === 'till' ? Till.fresh(name) : ({ v: 1, name, mode: 'shop', visits: 0, skills: {}, items: {}, lamps: {}, log: [], own: ['crown'], out: ['crown'], dress: {} });
const shuffle = (a, r = Math.random) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
const uses = o => [...Object.keys(o.want || {}), ...(o.near || []), ...(o.row || []), ...(o.k ? [o.k] : [])], fits = (o, st) => uses(o).every(k => st.includes(k)) && (!o.one || o.one.some(k => st.includes(k))) && (!o.pool || o.pool.filter(k => st.includes(k)).length > 2);
/** Six customers: mostly what is newest or shakiest, never the same skill twice running. `only` keeps to one skill. */
export function planVisit(s, only, day = today(), rnd = Math.random) {
  const st = stock(s), open = Object.keys(SKILLS).filter(k => s.visits >= from0[k]); let q;
  if (only) q = Array(VISIT).fill(only); else if (!s.visits) q = FIRST; else {
    const score = k => { const x = sk(s, k), r = x.last.slice(-4), ok = r.length ? r.reduce((a, b) => a + b, 0) / r.length : 0; return (x.seen ? 0 : 3) + (1 - ok) * 1.5 + (2 - x.lv) * .5 + rnd() * 1.4; }, rank = open.map(k => [score(k), k]).sort((a, b) => b[0] - a[0]).map(x => x[1]);
    q = rank.slice(0, VISIT); while (q.length < VISIT) q.push(rank[q.length % rank.length]); for (let t = 0; t < 40; t++) { q = shuffle(q, rnd); if (q.every((k, i) => k !== q[i - 1]) && sk(s, q[0]).seen) break; } }
  const got = new Set(); return q.map(k => { const x = sk(s, k), pool = lv => B.filter(b => b.skill === k && b.lv === lv && !got.has(b.id) && fits(b, st)); let lv = x.lv, p = pool(lv); while (!p.length && lv > 0) p = pool(--lv); if (!p.length) p = B.filter(b => b.skill === k && fits(b, st));
    const o = p.map(b => { const h = s.items[b.id]; return [!h ? 1 + rnd() : h[1] ? (h[2] < day ? rnd() * .9 : 1.5 + rnd()) : 2 + Math.max(0, 9 - (day - h[2])) / 5 + rnd(), b]; }).sort((a, b) => a[0] - b[0])[0][1]; got.add(o.id); return o.id; });
}
/** `ok`: right first time, however long she took. Items keep [times met, missed last time, day]. */
export function record(s, id, ok, ms, given, day = today(), at = Date.now()) {
  const o = byId[id], x = sk(s, o.skill), out = { lamp: false, up: false }, name = o.skill + o.lv, L = s.lamps[name]; s.items[id] = [(s.items[id]?.[0] || 0) + 1, ok ? 0 : 1, day]; x.seen++; x.last.push(ok ? 1 : 0); if (x.last.length > 8) x.last.shift();
  if (ok && !L) s.lamps[name] = [day, 0]; else if (ok && !L[1] && day > L[0]) { L[1] = day; out.lamp = true; }
  if (o.lv === x.lv) { if (ok) { x.down = 0; if (++x.up >= 2 && x.lv < SKILLS[o.skill][1].length - 1) { x.lv++; x.up = 0; out.up = true; } } else { x.up = 0; if (++x.down >= 2 && x.lv) { x.lv--; x.down = 0; } } } else if (!ok) x.up = 0;
  s.log.push([at, id, ok ? 1 : 0, Math.round(ms), given]); if (s.log.length > 3000) s.log.splice(0, 500); return out;
}
export function finish(s) { const a = stock(s).length, f = friends(s).length; s.visits++; const b = stock(s), g = friends(s); return { item: b.length > a ? b.at(-1) : null, friend: g.length > f ? g.at(-1) : null }; }
export const lamps = s => s.mode === 'till' ? Till.lamps(s) : Object.values(s.lamps).filter(l => l[1]).length;
export function merge(a, b) { if (a.mode === 'till') return Till.merge(a, b); const n = x => x.log.length + x.visits * 10, first = n(a) !== n(b) ? n(a) > n(b) : JSON.stringify(a.skills) >= JSON.stringify(b.skills), [hi, lo] = first ? [a, b] : [b, a], m = structuredClone(hi), seen = new Set(m.log.map(l => l[0] + l[1])); for (const l of lo.log) if (!seen.has(l[0] + l[1])) m.log.push(l); m.log.sort((x, y) => x[0] - y[0]); for (const [k, v] of Object.entries(lo.items)) if (!m.items[k] || v[2] > m.items[k][2]) m.items[k] = v; for (const [k, v] of Object.entries(lo.lamps)) if (!m.lamps[k] || (v[1] && !m.lamps[k][1])) m.lamps[k] = v; for (const [k, v] of Object.entries(lo.skills)) m.skills[k] ??= v; m.visits = Math.max(a.visits, b.visits); return Object.assign(m, both(m, m === hi ? lo : first ? b : a)); }
const HELP = { count: 'Ask her to fetch things at home: “three spoons, please”. Let her say when she has finished.', look: 'Give orders with a trap in them: “the little spoon, not the big one”.', riddle: 'Play “I’m thinking of something…” in the car, and swap who asks. Ask her why the odd one is odd.', pair: 'Ask for two things from upstairs at once.', more: 'Put out two small piles of raisins. Which has more? Can you make them the same?', where: 'Use “between”, “next to”, “behind” when you ask for things. Then let her hide a toy and tell you where.', memory: 'Play “I went to the shop and I bought…”. Three things is plenty.' };
export function advice(s) { const out = []; for (const [k, x] of Object.entries(s.skills)) { const r = x.last.slice(-4), miss = r.filter(v => !v).length; if (r.length > 1 && miss >= r.length / 2) out.push([SKILLS[k][0], HELP[k]]); } if (!out.length) out.push(['Nothing worrying', s.log.length < 12 ? 'After a couple of visits this page will say what to work on.' : 'Nothing is shaky at the moment. One or two short visits a day is plenty.']); return out; }
/** The crates on the counter for an order, in the order they stand. */
export function crates(o, st, rnd = Math.random) {
  if (o.cmp) return []; const has = new Set(), put = k => { if (st.includes(k)) has.add(k); };
  if (o.pool) { const a = shuffle(o.one.filter(k => st.includes(k)), rnd)[0]; return { list: shuffle([a, ...shuffle(o.pool.filter(k => st.includes(k)), rnd).slice(0, 3)], rnd), one: a }; }
  uses(o).forEach(put); o.one?.forEach(put); const fixed = o.row, named = new Set(has), bad = new Set(o.also || []); if (o.rule) { if (/yellow/.test(o.id)) ['banana', 'lemon', 'apple_red', 'egg'].forEach(put); if (/toys/.test(o.id)) ['egg', 'lemon'].forEach(put); }
  const N = o.k ? 4 : o.row ? 5 : o.lv === 0 && o.skill !== 'memory' ? 4 : 6; for (const k of shuffle(st, rnd)) { if (has.size >= N) break; const tw = ITEMS[k].twin || Object.keys(ITEMS).find(j => ITEMS[j].twin === k); if (has.has(k) || bad.has(k) || (tw && has.has(tw)) || (ITEMS[k].twin && !o.near)) continue; has.add(k); }
  if (fixed) { const r = rnd() < .5 ? fixed : [...fixed].reverse(); return { list: [...r, ...shuffle([...has].filter(k => !fixed.includes(k)), rnd)], one: o.one[0] }; } return { list: shuffle([...has], rnd), one: o.one?.[0] };
}
