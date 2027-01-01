import { makeWorld } from './world.js';
import * as L from './learn.js';
import * as M from './more.js';
import * as K from './look.js';
import * as S from './sound.js';
import * as C from './saves.js';
import { offer, win } from './gift.js';
import { keyboard } from './keys.js';
const $ = id => document.getElementById(id), Q = new URLSearchParams(location.search), rnd = (a, b) => a + Math.random() * (b - a), pick = a => a[Math.random() * a.length | 0];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, FAST = +Q.get('fast') || 1;

// ---------- saving: one record for each child, on this device and with the artifact ----------
let all = { who: null, kids: {}, mute: false }, canSave = true;
try { all = { ...all, ...C.read() }; } catch { canSave = false; }
const keep = () => { try { C.write(all); } catch { canSave = false; } }, store = () => { keep(); C.push(); };
const newer = () => { if (!trip) C.adopt?.(all); keep(); if (!W || trip) return; const at = document.body.dataset.at; if (at === 'title') home(); else if (at === 'who' && !$('newN').value) who(); };
const kid = () => all.kids[all.who];
// each captain has a game of their own: making ten (learn.js), or one more and one less (more.js)
const little = () => kid()?.mode === 'more', looking = () => little() && kid().play === 'look', G = () => looking() ? K : little() ? M : L, GAMES = { ten: 'Make ten', more: 'First numbers' };
const rec = () => looking() ? kid().look ??= K.fresh() : kid(); // a little captain has two games, each with its own progress
self.claude?.hot?.snapshot?.(() => ({ all }));

// ---------- time and movement ----------
let W, V3, clock = 0, tweens = [], trip = null, busy = 0; class Stop extends Error {}
const ease = t => t * t * (3 - 2 * t), back = t => 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2;
const move = (d, f) => new Promise((ok, no) => tweens.push({ t: 0, d: d / FAST, f, ok, no, trip })), wait = s => move(s, () => {});
const step = dt => { const T = tweens; tweens = []; for (const a of T) { if (a.trip && a.trip !== trip) { a.no(new Stop()); continue; } a.t += dt; const k = Math.min(1, a.t / a.d); a.f(k); k < 1 ? tweens.push(a) : a.ok(); } };

// ---------- the stage ----------
let P = false, one = false, lay; // P: tall screen, ferries one above the other like two ten-frames
function layout() {
  const w = innerWidth, h = innerHeight, a = w / h; P = a < 1.02; const fov = P ? 47 : 46, tn = Math.tan(fov * Math.PI / 360), need = P ? 6.35 : one ? 8.3 : 12.35, e = (P ? 27 : 22.5) * Math.PI / 180, hz = P ? .10 : .155;
  const d = need / 2 / (Math.min(a, 1.75) * tn) + (P ? 1.1 : .6), cy = .5 + d * Math.sin(e), cz = d * Math.cos(e), p = Math.atan((1 - 2 * hz) * tn), lz = P ? -6.2 : -3.6, D = cz - lz, half = D * a * tn, D2 = (cz + 34) * a * tn, ly = cy + D * Math.tan(p) * .0 + D * ((hz - (P ? .012 : .035)) * 2 * tn);
  lay = { fov, cam: [0, cy, cz], look: [0, cy - Math.tan(p) * 10, cz - 10], boats: one ? [[0, 0, 0], [0, 0, -400]] : P ? [[0, 0, -2.72], [0, 0, 0]] : [[-3.02, 0, 0], [3.02, 0, 0]], lights: [half * (P ? .97 : .955), ly, lz], span: P ? 7.5 : 9.5, sunZ: P ? -.5 : .8,
    props: { luggage: P || one ? null : [-3.35, .635, 2.7, .12], buoy: P ? [-3.6, 0, -12] : one ? [-4.6, 0, -9.5] : [-6.6, 0, -9.5], ring: P ? null : [one ? -3.02 : 0, .58, 1.92] }, jettyX: P || one ? 3.02 : 0, isle: P ? [D2 * .52, .62] : [D2 * .70, .74], mist: P ? [{ z: -14, y: -1.5, s: 1.9, off: .2, run: .0012, wisp: 1, haze: .45, foot: [-.1, .7] }, { z: -4.3, y: -.75, s: 1.15, off: .55, run: .0022, haze: .22 }, { z: -1.4, y: -.5, s: 1.0, off: .1, run: -.003 }, { z: 1.25, y: -.55, s: 1.06, off: .62, run: .004 }, { z: 2.0, y: .2, s: .62, off: .35, run: -.006, wisp: 1, foot: [.62, .9] }, { z: 2.35, y: .15, s: .6, off: .8, run: .005, wisp: 1, foot: [.64, 1.05] }]
      : [{ z: -15, y: -2.0, s: 2.2, off: .2, run: .0012, wisp: 1, haze: .45, foot: [-.1, .8] }, { z: -1.9, y: -.8, s: 1.12, off: .55, run: .0022, haze: .18 }, { z: 1.3, y: -.5, s: .92, off: .1, run: -.0035 }, { z: 2.0, y: .15, s: .72, off: .35, run: .006, wisp: 1, foot: [.62, .9] }, { z: 2.3, y: .12, s: .66, off: .8, run: -.005, wisp: 1, foot: [.64, 1.05] }] };
  W.setLayout(lay, w, h, Math.min(devicePixelRatio || 1, 2) * quality); W.boats[1].g.visible = !one; requeue();
}
const refit = () => { if (one !== little()) { one = little(); document.body.classList.toggle('one', one); layout(); } };
const jy = .635, spot = (i, n) => { if (one) return new V3((P ? 1.6 : 2.05) + (i % 5) * .86 - (n > 2 ? 2.6 : 0), jy, 2.45 + (i / 5 | 0) * .86); if (P) { const r = i / 5 | 0, c = Math.min(5, n - r * 5); return new V3((i % 5 - (c - 1) / 2 + (r && c % 2 ? .5 : 0)) * 1.02, jy, 2.35 + r * .92); } const r = i / 5 | 0, c = Math.min(5, n); return new V3(2.35 + (i % 5 - (c - 1) / 2 + r / 2) * .86, jy, 2.32 + r * .86); };
let queue = [], riders = [[], []];
const requeue = () => queue.forEach((p, i) => p.pos.copy(spot(i, queue.length)));
const folk = (kind, pos, boat) => { const p = { kind, pos: pos.clone(), boat, phase: rnd(0, 6), yaw: rnd(-.12, .12), size: rnd(.96, 1.04) }; W.folk.add(p); return p; };
const clear = () => { W.folk.clear(); queue = []; riders = [[], []]; W.boats.forEach(b => b.setCushions([])); labels.innerHTML = ''; tags.length = 0; };
const world = p => p.boat ? p.pos.clone().add(p.boat.g.position) : p.pos.clone();
async function hopTo(p, to, boat, d = .5, high = .85) { // one leap, landing with a little squash
  const a = world(p), y0 = p.yaw; p.boat = null; const aim = () => boat ? to.clone().add(boat.g.position) : to, dir = Math.atan2(aim().x - a.x, Math.max(.4, aim().z - a.z)); p.pos.copy(a);
  await move(d, k => { const b = aim(), q = ease(k); p.pos.lerpVectors(a, b, q); p.floor = k < .5 ? a.y : b.y; p.air = Math.sin(k * Math.PI); p.pos.y = a.y + (b.y - a.y) * q + high * 4 * k * (1 - k); p.squash = k < .12 ? k * 1.4 : -.12 * Math.sin(k * Math.PI); p.yaw = y0 + Math.sin(k * Math.PI) * dir * .5; p.lean = Math.sin(k * Math.PI * 2) * .12; });
  p.boat = boat || null; p.pos.copy(to); p.air = 0; p.floor = undefined; p.yaw = y0; p.lean = 0; if (boat) dip(boat, .035); move(.26, k => p.squash = .2 * Math.sin(k * Math.PI) * (1 - k)).catch(() => {});
}
const dip = (b, d) => { move(.7, k => b.dip = -d * Math.sin(k * Math.PI * 2.5) * (1 - k)).catch(() => {}); };
const jump = (p, h = .3, d = .42) => { const y = p.pos.y; return move(d, k => { p.pos.y = y + h * 4 * k * (1 - k); p.floor = p.boat ? undefined : y; p.air = Math.sin(k * Math.PI); p.squash = -.08 * Math.sin(k * Math.PI); }).then(() => { p.pos.y = y; p.air = 0; p.floor = undefined; p.squash = 0; }); };
async function sail(from, to, d) { // both ferries together
  const s = W.boats.map(() => from); await move(d, k => W.boats.forEach((b, i) => { const q = from > to || to === 0 ? 1 - (1 - k) ** 3 : k * k * k, x = s[i] + (to - s[i]) * q; b.speed = (x - b.dx) * 60 * .5; b.dx = x; })); W.boats.forEach(b => b.speed = 0);
}
const steam = (n = 3) => { W.boats.filter(b => b.g.visible).forEach(b => { for (let i = 0; i < n; i++) setTimeout(() => W.puff(new V3(b.g.position.x - 2.38, 1.6, b.g.position.z - .05), .8 + i * .12), i * 170); }); };

// ---------- numbers that float over things ----------
const labels = $('labels'), tags = [];
const tag = (txt, at, cls = '', dy = 1.12) => { const e = document.createElement('b'); e.textContent = txt; e.className = cls; labels.append(e); const t = { e, at, dy }; tags.push(t); put(t); return t; };
const put = t => { const v = typeof t.at === 'function' ? t.at() : world(t.at); v.y += t.dy; const [x, y] = W.screen(v); t.e.style.transform = `translate(${x}px,${y}px)`; };
const untag = () => { for (const t of tags.splice(0)) { t.e.classList.add('gone'); setTimeout(() => t.e.remove(), 260); } };
const overBoat = (n, txt) => tag(txt, () => W.boats[n].g.position.clone(), 'boat', P ? 2.0 : 2.3);

// ---------- the sign and the number tiles ----------
const sum = $('sum'), askEl = $('ask'), keys = $('keys'); let answer = null, sayAgain = [];
const SAY = { fill: 'How many more to fill the boat?', first: 'How many more to fill the first boat?', left: 'How many are left on the jetty?', second: 'How many for the second boat?', all: 'How many altogether?', come: 'How many are still to come?' };
const eq = (f, a) => { const x = a == null ? '<i>?</i>' : `<em>${a}</em>`; sum.innerHTML = f.kind === 'bond' ? `${f.a} + ${x} = 10` : `${f.a} ${f.kind === 'sub' ? '−' : '+'} ${f.b} = ${x}`; sum.setAttribute('aria-label', sum.textContent); };
const prompt = (t, ...voice) => { askEl.textContent = t; sayAgain = voice; talk(voice); };
let talkId = 0; async function talk(v) { const id = ++talkId; for (const k of v) { await S.say(k); if (id !== talkId) return; } }
function tiles(hi) { keys.innerHTML = ''; keys.classList.remove('few'); for (let i = hi ? 11 : 1; i <= (hi ? 20 : 10); i++) { const b = document.createElement('button'); b.textContent = i; b.dataset.n = i; keys.append(b); } }
const few = (list, dots) => { keys.innerHTML = ''; keys.classList.add('few'); for (const i of list) { const b = document.createElement('button'); b.dataset.n = i; b.setAttribute('aria-label', i); b.innerHTML = i + (dots ? `<span>${'<i></i>'.repeat(i)}</span>` : ''); keys.append(b); } };
keys.addEventListener('pointerdown', e => { const b = e.target.closest('button'); if (b && answer) press(b); }); keys.addEventListener('click', e => { const b = e.target.closest('button'); if (b && answer && e.detail === 0) press(b); });
keyboard(() => { const a = document.body.dataset.at; return a === 'play' ? (answer ? keys : null) : a === 'title' ? $('title') : null; });
const press = b => { const r = answer; answer = null; S.tap(); talkId++; S.hush(); b.classList.add('on'); keys.classList.add('wait'); r({ n: +b.dataset.n, b, ms: (clock - askedAt) * 1000 }); };
let askedAt = 0; const ask = hi => { if (hi !== null && ((keys.firstChild?.textContent === '11') !== hi || !keys.children.length || keys.classList.contains('few'))) tiles(hi); keys.classList.remove('wait'); keys.querySelectorAll('.on,.yes,.no').forEach(b => b.className = ''); document.body.classList.add('asking'); askedAt = clock; const T = trip; return new Promise((ok, no) => { answer = ok; trip.quit = () => { answer = null; no(new Stop()); }; }).then(r => { if (T !== trip) throw new Stop(); return r; }); };
const mark = (b, ok) => { b.className = ok ? 'yes' : 'no'; };

// ---------- one crossing ----------
const seatsOf = (n, k) => W.boats[n].seats[k], herdIn = async (list, d) => { for (const [i, p] of list.entries()) { hopTo(p, spot(i, list.length), null, d, .5).then(() => S.hop(0)).catch(() => {}); await wait(.07); } await wait(d); };
async function setScene(f, sup, A, B) {
  clear(); W.boats.forEach(b => b.dx = -17); W.mist.to = sup === 2 ? 1 : 0; if (sup === 2) W.mist.v = Math.max(W.mist.v, .5);
  const on = f.kind === 'sub' ? f.b : f.a; for (let i = 0; i < on; i++) riders[0].push(folk(A, seatsOf(0, i), W.boats[0]));
  if (f.kind === 'sub') { W.boats[0].setCushions([...Array(10).keys()]); W.boats[1].setCushions([...Array(f.a - 10).keys()]); }
  if (f.kind === 'add' || f.kind === 'teen') for (let i = 0; i < f.b; i++) queue.push(folk(B, spot(i, f.b)));
  if (sup === 2) for (const p of W.folk) p.hidden = true;
  else queue.forEach((p, i) => { const to = p.pos.clone(); p.pos.x += 9 + i * .25; move(.95 + i * .05, k => { p.pos.x = to.x + (9 + i * .25) * (1 - ease(k)); p.pos.y = jy + Math.abs(Math.sin(k * 15 + i)) * .16 * (1 - k * .9); p.yaw = -.7 * (1 - k); }).then(() => p.pos.copy(to)).catch(() => {}); });
  document.body.classList.add('sum'); await sail(-17, 0, calm ? .6 : 1.25);
}
const lift = () => { W.mist.to = 0; for (const p of W.folk) p.hidden = false; };
/** Newcomers run in along the jetty and take the booked seats. */
async function arrive(kind, n, boat, from, quick) { const L0 = []; for (let i = 0; i < n; i++) { const p = folk(kind, new V3(P ? 5 : 8.5, jy, 2.5)); riders[boat].push(p); L0.push((async () => { const x = seatsOf(boat, from + i).x + W.boats[boat].home.x; await move(quick ? .4 : .55, k => { p.pos.x = (P ? 5 : 8.5) + (x - (P ? 5 : 8.5)) * k; p.pos.y = jy + Math.abs(Math.sin(k * 11)) * .22; p.yaw = -.9 * (1 - k); }); await hopTo(p, seatsOf(boat, from + i), W.boats[boat], .5, 1.1); S.hop(i); })()); await wait(quick ? .12 : .2); } await Promise.all(L0); }
async function board(n, boat, from, quick) { const go = queue.splice(0, n), J = []; for (const [i, p] of go.entries()) { riders[boat].push(p); J.push(hopTo(p, seatsOf(boat, from + i), W.boats[boat], .56, 1.15).then(() => S.hop(i))); await wait(quick ? .11 : .24); } await Promise.all(J); if (queue.length) await Promise.all(queue.map((p, i) => hopTo(p, spot(i, queue.length), null, .34, .22))); }
async function act(f, st, B, quick) {
  if (st.ask === 'fill') { if (f.kind === 'bond') await arrive(B, st.ans, 0, f.a, quick); else await board(st.ans, 0, f.a, quick); await full(quick); }
  else if (st.ask === 'first') { await arrive(B, st.ans, 0, f.b, quick); await full(quick); }
  else if (st.ask === 'left') { await board(queue.length, 1, 0, quick); overBoat(1, st.ans); }
  else if (st.ask === 'second') { await arrive(B, st.ans, 1, 0, quick); overBoat(1, st.ans); }
  else if (st.ask === 'all' && queue.length) { await board(queue.length, 1, 0, quick); overBoat(0, 10); overBoat(1, f.b); }
}
async function full(quick) { overBoat(0, 10); S.horn(.42); steam(2); dip(W.boats[0], .04); riders[0].forEach((p, i) => setTimeout(() => jump(p, .13).catch(() => {}), i * 25)); await wait(quick ? .35 : .7); }
async function count(things, from = 1) { for (const [i, at] of things.entries()) { tag(from + i, at, 'n'); S.hop(i); S.say('n' + (from + i)); if (at.pos) jump(at, .16).catch(() => {}); await wait(.62); } await wait(.35); }
const emptySeats = (b, from, to) => Array.from({ length: to - from }, (_, i) => { const s = seatsOf(b, from + i); return () => s.clone().add(W.boats[b].g.position).add(new V3(0, -.75, 0)); });
async function showWhy(f, st, n, last) { // a wrong answer is acted out, so she can see what is wrong with it
  untag(); S.soft(); await wait(.25);
  if (st.ask === 'fill' && f.kind === 'add' && !last) { const have = f.a, go = queue.slice(0, Math.min(n, queue.length)), sit = go.slice(0, 10 - have), stand = go.slice(10 - have), J = []; for (const [i, p] of sit.entries()) { J.push(hopTo(p, seatsOf(0, have + i), W.boats[0], .5, 1).then(() => S.hop(i))); await wait(.12); } await Promise.all(J);
    if (n < st.ans) { talk(['short' + (st.ans - n)]); await count2(emptySeats(0, have + n, 10)); } else { talk(['over' + Math.min(9, n - st.ans)]); await Promise.all(stand.map((p, i) => wait(i * .08).then(() => jump(p, .3)).then(() => jump(p, .3)))); await wait(.9); }
    untag(); await Promise.all(sit.map((p, i) => wait(i * .05).then(() => hopTo(p, spot(i, queue.length), null, .5, .9)))); }
  else { S.say('count'); await wait(1.1); const nb = riders[1];
    if (st.ask === 'fill' || st.ask === 'first') await count(emptySeats(0, f.kind === 'sub' ? f.b : f.a, 10));
    else if (st.ask === 'left') await count(queue); else if (st.ask === 'second') await count(emptySeats(1, 0, st.ans));
    else if (st.ask === 'all') { if (queue.length) await board(queue.length, 1, 0, true); overBoat(0, 10); S.say('n10'); await wait(.8); await count(riders[1], 11); }
    else if (st.ask === 'come') await count([...riders[0].slice(f.b), ...nb]); }
}
const count2 = async t => { for (const at of t) { tag('', at, 'gap'); await wait(.16); } await wait(1.3); };
async function walk(f, B, score) { // the make-ten method, one small question at a time
  let ok = true, ms = 0, given = f.ans;
  for (const st of L.steps(f)) { if (st.ask !== 'all' && st.ask !== 'come') eq(f); prompt(SAY[st.ask], st.ask); sum.dataset.step = st.ask;
    for (let go = 0; go < 3; go++) { const r = await ask(st.ans > 10); if (!go) ms += r.ms; const right = r.n === st.ans; mark(r.b, right); if (right) { S.chime(); if (st.ask !== 'all' && st.ask !== 'come') untag(); await act(f, st, B); break; }
      if (ok) given = r.n; ok = false; await showWhy(f, st, r.n, go > 0); if (st.ask !== 'all' && st.ask !== 'come') untag(); prompt(go ? `It is ${st.ans}. Tap ${st.ans}.` : SAY[st.ask], ...(go ? ['n' + st.ans] : ['again', st.ask])); if (go === 1) keys.querySelector(`[data-n="${st.ans}"]`)?.classList.add('show'); } }
  return { ok, ms, n: given };
}
async function crossing(item, i) {
  const f = L.FACTS[item.key], sup = L.supportFor(kid(), item), fr = L.friends(kid()), A = pick(fr), B = pick(fr.filter(k => k !== A)); dots(i); eq(f); delete sum.dataset.step; askEl.textContent = ''; keys.innerHTML = ''; document.body.classList.remove('asking'); trip.sup = sup;
  await setScene(f, sup, A, B); let r;
  if (sup === 0) { askEl.textContent = f.kind === 'sub' ? `${f.a} seats are booked. ${f.b} are on board.` : `${f.a} on the boat, ${f.b} waiting.`; await Promise.race([S.say('q' + f.key), wait(3.2)]); await wait(.15); r = await walk(f, B); }
  else {
    const last = L.steps(f).at(-1); if (sup === 2) prompt('Misty! Work it out in your head.', ...(trip.mist ? [] : ['mist']), 'm' + f.key); else prompt(SAY[last.ask], 'q' + f.key, last.ask); let open = true, lifted = false; if (sup === 2) { trip.mist = true; // still thinking? the mist clears by itself, and it counts as a sum done with the boats in view
      wait(L.LIFT).then(() => { if (open) { lifted = true; lift(); prompt(`The mist is lifting. ${SAY[last.ask]}`, last.ask); } }).catch(() => {}); }
    const a = await ask(f.ans > 10); open = false; r = { lifted, ok: a.n === f.ans, ms: a.ms, n: a.n }; mark(a.b, r.ok); lift();
    if (r.ok) { S.chime(); eq(f, f.ans); askEl.textContent = 'Yes! Watch.'; await wait(sup === 2 ? .55 : .15); for (const st of L.steps(f)) await act(f, st, B, true); }
    else { S.soft(); askEl.textContent = 'Let’s work it out together.'; await wait(1); await walk(f, B); }
  }
  if (sup === 2 && (!r.ok || r.lifted)) for (const x of trip.plan) x.mist = false; // no more mist this trip
  const ch = L.record(kid(), item, r.lifted ? 1 : sup, r.ok, r.ms, r.n); store(); trip.res[i] = r.ok ? 2 : 1; trip.lamps += ch.lamp; trip.hung += ch.hung; dots(i);
  untag(); eq(f, f.ans); askEl.textContent = f.kind === 'bond' ? `${f.a} and ${f.ans} make 10.` : f.kind === 'sub' ? `${f.b} and ${f.ans} make ${f.a}, so ${f.a} − ${f.b} = ${f.ans}.` : f.kind === 'add' ? `Fill the ten: 10 and ${f.ans - 10} make ${f.ans}.` : `10 and ${f.b} make ${f.ans}.`; overBoat(0, 10); if (riders[1].length) overBoat(1, riders[1].length);
  document.body.classList.remove('asking'); await Promise.race([S.say('r' + f.key).then(() => wait(.25)), wait(3.4)]); await wait(.35);
  if (ch.lamp) { S.lamp(); showLamps(); S.say('lamp'); await wait(1.7); }
  untag(); S.horn(.8); steam(4); [...riders[0], ...riders[1]].forEach((p, k) => setTimeout(() => jump(p, .16).catch(() => {}), k * 40)); await wait(.3); await sail(0, 21, calm ? .7 : 1.5);
}
// ---------- one more, one less ----------
const words = (f, a) => { sum.innerHTML = `<span>One ${f.kind} than</span> ${f.a} <span>is</span> ${a == null ? '<i>?</i>' : `<em>${a}</em>`}`; sum.setAttribute('aria-label', sum.textContent); };
const countAll = async () => { for (const [i, p] of riders[0].entries()) { tag(i + 1, p, 'n', 1.5); S.hop(i); S.say('n' + (i + 1)); jump(p, .16).catch(() => {}); await wait(.72); } await wait(.3); };
async function hopOff() { const p = riders[0].pop(), to = new V3(P ? 1.6 : 2.05, jy, 2.45); await hopTo(p, to, null, .6, 1.2); S.hop(2); await jump(p, .25); (async () => { await move(1, k => { p.pos.x = to.x + 9 * k * k; p.pos.y = jy + Math.abs(Math.sin(k * 14)) * .16; p.yaw = .8 * Math.min(1, k * 4); }); W.folk.delete(p); })().catch(() => {}); }
const hopOn = async () => { const p = queue.pop(); riders[0].push(p); await hopTo(p, seatsOf(0, riders[0].length - 1), W.boats[0], .65, 1.25); S.hop(riders[0].length); await wait(.2); };
async function crossMore(item, i) {
  const f = M.FACTS[item.key], up = f.kind === 'more', sup = M.supportFor(kid(), item), fr = L.friends(kid()), A = pick(fr), B = pick(fr.filter(k => k !== A)); trip.sup = sup; dots(i); words(f); askEl.textContent = ''; keys.innerHTML = ''; document.body.classList.remove('asking');
  blindOff(); clear(); W.mist.to = 0; W.boats.forEach(b => b.dx = -17); for (let n = 0; n < f.a; n++) riders[0].push(folk(A, seatsOf(0, n), W.boats[0])); let done = false, r;
  const act = async () => { if (done) return; done = true; up ? await hopOn() : await hopOff(); }, come = async () => { // the newcomer trots in along the jetty
    const p = folk(B, new V3(9, jy, 2.45)), x = P ? 1.6 : 2.05; queue.push(p); await move(.9, k => { p.pos.x = x + (9 - x) * (1 - ease(k)); p.pos.y = jy + Math.abs(Math.sin(k * 15)) * .16 * (1 - k * .9); p.yaw = -.7 * (1 - k); }); p.yaw = 0; };
  const put = () => few(M.choices(f), kid().level < 3); document.body.classList.add('sum'); let open = true, helped = false;
  if (sup < 2) { await sail(-17, 0, calm ? .6 : 1.25); askEl.textContent = `${f.a} on the boat.`; if (sup === 0) { await S.say('on' + f.a); await wait(.2); await countAll(); untag(); } else { await Promise.race([S.say('on' + f.a), wait(3)]); await wait(.25); } }
  if (sup === 0) { if (up) await come(); talk([up ? 'hopon' : 'hopoff']); askEl.textContent = up ? 'One more hops on!' : 'One hops off!'; await act(); await wait(.7); put(); prompt('How many now?', 'now'); }
  else if (sup === 1) { if (up) await come(); else jump(riders[0].at(-1), .35, .5).then(() => jump(riders[0].at(-1), .35, .5)).catch(() => {}); put(); prompt(up ? 'One more is coming. How many will there be?' : 'One is getting off. How many will be left?', up ? 'will' : 'wont'); }
  else { put(); prompt(`What is one ${f.kind} than ${f.a}?`, (up ? 'hm' : 'hl') + f.a); wait(M.LIFT).then(async () => { if (!open) return; helped = true; prompt('Here comes the boat to help.', 'here', (up ? 'hm' : 'hl') + f.a); await sail(-17, 0, 1.3); if (open && up) await come(); }).catch(() => {}); }
  for (let go = 0; go < 3; go++) {
    const a = await ask(null), ok = a.n === f.ans; open = false; if (!go) r = { ok, ms: a.ms, n: a.n }; mark(a.b, ok);
    if (W.boats[0].dx < -.5) await sail(W.boats[0].dx, 0, calm ? .5 : 1);
    if (ok) { S.chime(); words(f, f.ans); if (up && !queue.length && !done) await come(); await act(); break; }
    // wrong: let it happen, then count together
    S.soft(); askEl.textContent = 'Let’s count them.'; await wait(.4); if (up && !queue.length && !done) await come(); await act(); await wait(.3); await S.say('count'); await countAll(); const no = keys.querySelector(`[data-n="${a.n}"]`); if (no) { no.disabled = true; }
    if (go) { prompt(`It is ${f.ans}. Tap ${f.ans}.`, 'is' + f.ans); keys.querySelector(`[data-n="${f.ans}"]`)?.classList.add('show'); } else prompt('How many now?', 'now');
  }
  if (sup === 2 && (!r.ok || helped)) for (const x of trip.plan) x.mist = false;
  const ch = M.record(kid(), item, helped ? 1 : sup, r.ok, r.ms, r.n); store(); trip.res[i] = r.ok ? 2 : 1; trip.lamps += ch.lamp; trip.hung += ch.hung; dots(i);
  untag(); words(f, f.ans); overBoat(0, f.ans); askEl.textContent = `One ${f.kind} than ${f.a} is ${f.ans}.`; document.body.classList.remove('asking'); await wait(.2); await Promise.race([S.say((up ? 'rm' : 'rl') + f.a).then(() => wait(.35)), wait(4)]); await wait(.3);
  if (ch.lamp) { S.lamp(); showLamps(); S.say('lamp'); await wait(1.7); }
  untag(); S.horn(.7); steam(4); riders[0].forEach((p, k) => setTimeout(() => jump(p, .16).catch(() => {}), k * 40)); await wait(.3); await sail(0, 17, calm ? .7 : 1.4);
}
// ---------- quick look: how many did you see? ----------
const blind = async (to, d = .42) => { const b = W.boats[0].blind, a = b.v; if (a === to) return; if (to < a) for (const p of W.folk) p.hidden = false; S.flap(to < a); await move(d, k => b.set(a + (to - a) * ease(k))); if (to === 1) for (const p of riders[0]) p.hidden = true; };
const blindOff = () => { const b = W.boats[0].blind; b.g.visible = false; b.set(1); $('peekB').hidden = true; };
async function quickLook(item, i) {
  const f = K.FACTS[item.key], s = rec(), lv = K.LEVELS[s.level], sup = K.supportFor(s, item), fr = L.friends(kid()), A = pick(fr), B = pick(fr.filter(k => k !== A)), b = W.boats[0], see = n => { sum.innerHTML = n ? `<span>You saw</span> <em>${n}</em>` : '<span>How many?</span>'; sum.setAttribute('aria-label', sum.textContent); }; trip.sup = sup; $('peekB').hidden = true; dots(i); keys.innerHTML = ''; document.body.classList.remove('asking'); askEl.textContent = 'Get ready to look!'; sum.innerHTML = '<span>Quick look</span>';
  clear(); W.mist.to = 0; b.blind.g.visible = true; b.blind.set(1); const seats = K.seatsFor(f); seats.forEach((n, j) => { const p = folk(lv.mixed ? pick(fr) : lv.rows && n > 4 ? B : A, seatsOf(0, n), b); p.hidden = true; riders[0].push(p); }); document.body.classList.add('sum');
  if (!i) { b.dx = -17; await sail(-17, 0, calm ? .6 : 1.1); if (!s.trips) { askEl.textContent = 'No need to count. Just look!'; await Promise.race([S.say('nocount'), wait(6)]); await wait(.2); } }
  await Promise.race([S.say('ready'), wait(1.6)]); await blind(0, .35); await wait(K.VIEW[sup]); await blind(1, .35);
  see(); few(K.tilesFor(s, f), s.level < 3); prompt('How many did you see?', 'howsee'); let r, open = true, helped = false; const peekB = $('peekB'); peekB.hidden = false;
  const peek = async () => { if (!open || b.blind.v < 1) return; helped = true; peekB.classList.add('off'); await blind(0, .35); await wait(K.VIEW[1]); if (open) await blind(1, .35); peekB.classList.remove('off'); }; peekB.onclick = () => { S.tap(); quiet(peek()); }; quiet(wait(14).then(() => { if (open && !helped) { talk(['peek']); return peek(); } }));
  for (let go = 0; go < 3; go++) {
    const a = await ask(null), ok = a.n === f.ans; open = false; peekB.hidden = true; if (!go) r = { ok, ms: a.ms, n: a.n }; mark(a.b, ok); await blind(0, .3);
    if (ok) { S.chime(); break; }
    S.soft(); askEl.textContent = 'Let’s count them.'; await wait(.3); await S.say('count'); await countAll(); const no = keys.querySelector(`[data-n="${a.n}"]`); if (no) no.disabled = true;
    if (go) { prompt(`It is ${f.ans}. Tap ${f.ans}.`, 'is' + f.ans); keys.querySelector(`[data-n="${f.ans}"]`)?.classList.add('show'); } else prompt('How many are there?', 'howmany');
  }
  const ch = K.record(s, item, helped ? 0 : sup, r.ok, r.ms, r.n); store(); trip.res[i] = r.ok ? 2 : 1; trip.lamps += ch.lamp; trip.hung += ch.hung; dots(i); untag(); see(f.ans); const [v, t] = K.why(f); askEl.textContent = t; document.body.classList.remove('asking');
  // the parts jump one after the other, so she can see what she saw
  const parts = [riders[0].filter((_, j) => seats[j] < 5), riders[0].filter((_, j) => seats[j] > 4)].filter(x => x.length); quiet((async () => { for (const g of parts) { g.forEach(p => quiet(jump(p, .2))); S.hop(g.length); await wait(.5); } })()); await Promise.race([S.say(v).then(() => wait(.3)), wait(3)]); await wait(.45);
  if (ch.lamp) { S.lamp(); showLamps(); S.say('lamp'); await wait(1.7); }
  if (i === trip.plan.length - 1) { S.horn(.7); steam(4); await wait(.3); await sail(0, 17, calm ? .7 : 1.4); } else await blind(1, .3);
}
const quiet = p => p.catch(e => { if (!(e instanceof Stop)) throw e; });
const dots = i => $('dots').innerHTML = trip.plan.map((_, k) => `<li class="${trip.res[k] === 2 ? 'yes' : trip.res[k] ? 'help' : k === i ? 'now' : ''}"></li>`).join('');
const showLamps = () => { const n = kid() ? L.lamps(kid()) : 0; for (let i = 0; i < W.NB; i++) W.setLit(i, n > i ? 1 + Math.floor((n - 1 - i) / W.NB) : 0); };

// ---------- screens ----------
const show = s => { document.body.dataset.at = s; for (const p of document.querySelectorAll('.panel')) p.inert = p.id !== s; };
async function sailOff() {
  if (!kid()) return who(); trip?.quit?.(); const me = trip = { res: [], lamps: 0, hung: 0, plan: self.testLook || G().planTrip(rec()), from: rec().level }; show('play'); W.mist.to = 0; clear(); W.boats.forEach(b => b.dx = -17); S.loadVoice();
  try { for (let i = 0; i < me.plan.length; i++) await (looking() ? quickLook : little() ? crossMore : crossing)(me.plan[i], i); if (trip !== me) return; me.fin = looking() ? K.finishTrip(rec(), () => L.friends(kid())) : G().finishTrip(kid(), L.friends); store(); finish(me); } catch (e) { if (!(e instanceof Stop)) throw e; }
}
const nn = (n, a, b = a + 's') => `${n} ${n === 1 ? a : b}`;
function finish(t) {
  trip = null; const LV = G().LEVELS; W.mist.to = 0; party(); const n = t.res.filter(x => x === 2).length, k = rec(); S.chime(); S.horn(1); $('endH').textContent = t.fin.passed ? 'Crossing complete!' : 'Everyone is across!';
  const names = { rabbit: 'Rabbit', fox: 'Fox', bear: 'Bear', penguin: 'Penguin', duck: 'Duckling', panda: 'Panda', cat: 'Kitten', koala: 'Koala' }, li = [`${n} of ${t.plan.length} right first time.`];
  if (t.lamps) li.push(`${nn(t.lamps, 'harbour lamp')} lit, because you remembered from another day.`); if (t.hung) li.push(`${nn(t.hung, looking() ? 'new pattern' : little() ? 'new one' : 'new sum')} learnt. Remember ${t.hung === 1 ? 'it' : 'them'} another day to light ${t.hung === 1 ? 'a lamp' : 'the lamps'}.`);
  if (t.fin.passed) li.push(t.from < LV.length - 1 ? `Next crossing: ${LV[k.level].name}.` : 'You have finished every crossing!'); if (t.fin.friend) li.push(`${names[t.fin.friend]} wants to sail with you now!`);
  $('endL').innerHTML = li.map(x => `<li>${x}</li>`).join(''); const won = C.harbour?.(k => win(k, 'f')), gift = () => offer($('gift'), { kid: () => C.harbour(), pic: k => Object.assign(new Image(), { src: `./art/${k}.webp`, alt: '', draggable: false }), change: f => C.harbour(f), chime: S.lamp, say: (...v) => talk(v.map(x => x.replace(/^[gc]\./, 'w.'))), still: () => document.body.dataset.at === 'end' && !trip });
  if (won) gift(); else $('gift').hidden = true; show('end'); talk([little() ? 'home' : 'end', ...(t.fin.friend ? ['friend'] : t.fin.passed ? ['next'] : []), ...(won ? ['w.gift'] : [])]);
}
let partyId = 0; function party() { // everyone together at the harbour, for the title and the end of a trip
  refit(); blindOff(); clear(); const f = kid() ? L.friends(kid()) : L.FRIENDS.slice(0, 5), id = ++partyId; W.boats.forEach(b => b.dx = 0); for (let i = 0; i < 10; i++) folk(f[(i + (i / 5 | 0) * 2) % f.length], seatsOf(0, i), W.boats[0]); if (!one) for (let i = 0; i < 6; i++) folk(f[(i * 2) % f.length], seatsOf(1, [0, 1, 2, 3, 5, 7][i]), W.boats[1]); const q = one ? 3 : P ? 5 : 6; for (let i = 0; i < q; i++) queue.push(folk(f[(i + 1) % f.length], one ? new V3((P ? -1.5 : -2) + i * (P ? 1.5 : 2), jy, 2.35 + (i % 2) * .2) : P ? spot(i, q) : new V3(-1.5 + i * 1.05, jy, 2.6 + (i % 2) * .45)));
  (async () => { try { while (id === partyId && !trip) { await wait(rnd(.5, 1.3)); if (id !== partyId || trip) return; const p = pick([...W.folk]); if (p) await jump(p, .22); } } catch {} })(); showLamps(); }
function home() { C.adopt?.(all); trip?.quit?.(); trip = null; answer = null; talkId++; S.hush(); W.mist.to = 0; party(); document.body.classList.remove('asking', 'sum'); const k = kid(); $('whoB').textContent = C.guest() ? 'Log in' : k ? 'Captains' : 'Who’s playing?'; $('whoB').hidden = C.guest() && !C.server; $('goB').textContent = 'All aboard!'; $('nextL').textContent = k ? G().LEVELS[rec().level].name : ''; crew(); games(); $('lampL').textContent = k && L.lamps(k) ? `${nn(L.lamps(k), 'harbour lamp')} lit` : ''; show('title'); }
function games() { const e = $('games'); e.hidden = !little(); if (!little()) return; e.replaceChildren(...[['more', 'One more, one less'], ['look', 'Quick look']].map(([id, t]) => { const b = document.createElement('button'), on = (kid().play || 'more') === id; b.textContent = t; b.className = on ? 'now' : ''; b.setAttribute('aria-pressed', on); b.onclick = () => { if ((kid().play || 'more') === id) return; kid().play = id; store(); S.tap(); home(); }; return b; })); }
// one tap on a name swaps captain, and with it the game. Guests choose the game itself
function crew() { const ids = Object.keys(all.kids), g = C.guest(); $('crew').innerHTML = ''; if (!ids.length) return; for (const id of ids.slice(0, 5)) { const k = all.kids[id], b = document.createElement('button'), t = GAMES[k.mode || 'ten'], on = id === all.who; b.className = on ? 'now' : ''; b.setAttribute('aria-pressed', on); b.textContent = g ? t : k.name; if (!g) { const s = document.createElement('small'); s.textContent = t; b.append(s); } b.onclick = () => { if (all.who === id) return; all.who = id; store(); S.tap(); home(); }; $('crew').append(b); } }
function board2() { if (!kid()) return who(); const k = rec(), L = G(); $('rows').innerHTML = L.LEVELS.map((l, i) => { const lv = k.lv[i], open = i <= k.open, st = lv?.done ? 'Crossed' : i === k.level ? 'Sailing now' : open ? 'Ready' : 'Opens later'; return `<li><button data-i="${i}" ${open ? '' : 'disabled'} class="${i === k.level ? 'now' : lv?.done ? 'done' : ''}"><span>${l.name}<small>${l.about}</small></span><u><s style="width:${Math.round(L.progress(k, i) * 100)}%"></s></u><strong>${st}</strong></button></li>`; }).join(''); show('board'); }
$('rows').onclick = e => { const b = e.target.closest('button'); if (!b || b.disabled) return; S.tap(); rec().level = +b.dataset.i; store(); sailOff(); };
function who() { if (C.now) return; if (C.guest()) { if (!C.server) return home(); C.openLogin(); return show('login'); } const n = Object.keys(all.kids); $('names').innerHTML = ''; for (const id of n) { const b = document.createElement('button'); b.textContent = all.kids[id].name; b.className = id === all.who ? 'now' : ''; { const t = document.createElement('small'); t.textContent = GAMES[all.kids[id].mode || 'ten']; b.append(t); } b.onclick = () => { all.who = id; store(); S.tap(); home(); }; $('names').append(b); } $('newN').value = ''; show('who'); }
$('newF').onsubmit = e => { e.preventDefault(); const n = $('newN').value.trim().slice(0, 16); if (!n) return $('newN').focus(); const id = 'k' + Date.now().toString(36); all.kids[id] = L.fresh(n, new FormData($('newF')).get('mode') === 'more' ? 'more' : undefined); all.who = id; store(); document.activeElement?.blur(); home(); };
// the grown-ups' page opens with a press and hold, so small fingers don't wander in
{ let h; const b = $('grownB'), go = () => { b.classList.add('hold'); h = setTimeout(() => { b.classList.remove('hold'); grown(); }, 1100); }, no = () => { clearTimeout(h); b.classList.remove('hold'); }; b.addEventListener('pointerdown', go); for (const x of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(x, no); b.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.repeat) grown(); }); b.addEventListener('contextmenu', e => e.preventDefault()); }
const HOW = `<p>The game reads everything aloud, so she needn’t read. She answers by tapping a number; it never listens to her. First she sees it: the friends are counted, one hops on or off, and she taps how many there are now. After three right in a row she taps her answer first, then watches to find out if she was right. That guess is the part that teaches.</p><p>After the first three trips, one or two questions may be asked with no ferry in sight, once she has been right twice. If she is still thinking after 12 seconds the ferry sails in to help. When she is wrong, it happens anyway and everyone is counted together.</p><p>A trip is six questions, about four minutes. The dots under the numbers go away once she reaches the bigger crossings.</p>`;
const HOWK = `<p>Seeing “four” without counting is called subitising. It is one of the foundations of early number, and most practice for it uses dice, dots or counters.</p><p>The blind goes up, she sees who is aboard, and it comes down. She starts with a four-second look, then two seconds, then just over one, which is too short to count. She can tap the eye for another look whenever she likes.</p><p>Up to five, the same number comes in different patterns, so that she learns the number and not the picture. From six she sees a full row of five and some more, which leads straight to number bonds. Each time the blind goes up again the voice says the parts: “three and two make five”.</p><p>A trip is eight looks, about two minutes. Afterwards, ask her “how did you see it?” There are lots of right answers, and explaining is the best part.</p>`;
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
function grown() {
  if (!kid()) return who(); const k = rec(), G1 = G(), name = kid().name; const ST = { known: 'Remembered on a later day', today: looking() ? 'Right in a quick look' : little() ? 'Right today' : 'Right in the mist', slow: 'Right but slow', learning: 'Learning', shaky: 'Shaky', new: 'Not met yet' }, cell = key => G1.FACTS[key] ? `<td class="${G1.status(k, key)}" title="${ST[G1.status(k, key)]}">${G1.FACTS[key].ans}</td>` : '<td></td>';
  const grid = (cap, rows, cols, key, corner) => `<figure><figcaption>${cap}</figcaption><table><tr><th>${corner}</th>${cols.map(c => `<th>${c}</th>`).join('')}</tr>${rows.map(r => `<tr><th>${r}</th>${cols.map(c => cell(key(r, c))).join('')}</tr>`).join('')}</table></figure>`, r = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  const days = {}; for (const l of k.log) { const d = new Date(l[0]).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }), x = days[d] ??= [0, 0, 0, 0]; x[0]++; x[1] += l[3]; if (l[2] === 2) { x[2]++; x[3] += l[3]; } }
  const D = Object.entries(days).slice(-7).reverse(), pc = (a, b) => b ? Math.round(a / b * 100) + '%' : '–';
  $('gBody').innerHTML = `<h2>${C.guest() ? 'This visit’s sums' : esc(name) + (looking() ? '’s quick looks' : '’s sums')}</h2>${C.testing?.() ?? ''}<dl>${G1.advice(k).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>
  <ul class="key">${Object.entries(ST).map(([c, t]) => `<li><i class="${c}"></i>${t}</li>`).join('')}</ul><div class="grids">${looking() ? grid('How many, in different patterns', r(1, 10), ['A', 'B', 'C', 'D'], (n, c) => 's' + n + (n > 5 ? 'fgh.' : 'abcd')['ABCD'.indexOf(c)], '') : little() ? grid('One more than', ['is'], r(1, 9), (a, b) => 'm' + b, '') + grid('One less than', ['is'], r(2, 10), (a, b) => 'l' + b, '') : grid('Adding past ten', r(4, 9), r(2, 9), (a, b) => `${a}+${b}`, '+') + grid('Taking away through ten', r(11, 18), r(4, 9), (a, b) => `${a}-${b}`, '−') + grid('Pairs that make 10', ['?'], r(1, 9), (a, b) => `${b}+?`, '') + grid('Ten and some more', [10], r(1, 9), (a, b) => `10+${b}`, '+')}</div>
  <h3>Last days</h3>${D.length ? `<table class="days"><tr><th>Day</th><th>Sums</th><th>Right first time</th><th>${looking() ? 'In a blink' : 'In her head'}</th></tr>${D.map(([d, x]) => `<tr><td>${d}</td><td>${x[0]}</td><td>${pc(x[1], x[0])}</td><td>${pc(x[3], x[2])}</td></tr>`).join('')}</table>` : '<p>No trips yet.</p>'}
  <h3>How it teaches</h3>${looking() ? HOWK : little() ? HOW : `<p>Each ferry is a ten-frame. For 8 + 5 she fills the first boat with 2, then 3 sail in the second, so she sees 10 and 3. For 13 − 5, 13 seats are booked and 5 are taken, so she counts up through ten to find how many are still to come.</p><p>Help fades in three stages: small steps, then the whole answer with the boats in view, then in her head with mist over the boats. Mist has to be earned. A sum is only misty once she has got it right twice with the boats in view. The first trip has none, the next two have one misty sum at most, and it never goes above three in a trip of eight. If she is still thinking after 14 seconds the mist lifts to show the boats, and a miss ends the mist for that trip. Sums she knows return after 1, 3, 7, 16 and 35 days. One or two trips a day is plenty.</p>`}
  <h3>Open a crossing</h3><p>Use this if she already knows the earlier ones.</p><div class="open">${G1.LEVELS.map((l, i) => `<button data-open="${i}" ${i <= k.open ? 'disabled' : ''}>${l.name}</button>`).join('')}</div>
  <h3>Settings</h3><div class="open"><button id="muteB">${all.mute ? 'Turn sound on' : 'Turn sound off'}</button><button id="delB">${C.guest() ? 'Start again' : 'Remove ' + esc(name)}</button>${C.logout && !C.guest() ? '<button id="outB">Log out on this device</button>' : ''}</div><p class="small">${C.note(canSave)} No sound on an iPad? Check it isn’t on silent.</p>`; $('gBody').scrollTop = 0; show('grown');
}
$('gBody').onclick = e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.open) { const k = rec(); k.open = Math.max(k.open, +b.dataset.open); k.level = +b.dataset.open; store(); grown(); } if (b.id === 'muteB') { all.mute = !all.mute; S.mute(all.mute); store(); grown(); } if (b.id === 'outB') { b.disabled = true; b.textContent = 'Logging out…'; C.logout(); } if (b.id === 'delB') { if (b.dataset.sure && C.guest()) { all.kids[all.who] = L.fresh('Guest', kid().mode); store(); return home(); } if (b.dataset.sure) { delete all.kids[all.who]; (all.gone ??= {})[all.who] = 1; all.who = Object.keys(all.kids)[0] || null; store(); home(); } else { b.dataset.sure = 1; b.textContent = 'Tap again to remove for good'; } } };
for (const b of document.querySelectorAll('[data-go]')) b.addEventListener('click', () => { S.tap(); ({ sail: sailOff, home: () => C.now && /play|end/.test(document.body.dataset.at) ? C.toHarbour() : home(), board: board2, who })[b.dataset.go](); });
$('sayB').onclick = () => talk(sayAgain); for (const x of ['pointerdown', 'pointerup', 'touchend', 'click', 'keydown']) addEventListener(x, S.wake, { passive: true, capture: true });
document.body.addEventListener('scroll', () => { document.body.scrollTop = document.body.scrollLeft = 0; }); // panels wait just off screen; never let them drag the page
for (const x of ['gesturestart', 'dblclick']) document.addEventListener(x, e => e.preventDefault()); document.addEventListener('touchmove', e => { if (!e.target.closest?.('.scroll')) e.preventDefault(); }, { passive: false });

addEventListener('pageshow', e => { if (e.persisted && C.hub) location.reload(); }); // somebody else may be playing by now

// ---------- start ----------
let quality = +Q.get('q') || 1, slow = 0, seen = 0, lastT = 0; const bar = $('bar');
const start = async d => {
  if (C.hub && !C.now) return C.toHarbour(); if (C.now) document.body.classList.add('hub');
  if (!canSave && d?.all) all = d.all; S.mute(all.mute);
  try { W = await makeWorld($('view'), k => bar.style.width = k * 100 + '%'); } catch (e) { console.warn(e); $('loadT').textContent = 'The harbour could not be drawn here. Close other tabs and open Ferry again.'; return; }
  V3 = W.V3; layout(); addEventListener('resize', () => { clearTimeout(start.t); start.t = setTimeout(layout, 120); }); home(); if (Q.has('hold')) { window.game = { W, K, rec, step: (n, dt = 1 / 60) => { for (let i = 0; i < n; i++) { clock += dt; step(dt); } }, draw: (dt = 1 / 60) => { W.frame(dt); tags.forEach(put); }, L, kid, all, sailOff, home, get trip() { return trip; }, get asking() { return !!answer; } }; window.ready = true; return; }
  const loop = t => { requestAnimationFrame(loop); const raw = (t - lastT) / 1000 || .016, dt = Math.min(.05, raw); lastT = t; if (document.hidden) return; clock += Math.min(raw, .25); step(dt); W.frame(dt); tags.forEach(put);
    // drop a little sharpness if this iPad is falling behind; never below 60%
    if (raw < .2) { seen++; if (raw > .024) slow++; if (seen > 150) { if (slow / seen > .35 && quality > .6) { quality = Math.max(.6, quality - .14); layout(); if (quality < .75) W.thin(); } seen = slow = 0; } } };
  requestAnimationFrame(loop); setTimeout(() => { document.body.classList.add('up'); window.ready = true; S.loadVoice(); }, 60);
};
C.join(() => all, newer, () => { keep(); if (W) all.who || C.guest() ? home() : who(); });
const hot = self.claude?.hot; hot?.ready ? hot.ready(start) : start(hot?.data ?? {});
