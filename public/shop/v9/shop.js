import { makeWorld } from './world.js';
import * as O from './orders.js';
import * as S from './sound.js';
import * as C from './saves.js';
import { keyboard } from './keys.js';
import * as T from './till.js';
import { makeTill } from './counter.js';
import { makeDecor } from './decor.js';
import { makeWear } from './wear.js';
import * as G from './goods.js';
const $ = id => document.getElementById(id), Q = new URLSearchParams(location.search), rnd = (a, b) => a + Math.random() * (b - a), pick = a => a[Math.random() * a.length | 0], el = (t, c = '') => { const e = document.createElement(t); e.className = c; return e; };
const esc = t => String(t).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, FAST = +Q.get('fast') || 1, pic = k => { const i = new Image(); i.src = `./art/${k}.webp`; i.alt = ''; i.draggable = false; return i; };

// ---------- saving ----------
let all = { who: null, kids: {}, mute: false }, canSave = true; try { all = { ...all, ...C.read() }; } catch { canSave = false; }
const keep = () => { try { C.write(all); } catch { canSave = false; } }, store = () => { keep(); C.push(); }, kid = () => all.kids[all.who];
const newer = () => { if (!day) C.adopt?.(all); keep(); if (!W || day) return; const at = document.body.dataset.at; if (at === 'title') home(); else if (at === 'who' && !$('newN').value) kid() ? home() : who(); };
self.claude?.hot?.snapshot?.(() => ({ all }));

// ---------- time and movement ----------
let W, V3, Wear, clock = 0, tweens = [], day = null; class Stop extends Error {}
const ease = t => t * t * (3 - 2 * t), move = (d, f) => new Promise((ok, no) => tweens.push({ t: 0, d: d / FAST, f, ok, no, day })), wait = s => move(s, () => {});
const step = dt => { const T = tweens; tweens = []; for (const a of T) { if (a.day && a.day !== day) { a.no(new Stop()); continue; } a.t += dt; const k = Math.min(1, a.t / a.d); a.f(k); k < 1 ? tweens.push(a) : a.ok(); } };
const quiet = p => p.catch(e => { if (!(e instanceof Stop)) throw e; });

// ---------- the stall: painted shelves in front, the live harbour behind ----------
let P, u, s, tops = [], slots = [], quality = +Q.get('q') || 1; const jy = .635, CZ = 2.5;
function layout() {
  const w = innerWidth, h = innerHeight; P = w / h < 1.02; const rows = P ? 2 : 1, aw = Math.max(30, Math.min(h * .075, 74)), foot = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--b')) || 0;
  u = P ? Math.min(w / 3 * 1.05 / 1.72, h * .122) : Math.min(w / 6 * 1.05 / 1.72, h * .168); const plank = .9 * u, lip = .155 * u, riser = .26 * u; tops = []; let y = h - foot - .12 * u - lip - plank; for (let r = rows; r >= 0; r--) { tops[r] = y; y -= riser + lip + plank; }
  document.documentElement.style.setProperty('--aw', aw + 'px'); const cw = Math.max(9.6 * u, w + 2), tier = (e, t) => { e.style.cssText = `top:${t}px;height:${h - t}px;background-size:${cw}px ${3.6 * u}px;background-position:center ${-.178 * 3.6 * u}px`; };
  tier($('back'), tops[0]); $('fronts').replaceChildren(...tops.slice(1).map(t => { const e = el('div', 'tier'); tier(e, t); return e; }));
  // the camera: far back with a long lens, so a customer stands just behind the shelf with the lake above their head
  const D = 7, sign = aw + Math.min(h * .13, 110), room = tops[0] - sign; s = Math.min(room * (P ? .92 : .98) / 1.2, w * .40); const fov = 2 * Math.atan(h / (2 * D * s)) * 180 / Math.PI, eye = jy + 1.32, feet = tops[0] + .10 * s, hz = feet - 1.32 * s, at = z => s * D / (CZ + D - z), lz = -3.6, half = w / 2 / at(lz);
  W.setLayout({ fov, cam: [0, eye, CZ + D], look: [0, eye, 0], shift: .5 - hz / h, boats: [[P ? 2.4 : 3.7, 0, -8.5], [0, 0, -400]], lights: [half * .97, eye + (hz - aw - h * .05) / at(lz), lz], span: 6, sunZ: 2, props: { luggage: null, buoy: [P ? -2.2 : -5, 0, -9.5], ring: null }, jettyX: 0, isle: [w / 2 / at(-34) * -.62, .6], mist: [] }, w, h, Math.min(devicePixelRatio || 1, 2) * quality);
  placeCrates(); for (const b of baskets) b.put(); bellAt(); if (bub) picture(bub); document.body.classList.toggle('tall', P); Deco.decorate(); Wear?.size(s * .30 * Math.min(devicePixelRatio || 1, 2) * quality); Till.layout();
}
const base = (r, k = .68) => tops[r] + k * u; // where things stand on a shelf
let shown = [], baskets = [], bub = null;
function placeCrates() { const n = shown.length; if (!n) return; const w = innerWidth, W1 = 1.72 * u, H1 = W1 * 500 / 620, per = P ? n === 4 ? 2 : 3 : 6, lone = n <= 4 ? 1.2 : 1; shown.forEach((c, i) => { const r = i / per | 0, inRow = Math.min(per, n - r * per), gap = Math.min(w / inRow, W1 * 1.06 * lone), x = w / 2 + (i % per - (inRow - 1) / 2) * gap, y = 0; Object.assign(c.b.style, { width: W1 * lone + 'px', height: H1 * lone + 'px', left: x - W1 * lone / 2 + 'px', top: base(r + 1) + y - H1 * lone * .8 + 'px' }); c.x = x; c.y = base(r + 1) - H1 * .5; }); }
function setCrates(list) { const old = shown; old.forEach(c => c.b.classList.add('off')); setTimeout(() => old.forEach(c => c.b.remove()), 380); if (P && list.length === 4) list = [...list]; shown = list.map(k => { const b = el('button', 'crate off'); b.append(pic('c_' + k)); b.setAttribute('aria-label', O.ITEMS[k].many); const c = { k, b }; tapOn(b, () => post({ t: 'add', k, c })); $('crates').append(b); return c; }); placeCrates(); shown.forEach((c, i) => setTimeout(() => c.b.classList.remove('off'), 60 + i * 60)); }
const tapOn = (b, f) => { b.addEventListener('pointerdown', e => { e.preventDefault(); f(); }); b.addEventListener('click', e => { if (!e.detail) f(); }); };
/** A basket on the shelf: x from -1 to 1 across the screen, k its scale, r the shelf. */
function makeBasket(o) {
  const b = { ...o, things: [], e: el(o.pick ? 'button' : 'div', `basket away ${o.mine ? 'mine' : ''} ${o.pick ? 'pick' : ''}`), in: el('div') }; b.e.append(pic('b_back'), b.in, pic('b_front')); b.in.style.cssText = 'position:absolute;inset:0'; if (o.pick) tapOn(b.e, () => post({ t: 'pick', b })); $('baskets').append(b.e); if (o.r) b.e.style.zIndex = 2;
  b.put = () => { const w = innerWidth, k = (P ? 1.16 : 1.25) * o.k, bw = b.bw = 2.15 * u * k, bh = b.bh = bw * 560 / 900, half = Math.min(w / 2 - bw * .52, 3.1 * u); b.left = w / 2 + o.x * half - bw / 2; b.top = base(o.r || 0) - bh * .875; Object.assign(b.e.style, { left: b.left + 'px', top: b.top + 'px', width: bw + 'px', height: bh + 'px' }); b.lay(); };
  b.at = (i, n = b.things.length) => { const two = n > 5, r = two && i < 5 ? 0 : 1, c = two ? (r ? n - 5 : 5) : n, j = two && r ? i - 5 : i, gap = Math.min(.185, .74 / c); return [.5 + (j - (c - 1) / 2) * gap, two ? (r ? .66 : .45) : .60]; };
  b.lay = () => { const z = b.bw * .44 * (b.things.length > 5 ? .9 : 1); b.things.forEach((t, i) => { const [x, y] = b.at(i); Object.assign(t.e.style, { left: x * 100 + '%', top: y * 100 + '%', width: z + 'px', height: z + 'px', zIndex: b.things.length > 5 && i >= 5 ? 2 : 1 }); }); };
  b.spot = i => { const [x, y] = b.at(i); return [b.left + x * b.bw, b.top + y * b.bh - b.bw * .44 * .28]; }; // the middle of a thing, on the screen
  b.add = (k, hide) => { const t = { k, e: el(o.mine ? 'button' : 'div', 'thing') }; t.e.append(pic(k)); if (hide) t.e.style.opacity = 0; if (o.mine) { t.e.setAttribute('aria-label', `Put back the ${O.ITEMS[k].one}`); tapOn(t.e, () => post({ t: 'back', it: t })); } b.things.push(t); b.in.append(t.e); b.lay(); return t; };
  b.tally = () => b.things.reduce((m, t) => (m[t.k] = (m[t.k] || 0) + 1, m), {}); baskets.push(b); b.put(); setTimeout(() => b.e.classList.remove('away'), 30); return b;
}
const clearBaskets = () => { for (const b of baskets) { b.e.classList.add('away'); setTimeout(() => b.e.remove(), 500); } baskets = []; };
const bellAt = () => { const k = (P ? 1.02 : 1.02) * u, x = Math.min(innerWidth - k * .56, innerWidth / 2 + 1.95 * u); Object.assign($('bell').style, { width: k + 'px', height: k + 'px', left: x - k / 2 + 'px', top: base(0) - k * .75 + 'px' }); };
tapOn($('bell'), () => { $('bell').classList.add('ring'); setTimeout(() => $('bell').classList.remove('ring'), 160); post({ t: 'bell' }); });
/** Something leaps from one place to another, over everything else. */
function leap(k, a, b, z, d = 460) { const g = pic(k); g.style.cssText = `width:${z}px;height:${z}px;margin:${-z / 2}px`; $('fly').append(g); const hi = Math.min(a[1], b[1]) - .55 * u, at = (x, y, c) => `translate(${x}px,${y}px) scale(${c})`; const A = g.animate([{ transform: at(...a, .85), easing: 'cubic-bezier(.2,.7,.5,1)' }, { transform: at((a[0] + b[0]) / 2, hi, 1.12), easing: 'cubic-bezier(.5,0,.8,.5)' }, { transform: at(...b, 1) }], { duration: calm ? 180 : d / Math.min(FAST, 4), fill: 'forwards' }); return A.finished.catch(() => {}).then(() => g.remove()); }
const num = (n, [x, y], c = '') => { const b = el('b', c); b.textContent = n; b.style.left = x + 'px'; b.style.top = y + 'px'; $('fly').append(b); return b; }, unnum = () => $('fly').querySelectorAll('b').forEach(b => b.remove());
function picture(m) { // what the customer has in mind, as a thought bubble; `m` is a list of [thing, how many]
  bub = m; const b = $('bubble'), w = innerWidth, x = w / 2 + .62 * s, room = Math.min(w - x - 14, 3.4 * u), most = Math.max(...m.map(a => a[1])), z = Math.min(1.05 * u, (room - 32) / Math.min(5, Math.max(most, 1.6)) / .66); b.replaceChildren(...m.map(([k, n]) => { const r = el('span'); for (let i = 0; i < n; i++) { const g = pic(k); g.style.width = g.style.height = z + 'px'; g.style.margin = `${-z * .17}px`; r.append(g); } return r; })); b.style.left = x + 'px'; b.style.width = Math.min(room, Math.min(5, Math.max(most, 1.6)) * z * .66 + 34) + 'px'; b.style.bottom = innerHeight - (tops[0] - .55 * s) + 'px'; b.classList.add('on');
}
const noPicture = () => { bub = null; $('bubble').classList.remove('on'); };

// ---------- the customers ----------
let cust = null, pal = null, line = [], speaking = false; const NAMES = { rabbit: 'Rabbit', fox: 'Fox', bear: 'Bear', penguin: 'Penguin', duck: 'Duckling', panda: 'Panda', cat: 'Kitten', koala: 'Koala' };
const folk = (kind, x, z = CZ) => { const p = { kind, pos: new V3(x, jy, z), phase: rnd(0, 6), yaw: 0, size: rnd(.97, 1.03) }; W.folk.add(p); return Deco.dress(p); };
const trot = async (p, x, d) => { const a = p.pos.x, dir = Math.sign(x - a); await move(d, k => { const q = ease(k), h = Math.abs(Math.sin(k * d * 8)); p.pos.x = a + (x - a) * q; p.pos.y = jy + h * .11 * Math.sin(k * Math.PI); p.floor = jy; p.yaw = dir * .75 * Math.sin(Math.min(1, k * 1.15) * Math.PI) ** .5 || 0; p.lean = 0; }); p.pos.y = jy; p.yaw = 0; };
const jump = (p, h = .22, d = .4) => move(d, k => { p.pos.y = jy + h * 4 * k * (1 - k); p.floor = jy; p.air = Math.sin(k * Math.PI) * .6; p.squash = -.07 * Math.sin(k * Math.PI); }).then(() => { p.pos.y = jy; p.air = 0; p.squash = 0; });
const queueX = i => { if (big() && day) return -(P ? 1.75 : 1.68) - i * 1.02; const g = P ? .98 : 1.02, side = i % 2 ? -1 : 1; return side * (1.28 + (i / 2 | 0) * g + (pal && side < 0 ? 1.1 : 0)); }, queueUp = () => line.forEach((p, i) => quiet(trot(p, queueX(i), .7)));
const big = () => kid()?.mode === 'till', placeX = () => P ? -.62 : -.55;
let talkId = 0; async function talk(...v) { const id = ++talkId; for (const k of v) { speaking = !/^n\d/.test(k); await S.say(k); if (id !== talkId) return; } speaking = false; }
const sayWait = async (keys, max) => { const T = day; await Promise.race([talk(...keys), wait(max ?? 2.6 * keys.length + 2)]); if (T !== day) throw new Stop(); };

// ---------- what she taps ----------
let inbox = null, idleAt = 0, idleN = 0; const post = e => { if (!inbox) return; const f = inbox; inbox = null; idleAt = clock; f(e); };
const next = () => new Promise((ok, no) => { const T = day; inbox = ok; day.quit = () => { inbox = null; no(new Stop()); }; if (T !== day) no(new Stop()); });
const IDLE = [15, 20, 25], SLOW = [25, 25, 25];
const write = (t, ...v) => { $('ask').textContent = t; again = v; }; let again = [];
const dots = i => $('dots').innerHTML = day.plan.map((_, k) => `<li class="${day.res[k] === 2 ? 'yes' : day.res[k] ? 'help' : k === i ? 'now' : ''}"></li>`).join('');
const showLamps = () => { const n = kid() ? O.lamps(kid()) : 0; for (let i = 0; i < W.NB; i++) W.setLit(i, n > i ? 1 + Math.floor((n - 1 - i) / W.NB) : 0); };
async function putIn(b, k, c) { const t = b.add(k, true), i = b.things.length - 1, z = b.bw * .44; S.tap(); await leap(k, [c.x, c.y], b.spot(i), z); t.e.style.opacity = 1; S.hop(Math.min(i, 9)); }
async function putBack(b, t) { const i = b.things.indexOf(t); if (i < 0) return; const c = shown.find(c => c.k === t.k), a = b.spot(i); b.things.splice(i, 1); t.e.remove(); b.lay(); S.tap(); await leap(t.k, a, c ? [c.x, c.y] : [a[0], a[1] + 200], b.bw * .44, 380); }
async function countOut(b) { for (const [i, t] of b.things.entries()) { num(i + 1, b.spot(i)); S.hop(i); talk('n' + (i + 1)); t.e.animate([{ translate: '0 0' }, { translate: '0 -22%' }, { translate: '0 0' }], 320); await wait(.72); } await wait(.25); }

// ---------- one customer ----------
const same = (a, b) => { const k = new Set([...Object.keys(a), ...Object.keys(b)]); return [...k].every(x => (a[x] || 0) === (b[x] || 0)); }, sum = m => Object.values(m).reduce((a, b) => a + b, 0);
async function serve(id, i) {
  const o = O.byId[id], st = O.stock(kid()), K = kid(); dots(i); write(''); noPicture(); unnum(); cust = line.shift(); setCrates([]); clearBaskets(); $('bell').classList.add('off'); if (pal) { const q = pal; pal = null; quiet(trot(q, -5, 1).then(() => W.folk.delete(q))); } if ('than' in o) { pal = folk(pick(O.friends(K).filter(k => k !== cust.kind)), -4.6); quiet(trot(pal, P ? -.80 : -1.34, .95)); } await Promise.all([trot(cust, pal && P ? .26 : 0, .85), (queueUp(), wait(.3))]);
  let r; if (o.cmp) r = await compare(o); else r = await fill(o, O.crates(o, st), st);
  const ch = O.record(K, id, r.ok, r.ms, r.given); store(); day.res[i] = r.ok ? 2 : 1; day.sold.push([cust.kind, o, r]); day.lamps += ch.lamp; dots(i); noPicture(); $('bell').classList.add('off'); shown.forEach(c => c.b.classList.remove('glow', 'dim'));
  const glad = cust; quiet(jump(glad).then(() => jump(glad))); S.coin(); await sayWait([...(o.why ? [id + '.why'] : []), r.ok && (o.skill === 'memory' || Math.random() < .2) ? 'ta4' : pick(['ta0', 'ta1', 'ta2', 'ta3'])]); if (o.why) write(o.why);
  if (ch.lamp) { S.lamp(); showLamps(); await sayWait(['lamp']); } unnum(); for (const b of baskets) b.e.classList.add('away'); S.hop(6); const p = cust; cust = null; (async () => { await trot(p, P ? -3.4 : -4.6, 1.2); W.folk.delete(p); })().catch(() => {}); await wait(.5);
}
async function fill(o, { list, one }, st) {
  const single = !!one || (!o.rule && !o.than && o.want && sum(o.want) === 1); let friend, want = o.want, n; $('decor').classList.toggle('busy', 'than' in o); if ('than' in o) { n = o.than < 0 ? 2 + (Math.random() * 4 | 0) : o.than > 1 ? 1 + (Math.random() * 4 | 0) : 1 + (Math.random() * 5 | 0); want = { [o.k]: n + o.than }; friend = makeBasket({ x: P ? -1 : -.98, k: P ? .76 : .86 }); for (let j = 0; j < n; j++) friend.add(o.k); }
  day.now = { o, one, want }; setCrates(list); const B = makeBasket({ x: friend && P ? .17 : 0, k: friend && P ? .9 : 1, mine: 1 }); if (friend) bellAt(); if (!single) $('bell').classList.remove('off'); $('bell').classList.remove('ready'); write(o.say, o.id); let ok = true, miss = 0, ms = 0, given = '', first = true; const t0 = clock; idleAt = clock; idleN = 0;
  await sayWait([o.id], 5.5 + (o.say.length > 60 ? 2 : 0)); idleAt = clock;
  const seq = []; // the order things went in, for "first… then…"
  const help = () => { if (one) { const wrong = shown.filter(c => c.k !== one && !c.b.classList.contains('dim')); if (wrong.length > 1) pick(wrong).b.classList.add('dim'); else shown.find(c => c.k === one)?.b.classList.add('glow'); } else if (o.order) picture(o.order.map(k => [k, 1])); else if (!friend) picture(Object.entries(want)); else for (const [j] of friend.things.entries()) num(j + 1, friend.spot(j)); };
  for (;;) {
    const e = await next(); if (e.t === 'idle') { idleAt = clock; if (B.things.length) talk(o.id, 'bell'); else if (idleN++) { help(); if (!one && !friend) talk('pic', o.id); else talk(o.id); } else talk(o.id); continue; } // slow is fine: a right answer after a hint still counts
    if (e.t === 'back') { unnum(); const j = B.things.indexOf(e.it); seq.splice(j, 1); quiet(putBack(B, e.it)); $('bell').classList.toggle('ready', B.things.length > 0); continue; }
    if (e.t === 'add') { if (B.things.length >= 10) { S.soft(); continue; } if (!friend || miss < 2) unnum(); talkId++; speaking = false; S.hush(); seq.push(e.k); const f = putIn(B, e.k, e.c); if (single) await f; else { if (B.things.length === 1 && !kid().visits && !day.told) { day.told = 1; f.then(() => talk('bell')); } $('bell').classList.add('ready'); continue; } }
    else if (e.t !== 'bell') continue; else S.bell();
    // is it what they asked for?
    const got = B.tally(), right = one ? got[one] === 1 && B.things.length === 1 : o.order ? same(got, want) && o.order.every((k, j) => seq[j] === k) : o.rule ? o.rule(got) : same(got, want); if (first && B.things.length) { first = false; ms = (clock - t0) * 1000; given = Object.entries(got).map(([k, c]) => c + ' ' + k).join(','); }
    $('bell').classList.remove('ready'); await wait(single ? .15 : .35);
    if (right) { S.chime(); const c = B.things.length, ks = Object.keys(got); if (!single && c > 1 && ks.length === 1) num(c, [B.left + B.bw / 2, B.top + B.bh * .02], 'big'); return { ok, ms, given, n }; }
    if (!B.things.length) { await sayWait(['few']); continue; }
    ok = false; miss++; S.soft(); await wait(.2);
    if (single) { const t = B.things[0], k = t.k; await sayWait(['is.' + k]); seq.length = 0; await putBack(B, t); if (one) help(); else if (miss > 1) { picture(Object.entries(want)); if (miss > 2) shown.find(c => want[c.k])?.b.classList.add('glow'); } talk('again', o.id); }
    else if (friend || (Object.keys(want).length === 1 && Object.keys(got).length === 1 && want[B.things[0].k])) { const c = B.things.length, w = sum(want); await sayWait(['count'], 1.6); await countOut(B); await sayWait(['made' + c], 2); if (friend) { friend.things.forEach((_, j) => num(j + 1, friend.spot(j))); await sayWait(['friend' + n], 2.4); talk(o.id); if (miss > 1) picture([[o.k, w]]); } else { if (miss > 1) picture(Object.entries(want)); talk('want' + w, c > w ? 'most' : 'few'); } }
    else if (o.order && same(got, want)) { await sayWait(['inorder']); while (B.things.length) { await putBack(B, B.things.at(-1)); } seq.length = 0; if (miss > 1) picture(o.order.map(k => [k, 1])); talk(o.id); }
    else if (o.rule) { if (miss > 1) picture(Object.entries(want)); talk('nearly', o.id); }
    else { const bad = B.things.filter(t => !want[t.k]), kinds = Object.keys(want), gone = kinds.filter(k => !got[k]), over = kinds.filter(k => got[k] > want[k]), wob = l => l.forEach(t => { t.e.classList.add('wob'); setTimeout(() => t.e.classList.remove('wob'), 1200); }); if (miss > 1) picture(o.order ? o.order.map(k => [k, 1]) : Object.entries(want));
      if (bad.length) { wob(bad); talk('extra', o.id); } else if (over.length) { wob(B.things.filter(t => over.includes(t.k))); talk('most', o.id); } else if (gone.length) talk('missing', o.id); else talk('few', o.id); }
    idleAt = clock; if (B.things.length) $('bell').classList.add('ready');
  }
}
async function compare(o) { // two baskets side by side on the front shelf: tap the one with more, or fewer
  const K = kid(), easy = (K.skills.more?.seen || 0) < 3, d = easy ? 2 + (Math.random() * 2 | 0) : 1 + (Math.random() * 2 | 0), lo = 1 + (Math.random() * (easy ? 3 : 5) | 0), ns = Math.random() < .5 ? [lo, lo + d] : [lo + d, lo], two = ns.map((n, j) => { const b = makeBasket({ x: (j ? 1 : -1) * (P ? .97 : .66), k: P ? .98 : 1.2, r: 1, pick: 1, n }); b.e.setAttribute('aria-label', j ? 'Right basket' : 'Left basket'); for (let q = 0; q < n; q++) b.add(o.k); return b; }), best = o.cmp > 0 ? Math.max(...ns) : Math.min(...ns);
  day.now = { o, best }; write(o.say, o.id); const t0 = clock; idleN = 0; await sayWait([o.id], 6); idleAt = clock; let ok = true, ms = 0, given = '', first = true;
  for (;;) { const e = await next(); if (e.t === 'idle') { idleAt = clock; idleN++; talk(o.id); continue; } if (e.t !== 'pick') continue; talkId++; S.hush(); S.tap(); const n = e.b.n; if (first) { first = false; ms = (clock - t0) * 1000; given = `${n} of ${ns.join('/')}`; }
    const [a, b] = [Math.min(...ns), Math.max(...ns)], why = o.cmp > 0 ? `gt${b}.${a}` : `lt${a}.${b}`, tell = async () => { two.forEach(x => num(x.n, [x.left + x.bw / 2, x.top + x.bh * .02], 'big')); two.find(x => x.n === best).e.classList.add('glow'); await sayWait([why], 3); };
    if (n === best) { S.chime(); unnum(); await tell(); return { ok, ms, given }; }
    ok = false; S.soft(); await sayWait(['count'], 1.6); for (const x of two) { await countOut(x); } await tell(); unnum(); two.forEach(x => x.e.classList.remove('glow')); talk(o.id); idleAt = clock; }
}

// ---------- screens ----------
const show = a => { document.body.dataset.at = a; for (const p of document.querySelectorAll('.panel')) p.inert = p.id !== a; };
const crowd = n => { W.folk.clear(); const f = O.friends(kid() || { visits: 0 }), l = []; while (l.length < n) { const k = pick(f.filter(x => x !== l.at(-1) && x !== l.at(-2))); l.push(k); } return l; };
async function open(only) {
  if (!kid()) return who(); if (big()) return openTill(); day?.quit?.(); const me = day = { res: [], sold: [], lamps: 0, plan: Array.isArray(only) ? only : O.planVisit(kid(), typeof only === 'string' ? only : null) }; show('play'); S.loadVoice(); talkId++; clearBaskets(); setCrates([]); cust = pal = null;
  line = crowd(me.plan.length).map((k, i) => folk(k, queueX(i))); try { for (let i = 0; i < me.plan.length; i++) await serve(me.plan[i], i); if (day !== me) return; me.fin = only ? {} : O.finish(kid()); store(); finish(me); } catch (e) { if (!(e instanceof Stop)) throw e; }
}
// ---------- decorating ----------
const Deco = makeDecor({ S, pic, talk: (...v) => talk(...v), store, kid, show: a => show(a), folk: () => [...W.folk], hop: () => { for (const p of W.folk) quiet(jump(p, .14)); }, base, size: () => ({ P, u, w: innerWidth, h: innerHeight, aw: parseFloat(document.documentElement.style.getPropertyValue('--aw')) || 60 }) });
/** On the front page, tapping a customer changes what they are wearing. */
addEventListener('pointerdown', e => { if (document.body.dataset.at !== 'title' || !kid() || e.target.closest('button,a,input')) return; let best = null, near = .46 * s; for (const p of W.folk) { const [x, y] = W.screen(new V3(p.pos.x, p.pos.y + .8, p.pos.z)), d = Math.hypot(e.clientX - x, (e.clientY - y) * .8); if (d < near) { near = d; best = p; } } if (best) { Deco.change(best); quiet(jump(best, .14)); } });
// ---------- the older child's side ----------
const Till = makeTill({ S, pic, tapOn, wait, talk, sayWait, leap, store, kid, write: (t, ...v) => { write(t, ...v); }, show: a => show(a), clock: () => clock, next: () => next(), post: e => post(e), idle: () => { idleAt = clock; idleN = 0; }, base, tops: () => tops, signB: () => $('ask').offsetTop + $('ask').offsetHeight, size: () => ({ P, u, s, w: innerWidth, h: innerHeight, aw: parseFloat(document.documentElement.style.getPropertyValue('--aw')) || 60 }),
  arrive: async () => { cust = line.shift(); await Promise.all([trot(cust, placeX(), .6), (queueUp(), wait(.2))]); }, leave: async () => { const p = cust; cust = null; quiet(trot(p, P ? -3.4 : -4.6, 1.2).then(() => W.folk.delete(p))); await wait(.15); },
  cheer: async (ok, lamp) => { const p = cust; quiet(jump(p).then(() => jump(p))); await sayWait([pick(['ta0', 'ta1', 'ta2', 'ta3'])]); if (lamp) { S.lamp(); showLamps(); await sayWait(['lamp']); } } });
async function openTill() {
  day?.quit?.(); const me = day = { res: [], lamps: 0, first: kid().trips < 2 ? 1 : 0, plan: self.testPlan || T.plan(kid()) }; show('play'); S.loadVoice(); talkId++; clearBaskets(); setCrates([]); noPicture(); unnum(); $('bell').classList.add('off'); cust = pal = null; Till.clear(); $('ask').textContent = '';
  line = crowd(me.plan.length).map((k, i) => folk(k, queueX(i))); try { for (let i = 0; i < me.plan.length; i++) { dots(i); await Till.serve(me.plan[i], i, me); store(); dots(i + 1); } if (day !== me) return; me.fin = T.finish(kid()); store(); closeTill(me); } catch (e) { if (!(e instanceof Stop)) throw e; }
}
function closeTill(t) { day = null; party(); const n = t.res.filter(x => x === 2).length, k = kid(), lv = T.LEVELS[k.level], li = [`${nn(t.res.length, 'happy customer')}. ${n} right first time.`, `They left you ${T.money(t.res.length * T.TIP)} in tips. You have ${T.money(k.purse)}.`]; $('endH').textContent = t.fin.passed ? 'You’re ready for harder customers!' : 'What a busy shop!'; $('newI').replaceChildren(); if (t.fin.passed) li.unshift(`New level: ${lv.name}. ${lv.about}.`); if (t.fin.friend) li.push(`A new customer has found your shop: ${NAMES[t.fin.friend]}!`); if (t.lamps) li.push(`${nn(t.lamps, 'harbour lamp')} lit, because you remembered from another day.`); $('endL').innerHTML = li.map(x => `<li>${x}</li>`).join(''); $('spendB').hidden = false; $('spendB').textContent = 'Decorate your shop'; S.chime(); show('end'); talk(t.fin.passed ? 'c.up' : 'c.end', 'c.tips'); }
const nn = (n, a, b = a + 's') => `${n} ${n === 1 ? a : b}`;
function finish(t) {
  day = null; party(); const n = t.res.filter(x => x === 2).length, li = [`${nn(t.res.length, 'happy customer')}. ${n} right first time.`]; $('endH').textContent = 'What a busy shop!'; $('newI').replaceChildren(); $('spendB').hidden = false; $('spendB').textContent = 'Decorate your shop'; li.push(`You earned ${G.STARS} stars to spend on your shop.`); S.chime();
  if (t.fin.item) { $('newI').append(pic(t.fin.item)); li.push(`New in the shop: ${O.ITEMS[t.fin.item].many}!`); } if (t.fin.friend) li.push(`A new customer has found your shop: ${NAMES[t.fin.friend]}!`); if (t.lamps) li.push(`${nn(t.lamps, 'harbour lamp')} lit, because you remembered from another day.`);
  const [k, o, r] = pick(t.sold), what = o.cmp ? 'which basket ' + NAMES[k] + ' asked about' : `what ${NAMES[k]} wanted`; li.push(`<span class="talk"><b>Talk about it:</b> can she tell you ${what}, and how she knew? “${o.say}”</span>`); $('endL').innerHTML = li.map(x => `<li>${x}</li>`).join(''); show('end'); talk('end', ...(t.fin.item ? ['new.' + t.fin.item] : t.fin.friend ? ['friend'] : []), 'g.stars');
}
let partyId = 0; function party() { // everyone at the counter, for the title and the end of the day
  const id = ++partyId, N = P ? 2 : 4; line = []; cust = pal = null; Till.clear(); Deco.decorate(); $('decor').classList.remove('busy'); noPicture(); unnum(); clearBaskets(); crowd(N).forEach((k, i) => { const j = i - (N - 1) / 2; folk(k, P ? Math.sign(j) * .80 : Math.sign(j) * (Math.abs(j) < 1 ? 1.0 : 1.98)); }); const st = O.stock(kid() || { visits: 0 }); setCrates(st.slice(-6)); $('bell').classList.remove('off', 'ready'); const b = makeBasket({ x: 0, k: 1 }); st.slice(0, 4).forEach(k => b.add(k));
  (async () => { while (id === partyId && !day) { await wait(rnd(.5, 1.4)); if (id !== partyId || day) return; const p = pick([...W.folk]); if (p) await jump(p, .16); } })().catch(() => {}); showLamps(); }
function home() { C.adopt?.(all); day?.quit?.(); day = null; inbox = null; talkId++; speaking = false; S.hush(); party(); const k = kid(); $('whoB').textContent = C.guest() ? 'Log in' : k ? 'Shopkeepers' : 'Who’s playing?'; $('whoB').hidden = C.guest() && !C.server; $('lvlB').hidden = !big(); $('catG').hidden = !k; if (k) { G.ready(k); const n = G.stars(k); $('catG').innerHTML = big() ? k.purse ? `Decorate: ${T.money(k.purse)} to spend` : 'Decorate' : n ? `Decorate <span class="stars">${'<i></i>'.repeat(Math.min(6, n))}</span>` : 'Decorate'; $('wearT').hidden = G.shown(k, 'head').length < 2; } $('lvlB').textContent = big() ? `Level ${k.level + 1}: ${T.LEVELS[k.level].name}` : ''; crew(); $('lampL').textContent = k && O.lamps(k) ? `${nn(O.lamps(k), 'harbour lamp')} lit` : ''; show('title'); }
const SIDE = k => k.mode === 'till' ? 'Work the till' : 'Listen and fetch';
function crew() { const ids = Object.keys(all.kids); $('crew').innerHTML = ''; for (const id of ids.slice(0, 5)) { const b = el('button', id === all.who ? 'now' : ''); b.setAttribute('aria-pressed', id === all.who); b.innerHTML = `${C.guest() ? '' : esc(all.kids[id].name)}<small>${SIDE(all.kids[id])}</small>`; b.onclick = () => { if (all.who === id) return; all.who = id; store(); S.tap(); home(); }; $('crew').append(b); } }
function who() { if (C.now) return; if (C.guest()) { if (!C.server) return home(); C.openLogin(); return show('login'); } $('names').innerHTML = ''; for (const id of Object.keys(all.kids)) { const b = el('button', id === all.who ? 'now' : ''); b.innerHTML = `${esc(all.kids[id].name)}<small>${SIDE(all.kids[id])}</small>`; b.onclick = () => { all.who = id; store(); S.tap(); home(); }; $('names').append(b); } $('newN').value = ''; $('newT').textContent = ''; for (const r of $('newF').querySelectorAll('input[type=radio]')) r.checked = false; show('who'); }
$('newF').onsubmit = e => { e.preventDefault(); const n = $('newN').value.trim().slice(0, 16); if (!n) return $('newN').focus(); const m = $('newF').querySelector(':checked')?.value; if (!m) return $('newT').textContent = 'Choose which side of the shop first.'; const id = 'k' + Date.now().toString(36); all.kids[id] = O.fresh(n, m); all.who = id; store(); document.activeElement?.blur(); home(); };
{ let h; const b = $('grownB'), go = () => { b.classList.add('hold'); h = setTimeout(() => { b.classList.remove('hold'); grown(); }, 1100); }, no = () => { clearTimeout(h); b.classList.remove('hold'); }; b.addEventListener('pointerdown', go); for (const x of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(x, no); b.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.repeat) grown(); }); b.addEventListener('contextmenu', e => e.preventDefault()); }
const settings = k => `<h3>Settings</h3><div class="open"><button id="muteB">${all.mute ? 'Turn sound on' : 'Turn sound off'}</button><button id="delB">${C.guest() ? 'Start again' : 'Remove ' + esc(k.name)}</button>${C.logout && !C.guest() ? '<button id="outB">Log out on this device</button>' : ''}</div><p class="small">${C.note(canSave)} No sound on an iPad? Check it isn’t on silent.</p>`;
function grownTill(k, D) {
  $('gBody').innerHTML = `<h2>${C.guest() ? 'This visit’s till' : esc(k.name) + '’s till'}</h2>${C.testing?.() ?? ''}<dl>${T.advice(k).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>
  <h3>Levels</h3><table class="skills"><tr><th>Level</th><th>So far</th><th>Last few</th><th></th></tr>${T.LEVELS.map((l, i) => { const L = k.lv[i], n = Math.round(T.progress(k, i) * 5); return `<tr><td><b>${i + 1}. ${l.name}</b><small>${l.about}</small></td><td><span class="lvl">${[0, 1, 2, 3, 4].map(j => `<i class="${j < n ? 'y' : ''}"></i>`).join('')}</span></td><td class="pips">${L ? L.last.slice(-5).map(v => `<i class="${v ? 'y' : ''}"></i>`).join('') : ''}</td><td>${i === k.level ? 'Now' : `<button data-lv="${i}">Start here</button>`}</td></tr>`; }).join('')}</table><p class="small">“Start here” moves her to any level, up or down. A level opens the next one after seven of the last eight right, with four of the last five done in her head.</p>
  <h3>Last days</h3>${D.length ? `<table class="days"><tr><th>Day</th><th>Customers</th><th>Right first time</th></tr>${D.map(([d, x]) => `<tr><td>${d}</td><td>${x[0]}</td><td>${Math.round(x[1] / x[0] * 100)}%</td></tr>`).join('')}</table>` : '<p>No visits yet.</p>'}
  <h3>How it teaches</h3><p>Shop sums are the 7+ in miniature: adding and taking away, coins and change, finding the difference, times tables, and word problems with two steps. She reads each question herself, and the till has a keypad, so there are no choices to guess from.</p><p>Help fades. First the slate asks for the working one jump at a time. Then it shows the picture and she gives the whole answer. Then it is turned over and she works it out in her head. She can turn it back whenever she likes, and that counts as helped.</p><p>Change is always counted up, from the price to the next ten and on to the money given. It is how shopkeepers do it, and it avoids most of the slips children make with £1 − 65p. Word problems get a bar picture: the whole on top, the parts underneath, and a gap for what is missing.</p><p>Sums done in her head come back after 1, 3, 7, 16 and 35 days. Remembering one on a later day lights a harbour lamp.</p><p>Every customer leaves a 5p tip, whether or not she needed help, and she spends the tips on her shop. Working out what is left over is a sum too. Real coins and a pretend shop at home will help more than extra time here.</p>
  ${settings(k)}`; $('gBody').scrollTop = 0; show('grown');
}
function grown() {
  const k = kid(); if (!k) return who(); const days = {}; for (const l of k.log) { const d = new Date(l[0]).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }), x = days[d] ??= [0, 0]; x[0]++; x[1] += l[2]; } const D = Object.entries(days).slice(-7).reverse(), missed = k.log.filter(l => !l[2] && O.byId[l[1]]).slice(-5).reverse();
  if (big()) return grownTill(k, D);
  $('gBody').innerHTML = `<h2>${C.guest() ? 'This visit’s shop' : esc(k.name) + '’s shop'}</h2>${C.testing?.() ?? ''}<dl>${O.advice(k).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>
  <h3>What she is practising</h3><table class="skills"><tr><th>Skill</th><th>Level</th><th>Last few</th><th></th></tr>${Object.entries(O.SKILLS).map(([id, [name, lv]]) => { const x = k.skills[id]; return `<tr><td><b>${name}</b><small>${x ? 'Now: ' + lv[x.lv] : 'Not met yet. Starts with: ' + lv[0]}</small></td><td><span class="lvl">${lv.map((_, i) => `<i class="${x && i <= x.lv ? 'y' : ''}"></i>`).join('')}</span></td><td class="pips">${x ? x.last.slice(-5).map(v => `<i class="${v ? 'y' : ''}"></i>`).join('') : ''}</td><td><button data-only="${id}">Just this</button></td></tr>`; }).join('')}</table><p class="small">Green dots were right first time, however long she took. “Just this” opens the shop with six customers who all practise that one skill.</p>
  ${missed.length ? `<h3>Worth asking again, away from the screen</h3><ul>${missed.map(l => `<li>${esc(O.byId[l[1]].say)}</li>`).join('')}</ul>` : ''}
  <h3>Last days</h3>${D.length ? `<table class="days"><tr><th>Day</th><th>Customers</th><th>Right first time</th></tr>${D.map(([d, x]) => `<tr><td>${d}</td><td>${x[0]}</td><td>${Math.round(x[1] / x[0] * 100)}%</td></tr>`).join('')}</table>` : '<p>No visits yet.</p>'}
  <h3>How it teaches</h3><p>Every order is spoken, so she has to listen, hold it in mind and act on it. She answers only by tapping, and the game never listens to her. When there is more than one thing to fetch she decides for herself when it is ready and rings the bell, because knowing when to stop is the part of counting that matters most.</p><p>Each skill moves up a level after two right first time, and down after two misses. A wrong basket is counted aloud with her, then she mends it. If she is stuck, the order is said again, and after that a picture helps. Skills are mixed so that she has to listen to each one afresh.</p><p>A visit is six customers, about five minutes. One or two a day is plenty. Afterwards, ask her to tell you what a customer wanted and how she knew: explaining it aloud is good practice that a screen can’t give.</p>
  ${settings(k)}`; $('gBody').scrollTop = 0; show('grown');
}
$('gBody').onclick = e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.lv) { const k = kid(); k.level = +b.dataset.lv; k.open = Math.max(k.open, k.level); store(); S.tap(); return grown(); } if (b.dataset.only) { S.tap(); return open(b.dataset.only); } if (b.id === 'muteB') { all.mute = !all.mute; S.mute(all.mute); store(); grown(); } if (b.id === 'outB') { b.disabled = true; b.textContent = 'Logging out…'; C.logout(); } if (b.id === 'delB') { if (!b.dataset.sure) { b.dataset.sure = 1; b.textContent = 'Tap again to remove for good'; return; } if (C.guest()) all.kids[all.who] = O.fresh('Guest', kid().mode); else { delete all.kids[all.who]; (all.gone ??= {})[all.who] = 1; all.who = Object.keys(all.kids)[0] || null; } store(); home(); } };
for (const b of document.querySelectorAll('[data-go]')) b.addEventListener('click', () => { S.tap(); ({ open: () => open(), home: () => C.now && /play|end/.test(document.body.dataset.at) ? C.toHarbour() : home(), who, levels: () => Till.board(() => open()), cat: () => Deco.catalogue(home) })[b.dataset.go](); });
$('sayB').onclick = () => { idleAt = clock; talk(...again); }; for (const x of ['pointerdown', 'pointerup', 'touchend', 'click', 'keydown']) addEventListener(x, S.wake, { passive: true, capture: true });
document.body.addEventListener('scroll', () => { document.body.scrollTop = document.body.scrollLeft = 0; }); for (const x of ['gesturestart', 'dblclick']) document.addEventListener(x, e => e.preventDefault()); document.addEventListener('touchmove', e => { if (!e.target.closest?.('.scroll')) e.preventDefault(); }, { passive: false });

keyboard(() => { const a = document.body.dataset.at; return a === 'play' || a === 'open' ? document.body : ['title', 'pay'].includes(a) ? $(a) : null; });
addEventListener('pageshow', e => { if (e.persisted && C.hub) location.reload(); }); // somebody else may be playing by now

// ---------- start ----------
let slow = 0, seen = 0, lastT = 0; const tick = dt => { clock += dt; step(dt); if (cust && !cust.air) { cust.squash = speaking ? .022 * Math.sin(clock * 15) + .012 * Math.sin(clock * 9.3) : 0; cust.yaw += ((speaking ? .10 * Math.sin(clock * 2.3) : 0) - cust.yaw) * Math.min(1, dt * 5) * (cust.air ? 0 : 1); } if (inbox && !speaking && clock - idleAt > (big() ? SLOW : IDLE)[Math.min(idleN, 2)]) post({ t: 'idle' }); };
const start = async d => {
  if (C.hub && !C.now) return C.toHarbour(); if (C.now) document.body.classList.add('hub');
  if (!canSave && d?.all) all = d.all; S.mute(all.mute); try { W = await makeWorld($('view'), k => $('bar').style.width = k * 100 + '%'); } catch (e) { console.warn(e); $('loadT').textContent = 'The harbour could not be drawn here. Close other tabs and open the shop again.'; return; }
  V3 = W.V3; Wear = makeWear(W); W.boats[1].g.visible = false; layout(); addEventListener('resize', () => { clearTimeout(start.t); start.t = setTimeout(() => { layout(); if (!day) party(); else line.forEach((p, i) => p.pos.x = queueX(i)); }, 120); }); kid() || C.guest() ? home() : (home(), who());
  for (const k of O.STOCK) { pic(k); pic('c_' + k); }
  if (Q.has('hold')) { window.game = { W, O, T, G, Till, Deco, S, show, step: (n, dt = 1 / 60) => { for (let i = 0; i < n; i++) tick(dt); }, draw: (dt = 1 / 60) => W.frame(dt), all, kid, open, home, serve: (id, k) => {}, get day() { return day; }, get waiting() { return !!inbox; }, get baskets() { return baskets; }, get shown() { return shown; } }; window.ready = true; return; }
  const loop = t => { requestAnimationFrame(loop); const raw = (t - lastT) / 1000 || .016, dt = Math.min(.05, raw); lastT = t; if (document.hidden) return; tick(dt); W.frame(dt); if (raw < .2) { seen++; if (raw > .024) slow++; if (seen > 150) { if (slow / seen > .35 && quality > .6) { quality = Math.max(.6, quality - .14); layout(); if (quality < .75) W.thin(); } seen = slow = 0; } } };
  requestAnimationFrame(loop); setTimeout(() => { document.body.classList.add('up'); window.ready = true; S.loadVoice(); }, 60);
};
C.join(() => all, newer, () => { keep(); if (W) all.who || C.guest() ? home() : who(); });
const hot = self.claude?.hot; hot?.ready ? hot.ready(start) : start(hot?.data ?? {});
