// The harbour: one front page, one table, and all the games played on it. Each game lives in games/ and says what to
// ask; this file does the rest: the scene, the voice, taps, levels, saving and the pages for grown-ups.
import { makeWorld } from './world.js';
import * as R from './record.js';
import * as S from './sound.js';
import * as C from './saves.js';
import { GAMES, ELSEWHERE, CORE } from './games/index.js';
const $ = id => document.getElementById(id), Q = new URLSearchParams(location.search), rnd = (a, b) => a + Math.random() * (b - a), pick = a => a[Math.random() * a.length | 0], el = (t, c = '', h) => { const e = document.createElement(t); e.className = c; if (h != null) e.innerHTML = h; return e; }, esc = t => String(t).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, FAST = +Q.get('fast') || 1, HOLD = Q.has('hold');
const shuffle = a => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };

// ---------- saving ----------
let all = { who: null, kids: {}, mute: false }, canSave = true; try { all = { ...all, ...C.read() }; } catch { canSave = false; }
const keep = () => { try { C.write(all); } catch { canSave = false; } }, store = () => { if (kid()) kid().at = Date.now(); keep(); C.push(); }, kid = () => all.kids[all.who];
const newer = () => { keep(); const at = document.body.dataset.at; if (trip) return; if (at === 'home') home(); else if (at === 'who' && !$('newN').value) kid() ? home() : who(); };

// ---------- time ----------
let W, V3, clock = 0, tweens = [], trip = null; class Stop extends Error {}
const ease = t => t * t * (3 - 2 * t), move = (d, f) => new Promise((ok, no) => tweens.push({ t: 0, d: Math.max(d / FAST, .001), f, ok, no, trip })), wait = s => move(s, () => {});
const step = dt => { const T = tweens; tweens = []; for (const a of T) { if (a.trip && a.trip !== trip) { a.no(new Stop()); continue; } a.t += dt; const k = Math.min(1, a.t / a.d); a.f(k); k < 1 ? tweens.push(a) : a.ok(); } }, quiet = p => p.catch(e => { if (!(e instanceof Stop)) throw e; });

// ---------- the scene: harbour behind, table in front ----------
let P, s, quality = +Q.get('q') || 1, T = {}, game = null; const jy = .635, CZ = 2.5;
function layout() {
  const w = innerWidth, h = innerHeight, share = game?.table?.(w / h < 1.02) ?? .52; P = w / h < 1.02; const top = h * (1 - share), foot = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--b')) || 0; T = { P, w, h, top, x: w * .025, y: top + (h - top) * .07, W: w * .95, H: (h - top) * .80 - foot, cx: w / 2, get cy() { return this.y + this.H / 2; } }; T.u = Math.min(T.W / 8, T.H / 2.6);
  const tb = $('table'); tb.style.top = top + 'px'; tb.style.backgroundSize = `${Math.max(w + 4, (h - top) * 2.6)}px ${(h - top) * 1.0 / TABLE[1]}px`; tb.style.backgroundPositionY = -(h - top) / TABLE[1] * TABLE[0] + 'px';
  if (!W) return; const D = 7, sign = $('ask').offsetTop + $('ask').offsetHeight || h * .14, room = top - Math.min(sign, h * .24); s = Math.min(room * .98 / 1.2, w * .30); const fov = 2 * Math.atan(h / (2 * D * s)) * 180 / Math.PI, eye = jy + 1.32, feet = top + .06 * s, hz = feet - 1.32 * s, at = z => s * D / (CZ + D - z), lz = -3.6, half = w / 2 / at(lz);
  W.setLayout({ fov, cam: [0, eye, CZ + D], look: [0, eye, 0], shift: .5 - hz / h, boats: [[P ? 2.4 : 3.7, 0, -8.5], [0, 0, -400]], lights: [half * .97, eye + (hz - h * .05) / at(lz), lz], span: 6, sunZ: 2, props: { luggage: null, buoy: [P ? -2.2 : -5, 0, -9.5], ring: null }, jettyX: 0, isle: [w / 2 / at(-34) * -.62, .6], mist: [] }, w, h, Math.min(devicePixelRatio || 1, 2) * quality);
}
const TABLE = [.10, .855]; // where the planks start in the picture, and how much of it is used
const folk = [], NAMES = { rabbit: 'Rabbit', fox: 'Fox', bear: 'Bear', penguin: 'Penguin', duck: 'Duckling', panda: 'Panda', cat: 'Kitten', koala: 'Koala' }, KINDS = Object.keys(NAMES);
const person = (kind, x, o = {}) => { const p = { kind, pos: new V3(x, jy, CZ), phase: rnd(0, 6), yaw: 0, size: 1, ...o }; W.folk.add(p); folk.push(p); return p; }, nobody = () => { W?.folk.clear(); folk.length = 0; };
const trot = async (p, x, d = .8) => { const a = p.pos.x, dir = Math.sign(x - a); await move(d, k => { p.pos.x = a + (x - a) * ease(k); p.pos.y = jy + Math.abs(Math.sin(k * d * 8)) * .11 * Math.sin(k * Math.PI); p.floor = jy; p.yaw = dir * .75 * Math.sin(Math.min(1, k * 1.15) * Math.PI) ** .5 || 0; }); p.pos.y = jy; p.yaw = 0; };
const jump = (p, h = .2, d = .4) => move(d, k => { p.pos.y = jy + h * 4 * k * (1 - k); p.floor = jy; p.air = Math.sin(k * Math.PI) * .6; p.squash = -.07 * Math.sin(k * Math.PI); }).then(() => { p.pos.y = jy; p.air = 0; p.squash = 0; });

// ---------- things on the table ----------
const things = $('things'), pic = k => { const i = new Image(); i.src = `./art/${k}.webp`; i.alt = ''; i.draggable = false; return i; };
const tapOn = (b, f) => { b.addEventListener('pointerdown', e => { e.preventDefault(); f(); }); b.addEventListener('click', e => { if (!e.detail) f(); }); };
/** A thing at x,y (its middle), z across. `k` is a picture's name, or an element of your own. */
function item(k, x, y, z, o = {}) {
  const own = typeof k !== 'string', e = el(o.tap === false ? 'div' : 'button', `it ${o.tap === false ? 'still' : 'press'} ${o.cls || ''}`); e.append(own ? k : pic(k)); if (o.far) e.classList.add('far'); if (o.label) e.setAttribute('aria-label', o.label); if (o.i != null) e.style.zIndex = o.i; (o.in || things).append(e);
  const it = { k: o.key ?? (own ? null : k), e, x, y, z, zh: o.h || z, ...o.data, to(x, y, z = it.z, ms) { it.x = x; it.y = y; if (z !== it.z) { it.zh *= z / it.z; it.z = z; } if (ms != null) e.style.transitionDuration = ms + 'ms'; set(); return new Promise(r => setTimeout(r, HOLD ? 1 : ms ?? 400)); }, cls(c, on = true) { e.classList.toggle(c, on); return it; }, wob() { e.classList.remove('wob'); void e.offsetWidth; e.classList.add('wob'); }, hop() { e.classList.remove('hop'); void e.offsetWidth; e.classList.add('hop'); }, gone() { e.classList.add('far'); setTimeout(() => e.remove(), 350); } };
  const set = () => { e.style.left = it.x + 'px'; e.style.top = it.y + 'px'; e.style.width = it.z + 'px'; e.style.height = it.zh + 'px'; }; set(); if (o.tap !== false) tapOn(e, () => post({ t: o.t || 'tap', it })); return it;
}
const box = (c, x, y, w, h, html) => { const e = el('div', c, html); Object.assign(e.style, { left: x + 'px', top: y + 'px', width: w + 'px', height: h + 'px' }); e.style.pointerEvents = 'none'; things.append(e); return e; };
const row = (n, y, z, gap = 1.12, w = T.W) => { const g = Math.min(z * gap, w / n), k = Math.min(z, g / gap * 1); return Array.from({ length: n }, (_, i) => [T.cx + (i - (n - 1) / 2) * g, y, k]); };
const wipe = () => { things.replaceChildren(); $('fly').replaceChildren(); };

// ---------- voice and taps ----------
let talkId = 0, speaking = false, talker = null, again = []; async function talk(...v) { const id = ++talkId; for (const k of v.flat()) { if (!k) continue; speaking = true; await S.say(k); if (id !== talkId) return; } speaking = false; }
const sayWait = async (keys, max) => { keys = [keys].flat().filter(Boolean); const t = trip; await Promise.race([talk(...keys), wait(max ?? 3.2 * keys.length + 2)]); if (t !== trip) throw new Stop(); };
const ask = (text, ...keys) => { $('ask').textContent = text; again = keys.flat(); return talk(...again); }, write = t => { $('ask').textContent = t; };
let inbox = null, idleAt = 0, idleN = 0; const post = e => { if (!inbox) return; const f = inbox; inbox = null; idleAt = clock; f(e); };
const next = () => new Promise((ok, no) => { const t = trip; inbox = ok; t.quit = () => { inbox = null; no(new Stop()); }; }), fresh = () => { idleAt = clock; idleN = 0; };
/** Wait for the right thing to be tapped. The first miss wobbles, the second fades it, the third shows the answer. */
async function choose(list, right, o = {}) {
  let miss = 0, ms = 0, given; const t0 = clock, yes = typeof right === 'function' ? right : it => it.k === right; fresh(); h.now = { list, yes };
  for (;;) { const e = await next(); if (e.t === 'idle') { idleAt = clock; idleN++; if (idleN > 2) list.find(yes)?.cls('glow'); talk(...again); continue; } if (e.t !== 'tap' || !list.includes(e.it)) continue; const it = e.it; if (given === undefined) { given = it.k; ms = (clock - t0) * 1000; }
    if (yes(it)) { list.forEach(i => i.cls('glow', false)); S.chime(); it.hop(); return { ok: !miss, ms, given, it }; }
    miss++; S.soft(); it.wob(); if (o.wrong) await o.wrong(it, miss); if (miss > 1 || o.fade) it.cls('dim'); if (miss > 2) list.find(yes)?.cls('glow'); if (!o.wrong) talk(pick(['c.not0', 'c.not1']), ...again); fresh(); }
}
const h = { S, still: () => { again = []; }, get T() { return T; }, get P() { return P; }, get s() { return s; }, get level() { return trip?.q?.lv ?? 0; }, el, pic, item, box, row, wipe, pick, rnd, shuffle, wait, move, ease, ask, write, talk, sayWait, choose, next, post, fresh, tapOn, person, nobody, trot, jump, quiet, NAMES, KINDS, clock: () => clock, folk, things, lead: p => { talker = p; }, get x2s() { return x => T.w / 2 + x * s; }, get s2x() { return x => (x - T.w / 2) / s; } };

// ---------- one trip through a game ----------
const show = a => { document.body.dataset.at = a; for (const p of document.querySelectorAll('.panel')) p.inert = p.id !== a; $('harbour').inert = a !== 'home'; }, nn = (n, a, b = a + 's') => `${n} ${n === 1 ? a : b}`;
const dots = i => $('dots').innerHTML = trip.plan.map((_, k) => `<li class="${trip.res[k] === 2 ? 'yes' : trip.res[k] ? 'help' : k === i ? 'now' : ''}"></li>`).join('');
const showLamps = () => { const n = kid() ? R.lamps(kid()) : 0; for (let i = 0; i < W.NB; i++) W.setLit(i, n > i ? 1 + Math.floor((n - 1 - i) / W.NB) : 0); };
let making = null; const scene = () => making ??= (async () => { $('load').hidden = false; W = await makeWorld($('view'), k => $('bar').style.width = k * 100 + '%'); V3 = W.V3; W.boats[1].g.visible = false; document.body.classList.add('up'); })();
async function open(id) {
  const g = GAMES.find(x => x.id === id), e = ELSEWHERE.find(x => x.id === id); if (e) { C.handOver(e.id, kid()?.name); location.href = e.href; return; } if (!g) return; if (!kid()) return who(); S.wake(); trip?.quit?.(); S.loadVoice(); S.loadVoice(g.id);
  document.body.classList.remove('up'); $('loadN').textContent = g.name; if (!W) { $('load').hidden = false; try { await scene(); } catch (x) { console.warn(x); making = null; $('loadT').textContent = 'The harbour could not be drawn here. Close other tabs and try again.'; return; } } document.body.classList.add('up'); $('load').hidden = true;
  game = g; wipe(); nobody(); $('ask').textContent = g.name; show('play'); layout(); const rec = R.of(kid(), g.id), me = trip = { res: [], lamps: 0, done: [], plan: self.testPlan || R.plan(rec, g) }; showLamps(); tweens = []; talker = null;
  try { if (g.start) await g.start(h, rec); for (let i = 0; i < me.plan.length; i++) { const q = me.q = me.plan[i]; dots(i); wipe(); const r = await g.play(q, h); if (trip !== me) return; const c = R.record(rec, q, r.ok, r.ms, r.given); store(); me.res[i] = r.ok ? 2 : 1; me.lamps += c.lamp; me.done.push(q); dots(i); for (const p of folk) quiet(jump(p)); if (!r.praised) await sayWait([r.say || 'c.yes' + (Math.random() * 6 | 0)], 2.5); if (c.lamp) { S.lamp(); showLamps(); await sayWait(['c.lamp'], 3); } await wait(.2); if (trip !== me) return; } me.fin = R.finish(rec, g.LEVELS.length); store(); finish(me, g, rec); }
  catch (x) { if (!(x instanceof Stop)) throw x; }
}
function finish(t, g, rec) {
  trip = null; wipe(); nobody(); shuffle(KINDS).slice(0, P ? 3 : 5).forEach((k, i, a) => person(k, (i - (a.length - 1) / 2) * 1.02)); quiet((async () => { while (!trip && document.body.dataset.at === 'end') { await wait(rnd(.4, 1)); if (folk.length) await jump(pick(folk)); } })());
  const n = t.res.filter(x => x === 2).length, li = [`${n} of ${t.res.length} right first time.`]; if (t.fin.next) li.unshift(`Next level: ${g.LEVELS[rec.level].name}.`); if (t.lamps) li.push(`${nn(t.lamps, 'harbour lamp')} lit, because you remembered from another day.`); if (g.chat) li.push(`<span class="talk"><b>Talk about it:</b> ${pick(g.chat)}</span>`);
  $('endH').textContent = t.fin.next ? 'You’re ready for harder ones!' : 'Well done!'; $('endL').innerHTML = li.map(x => `<li>${x}</li>`).join(''); $('againB').onclick = () => { S.tap(); open(g.id); }; S.chime(); show('end'); talk(t.fin.next ? 'c.up' : 'c.end');
}
// ---------- the front page and the others ----------
function home() { trip?.quit?.(); trip = null; inbox = null; talkId++; S.hush(); wipe(); const k = kid(), done = id => k?.games[id]?.trips; $('whoB').textContent = C.guest() ? 'Log in' : 'Who’s playing?'; $('whoB').hidden = C.guest() && !C.server; crew(); $('lampL').textContent = k && R.lamps(k) ? `${nn(R.lamps(k), 'harbour lamp')} lit` : '';
  $('cards').replaceChildren(...[...GAMES, ...ELSEWHERE].map(g => { const b = el('button', 'card', `<span class="shot" style="background-image:url(./art/card_${g.id}.webp)"></span><span><b>${g.name}</b><small>${g.about}</small></span>${g.fresh && !done(g.id) && !g.href ? '<i class="new">New</i>' : ''}`); b.onclick = () => { S.wake(); S.tap(); S.loadVoice(); talk('t.' + g.id); open(g.id); }; return b; })); show('home'); }
function crew() { const ids = C.guest() ? [] : Object.keys(all.kids); $('crew').replaceChildren(...ids.slice(0, 5).map(id => { const b = el('button', id === all.who ? 'now' : ''); b.textContent = all.kids[id].name; b.setAttribute('aria-pressed', id === all.who); b.onclick = () => { all.who = id; keep(); S.tap(); home(); }; return b; })); }
function who() { if (C.guest()) { if (!C.server) return home(); C.openLogin(); return show('login'); } $('names').replaceChildren(...Object.keys(all.kids).map(id => { const b = el('button', id === all.who ? 'now' : ''); b.textContent = all.kids[id].name; b.onclick = () => { all.who = id; keep(); S.tap(); home(); }; return b; })); $('newN').value = ''; show('who'); }
$('newF').onsubmit = e => { e.preventDefault(); const n = $('newN').value.trim().slice(0, 16); if (!n) return $('newN').focus(); const id = 'k' + Date.now().toString(36); all.kids[id] = R.fresh(n); all.who = id; store(); document.activeElement?.blur(); home(); };
{ let t; const b = $('grownB'), go = () => { b.classList.add('hold'); t = setTimeout(() => { b.classList.remove('hold'); grown(); }, 1100); }, no = () => { clearTimeout(t); b.classList.remove('hold'); }; b.addEventListener('pointerdown', go); for (const x of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(x, no); b.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.repeat) grown(); }); b.addEventListener('contextmenu', e => e.preventDefault()); }
function grown() {
  const k = kid(); if (!k) return who(); const days = {}; for (const [id, g] of Object.entries(k.games)) for (const l of g.log) { const d = new Date(l[0]).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }), x = days[d] ??= { t: l[0], n: 0, ok: 0, g: new Set() }; x.n++; x.ok += l[2]; x.g.add(GAMES.find(y => y.id === id)?.name); } const D = Object.entries(days).sort((a, b) => b[1].t - a[1].t).slice(0, 7);
  $('gBody').innerHTML = `<h2>${C.guest() ? 'This visit' : esc(k.name) + '’s games'}</h2><p>A few minutes a day is plenty. Pick the games she enjoys, and stop while she still wants more. Everything here is practice; none of it is a test.</p>
  <table class="lv"><tr><th>Game</th><th>Last few</th><th>Level</th></tr>${GAMES.map(g => { const r = k.games[g.id], last = r ? r.log.slice(-6) : []; return `<tr><td><b>${g.name}</b><small>${g.why}</small></td><td class="pips">${last.map(l => `<i class="${l[2] ? 'y' : ''}"></i>`).join('') || 'Not yet'}</td><td><select data-g="${g.id}" aria-label="Level for ${g.name}">${g.LEVELS.map((l, i) => `<option value="${i}" ${i === (r?.level || 0) ? 'selected' : ''}>${i + 1}. ${l.name}</option>`).join('')}</select></td></tr>`; }).join('')}</table><p class="small">Green dots were right first time. The level goes up by itself when five of the last six are right, or you can choose it here. Ferry and Harbour Shop keep their own pages.</p>
  <h3>Away from the screen</h3><dl>${GAMES.map(g => `<dt>${g.name}</dt><dd>${g.away}</dd>`).join('')}</dl>
  <h3>Last days</h3>${D.length ? `<table class="days"><tr><th>Day</th><th>Questions</th><th>Right first time</th><th>Games</th></tr>${D.map(([d, x]) => `<tr><td>${d}</td><td>${x.n}</td><td>${Math.round(x.ok / x.n * 100)}%</td><td>${[...x.g].filter(Boolean).join(', ')}</td></tr>`).join('')}</table>` : '<p>Nothing yet.</p>'}
  <h3>Settings</h3><div class="open"><button id="muteB">${all.mute ? 'Turn sound on' : 'Turn sound off'}</button><button id="delB">${C.guest() ? 'Start again' : 'Remove ' + esc(k.name)}</button>${C.logout && !C.guest() ? '<button id="outB">Log out on this device</button>' : ''}</div><p class="small">${C.note(canSave)}</p>`; $('gBody').scrollTop = 0; show('grown');
}
$('gBody').onchange = e => { const g = e.target.dataset.g; if (!g) return; const r = R.of(kid(), g); r.level = +e.target.value; r.open = Math.max(r.open, r.level); store(); };
$('gBody').onclick = e => { const b = e.target.closest('button'); if (!b) return; if (b.id === 'muteB') { all.mute = !all.mute; S.mute(all.mute); keep(); grown(); } if (b.id === 'outB') { b.disabled = true; b.textContent = 'Logging out…'; C.logout(); } if (b.id === 'delB') { if (!b.dataset.sure) { b.dataset.sure = 1; b.textContent = 'Tap again to remove for good'; return; } if (C.guest()) all.kids[all.who] = R.fresh('Guest'); else { delete all.kids[all.who]; (all.gone ??= {})[all.who] = 1; all.who = Object.keys(all.kids)[0] || null; } store(); home(); } };
for (const b of document.querySelectorAll('[data-go]')) b.addEventListener('click', () => { S.tap(); ({ home, who })[b.dataset.go]?.(); });
$('sayB').onclick = () => { idleAt = clock; talk(...again); }; for (const x of ['pointerdown', 'pointerup', 'touchend', 'click', 'keydown']) addEventListener(x, S.wake, { passive: true, capture: true });
document.body.addEventListener('scroll', () => { document.body.scrollTop = document.body.scrollLeft = 0; }); for (const x of ['gesturestart', 'dblclick']) document.addEventListener(x, e => e.preventDefault()); document.addEventListener('touchmove', e => { if (!e.target.closest?.('.scroll')) e.preventDefault(); }, { passive: false });
let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (!W) return; layout(); if (trip) { const g = game; quiet((async () => { const me = trip, i = me.res.length; me.quit?.(); open(g.id); })()); } }, 250); }); // turning the iPad starts the round again, laid out to fit

// ---------- start ----------
const tick = dt => { clock += dt; step(dt); if (talker && !talker.air) { talker.squash = speaking ? .022 * Math.sin(clock * 15) + .012 * Math.sin(clock * 9.3) : 0; } if (inbox && !speaking && clock - idleAt > (idleN ? 18 : 13)) post({ t: 'idle' }); };
S.mute(all.mute); let slow = 0, seen = 0, lastT = 0; const loop = t => { requestAnimationFrame(loop); const raw = (t - lastT) / 1000 || .016, dt = Math.min(.05, raw); lastT = t; if (document.hidden) return; tick(dt); const at = document.body.dataset.at; if (!W || (at !== 'play' && at !== 'end')) return; W.frame(dt); if (raw < .2) { seen++; if (raw > .024) slow++; if (seen > 150) { if (slow / seen > .35 && quality > .6) { quality = Math.max(.6, quality - .14); if (quality < .75) W.thin(); W.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2) * quality); } seen = slow = 0; } } };
if (HOLD) window.game = { R, GAMES, all, open, home, kid, post, h, step: (n, dt = 1 / 60) => { for (let i = 0; i < n; i++) tick(dt); }, draw: (dt = 1 / 60) => W?.frame(dt), get W() { return W; }, get trip() { return trip; }, get waiting() { return !!inbox; } }; else requestAnimationFrame(loop);
home(); C.join(() => all, newer, () => { keep(); all.who || C.guest() ? home() : who(); }); if (!kid() && !C.guest()) who(); setTimeout(() => S.loadVoice(), 400); window.ready = true;
