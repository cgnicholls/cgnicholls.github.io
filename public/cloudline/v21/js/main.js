// Cloudline: start-up, the frame loop, the camera, input, and what happens when a run ends.
import * as THREE from '../lib/three.module.min.js';
import { load, A } from './assets.js';
import { World } from './world.js';
import { Post } from './post.js';
import { Unicorn } from './uni.js';
import { Run, Bot, PACE } from './logic.js';
import { Sound } from './sound.js';
import { UI } from './ui.js';
import { Fx } from './fx.js';
import { Trail } from './trail.js';
import { ask3d, note, tries, retry, pulse, arrived, machine } from './gl.js';
import { slowly, without } from './careful.js';
import { Knows, RIBS } from './knows.js';
import { Pace } from './pace.js';
import { thrifty, spare } from './gpu.js';
import { Dresser } from './dresser.js';
import { Wardrobe, Riders } from './wardrobe.js';
import { outfit, attire, reward, stars, won, gain, steed, points, level as rank, levelOf, news as arrivals, look as look_ } from './outfit.js';
import { early } from './rider.js';
import { MOODS, mood } from './moods.js';
import * as saves from './saves.js';
import { Home } from './home.js';
import { Mirror } from './mirror.js';
import { strength } from './speed.js';
import { LANE, ROOF, PITCH, SUNS, VALLEY, HALLS, CAVE, DUSK, VEIL, clamp, lerp, damp, smooth } from './config.js';

const store = { get(k, d) { try { const v = localStorage.getItem('cloudline.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } }, set(k, v) { try { localStorage.setItem('cloudline.' + k, JSON.stringify(v)); } catch { /* private mode: nothing is kept */ } } };
const query = new URLSearchParams(location.search), ipad = navigator.maxTouchPoints > 1 && (/mac|ipad/i.test(navigator.platform || '') || /iPad/.test(navigator.userAgent)) && !/iPhone/.test(navigator.userAgent), coarse = matchMedia('(pointer: coarse)').matches || ipad, calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const V3 = THREE.Vector3, V2 = THREE.Vector2, stage = document.getElementById('stage'); let canvas = document.getElementById('view');
const ui = new UI({ coarse }), sound = new Sound();

// --- how much this machine can draw ------------------------------------------------------------------------
const TIERS = {
  low: { lite: 1, texSize: 512, cardSize: 512, aniso: 2, shadow: 1024, shadowFar: 44, hq: 0, line: [170, 350], wall: 60, mbTaps: 6, msaa: 0, px: .50e6, out: 1.0e6, kin: 1 },
  medium: { lite: 1, texSize: 512, cardSize: 1024, aniso: 4, shadow: 1536, shadowFar: 60, hq: 0, line: [220, 418], wall: 100, mbTaps: 8, msaa: 2, px: .96e6, out: 2.2e6, kin: 2 },
  tablet: { leafShadow: 1, texSize: 1024, cardSize: 1024, aniso: 8, shadow: 2048, shadowFar: 66, hq: 0, line: [230, 418], wall: 115, mbTaps: 8, msaa: 4, px: 2.0e6, out: 3.7e6, kin: 3 },
  high: { leafShadow: 1, texSize: 1024, cardSize: 1024, aniso: 8, shadow: 2048, shadowFar: 72, hq: 1, line: [230, 418], wall: 130, mbTaps: 10, msaa: 4, px: 2.3e6, out: 3.7e6, kin: 4, mirror: 1, air: 18 },
  ultra: { leafShadow: 1, texSize: 1024, cardSize: 1024, aniso: 16, shadow: 3072, shadowFar: 80, hq: 1, line: [230, 418], wall: 190, mbTaps: 14, msaa: 4, px: 4.2e6, out: 5.2e6, kin: 6, mirror: 1, air: 32, near: 1 },
  // for the strongest laptops and desktops: every dot of the screen, the near makes throughout, glass that mirrors the world (fine.js)
  max: { leafShadow: 1, texSize: 1024, cardSize: 2048, aniso: 16, shadow: 4096, shadowFar: 80, hq: 1, line: [230, 418], wall: 190, mbTaps: 18, msaa: 4, px: 8.4e6, out: 8.4e6, kin: 9, mirror: 1, air: 44, near: 1, fine: 1 },
};
function guess(gl) {
  let name = ''; try { const e = gl.getExtension('WEBGL_debug_renderer_info'); name = String(gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER)); } catch { /* not told */ }
  if (/swiftshader|llvmpipe|software|basic render/i.test(name)) return 'low'; if (ipad) return gl.getExtension('WEBGL_compressed_texture_s3tc') ? 'high' : 'tablet'; /* only iPads with a Mac's chip know that kind of picture */ if (coarse && Math.min(screen.width, screen.height) >= 700 && !/adreno \(tm\) [3-6]|mali-[t4]|mali-g[57]|powervr/i.test(name)) return 'tablet'; if (coarse || Math.min(screen.width, screen.height) < 700) return /adreno \(tm\) [3-5]|mali-[t4]|powervr/i.test(name) ? 'low' : 'medium';
  if (/apple m\d+ (max|ultra)|rtx (3090|40[89]0|50[89]0)|rx (7900|90[789]0)/i.test(name)) return 'max';
  if (/rtx (30[789]|40|50)|rx (69|7[89]|90)|apple m\d+ pro/i.test(name)) return 'ultra';
  if (/apple gpu/i.test(name)) { const z = store.get('strength', null), v = z && z[0] === 1 ? z[1] : strength(gl); if (!(z && z[0] === 1)) store.set('strength', [1, +v.toFixed(2)]); return v > 8 ? 'max' : v > 4.2 ? 'ultra' : 'high'; } // Safari does not say which chip it is, so try it out, once
  return /intel|uhd|iris|vega [3-9]\b/i.test(name) && !/arc/i.test(name) ? 'medium' : 'high';
}

const pace = new Pace(); let r, q, tier, world, post, runner, fx, trail, main, cam; const res = { w: 0, h: 0, fw: 0, fh: 0, scale: 1, cssW: 1, cssH: 1 };
function targets() { // make the buffers for this window, once, at full size
  const b = stage.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 3), W = Math.max(64, b.width), H = Math.max(64, b.height); res.cssW = W; res.cssH = H; ui.size(W, H);
  const size = px => { const k = Math.min(1, Math.sqrt(px / (W * H * dpr * dpr))); return [Math.max(64, Math.round(W * dpr * k)) & ~1, Math.max(64, Math.round(H * dpr * k)) & ~1]; }, [cw, ch] = size(q.px), [ow, oh] = size(Math.max(q.px, q.out)); if (canvas.width !== ow || canvas.height !== oh) r.setSize(ow, oh, false);
  if (cw !== res.fw || ch !== res.fh || main.samples !== q.msaa) { res.fw = cw; res.fh = ch; main.samples = q.msaa; main.dispose(); main.setSize(cw, ch); post.size(cw, ch); } rescale();
}
function rescale() { // a lower resolution only uses a corner of the same buffers: nothing is rebuilt, so nothing stutters
  const w = res.w = Math.max(64, Math.round(res.fw * res.scale)) & ~1, h = res.h = Math.max(64, Math.round(res.fh * res.scale)) & ~1; main.viewport.set(0, 0, w, h); post.region(w, h); world.U.uInvRes.value.set(1 / w, 1 / h);
}

// --- the state of play -------------------------------------------------------------------------------------
let played = false, state = 'load', paused = false, run, bot, origin = 0, time = 0, dead = null, introT = 9, resume = 1, slow = 1, shown = 0, kids = false, dresser, home = null;
const rig = { x: 0, y: 0, vy: 0, kick: 0, kv: 0, roll: 0, pitch: 0, s: 0, back: 4.4, up: 2.6, dip: 0, fov: 60, look: 0, hop: 0, hopT: 9, hopD: 0, shake: 0, lx: 0, ly: 0, ls: 0, side: 1, duck: 0 };
const fly = [], look = { dof: 0, mb: 0, bloom: .10, rays: 0, vig: .55, sat: 1.05, con: .5, expo: .95, fade: 0, gn: .013, hurt: 0, lift: new V3(), gain: new V3(1, 1, 1), gam: new V3(1, 1, 1), sun: new V2(), foe: new V2(), lat: new V2(), foc: new V2(.15, .06), beam: null, time: 0 };
// exposure and tint for each place: blossom valley, cloud halls, crystal cave, sunset isles, the veil
const GRADE = [{ expo: .47, bloom: .055, sat: 1.18, con: .50, tint: [1.0, 1.0, .99] }, { expo: .42, bloom: .05, sat: 1.18, con: .54, tint: [1.0, 1.0, 1.0] }, { expo: .80, bloom: .22, sat: 1.12, con: .46, tint: [1.0, .985, 1.02] }, { expo: .43, bloom: .09, sat: 1.13, con: .48, tint: [1.0, .995, 1.0] }, { expo: .45, bloom: .05, sat: 1.10, con: .38, tint: [1.0, 1.0, 1.0] }];
const placeAt = s => run.line.seg.find(g => s < g.s1) || run.line.seg[run.line.seg.length - 1] || { type: VALLEY, lap: 0 }, typeAt = s => placeAt(s).type;

function reset(r0) { home?.leave(); run = r0; origin = 0; dead = null; slow = 1; fly.length = 0; shown = 0; fx.clear(); trail.clear(); runner.mode = 'run'; runner.blend = 0; runner.phase = .1; runner.lean = runner.yaw = runner.pitch = runner.bend = 0; runner.fresh = true; runner.visible = true; Object.assign(rig, { x: 0, y: 0, vy: 0, kick: 0, kv: 0, roll: 0, dip: 0, hop: 0, hopT: 9, shake: 0 }); look.hurt = 0; ui.coins(0, true); ui.stars(0); bunch = 0; ui.distance(0); ui.hearts(run.kids ? run.hearts : 0); }
function fresh(seed, k = kids, first = 0) { reset(new Run(seed, k, first)); }
// the title: she canters along one endless rainbow over the clouds at sunset, seen from in front with the low sun on her face
const season = () => window.game?.lap ?? (saves.me().runs || 0) % MOODS.length; // which time round the next run begins with; the title already shows it
function scene(place = DUSK, u = 12.5, at = 0) { const r0 = new Run(1, true), P = { ...PACE.kids, speedAt: () => u, distAt: t => at + u * t }; r0.P = P; r0.line = { P, trains: [{ id: 3, lane: 0, x: 0, S1: -900, S2: Infinity, t1: 0, v: 0, n: 4000, s: -900, vf: 1 }], obs: [], coins: [], path: [], seg: [{ type: place, lap: place === DUSK ? season() : 0, s0: -5e3, s1: 1e6 }], all: [], S: 1e9, extend() { }, prune() { } }; r0.t = 24; r0.kids = false; r0.hearts = 1; return r0; }
function title(view = 'title') { state = 'title'; paused = pace.running = false; bot = null; runner.turn = 0; reset(scene()); fade = 0; ui.show(view); names(); }
// what the title says about whoever is riding
function names() { const r = saves.me(), k = saves.who(); ui.best(r.best, r.bestKids); ui.chip(saves.server ? (k ? r.name : saves.inside() ? 'Who’s playing?' : 'Log in') : ''); for (const e of document.querySelectorAll('.lvl b')) e.textContent = rank(r); robe.purse(ui.view !== 'over'); }
// dressing up: she stands at ease and turns on the spot. The camera stays where the scenery looks its best, so it is she who turns
const LOOK = { uni: [.80, 1.10, .02, 3.35, 2.4], rider: [.62, 1.56, -.06, 1.35, 1.30], gown: [.80, 1.40, .0, 1.75, 1.62], back: [2.72, 1.52, .16, 1.75, 1.75], style: [2.05, 1.72, .08, 1.10, 1.10], dye: [2.25, 1.80, .06, .86, .86], tiara: [.42, 2.04, .0, .52, .50], coat: [.80, 1.02, .02, 2.75, 2.0], mane: [1.40, 1.18, -.22, 2.05, 1.6], horn: [.95, 1.42, -.98, 1.05, 1.0], hoof: [.90, .36, -.12, 1.25, .86], crown: [.66, 1.50, -.86, .92, .84], saddle: [1.62, 1.04, -.10, 2.0, 1.45], neck: [.52, 1.20, -.62, 1.25, 1.25], wings: [2.62, 1.30, .05, 3.1, 1.9], trail: [2.25, 1.10, .25, 3.3, 2.2] }; // how far round she turns, what is looked at (up, along her), how much must fit (across, up)
const facing_ = t => home?.in ? -t - .54 : t; // at home she faces the other way: towards the sun and the open door, with the others looking over her back
const salon = { v: LOOK.coat, turn: .8, to: .8, spin: 0, y: 1, z: 0, w: 2.7, h: 2, held: false, still: 0 };
function salonIn(kind, place = VALLEY, at = 420) { // into the stable; or, until that has arrived, on to the rainbow in the valley
  const in_ = home?.ready && !query.has('valley'); state = 'dress'; paused = pace.running = false; bot = null; reset(in_ ? home.line(scene(HALLS, 0, at), at) : scene(place, 0, at)); runner.mode = 'idle'; runner.t = 2; runner.fresh = true; dresser.wings.fresh = true; fade = 0; if (in_) { home.enter(saves.me(), steed(saves.me()).id, calm); expo = GRADE[HALLS].expo; } document.querySelector('.robepanel').style.setProperty('--in', in_ && !calm ? `${home.pace * .42}s` : '0s'); /* the tray waits until the hall has been seen */ ui.show('dress'); robe.enter(kind); Object.assign(salon, { turn: facing_(salon.v[0] + .9), y: salon.v[1], z: salon.v[2], w: salon.v[3] * 1.25, h: salon.v[4] * 1.25, snap: 1 }); pace.rest(); kick();
  if (!in_ && home && !query.has('valley')) home.get().then(ok => { if (ok && state === 'dress' && !home.in) { const v = salon.v, { on, key, kind: k } = robe; salonIn(k); Object.assign(robe, { on, key }); robe.show(); robe.draw(); salon.v = v; } }); // what was being looked at stays chosen
}
function dressed() { dresser.away = false; dresser.wings.show = false; suit(robe.leave()).catch(() => { }); title(); pace.rest(); kick(); }
const suit = on => Promise.all([dresser.put(on), dresser.seat(on)]); // a unicorn and whoever is on her back
const robe = new Wardrobe({
  seat: on => dresser.seat(on).catch(() => { }), half: h => { dresser.away = h === 'uni'; },
  wear: on => { if (home?.in) home.seat(saves.me(), on.uni); return dresser.put(on).catch(() => ui.toast('That did not arrive. Check the internet connection, then try again.')); }, look: k => { salon.v = LOOK[k]; salon.to = facing_(salon.v[0]); salon.spin = 0; dresser.wings.show = k === 'wings'; if (k === 'wings') dresser.wings.spread(); }, play: () => { sound.unlock(); dresser.away = false; dresser.wings.show = false; suit(robe.leave()).catch(() => { }); start(saves.me().best <= saves.me().bestKids); }, note: n => { sound.unlock(); sound.event(n); },
  cheer(k, won) { if (k === 'wings') dresser.wings.spread(); if (!runner) return; runner.flick[0] = runner.flick[1] = .5; const s = run.s; fx.sparks(run.x, ROOF + .6, s, 0, won ? 40 : 10, won ? 1.7 : 1.1); if (won) fx.petals(run.x, ROOF + 1.6, s, 0, 60, 1.5); },
});
const riders = new Riders({ note: n => { sound.unlock(); sound.event(n === 'buy' ? 'heart' : n); }, chosen: () => { refit(); ui.show('title'); names(); } });
const showRiders = () => { riders.set('list'); ui.show('riders'); };
const wanted = () => ({ ...outfit(saves.me()), ...attire(saves.me()) }), refit = () => dresser && state !== 'dress' && suit(wanted()).catch(() => { });
// news from the server: another device has been busy, or this one has been logged out
function news(what) { if (what === 'out') riders.wipe(); if (state === 'dress') { if (what === 'out') return dressed(); robe.on = wanted(); robe.purse(); robe.draw(); return; } refit(); if (ui.view === 'riders') { if (!['new', 'bring', 'sure'].includes(riders.mode) || !saves.inside()) riders.set(riders.mode === 'remove' ? 'remove' : 'list'); } else if (state === 'title' && ui.view === 'title' && !asked && saves.inside() && !saves.who() && saves.riders().length) { asked = true; showRiders(); } if (state === 'title') names(); }
let asked = false; // who is riding is asked once by itself; after that, from the corner of the title
function start(k = kids) { kids = k; runner.turn = 0; if (paused) sound.pause(false); state = 'play'; paused = false; bot = query.has('auto') ? new Bot(run) : null; fresh(query.has('seed') ? +query.get('seed') : (Math.random() * 2 ** 31) | 0, kids, season()); /* every run begins in another season */ if (query.has('auto')) bot = new Bot(run); introT = 0; resume = .25; fade = 0; ui.show('play'); sound.begin(kids); hint.reset(); pace.rest(.8); pace.begin(); played = true; kick(); }
function pause(on) { if (state !== 'play' || paused === on) return; paused = on; if (on) { ui.show('pause', { quality: tier }); sound.pause(true); } else { ui.show('play'); sound.pause(false); resume = 0; pace.rest(); } kick(); }

// one-line reminders during the first runs, shown just before each first obstacle
const hint = {
  need: null, seen: {}, reset() { this.need = kids || (saves.me().runs < 2 && saves.me().best < 900) ? new Set(['jump', 'slide', 'left', 'right']) : null; this.cur = null; this.after = 0; ui.hint(null); },
  step() { if (!this.need || !this.need.size) return; if (this.cur) { if (run.s > this.cur.S + 1) { this.cur = null; ui.hint(null); } return; } for (const p of run.line.path) if (p.S > run.s && p.S - run.s < run.u * (kids ? 1.35 : 1.05) && p.S > (this.after || 0) && this.need.has(p.act)) { this.cur = p; ui.hint(p.act); return; } },
  did(a) { if (this.cur && this.cur.act === a) { this.after = this.cur.S; if (!kids) this.need.delete(a); this.cur = null; ui.hint(null, true); } },
};

// --- a run ends --------------------------------------------------------------------------------------------
function crash(why, o) { // she drops on to her haunches and shakes her head, or slips away into the clouds between two rainbows
  const u = run.u, os = o ? run.obsPos(o) : 0, next = run.line.trains.filter(t => t.lane === Math.round(clamp(run.x / LANE, -1, 1)) && t.S1 > run.s - 1).map(t => t.S1)[0] ?? 1e9;
  dead = { why, t: 0, w: 1, s: run.s, cam: u * .8, x: run.x, y: run.y, p: run.s, vx: run.vx * .22, vy: why === 'fall' ? Math.min(run.vy, -2) : why === 'low' ? .4 : 1.6, v: u * (why === 'fall' ? .55 : .30), stop: why === 'fall' ? next - 1.4 : os - (why === 'low' ? 1.0 : 1.28), hit: false, land: typeAt(run.s) === VALLEY };
  runner.why = why; runner.side = Math.random() < .5 ? -1 : 1; runner.go(why === 'fall' ? 'fall' : 'sit', .16); slow = .10; rig.shake = calm ? 0 : .8; sound.event('crash', { why }); if (o) fx.burst(run.x, ROOF + (why === 'low' ? 1.5 : .3), os, u * .4, o.type); else fx.burst(run.x, ROOF - .8, run.s + .5, u, 'fall'); ui.hint(null); try { navigator.vibrate && navigator.vibrate([40, 30, 70]); } catch { /* not allowed */ }
}
function tumble(d) { // where she goes after that
  const D = dead, fall = D.why === 'fall', on = !fall && run.support(D.x, D.p), g = fall ? 15 : 18; D.v *= Math.exp(-(D.y <= .01 && !fall ? 3.6 : .7) * d); D.p += D.v * d; if (D.p > D.stop) { D.p = D.stop; if (D.v > 0) D.v = fall ? 0 : -D.v * .16; }
  D.vy -= g * d; D.y += D.vy * d; const floor = on ? 0 : D.land ? -ROOF : -12; if (D.y < floor) { if (!D.hit && D.vy < -3) { D.hit = true; if (!on) { fx.petals(D.x, ROOF + floor, D.p, 2, 40, 1.3); sound.event('thicket'); } } D.y = floor; D.vy = 0; if (!on && runner.mode === 'fall') runner.go('sit', .3); } D.x += D.vx * d; D.vx *= Math.exp(-3 * d); st.x = D.x; st.y = ROOF + D.y; st.z = -(D.p - origin); st.speed = 6; st.lean = st.yaw = st.pitch = st.bend = 0; runner.update(d, st); dresser.step(d);
}
function finish() {
  state = 'over'; pace.running = false; const m = Math.floor(run.s), key = run.kids ? 'bestKids' : 'best', r = saves.me(), was = r[key], rec = m > was && was > 0, got = reward(m, run.coins, rec), from = points(r); saves.earn(got.all, gain(m, run.coins)); const to = points(r), come = []; for (let l = levelOf(from) + 1; l <= levelOf(to); l++) come.push(...arrivals(l)); saves.change(r => { r[key] = Math.max(was, m); r.runs++; }); store.set('fit', [tier, +res.scale.toFixed(2)]); ui.coins(run.coins); robe.shown = -1; ui.show('over', { m, coins: run.coins, best: Math.max(was, m), was, record: rec, kids: run.kids, why: dead.why, got, from, to, come, stops: run.line.all.filter(g => g.s0 < run.s).map(g => ({ type: g.type, name: mood(g.type, g.lap).name, p: (run.s - g.s0) / (g.s1 - g.s0) })) }); robe.purse(true); document.querySelector('.over .dress').classList.toggle('ready', robe.could()); sound.event('over', { record: rec });
}

// --- one step of the world ---------------------------------------------------------------------------------
const tmp = new V3(), tmp2 = new V3(), st = { speed: 0, air: 0, lean: 0, yaw: 0, pitch: 0, x: 0, y: 0, z: 0, bend: 0 };
function simulate(dt) {
  if (dead) { run.step(dt * dead.w); return; } let left = dt; const h = 1 / 120; while (left > 1e-6 && !run.dead) { const d = Math.min(h, left); left -= d; if (bot) bot.think(); run.step(d); }
  for (const e of run.ev) switch (e.e) {
    case 'jump': st.air = 0; runner.side = Math.random() < .5 ? 1 : -1; runner.jump(); sound.event('jump'); fx.sparks(run.x, ROOF + .05, run.s - .7, run.u, 12, 1.1); fx.hoof(run.x, run.s - .8, origin, run.u, 1.5); hint.did('jump'); break;
    case 'land': if (!e.slide) { runner.phase = .52; runner.go('run', .15); } rig.kv -= Math.min(2.4, Math.abs(e.v) * .16); sound.event('land', { v: e.v }); fx.sparks(run.x, ROOF + .05, run.s + .7, run.u, 18, 1.2); fx.hoof(run.x, run.s + .8, origin, run.u, 2); break;
    case 'slide': runner.side = Math.random() < .5 ? 1 : -1; if (!e.again) runner.go('slide', .13); sound.event('slide'); hint.did('slide'); break;
    case 'up': runner.phase = .90; runner.go('run', .20); sound.event('up'); break;
    case 'switch': rig.hopT = 0; rig.hopD = e.d; sound.event('switch', { d: e.d }); hint.did(e.d < 0 ? 'left' : 'right'); break;
    case 'edge': sound.event('edge', { d: e.d }); break;
    case 'edgeoff': runner.side = Math.random() < .5 ? 1 : -1; runner.go('fall', .16); break;
    case 'coin': collect(e.c, e.n); break;
    case 'clear': sound.event('clear', { type: e.o.type, x: e.o.x - run.x }); break;
    case 'bump': fx.burst(e.o.x, ROOF + (e.o.type === 'low' ? 1.6 : .4), run.obsPos(e.o), run.u, e.o.type); fx.petals(e.o.x, ROOF + 1, run.obsPos(e.o), run.u, 40, 1.3); ui.hearts(run.hearts, 'lost'); rig.kv -= 1.6; runner.U.uFlash.value = .5; sound.event('bump'); hint.reset(); break;
    case 'poof': fx.burst(e.o.x, ROOF + (e.o.type === 'low' ? 1.6 : .4), run.obsPos(e.o), run.u, e.o.type); sound.event('thicket'); break;
    case 'heart': ui.hearts(run.hearts, 'won'); runner.U.uFlash.value = .6; sound.event('heart'); break;
    case 'die': if (run.kids) ui.hearts(0, 'lost'); crash(e.why, e.o); break;
  }
  if (run.mode === 'fall' && runner.mode === 'air') runner.go('fall', .18); run.ev.length = 0;
}
function collect(c, n) { sound.event('coin', { n }); glow = Math.min(1, glow + .35); fx.sparks(c.x, ROOF + c.y, c.s, run.u, 5, .9); fx.petals(c.x, ROOF + c.y - .15, c.s, run.u, 3, .5, 6 + (c.c || 0)); if (state !== 'play') return; if (fly.length > 14) { shown++; ui.coins(shown); } else fly.push({ wx: c.x, wy: ROOF + c.y, ws: c.s, t: 0, x: 0, y: 0, z: 0, k: 1, a: c.s * 2.7, p: null, c: c.c }); }

let skid = 0, glow = 0;
function pose(dt) { // where the runner is and how he leans
  const land = rig.hopT < .22 && run.mode === 'run' ? Math.sin(rig.hopT / .22 * Math.PI) * .20 : 0; rig.hopT += dt; const v = clamp(run.vx, -26, 26);
  st.speed = run.u; st.air = run.mode === 'air' ? clamp(run.modeT / run.T, 0, 1) : st.air; st.lean = -v * .0135 * (run.mode === 'slide' ? .5 : 1); st.yaw = -v * .0125; st.bend = -v * .0105; st.pitch = 0; st.x = run.x; st.y = ROOF + run.y + land; st.z = -(run.s - origin); if (state === 'dress') { st.speed = 0; runner.turn = salon.turn; }
  runner.update(dt, st); dresser.step(dt); if (runner.step && state !== 'load') { sound.event('step', { side: runner.step % 2 ? 1 : -1, v: run.u, hind: runner.step > 2 }); if (run.y <= .01) { runner.hoof(runner.step - 1, jv); fx.hoof(jv.x, origin - jv.z, origin, run.u, run.kids || state === 'title' ? .9 : .75); } }
  if (run.mode === 'slide') { skid += dt * 80; while (skid > 1) { skid--; fx.sparks(run.x + (Math.random() - .5) * .3, ROOF + .04, run.s + .9 - Math.random() * 1.5, run.u, 1, 1.05); } }
  glow = Math.max(0, glow - dt * 1.3); const U = runner.U; U.uGlow.value = .12 + glow * .9; U.uFlash.value = Math.max(0, U.uFlash.value - dt * 1.1); if (run.safe > 0) U.uFlash.value = Math.max(U.uFlash.value, .22 + .18 * Math.sin(time * 16)); U.uBow.value.set(Math.round(clamp(run.x / LANE, -1, 1)) * LANE, ROOF, run.support(run.x, run.s) ? 1 : .25, 0); if (home?.in) { U.uBow.value.z = 0; home.step(dt, st.z, cam); }
}

// --- the camera --------------------------------------------------------------------------------------------
const camP = new V3();
function camera(dt, real) {
  const asp = res.cssW / res.cssH, p = smooth(1.45, .56, asp), back = lerp(4.9, 6.9, p), up = lerp(3.05, 4.30, p), pitch = lerp(-13.6, -17.2, p), f0 = lerp(58, 63, p), fast = clamp((run.u - 17) / 19, 0, 1); let s, x, y, yaw = 0, roll = 0, pit = pitch, fov = f0 + fast * 5; { let k = 0; for (const g of run.line.seg) if (g.type === CAVE) k = Math.max(k, smooth(g.s0 - 26, g.s0 - 6, run.s) * (1 - smooth(g.s1 - 2, g.s1 + 16, run.s))); rig.duck = k; }
  rig.kv += (-rig.kick * 190 - rig.kv * 17) * dt; rig.kick += rig.kv * dt; rig.shake = Math.max(0, rig.shake - real * 1.5);
  if (state === 'title') { // a slow drift round the runner while the title is up
    const t = time * .16, a = .56 + .24 * Math.sin(t), d = lerp(4.5, 6.3, p); rig.x = damp(rig.x, run.x, 5, dt); s = run.s + .25 + Math.cos(a) * d; x = rig.x + Math.sin(a) * d; y = ROOF + 1.22 + .38 * Math.sin(t * .8 + 1); yaw = 180 - a * 57.2958; pit = lerp(-1.2, -2.2, p) - 3.2 * Math.sin(t * .8 + 1); fov = lerp(38, 46, p); rig.dip = 0;
  } else if (state === 'dress') { // stand back far enough for what is being looked at to fit beside the tray
    const k = 4.2, [t, vy, vz, vw, vh] = salon.v, f = ui.free(), a = .26, e = lerp(.10, .16, p); salon.still += dt; if (!salon.held) { salon.to += salon.spin * dt; salon.spin *= Math.exp(-2.4 * dt); } salon.turn = damp(salon.turn, salon.to + (salon.held ? 0 : .10 * Math.sin(time * .5)), salon.held ? 22 : k, dt); salon.y = damp(salon.y, vy, k, dt); salon.z = damp(salon.z, vz, k, dt); salon.w = damp(salon.w, vw, k, dt); salon.h = damp(salon.h, vh, k, dt);
    const need = Math.max(salon.w * 1.1 / (f.w * asp), salon.h * 1.12 / f.h), ct = Math.cos(runner.turn), si = Math.sin(runner.turn), tx = run.x + si * salon.z, ts = run.s - ct * salon.z; let T = Math.tan(30 * Math.PI / 360) * 2, d = need / T, A = a, E = e, off = 1, ty = salon.y, X = tx, Z = ts;
    if (home?.in) { // near enough to have the hall all round her, never through its walls; and first a walk in from the front
      T = lerp(T, .86, smooth(1.3, 3.4, need)); d = need / T; if (d > 7.3) { d = 7.3; T = need / d; } A = Math.min(.31, Math.asin(Math.min(.9, 1.88 / d))) + .030 * Math.sin(time * .23); E = lerp(.085, .11, p) + .012 * Math.sin(time * .17 + 1); const w = home.walk, g = w >= 1 ? 1 : 1 - (1 - w) ** 3 * (1 - w * .0), q = smooth(0, 1, g); if (w < 1) { d = lerp(8.7, d, q); A = lerp(.03, A, q); E = lerp(.03, E, q); T = lerp(1.02, T, q); ty = lerp(1.55, ty, q); X = lerp(run.x, tx, q); Z = lerp(run.s, ts, q); off = lerp(.0, 1, q); }
    }
    fov = Math.atan(T / 2) * 360 / Math.PI; s = Z + Math.cos(A) * Math.cos(E) * d; x = X + Math.sin(A) * Math.cos(E) * d; y = Math.max(ROOF + .25, ROOF + ty + Math.sin(E) * d); yaw = 180 - A * 57.2958; pit = -Math.atan2(y - ROOF - ty, Math.cos(E) * d) * 57.2958; rig.off = [-f.x * off, -f.y * off]; rig.x = run.x; rig.d = d;
  } else {
    if (!dead) { rig.x = damp(rig.x, run.x * lerp(.90, .94, p), 10.5, dt); rig.dip = damp(rig.dip, run.mode === 'slide' ? 1 : 0, 9, dt); rig.y = damp(rig.y, Math.max(run.y, -1.2) * .34, 12, dt); rig.s = run.s - back; rig.back = back; }
    else { // ease to a stop behind him
      dead.cam *= Math.exp(-2.6 * dt); dead.s += dead.cam * dt; const want = Math.min(dead.s - back * .92, dead.p - lerp(4.2, 5.8, p)); rig.s = damp(rig.s, want, 8, dt); rig.x = damp(rig.x, dead.x * .94, 5, real); rig.y = damp(rig.y, dead.why === 'fall' ? .25 : -.62, 3.2, real); }
    pit += rig.duck * 1.6; s = rig.s; x = rig.x; y = ROOF + up - rig.duck * lerp(.25, .85, p) + rig.y - rig.dip * .66 + rig.kick * .10; roll = -run.vx * .0032 * (dead ? 0 : 1); rig.roll = damp(rig.roll, calm ? 0 : roll, 10, dt); roll = rig.roll; yaw = -run.vx * .055 * (dead ? 0 : 1); rig.look = damp(rig.look, calm ? 0 : yaw, 9, dt); yaw = rig.look; pit += rig.dip * 2.2 + rig.kick * .9 + clamp(run.y, -.4, 2) * -.55;
    if (!calm && !dead) { const a = runner.phase * Math.PI * 2; if (runner.mode === 'run') { y += Math.sin(a) * .020 + Math.sin(a * 2) * .008; roll += Math.sin(a + 1) * .0016; }
      y += (Math.sin(time * 23.1) + Math.sin(time * 37.7)) * .0024 * (1 + fast); x += Math.sin(time * 19.3) * .003 * (1 + fast); }
    if (dead) { pit = lerp(pitch, dead.why === 'fall' ? -27 : -21, smooth(0, .9, dead.t)); fov = f0 + fast * 5 * (1 - smooth(0, .8, dead.t)); }
    if (introT < 1.6) { // the run opens low and beside him, then the camera climbs into place
      introT += real; const e = 1 - smooth(0, 1.5, introT); s = lerp(s, run.s - lerp(2.5, 3.6, p), e); x = lerp(x, run.x - lerp(2.3, 1.7, p), e); y = lerp(y, ROOF + .95, e); yaw = lerp(yaw, -Math.atan2(run.x + .25 - x, run.s + 2.2 - s) * 57.3, e); pit = lerp(pit, 1.5, e); fov = lerp(fov, lerp(54, 66, p), e); }
    if (rig.shake > 0) { const k = rig.shake * rig.shake; x += Math.sin(time * 97 + 1) * .09 * k; y += Math.sin(time * 121) * .08 * k; roll += Math.sin(time * 83) * .02 * k; }
  }
  camP.set(x, y, -(s - origin)); cam.fov = fov; cam.aspect = res.cssW / res.cssH; cam.position.copy(camP); cam.rotation.set(pit * Math.PI / 180, yaw * Math.PI / 180, roll, 'YXZ'); cam.updateProjectionMatrix();
  // while the title is up, slide the picture so he runs clear of the words
  rig.side = state === 'dress' ? 0 : damp(rig.side, state === 'title' ? 1 : 0, 3.2, real); if (rig.side > .001) { const e = cam.projectionMatrix.elements; e[8] = -lerp(.52, 0, p) * rig.side; e[9] = -lerp(.13, .30, p) * rig.side; } if (state === 'dress') { const e = cam.projectionMatrix.elements; e[8] = rig.off[0]; e[9] = rig.off[1]; } if (window.game?.zoom) { const [k, cx, cy] = game.zoom, e = cam.projectionMatrix.elements; for (let i = 0; i < 16; i += 4) { e[i] = k * (e[i] - cx * e[i + 3]); e[i + 1] = k * (e[i + 1] - cy * e[i + 3]); } } cam.updateMatrixWorld(); cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
  // how far the camera moved this frame, for motion blur
  const du = Math.max(run.u, 4), e = look.lat, tx = .5 / (Math.tan(fov * Math.PI / 360) * cam.aspect), ty = .5 / Math.tan(fov * Math.PI / 360); if (real > 0) { const ix = (x - rig.lx) / Math.max(dt, 1e-3), iy = (y - rig.ly) / Math.max(dt, 1e-3); e.set(clamp(-ix / du * tx, -.5, .5), clamp(-iy / du * ty, -.4, .4)); } rig.lx = x; rig.ly = y; return s;
}
const jv = new V3(), PAWS = [0, 1, 2, 3]; function weight() { // the soft dark she casts on the glass, hoof by hoof
  const B = world.U.uBlob.value; PAWS.forEach((k, i) => { runner.hoof(i, jv); B[i].set(jv.x, jv.y, jv.z, .12); }); runner.joint('l2', jv); B[4].set(jv.x, jv.y - .35, jv.z, .46); }

// --- drawing one frame -------------------------------------------------------------------------------------
function coinsHome(dt) { // collected coins sail up to the counter
  const [hx, hy, hr] = ui.coinSpot(), D = 1.7, f = res.cssH / 2 / Math.tan(cam.fov * Math.PI / 360), k1 = hr * D / f / .40; const tx = (hx / res.cssW * 2 - 1) * Math.tan(cam.fov * Math.PI / 360) * cam.aspect * D, ty = (1 - hy / res.cssH * 2) * Math.tan(cam.fov * Math.PI / 360) * D;
  for (let i = fly.length - 1; i >= 0; i--) { const c = fly[i]; if (!c.p) { c.p = tmp.set(c.wx, c.wy, -(c.ws - origin)).applyMatrix4(cam.matrixWorldInverse).clone(); if (c.p.z > -1.2) c.p.z = -1.2; } c.t += dt / .42; const t = Math.min(1, c.t), e = t * t * (3 - 2 * t), l = 1 - (1 - t) * (1 - t); tmp2.set(lerp(c.p.x, tx, e), lerp(c.p.y, ty, l), lerp(c.p.z, -D, e)).applyMatrix4(cam.matrixWorld); c.x = tmp2.x; c.y = tmp2.y; c.z = tmp2.z; c.k = lerp(1, k1, e);  if (c.t >= 1) { fly.splice(i, 1); shown++; ui.coins(shown); } }
}
let expo = 1, fade = 0, blind = false, warm = true, glass = null; const cur = [1, 1, 1];
function tone(dt, camS) { if (salon.snap && state === 'dress') { salon.snap = 0; dt = 9; } const at = placeAt(camS + 6), g = { ...GRADE[at.type], ...mood(at.type, at.lap).grade }; look.sat = damp(look.sat, g.sat, 2.5, dt); look.con = damp(look.con, g.con, 2.5, dt); look.bloom = damp(look.bloom, g.bloom, 2, dt); expo = damp(expo, g.expo, 1.8, dt); for (let i = 0; i < 3; i++) cur[i] = damp(cur[i], g.tint[i], 2.5, dt); look.gain.set(...cur); const bl = look.lift.z = damp(look.lift.z, (g.blue || 0) * .017, 2, dt); look.lift.y = bl * .28; look.expo = expo * (state === 'dress' && !home?.in ? .84 : 1); }
function draw(dt, camS) {
  const U = world.U, seg = run.line.seg, ent = run.entities(); ent.fly = fly;
  runner.hairShade.visible = state !== 'dress'; /* so near, the shade of single locks on her neck looks like dirt */ { const k = state === 'play' && !dead && introT > 1.55 && !q.fine ? 1 : 0; runner.lod(k); dresser.lod(k); } U.uCam.value.copy(cam.position); U.uTime.value = time % 3600; U.uFoc.value = res.h / 2 / Math.tan(cam.fov * Math.PI / 360); weight(); { const d = -runner.joint('l2', jv).applyMatrix4(cam.matrixWorldInverse).z; if (d > .5 && !dead) { jv.applyMatrix4(cam.projectionMatrix); U.uHer.value.set((jv.x * .5 + .5) * res.w, (jv.y * .5 + .5) * res.h, 1.25 * U.uFoc.value / d, d); } else U.uHer.value.w = 0; }
  world.wide = Math.tan(cam.fov * Math.PI / 360) * cam.aspect * (1 + Math.abs(cam.projectionMatrix.elements[8])) + Math.abs(Math.tan(cam.rotation.y)); world.cx = cam.position.x; world.back = state === 'title' || state === 'dress'; world.fill(seg, origin, camS, ent, time); trail.draw(origin); runner.joint('l2', jv); world.air(jv); world.shadow(cam.position);
  { const shiny = home?.in ? q.mirror : q.fine; for (const o of runner.glassy) o.visible = !shiny; if (shiny) { const tex = (glass ||= new Mirror(r, world)).draw(cam, res, ROOF, home?.in ? [home.st.floor, world.rib.mn, world.aura.mn, ...(q.near ? [] : home.st.small)] : [world.rib.mn, world.aura.mn]); world.shine.value = tex; if (home?.in) home.st.u.tHM.value = tex; } } U.uInvVP.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).invert(); world.begin(main); r.render(world.main, cam);
  tmp.set(...SUNS[world.dusk ? 1 : 0]).multiplyScalar(500).add(cam.position).project(cam); look.sun.set(tmp.x * .5 + .5, tmp.y * .5 + .5); const ahead = tmp.z < 1; tmp.set(0, 0, -1e4).add(cam.position).project(cam); look.foe.set(tmp.x * .5 + .5, tmp.y * .5 + .5);
  const facing = tmp.z < 1; look.mb = calm || !facing ? 0 : (dead ? Math.min(dead.cam, run.u) * slow : run.u) * .0088 * clamp(pace.hold * 60, .65, 1.85) * (state === 'title' ? .8 : 1); /* a picture that stays up longer is smeared further, as film is */ look.rays = warm ? .05 : ahead ? damp(look.rays, world.dusk ? .13 : .05, 3, dt) : 0; look.dof = state === 'dress' ? 1 : 0; look.beam = null; look.foc.set(.15, .06); if (home?.in) { const d = rig.d, w = Math.max(smooth(2.6, 4.3, d), 1 - home.walk); look.foc.set(1 / (d * 1.5 + .7 + w * 4.5), 1 / (d * 3.4 + 4 + w * 22)); look.dof = lerp(1, .5, w); /* near things have a soft background; from further off, the others in their stalls are to be seen too */ look.beam = X => home.beam(cam, X); } look.time = time % 61; look.fade = fade * fade * (3 - 2 * fade); post.run(main.texture, look, null);
}

// --- the loop ----------------------------------------------------------------------------------------------
let raf = 0, frames = 0; pace.onsize = s => { res.scale = s; if (state !== 'load') rescale(); }; pace.bare = () => { q.msaa = 0; targets(); runner.edges(false); };
function kick() { if (!raf && !query.has('hold')) raf = requestAnimationFrame(tick); }
function tick(now) {
  raf = 0; if (state === 'load' || document.hidden) return; const dt = pace.tick(now); if (dt && !paused && !query.has('fixed')) pace.watch(dt);
  if (paused) frame(0); else { if (dt) frame(dt); kick(); }
}
let bunch = 0, looked = 0, beat = 0, well = 0, peek = null; // when the chip was last looked at, how often it has been found well, and who wants to see the finished picture
function frame(dt) {
  if (state === 'play' && !dead && !query.has('hold') && introT > .5) { beat += dt; if (looked !== run || (wary && well < 12 && beat > 5)) { looked = run; beat = 0; well++; if (!alive()) { gone(`run, ${Math.round(run.s)} m`); return; } } }
  if (resume < 1) resume = Math.min(1, resume + dt / 1.1); let k = resume < 1 ? .12 + .88 * smooth(0, 1, resume) : 1;
  if (dead) { dead.t += dt; slow = dead.t < .07 ? .06 : lerp(.34, .95, smooth(.35, 1.2, dead.t)); k = slow; look.hurt = smooth(.02, .5, dead.t) * .6; look.vig = lerp(.55, .76, smooth(0, .8, dead.t)); for (const c of run.line.coins) if (!c.got && c.s < dead.s + 9 && (c.k -= dt * 4.5) < .03) c.got = true; if (dead.t > (dead.why === 'fall' ? 1.25 : 1.75) && state === 'play') finish(); } else look.vig = damp(look.vig, .55, 4, dt);
  const d = dt * k; time += d; fade = Math.min(1, fade + dt * 2.6); if (!dead) while (run.s - origin > 960) origin += 480; if (d > 0) { simulate(d); if (!dead) pose(d); else tumble(d); }
  fx.step(d); if (state !== 'load') { trail.wear(dresser.now.trail); trail.step(d, { x: run.x, y: Math.max(0, run.y), s: run.s }, dead ? 'off' : state === 'dress' ? 'stand' : 'run'); } const s = camera(d, dt); coinsHome(d); tone(dt, s); if (!blind) { draw(dt, s); if (peek && fade >= 1) { const f = peek; peek = null; f(arrived(canvas)); } } if (state === 'play' && !dead) { ui.distance(run.s); const w = won(run.s, shown); ui.stars(w.way + w.bunch, w.bunch > bunch ? 3.1 : 1.3); bunch = w.bunch; hint.step(); } 
  sound.update(dt, { u: dead ? dead.cam * slow : run.u, type: typeAt(s + 4), state: state === 'dress' ? 'title' : state, dead: !!dead, s: run.s, kids: run.kids }); frames++;
}
// --- input -------------------------------------------------------------------------------------------------
const act = a => { if (state === 'play' && !paused && !dead && introT > .15) run.input(a); };
const KEYS = { ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', ArrowUp: 'jump', KeyW: 'jump', Space: 'jump', ArrowDown: 'slide', KeyS: 'slide' };
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || (e.target.closest && e.target.closest('input'))) return; const a = KEYS[e.code]; if (a && state === 'play' && !paused) { e.preventDefault(); if (!e.repeat) { ui.input(false); act(a); } return; } if (state === 'dress') { if (a === 'left' || a === 'right') { salon.spin = 0; salon.to += a === 'left' ? -.5 : .5; e.preventDefault(); } else if (e.code === 'Escape') { e.preventDefault(); dressed(); } if (e.code !== 'KeyM') return; } if (e.repeat) return; const onButton = document.activeElement && document.activeElement.tagName === 'BUTTON';
  if (e.code === 'Escape' || e.code === 'KeyP') { if (state === 'play' && !dead) { e.preventDefault(); pause(!paused); } } else if (e.code === 'KeyM') { toggleSound(); } else if (e.code === 'Enter' || e.code === 'Space') { if (onButton) return; e.preventDefault(); go(); } else if (a) e.preventDefault();
});
function go() { if ((state === 'title' && ui.view === 'title') || (state === 'over' && performance.now() - ui.since > 350)) { sound.unlock(); start(state === 'title' ? false : kids); } else if (state === 'play' && paused) { sound.unlock(); pause(false); } }
{ // a swipe acts while the finger is still moving. One stroke is one move; turning a corner, doubling back or pausing starts the next.
  // Every finger is followed by itself: a thumb resting on the glass, as when an iPad is held, gets in nobody's way
  const down = new Map(), T = () => clamp(Math.min(res.cssW, res.cssH) * .058, 18, 34), NOT = 'button,a,input,.small,.things,.tabs,.robepanel'; let last = null, moved = false, hand = null;
  stage.addEventListener('pointerdown', e => {
    if (e.pointerType === 'touch') ui.input(true); if (e.target.closest(NOT) || (e.pointerType === 'mouse' && e.button)) return; if (!down.size) moved = false; if (state === 'dress') { home?.hurry(); if (!hand) { hand = { id: e.pointerId, x: e.clientX, t: e.timeStamp, v: 0 }; salon.held = true; salon.spin = 0; salon.to = salon.turn; } } else down.set(e.pointerId, { x: e.clientX, y: e.clientY, px: e.clientX, py: e.clientY, pt: e.timeStamp, dir: null }); try { stage.setPointerCapture(e.pointerId); } catch { /* fine without */ }
  });
  stage.addEventListener('pointermove', e => {
    if (hand && e.pointerId === hand.id) { const dx = (e.clientX - hand.x) * 5.2 / Math.min(res.cssW, 760), dt = Math.max(1, e.timeStamp - hand.t) / 1000; salon.to += dx; hand.v = lerp(hand.v, dx / dt, .35); hand.x = e.clientX; hand.t = e.timeStamp; if (Math.abs(dx) > .01) moved = true; return; }
    const f = down.get(e.pointerId); if (!f) return; const ev = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    for (const m of ev.length ? ev : [e]) {
      const mx = m.clientX - f.px, my = m.clientY - f.py, dir = f.dir; if (m.timeStamp - f.pt > 130) { f.x = f.px; f.y = f.py; f.dir = null; } f.px = m.clientX; f.py = m.clientY; if (mx || my) f.pt = m.timeStamp;
      if (f.dir) { const flat = dir === 'left' || dir === 'right', on = dir === 'left' ? -mx : dir === 'right' ? mx : dir === 'jump' ? -my : my; if (on > 0 && on >= Math.abs(flat ? my : mx)) { f.x = f.px; f.y = f.py; } }
      const dx = f.px - f.x, dy = f.py - f.y, ax = Math.abs(dx), ay = Math.abs(dy); if (Math.max(ax, ay) < T() * (f.dir ? 1.25 : 1)) continue; const d = ax > ay * 1.05 ? (dx < 0 ? 'left' : 'right') : ay > ax * 1.05 ? (dy < 0 ? 'jump' : 'slide') : null; if (!d) continue;
      if (!(last && last.d === d && last.id !== e.pointerId && m.timeStamp - last.t < 160)) act(d); /* two fingers together are one swipe */ last = { d, id: e.pointerId, t: m.timeStamp }; f.dir = d; f.x = f.px; f.y = f.py; moved = true;
    }
  });
  const up = e => { down.delete(e.pointerId); if (hand && e.pointerId === hand.id) { if (!moved && e.type === 'pointerup' && home?.in) { const b = stage.getBoundingClientRect(), id = home.at(e.clientX - b.left, e.clientY - b.top, cam, res.cssW, res.cssH); if (id && id !== robe.on.uni) robe.pick(`uni:${id}`); } salon.held = false; salon.spin = e.timeStamp - hand.t < 90 ? clamp(hand.v, -7, 7) : 0; hand = null; } }; stage.addEventListener('pointerup', up); stage.addEventListener('pointercancel', up); stage.addEventListener('click', e => { if (state !== 'play' && state !== 'dress' && !moved && !e.target.closest(NOT) && !['options', 'credits', 'pause', 'riders'].includes(ui.view)) go(); });
  // two fingers on the trackpad of a Mac: the picture is pushed along for a while after they have left it, and that must not count again
  let wx = 0, wy = 0, wt = 0, low = 0, used = 0, wheel = false; addEventListener('wheel', e => {
    if (state !== 'play' || paused) return; e.preventDefault(); const k = (e.deltaMode ? 16 : 1) * (e.webkitDirectionInvertedFromDevice === false ? -1 : 1), dx = e.deltaX * k, dy = e.deltaY * k, m = Math.hypot(dx, dy), t = e.timeStamp; if (t - wt > 170) { wx = wy = used = 0; wheel = m >= 60 && !e.deltaX; low = m; } else if (used && t - used > 110 && m > low * 1.9 + 7) { wx = wy = used = 0; low = m; } wt = t; low = Math.min(low, m); if (used || wheel) return; wx += dx; wy += dy; const ax = Math.abs(wx), ay = Math.abs(wy); if (Math.max(ax, ay) < 38) return; used = t; low = m; act(ax > ay ? (wx > 0 ? 'left' : 'right') : wy > 0 ? 'jump' : 'slide');
  }, { passive: false });
  for (const n of ['touchstart', 'touchmove']) stage.addEventListener(n, e => { if ((state === 'play' || n === 'touchmove') && !e.target.closest('button,a,input,.sheet,.robepanel') && e.cancelable) e.preventDefault(); }, { passive: false }); for (const n of ['contextmenu', 'dragstart', 'selectstart', 'gesturestart']) stage.addEventListener(n, e => { if (!e.target.closest || !e.target.closest('input')) e.preventDefault(); });
}
function toggleSound() { sound.on = !sound.on; if (sound.on) sound.unlock(); store.set('sound', sound.on); ui.toggles({ sound: sound.on, music: sound.music }); }
ui.on = { rate: () => [level(), played && pace.say(state === 'play' ? 'in this run' : 'in the last run'), sound.say()].filter(Boolean).join(' '), play: () => { sound.unlock(); start(false); }, kids: () => { sound.unlock(); start(true); }, again: go, resume: () => { sound.unlock(); pause(false); }, pause: () => pause(true), restart: () => { sound.unlock(); start(); }, quit: () => { sound.pause(false); title(); pace.rest(); kick(); }, sound: () => { sound.unlock(); toggleSound(); }, music: () => { sound.unlock(); sound.setMusic(!sound.music); store.set('music', sound.music); ui.toggles({ sound: sound.on, music: sound.music }); },
  quality: n => { store.set('quality', n); if (n === tier) return; knows.chose(); ui.reload(); } , dress: () => { sound.unlock(); salonIn(); }, dressed, meet: v => { sound.unlock(); const [kind, id] = v.split(':'); salonIn(kind); robe.pick(`${kind}:${id}`); }, levelup: () => sound.event('heart'), came: () => sound.event('buy'), riders: () => { sound.unlock(); if (saves.server) showRiders(); else salonIn(); }, riderback: () => { ui.show('title'); names(); }, list: () => riders.set('list'), remove: () => riders.set('remove'), sure: () => { riders.sure(); refit(); }, bring: () => { saves.bring(); sound.event('buy'); riders.done(); }, afresh: () => riders.done(), logout: () => { saves.logout(); }, full: () => { try { const d = document; if (d.fullscreenElement) d.exitFullscreen(); else d.documentElement.requestFullscreen().catch(() => { }); } catch { /* refused */ } } };
stage.addEventListener('focusin', e => stage.classList.toggle('typing', coarse && !!e.target.closest('input'))); stage.addEventListener('focusout', () => setTimeout(() => { if (!document.activeElement || document.activeElement.tagName !== 'INPUT') { stage.classList.remove('typing'); scrollTo(0, 0); } }, 60));
document.addEventListener('visibilitychange', () => { if (document.hidden) { if (state === 'play' && !dead) pause(true); sound.pause(true); } else { pace.rest(); if (!paused) sound.pause(false); kick(); } });
addEventListener('blur', () => { if (state === 'play' && !dead && !query.has('auto')) pause(true); });
for (const n of ['click', 'keydown']) addEventListener(n, () => sound.unlock(), true); for (const n of ['pointerup', 'touchend']) addEventListener(n, () => sound.wake(), true);
let sizing = 0; const onSize = () => { cancelAnimationFrame(sizing); sizing = requestAnimationFrame(() => { if (!r || state === 'load') return; targets(); if (state === 'dress') robe.fit(); if (paused) { kick(); } }); }; addEventListener('resize', onSize); addEventListener('orientationchange', onSize); if (window.ResizeObserver) new ResizeObserver(onSize).observe(stage);

// A browser gets code ready as it is first used, and that can hold a picture up. So run through a little of every place first, out of sight and with nothing drawn
function rehearse() {
  const until = performance.now() + 300, { render } = r, finishing = post.run, was = [state, bot]; r.render = post.run = () => { }; state = 'play';
  try { for (let round = 0; performance.now() < until && round < 3; round++) for (const k of [false, true]) { fresh(5, k); bot = new Bot(run); introT = 0; for (const s of [3, 90, 250, 400, 470, 590, 660, 850, 900]) { while (run.s < s && !run.dead) { bot.think(); run.step(1 / 60); run.ev.length = 0; } origin = Math.floor(run.s / 480) * 480; for (let i = 0; i < 26 && !dead && performance.now() < until; i++) frame(1 / 60); } } }
  finally { r.render = render; post.run = finishing; [state, bot] = was; dead = null; fresh(7, false); }
}

// Time a few pictures of the two busiest views, at full size and smaller, so that even the first run starts at a size this device can keep up with
async function measure() {
  const gl = r.getContext(), px = new Uint8Array(4), now = () => performance.now(), z = store.get('fit', null), before = z && z[0] === tier ? +z[1] || 0 : 0, size = k => { res.scale = k; rescale(); };
  const time = n => { const t = now(); for (let i = 0; i < n; i++) { pose(.016); draw(.016, camera(.016, .016)); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); } return (now() - t) / n; }; // reading one dot back waits until the picture is really done
  const stand = (type, back) => { const g = run.line.seg.find(g => g.type === type); if (!g) return; const s = g.s1 - back; run.s = s; run.x = 0; origin = Math.floor(s / 480) * 480; rig.s = s - 4; run.line.extend(s + 480); }; let A = 0, B = 0;
  size(1); stand(CAVE, 56); time(1); /* the driver may still be busy with what loading gave it to do: let that finish first */ if (Math.min(time(1), time(1)) > 150) { pace.know(1e3, 1, before); size(pace.scale); return; }
  for (let i = 0, t = now(); i < 14 && now() - t < 90; i++) { time(1); if (i % 4 === 3) await rest(); } // a graphics chip that has been idle takes a moment to get going
  for (const [type, back] of [[CAVE, 56], [HALLS, 54]]) { stand(type, back); let a = 1e9, b = 1e9; for (let i = 0; i < 2; i++) { size(1); time(1); a = Math.min(a, time(3)); await rest(); size(.7); time(1); b = Math.min(b, time(3)); check('measuring'); await rest(); if (a > 60) break; } if (a > A) { A = a; B = b; } }
  const b = clamp((A - B) / .51, A * .35, A); /* at least a third of the work goes with the size, whatever a stray hiccup says */ pace.know(Math.max(0, A - b), b, before); size(pace.scale);
}

// --- start-up ----------------------------------------------------------------------------------------------
let knows = null, steps = RIBS, fell = false, wary = false; // has the chip given up? Might it, on this device?
let alive = () => true, settled = () => { }, kind = '', at = 'start'; // does the chip still draw what it is sent? Over which connection? How far had the start got?
function gone(where) { // it does not: write down where, and start again with what is known to work. Or say so, if that has been tried
  if (fell) return; fell = true; window.died = where; if (query.has('q')) return; state = 'load'; cancelAnimationFrame(raf); raf = 0; sound.pause(true); settled(false); if (home?.unproven) { home.give_up(); knows.note?.(tier, kind, 'stable'); } else knows.fail(tier, kind, where);
  if (retry()) ui.reload(); else ui.fail(`This ${ipad ? 'iPad' : 'device'} has stopped drawing in 3D. Close the browser completely, open it again and come back here.`, true, `${level()} ${machine()}`);
}
const check = where => { at = where; if (fell || !alive()) { gone(where); throw new Error('the chip has stopped drawing: ' + where); } }, rest = () => new Promise(f => setTimeout(f, 0));
const level = () => `Picture: ${tier}, ${kind}.${wary ? ` Rainbow ${steps} of ${RIBS}.` : ''}${knows.text}`;
let back = -1e4; document.addEventListener('visibilitychange', () => { back = performance.now(); }); // when the page last came or went
let quiet = ''; setInterval(() => { // once whenever things go quiet: looking takes a moment itself
  const now = window.ready && !fell && !document.hidden && !query.has('hold') && state !== 'load' && (state !== 'play' || paused || dead) ? `${state} ${paused} ${!!dead} ${!!home?.in}` : ''; if (now && now !== quiet && !alive()) gone(state); quiet = now;
}, 1500);
const MADE = (import.meta.url.match(/\/(v\d+)\/js\//) || [])[1] || 'new'; // which version this is
async function boot() {
  knows = new Knows(store, MADE); const before = tries(); if (before) ui.trying();
  const got = await ask3d(canvas, query.has('keep') ? { preserveDrawingBuffer: true } : {}), { gl } = got; if (!gl) { ui.fail(got.say, got.again, got.about + knows.text); return; } canvas = got.canvas; kind = got.kind;
  try { r = new THREE.WebGLRenderer({ canvas, context: gl, antialias: false, depth: false, stencil: false, alpha: false }); } catch (e) { console.error(e); ui.fail('The game could not start its 3D drawing in this browser.', true, String(e && e.message)); return; }
  if (!gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) { ui.fail('This game needs a graphics feature (floating-point drawing) that this device does not have. A newer phone or computer will run it.'); return; }
  r.setPixelRatio(1); r.outputColorSpace = THREE.LinearSRGBColorSpace; r.autoClear = false; r.setClearColor(0, 0); alive = pulse(r, THREE, got.sure); r.debug.checkShaderErrors = query.has('debug'); canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); if (state === 'play' && !dead) pause(true); if (fell) return; if (!window.ready) { gone('lost, ' + at); return; } state = 'load'; fell = true; if (!query.has('q')) { settled(false); if (!document.hidden && performance.now() - back > 5000) knows.fail(tier, kind, 'lost, playing', 7); /* a device may well drop the pictures of a page that nobody is looking at: that says nothing about the level */ } ui.fail('The graphics were reset by your device. Reload the page to carry on.', true); });
  const saved = store.get('quality', 'auto'), delicate = ipad && !gl.getExtension('WEBGL_compressed_texture_s3tc'), plan = query.get('q') ? { tier: query.get('q'), rib: RIBS, climb: 0, wary: false } : knows.plan(guess(gl), delicate, before, saved !== 'auto' && TIERS[saved] ? saved : null);
  tier = plan.tier; wary = plan.wary; steps = plan.rib; spare.it = wary; if (!query.has('q')) settled = note(store, tier); q = { ...TIERS[tier], fxaa: 1, flat: thrifty(gl) }; 
  ui.tier(saved === 'auto' ? 'auto' : tier); sound.on = store.get('sound', true); sound.setMusic(store.get('music', true)); ui.toggles({ sound: sound.on, music: sound.music });
  try { early(look_(attire(saves.peek()))); } catch { /* it will be fetched later */ }
  try { const heard = sound.load(); await load(q, p => ui.progress(p * .92), async (t, n) => { r.initTexture(t); check('picture ' + n); await rest(); }); await Promise.race([heard, new Promise(f => setTimeout(f, 6000))]); /* a slow sound joins in later */ } catch (e) { console.error(e); if (fell) return; ui.fail('Part of the game did not arrive. Check your connection, then reload the page.', true); return; }
  world = new World(r, q, A); post = new Post(r, q); runner = new Unicorn(world, A.uniMan, A.uniBuf, { A: A.tex.uniA, D: A.tex.uniD, H: A.tex.hair }); fx = new Fx(world); trail = new Trail(world); dresser = new Dresser(world, runner, A.tex); home = new Home(r, q, world, runner, [A.uniMan, A.uniBuf, { A: A.tex.uniA, D: A.tex.uniD, H: A.tex.hair }], store, (me, id) => dresser.colours(outfit(me, id)), wary); home.alive = () => alive(); home.lost = () => gone('stable'); if (steps < RIBS) world.rib.mn.material = world.ribbon(steps || 1); if (!steps && !plan.climb) world.main.remove(world.rib.mn); { const l = knows.c.notes.map(n => n.split(', ').pop()).filter(n => /^[a-z0-9]{4}$/.test(n)); without([world.main, world.shad], l.filter((x, i) => l.indexOf(x) < i)); } /* a thing that has failed twice is left out: once may be bad luck */ saves.start(news, { best: store.get('best', 0), bestKids: store.get('bestKids', 0) }); await Promise.race([suit(wanted()).catch(e => console.error(e)), new Promise(f => setTimeout(f, 9000))]); cam = new THREE.PerspectiveCamera(60, 1, .12, 5000); cam.matrixAutoUpdate = true; main = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, generateMipmaps: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, samples: q.msaa, resolveDepthBuffer: false }); targets(); ui.progress(.95); await new Promise(f => setTimeout(f, 30)); try { check('shapes'); } catch { return; }
  // draw every place once behind the loading screen, so nothing compiles or uploads mid-run
  const good = knows.c.good, careful = wary && !(good && good.tier === tier && good.rib === steps && !plan.climb), byOne = careful ? slowly(r, (where, what) => { if (!alive()) check(`${where}, ${what}`); }) : (where, show) => show();
  let climb = careful && plan.climb ? { thing: world.rib.mn, name: 'rainbow', from: steps + 1, to: plan.climb, step: n => world.ribbon(n), good: n => { steps = n; knows.added(n); } } : null; // the rainbow has stopped a chip before, so it is put together step by step
  state = 'title'; fresh(7); try { pose(.016); camera(.016, .016); dresser.prime(true); trail.wear(dresser.now.trail); trail.prime(true); for (const k of [1, 0]) { runner.lod(k); dresser.wear.k = dresser.rider.k = k; dresser.prime(true); byOne('first pictures', () => world.prime(main, cam)); } dresser.prime(false); trail.prime(false); check('first pictures'); } catch (e) { console.error(e); if (fell) return; } const real = run; for (const t of [VEIL, DUSK, CAVE, HALLS, VALLEY]) { const g = run.line.seg.find(g => g.type === t) || run.line.seg[0]; run.s = g.s0 + (t === VEIL ? 2 : 30); run.x = 0; origin = Math.floor(run.s / 480) * 480; rig.s = run.s - 4; run.line.extend(run.s + 480); try { pose(.016); const s = camera(.016, .016); if (careful) { byOne('place ' + t, () => draw(.016, s), climb); climb = null; } draw(.016, s); check('all of place ' + t); } catch (e) { console.error(e); if (fell) return; } await new Promise(f => setTimeout(f, 0)); ui.progress(.95 + .01 * (5 - t)); } run = real; warm = false;
  if (!query.has('fixed')) try { rehearse(); await new Promise(f => setTimeout(f, 0)); await measure(); } catch (e) { console.error(e); if (fell) return; }
  ui.progress(1); if (query.has('play') || query.has('auto')) { start(query.has('kids')); } else { title(); if (saves.inside() && !saves.who() && saves.riders().length) showRiders(); } ui.ready(); kick(); window.ready = 1; setTimeout(() => { if (state === 'load' || fell || document.hidden) return; if (!alive()) gone('title'); }, 700); setTimeout(() => { peek = ok => { if (fell) return; if (!ok) gone('finished picture'); else if (alive()) { settled(); if (wary && tier !== 'ultra') knows.seen(tier, steps); } else gone('title'); }; }, 2500); (window.requestIdleCallback || (f => setTimeout(f, 2500)))(() => { dresser.wear.load().catch(() => { }); for (const n of ['things', 'kinds', 'who']) new Image().src = new URL(`../assets/ui_${n}.webp`, import.meta.url).href; if (!query.has('fixed')) setTimeout(() => home.get(), 1200); }); /* so that the wardrobe opens at once */
}
// for tests: step the game by hand
window.game = { get cam() { return cam; }, get trail() { return trail; }, get home() { return home; }, salonIn, salon, robe, saves, get dresser() { return dresser; }, GRADE, look, sound, rescale, pace, get mainRT() { return main; }, get renderer() { return r; }, get world() { return world; }, get run() { return run; }, get rig() { return rig; }, get state() { return state; }, get q() { return q; }, get res() { return res; }, step(n, dt = 1 / 60) { cancelAnimationFrame(raf); raf = 1; for (let i = 0; i < n; i++) { blind = i < n - 1; frame(dt); } blind = false; }, until(f, max = 2000, dt = 1 / 60) { let n = 0; blind = true; while (!f() && n++ < max) frame(dt); blind = false; return n; }, seek(s) { while (run.s < s && !run.dead) { if (bot) bot.think(); run.step(1 / 60); run.ev.length = 0; } origin = Math.floor(run.s / 480) * 480; rig.x = run.x; introT = 9; }, act, start, title, pause, crash: (w, o) => run.die(w, o), get runner() { return runner; }, get dead() { return dead; }, get frames() { return frames; },
  place(s) { run.s = s; run.t = run.P.timeAt(s); run.u = run.P.speedAt(s); if (run.line.S < s + 420) run.line.extend(s + 480); origin = Math.floor(s / 480) * 480; st.z = -(s - origin); runner.update(0, st); const c = camera(0, 0); draw(0, c); return c; } }; // stand her at s with time stopped, for the test that looks for jumps in the distance
boot();
