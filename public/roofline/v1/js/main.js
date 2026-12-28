// Roofline: start-up, the frame loop, the camera, input, and what happens when a run ends.
import * as THREE from '../lib/three.module.min.js';
import { load, A } from './assets.js';
import { World } from './world.js';
import { Post } from './post.js';
import { Runner } from './runner.js';
import { Run, Bot, OBST } from './logic.js';
import { Sound } from './sound.js';
import { UI } from './ui.js';
import { Fx } from './fx.js';
import { ask3d, cautious } from './gl.js';
import { Pace } from './pace.js';
import { thrifty } from './gpu.js';
import { LANE, ROOF, PITCH, GAP, SUN, STATION, BRICK, TUNNEL, BRIDGE, clamp, lerp, damp, smooth } from './config.js';

const store = { get(k, d) { try { const v = localStorage.getItem('roofline.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } }, set(k, v) { try { localStorage.setItem('roofline.' + k, JSON.stringify(v)); } catch { /* private mode: nothing is kept */ } } };
const query = new URLSearchParams(location.search), ipad = navigator.maxTouchPoints > 1 && /mac|ipad/i.test(navigator.platform || ''), coarse = matchMedia('(pointer: coarse)').matches || ipad, calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const V3 = THREE.Vector3, V2 = THREE.Vector2, stage = document.getElementById('stage'); let canvas = document.getElementById('view');
const ui = new UI({ coarse }), sound = new Sound();

// --- how much this machine can draw ------------------------------------------------------------------------
const TIERS = { // px: how many dots the 3D picture has at most; out: how many the finished picture is enlarged to
  low: { texSize: 512, aniso: 2, refl: .34, shadow: 1024, hq: 0, far: 240, lod0: 28, lod1: 80, mbTaps: 6, msaa: 0, px: .62e6, out: 1.0e6 },
  medium: { texSize: 512, aniso: 4, refl: .40, shadow: 1536, hq: 0, far: 290, lod0: 36, lod1: 100, mbTaps: 8, msaa: 4, px: 1.35e6, out: 2.2e6 },
  tablet: { texSize: 1024, aniso: 8, refl: .45, shadow: 2048, hq: 0, far: 310, lod0: 42, lod1: 112, mbTaps: 8, msaa: 4, px: 2.0e6, out: 3.7e6 },
  high: { texSize: 1024, aniso: 8, refl: .50, shadow: 2048, hq: 1, far: 330, lod0: 46, lod1: 120, mbTaps: 10, msaa: 4, px: 2.6e6, out: 3.7e6 },
  ultra: { texSize: 1024, aniso: 16, refl: .60, shadow: 3072, hq: 1, far: 330, lod0: 60, lod1: 150, mbTaps: 14, msaa: 4, px: 4.2e6, out: 5.2e6 },
};
function guess(gl) {
  let name = ''; try { const e = gl.getExtension('WEBGL_debug_renderer_info'); name = String(gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER)); } catch { /* not told */ }
  if (/swiftshader|llvmpipe|software|basic render/i.test(name)) return 'low'; if (coarse && Math.min(screen.width, screen.height) >= 700 && !/adreno \(tm\) [3-6]|mali-[t4]|mali-g[57]|powervr/i.test(name)) return ipad && gl.getExtension('WEBGL_compressed_texture_s3tc') ? 'high' : 'tablet'; /* a big screen held in the hand; the iPads that read a Mac's kind of picture have a Mac's kind of chip */ if (coarse || Math.min(screen.width, screen.height) < 700) return /adreno \(tm\) [3-5]|mali-[t4]|powervr/i.test(name) ? 'low' : 'medium';
  if (/rtx (30[789]|40|50)|rx (69|7[89]|90)|apple m\d+ (pro|max|ultra)/i.test(name)) return 'ultra';
  return /intel|uhd|iris|vega [3-9]\b/i.test(name) && !/arc/i.test(name) ? 'medium' : 'high';
}

const pace = new Pace(); let r, q, tier, world, post, runner, fx, main, refl, cam; const res = { w: 0, h: 0, fw: 0, fh: 0, scale: 1, cssW: 1, cssH: 1 };
function targets() { // make the buffers for this window, once, at full size
  const b = stage.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 3), W = Math.max(64, b.width), H = Math.max(64, b.height); res.cssW = W; res.cssH = H; ui.size(W, H);
  const size = px => { const k = Math.min(1, Math.sqrt(px / (W * H * dpr * dpr))); return [Math.max(64, Math.round(W * dpr * k)) & ~1, Math.max(64, Math.round(H * dpr * k)) & ~1]; }, [cw, ch] = size(q.px), [ow, oh] = size(Math.max(q.px, q.out)); if (canvas.width !== ow || canvas.height !== oh) r.setSize(ow, oh, false);
  if (cw !== res.fw || ch !== res.fh || main.samples !== q.msaa) { res.fw = cw; res.fh = ch; main.samples = q.msaa; main.dispose(); main.setSize(cw, ch); refl.setSize(Math.max(32, cw * q.refl | 0), Math.max(32, ch * q.refl | 0)); post.size(cw, ch); } rescale();
}
function rescale() { // a lower resolution only uses a corner of the same buffers: nothing is rebuilt, so nothing stutters
  const w = res.w = Math.max(64, Math.round(res.fw * res.scale)) & ~1, h = res.h = Math.max(64, Math.round(res.fh * res.scale)) & ~1; main.viewport.set(0, 0, w, h); post.region(w, h); world.U.uInvRes.value.set(1 / w, 1 / h);
}

// --- the state of play -------------------------------------------------------------------------------------
let played = false, state = 'load', paused = false, run, bot, origin = 0, time = 0, dead = null, introT = 9, resume = 1, slow = 1, shown = 0, best = store.get('best', 0), bestCoins = store.get('bestCoins', 0), runs = store.get('runs', 0);
const rig = { x: 0, y: 0, vy: 0, kick: 0, kv: 0, roll: 0, pitch: 0, s: 0, back: 4.4, up: 2.7, dip: 0, fov: 60, look: 0, hop: 0, hopT: 9, hopD: 0, shake: 0, lx: 0, ly: 0, ls: 0, side: 1 };
const fly = [], look = { mb: 0, bloom: .55, rays: 0, vig: .55, sat: 1.05, con: .5, expo: .95, fade: 0, gn: .013, hurt: 0, lift: new V3(), gain: new V3(1, 1, 1), gam: new V3(1, 1, 1), sun: new V2(), foe: new V2(), lat: new V2(), time: 0 };
// exposure and tint for each location: station, brick vault, tunnel, bridge
const GRADE = [{ expo: .95, sat: 1.04, con: .50, tint: [1.0, 1.0, .985] }, { expo: 1.0, sat: 1.05, con: .48, tint: [1.01, 1.0, .97] }, { expo: 1.0, sat: 1.0, con: .52, tint: [.985, 1.0, 1.015] }, { expo: .92, sat: 1.06, con: .52, bloom: .46, tint: [1.0, .995, 1.0], blue: 1 }];
const typeAt = s => { const g = run.line.seg.find(g => s < g.s1) || run.line.seg[run.line.seg.length - 1]; return g ? g.type : BRICK; };

function fresh(seed) { run = new Run(seed); origin = 0; dead = null; slow = 1; fly.length = 0; shown = 0; fx.clear(); runner.rag = null; runner.leap = 'leapA'; runner.mode = 'run'; runner.blend = 0; runner.phase = .1; runner.lean = runner.yaw = runner.pitch = 0; runner.visible = true; Object.assign(rig, { x: 0, y: 0, vy: 0, kick: 0, kv: 0, roll: 0, dip: 0, hop: 0, hopT: 9, shake: 0 }); look.hurt = 0; ui.coins(0, true); ui.distance(0); }
function title() { state = 'title'; paused = pace.running = false; fresh(20261 + Math.floor(Math.random() * 40)); bot = new Bot(run); run.t = 1.5; fade = 0; ui.show('title', { best }); }
function start() { if (paused) sound.pause(false); state = 'play'; paused = false; bot = query.has('auto') ? new Bot(run) : null; fresh(query.has('seed') ? +query.get('seed') : (Math.random() * 2 ** 31) | 0); if (query.has('auto')) bot = new Bot(run); introT = 0; resume = .25; fade = 0; ui.show('play'); sound.begin(); hint.reset(); pace.rest(.8); pace.begin(); played = true; kick(); }
function pause(on) { if (state !== 'play' || paused === on) return; paused = on; if (on) { ui.show('pause', { quality: tier }); sound.pause(true); } else { ui.show('play'); sound.pause(false); resume = 0; pace.rest(); } kick(); }

// one-line reminders during the first runs, shown just before each first obstacle
const hint = {
  need: null, seen: {}, reset() { this.need = runs < 2 && best < 900 ? new Set(['jump', 'slide', 'left', 'right']) : null; this.cur = null; ui.hint(null); },
  step() { if (!this.need || !this.need.size) return; if (this.cur) { if (run.s > this.cur.S + 1) { this.cur = null; ui.hint(null); } return; } for (const p of run.line.path) if (p.S > run.s && p.S - run.s < run.u * 1.05 && this.need.has(p.act)) { this.cur = p; ui.hint(p.act); return; } },
  did(a) { if (this.cur && this.cur.act === a) { this.need.delete(a); this.cur = null; ui.hint(null, true); } },
};

// --- a run ends --------------------------------------------------------------------------------------------
function crash(why, o) {
  const u = run.u, line = run.line, ride = o && o.tr ? o.tr.v : 0, roofs = line.trains.map(t => { const a = run.trainPos(t); return { t, l: t.lane, a, b: t.S2 === Infinity ? 1e9 : a + t.n * PITCH - GAP }; });
  dead = { why, t: 0, w: 1, ride, back: 0, s: run.s, cam: u * .8, stop: why === 'low' ? run.obsPos(o) - 3.3 : 1e9 }; const os = o ? run.obsPos(o) : 0, org = origin, D = o && OBST[o.type];
  const ground = (x, z, y) => { const s = org - z; if (o && o.type === 'unit' && Math.abs(x - o.x) < 1.1 && s > os - .1 && s < os + 1.55 && y > ROOF + .82) return ROOF + .95; if (y > ROOF - .35) { const l = Math.round(clamp(x / LANE, -1, 1)); if (Math.abs(x - l * LANE) < 1.62 && roofs.some(f => f.l === l && s > f.a - .02 && s < f.b + .02)) return ROOF; } return .34; };
  const side = {}, wall = (p, i, rad) => { // things a body cannot pass through
    const s = org - p.z; if (o && Math.abs(p.x - o.x) < 1.3) { const y = p.y - ROOF, on = o.type === 'low' ? y > .92 && y < 1.95 : y < (o.type === 'unit' ? .92 : .98); side[i] ??= s < os + .02; if (side[i]) { if (on && s > os - rad) p.z = org - (os - rad); else if (!on && s > os + rad) side[i] = false; } }
    if (p.y < ROOF - .06 || why === 'fall') for (const f of roofs) if (Math.abs(p.x - f.l * LANE) < 1.6) { const a = why === 'fall' ? run.trainPos(f.t) : f.a, b = f.b; if (s > a - rad && s < a + 1.2) p.z = org - (a - rad); else if (s < b + rad && s > b - 1.2) p.z = org - (b + rad); }
  };
  const vel = new V3(run.vx * .30, why === 'fall' ? Math.min(run.vy * .8, -4) : why === 'low' ? .4 : 1.2 + run.vy * .12, -u * (why === 'fall' ? .55 : why === 'unit' ? .30 : why === 'low' ? .30 : .40));
  runner.ragStart(vel, ground, (j, p, v) => { const y = p.y - ROOF, low = /Foot|Calf/.test(j), high = /Head|Neck|UpperArm|Forearm/.test(j); if (why === 'low') { if (high) { v.z *= -.30; v.y -= .9; } else if (low) { v.z *= .95; v.y += 2.6; } else v.z *= .45; } else if (why === 'bar' || why === 'unit') { if (y < .8) v.z *= -.05; else { v.z *= 1.15; v.y += .5; } if (high) v.y += .3; } v.x += (Math.random() - .5) * 1.2; v.y += Math.random() * .6; }, wall);
  slow = .10; rig.shake = calm ? 0 : 1; sound.event('crash', { why }); if (o) fx.burst(run.x, ROOF + .2, os, u, true); else fx.burst(run.x, ROOF - 1, run.s + .5, u, false); ui.hint(null); try { navigator.vibrate && navigator.vibrate([40, 30, 70]); } catch { /* not allowed */ }
}
function finish() {
  state = 'over'; pace.running = false; store.set('fit', [tier, +res.scale.toFixed(2)]); runs++; const m = Math.floor(run.s), rec = m > best && best > 0; if (m > best) best = m; if (run.coins > bestCoins) bestCoins = run.coins; store.set('best', best); store.set('bestCoins', bestCoins); store.set('runs', runs); ui.coins(run.coins); ui.show('over', { m, coins: run.coins, best, record: rec, why: dead.why, stops: run.line.all.filter(g => g.s0 < run.s).map(g => ({ type: g.type, p: (run.s - g.s0) / (g.s1 - g.s0) })) }); sound.event('over', { record: rec });
}

// --- one step of the world ---------------------------------------------------------------------------------
const tmp = new V3(), tmp2 = new V3(), st = { speed: 0, air: 0, lean: 0, yaw: 0, pitch: 0, x: 0, y: 0, z: 0, wind: 0, rate: 1 };
function simulate(dt) {
  if (dead) { run.step(dt * dead.w); return; } let left = dt; const h = 1 / 120; while (left > 1e-6 && !run.dead) { const d = Math.min(h, left); left -= d; if (bot) bot.think(); run.step(d); }
  for (const e of run.ev) switch (e.e) {
    case 'jump': st.air = 0; runner.jump(st); sound.event('jump'); hint.did('jump'); break;
    case 'land': if (!e.slide) runner.go('land', .06, st); rig.kv -= Math.min(2.4, Math.abs(e.v) * .16); sound.event('land', { v: e.v }); fx.spray(run.x, ROOF + .03, run.s, run.u, 34, 1.3); break;
    case 'slide': runner.side = Math.random() < .5 ? 1 : -1; if (!e.again) runner.go('slide', .11, st); sound.event('slide'); hint.did('slide'); break;
    case 'up': runner.phase = .30; runner.go('run', .16, st); sound.event('up'); break;
    case 'switch': rig.hopT = 0; rig.hopD = e.d; sound.event('switch', { d: e.d }); hint.did(e.d < 0 ? 'left' : 'right'); break;
    case 'edge': sound.event('edge', { d: e.d }); break;
    case 'edgeoff': runner.leap = 'leapA'; runner.go('fall', .16, st); break;
    case 'coin': collect(e.c, e.n); break;
    case 'clear': sound.event('clear', { type: e.o.type, x: e.o.x - run.x }); break;
    case 'die': if (state === 'title') { fresh(20261 + Math.floor(Math.random() * 40)); bot = new Bot(run); run.t = 1.5; fade = 0; return; } crash(e.why, e.o); break;
  }
  if (run.mode === 'fall' && runner.mode === 'air') runner.go('fall', .18, st); run.ev.length = 0;
}
function collect(c, n) { sound.event('coin', { n }); if (state !== 'play') return; if (fly.length > 14) { shown++; ui.coins(shown); } else fly.push({ wx: c.x, wy: ROOF + c.y, ws: c.s, t: 0, x: 0, y: 0, z: 0, k: 1, a: time * 3.1 + c.s * .22, p: null }); }

let skid = 0;
function pose(dt) { // where the runner is and how he leans
  const land = rig.hopT < .22 && run.mode === 'run' ? Math.sin(rig.hopT / .22 * Math.PI) * .16 : 0; rig.hopT += dt; const v = clamp(run.vx, -26, 26);
  st.speed = run.u; st.air = run.mode === 'air' ? run.modeT / run.T : st.air; st.lean = -v * .0125 * (run.mode === 'slide' ? .5 : 1); st.yaw = -v * .017; st.pitch = run.mode === 'air' ? -.04 : 0; st.x = run.x; st.y = ROOF + run.y + land; st.z = -(run.s - origin); st.wind = .55 + run.u / 40; st.rate = 1 + Math.abs(v) * .006;
  runner.update(dt, st); if (runner.step && state !== 'load') { sound.event('step', { side: runner.step, v: run.u }); if (run.y <= .01) fx.spray(run.x + runner.step * .1, ROOF + .02, run.s - .1, run.u, 6, .75); }
  if (run.mode === 'slide') { skid += dt * 210; while (skid > 1) { skid--; fx.spray(run.x, ROOF + .04, run.s - .15 + Math.random() * .7, run.u, 1, 1.15); } }
}

// --- the camera --------------------------------------------------------------------------------------------
const camP = new V3();
function camera(dt, real) {
  const asp = res.cssW / res.cssH, p = smooth(1.45, .56, asp), back = lerp(3.95, 6.5, p), up = lerp(2.70, 3.75, p), pitch = lerp(-12.8, -16.5, p), f0 = lerp(60, 73, p), fast = clamp((run.u - 17) / 19, 0, 1), J = joints(); let s, x, y, yaw = 0, roll = 0, pit = pitch, fov = f0 + fast * 5;
  rig.kv += (-rig.kick * 190 - rig.kv * 17) * dt; rig.kick += rig.kv * dt; rig.shake = Math.max(0, rig.shake - real * 1.5);
  if (state === 'title') { // a slow drift round the runner while the title is up
    const t = time * .11, a = Math.sin(t) * .62 + .1, d = lerp(4.6, 5.6, p); rig.x = damp(rig.x, run.x, 5, dt); s = run.s - Math.cos(a) * d; x = rig.x * .92 + Math.sin(a) * d * .62; y = ROOF + 1.55 + .55 * Math.sin(t * .7 + 1); yaw = Math.atan2(x - rig.x, Math.cos(a) * d + 5.5) * 57.3; pit = -3.5 - 2.5 * Math.sin(t * .7 + 1); fov = lerp(52, 66, p); rig.dip = 0; if (asp < 1) { pit += 3; }
  } else {
    if (!dead) { rig.x = damp(rig.x, run.x * lerp(.90, .94, p), 10.5, dt); rig.dip = damp(rig.dip, run.mode === 'slide' ? 1 : 0, 9, dt); rig.y = damp(rig.y, Math.max(run.y, -1.2) * .34, 12, dt); rig.s = run.s - back; rig.back = back; }
    else { // ease to a stop behind him, then ride along with the train he landed on
      dead.cam *= Math.exp(-2.6 * dt); dead.s += dead.cam * dt; const want = Math.min(dead.s - dead.back - back * .92, origin - J[2].z - lerp(3.3, 5.2, p)); rig.s = damp(rig.s - dead.ride * dead.w * dt, Math.min(want, dead.stop - dead.back), 8, dt); rig.x = damp(rig.x, J[2].x * .9, 5, real); rig.y = damp(rig.y, dead.why === 'fall' ? .25 : -.62, 3.2, real); }
    s = rig.s; x = rig.x; y = ROOF + up + rig.y - rig.dip * .66 + rig.kick * .10; roll = -run.vx * .0032 * (dead ? 0 : 1); rig.roll = damp(rig.roll, calm ? 0 : roll, 10, dt); roll = rig.roll; yaw = -run.vx * .055 * (dead ? 0 : 1); rig.look = damp(rig.look, calm ? 0 : yaw, 9, dt); yaw = rig.look; pit += rig.dip * 2.2 + rig.kick * .9 + clamp(run.y, -.4, 2) * -.55;
    if (!calm && !dead) { const a = runner.phase * Math.PI * 4; if (runner.mode === 'run') { y += Math.sin(a) * .016; roll += Math.sin(a * .5) * .0016; } let near = 0; for (const t of run.line.trains) if (t.v) { const a = t.s - run.s, b = a + t.n * PITCH; near = Math.max(near, Math.exp(-(a > 0 ? a : b < 0 ? -b : 0) / 9)); } near *= Math.min(1, dt * 60); // the roof trembles as a train goes by
      y += (Math.sin(time * 23.1) + Math.sin(time * 37.7)) * .0028 * (1 + fast + near * 2.6); roll += Math.sin(time * 29.3) * .0011 * near; x += Math.sin(time * 19.3) * .003 * (1 + fast); }
    if (dead) { pit = lerp(pitch, dead.why === 'fall' ? -27 : -21, smooth(0, .9, dead.t)); fov = f0 + fast * 5 * (1 - smooth(0, .8, dead.t)); }
    if (introT < 1.6) { // the run opens low and beside him, then the camera climbs into place
      introT += real; const e = 1 - smooth(0, 1.5, introT); s = lerp(s, run.s - lerp(2.5, 3.6, p), e); x = lerp(x, run.x - lerp(2.3, 1.7, p), e); y = lerp(y, ROOF + .95, e); yaw = lerp(yaw, -Math.atan2(run.x + .25 - x, run.s + 2.2 - s) * 57.3, e); pit = lerp(pit, 1.5, e); fov = lerp(fov, lerp(54, 66, p), e); }
    if (rig.shake > 0) { const k = rig.shake * rig.shake; x += Math.sin(time * 97 + 1) * .09 * k; y += Math.sin(time * 121) * .08 * k; roll += Math.sin(time * 83) * .02 * k; }
  }
  camP.set(x, y, -(s - origin)); cam.fov = fov; cam.aspect = res.cssW / res.cssH; cam.position.copy(camP); cam.rotation.set(pit * Math.PI / 180, yaw * Math.PI / 180, roll, 'YXZ'); cam.updateProjectionMatrix();
  // while the title is up, slide the picture so he runs clear of the words
  rig.side = damp(rig.side, state === 'title' ? 1 : 0, 3.2, real); if (rig.side > .001) { const e = cam.projectionMatrix.elements; e[8] = -lerp(.52, 0, p) * rig.side; e[9] = -lerp(.04, .30, p) * rig.side; } cam.updateMatrixWorld(); cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
  // how far the camera moved this frame, for motion blur
  const du = Math.max(run.u, 4), e = look.lat, tx = .5 / (Math.tan(fov * Math.PI / 360) * cam.aspect), ty = .5 / Math.tan(fov * Math.PI / 360); if (real > 0) { const ix = (x - rig.lx) / Math.max(dt, 1e-3), iy = (y - rig.ly) / Math.max(dt, 1e-3); e.set(clamp(-ix / du * tx, -.5, .5), clamp(-iy / du * ty, -.4, .4)); } rig.lx = x; rig.ly = y; return s;
}
const jv = [new V3(), new V3(), new V3()]; function joints() { runner.joint('L Foot', jv[0]); runner.joint('R Foot', jv[1]); runner.joint('Pelvis', jv[2]); return jv; }

// --- drawing one frame -------------------------------------------------------------------------------------
function coinsHome(dt) { // collected coins sail up to the counter
  const [hx, hy, hr] = ui.coinSpot(), D = 1.7, f = res.cssH / 2 / Math.tan(cam.fov * Math.PI / 360), k1 = hr * D / f / .34; const tx = (hx / res.cssW * 2 - 1) * Math.tan(cam.fov * Math.PI / 360) * cam.aspect * D, ty = (1 - hy / res.cssH * 2) * Math.tan(cam.fov * Math.PI / 360) * D;
  for (let i = fly.length - 1; i >= 0; i--) { const c = fly[i]; if (!c.p) { c.p = tmp.set(c.wx, c.wy, -(c.ws - origin)).applyMatrix4(cam.matrixWorldInverse).clone(); if (c.p.z > -1.2) c.p.z = -1.2; } c.t += dt / .42; const t = Math.min(1, c.t), e = t * t * (3 - 2 * t), l = 1 - (1 - t) * (1 - t); tmp2.set(lerp(c.p.x, tx, e), lerp(c.p.y, ty, l), lerp(c.p.z, -D, e)).applyMatrix4(cam.matrixWorld); c.x = tmp2.x; c.y = tmp2.y; c.z = tmp2.z; c.k = lerp(1, k1, e); c.a += dt * lerp(9, 14, e); if (c.t >= 1) { fly.splice(i, 1); shown++; ui.coins(shown); } }
}
let expo = 1, fade = 0, blind = false; const cur = [1, 1, 1];
function draw(dt, camS) {
  const U = world.U, seg = run.line.seg, ent = run.entities(); ent.fly = fly; const t = typeAt(camS + 6), g = GRADE[t]; look.sat = damp(look.sat, g.sat, 2.5, dt); look.con = damp(look.con, g.con, 2.5, dt); look.bloom = damp(look.bloom, g.bloom || .55, 2, dt); expo = damp(expo, g.expo, 1.8, dt); for (let i = 0; i < 3; i++) cur[i] = damp(cur[i], g.tint[i], 2.5, dt); look.gain.set(...cur); const bl = look.lift.z = damp(look.lift.z, (g.blue || 0) * .017, 2, dt); look.lift.y = bl * .28; look.expo = expo;
  U.uCam.value.copy(cam.position); U.uTime.value = time % 3600; U.uFoc.value = res.h / 2 / Math.tan(cam.fov * Math.PI / 360); const J = joints(); for (let i = 0; i < 3; i++) U.uBlob.value[i].copy(J[i]);
  world.fill(seg, origin, camS, ent, time); world.shadow(cam.position); if (q.refl) world.reflect(cam.position, cam.matrixWorldInverse, cam.projectionMatrix, refl);
  U.uInvVP.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).invert(); world.begin(main); r.render(world.main, cam);
  tmp.set(...SUN).multiplyScalar(500).add(cam.position).project(cam); look.sun.set(tmp.x * .5 + .5, tmp.y * .5 + .5); const ahead = tmp.z < 1; tmp.set(0, 0, -1e4).add(cam.position).project(cam); look.foe.set(tmp.x * .5 + .5, tmp.y * .5 + .5);
  const facing = tmp.z < 1; look.mb = calm || !facing ? 0 : (dead ? Math.min(dead.cam, run.u) * slow : run.u) * .0062 * clamp(pace.hold * 60, .65, 1.85) * (state === 'title' ? .8 : 1); /* a picture that stays up longer is smeared further, as film is */ look.rays = world.outdoors && ahead ? .16 : 0; look.time = time % 61; look.fade = fade * fade * (3 - 2 * fade); post.run(main.texture, look, null);
}

// --- the loop ----------------------------------------------------------------------------------------------
let raf = 0, frames = 0; pace.onsize = s => { res.scale = s; if (state !== 'load') rescale(); }; pace.bare = () => { q.msaa = 0; if (q.refl > .26) { q.refl = .25; res.fw = 0; } targets(); };
function kick() { if (!raf && !query.has('hold')) raf = requestAnimationFrame(tick); }
function tick(now) {
  raf = 0; if (state === 'load' || document.hidden) return; const dt = pace.tick(now); if (dt && !paused && !query.has('fixed')) pace.watch(dt);
  if (paused) frame(0); else { if (dt) frame(dt); kick(); }
}
function frame(dt) {
  if (resume < 1) resume = Math.min(1, resume + dt / 1.1); let k = resume < 1 ? .12 + .88 * smooth(0, 1, resume) : 1;
  if (dead) { dead.t += dt; slow = dead.t < .07 ? .06 : lerp(.34, .95, smooth(.35, 1.2, dead.t)); k = slow; look.hurt = smooth(.02, .5, dead.t) * .6; look.vig = lerp(.55, .76, smooth(0, .8, dead.t)); for (const c of run.line.coins) if (!c.got && c.s < dead.s + 9 && (c.k -= dt * 4.5) < .03) c.got = true; if (dead.t > (dead.why === 'fall' ? 1.25 : 1.75) && state === 'play') finish(); } else look.vig = damp(look.vig, .55, 4, dt);
  const d = dt * k; time += d; fade = Math.min(1, fade + dt * 2.6); if (!runner.rag) while (run.s - origin > 960) origin += 480; if (d > 0) { simulate(d); if (!dead) pose(d); else { dead.w = dead.t > 4 ? 0 : Math.exp(-.8 * dead.t); dead.back += dead.ride * dead.w * d; runner.update(d, st); runner.pos.z += dead.back; runner.U.uAt.value.copy(runner.pos); } }
  fx.step(d); const s = camera(d, dt); coinsHome(d); if (!blind) draw(dt, s); if (state === 'play' && !dead) { ui.distance(run.s); hint.step(); } else if (state === 'title' && run.s > 1500) { const v = ui.view; title(); if (v !== 'title') ui.show(v); }
  sound.update(dt, { u: dead ? dead.cam * slow : run.u, type: typeAt(s + 4), next: 0, state, dead: !!dead, x: run.x, trains: run.line.trains, deco: run.line.deco, s: run.s, mode: run.mode, line: run.line }); frames++;
}
// --- input -------------------------------------------------------------------------------------------------
const act = a => { if (state === 'play' && !paused && !dead && introT > .15) run.input(a); };
const KEYS = { ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', ArrowUp: 'jump', KeyW: 'jump', Space: 'jump', ArrowDown: 'slide', KeyS: 'slide' };
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return; const a = KEYS[e.code]; if (a && state === 'play' && !paused) { e.preventDefault(); if (!e.repeat) { ui.input(false); act(a); } return; } if (e.repeat) return; const onButton = document.activeElement && document.activeElement.tagName === 'BUTTON';
  if (e.code === 'Escape' || e.code === 'KeyP') { if (state === 'play' && !dead) { e.preventDefault(); pause(!paused); } } else if (e.code === 'KeyM') { toggleSound(); } else if (e.code === 'Enter' || e.code === 'Space') { if (onButton) return; e.preventDefault(); go(); } else if (a) e.preventDefault();
});
function go() { if ((state === 'title' && ui.view === 'title') || (state === 'over' && performance.now() - ui.since > 350)) { sound.unlock(); start(); } else if (state === 'play' && paused) { sound.unlock(); pause(false); } }
{ // a swipe acts while the finger is still moving. One stroke is one move; turning a corner, doubling back or pausing starts the next.
  // Every finger is followed by itself: a thumb resting on the glass, as when an iPad is held, gets in nobody's way
  const down = new Map(), T = () => clamp(Math.min(res.cssW, res.cssH) * .058, 18, 34), NOT = 'button,a,.small'; let last = null, moved = false;
  stage.addEventListener('pointerdown', e => {
    if (e.pointerType === 'touch') ui.input(true); if (e.target.closest(NOT) || (e.pointerType === 'mouse' && e.button)) return; if (!down.size) moved = false; down.set(e.pointerId, { x: e.clientX, y: e.clientY, px: e.clientX, py: e.clientY, pt: e.timeStamp, dir: null }); try { stage.setPointerCapture(e.pointerId); } catch { /* fine without */ }
  });
  stage.addEventListener('pointermove', e => {
    const f = down.get(e.pointerId); if (!f) return; const ev = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    for (const m of ev.length ? ev : [e]) {
      const mx = m.clientX - f.px, my = m.clientY - f.py, dir = f.dir; if (m.timeStamp - f.pt > 130) { f.x = f.px; f.y = f.py; f.dir = null; } f.px = m.clientX; f.py = m.clientY; if (mx || my) f.pt = m.timeStamp;
      if (f.dir) { const flat = dir === 'left' || dir === 'right', on = dir === 'left' ? -mx : dir === 'right' ? mx : dir === 'jump' ? -my : my; if (on > 0 && on >= Math.abs(flat ? my : mx)) { f.x = f.px; f.y = f.py; } }
      const dx = f.px - f.x, dy = f.py - f.y, ax = Math.abs(dx), ay = Math.abs(dy); if (Math.max(ax, ay) < T() * (f.dir ? 1.25 : 1)) continue; const d = ax > ay * 1.05 ? (dx < 0 ? 'left' : 'right') : ay > ax * 1.05 ? (dy < 0 ? 'jump' : 'slide') : null; if (!d) continue;
      if (!(last && last.d === d && last.id !== e.pointerId && m.timeStamp - last.t < 160)) act(d); /* two fingers together are one swipe */ last = { d, id: e.pointerId, t: m.timeStamp }; f.dir = d; f.x = f.px; f.y = f.py; moved = true;
    }
  });
  const up = e => { down.delete(e.pointerId); }; stage.addEventListener('pointerup', up); stage.addEventListener('pointercancel', up); stage.addEventListener('click', e => { if (state !== 'play' && !moved && !e.target.closest(NOT) && !['options', 'credits', 'pause'].includes(ui.view)) go(); });
  // two fingers on the trackpad of a Mac: the picture is pushed along for a while after they have left it, and that must not count again
  let wx = 0, wy = 0, wt = 0, low = 0, used = 0, wheel = false; addEventListener('wheel', e => {
    if (state !== 'play' || paused) return; e.preventDefault(); const k = (e.deltaMode ? 16 : 1) * (e.webkitDirectionInvertedFromDevice === false ? -1 : 1), dx = e.deltaX * k, dy = e.deltaY * k, m = Math.hypot(dx, dy), t = e.timeStamp; if (t - wt > 170) { wx = wy = used = 0; wheel = m >= 60 && !e.deltaX; low = m; } else if (used && t - used > 110 && m > low * 1.9 + 7) { wx = wy = used = 0; low = m; } wt = t; low = Math.min(low, m); if (used || wheel) return; wx += dx; wy += dy; const ax = Math.abs(wx), ay = Math.abs(wy); if (Math.max(ax, ay) < 38) return; used = t; low = m; act(ax > ay ? (wx > 0 ? 'left' : 'right') : wy > 0 ? 'jump' : 'slide');
  }, { passive: false });
  for (const n of ['touchstart', 'touchmove']) stage.addEventListener(n, e => { if ((state === 'play' || n === 'touchmove') && !e.target.closest('button,a,.sheet') && e.cancelable) e.preventDefault(); }, { passive: false }); for (const n of ['contextmenu', 'dragstart', 'selectstart', 'gesturestart']) stage.addEventListener(n, e => e.preventDefault());
}
function toggleSound() { sound.on = !sound.on; if (sound.on) sound.unlock(); store.set('sound', sound.on); ui.toggles({ sound: sound.on, music: sound.music }); }
ui.on = { rate: () => [played && pace.say(state === 'play' ? 'in this run' : 'in the last run'), sound.say()].filter(Boolean).join(' '), play: go, again: go, resume: () => { sound.unlock(); pause(false); }, pause: () => pause(true), restart: () => { sound.unlock(); start(); }, quit: () => { sound.pause(false); title(); pace.rest(); kick(); }, sound: () => { sound.unlock(); toggleSound(); }, music: () => { sound.unlock(); sound.setMusic(!sound.music); store.set('music', sound.music); ui.toggles({ sound: sound.on, music: sound.music }); },
  quality: n => { store.set('quality', n); if (n === tier) return; ui.reload(); } , full: () => { try { const d = document; if (d.fullscreenElement) d.exitFullscreen(); else d.documentElement.requestFullscreen().catch(() => { }); } catch { /* refused */ } } };
document.addEventListener('visibilitychange', () => { if (document.hidden) { if (state === 'play' && !dead) pause(true); sound.pause(true); } else { pace.rest(); if (!paused) sound.pause(false); kick(); } });
addEventListener('blur', () => { if (state === 'play' && !dead && !query.has('auto')) pause(true); });
for (const n of ['click', 'keydown']) addEventListener(n, () => sound.unlock(), true); for (const n of ['pointerup', 'touchend']) addEventListener(n, () => sound.wake(), true);
let sizing = 0; const onSize = () => { cancelAnimationFrame(sizing); sizing = requestAnimationFrame(() => { if (!r || state === 'load') return; targets(); if (paused) { kick(); } }); }; addEventListener('resize', onSize); addEventListener('orientationchange', onSize); if (window.ResizeObserver) new ResizeObserver(onSize).observe(stage);

// A browser gets code ready as it is first used, and that can hold a picture up. So run through a little of every place first, out of sight and with nothing drawn
function rehearse() {
  const until = performance.now() + 300, { render } = r, finishing = post.run, was = [state, bot]; r.render = post.run = () => { }; state = 'play';
  try { for (let round = 0; performance.now() < until && round < 4; round++) { fresh(5 + round); bot = new Bot(run); introT = 0; for (const s of [3, 90, 260, 420, 620, 900, 1300]) { while (run.s < s && !run.dead) { bot.think(); run.step(1 / 60); run.ev.length = 0; } origin = Math.floor(run.s / 480) * 480; for (let i = 0; i < 26 && !dead && performance.now() < until; i++) frame(1 / 60); } } }
  finally { r.render = render; post.run = finishing; [state, bot] = was; dead = null; fresh(7); }
}

// Time a few pictures of the two busiest views, at full size and smaller, so that even the first run starts at a size this device can keep up with
function measure() {
  const gl = r.getContext(), px = new Uint8Array(4), now = () => performance.now(), z = store.get('fit', null), before = z && z[0] === tier ? +z[1] || 0 : 0, size = k => { res.scale = k; rescale(); };
  const time = n => { const t = now(); for (let i = 0; i < n; i++) { pose(.016); draw(.016, camera(.016, .016)); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); } return (now() - t) / n; }; // reading one dot back waits until the picture is really done
  const stand = (type, on) => { const g = run.line.seg.find(g => g.type === type); if (!g) return; const s = g.s0 + on; run.s = s; run.x = 0; origin = Math.floor(s / 480) * 480; rig.s = s - 4; run.line.extend(s + 480); }; let A = 0, B = 0;
  size(1); stand(BRIDGE, 70); time(1); /* the driver may still be busy with what loading gave it to do: let that finish first */ if (Math.min(time(1), time(1)) > 150) { pace.know(1e3, 1, before); size(pace.scale); return; }
  for (let i = 0, t = now(); i < 14 && now() - t < 90; i++) time(1); // a graphics chip that has been idle takes a moment to get going
  for (const [type, on] of [[BRIDGE, 70], [STATION, 20]]) { stand(type, on); let a = 1e9, b = 1e9; for (let i = 0; i < 2; i++) { size(1); a = Math.min(a, time(3)); size(.7); b = Math.min(b, time(3)); if (a > 60) break; } if (a > A) { A = a; B = b; } }
  const b = clamp((A - B) / .51, A * .35, A); /* at least a third of the work goes with the size, whatever a stray hiccup says */ pace.know(Math.max(0, A - b), b, before); size(pace.scale);
}

// --- start-up ----------------------------------------------------------------------------------------------
let LIGHTER = false, fell = false; // is there a lighter picture to fall back on? Has the device thrown the pictures away?
async function boot() {
  const lighter = cautious(store);
  const got = await ask3d(canvas, query.has('keep') ? { preserveDrawingBuffer: true } : {}), { gl } = got; if (!gl) { ui.fail(got.say, got.again, got.about); return; } canvas = got.canvas;
  try { r = new THREE.WebGLRenderer({ canvas, context: gl, antialias: false, depth: false, stencil: false, alpha: false }); } catch (e) { console.error(e); ui.fail('The game could not start its 3D drawing in this browser.', true, String(e && e.message)); return; }
  if (!gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) { ui.fail('This game needs a graphics feature (floating-point drawing) that this device does not have. A newer phone or computer will run it.'); return; }
  r.setPixelRatio(1); r.outputColorSpace = THREE.LinearSRGBColorSpace; r.autoClear = false; r.setClearColor(0, 0); r.debug.checkShaderErrors = query.has('debug'); canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); if (state === 'play' && !dead) pause(true); state = 'load'; fell = true; if (!query.has('q')) store.set('opening', tier); if (!window.ready && LIGHTER) { ui.reload(); return; } ui.fail('The graphics were reset by your device. Reload the page to carry on.', true); });
  const saved = store.get('quality', 'auto'); tier = query.get('q') || lighter(saved !== 'auto' && TIERS[saved] ? saved : guess(gl)); LIGHTER = tier !== 'low' && !query.has('q'); if (!query.has('q')) { store.set('opening', tier); addEventListener('pagehide', () => { if (!window.ready && !fell) store.set('opening', null); }); } q = { ...TIERS[tier], fxaa: 1 }; thrifty(gl); ui.tier(saved === 'auto' ? 'auto' : tier); sound.on = store.get('sound', true); sound.setMusic(store.get('music', true)); ui.toggles({ sound: sound.on, music: sound.music });
  try { const heard = sound.load(); await load(q, p => ui.progress(p * .92)); await Promise.race([heard, new Promise(f => setTimeout(f, 6000))]); /* a slow sound joins in later */ } catch (e) { console.error(e); ui.fail('Part of the game did not arrive. Check your connection, then reload the page.', true); return; }
  world = new World(r, q, A); post = new Post(r, q); runner = new Runner(world, A.runMan, A.runBuf, A.runT); fx = new Fx(world); cam = new THREE.PerspectiveCamera(60, 1, .12, 5000); cam.matrixAutoUpdate = true; const hf = { type: THREE.HalfFloatType, generateMipmaps: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }; main = new THREE.WebGLRenderTarget(4, 4, { ...hf, samples: q.msaa, resolveDepthBuffer: false }); refl = new THREE.WebGLRenderTarget(4, 4, { ...hf, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); world.U.tRefl.value = refl.texture; targets(); ui.progress(.95); await new Promise(f => setTimeout(f, 30));
  // draw every location once behind the loading screen, so nothing compiles or uploads mid-run
  state = 'title'; fresh(7); const real = run; for (const t of [BRIDGE, STATION, TUNNEL, BRICK]) { const g = run.line.seg.find(g => g.type === t) || run.line.seg[0]; run.s = g.s0 + (t === BRIDGE ? 60 : 30); run.x = 0; origin = Math.floor(run.s / 480) * 480; rig.s = run.s - 4; run.line.extend(run.s + 480); try { pose(.016); const s = camera(.016, .016); draw(.016, s); } catch (e) { console.error(e); } await new Promise(f => setTimeout(f, 0)); ui.progress(.95 + .012 * (4 - t)); } run = real;
  if (!query.has('fixed')) try { rehearse(); await new Promise(f => setTimeout(f, 0)); measure(); } catch (e) { console.error(e); }
  ui.progress(1); if (query.has('play') || query.has('auto')) { start(); } else title(); ui.ready(); kick(); window.ready = 1; setTimeout(() => { if (state !== 'load') store.set('opening', null); }, 3000);
}
// for tests: step the game by hand
window.game = { sound, pace, ui, targets, rescale, look, get cam() { return cam; }, get runner() { return runner; }, get renderer() { return r; }, get world() { return world; }, get run() { return run; }, get rig() { return rig; }, get state() { return state; }, get q() { return q; }, get res() { return res; }, step(n, dt = 1 / 60) { cancelAnimationFrame(raf); raf = 1; for (let i = 0; i < n; i++) { blind = i < n - 1; frame(dt); } blind = false; }, until(f, max = 2000, dt = 1 / 60) { let n = 0; blind = true; while (!f() && n++ < max) frame(dt); blind = false; return n; }, seek(s) { while (run.s < s && !run.dead) { if (bot) bot.think(); run.step(1 / 60); run.ev.length = 0; } origin = Math.floor(run.s / 480) * 480; rig.x = run.x; introT = 9; }, act, start, title, pause, crash: (w, o) => run.die(w, o), get dead() { return dead; }, get frames() { return frames; } };
boot();
