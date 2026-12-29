// At home: who is in the stable and who stands where, the walk in, and the floor that shows it all again upside down.
import * as THREE from '../lib/three.module.min.js';
import { Stable, HOMESUN, homely } from './stable.js';
import { Unicorn } from './uni.js';
import { HOME } from './moods.js';
import { UNICORNS, open } from './outfit.js';
import { ROOF, clamp, lerp, damp, smooth } from './config.js';
const V3 = THREE.Vector3, V4 = THREE.Vector4, STALL = i => [i % 2 ? 1 : -1, -2.77 * [1, 2, 3, 0, 4][i >> 1]]; // the side and the middle of each stall, first unicorn first
const HALL = 1; // which version of the hall a delicate device has tried
const ROAD = 12.72; // how far behind her the rainbow road begins
export class Home {
  constructor(r, q, world, her, kit, store, colours, wary = false) { Object.assign(this, { r, q, world, her, kit, store, colours, wary }); this.st = new Stable(world); this.kin = []; this.in = false; this.ready = false; this.walk = 1; this.kinMost = q.kin ?? 2; }
  // a chip that may not cope with the hall gets one try. If the game had to start afresh in the middle of that, or the chip gave up, she is dressed out on the rainbow as before
  get shut() { const h = this.said; if (!this.trying && h === 'try') this.say('once'); /* that may only have been someone closing the page */ else if (!this.trying && h === 'retry') this.say('no'); return this.said === 'no'; }
  get said() { const [w, n] = this.store.get('hall', '').split(' '); return +n === HALL ? w : ''; }
  say(w) { this.store.set('hall', `${w} ${HALL}`); }
  give_up() { this.say('no'); }
  get unproven() { return this.in && this.said !== 'fine'; }
  // fetch it and get it ready to be drawn. Comes back true when it can be used
  get() {
    return this.job ||= (async () => {
      if (this.shut) return false; await this.st.load(async t => { this.r.initTexture(t); await new Promise(f => setTimeout(f, 0)); }); const H = this.st.far; Object.assign(HOME, homely(H.here)); this.light = this.dim(H.stall);
      const font = getComputedStyle(document.body).fontFamily || 'sans-serif'; try { await Promise.race([Promise.all([document.fonts.load(`600 160px ${font}`, 'Pearl'), document.fonts.ready]), new Promise(f => setTimeout(f, 2500))]); } catch { /* the letters will be plain */ } this.st.names(Object.fromEntries(UNICORNS.map((u, i) => [i + 1, u.name])), font);
      const s = new THREE.Scene(); s.children = this.st.objs; await this.r.compileAsync(s, new THREE.Camera()); s.children = []; return this.ready = true;
    })().catch(e => { console.error(e); this.job = null; return false; });
  }
  dim(e) { const a = homely(e, 1.85), all = v => ({ value: Array.from({ length: 5 }, () => new V3(...v)) }); return { uAU: all(a.AU), uAS: all(a.AS), uAF: all(a.AF), uAB: all(a.AB), uAD: all(a.AD), uSunC: all([0, 0, 0]) }; }
  // the scenery's line while she is at home: the road begins at the far door, and nothing else is drawn under her
  line(r0, at) { const t = r0.line.trains[0]; r0.line.trains = [{ ...t, n: (at - ROAD + 900) / 16.62 }, { ...t, id: 4, s: at - 40, S1: at - 40, n: 6, hid: true }]; for (const g of r0.line.seg) g.lap = 'home'; return r0; }
  enter(me, uni, calm) { this.in = true; this.world.home = this.st; this.walk = calm ? 1 : 0; this.pace = this.been ? 1.7 : 3.1; this.been = true; this.me = me; this.seen = 0; if (this.wary && this.said !== 'fine') { this.trying = true; this.say(this.said === 'once' ? 'retry' : 'try'); } this.seat(me, uni, true); }
  hurry() { this.pace = Math.min(this.pace, .8); }
  leave() { if (!this.in) return; this.in = false; if (this.trying) { this.trying = false; this.say(this.seen > 6 ? 'fine' : ''); } this.world.home = null; this.st.show(false); for (const k of this.kin) k.visible = false; }
  // who is in, and who has come out to be looked after
  seat(me, uni, all = false) {
    this.me = me; const live = new Set(UNICORNS.map((u, i) => open(me, u) ? i + 1 : 0).filter(Boolean)); this.st.show(true, live); const want = [...live].filter(i => UNICORNS[i - 1].id !== uni).sort((a, b) => (a % 2) * 20 + a - (b % 2) * 20 - b).slice(0, this.kinMost) /* those who are seen best come first */, have = new Map(this.kin.filter(k => k.stall).map(k => [k.stall, k])); for (const k of this.kin) if (!want.includes(k.stall)) { k.stall = 0; k.visible = false; }
    for (const i of want) { let k = have.get(i); if (!k || k.stall !== i) { k = this.kin.find(k => !k.stall) || this.born(); k.stall = i; k.t = Math.random() * 40; k.time = Math.random() * 40; k.fresh = true; const [sd] = STALL(i - 1); k.turn = -sd * Math.PI / 2 + (Math.random() - .5) * .24; k.set = (Math.random() - .5) * .16; k.eye = 0; } k.paint(this.colours(me, UNICORNS[i - 1].id)); k.visible = true; const [, z] = STALL(i - 1); k.lod(z < -4 || this.q.lite ? 1 : 0); }
  }
  born() { const [man, buf, tex] = this.kit, k = new Unicorn(this.world, man, buf, tex, this.her, this.light); k.mode = 'idle'; this.kin.push(k); return k; }
  step(dt, z, cam) {
    if (!this.in) return; this.walk = Math.min(1, this.walk + dt / this.pace); if (dt && this.trying && (++this.seen === 6 || this.seen === 40)) { if (!this.alive()) return this.lost(); if (this.seen > 39) { this.trying = false; this.say('fine'); } } this.st.place(0, z); this.st.step(dt); const h = this.st.u.uHome.value;
    for (const k of this.kin) if (k.stall) { const [sd, sz] = STALL(k.stall - 1), x = h.x - sd * 3.30, kz = h.z - sz - k.set, to = Math.atan2(-(cam.position.x - x), -(cam.position.z - kz)) - k.turn, a = Math.atan2(Math.sin(to), Math.cos(to)), look = Math.sin(k.time * .23 + k.stall * 1.9) > -.35 ? clamp(a, -1.0, 1.0) : 0; k.eye = damp(k.eye, look, 1.6, dt); k.s.gaze = k.eye; k.update(dt, { speed: 0, x, y: ROOF + .07, z: kz }); }
  }
  // which unicorn, at home or still behind closed shutters, is at this spot on the screen?
  at(px, py, cam, w, h) { if (!this.in) return null; const p = new V3(), o = this.st.u.uHome.value; let best = null, d = Math.max(44, h * .085); UNICORNS.forEach((u, i) => { const [sd, z] = STALL(i); p.set(o.x - sd * 2.35, o.y + 1.45, o.z - z).project(cam); if (p.z > 1) return; const e = Math.hypot((p.x * .5 + .5) * w - px, (.5 - p.y * .5) * h - py); if (e < d) { d = e; best = u.id; } }); return best; }
  // what the pass that draws the sunbeams has to know
  beam(cam, X) { const U = this.world.U, u = this.st.u; X.k.value = u.tHK.value; X.inv.value.copy(U.uInvVP.value); X.cam.value.copy(cam.position); X.fwd.value.set(0, 0, -1).transformDirection(cam.matrixWorld); X.sun.value.set(...HOMESUN); X.home.value.copy(u.uHome.value); X.hk.value.copy(u.uHK.value); X.tone.value.set(1, .88, .70).multiplyScalar(.075); X.time.value = U.uTime.value; }
}
export { lerp, smooth };
