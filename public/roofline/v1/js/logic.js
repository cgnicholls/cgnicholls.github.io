// The rules of the game, with no drawing in it. Deterministic for a given seed, so runs can be simulated and tested.
import { LANE, OUTER, PITCH, GAP, CAR, MODULE, STATION, BRICK, TUNNEL, BRIDGE, ABUT, SPAN, SIDE, clamp, lerp, rng } from './config.js';
export const U0 = 17, ACC = .150, UMAX = 36;
const TC = (UMAX - U0) / ACC, SC = U0 * TC + ACC * TC * TC / 2;
export const speedAt = s => s < 0 ? U0 : s >= SC ? UMAX : Math.sqrt(U0 * U0 + 2 * ACC * s);
export const timeAt = s => s < 0 ? s / U0 : s >= SC ? TC + (s - SC) / UMAX : (speedAt(s) - U0) / ACC;
export const distAt = t => t < 0 ? U0 * t : t >= TC ? SC + (t - TC) * UMAX : U0 * t + ACC * t * t / 2;
export const airTime = u => lerp(.62, .54, clamp((u - U0) / (UMAX - U0), 0, 1));
export const JUMP_H = 1.52, SLIDE_T = .62;
const HALF = 1.16;                                  // how far off-centre an obstacle still catches you
export const OBST = { bar: { len: .10, clear: .74 }, low: { len: .10, duck: 1.22 }, unit: { len: 1.5, clear: .70 } };

// --- the line ahead ---------------------------------------------------------------------------------------
class Lane { // one running lane: a chain of trains, described by where the runner meets them
  constructor(i, w) { this.i = i; this.w = w; this.v = 0; this.cur = null; this.hole = 0; }
  open(s) { const T = this.w.R; this.cur = { id: this.w.nid++, lane: this.i, x: this.i * LANE, S1: s, S2: Infinity, t1: timeAt(s), v: this.v, n: 1, kinds: Array.from({ length: 24 }, () => Math.floor(T() * 4)), route: Math.floor(T() * 8), lit: .75 + T() * .4, seed: T(), head: this.v > 0 || T() < .16, s, vf: 1 }; this.w.trains.push(this.cur); }
  end(n, c = this.cur) { // the point at which the runner reaches the far end of n carriages
    const L = n * PITCH - GAP; if (!c.v) return c.S1 + L; let a = c.S1, b = c.S1 + L; for (let k = 0; k < 40; k++) { const m = (a + b) / 2; if (m + c.v * (timeAt(m) - c.t1) < c.S1 + L) a = m; else b = m; } return (a + b) / 2;
  }
  cover(s) { while (this.end(this.cur.n) < s) this.cur.n++; }
  close(s) { this.cover(s); const c = this.cur, e = this.end(c.n); c.S2 = e; this.cur = null; this.hole = e; return e; }
}
export class Line {
  constructor(seed) {
    this.R = rng(seed); this.R2 = rng(seed ^ 0x5bd1e995); this.nid = 1; this.trains = []; this.obs = []; this.coins = []; this.path = []; this.seg = []; this.all = []; this.deco = []; this.lanes = [-1, 0, 1].map(i => new Lane(i, this));
    this.segEnd = -48; this.S = 0; this.P = 0; this.last = null; this.streak = 0; this.k = 0; this.lastAct = ''; for (const l of this.lanes) l.open(-34 - this.R() * 12 - (l.i ? this.R() * 6 : 0)); this.decoEnd = { [-OUTER]: -30, [OUTER]: -30 }; this.decoV = {}; this.extend(420);
  }
  // locations, in the order of the recording: brick vault, great station, ring tunnel, bridge
  segments(to) {
    const R = this.R2, order = [BRICK, STATION, TUNNEL, BRIDGE]; while (this.segEnd < to) { const i = this.all.length, t = order[i % 4], g = { type: t, s0: this.segEnd }; let L; if (t === BRICK) L = MODULE[t] * (i ? 5 + Math.floor(R() * 3) : 6); if (t === STATION) L = MODULE[t] * (8 + Math.floor(R() * 4)); if (t === TUNNEL) L = MODULE[t] * (8 + Math.floor(R() * 4)); if (t === BRIDGE) { g.spans = 1 + (i > 4 && R() < .5 ? 1 : 0); L = ABUT + 2 * SIDE + g.spans * SPAN; } g.s1 = g.s0 + L; this.segEnd = g.s1; this.seg.push(g); this.all.push(g); }
  }
  put(type, lane, S) { // stand something on a roof; it rides along if that train is moving
    const t = this.trains.find(t => t.lane === lane && t.S1 <= S && t.S2 >= S) || null; this.obs.push({ id: this.nid++, type, lane, x: lane * LANE, S, s: S, tr: t, xi: t ? S - (t.S1 + t.v * (t.t1 - timeAt(S))) : 0, vf: 1 });
  }
  clear(lane, a, b) { return !this.obs.some(o => o.lane === lane && o.S > a && o.S < b); }
  coin(lane, S, y, x) { this.coins.push({ x: x ?? lane * LANE, y, s: S, got: false, k: 1 }); }
  coinRun(lane, a, b, y = 1.0) { const u = speedAt(a), d = Math.max(2.1, u * .105); const n = Math.min(9, Math.floor((b - a) / d)); if (n < 3) return; const o = a + ((b - a) - (n - 1) * d) / 2; for (let i = 0; i < n; i++) if (this.coins.every(c => Math.abs(c.s - (o + i * d)) > 1.2 || c.x !== lane * LANE)) this.coin(lane, o + i * d, y); }
  coinArc(lane, S, u) { const T = airTime(u); for (let i = -2; i <= 2; i++) { const f = .5 + i * .165; this.coin(lane, S + (f - .5) * u * T, .95 + JUMP_H * 4 * f * (1 - f)); } }
  extend(to) {
    this.segments(to + 500); const R = this.R;
    while (this.S < to) this.beat(); this.decorate(to + 120);
    for (const l of this.lanes) if (l.cur) l.cover(this.S + 40);
  }
  // one decision for the runner, and the scenery that forces it
  beat() {
    const R = this.R, S = this.S, u = speedAt(S), k = this.k++, d = clamp(S / 3200, 0, 1), P = this.lanes[this.P + 1]; const T = airTime(u);
    const wait = { jump: T + .16, slide: .56, switch: .34, '': 0 }[this.lastAct]; let gap = lerp(1.12, .60, Math.pow(d, .75)) * (.85 + R() * .5); if (R() < .10) gap += .55; gap = Math.max(gap, wait); if (k === 0) gap = 3.0; if (k > 0 && k < 5) gap = Math.max(gap, 1.35);
    const N = S + u * gap, un = speedAt(N), Tn = airTime(un);
    let opts = [['bar', 1.0], ['low', 1.0], ['gap', .9], ['unit', S > 260 ? .55 : 0], ['switch', 1.7]]; if (k < 5) opts = [[['bar', 'low', 'switch', 'gap', 'switch'][k], 1]];
    if (this.lastAct && opts.length > 1) opts = opts.map(([a, w]) => [a, a === this.lastKind ? w * .3 : a === 'gap' && P.cur ? w * clamp((S - P.cur.S1) / (PITCH * 5), .3, 3) : w]);
    let tot = opts.reduce((a, o) => a + o[1], 0) * R(), act = opts[0][0]; for (const [a, w] of opts) { tot -= w; if (tot <= 0) { act = a; break; } }
    if (k > 5 && P.cur && S - P.cur.S1 > PITCH * 10) act = 'gap';
    if (act === 'switch') {
      const c = [-1, 1].map(q => this.P + q).filter(q => q >= -1 && q <= 1).filter(q => { const l = this.lanes[q + 1], a = N - un * .42, b = N + un * .62; if (!this.clear(q, a - un * .05, b)) return false; if (l.cur) return l.cur.S1 <= a; return l.hole + (l.need || 5) <= a - 1; });
      if (!c.length) act = R() < .5 ? 'bar' : 'low'; else {
        const q = c[Math.floor(R() * c.length)], l = this.lanes[q + 1]; if (!l.cur) { const a = N - un * (.46 + R() * .3); l.open(Math.max(a, l.hole + (l.need || 5))); } l.cover(N + un * .8);
        this.path.push({ S: N, act: q > this.P ? 'right' : 'left', lane: q }); this.coinsTo(S, N - un * .22);
        // why move: the train ends, or something stands in the way
        if (R() < .62 && P.cur && N + un * .34 - P.cur.S1 > PITCH * .9) { const e = P.close(N + un * (.30 + R() * .12)); P.need = un * lerp(1.0, 1.5, R()); P.want = e + P.need + R() * un * 1.2; } else { P.cover(N + un * .6); const s = N + un * (.36 + R() * .2); this.put(R() < .5 ? 'unit' : R() < .5 ? 'low' : 'bar', this.P, s); }
        const was = this.P; this.P = q; this.S = N; this.lastAct = 'switch'; this.lastKind = 'switch'; this.runFrom = N + un * .25; this.fill(S, N, was); return;
      }
    }
    if (act === 'gap') {
      if (!P.cur || N - P.cur.S1 < PITCH * .9) act = 'bar'; else {
        const e = P.close(N - PITCH * .45), ue = speedAt(e), Te = airTime(ue), g = ue * Te * lerp(.46, .60, R()); this.path.push({ S: e - ue * .055, act: 'jump', gap: g, lane: this.P }); this.coinsTo(S, e - ue * .12); if (R() < .75) this.coinArc(this.P, e - ue * .055 + ue * Te * .5, ue);
        P.open(e + g); P.cover(e + g + ue * 1.0); this.S = Math.max(N, e); this.lastAct = 'jump'; this.lastKind = 'gap'; this.runFrom = e + ue * Te + 1.5; this.fill(S, this.S); return;
      }
    }
    P.cover(N + un * 1.0); this.put(act, this.P, N);
    if (act === 'low') { this.path.push({ S: N - un * .24, act: 'slide', lane: this.P }); this.coinsTo(S, N - un * .30); if (R() < .6) for (let i = -1; i <= 1; i++) this.coin(this.P, N + i * un * .10, .52); this.lastAct = 'slide'; this.runFrom = N + un * .36; }
    else { const m = act === 'unit' ? .75 : 0; this.path.push({ S: N + m - un * Tn * .5, act: 'jump', lane: this.P }); this.coinsTo(S, N - un * Tn * .5); if (R() < .7) this.coinArc(this.P, N + m, un); this.lastAct = 'jump'; this.runFrom = N + un * Tn * .5 + 1.5; }
    this.lastKind = act; this.S = N; this.fill(S, N);
  }
  coinsTo(a, b) { a = Math.max(a, this.runFrom || 14); if (b - a > 5 && this.R() < .72) this.coinRun(this.P, a, b); }
  // the two lanes the runner is not in: trains come and go, with their own obstacles
  fill(a, b, was = this.P) {
    const R = this.R; for (const l of this.lanes) { if (l.i === this.P || l.i === was) continue; const u = speedAt(b);
      if (l.cur) { l.cover(Math.min(b + u * .3, l.cur.S1 + 1)); if (b - l.cur.S1 > PITCH * 1.6 && R() < .16 + .04 * (b - l.cur.S1) / PITCH) { const e = l.close(b + u * .1); l.need = u * airTime(u) * .5; l.want = e + (R() < .5 ? l.need : u * lerp(.8, 2.4, R())); } else if (R() < .34) { const s = lerp(a, b, .35 + R() * .5); if (s > 60 && l.cur.S1 < s - 6 && this.clear(l.i, s - u * .9, s + u * .9)) { l.cover(s + 4); this.put(['bar', 'low', 'unit'][Math.floor(R() * (s > 260 ? 3 : 2))], l.i, s); if (R() < .3) this.coinRun(l.i, s + 3, s + 3 + u * .7); } } }
      else if (b > (l.want ?? l.hole + 6)) { // a new train, sometimes an oncoming one
        let v = l.v, s = Math.max(l.want ?? 0, b - u * .1); if (v && R() < .55) { const m = l.hole + v * 7.5; if (s < m) { l.want = m; continue; } v = 0; } else if (!v && S_ON(b) && R() < .20) v = 9 + R() * 9; l.v = v; l.open(s); if (R() < .22) this.coinRun(l.i, s + 4, s + 4 + u * .8); } }
  }
  decorate(to) { // trains on the two outer tracks
    const R = this.R2; for (const x of [-OUTER, OUTER]) { while (this.decoEnd[x] < to) { const s = this.decoEnd[x], sec = Math.floor(s / 700); if (this.decoV[x]?.sec !== sec) { const old = this.decoV[x]?.v || 0; let v = [0, 0, 14, 20][Math.floor(R() * 4)]; if (v < old) this.decoEnd[x] += (old - v) * 9; this.decoV[x] = { sec, v }; } const v = this.decoV[x].v, n = 3 + Math.floor(R() * 6), S1 = this.decoEnd[x], u = speedAt(S1), L = (n * PITCH - GAP) * u / (u + v); this.deco.push({ id: this.nid++, x, S1, S2: S1 + L, t1: timeAt(S1), v, n, kinds: Array.from({ length: n }, () => Math.floor(R() * 4)), route: Math.floor(R() * 8), lit: .9 + R() * .4, seed: R(), head: v > 0, s: 0, vf: 1 }); this.decoEnd[x] = S1 + L + 14 + R() * R() * 90; } }
  }
  prune(s) { const f = t => t.S2 > s - 40; this.trains = this.trains.filter(f); this.deco = this.deco.filter(f); this.obs = this.obs.filter(o => o.S > s - 30); this.coins = this.coins.filter(c => c.s > s - 20); this.path = this.path.filter(p => p.S > s - 60); while (this.seg.length > 2 && this.seg[0].s1 < s - 60) this.seg.shift(); }
}
const S_ON = s => s > 420;

// --- the runner --------------------------------------------------------------------------------------------
export class Run {
  constructor(seed = 1) { this.seed = seed; this.line = new Line(seed); this.t = 0; this.s = 0; this.lane = 0; this.x = 0; this.vx = 0; this.y = 0; this.vy = 0; this.mode = 'run'; this.modeT = 0; this.coins = 0; this.dead = null; this.ev = []; this.buf = null; this.coy = 0; this.u = U0; this.spin = 0; this.combo = 0; this.comboT = 0; }
  trainPos(t) { return t.S1 + t.v * (t.t1 - this.t); }
  support(x, s) { // is there a roof under this point?
    const L = Math.round(clamp(x / LANE, -1, 1)), dx = x - L * LANE, has = l => this.line.trains.some(t => t.lane === l && this.on(t, s)); if (has(L)) return true; const o = L + Math.sign(dx); return Math.abs(dx) > 1.32 && o >= -1 && o <= 1 && has(o); }
  on(t, s) { const a = this.trainPos(t); return s > a - .30 && (t.S2 === Infinity || s < a + t.n * PITCH - GAP + .34); }
  input(a) { // 'left' 'right' 'jump' 'slide'
    if (this.dead) return; const n = this.lane; if (a === 'left' || a === 'right') { const L = clamp(n + (a === 'left' ? -1 : 1), -1, 1); if (L !== n) { this.lane = L; this.ev.push({ e: 'switch', d: L - n }); } else this.ev.push({ e: 'edge', d: a === 'left' ? -1 : 1 }); return; }
    if (a === 'jump') { if ((this.mode === 'run' || this.mode === 'slide') && this.y <= .02) this.jump(); else this.buf = { a, t: .16 }; }
    if (a === 'slide') { if (this.mode === 'run') this.slide(); else if (this.mode === 'slide') { this.modeT = 0; this.ev.push({ e: 'slide', again: 1 }); } else if (this.mode === 'air') { this.vy = Math.min(this.vy, -17); this.buf = { a, t: .4 }; } else this.buf = { a, t: .16 }; }
  }
  jump() { const T = airTime(this.u); this.g = 8 * JUMP_H / (T * T); this.vy = this.g * T / 2; this.mode = 'air'; this.modeT = 0; this.T = T; this.y = Math.max(this.y, .001); this.buf = null; this.ev.push({ e: 'jump' }); }
  slide() { this.mode = 'slide'; this.modeT = 0; this.buf = null; this.ev.push({ e: 'slide' }); }
  step(dt) {
    if (this.dead) { this.t += dt; return; } this.t += dt; this.s = distAt(this.t); this.u = speedAt(this.s); this.modeT += dt; if (this.line.S < this.s + 420) { this.line.extend(this.s + 480); this.line.prune(this.s); }
    const X = this.lane * LANE, w = 23 + (this.u - U0) * .28; this.vx += (w * w * (X - this.x) - 2 * w * this.vx) * dt; this.x += this.vx * dt; if (this.buf && (this.buf.t -= dt) <= 0) this.buf = null;
    const under = this.support(this.x, this.s);
    if (this.mode === 'air') { this.vy -= this.g * dt; this.y += this.vy * dt; if (this.y <= 0) { if (under) this.land(); else { this.mode = 'fall'; this.modeT = 0; } } }
    else if (this.mode === 'fall') { this.vy -= 50 * dt; this.y += this.vy * dt; if (under && this.y > -.46) { this.y = 0; this.land(true); } else if (this.y < -.75 || (under && this.y <= -.46)) this.die('fall'); }
    else { if (!under) { this.coy += dt; if (this.coy > .075) { this.mode = 'fall'; this.modeT = 0; this.vy = 0; this.ev.push({ e: 'edgeoff' }); } } else this.coy = 0; if (this.mode === 'slide' && this.modeT > SLIDE_T) { this.mode = 'run'; this.modeT = 0; this.ev.push({ e: 'up' }); } if (this.buf && this.buf.a === 'jump' && this.y <= .02 && this.mode !== 'fall') this.jump(); else if (this.buf && this.buf.a === 'slide' && this.mode === 'run') this.slide(); }
    if (!this.dead) this.collide(); this.collect(dt);
  }
  land(rough) { this.y = 0; const v = this.vy; this.vy = 0; this.coy = 0; if (this.buf && this.buf.a === 'slide') { this.slide(); this.ev.push({ e: 'land', v, rough, slide: 1 }); } else { this.mode = 'run'; this.modeT = 0; this.ev.push({ e: 'land', v, rough }); } }
  obsPos(o) { return o.tr ? this.trainPos(o.tr) + o.xi : o.S; }
  collide() { for (const o of this.line.obs) { const p = this.obsPos(o), d = p - this.s; if (d > 1 || d < -2.4) continue; const D = OBST[o.type]; if (d > .20 || d < -D.len - .12 || Math.abs(this.x - o.x) > HALF) { if (d < -D.len - .12 && !o.past && Math.abs(this.x - o.x) < 1.3) { o.past = 1; this.ev.push({ e: 'clear', o }); } continue; } const hit = D.duck ? !(this.mode === 'slide' || (this.mode !== 'run' && this.y < -.2)) : this.y < D.clear; if (hit) { this.die(o.type, o); return; } } }
  collect(dt) { this.comboT -= dt; for (const c of this.line.coins) { if (c.got || Math.abs(c.s - this.s) > .9 + this.u * dt || Math.abs(c.x - this.x) > 1.05) continue; const top = this.mode === 'slide' ? 1.15 : 2.0; if (c.y < this.y - .35 || c.y > this.y + top) continue; c.got = true; this.coins++; this.combo = this.comboT > 0 ? this.combo + 1 : 0; this.comboT = .5; this.ev.push({ e: 'coin', c, n: this.combo }); } }
  die(why, o) { this.dead = { why, o, t: this.t, s: this.s }; this.ev.push({ e: 'die', why, o }); }
  entities() { const L = this.line, u = this.u; for (const t of L.trains) { t.s = this.trainPos(t); t.vf = 1 + t.v / u; } for (const t of L.deco) { t.s = this.trainPos(t); t.vf = 1 + t.v / u; } for (const o of L.obs) { o.s = this.obsPos(o); o.vf = o.tr ? 1 + o.tr.v / u : 1; }
    return { trains: [...L.trains, ...L.deco], obs: L.obs, coins: L.coins, seg: L.seg }; }
}
// plays the planned route; "err" adds human-like timing error in seconds
export class Bot { constructor(run, err = 0, seed = 1) { this.run = run; this.err = err; this.R = rng(seed); this.done = new Set(); }
  think() { const r = this.run; for (const p of r.line.path) { if (this.done.has(p)) continue; if (p.e === undefined) p.e = this.err ? (this.R() + this.R() + this.R() - 1.5) * this.err : 0; if (r.s >= p.S + p.e * r.u) { this.done.add(p); r.input(p.act); } } } }
