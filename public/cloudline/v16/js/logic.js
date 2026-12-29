// The rules of the game, with no drawing in it. Deterministic for a given seed, so runs can be simulated and tested.
import { LANE, PITCH, GAP, MODULE, VALLEY, HALLS, CAVE, DUSK, VEIL, clamp, lerp, rng, hash } from './config.js';
// How fast it goes and how forgiving it is. "kids": a gentle canter that never gets fast, more room and more time, three hearts
const pace = (U0, ACC, UMAX, o) => { const TC = (UMAX - U0) / ACC, SC = U0 * TC + ACC * TC * TC / 2; return { U0, UMAX, ...o, speedAt: s => s < 0 ? U0 : s >= SC ? UMAX : Math.sqrt(U0 * U0 + 2 * ACC * s), timeAt: s => s < 0 ? s / U0 : s >= SC ? TC + (s - SC) / UMAX : (Math.sqrt(U0 * U0 + 2 * ACC * s) - U0) / ACC, distAt: t => t < 0 ? U0 * t : t >= TC ? SC + (t - TC) * UMAX : U0 * t + ACC * t * t / 2 }; };
export const PACE = { full: pace(17, .150, 36, { air: [.62, .54], slide: .62, half: 1.16, ease: 1, buf: .16, hearts: 1 }), kids: pace(10.5, .035, 16, { kids: true, air: [.86, .80], slide: .95, half: .86, ease: .62, buf: .34, hearts: 3 }) };
export const airTime = (u, P = PACE.full) => lerp(P.air[0], P.air[1], clamp((u - P.U0) / (P.UMAX - P.U0), 0, 1));
export const JUMP_H = 1.52;
export const OBST = { bar: { len: .10, clear: .74 }, low: { len: .10, duck: 1.22 }, unit: { len: 1.5, clear: .70 } };

// --- the line ahead ---------------------------------------------------------------------------------------
class Lane { // one running lane: a chain of trains, described by where the runner meets them
  constructor(i, w) { this.i = i; this.w = w; this.v = 0; this.cur = null; this.hole = 0; }
  open(s) { const T = this.w.R; this.cur = { id: this.w.nid++, lane: this.i, x: this.i * LANE, S1: s, S2: Infinity, t1: this.w.P.timeAt(s), v: this.v, n: 1, kinds: Array.from({ length: 24 }, () => Math.floor(T() * 4)), route: Math.floor(T() * 8), lit: .75 + T() * .4, seed: T(), head: this.v > 0 || T() < .16, s, vf: 1 }; this.w.trains.push(this.cur); }
  end(n, c = this.cur) { // the point at which the runner reaches the far end of n carriages
    const L = n * PITCH - GAP; if (!c.v) return c.S1 + L; let a = c.S1, b = c.S1 + L; for (let k = 0; k < 40; k++) { const m = (a + b) / 2; if (m + c.v * (this.w.P.timeAt(m) - c.t1) < c.S1 + L) a = m; else b = m; } return (a + b) / 2;
  }
  cover(s) { while (this.end(this.cur.n) < s) this.cur.n++; }
  close(s) { this.cover(s); const c = this.cur, e = this.end(c.n); c.S2 = e; this.cur = null; this.hole = e; return e; }
}
export class Line {
  constructor(seed, P = PACE.full, first = 0) { // first: with which season the first places begin
    this.P = P; this.first = first; this.kids = !!P.kids; this.R = rng(seed); this.R2 = rng(seed ^ 0x5bd1e995); this.nid = 1; this.trains = []; this.obs = []; this.coins = []; this.path = []; this.seg = []; this.all = []; this.lanes = [-1, 0, 1].map(i => new Lane(i, this));
    this.segEnd = -48; this.S = 0; this.at = 0; this.last = null; this.streak = 0; this.k = 0; this.lastAct = ''; for (const l of this.lanes) l.open(-34 - this.R() * 12 - (l.i ? this.R() * 6 : 0)); this.extend(420);
  }
  // places, in order: blossom valley, cloud halls, crystal cave, sunset isles, and a bank of cloud in which evening turns to morning
  segments(to) {
    const R = this.R2, order = [VALLEY, HALLS, CAVE, DUSK, VEIL]; while (this.segEnd < to) { const i = this.all.length, t = order[i % 5], g = { type: t, s0: this.segEnd, lap: this.first + Math.floor(i / 5) }, n = t === VEIL ? 0 : Math.floor(R() * 4); g.s1 = g.s0 + (t === VEIL ? 46 : MODULE[t] * ((t === VALLEY ? (i ? 7 : 8) : t === CAVE ? 8 : 9) + n)); this.segEnd = g.s1; this.seg.push(g); this.all.push(g); }
  }
  calm(s) { return this.seg.find(g => g.type === VEIL && s > g.s0 - 9 && s < g.s1 + 30) || null; } // nothing stands where she cannot be expected to see it
  put(type, lane, S) { // stand something on a rainbow
    if (this.calm(S)) return; if (this.kids && type === 'unit') type = 'bar';
    const t = this.trains.find(t => t.lane === lane && t.S1 <= S && t.S2 >= S) || null; this.obs.push({ id: this.nid++, type, lane, x: lane * LANE, S, s: S, tr: t, xi: t ? S - (t.S1 + t.v * (t.t1 - this.P.timeAt(S))) : 0, vf: 1 });
  }
  clear(lane, a, b) { return !this.obs.some(o => o.lane === lane && o.S > a && o.S < b); }
  coin(lane, S, y, x) { this.coins.push({ x: x ?? lane * LANE, y, s: S, got: false, k: 1, c: this.hue }); }
  dye() { this.hue = ((this.hue || 0) + 1 + Math.floor(hash(this.dyed = (this.dyed || 7) + 1) * 3)) % 5; } // every bunch of flowers has a colour of its own
  coinRun(lane, a, b, y = 1.0) { const u = this.P.speedAt(a), d = Math.max(2.1, u * .105); const n = Math.min(9, Math.floor((b - a) / d)); if (n < 3) return; this.dye(); const o = a + ((b - a) - (n - 1) * d) / 2; for (let i = 0; i < n; i++) if (this.coins.every(c => Math.abs(c.s - (o + i * d)) > 1.2 || c.x !== lane * LANE)) this.coin(lane, o + i * d, y); }
  coinArc(lane, S, u) { this.dye(); const T = airTime(u, this.P); for (let i = -2; i <= 2; i++) { const f = .5 + i * .165; this.coin(lane, S + (f - .5) * u * T, .95 + JUMP_H * 4 * f * (1 - f)); } }
  extend(to) {
    this.segments(to + 500); const R = this.R;
    while (this.S < to) this.beat();
    for (const l of this.lanes) if (l.cur) l.cover(this.S + 40);
  }
  // one decision for the runner, and the scenery that forces it
  beat() {
    const R = this.R, S = this.S, u = this.P.speedAt(S), k = this.k++, d = clamp(S / 3200, 0, 1), P = this.lanes[this.at + 1]; const T = airTime(u, this.P);
    const wait = { jump: T + .16, slide: .56, switch: .34, '': 0 }[this.lastAct]; let gap = lerp(1.12, .60, Math.pow(d, .75)) * (.85 + R() * .5); if (R() < .10) gap += .55; gap = Math.max(gap, wait); if (k === 0) gap = 3.0; if (k > 0 && k < 5) gap = Math.max(gap, 1.35);
    if (this.kids) gap = (k === 0 ? 3.4 : lerp(2.5, 1.75, clamp(S / 2600, 0, 1)) * (.9 + R() * .4)); { const z = this.calm(S + u * gap); if (z) { const e = z.s1 + 30; P.cover(e + u); this.coinsTo(S, e, 1); this.S = e; this.lastAct = this.lastKind = ''; this.runFrom = e; this.fill(S, e); return; } }
    const N = S + u * gap, un = this.P.speedAt(N), Tn = airTime(un, this.P);
    let opts = [['bar', 1.0], ['low', 1.0], ['gap', .9], ['unit', S > 260 ? .55 : 0], ['switch', 1.7]]; if (this.kids) opts = [['bar', 1.1], ['low', 1.0], ['switch', 1.4]]; if (k < 5) opts = [[(this.kids ? ['bar', 'switch', 'low', 'bar', 'switch'] : ['bar', 'low', 'switch', 'gap', 'switch'])[k], 1]];
    if (this.lastAct && opts.length > 1) opts = opts.map(([a, w]) => [a, a === this.lastKind ? w * .3 : a === 'gap' && P.cur ? w * clamp((S - P.cur.S1) / (PITCH * 5), .3, 3) : w]);
    let tot = opts.reduce((a, o) => a + o[1], 0) * R(), act = opts[0][0]; for (const [a, w] of opts) { tot -= w; if (tot <= 0) { act = a; break; } }
    if (!this.kids && k > 5 && P.cur && S - P.cur.S1 > PITCH * 10) act = 'gap';
    if (act === 'switch') {
      const c = [-1, 1].map(q => this.at + q).filter(q => q >= -1 && q <= 1).filter(q => { const l = this.lanes[q + 1], a = N - un * .42, b = N + un * .62; if (!this.clear(q, a - un * .05, b)) return false; if (l.cur) return l.cur.S1 <= a; return l.hole + (l.need || 5) <= a - 1; });
      if (!c.length) act = R() < .5 ? 'bar' : 'low'; else {
        const q = c[Math.floor(R() * c.length)], l = this.lanes[q + 1]; if (!l.cur) { const a = N - un * (.46 + R() * .3); l.open(Math.max(a, l.hole + (l.need || 5))); } l.cover(N + un * .8);
        this.path.push({ S: N, act: q > this.at ? 'right' : 'left', lane: q }); this.coinsTo(S, N - un * .22);
        // why move: the train ends, or something stands in the way
        if (!this.kids && R() < .62 && P.cur && N + un * .34 - P.cur.S1 > PITCH * .9) { const e = P.close(N + un * (.30 + R() * .12)); P.need = un * lerp(1.0, 1.5, R()); P.want = e + P.need + R() * un * 1.2; } else { P.cover(N + un * .6); const s = N + un * (.36 + R() * .2); this.put(R() < .5 ? 'unit' : R() < .5 ? 'low' : 'bar', this.at, s); }
        const was = this.at; this.at = q; this.S = N; this.lastAct = 'switch'; this.lastKind = 'switch'; this.runFrom = N + un * .25; this.fill(S, N, was); return;
      }
    }
    if (act === 'gap') {
      if (!P.cur || N - P.cur.S1 < PITCH * .9) act = 'bar'; else {
        const e = P.close(N - PITCH * .45), ue = this.P.speedAt(e), Te = airTime(ue, this.P), g = ue * Te * lerp(.46, .60, R()); this.path.push({ S: e - ue * .055, act: 'jump', gap: g, lane: this.at }); this.coinsTo(S, e - ue * .12); if (R() < .75) this.coinArc(this.at, e - ue * .055 + ue * Te * .5, ue);
        P.open(e + g); P.cover(e + g + ue * 1.0); this.S = Math.max(N, e); this.lastAct = 'jump'; this.lastKind = 'gap'; this.runFrom = e + ue * Te + 1.5; this.fill(S, this.S); return;
      }
    }
    P.cover(N + un * 1.0); this.put(act, this.at, N);
    if (act === 'low') { this.path.push({ S: N - un * .24, act: 'slide', lane: this.at }); this.coinsTo(S, N - un * .30); if (R() < .6) { this.dye(); for (let i = -1; i <= 1; i++) this.coin(this.at, N + i * un * .10, .52); } this.lastAct = 'slide'; this.runFrom = N + un * .36; }
    else { const m = act === 'unit' ? .75 : 0; this.path.push({ S: N + m - un * Tn * .5, act: 'jump', lane: this.at }); this.coinsTo(S, N - un * Tn * .5); if (R() < .7) this.coinArc(this.at, N + m, un); this.lastAct = 'jump'; this.runFrom = N + un * Tn * .5 + 1.5; }
    this.lastKind = act; this.S = N; this.fill(S, N);
  }
  coinsTo(a, b, sure) { a = Math.max(a, this.runFrom || 14); if (sure) { const u = this.P.speedAt(a), d = Math.max(2.1, u * .105); let g = -1; for (let s = a + 4; s < b - 6; s += d) { const n = Math.floor((s - a) / (d * 7)); if (n % 2) continue; if (n !== g) { g = n; this.dye(); } this.coin(this.at, s, 1.0); } return; } if (b - a > 5 && this.R() < (this.kids ? .9 : .72)) this.coinRun(this.at, a, b); }
  // the two lanes the runner is not in: trains come and go, with their own obstacles
  fill(a, b, was = this.at) {
    const R = this.R; for (const l of this.lanes) { if (l.i === this.at || l.i === was) continue; const u = this.P.speedAt(b);
      if (this.kids) { if (!l.cur) l.open(Math.max(a, l.hole)); l.cover(b + 40); if (R() < .30) { const s = lerp(a, b, .3 + R() * .5); if (s > 60 && this.clear(l.i, s - u * 1.3, s + u * 1.3) && !this.obs.some(o => o.lane === this.at && Math.abs(o.S - s) < u * .9)) this.put(R() < .5 ? 'bar' : 'low', l.i, s); } if (R() < .4) this.coinRun(l.i, a + 3, a + 3 + u * .9); continue; }
      if (l.cur) { l.cover(Math.min(b + u * .3, l.cur.S1 + 1)); if (b - l.cur.S1 > PITCH * 1.6 && R() < .16 + .04 * (b - l.cur.S1) / PITCH) { const e = l.close(b + u * .1); l.need = u * airTime(u, this.P) * .5; l.want = e + (R() < .5 ? l.need : u * lerp(.8, 2.4, R())); } else if (R() < .34) { const s = lerp(a, b, .35 + R() * .5); if (s > 60 && l.cur.S1 < s - 6 && this.clear(l.i, s - u * .9, s + u * .9)) { l.cover(s + 4); this.put(['bar', 'low', 'unit'][Math.floor(R() * (s > 260 ? 3 : 2))], l.i, s); if (R() < .3) this.coinRun(l.i, s + 3, s + 3 + u * .7); } } }
      else if (b > (l.want ?? l.hole + 6)) { // a new train, sometimes an oncoming one
        let v = l.v, s = Math.max(l.want ?? 0, b - u * .1); if (v && R() < .55) { const m = l.hole + v * 7.5; if (s < m) { l.want = m; continue; } v = 0; } else v = 0; l.v = v; l.open(s); if (R() < .22) this.coinRun(l.i, s + 4, s + 4 + u * .8); } }
  }
  prune(s) { const f = t => t.S2 > s - 40; this.trains = this.trains.filter(f); this.obs = this.obs.filter(o => o.S > s - 30); this.coins = this.coins.filter(c => c.s > s - 20); this.path = this.path.filter(p => p.S > s - 60); while (this.seg.length > 2 && this.seg[0].s1 < s - 60) this.seg.shift(); }
}


// --- the runner --------------------------------------------------------------------------------------------
export class Run {
  constructor(seed = 1, kids = false, first = 0) { const P = this.P = kids ? PACE.kids : PACE.full; this.kids = kids; this.hearts = P.hearts; this.safe = 0; this.slow = 1; this.seed = seed; this.line = new Line(seed, P, first); this.t = 0; this.s = 0; this.lane = 0; this.x = 0; this.vx = 0; this.y = 0; this.vy = 0; this.mode = 'run'; this.modeT = 0; this.coins = 0; this.dead = null; this.ev = []; this.buf = null; this.coy = 0; this.u = P.U0; this.spin = 0; this.combo = 0; this.comboT = 0; }
  trainPos(t) { return t.S1 + t.v * (t.t1 - this.t); }
  support(x, s) { // is there a roof under this point?
    const L = Math.round(clamp(x / LANE, -1, 1)), dx = x - L * LANE, has = l => this.line.trains.some(t => t.lane === l && this.on(t, s)); if (has(L)) return true; const o = L + Math.sign(dx); return Math.abs(dx) > 1.32 && o >= -1 && o <= 1 && has(o); }
  on(t, s) { const a = this.trainPos(t); return s > a - .30 && (t.S2 === Infinity || s < a + t.n * PITCH - GAP + .34); }
  input(a) { // 'left' 'right' 'jump' 'slide'
    if (this.dead) return; const n = this.lane; if (a === 'left' || a === 'right') { const L = clamp(n + (a === 'left' ? -1 : 1), -1, 1); if (L !== n) { this.lane = L; this.ev.push({ e: 'switch', d: L - n }); } else this.ev.push({ e: 'edge', d: a === 'left' ? -1 : 1 }); return; }
    if (a === 'jump') { if ((this.mode === 'run' || this.mode === 'slide') && this.y <= .02) this.jump(); else this.buf = { a, t: this.P.buf }; }
    if (a === 'slide') { if (this.mode === 'run') this.slide(); else if (this.mode === 'slide') { this.modeT = 0; this.ev.push({ e: 'slide', again: 1 }); } else if (this.mode === 'air') { this.vy = Math.min(this.vy, -17); this.buf = { a, t: .4 }; } else this.buf = { a, t: this.P.buf }; }
  }
  jump() { const T = airTime(this.u, this.P); this.g = 8 * JUMP_H / (T * T); this.vy = this.g * T / 2; this.mode = 'air'; this.modeT = 0; this.T = T; this.y = Math.max(this.y, .001); this.buf = null; this.ev.push({ e: 'jump' }); }
  slide() { this.mode = 'slide'; this.modeT = 0; this.buf = null; this.ev.push({ e: 'slide' }); }
  step(dt) {
    if (this.dead) { this.t += dt; return; } this.safe -= dt; if (this.slow < 1) this.slow = Math.min(1, this.slow + dt * .55); this.t += dt * this.slow; this.s = this.P.distAt(this.t); this.u = this.P.speedAt(this.s) * this.slow; this.modeT += dt; if (this.line.S < this.s + 420) { this.line.extend(this.s + 480); this.line.prune(this.s); }
    const X = this.lane * LANE, w = this.kids ? 15 : 23 + (this.u - this.P.U0) * .28; this.vx += (w * w * (X - this.x) - 2 * w * this.vx) * dt; this.x += this.vx * dt; if (this.buf && (this.buf.t -= dt) <= 0) this.buf = null;
    const under = this.support(this.x, this.s);
    if (this.mode === 'air') { this.vy -= this.g * dt; this.y += this.vy * dt; if (this.y <= 0) { if (under) this.land(); else { this.mode = 'fall'; this.modeT = 0; } } }
    else if (this.mode === 'fall') { this.vy -= 50 * dt; this.y += this.vy * dt; if (under && this.y > -.46) { this.y = 0; this.land(true); } else if (this.y < -.75 || (under && this.y <= -.46)) this.die('fall'); }
    else { if (!under) { this.coy += dt; if (this.coy > .075) { this.mode = 'fall'; this.modeT = 0; this.vy = 0; this.ev.push({ e: 'edgeoff' }); } } else this.coy = 0; if (this.mode === 'slide' && this.modeT > this.P.slide) { this.mode = 'run'; this.modeT = 0; this.ev.push({ e: 'up' }); } if (this.buf && this.buf.a === 'jump' && this.y <= .02 && this.mode !== 'fall') this.jump(); else if (this.buf && this.buf.a === 'slide' && this.mode === 'run') this.slide(); }
    if (!this.dead) this.collide(); this.collect(dt);
  }
  land(rough) { this.y = 0; const v = this.vy; this.vy = 0; this.coy = 0; if (this.buf && this.buf.a === 'slide') { this.slide(); this.ev.push({ e: 'land', v, rough, slide: 1 }); } else { this.mode = 'run'; this.modeT = 0; this.ev.push({ e: 'land', v, rough }); } }
  obsPos(o) { return o.tr ? this.trainPos(o.tr) + o.xi : o.S; }
  collide() { for (const o of this.line.obs) { const p = this.obsPos(o), d = p - this.s; if (d > 1 || d < -2.4) continue; const D = OBST[o.type]; if (d > .20 || d < -D.len - .12 || Math.abs(this.x - o.x) > this.P.half || o.gone) { if (d < -D.len - .12 && !o.past && Math.abs(this.x - o.x) < 1.3) { o.past = 1; this.ev.push({ e: 'clear', o }); } continue; } const hit = D.duck ? !(this.mode === 'slide' || (this.mode !== 'run' && this.y < -.2)) : this.y < D.clear * this.P.ease; if (hit) { if (this.hearts > 1 || this.safe > 0) { this.bump(o); continue; } this.die(o.type, o); return; } } }
  bump(o) { o.gone = 1; if (this.safe > 0) { this.ev.push({ e: 'poof', o }); return; } this.hearts--; this.safe = 1.6; this.slow = .45; this.ev.push({ e: 'bump', o }); } // a knock costs a heart: whatever was in the way bursts into petals and she runs on
  collect(dt) { this.comboT -= dt; for (const c of this.line.coins) { if (c.got || Math.abs(c.s - this.s) > .9 + this.u * dt || Math.abs(c.x - this.x) > 1.05) continue; const top = this.mode === 'slide' ? 1.15 : 2.0; if (c.y < this.y - .35 || c.y > this.y + top) continue; c.got = true; this.coins++; if (this.kids && this.coins % 40 === 0 && this.hearts < 3) { this.hearts++; this.ev.push({ e: 'heart' }); } this.combo = this.comboT > 0 ? this.combo + 1 : 0; this.comboT = .5; this.ev.push({ e: 'coin', c, n: this.combo }); } }
  die(why, o) { this.dead = { why, o, t: this.t, s: this.s }; this.ev.push({ e: 'die', why, o }); }
  entities() { const L = this.line, u = this.u; for (const t of L.trains) { t.s = this.trainPos(t); t.vf = 1 + t.v / u; } for (const o of L.obs) { o.s = this.obsPos(o); o.vf = o.tr ? 1 + o.tr.v / u : 1; }
    return { trains: L.trains, obs: this.kids ? L.obs.filter(o => !o.gone) : L.obs, coins: L.coins, seg: L.seg }; }
}
// plays the planned route; "err" adds human-like timing error in seconds
export class Bot { constructor(run, err = 0, seed = 1) { this.run = run; this.err = err; this.R = rng(seed); this.done = new Set(); }
  think() { const r = this.run; for (const p of r.line.path) { if (this.done.has(p)) continue; if (p.e === undefined) p.e = this.err ? (this.R() + this.R() + this.R() - 1.5) * this.err : 0; if (r.s >= p.S + p.e * r.u) { this.done.add(p); r.input(p.act); } } } }
