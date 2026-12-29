/* The hare: a wind-up porcelain figure. Feet stand on (0, 0) and it faces right.
   make() gives a rig; pose() moves it on by dt seconds; draw() paints it. The gait comes from how a real hare gallops: both hind
   feet land together, the spine opens into a long flight, the forefeet land one after the other, the spine closes into a gathered
   flight. A foot that is down is locked to the ground. Everything that changes state does so through a spring, so nothing jumps. */
const Hare = (() => {
  const { mix, clamp } = Core, TAU = Math.PI * 2, frac = x => x - Math.floor(x), sin = Math.sin, cos = Math.cos;
  const EAR = 7, RIB = 13, EARL = 12.4, RIBL = 10.5, EY = .3; // EY: how much of a jump the ears and ribbon feel

  /* ---------- small tools ---------- */
  const rot = (x, y, a) => [x * cos(a) - y * sin(a), x * sin(a) + y * cos(a)];
  // a spring: s.v value, s.d speed. w is how quick it is, z how much it is damped (1: no overshoot)
  const spring = (s, to, w, z, dt) => { s.d += (w * w * (to - s.v) - 2 * z * w * s.d) * dt; s.v += s.d * dt; };
  const S0 = v => ({ v, d: 0 });
  // cubic from a to b in t 0..1, with the slopes given at both ends
  const herm = (a, b, da, db, t) => { const u = t * t, w = u * t; return a * (2 * w - 3 * u + 1) + da * (w - 2 * u + t) + b * (3 * u - 2 * w) + db * (w - u); };
  // a closed, smooth curve through [phase, value] pairs
  const loop = K => p => { p = frac(p); let i = K.length - 1; while (i > 0 && K[i][0] > p) i--; const at = j => { const n = K.length, q = ((j % n) + n) % n; return [K[q][0] + Math.floor(j / n), K[q][1]]; }; if (p < K[0][0]) { i = -1; } const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)], h = c[0] - b[0], t = (p - b[0]) / h; return herm(b[1], c[1], (c[1] - a[1]) / (c[0] - a[0]) * h, (d[1] - b[1]) / (d[0] - b[0]) * h, t); };
  // two bones from (hx, hy) to a target; bend picks the side the joint goes to
  const ik = (hx, hy, tx, ty, a, b, bend) => { let dx = tx - hx, dy = ty - hy, d = Math.hypot(dx, dy) || 1; const m = (a + b) * .985, n = (a + b) * .4; if (d > m || d < n) { const k = clamp(d, n, m) / d; dx *= k; dy *= k; d *= k; } const t = Math.atan2(dy, dx) - bend * Math.acos(clamp((a * a + d * d - b * b) / (2 * a * d), -1, 1)); return [hx + cos(t) * a, hy + sin(t) * a, hx + dx, hy + dy]; };

  /* ---------- the gait ---------- */
  const PH = [0, .045, .5, .595]; // when each foot lands: near hind, far hind, far-side lead, near fore
  const HOCK = loop([[0, .4], [.09, .62], [.18, 1.35], [.25, 2.1], [.36, 2.5], [.52, 1.9], [.7, .95], [.86, .42]]);   // the long hind foot: toe to heel, from flat to upright and back
  const WRIST = loop([[0, 1.12], [.1, 1.5], [.2, 2.02], [.32, 2.75], [.5, 2.95], [.7, 2.2], [.88, 1.25]]);           // the forepaw, folding back as it lifts
  function foot(i, p, stride, hindDuty, foreDuty) { // where a foot is, seen from the hare: [x, y, angle]
    const hind = i < 2, duty = hind ? hindDuty : foreDuty, sweep = stride * duty, u = frac(p - PH[i]), td = hind ? 15 : 67, x0 = td, x1 = td - sweep, far = i === 1 || i === 2; let x, y;
    if (u < duty) { x = x0 - stride * u; y = 0; } // down: it goes back exactly as fast as the ground does
    else { const t = (u - duty) / (1 - duty), v = -stride * (1 - duty); x = herm(x1, x0, v, v * .8, t); const b = sin(Math.PI * Math.pow(t, hind ? .8 : .74)); y = -(hind ? 22 : 25) * b * b; }
    const w = u < duty ? u / duty * .24 : .24 + (u - duty) / (1 - duty) * .76; return [x + (far ? 4 : 0), y, (hind ? HOCK : WRIST)(w)];
  }

  /* ---------- the rig ---------- */
  const chain = (n, l) => ({ n, l, x: new Float64Array(n), y: new Float64Array(n), px: new Float64Array(n), py: new Float64Array(n), ok: 0 });
  const make = () => ({ ph: .3, air: S0(0), dash: S0(0), w: S0(0), drop: S0(0), tilt: S0(0), kick: S0(0), look: S0(0), night: null, key: 0, rate: 5, blink: 2, gr: true, vy: 0, wy: 0, wx: 0, t: 0, ear: [chain(EAR, EARL), chain(EAR, EARL)], rib: chain(RIB, RIBL), b: null });

  // key poses in the air: near hind x, y, angle; near fore x, y, angle; bend of the spine
  const RISE = [-98, -7, 2.6, 50, -34, 2.7, -.8], APEX = [-36, -23, .62, 52, -29, 2.3, .5], FALL = [-10, -20, .3, 67, -8, 1.1, .15], DASH = [-114, -40, 2.95, 106, -47, .3, -1];
  const bez = (i, w) => { const t = (w + 1) / 2, u = 1 - t, m = APEX[i] * 2 - (RISE[i] + FALL[i]) / 2; return RISE[i] * u * u + m * 2 * u * t + FALL[i] * t * t; };

  function skeleton(h, o) { // all the joints, from the state of the springs
    const v = o.v || 640, stride = 268 + (v - 560) * .2, hd = Math.min(.28, 98 / stride), fd = Math.min(.23, 76 / stride), p = h.ph, a = clamp(h.air.v, 0, 1), d = clamp(h.dash.v, 0, 1), w = clamp(h.w.v, -1.15, 1.15), k = h.kick.v;
    const g = (1 - a) * (1 - d), flexR = cos(TAU * (p - .9)) * .92 + .08 * cos(TAU * 2 * p), f = mix(mix(flexR, bez(6, w) - k * .5, a), DASH[6], d);
    const bob = g * (4.6 * cos(TAU * 2 * (p - .125)) - 3) + h.drop.v * 15 * (1 - d) - 5 * a, tilt = g * -.085 * sin(TAU * (p + .02)) + h.tilt.v;
    const O = [0, -56 + bob], place = (x, y) => { const q = rot(x, y, tilt); return [q[0] + O[0], q[1] + O[1]]; };
    const hip = place(-32 + f * 8.5, 3 - f * 1.5), sho = place(28 - f * 6.5, 3.5 + f * 1.2), mid = place(-3 + f * 1.5, -7 - f * 7.5), pel = tilt + f * .2, che = tilt - f * .1;
    const at = (c, x, y, r) => { const q = rot(x, y, r); return [c[0] + q[0], c[1] + q[1]]; };
    // the head keeps steadier than the body, as an animal's does
    const nod = tilt * .45 + h.look.v + g * .03 * sin(TAU * (p + .3)), nb = place(0, 0), hd0 = [57 - f * 4 + nb[0] + sin(tilt) * 26, -88 + bob * .45 - h.drop.v * 1.5 + (rot(57, -32, tilt)[1] + 32) * .72];
    const legs = [];
    for (let i = 0; i < 4; i++) {
      const hind = i < 2, near = i === 0 || i === 3, R = foot(i, p, stride, hd, fd), b = hind ? 0 : 3, far = near ? 0 : 1;
      let ax = bez(b, w) + far * (hind ? 9 : -9), ay = bez(b + 1, w) + far * (hind ? -5 : 5), an = bez(b + 2, w) + far * .12; if (hind) { ax -= k * 20; ay += k * 17; an += k * .7; } else { ax -= k * 6; ay -= k * 5; }
      let q = rot(ax, ay + 56, tilt); ax = q[0]; ay = q[1] + O[1]; const s = sin(h.t * 21 + i * 1.7) * 1.6; q = rot(DASH[b] + far * (hind ? 7 : -8), DASH[b + 1] + far * 7 + s + 56, tilt); const dx = q[0], dy = q[1] + O[1];
      const x = mix(mix(R[0], ax, a), dx, d), y = mix(mix(R[1], ay, a), dy, d) + (hind ? 10 : 26) * 4 * d * (1 - d) + (hind ? 0 : 8) * 4 * a * (1 - a) * (1 - d), ang = mix(mix(R[2], an, a), DASH[b + 2] + far * .1, d);
      if (hind) { const H = at(hip, 1, 3, pel), L = 23, hx = x - cos(ang) * L, hy0 = y - 4 - sin(ang) * L, lo = H[1] + 15, hy = hy0 > lo + 8 ? hy0 : lo + 8 * Math.exp((hy0 - lo - 8) / 8), j = ik(H[0], H[1], hx, hy, 28, 30, 1), ex = hx - j[2], ey = hy - j[3]; legs.push([H, [j[0], j[1]], [j[2], j[3]], [x - ex * .7, y - 4 - ey * .7]]); }
      else { const H = at(sho, 1, 4, che), L = 12, wx = x - cos(ang) * L, wy = y - 3.6 - sin(ang) * L, j = ik(H[0], H[1], wx, wy, 25, 27, -1), ex = wx - j[2], ey = wy - j[3]; legs.push([H, [j[0], j[1]], [j[2], j[3]], [x - ex * .8, y - 3.6 - ey * .8]]); }
    }
    return h.b = { hip, sho, mid, pel, che, tilt, f, nod, head: hd0, legs, d, a, at };
  }
  const onHead = (b, x, y) => b.at(b.head, x, y, b.nod);

  function swing(c, x, y, o, dt, ear) { // a chain of links blown back by the wind, its height in the world so that jumps and landings run through it
    if (!c.ok) { for (let i = 0; i < c.n; i++) { c.x[i] = c.px[i] = x - i * c.l * .9; c.y[i] = c.py[i] = y - (ear ? i * c.l * .5 : 0); } c.ok = 1; }
    const wind = o.wind, keep = Math.exp(-dt * (ear ? 7 : 5)); c.x[0] = c.px[0] = x; c.y[0] = c.py[0] = y;
    for (let i = 1; i < c.n; i++) {
      const u = i / (c.n - 1), ph = o.t * (ear ? 15 : 19) - i * (ear ? .75 : .74) + (o.seed || 0); let ax = -wind * (ear ? 2.1 : 3.4), ay = ear ? 420 : 120;
      ay += sin(ph) * wind * (ear ? .5 : 2.5) * (ear ? u : 1 - .25 * u) + sin(ph * .43 + 1.3) * wind * (ear ? .28 : .7) * u;
      if (ear) { const r = o.rest + i * o.curl, s = 1500 * Math.pow(1 - u * .82, 1.5); let rx = x, ry = y; for (let j = 0; j < i; j++) { rx += cos(o.rest + j * o.curl) * c.l; ry += sin(o.rest + j * o.curl) * c.l; } ax += (rx - c.x[i]) * s; ay += (ry - c.y[i]) * s; }
      const vx = (c.x[i] - c.px[i]) * keep, vy = (c.y[i] - c.py[i]) * keep; c.px[i] = c.x[i]; c.py[i] = c.y[i]; c.x[i] += vx + ax * dt * dt; c.y[i] += vy + ay * dt * dt;
    }
    for (let i = 2; i < c.n; i++) { const dx = c.x[i] - c.x[i - 2], dy = c.y[i] - c.y[i - 2], d = Math.hypot(dx, dy) || 1, m = c.l * (ear ? 1.97 : 1.9); if (d < m) { const e = (d - m) / d * .5; c.x[i] -= dx * e; c.y[i] -= dy * e; if (i > 2) { c.x[i - 2] += dx * e; c.y[i - 2] += dy * e; } } }
    for (let q = 0; q < 4; q++) for (let i = 1; i < c.n; i++) { const dx = c.x[i] - c.x[i - 1], dy = c.y[i] - c.y[i - 1], d = Math.hypot(dx, dy) || 1, e = (d - c.l) / d, k = i === 1 ? 1 : .5; c.x[i] -= dx * e * k; c.y[i] -= dy * e * k; if (i > 1) { c.x[i - 1] += dx * e * .5; c.y[i - 1] += dy * e * .5; } }
  }

  /* o: x, y where it is; vy its rise or fall; v its running speed; gr on the ground; dash; night; t */
  function pose(h, o, dt) {
    const y = o.y || 0, v = o.v || 640; if (Math.abs(y - h.wy) > 260 || Math.abs(o.x - h.wx) > 900) { for (const c of [...h.ear, h.rib]) c.ok = 0; h.wy = y; h.air.v = o.gr ? 0 : 1; h.air.d = 0; } h.wx = o.x;
    if (o.gr && !h.gr) { const hit = clamp(h.vy / 1100, .12, 1.25); h.drop.d += hit * 21; h.look.d += hit * 1.1; if (h.air.v > .85) h.ph = .47; }                       // landing: forefeet first, and the legs take it
    if (!o.gr && h.gr) { if (h.air.v < .15) { h.w.v = o.vy < -300 ? -1.1 : 0; h.w.d = 0; } if (o.vy < -300) h.drop.d -= 9; }                                                       // take-off: from the hind feet
    else if (!o.gr && !h.gr && o.vy < -400 && h.vy > o.vy + 350) { h.kick.d += 24; h.drop.d -= 5; h.w.v = Math.max(h.w.v, -.2); } // a kick against the air
    h.gr = o.gr; h.vy = o.vy; if (dt <= 0) { if (!h.b) skeleton(h, { v }); return; }
    const n = Math.min(14, Math.max(1, Math.ceil(dt * 240))), e = dt / n, dash = o.dash ? 1 : 0, up = clamp(o.vy / 1000, -1, 1.1), y0 = h.wy, night = o.night || 0; if (h.night === null) h.night = night;
    for (let i = 1; i <= n; i++) {
      h.t += e; h.night += (night - h.night) * (1 - Math.exp(-e * 16)); spring(h.air, o.gr ? 0 : 1, o.gr ? 46 : 34, 1, e); spring(h.dash, dash, dash ? 31 : 18, 1, e); spring(h.w, o.gr ? 0 : up, 17, .95, e); spring(h.drop, 0, 27, .52, e); spring(h.kick, 0, 15, .8, e);
      spring(h.tilt, dash ? -.03 : o.gr ? 0 : up * (up < 0 ? .34 : .27), o.gr ? 24 : 13, .9, e); spring(h.look, dash ? .05 : o.gr ? 0 : -up * .1, 15, .8, e);
      const sp = 268 + (v - 560) * .2; if (h.air.v < .6 || o.gr) h.ph = frac(h.ph + v / sp * e * (dash ? .35 : 1)); h.rate += ((dash ? 30 : 6) - h.rate) * (1 - Math.exp(-e * 9)); h.key += e * h.rate; h.blink -= e; if (h.blink < -.13) h.blink = 1.6 + frac(sin(h.t * 91.7) * 4375.85) * 3;
      const b = skeleton(h, { v }), wy = y0 + (y - y0) * i / n, wind = v * (1 + h.dash.v * .9) * 1.55;
      for (const [j, c] of h.ear.entries()) { const r = onHead(b, -4 + j * -3.5, -14.5 - j * .5); swing(c, r[0], r[1] + wy * EY, { t: h.t, seed: j * 1.3, wind, rest: b.nod - 2.42 - j * .12 - h.dash.v * .45 + h.w.v * h.air.v * .3, curl: -.055 + h.dash.v * .03 }, e, 1); }
      const r = onHead(b, -16.5, 3); swing(h.rib, r[0], r[1] + wy * EY * .5, { t: h.t, wind }, e, 0);
    }
    h.wy = y;
  }

  /* ---------- drawing ---------- */
  // a limb: a smooth line through joints [x, y, radius], turned into an outline. spine() works it out once; trace() lays it down, grown by g
  function spine(J, q = 4) {
    const P = [], n = J.length; for (let i = 0; i < n - 1; i++) { const a = J[i - 1] || J[i], b = J[i], c = J[i + 1], d = J[i + 2] || c; for (let s = 0; s < q; s++) { const t = s / q, t2 = t * t, t3 = t2 * t, o = []; for (let k = 0; k < 3; k++) o.push(.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t2 + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t3)); P.push(o); } } P.push(J[n - 1].slice());
    for (let i = 0; i < P.length; i++) { const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; P[i].push((b[0] - a[0]) / l, (b[1] - a[1]) / l); } return P;
  }
  function trace(g, P, grow = 0) { // one flowing line round the limb: rounded on the outside of a bend; where the inside folds, a disc fills the crease
    const n = P.length - 1, D = [], pins = []; for (let i = 0; i < n; i++) D.push(Math.atan2(P[i + 1][1] - P[i][1], P[i + 1][0] - P[i][0]));
    let lx = 0, ly = 0, soft = false; const rad = i => Math.max(.1, P[i][2] + grow), end = () => { if (soft) g.lineTo(lx, ly); soft = false; };
    const side = (i, da, db) => {
      const p = P[i], r = rad(i), A = da - Math.PI / 2; let turn = db - da; turn -= TAU * Math.round(turn / TAU);
      if (turn > .4) { end(); g.arc(p[0], p[1], r, A, A + turn); return; }
      const m = A + turn / 2, x = p[0] + cos(m) * r, y = p[1] + sin(m) * r; if (turn < -.1 && i !== pins[pins.length - 1]) pins.push(i);
      if (soft) g.quadraticCurveTo(lx, ly, (lx + x) / 2, (ly + y) / 2); lx = x; ly = y; soft = true;
    };
    const d0 = D[0], d1 = D[n - 1], q = P[0], e = P[n]; g.moveTo(q[0] + cos(d0 - Math.PI / 2) * rad(0), q[1] + sin(d0 - Math.PI / 2) * rad(0));
    for (let i = 1; i < n; i++) side(i, D[i - 1], D[i]); end(); g.arc(e[0], e[1], rad(n), d1 - Math.PI / 2, d1 + Math.PI / 2);
    for (let i = n - 1; i > 0; i--) side(i, D[i] + Math.PI, D[i - 1] + Math.PI); end(); g.arc(q[0], q[1], rad(0), d0 + Math.PI / 2, d0 + Math.PI * 1.5); g.closePath();
    for (const i of pins) { const p = P[i], r = rad(i); g.moveTo(p[0] + r, p[1]); g.arc(p[0], p[1], r, 0, TAU); }
  }
  const fill = (g, P, c, grow) => { g.beginPath(); trace(g, P, grow); g.fillStyle = c; g.fill(); };
  const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)), DAY = { ink: '#6a1a2c', lite: '#fffaf0', mid: '#f6dfcb', dark: '#d3a593', edge: '#dcb4a1' }, NIGHT = { ink: '#083640', lite: '#fbfffa', mid: '#cfe6e0', dark: '#86b3b3', edge: '#9cc4c1' };
  const SH = Array.from({ length: 17 }, (_, i) => { const o = {}; for (const k in DAY) { const a = hex(DAY[k]), b = hex(NIGHT[k]); o[k] = `rgb(${a.map((v, j) => Math.round(mix(v, b[j], i / 16))).join()})`; } return o; });
  const RED = '#c2182f', BLUE = '#2f55b8', GOLD = '#e9a920', INK = 2.7;
  const link = (h, c, rad) => { const J = []; for (let i = 0; i < c.n; i++) J.push([c.x[i], c.y[i] - h.wy * EY * (c === h.rib ? .5 : 1), rad(i / (c.n - 1))]); return spine(J, 2); };
  const earR = t => 3.2 + 6.4 * Math.pow(sin(Math.PI * Math.pow(clamp(t * .93 + .04, 0, 1), .82)), .9) - t * 1.6, HL = [15.5, 9.8, 5.5, 4.6], FL = [11, 6.7, 4.8, 4.6];
  const headPath = (g, grow) => { const G = 1 + grow / 21, p = (x, y) => [x * G, y * G]; g.moveTo(...p(-19, 2)); g.bezierCurveTo(...p(-19, -17), ...p(1, -25), ...p(14, -14)); g.bezierCurveTo(...p(24, -9.500), ...p(38, -4), ...p(35.500, 4.500)); g.bezierCurveTo(...p(31, 14), ...p(9, 18), ...p(-2, 17)); g.bezierCurveTo(...p(-13, 16.500), ...p(-19, 10), ...p(-19, 2)); g.closePath(); };

  function draw(g, h, o = {}) { // o.seams 0..2 mended cracks; o.ready: the ribbon is red when a dash is ready; o.flat: one colour, for echoes
    if (!h.b) skeleton(h, { v: 640 }); const b = h.b, { hip, sho, mid, pel, che, f, at, legs, head } = b, flat = o.flat, C = SH[Math.round(clamp(h.night || 0, 0, 1) * 16)], { ink, lite, mid: tone, dark, edge } = C;
    g.save(); g.lineCap = g.lineJoin = 'round';
    const J = (c, x, y, r, a) => { const q = at(c, x, y, a); return [q[0], q[1], r]; };
    const body = spine([J(hip, -15, -1, 13.5, pel), J(hip, -2, -5, 20, pel), [mid[0], mid[1] - 1, 17.8 + f * 2.4], J(sho, -13, -5, 22.5, che), J(sho, 5, -7, 19.5, che), J(sho, 17, -19, 14, che), [mix(sho[0] + 26, head[0] - 6, .75), mix(sho[1] - 30, head[1] + 4, .7), 13.5]], 5);
    const L = legs.map((q, i) => spine(q.map((p, k) => [p[0], p[1], (i < 2 ? HL : FL)[k]]), 5)), tail = J(hip, -31, -10, 11, pel), tail2 = J(hip, -39, -15, 7, pel);
    const puff = grow => { g.beginPath(); g.arc(tail[0], tail[1], tail[2] + grow, 0, TAU); g.moveTo(tail2[0] + tail2[2] + grow, tail2[1]); g.arc(tail2[0], tail2[1], tail2[2] + grow, 0, TAU); g.fill(); };
    const inHead = fn => { g.save(); g.translate(head[0], head[1]); g.rotate(b.nod); fn(); g.restore(); };
    const ears = h.ear.map(c => link(h, c, earR));
    if (flat) { g.fillStyle = flat; g.beginPath(); for (const P of [...L, body, ...ears]) trace(g, P); g.fill(); puff(0); inHead(() => { g.beginPath(); headPath(g, 0); g.fill(); }); g.restore(); return; }
    // far side
    for (const i of [2, 1]) { fill(g, L[i], ink, INK); fill(g, L[i], dark); }
    fill(g, ears[1], ink, INK); fill(g, ears[1], dark);
    // the winding key stands in the middle of the back and turns with it
    { const kb = J(mid, -7, -13, 0, b.tilt), kw = cos(h.key), q = Math.abs(kw); g.save(); g.translate(kb[0], kb[1]); g.rotate(b.tilt - .13); for (const p of [0, 1]) { g.strokeStyle = p ? GOLD : ink; g.lineWidth = p ? 5 : 10; g.beginPath(); g.moveTo(0, 4); g.lineTo(0, -16); g.stroke(); g.lineWidth = p ? 4.4 : 9.4; for (const s of [-1, 1]) { g.beginPath(); g.ellipse(s * 10.5 * kw, -25, 1 + 8 * q, 9, 0, 0, TAU); g.stroke(); } } g.strokeStyle = '#ffe08a'; g.lineWidth = 1.6; g.beginPath(); g.moveTo(-1, -2); g.lineTo(-1, -14); if (q > .3) { g.moveTo(-10.5 * q - 6 * q, -29); g.quadraticCurveTo(-10.5 * q - 3 * q, -34, -10.5 * q + 2 * q, -33.500); } g.stroke(); g.restore(); }
    // one outline round everything on the near side, then the colours, so that no line cuts across the body
    g.fillStyle = ink; puff(INK); fill(g, body, ink, INK); fill(g, L[0], ink, INK); fill(g, L[3], ink, INK);
    g.fillStyle = lite; puff(0); fill(g, body, tone);
    g.save(); g.beginPath(); trace(g, body); g.clip();
    { const top = spine([J(hip, -20, -14, 16, pel), J(hip, 0, -15, 19, pel), [mid[0], mid[1] - 9, 17], J(sho, -10, -15, 20, che), J(sho, 8, -16, 18, che), J(sho, 22, -30, 16, che)], 3); fill(g, top, lite); const low = spine([J(hip, 4, 17, 7, pel), [mid[0], mid[1] + 19, 6], J(sho, -10, 19, 8, che), J(sho, 12, 15, 6, che)], 3); g.globalAlpha = .5; fill(g, low, dark); g.globalAlpha = 1; }
    // painted sprig on the flank
    g.save(); g.translate(...at(mid, 9, 4, 0)); g.rotate(b.tilt + f * .04); g.strokeStyle = g.fillStyle = BLUE; g.lineWidth = 2; g.beginPath(); g.moveTo(-12, 5); g.bezierCurveTo(-5, -9, 6, -3, -1, 4); g.moveTo(-3, -4); g.quadraticCurveTo(6, -13, 15, -6); g.stroke(); for (const [x, y] of [[6, 5], [19, -1], [-8, -11]]) { g.beginPath(); g.arc(x, y, 1.9, 0, TAU); g.fill(); } g.restore();
    const crack = (c, a, pts) => { for (const p of [0, 1]) { g.strokeStyle = p ? '#ffc93c' : '#a86a08'; g.lineWidth = p ? 2.2 : 3.8; g.beginPath(); pts.forEach(([x, y], i) => { const q = at(c, x, y, a); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); }); g.stroke(); } };
    if (o.seams) crack(mid, b.tilt, [[-21, -21], [-15, -12], [-17, -6], [-8, 1], [-10, 8], [-3, 17]]); if (o.seams > 1) crack(sho, che, [[-10, -28], [-11, -19], [-3, -14], [-5, -5], [3, 1]]);
    // where the near legs lie over the body they get a soft edge instead of a line
    fill(g, L[0], edge, 2); fill(g, L[3], edge, 2); g.restore();
    // light from the front and above: a shaded limb, with a slightly smaller lit one laid over it
    const lit = (i, R) => spine(legs[i].map((p, k) => [p[0] + 1.3, p[1] - 1.1, R[k] - 1.7]), 4); fill(g, L[0], tone); fill(g, lit(0, HL), lite); fill(g, L[3], tone); fill(g, lit(3, FL), lite);
    { const [H, N] = legs[0], a = Math.atan2(N[1] - H[1], N[0] - H[0]), c = [mix(H[0], N[0], .12) - 2, mix(H[1], N[1], .12) - 3]; g.save(); g.translate(c[0], c[1]); g.rotate(a * .5 - .3); g.fillStyle = BLUE; for (let i = 0; i < 6; i++) { g.save(); g.rotate(i * TAU / 6); g.beginPath(); g.ellipse(6.4, 0, 4.3, 2.5, 0, 0, TAU); g.fill(); g.restore(); } g.fillStyle = GOLD; g.beginPath(); g.arc(0, 0, 2.4, 0, TAU); g.fill(); g.restore(); if (o.seams > 1) crack(c, a * .5, [[-15, -5], [-9, -2], [-5, 8], [3, 9], [7, 15]]); }
    // ribbon, then head and the near ear
    { const c = o.ready === false ? '#a8979a' : RED, R = link(h, h.rib, t => 6.6 * (1 - t * .5) * (.8 + .2 * cos(t * 7 - h.t * 9))); fill(g, R, ink, INK - .3); fill(g, R, c); g.strokeStyle = o.ready === false ? '#c4b8ba' : '#ea4a55'; g.lineWidth = 2; g.beginPath(); for (let i = 1; i < R.length - 2; i++) { const p = R[i]; g.lineTo(p[0] + p[4] * p[2] * .42, p[1] - p[3] * p[2] * .42); } g.stroke(); }
    inHead(() => {
      g.fillStyle = ink; g.beginPath(); headPath(g, INK); g.fill();
      g.strokeStyle = ink; g.lineWidth = 13.500; g.beginPath(); g.moveTo(-18, 0); g.quadraticCurveTo(-13, 15, -1, 20); g.stroke(); g.strokeStyle = o.ready === false ? '#a8979a' : RED; g.lineWidth = 8.500; g.stroke();
      g.fillStyle = lite; g.beginPath(); headPath(g, 0); g.fill(); g.save(); g.clip(); g.fillStyle = tone; g.beginPath(); g.ellipse(13, 19, 34, 12, -.1, 0, TAU); g.fill(); g.fillStyle = '#f3a7a0'; g.globalAlpha = .45; g.beginPath(); g.ellipse(17, 6, 6, 3.800, -.1, 0, TAU); g.fill(); g.restore();
      const lid = h.blink < 0 ? 1 - Math.abs(h.blink + .065) / .065 : 0, open = 1 - lid * .92; g.fillStyle = '#23131c'; g.beginPath(); g.ellipse(12, -5, 4.7, 5.8 * open, -.18, 0, TAU); g.fill(); if (open > .5) { g.fillStyle = '#fff'; g.beginPath(); g.arc(13.700, -7.200, 1.800, 0, TAU); g.fill(); }
      g.fillStyle = RED; g.beginPath(); g.ellipse(34, .5, 3.4, 2.800, .5, 0, TAU); g.fill(); g.strokeStyle = dark; g.lineWidth = 1.800; g.beginPath(); g.moveTo(31.500, 4.500); g.quadraticCurveTo(26, 8.500, 20.500, 7.500); g.stroke();
      if (o.seams) for (const p of [0, 1]) { g.strokeStyle = p ? '#ffc93c' : '#a86a08'; g.lineWidth = p ? 2.2 : 3.8; g.beginPath(); [[-11, -11], [-4, -7], [-6, 0], [2, 4], [0, 11]].forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke(); }
    });
    fill(g, ears[0], ink, INK); fill(g, ears[0], lite); fill(g, link(h, h.ear[0], t => t < .06 || t > .9 ? .2 : earR(t) * .42), '#e2697a');
    inHead(() => { g.fillStyle = lite; g.beginPath(); g.ellipse(-3.500, -8.500, 7.500, 5, .1, 0, TAU); g.fill(); });
    g.restore();
  }
  return { make, pose, draw, foot };
})();
if (typeof module !== 'undefined') module.exports = Hare;
