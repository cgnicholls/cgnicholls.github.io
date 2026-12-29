/* Rules of the game: pure functions, no drawing, no clock. Everything is repeatable from the course number. */
const Core = (() => {
  const TICK = 1 / 120, HOUR = 21000; // the course is a clock face: this many steps to the hour
  const EV = { JUMP: 1, AIRJUMP: 2, DASH: 4, LAND: 8, SMASH: 16, FALL: 32, CRASH: 64, SPRING: 128 };
  // Tuning: change these to change the feel
  const K = {
    v0: 560, vGain: 620, vScale: 110000,       // running speed and how quickly it grows with distance
    jump: 1000, airJump: 880, spring: 1350,   // take-off speeds
    gHold: 2400, gCut: 5200, gFall: 3600, vMax: 1500, // gravity: holding jump, let go early, falling
    moon: .76,                                // by night, gravity is this much of what it is by day
    dash: .26, dashBoost: 1.75, cool: .5,     // dash length, speed-up, recharge
    coyote: .09, buffer: .12,                 // forgiveness: late jumps off an edge, early presses before landing
    lip: 34, glassW: 58, glassH: 122, thornH: 44, bob: 33
  };
  const clamp = (a, lo, hi) => a < lo ? lo : a > hi ? hi : a;
  const mix = (a, b, t) => a + (b - a) * t;
  const speed = x => K.v0 + K.vGain * (1 - Math.exp(-Math.max(0, x) / K.vScale));

  function rng(seed) {
    let a = (seed * 2654435761) >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* P ledges: t is 's' (always solid), 'd' (solid by day) or 'n' (solid by night); k 'c' crumbles; A, f, ph make it swing.
     G hourglasses. F dandelions. N thorns: t says when they are open ('d', 'n'). J springs. B pendulums. */
  const ledgeY = (p, x) => p.A ? p.y + p.A * Math.sin((x - p.x) * p.f + p.ph) : p.y;
  const bobAt = (b, x) => { const a = b.A * Math.sin((x - b.x) * b.f + b.ph); return [b.x + b.L * Math.sin(a), b.y + b.L * Math.cos(a), a]; };
  function course(seed, from = 0) {
    const r = rng(seed + 11), X0 = from * HOUR, c = { seed, from, P: [], G: [], F: [], N: [], J: [], B: [], marks: [], hours: [], x: X0 - 900, y: 0, n: 0, last: '', hour: from };
    const R = (a, b) => a + (b - a) * r(), flip = () => r() < .5 ? 'd' : 'n', other = t => t === 'd' ? 'n' : 'd';
    const sec = s => s * speed(c.x), prev = () => c.P[c.P.length - 1];
    const add = (t, s, dy = 0, o) => {
      c.y = clamp(c.y + dy, -200, 200); const l = prev();
      if (!o && t === 's' && l && l.t === 's' && !l.k && !l.A && l.y === c.y && Math.abs(l.x + l.w - c.x) < .01) { const w = sec(s); l.w += w; c.x += w; return l; } // more of the same ledge
      const p = { x: c.x, w: sec(s), y: c.y, t, id: c.P.length, s: (r() * 1e6) | 0, ...o }; c.P.push(p); c.x += p.w; return p;
    };
    const gap = s => { c.x += sec(s); };
    const glass = (x, y) => c.G.push({ x, y, id: c.G.length }), dan = (x, y) => c.F.push({ x, y, id: c.F.length }), thorn = (x, y, w, t) => c.N.push({ x, y, w, t, id: c.N.length, s: (r() * 1e6) | 0 });
    const line = (x, x1, h = 46) => { for (; x < x1; x += 92) dan(x, c.y - h); };
    const row = (p, a, b, h = 46) => { for (let x = p.x + p.w * a; x < p.x + p.w * b; x += 92) dan(x, p.y - h); };
    const arc = (p, q, h) => { const x0 = p.x + p.w - 30, x1 = q.x + 60, n = Math.max(3, Math.round((x1 - x0) / 92)); for (let i = 0; i <= n; i++) { const k = i / n; dan(mix(x0, x1, k), mix(p.y, q.y, k) - 46 - h * 4 * k * (1 - k)); } };
    const swing = (d, o) => ({ A: mix(55, 88, d), f: 6.283 / (speed(c.x) * mix(1.7, 1.15, d)), ph: R(0, 6.28), ...o });
    // s(a, b): a length in seconds that tightens from a to b as the night wears on
    let d = 0; const s = (a, b) => mix(a, b, d) * R(.93, 1.07);

    const pat = {
      meadow() { const x = c.x; add('s', s(1.5, .9)); line(x + 60, c.x - 80); },
      gap() { const p = prev(); gap(s(.42, .66)); const q = add('s', s(1.3, .62), R(-90, 90)); arc(p, q, 130); },
      up() { const p = prev(); gap(s(.48, .74)); const q = add('s', s(1.2, .66), -R(150, 215)); arc(p, q, 150); },
      down() { const p = prev(); gap(s(.6, .82)); const q = add('s', s(1.3, .7), R(120, 230)); arc(p, q, 90); },
      steps() { const n = 3 + Math.round(d * 2); for (let i = 0; i < n; i++) { gap(s(.32, .42)); const q = add('s', s(.6, .34), R(-110, 70)); dan(q.x + q.w / 2, q.y - 50); } gap(.3); add('s', s(1.1, .7), R(0, 90)); },
      glass() { gap(s(.36, .5)); const p = add('s', s(2.2, 1.35), R(-60, 60)); row(p, .1, .4); glass(p.x + p.w * .58, p.y); if (d > .1 && r() < .5) glass(p.x + p.w * .58, p.y - K.glassH - 4); },
      double() { gap(s(.35, .45)); const p = add('s', s(3, 2), R(-40, 40)); glass(p.x + p.w * .3, p.y); glass(p.x + p.w * .64, p.y); if (d > .35) glass(p.x + p.w * .64, p.y - K.glassH - 4); row(p, .4, .56); },
      swap() { const t = flip(); add('s', s(.55, .4)); gap(s(.36, .44)); let p = add(t, s(1.35, .66), R(-50, 50)); row(p, .15, .8); gap(s(.4, .5)); p = add(other(t), s(1.35, .66), R(-60, 60)); row(p, .15, .8); gap(s(.38, .48)); add('s', s(1.2, .75), R(-50, 60)); },
      beads() { let t = flip(); add('s', s(.6, .45)); const n = 3 + Math.round(d * 5); for (let i = 0; i < n; i++) { gap(s(.34, .4)); const p = add(t, s(.95, .46), R(-65, 65)); dan(p.x + p.w * .4, p.y - 48); dan(p.x + p.w * .4 + 92, p.y - 48); t = other(t); } gap(.34); add('s', s(1.3, .8), R(-20, 60)); },
      fork() { add('s', s(.5, .4)); gap(.36); const x = c.x, y = c.y, t = flip(); const hi = add(t, 1.9, -150); row(hi, .1, .9); const X = c.x; c.x = x; c.y = clamp(y + 60, -200, 200); const lo = add(other(t), 1.9); row(lo, .1, .9); c.P.sort((a, b) => a.x - b.x); c.x = X; c.y = y; gap(.4); add('s', s(1.4, .8)); },
      leap() { const p = prev(), x0 = c.x, y0 = p.y, g = s(.92, 1.12) * speed(c.x); glass(x0 + g * .5, y0 - 118); for (let i = 1; i < 4; i++) dan(x0 + g * .5 + 60 + i * 80, y0 - 170 + i * i * 9); c.x += g; add('s', s(1.5, .8), R(0, 80)); },
      relay() { const t = flip(); add('s', s(.7, .5)); gap(.32); let p = add(t, s(1.05, .6), 0); row(p, .2, .8); const g = s(.72, .8) * speed(c.x); glass(c.x + g * .5, c.y - 100); c.x += g; p = add(other(t), s(1.15, .62), R(0, 60)); row(p, .3, .9); gap(s(.36, .44)); add('s', s(1.3, .75)); },
      trap() { const t = flip(); add('s', s(.7, .5)); gap(.34); const p = add(t, s(1.5, 1), R(-40, 40)); glass(p.x + p.w * .72, p.y); gap(.3); add('s', s(1.5, .8), R(20, 90)); },
      // one o'clock: gaps only the moon can carry you over
      moon() { const p = add('s', s(.8, .55)); gap(s(1.16, 1.42)); const q = add('s', s(1.5, .85), R(20, 110)); arc(p, q, 225); },
      moonsteps() { add('s', .6); for (let i = 0; i < 2; i++) { const p = prev(); gap(s(.88, 1.1)); const q = add(i ? 's' : 'n', s(1.1, .6), R(-20, 60)); arc(p, q, 190); } add('s', s(.9, .5)); },
      // two o'clock: thorns that open in their own half of the day
      thorn() { gap(s(.36, .46)); const n = d < .2 ? 1 + (r() < .5) : 2 + (r() < d * .8), p = add('s', .55 + n * s(.95, .68) + .2, R(-60, 60)); let t = flip(); for (let i = 0; i < n; i++) { const x = p.x + sec(.55) + i * (p.w - sec(.75)) / n + sec(.2); thorn(x, p.y, R(84, 130), t); dan(x, p.y - 190); if (r() < .75) t = other(t); } },
      thornglass() { gap(.38); const p = add('s', s(2.4, 1.75), R(-40, 40)); glass(p.x + p.w * .34, p.y); thorn(p.x + p.w * .72, p.y, R(90, 130), flip()); },
      thornswap() { const t = flip(); add('s', s(.6, .45)); gap(s(.36, .44)); let p = add(t, s(1.5, .95), R(-50, 50)); thorn(p.x + p.w * .62, p.y, 88, t); gap(s(.38, .46)); p = add(other(t), s(1.3, .75), R(-40, 40)); row(p, .3, .9); gap(.38); add('s', s(1.2, .7), R(-30, 50)); },
      // three o'clock: springs
      spring() { gap(s(.5, .62)); const p = add('s', s(1.1, .8), R(150, 230)); c.J.push({ x: p.x + p.w - 62, y: p.y, id: c.J.length }); const g = s(.62, .7); gap(g); const q = add('s', s(1.7, 1.25), -R(280, 320)); for (let i = 0; i < 6; i++) dan(p.x + p.w - 40 + i * 74, p.y - 120 - 330 * Math.sin((i + .6) / 6 * 1.7)); row(q, .35, .85); },
      springwall() { gap(.42); const p = add('s', s(2.5, 2), R(60, 140)), x = p.x + p.w * .5; c.J.push({ x: x - sec(.4), y: p.y, id: c.J.length }); for (let i = 0; i < 3; i++) glass(x, p.y - i * (K.glassH + 4)); for (let i = 0; i < 4; i++) dan(x - 90 + i * 70, p.y - 440 + Math.abs(i - 1.5) * 16); },
      // four o'clock: ground that will not wait
      crumble() { add('s', s(.5, .4)); const n = 3 + Math.round(d * 3); for (let i = 0; i < n; i++) { gap(s(.4, .5)); const p = add('s', s(.75, .6), R(-95, 95), { k: 'c', ct: s(.36, .21) }); dan(p.x + p.w * .3, p.y - 48); } gap(.34); add('s', s(1.2, .7), R(-20, 60)); },
      crumbleswap() { add('s', s(.6, .45)); let t = flip(); const n = 3 + Math.round(d * 2); for (let i = 0; i < n; i++) { gap(s(.36, .42)); add(t, s(.9, .66), R(-60, 60), { k: 'c', ct: s(.46, .33) }); t = other(t); } gap(.34); add('s', s(1.3, .75), R(-20, 60)); },
      // five o'clock: ledges on the swing
      swing() { add('s', s(.5, .4)); const n = 2 + Math.round(d * 2); c.y = clamp(c.y, -110, 110); for (let i = 0; i < n; i++) { gap(s(.42, .52)); const p = add('s', s(.9, .52), R(-40, 40), swing(d)); c.y = clamp(c.y, -110, 110); dan(p.x + p.w / 2, p.y - 90); } gap(s(.36, .42)); add('s', s(1.3, .75), R(-30, 60)); },
      swingswap() { add('s', s(.6, .45)); let t = flip(); c.y = clamp(c.y, -100, 100); for (let i = 0; i < 3; i++) { gap(s(.38, .44)); add(t, s(.95, .62), R(-40, 40), swing(d * .8)); c.y = clamp(c.y, -110, 110); if (r() < .7) t = other(t); } gap(.38); add('s', s(1.3, .75), R(-20, 60)); },
      // six o'clock: pendulums
      pendulum() { gap(s(.36, .46)); const n = 1 + (r() < d - .4), p = add('s', 1.2 + n * s(1.05, .72), R(-30, 60)); for (let i = 0; i < n; i++) { const x = p.x + sec(.95) + i * sec(s(1.05, .72)); c.B.push({ x, y: p.y - 436, L: 392, A: mix(.75, 1, d), f: 6.283 / (speed(x) * mix(2, 1.45, d)), ph: r() < .6 ? R(-.35, .35) + (r() < .5 ? 0 : 3.14) : R(0, 6.28), id: c.B.length }); } row(p, .15, .3); },
      pendgap() { const p = add('s', s(.6, .45)), g = sec(s(.78, .9)); c.B.push({ x: c.x + g * .5, y: p.y - 560, L: 392, A: .95, f: 6.283 / (speed(c.x) * mix(2, 1.5, d)), ph: R(0, 6.28), id: c.B.length }); c.x += g; add('s', s(1.3, .8), R(-20, 60)); },
      // seven and after: everything at once
      gauntlet() { gap(.4); const p = add('s', s(3.6, 2.9), R(-30, 40)), t = flip(); thorn(p.x + p.w * .22, p.y, 96, t); glass(p.x + p.w * .5, p.y); thorn(p.x + p.w * .78, p.y, 110, r() < .5 ? t : other(t)); },
      blink() { add('s', .5); let t = flip(); const n = 4 + Math.round(d * 3); for (let i = 0; i < n; i++) { gap(s(.34, .38)); add(t, s(.55, .42), R(-45, 45)); t = other(t); } gap(.34); add('s', s(1.2, .8)); }
    };
    // name, first hour, last hour, weight
    const book = [['meadow', 0, 6, .6], ['gap', 0, 7, 2], ['up', 0, 7, 1.6], ['down', 0, 7, 1.6], ['steps', .3, 99, 1.6], ['glass', 0, 9, 4], ['double', .4, 99, 3.4], ['swap', 0, 8, 3], ['beads', .5, 99, 3], ['fork', .3, 5, 2], ['leap', .4, 99, 3], ['relay', .7, 99, 3], ['trap', 1.2, 99, 2.4],
      ['moon', 1, 99, 2.4], ['moonsteps', 1.4, 99, 2], ['thorn', 2, 99, 3.2], ['thornglass', 2.4, 99, 2.4], ['thornswap', 2.6, 99, 2.4], ['spring', 3, 99, 2.4], ['springwall', 3.4, 99, 2], ['crumble', 4, 99, 3], ['crumbleswap', 4.3, 99, 3], ['swing', 5, 99, 3], ['swingswap', 5.3, 99, 3], ['pendulum', 6, 99, 2.8], ['pendgap', 6.4, 99, 2.2], ['gauntlet', 7, 99, 3], ['blink', 8, 99, 3]];
    const opening = ['gap', 'up', 'glass', 'swap', 'down', 'glass', 'swap'], fresh = [null, 'moon', 'thorn', 'spring', 'crumble', 'swing', 'pendulum', 'gauntlet', 'blink'];
    let queue = from ? [fresh[from], fresh[from]].filter(Boolean) : opening.slice();
    c.to = X => {
      while (c.x < X) {
        const h = Math.max(0, c.x) / HOUR; d = Math.min(1, h / 11); let k;
        if (Math.floor(h) > c.hour) { c.hour = Math.floor(h); const x = c.x; add('s', s(1.5, 1.1)); line(x + 190, c.x - 80); c.hours.push({ h: c.hour, x: x + 70, y: c.y }); if (fresh[c.hour]) queue = [fresh[c.hour], fresh[c.hour]]; continue; }
        if (queue.length) k = queue.shift();
        else {
          const can = book.filter(b => b[1] <= h && b[2] >= h && b[0] !== c.last), W = b => b[3] * (h - b[1] < 1 && b[1] >= 1 ? 2.2 : 1), sum = can.reduce((a, b) => a + W(b), 0);
          let q = r() * sum; k = can[can.length - 1][0]; for (const b of can) { q -= W(b); if (q <= 0) { k = b[0]; break; } }
        }
        c.marks.push([k, c.x]); pat[k](); c.last = k; c.n++;
      }
      return c;
    };
    const first = add('s', 0); first.w = 900 + speed(X0) * 1.9; c.x = first.x + first.w; row(first, .62, .92);
    return c.to(X0 + 4000);
  }

  const start = (from = 0) => ({ t: 0, x: from * HOUR, y: 0, vy: 0, gr: true, on: 0, coy: 0, jumps: 1, ad: 1, dash: 0, cool: 0, grace: 0, night: 0, jb: 0, db: 0, sp: 0, cr: -1, ct: 0, hx: -1e9, lg: 0, pi: 0, gi: 0, ti: 0, ji: 0, bi: 0, dead: 0, n: 0 });
  const lit = (t, night) => t === 's' || t === (night ? 'n' : 'd');
  const solid = (p, s) => lit(p.t, s.night) && !(p.id === s.cr && s.ct <= 0);

  /* One tick. held: jump is down; pj, pd: jump or dash was pressed on this tick. Returns what happened, as EV bits. */
  function step(s, c, held, pj, pd) {
    let ev = 0; const D = TICK, end = why => { s.dead = 1; s.why = why; ev |= why === 'fall' ? EV.FALL : EV.CRASH; };
    s.t += D; s.cool -= D; s.coy -= D; s.grace -= D; if (s.cr >= 0 && s.ct > 0) s.ct -= D;
    s.jb = pj ? K.buffer : s.jb - D; s.db = pd ? K.buffer : s.db - D;
    if (s.db > 0 && s.cool <= 0 && s.dash <= 0 && (s.gr || s.ad > 0)) {
      if (!s.gr) s.ad--;
      s.dash = K.dash; s.cool = K.cool; s.db = 0; s.night ^= 1; s.vy = 0; s.sp = 0; s.jumps = Math.max(1, s.jumps); ev |= EV.DASH;
    }
    if (s.jb > 0 && s.dash < K.dash - .09) {
      if (s.gr || s.coy > 0) { s.vy = -K.jump; s.gr = false; s.coy = 0; s.jb = 0; s.dash = 0; s.sp = 0; ev |= EV.JUMP; }
      else if (s.jumps > 0) { s.vy = -K.airJump; s.jumps--; s.jb = 0; s.dash = 0; s.sp = 0; ev |= EV.AIRJUMP; }
    }
    let v = speed(s.x);
    if (s.dash > 0) { v *= K.dashBoost; s.vy = 0; s.dash -= D; if (s.dash <= 0) s.grace = .06; }
    else if (!s.gr) s.vy = Math.min(K.vMax, s.vy + (s.vy < 0 ? (held || s.sp ? K.gHold : K.gCut) : K.gFall) * (s.night ? K.moon : 1) * D);
    if (s.vy >= 0) s.sp = 0;
    const ox = s.x, P = c.P; s.x += v * D; s.y += s.vy * D;
    while (s.pi < P.length && P[s.pi].x + P[s.pi].w < s.x - 60 && P[s.pi].x < s.x - 60) s.pi++;
    let on = false;
    for (let i = s.pi; i < P.length && P[i].x < s.x + 40; i++) {
      const p = P[i]; if (p.x + p.w < s.x - 26 || p.x > s.x + 26 || !solid(p, s)) continue;
      const q = ledgeY(p, s.x);
      if (s.vy >= 0 && (s.y >= q - .01 && s.y <= q + K.lip || s.gr && s.on === p.id && Math.abs(s.y - q) < 40)) {
        if (!s.gr) { ev |= EV.LAND; s.fall = s.vy; s.pop = s.y - q; }
        s.y = q; s.vy = 0; on = true; s.on = p.id; s.lg = p.y; s.jumps = 1; s.ad = 1; if (p.k === 'c' && s.cr !== p.id) { s.cr = p.id; s.ct = p.ct; } break;
      }
      if (p.t === 's' && !p.k && !p.A && ox + 26 < p.x && s.y > q + K.lip && s.y < q + 130) end('wall');
    }
    if (s.gr && !on && s.vy >= 0) s.coy = K.coyote;
    s.gr = on;
    const J = c.J; while (s.ji < J.length && J[s.ji].x < s.x - 100) s.ji++;
    if (s.ji < J.length) { const j = J[s.ji]; if (Math.abs(j.x - s.x) < 36 && s.y >= j.y - 16 && s.y <= j.y + 30 && s.vy >= 0 && s.dash <= 0) { s.vy = -K.spring; s.gr = false; s.coy = 0; s.sp = 1; s.jumps = 1; s.ad = 1; s.spring = j; ev |= EV.SPRING; } }
    const G = c.G; while (s.gi < G.length && G[s.gi].x < s.x - 200) s.gi++;
    for (let i = s.gi; i < G.length && G[i].x < s.x + 120; i++) {
      const g = G[i]; if (g.x <= s.hx) continue;
      if (Math.abs(g.x - s.x) < K.glassW / 2 + 28 && s.y > g.y - K.glassH && s.y - 64 < g.y) {
        if (s.dash > 0 || s.grace > 0) { s.hx = g.x; s.cool = 0; s.ad = 1; s.jumps = 1; ev |= EV.SMASH; } else end('glass');
      }
    }
    const N = c.N; while (s.ti < N.length && N[s.ti].x < s.x - 200) s.ti++;
    for (let i = s.ti; i < N.length && N[i].x < s.x + 140; i++) { const q = N[i]; if (lit(q.t, s.night) && Math.abs(q.x - s.x) < q.w / 2 + 14 && s.y > q.y - K.thornH && s.y < q.y + 30) end('thorn'); }
    const B = c.B; while (s.bi < B.length && B[s.bi].x < s.x - 600) s.bi++;
    for (let i = s.bi; i < B.length && B[i].x < s.x + 480; i++) { const [x, y] = bobAt(B[i], s.x); if ((x - s.x) ** 2 + (y - s.y + 38) ** 2 < (K.bob + 22) ** 2) end('pendulum'); }
    if (!s.dead && s.y > s.lg + 620) end('fall');
    s.n++;
    return ev;
  }

  /* Look-ahead player: depth-first search over jump, hold, release and dash. It plays behind the title and checks courses. */
  function plan(s0, c, held0 = 0, secs = 2.2, every = 10, limit = 30000) {
    c.to(s0.x + secs * 1900 + 1500);
    const need = Math.ceil(secs / TICK / every), seen = new Set(), path = []; let nodes = 0;
    const go = (s, k, held) => {
      if (k >= need && (s.gr || s.dash > 0)) return true;
      if (k >= need + 14 || ++nodes > limit) return false;
      const key = k + '|' + Math.round(s.y / 16) + '|' + Math.round(s.vy / 130) + '|' + Math.round(s.x / 45) + '|' + s.night + s.jumps + s.ad + (s.cool > 0 ? 1 : 0) + (s.ct > 0 ? 1 : 0) + s.sp + (s.dash > 0 ? 1 : 0) + held + (s.gr ? 1 : 0);
      if (seen.has(key)) return false; seen.add(key);
      let acts = s.gr ? [0, 2, 3] : held && s.vy < 0 ? [1, 0, 3, 2] : [0, 2, 3];
      if (s.gr) { const v = speed(s.x) * .16; let end = true; for (let i = s.pi; i < c.P.length && c.P[i].x < s.x + v; i++) if (c.P[i].x + c.P[i].w > s.x + v && Math.abs(ledgeY(c.P[i], s.x) - s.y) < 40 && solid(c.P[i], s)) end = false; if (end) acts = [2, 0, 3]; } // jump near an edge
      if (!s.gr && s.vy > -120 && s.jumps > 0 && s.dash <= 0) { // use the second jump near the top of the first, if this fall will come up short
        let nx = null; for (let i = s.pi; i < c.P.length; i++) { const p = c.P[i]; if (p.x + p.w > s.x + 40 && lit(p.t, s.night)) { nx = p; break; } }
        if (nx) { const q = K.gFall * (s.night ? K.moon : 1), dy = ledgeY(nx, s.x) - s.y, t = dy > 0 ? (-s.vy + Math.sqrt(s.vy * s.vy + 2 * q * dy)) / q : 0; if (s.x + speed(s.x) * t < nx.x + 70) acts = [2, 0, 3]; }
      }
      if (s.cool <= .05 && s.dash <= 0) { // turn the day over in good time, not at the last moment
        let cur = null, nx = null; for (let i = s.pi; i < c.P.length && !nx; i++) { const p = c.P[i]; if (p.x + p.w < s.x) continue; if (p.x <= s.x + 26) cur = p; else nx = p; }
        if (nx && nx.x - s.x < 1100 && !lit(nx.t, s.night) && (!cur || cur.t === 's' || !s.gr && cur.x + cur.w - s.x < 130)) acts = [...acts.filter(a => a === 2 && s.gr && acts[0] === 2), 3, ...acts.filter(a => a !== 3 && !(a === 2 && s.gr && acts[0] === 2))];
      }
      if (s.gr) for (let i = s.ti; i < c.N.length && c.N[i].x < s.x + speed(s.x) * .38; i++) if (c.N[i].x > s.x && lit(c.N[i].t, s.night)) acts = [2, 3, 0]; // over the middle of the thorns
      const g = c.G[s.gi]; // it likes to smash hourglasses when one is in reach
      if (g && g.x > s.hx && g.x - s.x > 60 && g.x - s.x < 210 && s.y > g.y - K.glassH && s.y - 64 < g.y) acts = [3, ...acts.filter(a => a !== 3)];
      for (const a of acts) {
        if (a === 3 && s.cool > .05) continue;
        if (a === 2 && !s.gr && s.jumps < 1 && s.coy <= 0) continue;
        const q = { ...s }, h = a === 1 || a === 2;
        for (let i = 0; i < every && !q.dead; i++) step(q, c, h, i === 0 && a === 2, i === 0 && a === 3);
        if (q.dead || (!q.gr && q.y > 250 + 225 * (Math.min(1, q.jumps) + q.ad))) continue; // below every ledge it could still climb to
        path[k] = a; path.length = k + 1;
        if (go(q, k + 1, h ? 1 : 0)) return true;
      }
      return false;
    };
    return go({ ...s0 }, 0, held0) ? { path: path.slice(), nodes, every } : { path: null, nodes, every };
  }

  return { TICK, HOUR, EV, K, ledgeY, bobAt, lit, clamp, mix, speed, rng, course, start, solid, step, plan };
})();
if (typeof module !== 'undefined') module.exports = Core;
