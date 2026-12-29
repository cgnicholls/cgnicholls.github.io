/* Hare Today: input, camera, drawing and the flow of a game. The rules live in core.js. */
{
const { TICK, HOUR, EV, K, clamp, mix, speed, ledgeY, bobAt, lit } = Core, $ = id => document.getElementById(id), TAU = Math.PI * 2;
const cv = $('world'), g = cv.getContext('2d'), calm = matchMedia('(prefers-reduced-motion:reduce)').matches, touch = matchMedia('(pointer:coarse)').matches;
const DAYS = ['Today', 'Tomorrow', 'The day after'], fmt = n => Math.round(n).toLocaleString('en-GB');
const clock = x => { const h = Math.max(0, x) / HOUR, m = Math.floor((h % 1) * 60); return `${Math.floor(h) % 12 || 12}:${String(m).padStart(2, '0')}`; }, NUM = ['Twelve', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'Eleven'];
const store = { get(k, d) { try { const v = localStorage.getItem('hare-' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem('hare-' + k, JSON.stringify(v)); } catch (e) {} } };

/* ---------- size ---------- */
let W = 1, H = 1, dpr = 1, S = 1, base = 0, hz = 0, ox = 0, S0 = 1, q2 = 2, qs = 1.25, tall = false;
function size() {
  W = innerWidth; H = innerHeight; dpr = Math.min(devicePixelRatio || 1, q2); tall = H > W * 1.1;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); S0 = Math.min(H / 720, W / 850);
  base = H * (tall ? .53 : .67); hz = H * (tall ? .62 : .72); ox = W * (tall ? .17 : .21); Sky.size(W, H, Math.min(devicePixelRatio || 1, qs)); sprites();
}

/* ---------- pictures made once ---------- */
let SP = {};
const canvas = (w, h, k, f) => { const c = document.createElement('canvas'); c.width = Math.ceil(w * k); c.height = Math.ceil(h * k); const x = c.getContext('2d'); x.scale(k, k); f(x); return { c, w, h }; };
const PAL = [
  { chalk: ['#fff0da', '#eab99a', '#a9604f'], strata: '#c98a7055', edge: '#fffdf4', grass: ['#8fae3f', '#4f7a34'], tip: '#d3dc6e', ink: '#6a1a2c', flowers: ['#fff6e0', '#d92b45', '#ffd24a'], trail: ['#ffd257', '#fff6df', '#ff9a4a', '#c8213c'] },
  { chalk: ['#c4e6dc', '#4f8f95', '#123f4b'], strata: '#0f4f5a66', edge: '#eafff6', grass: ['#3c9c86', '#12594f'], tip: '#8ff0cc', ink: '#05303b', flowers: ['#d8fff2', '#7fd6ff', '#c9b6ff'], trail: ['#a9f3dc', '#ffffff', '#5fcfd0', '#bfa8f0'] }
];
let GR = [];
function sprites() {
  const k = S0 * dpr; SP = { glass: [], dan: [], glow: [] };
  GR = PAL.map(p => { const c = g.createLinearGradient(0, 0, 0, 190); c.addColorStop(0, p.chalk[0]); c.addColorStop(.3, p.chalk[1]); c.addColorStop(1, p.chalk[2]); const q = g.createLinearGradient(0, -4, 0, 24); q.addColorStop(0, p.grass[0]); q.addColorStop(1, p.grass[1]); return { chalk: c, grass: q }; });
  for (const n of [0, 1]) {
    const p = PAL[n], sand = n ? '#8ff0e0' : '#ffbe3a';
    SP.glass[n] = canvas(96, 136, k, x => {
      x.translate(48, 132); x.lineJoin = x.lineCap = 'round';
      const bulb = () => { x.beginPath(); x.moveTo(-23, -10); x.bezierCurveTo(-27, -44, -5, -48, -4, -61); x.bezierCurveTo(-5, -74, -27, -78, -23, -112); x.lineTo(23, -112); x.bezierCurveTo(27, -78, 5, -74, 4, -61); x.bezierCurveTo(5, -48, 27, -44, 23, -10); x.closePath(); };
      bulb(); x.strokeStyle = p.ink; x.lineWidth = 8; x.stroke(); x.fillStyle = n ? '#0f5a68' : '#ffe9cf'; x.fill(); x.save(); x.clip();
      x.fillStyle = sand; x.beginPath(); x.moveTo(-30, -92); x.quadraticCurveTo(0, -84, 30, -92); x.lineTo(6, -61); x.lineTo(-6, -61); x.fill(); x.fillRect(-1.6, -64, 3.2, 40); x.beginPath(); x.moveTo(-30, -8); x.quadraticCurveTo(-8, -22, 0, -36); x.quadraticCurveTo(8, -22, 30, -8); x.fill(); x.restore();
      x.strokeStyle = '#fff'; x.lineWidth = 4; x.globalAlpha = .85; x.beginPath(); x.moveTo(-15, -101); x.quadraticCurveTo(-17, -88, -11, -80); x.moveTo(-15, -21); x.quadraticCurveTo(-17, -32, -12, -38); x.stroke(); x.globalAlpha = 1;
      for (const s of [-1, 1]) { x.strokeStyle = p.ink; x.lineWidth = 10; x.beginPath(); x.moveTo(s * 32, -10); x.lineTo(s * 32, -112); x.stroke(); x.strokeStyle = n ? '#7fc4c6' : '#b3552f'; x.lineWidth = 5; x.stroke(); }
      for (const y of [-7, -115]) { x.fillStyle = p.ink; x.beginPath(); x.roundRect(-43, y - 9, 86, 18, 7); x.fill(); x.fillStyle = n ? '#a5dcd8' : '#d9763e'; x.beginPath(); x.roundRect(-39.5, y - 5.5, 79, 11, 4); x.fill(); x.fillStyle = n ? '#e6fffa' : '#ffc88f'; x.beginPath(); x.roundRect(-36, y - 4.5, 72, 3.4, 2); x.fill(); }
    });
    SP.dan[n] = canvas(64, 64, k, x => {
      x.translate(32, 32); const r = Core.rng(5), hue = n ? '#eafff8' : '#ffffff';
      const q = x.createRadialGradient(0, 0, 2, 0, 0, 30); q.addColorStop(0, n ? '#a9f3dccc' : '#fff4c8dd'); q.addColorStop(1, '#ffffff00'); x.fillStyle = q; x.fillRect(-32, -32, 64, 64);
      x.strokeStyle = hue; x.fillStyle = hue; for (let i = 0; i < 26; i++) { const a = i / 26 * TAU, l = i % 2 ? 21 : 14 + r() * 3; x.lineWidth = 1.3; x.globalAlpha = .8; x.beginPath(); x.moveTo(Math.cos(a) * 5, Math.sin(a) * 5); x.lineTo(Math.cos(a) * l, Math.sin(a) * l); x.stroke(); x.globalAlpha = 1; for (const d of [-.32, 0, .32]) { x.lineWidth = 1.1; x.beginPath(); x.moveTo(Math.cos(a) * l, Math.sin(a) * l); x.lineTo(Math.cos(a) * l + Math.cos(a + d * 2) * 5, Math.sin(a) * l + Math.sin(a + d * 2) * 5); x.stroke(); } }
      x.fillStyle = n ? '#2c8f86' : '#b5442f'; x.beginPath(); x.arc(0, 0, 4.6, 0, TAU); x.fill();
    });
    SP.glow[n] = canvas(200, 200, .5, x => { const q = x.createRadialGradient(100, 100, 0, 100, 100, 100); q.addColorStop(0, n ? '#a9f3dcbb' : '#ffe08abb'); q.addColorStop(1, '#ffffff00'); x.fillStyle = q; x.fillRect(0, 0, 200, 200); });
  }
}
function art(p) {
  const r = Core.rng(p.s + 3), w = p.w, a = p.a = { w: p.w };
  if (p.k === 'c') { // brittle chalk: a jagged slab, already cracked
    const b = new Path2D(), n = Math.max(4, Math.round(w / 44)); b.moveTo(0, 0); for (let i = 1; i <= n; i++) b.lineTo(i * w / n, i < n ? (r() - .5) * 5 : 0); for (let i = n; i >= 0; i--) b.lineTo(clamp(i * w / n + (r() - .5) * 14, 2, w - 2), 20 + r() * 22); b.closePath(); a.body = b;
    const q = new Path2D(); for (let i = 1; i < n; i++) { let x = i * w / n + (r() - .5) * 20, y = 0; q.moveTo(x, y); while (y < 26) { x += (r() - .5) * 18; y += 7 + r() * 6; q.lineTo(x, y); } } a.cracks = q; if (p.t === 's') return a;
  }
  if (p.t === 's' && p.A) { a.slab = 1; a.motif = new Path2D(); a.rays = new Path2D(); const n = Math.max(1, Math.round(w / 110)); for (let i = 0; i < n; i++) { const x = (i + .5) * w / n; a.motif.moveTo(x + 17, 26); a.motif.arc(x, 26, 17, 0, Math.PI); for (let j = 0; j < 6; j++) { const t = (j + .5) / 6 * Math.PI; a.rays.moveTo(x + Math.cos(t) * 15, 26 + Math.sin(t) * 15); a.rays.lineTo(x + Math.cos(t) * 23, 26 + Math.sin(t) * 23); } } return a; }
  if (p.t !== 's') {
    const n = Math.max(1, Math.round(w / 96)), m = new Path2D(); for (let i = 0; i < n; i++) { const x = (i + .5) * w / n; if (p.t === 'd') { m.moveTo(x - 24, 24); m.arc(x, 24, 24, Math.PI, 0, true); } else { m.moveTo(x - 20, 24); m.quadraticCurveTo(x - 14, 60, x + 22, 52); m.quadraticCurveTo(x + 2, 46, x + 8, 24); } }
    a.motif = m; a.rays = new Path2D(); if (p.t === 'd') for (let i = 0; i < n; i++) { const x = (i + .5) * w / n; for (let j = 1; j < 6; j++) { const t = j / 6 * Math.PI; a.rays.moveTo(x + Math.cos(t) * 29, 24 + Math.sin(t) * 29); a.rays.lineTo(x + Math.cos(t) * 40, 24 + Math.sin(t) * 40); } } return a;
  }
  const dep = clamp(w * .26, 74, 185), b = new Path2D(), pts = []; for (let x = w - 6; x > 6; x -= 46 + r() * 46) { const u = (x / w - .5) * 2; pts.push([x, 26 + dep * Math.pow(1 - u * u, .6) * (.62 + .38 * r())]); }
  b.moveTo(5, 6); b.lineTo(w - 5, 6); b.lineTo(w - 2, 24); for (let i = 0; i < pts.length; i++) { const [x, y] = pts[i], [nx, ny] = pts[i + 1] || [3, 24]; b.quadraticCurveTo(x, y, (x + nx) / 2, (y + ny) / 2); } b.lineTo(2, 24); b.closePath(); a.body = b;
  const s = new Path2D(); for (const y of [44, 74, 108]) { s.moveTo(0, y); for (let x = 0; x < w; x += 70) s.quadraticCurveTo(x + 35, y + (r() - .5) * 18, x + 70, y + (r() - .5) * 8); } a.strata = s;
  const G = new Path2D(); G.moveTo(-5, 7); G.quadraticCurveTo(-6, -2, 4, -3); for (let x = 4; x < w - 4; x += 38) G.quadraticCurveTo(x + 19, -3 - r() * 5, Math.min(w - 4, x + 38), -2); G.quadraticCurveTo(w + 6, -2, w + 5, 7); for (let x = w + 5; x > -5;) { const st = 15 + r() * 20, nx = Math.max(-5, x - st); G.quadraticCurveTo((x + nx) / 2, 20 + r() * 22, nx, 9); x = nx; } G.closePath(); a.grass = G;
  const T = new Path2D(); for (let x = 10; x < w - 10; x += 12 + r() * 34) for (const d of [-5, 0, 5]) { const h = 7 + r() * 9; T.moveTo(x + d * .5, 0); T.quadraticCurveTo(x + d * .6, -h * .6, x + d * 1.5, -h); } a.tufts = T;
  a.fl = []; for (let x = 24; x < w - 20; x += 50 + r() * 120) a.fl.push([x, 9 + r() * 12, (r() * 3) | 0]); return a;
}

/* ---------- state ---------- */
let mode = 'menu', D = null, T = 0, last = 0, acc = 0, shake = 0, hold = 0, slow = 1, zoom = 1, cy = 0, seed = 1, wave = null, deadT = 0, bot = null, isDaily = false;
const hare = Hare.make(), ghosts = [Hare.make(), Hare.make()], P = [], pops = [], ghostCv = document.createElement('canvas'), gx = ghostCv.getContext('2d');
const inp = { held: false, j: false, d: false, id: null };
let run = null;

function newDay(day, from = run && run.from || 0) {
  D = { lift: 0, c: Core.course(seed, from), s: Core.start(from), gone: new Map(), sprung: new Map(), hi: 0, day, score: 0, mult: 1, chain: 0, chainT: 0, streak: 0, got: new Set(), hit: new Set(), gi: 0, fi: 0, rec: [], hist: [], ex: 0, burst: [0, 0], level: 0, mended: 0, px: from * HOUR, py: 0 };
  inp.held = inp.j = inp.d = inp.full = false; inp.back = 0; wave = null; cam.reset = 1; acc = 0; hold = 0; slow = 1; P.length = pops.length = 0; Sound.st.night = 0;
}
let demoAt = Math.floor(Math.random() * 3);
const demo = () => { const [sd, a] = DEMOS[demoAt++ % DEMOS.length]; seed = sd; newDay(0, 0); D.demo = 1; D.script = a; bot = null; };
const begin = (sd, daily, from = 0) => {
  seed = sd; isDaily = !!daily; run = { scores: [], falls: [], recs: [], times: [], from, games: store.get('plays', 0), seen: store.get('seen', {}) };
  try { history.replaceState(null, '', daily || from ? location.pathname + location.search : '#course-' + sd); } catch (e) {}
  newDay(0); show('run'); Sound.muffle(false); Sound.restart();
};
const today = () => { const d = new Date(); return 100000 + ((d.getFullYear() * 372 + d.getMonth() * 31 + d.getDate()) * 7919) % 800000; };
const fresh = () => 1 + Math.floor(Math.random() * 9999);

/* ---------- screens ---------- */
function show(m) {
  mode = m; $('menu').hidden = m !== 'menu'; $('hud').hidden = !(m === 'run' || m === 'dead' || m === 'pause'); $('between').hidden = m !== 'between'; $('end').hidden = m !== 'end'; $('pause').hidden = m !== 'pause';
  if (m === 'run') { hud.last = {}; }
  $('practice').hidden = m !== 'practice'; $('music').hidden = m !== 'music'; if (m === 'menu' && !(D && D.demo)) demo(); if (m === 'menu') { menuWords(); Sound.muffle(2); }
}
function menuWords() {
  $('how').textContent = (touch ? 'Swipe up to jump and swipe right to dash.' : 'Space to jump, X or Shift to dash.') + ' Every dash flips day and night, and coloured ground is only solid in its own half of the day.' + (touch && tall ? ' Turn your phone on its side to see further ahead.' : '');
  const b = store.get('best', 0), t = store.get('daily-' + today(), 0); const late = store.get('late', 0); $('best').textContent = b ? `Best ${fmt(b)}${late ? `, latest ${clock(late)}` : ''}${t ? `, today’s course ${fmt(t)}` : ''}` : '';
  const h = /^#course-(\d{1,6})$/.exec(location.hash); $('play').textContent = h ? 'Run course ' + h[1] : 'Run'; $('play').dataset.seed = h ? h[1] : '';
}
const hud = { last: {} };
const put = (id, v) => { if (hud.last[id] !== v) { hud.last[id] = v; $(id).textContent = v; } };
let hintNow = '';
const NEWS = { moon: ['The moon pulls less', 'Jump by night to cross the wide gaps'], thorn: ['Thorns open in their own half of the day', 'Gold tips by day, silver by night. Jump them, or dash to close them'], spring: ['Run onto the spring', 'Dash and you will fly straight over it'], crumble: ['This chalk will not hold', 'Jump before it goes'], swing: ['Ledges on the swing', 'Aim for where it will be'], pendulum: ['Pendulums break porcelain', 'Even when you dash'] };
function hint(a, b, way) { const k = a + b; if (k === hintNow) return; hintNow = k; const e = $('hint'); if (!a) { e.style.opacity = 0; return; } e.textContent = a; if (way) { const q = document.createElement('i'); q.className = 'way ' + way; e.prepend(q); } if (b) { const s = document.createElement('small'); s.textContent = b; e.append(s); } e.style.opacity = 1; }
function hints() {
  const x = D.s.x, near = (m, a = 620, b = 620) => m && x > m[1] - a && x < m[1] + b, M = k => D.c.marks.find(m => m[0] === k);
  const N = NEWS[(D.c.marks.find(m => NEWS[m[0]] && (run.seen[m[0]] || 0) < 2 && m[1] - x < speed(x) * 1.5 && m[1] - x > -speed(x) * .7) || [])[0]]; if (N) return hint(N[0], N[1]);
  if (D.day > 0) return x < run.from * HOUR + 900 ? hint('Same course, one more try', `Reach where you fell and your points ${D.day === 2 && run.falls.length > 1 ? 'go up each time' : 'double'}`) : hint('');
  if (run.games > 1 || run.from) return hint('');
  if (x < 1050) return touch ? hint('Swipe up to jump', '', 'up') : hint('Space to jump', 'Hold it to go higher');
  if (near(M('up'), 700, 200)) return touch ? hint('Swipe up again in mid-air', '', 'up') : hint('Jump again in mid-air');
  if (near(M('glass'), 600, 900)) return hint(touch ? 'Swipe right to dash' : 'X to dash', 'Dash through the hourglass', touch && 'right');
  if (near(M('swap'), 500, 2100)) return hint('Each dash flips day and night', 'Gold is solid by day, silver by night');
  hint('');
}

/* ---------- effects ---------- */
const R = (a, b) => a + Math.random() * (b - a);
const spark = (n, f) => { for (let i = 0; i < n && P.length < 420; i++) P.push(f(i)); };
const bump = v => { if (!calm) shake = Math.max(shake, v); }, buzz = v => { try { navigator.vibrate && navigator.vibrate(v); } catch (e) {} };
const pop = (x, y, t, big) => pops.push({ x, y, t, l: 0, big });
function seeds(x, y, n, k) { spark(n, () => ({ k: 's', x: x + R(-10, 10), y: y + R(-10, 10), vx: R(-90, 330), vy: R(-220, 60), g: -30, dr: 1.6, l: 0, L: R(.7, 1.6), r: R(5, 8), a: R(0, 6), w: R(-3, 3), c: k ? '#eafff8' : '#ffffff' })); }
function glassBurst(x, y, v, n) {
  const c = n ? ['#e6fffa', '#8ff0e0', '#5fcfd0'] : ['#fff6e6', '#ffd9b0', '#ffbe3a'];
  spark(26, i => ({ k: 'p', x: x + R(-24, 24), y: y - R(6, 116), vx: v * R(.5, 1.5), vy: R(-620, 200), g: 1700, dr: .4, l: 0, L: R(.5, 1), r: R(5, 15), a: R(0, 6), w: R(-14, 14), c: c[i % 3] }));
  spark(34, () => ({ k: 'd', x: x + R(-14, 14), y: y - R(20, 100), vx: v * R(.3, 1.3), vy: R(-420, 120), g: 1100, dr: .8, l: 0, L: R(.4, .9), r: R(2, 4.5), c: n ? '#8ff0e0' : '#ffbe3a' }));
}
function shatter(x, y, v) {
  spark(30, i => ({ k: 'p', x: x + R(-55, 60), y: y - R(8, 100), vx: v * R(-.1, .8), vy: R(-820, 60), g: 1900, dr: .2, l: 0, L: R(1.1, 1.9), r: R(8, 21), a: R(0, 6), w: R(-11, 11), c: ['#fffaf0', '#f6dfcb', '#fffaf0', '#dfe6f5'][i % 4], b: i % 3 === 0 }));
  spark(6, () => ({ k: 'c', x, y: y - 60, vx: v * R(0, .7), vy: R(-900, -200), g: 1900, dr: .1, l: 0, L: 1.9, r: R(8, 15), a: 0, w: R(-12, 12), c: '#e9a920' }));
  spark(24, () => ({ k: 'd', x, y: y - 50, vx: R(-300, 600), vy: R(-500, 200), g: 700, dr: 1, l: 0, L: R(.4, 1), r: R(2, 5), c: '#ffcb4d' }));
}

const hourCall = h => { Sound.chime(h); const e = $('hour'); e.textContent = `${NUM[h % 12]} o’clock`; e.classList.remove('ring'); void e.offsetWidth; e.classList.add('ring'); };

/* ---------- one tick of play ---------- */
function tick() {
  const { s, c } = D; D.px = s.x; D.py = s.y; const wasGr = s.gr; if (s.gr) D.ex = s.x;
  let h = inp.held || inp.full, j = inp.j, d = inp.d; const back = j ? Math.min(.06, inp.back || 0) : 0; inp.j = inp.d = false; inp.back = 0;
  if (D.demo && D.script) { const q = D.script[Math.floor(s.n / 10)], i = s.n % 10; if (q === undefined) return demo(); h = q === '1' || q === '2'; j = !i && q === '2'; d = !i && q === '3'; }
  else if (D.demo || D.auto) { if (!bot || bot.k >= Math.min(9, bot.path.length)) { const p = Core.plan(s, c, bot ? bot.h : 0, 2.2, 10, 20000); if (!p.path && D.demo) return demo(); bot = {  path: p.path || [0], k: 0, i: 0, h: bot ? bot.h : 0 }; }
    const a = bot.path[bot.k]; h = a === 1 || a === 2; j = !bot.i && a === 2; d = !bot.i && a === 3; bot.h = h ? 1 : 0; if (++bot.i >= 10) { bot.i = 0; bot.k++; } }
  c.to(s.x + 3600); if (back && !s.gr && s.coy <= 0 && s.coy + back > 0) s.coy = TICK * 1.5; const ev = Core.step(s, c, h, j, d), v = speed(s.x), n = s.night;
  if (back && ev & (EV.JUMP | EV.AIRJUMP)) { // a swipe is only known a moment after it began: put the jump where it would have been, and let the picture catch up smoothly
    const q = K.gHold * (n ? K.moon : 1), up = -s.vy * back - q * back * back / 2; s.y -= up; D.py -= up; s.vy += q * back; D.lift += up; }
  if (s.vy >= 0 || s.dash > 0) inp.full = false;
  if (!D.demo) D.score += (s.x - D.px) / 10 * D.mult;
  if (s.n % 4 === 0) D.rec.push(s.x, s.y, s.vy, s.gr ? 1 : 0, s.dash > 0 ? 1 : 0);
  if (ev & (EV.JUMP | EV.AIRJUMP)) { const air = ev & EV.AIRJUMP; if (!D.demo) Sound.jump(air); spark(air ? 12 : 7, i => ({ k: 'd', x: s.x + R(-34, 20), y: s.y + R(-6, 2), vx: v * R(.1, .5), vy: air ? R(40, 260) : R(-160, -20), g: 300, dr: 3, l: 0, L: R(.25, .5), r: R(3, 7), c: air ? PAL[n].trail[i % 2] : n ? '#cfeee4' : '#fff0da' })); }
  if (ev & EV.SPRING) { D.sprung.set(s.spring.id, T); bump(4); if (!D.demo) { Sound.spring(); buzz(20); } spark(12, () => ({ k: 'd', x: s.x + R(-30, 30), y: s.y - 10, vx: v * R(.2, .8), vy: R(-500, -120), g: 900, dr: 1.4, l: 0, L: R(.3, .7), r: R(3, 6), c: '#ffcb4d' })); }
  if (s.cr >= 0 && s.ct <= 0 && !D.gone.has(s.cr)) { const p = c.P.find(p => p.id === s.cr); D.gone.set(s.cr, T); if (!D.demo) Sound.crack(); spark(16, () => ({ k: 'p', x: p.x + R(0, p.w), y: ledgeY(p, s.x) + R(2, 26), vx: R(-60, 160), vy: R(-160, 120), g: 1500, dr: .3, l: 0, L: R(.5, 1), r: R(5, 12), a: R(0, 6), w: R(-9, 9), c: n ? '#c4e6dc' : '#fff0da' })); }
  if (!D.demo && D.hi < c.hours.length && s.x > c.hours[D.hi].x) { const h = c.hours[D.hi++].h; hourCall(h); }
  if (ev & EV.LAND) D.lift += Math.max(0, s.pop || 0);
  if (ev & EV.LAND) { const f = s.fall || 0; if (!D.demo) Sound.land(f); if (f > 700) bump(3); spark(clamp(f / 110, 2, 11), () => ({ k: 'd', x: s.x + R(-40, 30), y: s.y - 2, vx: v * R(-.1, .7), vy: R(-170, -10), g: 420, dr: 3, l: 0, L: R(.25, .5), r: R(3, 8), c: n ? '#cfeee4' : '#fff0da' })); }
  if (ev & EV.DASH) { Sound.st.night = n; if (!D.demo) { Sound.dash(n); buzz(12); } wave = { t: 0, from: n ? 0 : 1, to: n }; bump(4); }
  if (ev & EV.SMASH) for (const q of c.G) if (q.x === s.hx && !D.hit.has(q.id)) {
    D.hit.add(q.id); D.streak++; const pts = 100 * Math.min(10, D.streak) * D.mult; glassBurst(q.x, q.y, v, n); bump(9); hold = calm ? 0 : .8; if (!D.demo) { D.score += pts; pop(q.x + 60, q.y - 120, '+' + fmt(pts)); Sound.smash(D.streak); buzz(25); }
  }
  for (; D.gi < c.G.length && c.G[D.gi].x < s.x - 120; D.gi++) if (!D.hit.has(c.G[D.gi].id)) D.streak = 0;
  while (D.fi < c.F.length && c.F[D.fi].x < s.x - 700) D.fi++;
  for (let i = D.fi; i < c.F.length; i++) { const f = c.F[i]; if (f.x > s.x + 400) { if (f.x > s.x + 1600) break; continue; } if (D.got.has(f.id)) continue; const dx = f.x - s.x - 14, dy = f.y - s.y + 48; if (dx * dx + dy * dy < 5000) { D.got.add(f.id); D.chain++; D.chainT = 3; if (!D.demo) { D.score += (10 + 2 * Math.min(20, D.chain)) * D.mult; Sound.pick(D.chain); } seeds(f.x, f.y, 8, n); } }
  if (D.chain && (D.chainT -= TICK) <= 0) D.chain = 0;
  if (!D.demo) for (const f of run.falls) if (f.day < D.day && f.on !== D.day && Math.abs(f.x - s.x) < 60 && Math.abs(f.y - s.y + 50) < 150) {
    f.on = D.day; D.mult++; D.mended++; D.score += 500; pop(s.x + 60, s.y - 170, 'Mended ×' + D.mult, 1); Sound.mend(); hold = calm ? 0 : 1; buzz([15, 30, 30]); spark(46, i => ({ k: i % 3 ? 'd' : 's', x: f.x + R(-30, 30), y: f.y + R(-30, 30), vx: v * R(.4, 1.3), vy: R(-460, 200), g: 260, dr: 1.4, l: 0, L: R(.6, 1.4), r: R(3, 7), a: 0, w: 2, c: i % 2 ? '#ffcb4d' : '#fff6df' }));
  }
  if (s.dash > 0 || s.grace > 0) D.hist.push({ x: s.x - 34, y: s.y - 50, n, t: T });
  Sound.st.level = D.demo ? 0 : s.t < 3 ? 1 : s.t < 14 && D.chain < 8 ? 2 : 3;
  if (s.dead) { if (D.demo) demo(); else die(ev); }
}
function die(ev) {
  const { s } = D, fell = ev & EV.FALL; shatter(s.x, fell ? Math.min(s.y, cy + (H - base) / S - 10) : s.y, speed(s.x)); Sound.die(); Sound.muffle(true); bump(20); buzz(80); hold = 0; slow = calm ? 1 : .35;
  for (const m of D.c.marks) if (NEWS[m[0]] && m[1] < s.x) run.seen[m[0]] = (run.seen[m[0]] || 0) + 1; store.set('seen', run.seen); if (!run.from && s.x > store.get('late', 0)) store.set('late', s.x); run.times.push(clock(s.x)); $('hour').classList.remove('ring');
  run.falls.push({ day: D.day, on: -1, x: fell ? D.ex + 130 : s.x - 90, y: (fell ? s.lg - 95 : Math.min(s.y, s.lg) - 60) }); run.recs.push(D.rec); run.scores.push(D.score); deadT = 0; hint(''); D.dead = 1; show('dead');
}
const WHY = { fall: 'fell', wall: 'hit the chalk', glass: 'hit an hourglass', thorn: 'caught by thorns', pendulum: 'struck by a pendulum' };
function afterDeath() {
  if (D.day < 2) { $('bpts').textContent = `${DAYS[D.day]}: ${fmt(D.score)}, ${WHY[D.s.why]} at ${clock(D.s.x)}`; $('bday').textContent = DAYS[D.day + 1]; $('btext').textContent = (D.day ? 'Mended with more gold. ' : 'Mended with gold. ') + (touch ? 'Tap' : 'Press Space') + ' to run the same course again.'; show('between'); return; }
  const tot = run.scores.reduce((a, b) => a + b, 0), key = isDaily ? 'daily-' + seed : 'best', was = store.get(key, 0), all = store.get('best', 0); if (!run.from) { if (tot > was) store.set(key, Math.round(tot)); if (tot > all) store.set('best', Math.round(tot)); store.set('plays', run.games + 1); }
  const mx = Math.max(...run.scores, 1); $('enote').textContent = run.from ? `Practice from ${NUM[run.from % 12].toLowerCase()} o’clock` : isDaily ? 'Today’s course' : 'Course ' + seed; $('again').textContent = run.from ? 'Another go' : 'New course'; $('etotal').textContent = fmt(tot); $('bars').replaceChildren(...run.scores.map((v, i) => { const r = document.createElement('div'), a = document.createElement('span'), b = document.createElement('i'), c = document.createElement('span'); a.textContent = `${DAYS[i]}, ${run.times[i]}`; b.style.width = v / mx * 100 + '%'; c.textContent = fmt(v); r.append(a, b, c); return r; }));
  $('ebest').textContent = run.from ? 'Practice runs do not count towards your best' : tot > was && was ? `A new best, up from ${fmt(was)}` : was > tot ? `Best ${fmt(was)}` : ''; show('end');
}
const next = () => { newDay(D.day + 1); show('run'); Sound.muffle(false); };

/* ---------- drawing ---------- */
const X = x => (x - camX) * S, Y = y => (y - cy) * S + base; let camX = 0, nowX = 0; const cam = { y: 0, vy: 0, z: 1, vz: 0, lead: 0, vl: 0 };
const ease = (o, p, v, to, w, dt) => { const n = Math.max(1, Math.ceil(dt * 240)), e = dt / n; for (let i = 0; i < n; i++) { o[v] += (w * w * (to - o[p]) - 2 * w * o[v]) * e; o[p] += o[v] * e; } return o[p]; };
function platform(p, n) {
  const a = p.a && p.a.w === p.w ? p.a : art(p), pal = PAL[n], ly = ledgeY(p, nowX); g.save();
  if (p.A) { // the track it swings along
    const x = X(p.x + p.w / 2); g.strokeStyle = pal.ink; g.globalAlpha = .5; g.lineWidth = 3 * S; g.setLineDash([2 * S, 9 * S]); g.lineCap = 'round'; for (const o of [-.32, .32]) { g.beginPath(); g.moveTo(x + o * p.w * S, Y(p.y - p.A)); g.lineTo(x + o * p.w * S, Y(p.y + p.A + 14)); g.stroke(); } g.setLineDash([]); g.globalAlpha = 1;
  }
  g.translate(X(p.x), Y(ly)); g.scale(S, S);
  if (p.k === 'c') { const s = D.s, b = D.gone.get(p.id); if (b !== undefined) { const q = T - b; if (q > .9) { g.restore(); return; } g.translate(0, 1300 * q * q); g.rotate((p.s % 2 ? .3 : -.3) * q); g.globalAlpha = 1 - q / .9; } else if (s.cr === p.id && D.s.gr) g.translate(R(-1.6, 1.6), R(-1.2, 1.2)); }
  if (p.k === 'c' && p.t === 's') {
    g.lineJoin = 'round'; g.strokeStyle = pal.ink; g.lineWidth = 5; g.stroke(a.body); g.fillStyle = pal.chalk[0]; g.fill(a.body); g.strokeStyle = n ? '#3a7f86' : '#b0705a'; g.lineWidth = 2.4; g.stroke(a.cracks); g.strokeStyle = pal.edge; g.lineWidth = 3; g.beginPath(); g.moveTo(4, 1.5); g.lineTo(p.w - 4, 1.5); g.stroke();
  } else if (a.slab) {
    g.strokeStyle = pal.ink; g.lineWidth = 9; g.stroke(a.rays); g.lineWidth = 5; g.stroke(a.motif); g.beginPath(); g.roundRect(0, 0, p.w, 27, 8); g.lineWidth = 6; g.stroke(); g.strokeStyle = n ? '#b98f3e' : '#c9822a'; g.lineWidth = 5; g.stroke(a.rays); g.fillStyle = n ? '#c79f4d' : '#dc9a3a'; g.fill(a.motif); g.beginPath(); g.roundRect(0, 0, p.w, 27, 8); g.fillStyle = n ? '#a9823a' : '#b9742a'; g.fill(); g.beginPath(); g.roundRect(3, 1, p.w - 6, 12, 5); g.fillStyle = n ? '#f0dba0' : '#ffd98c'; g.fill();
  } else if (p.t === 's') {
    g.lineJoin = 'round'; g.strokeStyle = pal.ink; g.lineWidth = 5; g.stroke(a.body); g.fillStyle = GR[n].chalk; g.fill(a.body); g.save(); g.clip(a.body); g.strokeStyle = pal.strata; g.lineWidth = 5; g.stroke(a.strata); g.restore();
    g.strokeStyle = pal.grass[1]; g.lineWidth = 3; g.lineCap = 'round'; g.stroke(a.tufts); g.strokeStyle = pal.ink; g.lineWidth = 4; g.stroke(a.grass); g.fillStyle = GR[n].grass; g.fill(a.grass); g.strokeStyle = pal.tip; g.lineWidth = 3; g.beginPath(); g.moveTo(3, 0); g.lineTo(p.w - 3, 0); g.stroke();
    for (const [x, h, c] of a.fl) { g.strokeStyle = pal.grass[1]; g.lineWidth = 2; g.beginPath(); g.moveTo(x, 0); g.lineTo(x + 1.5, -h); g.stroke(); g.fillStyle = pal.flowers[c]; g.beginPath(); g.arc(x + 1.5, -h, 3.6, 0, TAU); g.fill(); }
  } else {
    const on = lit(p.t, n), sun = p.t === 'd'; g.beginPath(); g.roundRect(0, 0, p.w, 25, 11);
    if (on) {
      const ink = sun ? '#7a2413' : '#08323e'; g.strokeStyle = ink; g.lineWidth = 6; g.stroke(); g.stroke(a.motif); if (sun) { g.lineWidth = 9; g.lineCap = 'round'; g.stroke(a.rays); g.strokeStyle = '#ffc23a'; g.lineWidth = 4.5; g.stroke(a.rays); }
      g.fillStyle = sun ? '#ffd35c' : '#bdeee6'; g.fill(a.motif); g.beginPath(); g.roundRect(0, 0, p.w, 25, 11); g.fillStyle = sun ? '#f7a61f' : '#7fd0d3'; g.fill(); g.beginPath(); g.roundRect(3, 1, p.w - 6, 12, 7); g.fillStyle = sun ? '#ffe28a' : '#effffb'; g.fill(); if (a.cracks) { g.strokeStyle = ink; g.lineWidth = 2.6; g.stroke(a.cracks); }
    } else {
      const c = sun ? '#ffbf6a' : '#0d6272'; g.globalAlpha = .16; g.fillStyle = c; g.fill(); g.fill(a.motif); g.globalAlpha = .9; g.strokeStyle = c; g.lineWidth = 3; g.setLineDash([13, 10]); g.stroke(); g.globalAlpha = .6; g.setLineDash([]); g.lineWidth = 2.2; g.stroke(a.motif);
    }
  }
  g.restore();
}
function thorns(q, n) {
  if (!q.a) { const r = Core.rng(q.s + 9), k = Math.max(5, Math.round(q.w / 13)); q.a = Array.from({ length: k }, (_, i) => [-q.w / 2 + (i + .5) * q.w / k + (r() - .5) * 6, (i % 2 ? 26 : 40) + r() * 12, (r() - .5) * 16 + (i / (k - 1) - .5) * 16]); }
  const open = lit(q.t, n), sun = q.t === 'd', ink = open ? (sun ? '#5a0f1f' : '#04222c') : PAL[n].ink; g.save(); g.translate(X(q.x), Y(q.y)); g.scale(S, S); g.lineJoin = g.lineCap = 'round';
  if (open) { g.beginPath(); for (const [x, h, l] of q.a) { g.moveTo(x - 7, 3); g.lineTo(x + l, -h); g.lineTo(x + 7, 3); } g.strokeStyle = ink; g.lineWidth = 6; g.stroke(); g.fillStyle = sun ? '#e02b3c' : '#7f6be0'; g.fill(); g.beginPath(); for (const [x, h, l] of q.a) { g.moveTo(x + l - (l + 0) * .42 - 3, -h * .58); g.lineTo(x + l, -h); g.lineTo(x + l - l * .42 + 3, -h * .58); g.closePath(); } g.fillStyle = sun ? '#ffd24a' : '#e6fbff'; g.fill(); }
  else { g.beginPath(); for (const [x, h, l] of q.a) { g.moveTo(x, 2); g.quadraticCurveTo(x + l * .5 - 7, -h * .34, x + l * .4, -h * .6); } g.strokeStyle = ink; g.lineWidth = 6.5; g.stroke(); g.strokeStyle = n ? '#3c9c86' : '#6f9438'; g.lineWidth = 3; g.stroke(); for (const [x, h, l] of q.a) { g.beginPath(); g.ellipse(x + l * .4, -h * .66, 4.4, 7.5, l * .03, 0, TAU); g.lineWidth = 4; g.strokeStyle = ink; g.stroke(); g.fillStyle = sun ? '#ffc23a' : '#cfeffa'; g.fill(); } }
  g.restore();
}
function spring(j, n) {
  const t = D.sprung.get(j.id), q = t === undefined ? 0 : T - t, h = t === undefined ? 24 : 24 + 46 * Math.exp(-q * 5) * Math.cos(q * 26), ink = PAL[n].ink; g.save(); g.translate(X(j.x), Y(j.y)); g.scale(S, S); g.lineCap = g.lineJoin = 'round';
  for (const p of [0, 1]) { g.strokeStyle = p ? '#e9b13c' : ink; g.lineWidth = p ? 4.5 : 9; g.beginPath(); for (let i = 0; i <= 8; i++) g.lineTo(i % 2 ? 17 : -17, -3 - h * i / 8); g.stroke(); }
  g.fillStyle = ink; g.beginPath(); g.roundRect(-31, -h - 13, 62, 13, 6); g.fill(); g.fillStyle = '#c2182f'; g.beginPath(); g.roundRect(-28, -h - 10.500, 56, 8, 4); g.fill(); g.restore();
}
function pendulum(b, n) {
  const [bx, by, a] = bobAt(b, nowX), ink = PAL[n].ink, ax = X(b.x), ay = Y(b.y), x = X(bx), y = Y(by), r = K.bob * S; g.lineCap = 'round'; g.strokeStyle = ink; g.globalAlpha = .28; g.lineWidth = 2 * S; g.setLineDash([3 * S, 10 * S]); g.beginPath(); g.arc(ax, ay, b.L * S, Math.PI / 2 - b.A, Math.PI / 2 + b.A); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
  for (const p of [0, 1]) { g.strokeStyle = p ? '#d9a640' : ink; g.lineWidth = (p ? 5 : 10) * S; g.beginPath(); g.moveTo(ax, -20); g.lineTo(ax, ay); g.lineTo(x, y); g.stroke(); }
  g.fillStyle = ink; g.beginPath(); g.arc(ax, ay, 13 * S, 0, TAU); g.fill(); g.fillStyle = '#ffd98c'; g.beginPath(); g.arc(ax, ay, 8 * S, 0, TAU); g.fill();
  g.save(); g.translate(x, y); g.rotate(-a); g.scale(S, S); g.fillStyle = ink; g.beginPath(); g.arc(0, 0, K.bob + 4, 0, TAU); g.fill(); g.fillStyle = '#c8872c'; g.beginPath(); g.arc(0, 0, K.bob, 0, TAU); g.fill(); g.fillStyle = '#ffd374'; g.beginPath(); g.arc(-3, -4, K.bob - 8, 0, TAU); g.fill(); g.fillStyle = '#e9a93c'; g.beginPath(); g.arc(0, 0, K.bob - 11, 0, TAU); g.fill(); g.strokeStyle = '#fff6d6'; g.lineWidth = 4; g.beginPath(); g.arc(0, 0, K.bob - 6, 3.5, 4.6); g.stroke(); g.restore();
}
function hourStone(h, n) { // a standing stone with a clock face that shows the hour
  const pal = PAL[n]; g.save(); g.translate(X(h.x), Y(h.y)); g.scale(S, S); g.lineJoin = g.lineCap = 'round'; g.beginPath(); g.moveTo(-46, 4); g.quadraticCurveTo(-52, -110, -34, -158); g.quadraticCurveTo(0, -186, 36, -154); g.quadraticCurveTo(52, -100, 46, 4); g.closePath(); g.strokeStyle = pal.ink; g.lineWidth = 6; g.stroke(); g.fillStyle = GR[n].chalk; g.fill();
  g.fillStyle = n ? '#eafff6' : '#fffaf0'; g.beginPath(); g.arc(0, -116, 32, 0, TAU); g.fill(); g.lineWidth = 4; g.stroke(); g.lineWidth = 2.5; for (let i = 0; i < 12; i++) { const a = i / 12 * TAU; g.beginPath(); g.moveTo(Math.sin(a) * 25, -116 - Math.cos(a) * 25); g.lineTo(Math.sin(a) * 28, -116 - Math.cos(a) * 28); g.stroke(); } g.lineWidth = 5; const a = h.h % 12 / 12 * TAU; g.beginPath(); g.moveTo(0, -116); g.lineTo(Math.sin(a) * 14, -116 - Math.cos(a) * 14); g.stroke(); g.lineWidth = 3.5; g.beginPath(); g.moveTo(0, -116); g.lineTo(0, -139); g.stroke(); g.restore();
}
const span = (L, i, x0, x1, f, pad = 0) => { for (; i < L.length && L[i].x < x1 + pad; i++) if (L[i].x > x0 - pad) f(L[i]); };
function ahead() { const { c, s } = D; for (let i = s.pi; i < c.P.length - 1; i++) if (!c.P[i].a) { art(c.P[i]); return; } }
function layer(n) {
  const { c, s } = D, x0 = camX - 60, x1 = camX + W / S + 60;
  for (let i = Math.max(0, s.pi - 4); i < c.P.length; i++) { const p = c.P[i]; if (p.x > x1) break; if (p.x + p.w > x0) platform(p, n); }
  span(c.hours, 0, x0, x1, h => hourStone(h, n), 60); span(c.N, Math.max(0, s.ti - 3), x0, x1, q => thorns(q, n), 90); span(c.J, Math.max(0, s.ji - 2), x0, x1, j => spring(j, n), 40);
  const q = SP.glass[n]; for (let i = Math.max(0, s.gi - 3); i < c.G.length && c.G[i].x < x1; i++) { const f = c.G[i]; if (f.x > x0 && !D.hit.has(f.id)) { g.drawImage(q.c, X(f.x - 48), Y(f.y - 132), q.w * S, q.h * S); } }
  const d = SP.dan[n], b = 1 + .1 * Sound.beat(); for (let i = D.fi; i < c.F.length; i++) { const f = c.F[i]; if (f.x > x1 + 500) break; if (f.x < x0 || f.x > x1 || D.got.has(f.id)) continue; const k = 64 * S * b, y = f.y + Math.sin(T * 2.2 + f.id * .7) * 4; g.drawImage(d.c, X(f.x) - k / 2, Y(y) - k / 2, k, k); }
  span(c.B, Math.max(0, s.bi - 1), x0, x1, b => pendulum(b, n), 460);
}
function drawHare(ctx, h, x, y, o) { ctx.save(); ctx.translate(x, y); ctx.scale(S, S); Hare.draw(ctx, h, o); ctx.restore(); }
function echoes(n, dt) {
  if (D.demo) return; const i = D.s.n / 4;
  run.recs.forEach((r, k) => {
    if (k >= D.day) return; const N = r.length / 5, a = Math.floor(i); if (a >= N - 1) { if (!D.burst[k] && N > 2) { D.burst[k] = 1; const x = r[(N - 1) * 5]; if (Math.abs(x - D.s.x) < 1500) spark(18, () => ({ k: 'd', x: x + R(-40, 40), y: r[(N - 1) * 5 + 1] - R(10, 90), vx: R(-100, 400), vy: R(-300, 100), g: 500, dr: 1, l: 0, L: R(.4, .9), r: R(3, 7), c: '#ffe6a6' })); } return; }
    const f = i - a, j = a * 5, x = mix(r[j], r[j + 5], f), y = mix(r[j + 1], r[j + 6], f); if (x < camX - 150 || x > camX + W / S + 150) return;
    Hare.pose(ghosts[k], { x, y, vy: mix(r[j + 2], r[j + 7], f), v: speed(x), gr: !!r[j + 3], dash: !!r[j + 4], night: n }, dt); const z = S * dpr, w = Math.ceil(330 * z), hh = Math.ceil(230 * z); if (ghostCv.width < w) { ghostCv.width = w; ghostCv.height = hh; } gx.setTransform(1, 0, 0, 1, 0, 0); gx.clearRect(0, 0, ghostCv.width, ghostCv.height); gx.setTransform(z, 0, 0, z, 190 * z, 190 * z); Hare.draw(gx, ghosts[k], { flat: n ? '#ffe2a0' : '#fff3d6' });
    g.globalAlpha = .5; g.drawImage(ghostCv, 0, 0, w, hh, X(x) - 190 * S, Y(y) - 190 * S, w / dpr, hh / dpr); g.globalAlpha = 1;
  });
}
function fallen(n) {
  if (D.demo) return; for (const f of run.falls) {
    if (f.day >= D.day || f.on === D.day) continue; const x = X(f.x), y = Y(f.y); if (x < -120 || x > W + 120) continue; const q = 190 * S * (1 + .06 * Math.sin(T * 4)); g.drawImage(SP.glow[0].c, x - q / 2, y - q / 2, q, q);
    for (let i = 0; i < 7; i++) { const a = T * 1.6 + i * TAU / 7, r = (30 + 5 * Math.sin(T * 3 + i)) * S; g.save(); g.translate(x + Math.cos(a) * r, y + Math.sin(a) * r * .8); g.rotate(a * 1.7 + i); g.scale(S, S); g.beginPath(); g.moveTo(-10, -7); g.lineTo(9, -9 + i % 3 * 3); g.lineTo(5, 9); g.lineTo(-7, 6); g.closePath(); g.fillStyle = '#fffaf0'; g.strokeStyle = '#e9a920'; g.lineWidth = 3; g.fill(); g.stroke(); g.restore(); }
    g.font = `700 ${Math.max(17, 25 * S)}px "Grenze Gotisch",Grenze,serif`; g.textAlign = 'center'; g.lineJoin = 'round'; g.lineWidth = 5; g.strokeStyle = PAL[n].ink; g.fillStyle = '#ffe08a'; const t = f.day ? 'You, tomorrow' : 'You, today'; g.strokeText(t, x, y - 62 * S); g.fillText(t, x, y - 62 * S);
  }
}
function trail() {
  const h = D.hist; while (h.length && T - h[0].t > .55) h.shift(); if (h.length < 3) return; let a = 0;
  for (let e = 1; e <= h.length; e++) if (e === h.length || h[e].x - h[e - 1].x > 60) { if (e - a > 2) streak(h.slice(a, e)); a = e; }
}
function streak(h) {
  const z = h[h.length - 1], x0 = X(h[0].x), x1 = X(z.x), step = Math.max(1, Math.floor(h.length / 22)), P = h.filter((_, i) => i % step === 0 || i === h.length - 1), last = clamp(1 - (T - z.t) / .55, 0, 1);
  for (let j = 0; j < 4; j++) {
    const o = (j - 1.5) * 12.5, c = PAL[z.n].trail[j], q = g.createLinearGradient(x0, 0, x1 + 1, 0); q.addColorStop(0, c + '00'); q.addColorStop(.55, c + 'b0'); q.addColorStop(1, c); g.fillStyle = q; g.globalAlpha = last * last * (3 - 2 * last); g.beginPath();
    const n = P.length - 1, at = (p, s, i) => { const k = clamp(1 - (T - p.t) / .55, 0, 1), w = 7 * k * Math.sqrt(Math.min(1, (n - i) / 3)), y = p.y + o * (.75 + .25 * k) + Math.sin(p.x * .011 + j * 1.4 - T * 6) * 7 * (1 - k); return [X(p.x), Y(y) + s * w * S]; };
    P.forEach((p, i) => { const [x, y] = at(p, -1, i); i ? g.lineTo(x, y) : g.moveTo(x, y); }); for (let i = P.length - 1; i >= 0; i--) { const [x, y] = at(P[i], 1, i); g.lineTo(x, y); } g.closePath(); g.fill();
  } g.globalAlpha = 1;
}
function particles(dt) {
  for (let i = P.length - 1; i >= 0; i--) { const p = P[i]; p.l += dt; if (p.l > p.L) { P[i] = P[P.length - 1]; P.pop(); continue; } const e = Math.exp(-p.dr * dt); p.vx *= e; p.vy = p.vy * e + p.g * dt; p.x += p.vx * dt; p.y += p.vy * dt; p.a = (p.a || 0) + (p.w || 0) * dt;
    const k = 1 - p.l / p.L, x = X(p.x), y = Y(p.y); if (x < -40 || x > W + 40) continue; g.fillStyle = g.strokeStyle = p.c;
    if (p.k === 'd') { g.globalAlpha = Math.min(1, k * 1.8); g.beginPath(); g.arc(x, y, p.r * S * (.4 + .6 * k), 0, TAU); g.fill(); }
    else { g.save(); g.translate(x, y); g.rotate(p.a); g.scale(S, S); g.globalAlpha = Math.min(1, k * 3);
      if (p.k === 's') { g.lineWidth = 1.6; g.beginPath(); g.moveTo(0, p.r); g.lineTo(0, -p.r * .4); for (const d of [-1, -.4, .4, 1]) { g.moveTo(0, -p.r * .4); g.lineTo(d * p.r * .8, -p.r * 1.2); } g.stroke(); }
      else if (p.k === 'p') { const r = p.r; g.beginPath(); g.moveTo(-r, -r * .5); g.lineTo(r * .3, -r * .8); g.lineTo(r, r * .2); g.lineTo(-r * .2, r * .8); g.closePath(); g.fill(); if (p.b) { g.strokeStyle = '#2f55b8'; g.lineWidth = 2.5; g.beginPath(); g.arc(0, 0, r * .35, 0, 4); g.stroke(); } }
      else { g.lineWidth = 4; g.beginPath(); g.arc(0, 0, p.r * .62, 0, TAU); for (let t = 0; t < 8; t++) { const a = t / 8 * TAU; g.moveTo(Math.cos(a) * p.r * .7, Math.sin(a) * p.r * .7); g.lineTo(Math.cos(a) * p.r, Math.sin(a) * p.r); } g.stroke(); } g.restore(); }
  } g.globalAlpha = 1;
  g.textAlign = 'center'; g.lineJoin = 'round'; for (let i = pops.length - 1; i >= 0; i--) { const p = pops[i]; p.l += dt; if (p.l > 1.1) { pops.splice(i, 1); continue; } const k = p.l / 1.1; p.x += speed(D.s.x) * dt * .82; g.globalAlpha = Math.min(1, (1 - k) * 3); g.font = `800 ${(p.big ? 58 : 38) * Math.max(S, .55) * (1 + .5 * Math.exp(-p.l * 14))}px "Grenze Gotisch",Grenze,serif`; g.lineWidth = 6; g.strokeStyle = '#4a0f20'; g.fillStyle = p.big ? '#ffcb4d' : '#fff8ea'; const m = g.measureText(p.t).width / 2 + 12, px = clamp(X(p.x), m, W - m); g.strokeText(p.t, px, Y(p.y - 50 * k)); g.fillText(p.t, px, Y(p.y - 50 * k)); } g.globalAlpha = 1;
}
function draw(dt, k) {
  const { s } = D, x = nowX = mix(D.px, s.x, k), y = mix(D.py, s.y, k), v = speed(s.x); D.lift *= Math.exp(-dt * 20); const vyNow = y + D.lift;
  zoom = ease(cam, 'z', 'vz', 1 - .24 * (v - K.v0) / K.vGain - .2 * clamp((s.lg - y - 210) / 420, 0, 1), 5.5, dt); S = S0 * zoom;
  if (cam.reset) { cam.reset = 0; cam.y = cy = clamp(s.lg, -640, 420); cam.vy = cam.lead = cam.vl = 0; } cy = ease(cam, 'y', 'vy', clamp(mix(s.lg, y, y < s.lg - 260 ? .62 : .3), -640, 420), 6.2, dt);
  const lead = ease(cam, 'lead', 'vl', s.dash > 0 && !calm ? W * (tall ? .07 : .055) : 0, s.dash > 0 ? 13 : 5.5, dt); camX = x - ((D.demo && !tall ? W * .4 : ox) + lead) / S; shake *= Math.exp(-dt * 9); const sx = R(-1, 1) * shake * S0, sy = R(-1, 1) * shake * S0;
  const n = s.night, big = Math.hypot(W, H) * 1.05; let w = 1e5, n0 = n, rad = 0; if (wave) { wave.t += dt / (calm ? .3 : .5); if (wave.t >= 1) wave = null; else { rad = big * Math.pow(wave.t, 1.35); w = rad / S0; n0 = wave.from; if (calm) { n0 = mix(wave.from, wave.to, wave.t); w = -100; } } }
  const hx = X(x), hy = Y(vyNow - 48); Sky.draw({ cx: hx + sx, cy: hy + sy, t: T, x: camX, y: -cy, n0, n1: n, w: wave ? w : 1e5, beat: Sound.beat(), s: S0, hz });
  g.setTransform(dpr, 0, 0, dpr, 0, 0); if (Sky.ok) g.clearRect(0, 0, W, H); else { const q = g.createLinearGradient(0, 0, 0, H); (n ? ['#03212b', '#1c6f74', '#0a3540'] : ['#cc3d38', '#ffd9a0', '#7a2f3c']).forEach((c, i) => q.addColorStop(i / 2, c)); g.fillStyle = q; g.fillRect(0, 0, W, H); }
  g.translate(sx, sy);
  if (wave && !calm) { g.save(); g.beginPath(); g.rect(-50, -50, W + 100, H + 100); g.arc(hx, hy, rad, 0, TAU, true); g.clip(); layer(wave.from); g.restore(); g.save(); g.beginPath(); g.arc(hx, hy, rad, 0, TAU); g.clip(); layer(n); g.restore(); g.strokeStyle = n ? '#d8fff2' : '#fff3c4'; g.lineWidth = 5 * (1 - wave.t) + 1; g.globalAlpha = 1 - wave.t; g.beginPath(); g.arc(hx, hy, rad, 0, TAU); g.stroke(); g.globalAlpha = 1; } else layer(n);
  ahead(); fallen(n); echoes(n, dt); trail();
  if (!D.dead) {
    Hare.pose(hare, { x, y: vyNow, vy: s.vy, v, gr: s.gr, dash: s.dash > 0, night: n }, dt); let q = null; for (let i = s.pi; i < D.c.P.length && D.c.P[i].x < x + 30; i++) { const p = D.c.P[i], u = ledgeY(p, x); if (p.x + p.w > x - 20 && Core.solid(p, s) && u > y - 6 && (q === null || u < q)) q = u; }
    if (q !== null) { const k = clamp(1 - (q - y) / 420, 0, 1); g.fillStyle = PAL[n].ink; g.globalAlpha = .26 * k * k; g.beginPath(); g.ellipse(hx + 4 * S, Y(q) + 3 * S, (40 + 30 * k) * S, 6 * S * k, 0, 0, TAU); g.fill(); g.globalAlpha = 1; }
    drawHare(g, hare, hx, Y(vyNow), { seams: D.demo ? 1 : D.day, ready: s.gr || s.ad > 0 });
  }
  particles(dt);
  if (mode === 'run') { put('day', `${DAYS[D.day]}, ${clock(s.x)}`); put('score', fmt(D.score)); put('mult', D.mult > 1 ? '×' + D.mult : ''); const c = $('chain'); c.style.opacity = D.chain > 2 ? 1 : 0; if (D.chain > 2) { const q = D.chain + ' in a row'; if (hud.last.q !== q) { hud.last.q = q; c.firstElementChild.textContent = q; } c.querySelector('b').style.transform = `scaleX(${clamp(D.chainT / 3, 0, 1)})`; } hints(); }
}

/* ---------- the clock ---------- */
let slowFrames = 0, beatT = 1 / 60, owed = 0;
function frame(now) {
  requestAnimationFrame(frame); let real = Math.min(.05, (now - last) / 1000 || .016); last = now;
  // browsers round their timestamps, which would show as a shiver: while frames come at a steady rate, use that rate, and pay back any difference slowly
  if (Math.abs(real - beatT) < .0035) { owed += real - beatT; const back = owed * .06; owed -= back; beatT += (real - beatT) * .03; real = beatT + back; } else { beatT += (clamp(real, .004, .034) - beatT) * .12; owed = 0; } if (mode === 'pause' || document.hidden) return;
  if (real > .024) { if (++slowFrames > 50) { slowFrames = 0; if (qs > .5) { qs *= .72; size(); } else if (q2 > 1) { q2 = Math.max(1, q2 - .4); size(); } } } else slowFrames = Math.max(0, slowFrames - 1);
  let dt = real; if (hold > .001) { dt *= 1 - .72 * hold; hold *= Math.exp(-real * 13); } if (mode === 'dead') { slow = Math.min(1, slow + real * .5); dt *= slow; deadT += real; if (deadT > 1.15) afterDeath(); }
  T += dt; if (mode === 'run' || D.demo) { acc += dt; while (acc >= TICK && !D.dead) { acc -= TICK; tick(); } } else acc = 0;
  draw(dt, clamp(acc / TICK, 0, 1));
}

/* ---------- controls ---------- */
let gate = 0; const setMode = show; show = m => { setMode(m); gate = performance.now(); };
const jump = () => { if (mode === 'run') { inp.j = true; inp.held = true; } else if (mode === 'between' && performance.now() - gate > 350) next(); }, dash = () => { if (mode === 'run') inp.d = true; else jump(); };
// Fingers: swipe up for a jump of full height, swipe right for a dash (touch.js). Mouse: left button to jump, right button to dash.
const fingers = Touch({ jump: age => { if (mode === 'run') { inp.j = inp.full = true; inp.back = age / 1000; } }, dash: () => { if (mode === 'run') inp.d = true; } });
cv.addEventListener('pointerdown', e => { e.preventDefault(); Sound.boot(); if (e.pointerType !== 'mouse') fingers.down(e.pointerId, e.clientX, e.clientY, e.timeStamp); else if (e.button === 2) dash(); else { inp.id = e.pointerId; jump(); } });
cv.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') return; const l = e.getCoalescedEvents ? e.getCoalescedEvents() : []; for (const m of l.length ? l : [e]) fingers.move(e.pointerId, m.clientX, m.clientY, m.timeStamp); });
cv.addEventListener('touchstart', e => { if (e.cancelable) e.preventDefault(); }, { passive: false }); // or a swipe from the edge of the screen would leave the page
$('between').addEventListener('pointerdown', () => { Sound.boot(); jump(); }); $('between').addEventListener('touchstart', e => { if (e.cancelable) e.preventDefault(); }, { passive: false }); $('between').style.pointerEvents = 'auto';
for (const t of ['pointerup', 'pointercancel']) addEventListener(t, e => { fingers.up(e.pointerId); if (e.pointerId === inp.id) { inp.held = false; inp.id = null; } });
addEventListener('contextmenu', e => e.preventDefault()); document.addEventListener('gesturestart', e => e.preventDefault()); document.addEventListener('touchmove', e => e.preventDefault(), { passive: false });
const JK = ['Space', 'ArrowUp', 'KeyW', 'KeyZ'], DK = ['KeyX', 'ShiftLeft', 'ShiftRight', 'ArrowRight', 'KeyD'];
addEventListener('keydown', e => { if (e.target.closest && e.target.closest('button') && (e.code === 'Space' || e.code === 'Enter') && mode !== 'run') return; const j = JK.includes(e.code), d = DK.includes(e.code); if (j || d) e.preventDefault(); if (e.repeat) return; if (j) { Sound.boot(); if (mode === 'menu') $('play').click(); else jump(); } else if (d) dash(); else if (e.code === 'Escape' && (mode === 'practice' || mode === 'music')) show('menu'); else if (e.code === 'Escape' || e.code === 'KeyP') pause(mode === 'run'); else if (e.code === 'KeyM') mute(); });
addEventListener('keyup', e => { if (JK.includes(e.code)) inp.held = false; });
let padWas = [0, 0]; setInterval(() => { const p = navigator.getGamepads && [...navigator.getGamepads()].find(Boolean); if (!p) return; const a = p.buttons[0]?.pressed, b = p.buttons[2]?.pressed || p.buttons[1]?.pressed || p.buttons[7]?.pressed; if (a && !padWas[0]) { if (mode === 'menu') $('play').click(); else jump(); } if (!a && padWas[0]) inp.held = false; if (b && !padWas[1]) dash(); padWas = [a, b]; }, 8);
function pause(on) { if (on && mode === 'run') { show('pause'); Sound.hold(); } else if (!on && mode === 'pause') { show('run'); Sound.wake(); last = performance.now(); } }
function mute() { Sound.boot(); sound(Sound.toggle()); }
function sound(on) { $('mute2').textContent = on ? 'Sound on' : 'Sound off'; $('waves').style.display = on ? '' : 'none'; $('mute').setAttribute('aria-pressed', !on); }
const click = (id, f) => $(id).addEventListener('click', () => { Sound.boot(); $(id).blur(); f(); });
click('play', () => begin(+$('play').dataset.seed || fresh())); click('daily', () => begin(today(), 1)); click('again', () => begin(fresh(), 0, run.from)); click('same', () => begin(seed, isDaily, run.from)); click('practise', () => show('practice')); click('tunes', () => { show('music'); tunes(); }); for (const b of document.querySelectorAll('.back')) b.addEventListener('click', () => show('menu'));
for (const b of document.querySelectorAll('#practice [data-h]')) b.addEventListener('click', () => { Sound.boot(); b.blur(); begin(fresh(), 0, +b.dataset.h); });
for (const b of document.querySelectorAll('#music [data-t]')) b.addEventListener('click', () => { Sound.boot(); Sound.choose(b.dataset.t); Sound.muffle(false); tunes(); }); click('home', () => show('menu')); click('mute2', () => { mute(); tunes(); }); click('mute', mute); click('pauseBtn', () => pause(true)); click('resume', () => pause(false)); click('quit', () => { Sound.wake(); show('menu'); });
click('own', () => { if (Sound.own()) { Sound.own(null); tunes(); } else $('song').click(); });
$('song').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) { Sound.own(f, () => { Sound.own(null); tunes(); $('own').textContent = 'That file would not play. Try another'; }); Sound.muffle(false); tunes(); } });
function tunes() { for (const b of document.querySelectorAll('#music [data-t]')) b.setAttribute('aria-pressed', !Sound.own() && b.dataset.t === Sound.track); $('own').setAttribute('aria-pressed', Sound.own()); $('own').textContent = Sound.own() ? 'Your own song' : 'Use your own song'; $('tunes').textContent = Sound.on ? 'Music' : 'Music (off)'; }
document.addEventListener('visibilitychange', () => { if (document.hidden) { if (mode === 'run') pause(true); else Sound.hold(); } else if (mode !== 'pause') Sound.wake(); });
addEventListener('pointerdown', () => Sound.boot(), { capture: true }); addEventListener('resize', () => { size(); if (mode === 'menu') menuWords(); }); addEventListener('hashchange', () => { if (mode === 'menu') menuWords(); });

window.hareToday = { get D() { return D; }, get mode() { return mode; }, get T() { return T; }, get run() { return run; }, auto(v) { D.auto = v; bot = null; }, begin, inp, jump, dash, show: m => show(m), next, art };
seed = fresh(); size(); sound(Sound.on); show('menu'); tunes(); requestAnimationFrame(t => { last = t; frame(t); });
}
