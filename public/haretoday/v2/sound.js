/* The soundtrack is four original tracks, each recorded twice: a day arrangement and a night one, kept in step so that a dash can
   cross between them. The sounds of the game take their notes from the chord of the moment. If a recording will not load, a
   simpler tune is played live instead. */
const Sound = (() => {
  let raw = {}, ac, master, lp, fx, on = true, next = 0, i16 = 0, noise, beatAt = 0, el = null, node = null, stems = null, want = 'key', loading = '', t0 = 0, live2 = false;
  try { const w = localStorage.getItem('hare-tune'); if (w && TRACKS[w]) want = w; } catch (e) {}
  try { if (navigator.audioSession) navigator.audioSession.type = 'playback'; } catch (e) {} // sound even with an iPhone's silent switch on
  const st = { night: 0, level: 0 };
  try { on = localStorage.getItem('hare-sound') !== 'off'; } catch (e) {}
  const BPM = 126, S16 = 60 / BPM / 4, hz = m => 440 * Math.pow(2, (m - 69) / 12);
  // root, then the chord, one per bar
  const DAY = [[43, [67, 71, 74, 78]], [45, [69, 73, 76, 81]], [42, [66, 69, 73, 78]], [47, [66, 71, 74, 78]], [43, [67, 71, 74, 79]], [45, [69, 73, 76, 81]], [38, [66, 69, 74, 78]], [42, [66, 69, 73, 76]]];
  const NIGHT = [[47, [66, 71, 74, 78]], [43, [67, 71, 74, 78]], [40, [64, 67, 71, 74]], [42, [66, 70, 73, 76]], [47, [66, 71, 74, 78]], [43, [67, 71, 74, 81]], [45, [69, 73, 76, 81]], [42, [66, 70, 73, 78]]];
  // tune: [16th in the bar, length, note]
  const TUNE = [[[0, 6, 78], [6, 6, 79], [12, 4, 81]], [[0, 10, 85], [12, 4, 83]], [[0, 6, 81], [6, 6, 78], [12, 4, 76]], [[0, 12, 78]], [[0, 6, 79], [6, 6, 81], [12, 4, 83]], [[0, 6, 85], [6, 10, 88]], [[0, 8, 86], [8, 4, 85], [12, 4, 81]], [[0, 14, 85]]];
  const DUSK = [[[0, 6, 78], [6, 6, 76], [12, 4, 74]], [[0, 10, 79], [12, 4, 78]], [[0, 6, 76], [6, 6, 74], [12, 4, 71]], [[0, 12, 73]], [[0, 6, 74], [6, 6, 78], [12, 4, 81]], [[0, 6, 83], [6, 10, 81]], [[0, 8, 85], [8, 4, 83], [12, 4, 81]], [[0, 14, 82]]];

  function boot() {
    if (ac) { if (ac.state !== 'running') ac.resume(); if (el && el.paused) el.play().catch(() => {}); return; }
    const A = window.AudioContext || window.webkitAudioContext; if (!A) return;
    ac = new A(); master = ac.createGain(); master.gain.value = on ? .62 : 0;
    const comp = ac.createDynamicsCompressor(); comp.threshold.value = -16; comp.ratio.value = 5; lp = ac.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 17000;
    lp.connect(master); fx = ac.createGain(); fx.connect(master); master.connect(comp); comp.connect(ac.destination);
    const n = ac.sampleRate, b = ac.createBuffer(1, n, n), d = b.getChannelData(0); for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1; noise = b;
    const ir = ac.createBuffer(2, n * 2.2, n); for (let c = 0; c < 2; c++) { const q = ir.getChannelData(c); for (let i = 0; i < q.length; i++) q[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / q.length, 2.8); }
    const rv = ac.createConvolver(); rv.buffer = ir; const wet = ac.createGain(); wet.gain.value = .2; lp.connect(rv); fx.connect(rv); rv.connect(wet); wet.connect(master);
    next = ac.currentTime + .08; setInterval(tick, 30); ac.resume(); load();
  }
  const osc = (type, f, t, len, vol, o = {}) => {
    const v = ac.createOscillator(), g = ac.createGain(); v.type = type; v.frequency.setValueAtTime(f, t); if (o.to) v.frequency.exponentialRampToValueAtTime(o.to, t + (o.glide || len)); if (o.det) v.detune.value = o.det;
    g.gain.setValueAtTime(.0001, t); g.gain.linearRampToValueAtTime(vol, t + (o.a || .005)); if (o.hold) g.gain.setValueAtTime(vol, t + len * .7); g.gain.exponentialRampToValueAtTime(.0001, t + len);
    let end = g; if (o.cut) { const q = ac.createBiquadFilter(); q.type = 'lowpass'; q.Q.value = o.q || 1; q.frequency.setValueAtTime(o.cut, t); if (o.cutTo) q.frequency.exponentialRampToValueAtTime(o.cutTo, t + len); g.connect(q); end = q; }
    if (o.vib) { const l = ac.createOscillator(), m = ac.createGain(); l.frequency.value = 5.6; m.gain.setValueAtTime(0, t); m.gain.linearRampToValueAtTime(o.vib, t + Math.min(.4, len)); l.connect(m); m.connect(v.detune); l.start(t); l.stop(t + len + .05); }
    v.connect(g); end.connect(o.bus || lp); v.start(t); v.stop(t + len + .05);
  };
  const hiss = (t, len, vol, type, f, bus) => { const s = ac.createBufferSource(), q = ac.createBiquadFilter(), g = ac.createGain(); s.buffer = noise; q.type = type; q.frequency.value = f; g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(.0001, t + len); s.connect(q); q.connect(g); g.connect(bus || lp); s.start(t, Math.random() * .5, len + .02); };
  const at = () => { const T = TRACKS[stems.k]; return (((ac.currentTime - t0) % T.secs) + T.secs) % T.secs; };
  const bar = () => { if (!stems) return (st.night ? NIGHT : DAY)[(i16 >> 4) % 8]; const T = TRACKS[stems.k]; return [0, T.chords[Math.min(T.bars - 1, Math.floor(at() / T.secs * T.bars))]]; };
  function drop() { if (!stems) return; stems.b = null; for (const s of stems.src) { try { s.stop(); } catch (e) {} s.disconnect(); s.buffer = null; } stems = null; }
  // the files are fetched as soon as the page opens, so that the music is ready by the first touch
  const get = k => raw[k] || (raw[k] = Promise.all(['day', 'night'].map(async a => { const r = await fetch(`v2/music/${k}-${a}.mp3`); if (!r.ok) throw Error(r.status); return r.arrayBuffer(); })).catch(e => { delete raw[k]; throw e; })); get(want).catch(() => {});
  function begin(k, b, fade) {
    const T = TRACKS[k], w = ac.currentTime + .05, skip = T.loop * T.secs / T.bars, g = b.map((_, i) => { const q = ac.createGain(); q.gain.value = 0; q.on = i === st.night; q.gain.setValueAtTime(0, w); q.gain.linearRampToValueAtTime(q.on ? 1.15 : 0, w + fade); q.connect(lp); return q; });
    const src = b.map((x, i) => { const s = ac.createBufferSource(); s.buffer = x; s.loop = true; s.loopStart = .1; s.loopEnd = .1 + T.secs; s.connect(g[i]); s.start(w, .1 + skip); return s; }); t0 = w - skip; stems = { k, src, g, b };
  }
  async function load() {
    const k = want; if (!ac || loading === k || stems && stems.k === k) return; loading = k; drop();
    try {
      const b = await Promise.all((await get(k)).map(d => new Promise((y, n) => ac.decodeAudioData(d.slice(0), y, n)))); if (want !== k) return; live2 = false; if (!el) begin(k, b, .25); raw = {};
    } catch (e) { live2 = true; } finally { if (loading === k) loading = ''; }
  }

  function tick() {
    if (!ac || ac.state !== 'running') return;
    if (stems) { const n = ac.currentTime; stems.g.forEach((g, i) => { if (g.on !== (i === st.night)) { g.on = i === st.night; g.gain.cancelScheduledValues(n); g.gain.setTargetAtTime(g.on ? 1.15 : 0, n, .045); } }); }
    if (stems || el || !live2) { next = ac.currentTime + .05; return; }
    if (next < ac.currentTime - .3) next = ac.currentTime + .05;
    while (next < ac.currentTime + .13) { play(next, i16); next += S16; i16++; }
  }
  function play(t, n) {
    const k = n % 16, L = st.level, N = st.night, [root, ch] = (N ? NIGHT : DAY)[(n >> 4) % 8];
    if (k % 4 === 0) beatAt = t;
    if (el) return;
    if (k === 0) for (const m of ch.slice(0, 3)) for (const d of [-9, 8]) osc('sawtooth', hz(m - 12), t, S16 * 17, .026, { a: .12, hold: 1, det: d, cut: N ? 750 : 1500 });
    const ar = N ? [0, 2, 1, 3, 2, 1, 3, 2] : [0, 1, 2, 3, 2, 3, 1, 2]; if (!N || k % 2 === 0) osc(N ? 'triangle' : 'square', hz(ch[ar[(N ? k >> 1 : k) % 8]] + (N ? 12 : 0)), t, N ? .3 : .13, N ? .06 : .021, { cut: 3200 });
    if (L < 1) return;
    if (k % 2 === 0) osc('sawtooth', hz(root - (k % 4 ? 0 : 12)), t, S16 * 1.8, .13, { cut: N ? 420 : 760, cutTo: 160, q: 5 });
    if (k % 4 === 0) { osc('sine', 150, t, .2, .5, { to: 44, glide: .09 }); }
    if (L < 2) return;
    if (k === 4 || k === 12) { hiss(t, .16, .2, 'bandpass', 1700); osc('triangle', 210, t, .09, .13, { to: 140 }); }
    if (k % 4 === 2) hiss(t, .06, .1, 'highpass', 7500); else if (!N) hiss(t, .025, .035, 'highpass', 8500);
    if (n % 128 === 0) hiss(t, 1.2, .1, 'highpass', 5200);
    if (L < 3) return;
    for (const [a, len, m] of (N ? DUSK : TUNE)[(n >> 4) % 8]) if (a === k) for (const d of [-6, 6]) osc('sawtooth', hz(m), t, S16 * len, .052, { a: .025, hold: 1, det: d, vib: 16, cut: N ? 2000 : 3400, q: 2 });
  }
  const now = () => ac.currentTime, live = f => (...a) => { if (ac && ac.state === 'running' && on) f(...a); };
  return {
    boot, st,
    restart() { if (!stems || el) return; const { k, b, src, g } = stems, t = ac.currentTime; g.forEach(q => { q.gain.cancelScheduledValues(t); q.gain.setTargetAtTime(0, t, .06); }); src.forEach(s => s.stop(t + .4)); begin(k, b, .12); }, get on() { return on; }, get track() { return want; }, get stems() { return stems; },
    choose(k) { want = k; try { localStorage.setItem('hare-tune', k); } catch (e) {} if (el) this.own(null); if (ac) load(); },
    toggle() { on = !on; try { localStorage.setItem('hare-sound', on ? 'on' : 'off'); } catch (e) {} if (ac) master.gain.setTargetAtTime(on ? .62 : 0, ac.currentTime, .03); return on; },
    hold() { if (ac) ac.suspend(); if (el) el.pause(); }, wake() { if (ac) ac.resume(); if (el) el.play().catch(() => {}); },
    // Your own song in place of the game's music: it is played from this device and never sent anywhere. No argument: is one on?
    own(file, fail) {
      if (file === undefined) return !!el;
      if (el) { el.pause(); URL.revokeObjectURL(el.src); node.disconnect(); el = null; }
      if (!file) { load(); return; } boot(); if (!ac) return; drop();
      const a = el = new Audio(URL.createObjectURL(file)); a.loop = true; node = ac.createMediaElementSource(a); const g = ac.createGain(); g.gain.value = .75; node.connect(g); g.connect(lp);
      a.onerror = () => { if (el === a) { el = null; fail && fail(); } }; a.play().catch(() => {});
    },
    beat() { if (!ac) return 0; if (stems) { const b = 60 / TRACKS[stems.k].bpm; return Math.exp(-(at() % b) / b * 4); } const d = now() - beatAt; return d < 0 ? 0 : Math.exp(-d * 6); },
    muffle(x) { if (ac) lp.frequency.setTargetAtTime(x ? (x === 2 ? 900 : 320) : 17000, now(), x ? .06 : .25); },
    jump: live(air => osc('triangle', hz(bar()[1][air ? 2 : 0]), now(), .16, .12, { to: hz(bar()[1][air ? 2 : 0] + 12), glide: .1, bus: fx })),
    spring: live(() => { const t = now(); osc('sine', 180, t, .4, .3, { to: 720, glide: .22, bus: fx }); bar()[1].forEach((m, i) => osc('triangle', hz(m + 12), t + i * .04, .3, .06, { bus: fx })); }),
    crack: live(() => { const t = now(); for (let i = 0; i < 4; i++) hiss(t + i * .035 + Math.random() * .02, .06, .16, 'bandpass', 900 + Math.random() * 1400, fx); }),
    chime: live(h => { const n = Math.min(12, h), m = bar()[1][0]; for (let i = 0; i < n; i++) { const t = now() + i * (n > 6 ? .2 : .34); [[0, .16], [12, .1], [19.02, .06], [27.9, .035], [31.2, .02]].forEach(([k, v]) => osc('sine', hz(m - 12 + k), t, 2.2, v, { a: .003, bus: fx })); } }),
    land: live(v => { hiss(now(), .07, Math.min(.2, v / 7000), 'lowpass', 500, fx); }),
    dash: live(night => { const t = now(); hiss(t, .3, .16, 'bandpass', night ? 1300 : 2600, fx); bar()[1].forEach((m, i) => osc(night ? 'triangle' : 'sawtooth', hz(m + (night ? 0 : 12)), t + i * .022, .34, night ? .1 : .04, { cut: night ? 2600 : 5000, bus: fx })); }),
    pick: live(n => { const s = bar()[1], m = s[n % 4] + 12 * (1 + (n >> 2) % 2); osc('sine', hz(m), now(), .32, .1, { bus: fx }); osc('triangle', hz(m + 12), now(), .12, .03, { bus: fx }); }),
    smash: live(n => { const t = now(); hiss(t, .45, .3, 'highpass', 3000, fx); hiss(t, .14, .4, 'lowpass', 700, fx); for (let i = 0; i < 6; i++) osc('sine', 2000 + Math.random() * 3200, t + i * .024, .22, .035, { bus: fx }); bar()[1].forEach(m => osc('sawtooth', hz(m + Math.min(12, n * 2)), t, .5, .05, { cut: 3800, cutTo: 600, bus: fx })); }),
    mend: live(() => { const t = now(); [0, 1, 2, 3, 0, 1, 2, 3].forEach((k, i) => osc('sine', hz(bar()[1][k] + (i > 3 ? 24 : 12)), t + i * .055, .7, .09, { bus: fx })); }),
    die: live(() => { const t = now(); hiss(t, .7, .4, 'highpass', 2200, fx); osc('sine', 120, t, .6, .5, { to: 32, bus: fx }); for (let i = 0; i < 12; i++) osc('sine', 1500 + Math.random() * 4200, t + i * .035 + Math.random() * .03, .28, .035, { bus: fx }); })
  };
})();
