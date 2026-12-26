// Everything you hear. Short hits are WAV files, long beds are MP3 loops, and two impulse responses give each place its echo.
import { VALLEY, HALLS, CAVE, DUSK, VEIL, clamp, lerp, damp } from './config.js';
const HITS = ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'step7', 'land0', 'land1', 'jump', 'switch0', 'switch1', 'slide', 'coin', 'crash', 'thud', 'fall', 'thicket', 'over', 'tap', 'whinny', 'nicker', 'snort', 'bump', 'heart', 'best', 'done'], BEDS = ['wind', 'meadow', 'halls', 'cave', 'dusk', 'music1', 'music2', 'music3'];
// how each place sounds: levels of the beds, and how much of every hit goes to the wide echo and the close one
const PLACE = { [VALLEY]: { meadow: .95, halls: .10, cave: 0, dusk: 0, wind: .26, big: .08, small: .10, tone: 17000 }, [HALLS]: { meadow: .06, halls: .95, cave: 0, dusk: 0, wind: .52, big: .16, small: 0, tone: 18000 }, [CAVE]: { meadow: 0, halls: .10, cave: .95, dusk: 0, wind: .22, big: .44, small: .22, tone: 13500 }, [DUSK]: { meadow: 0, halls: .20, cave: 0, dusk: .95, wind: .30, big: .14, small: .04, tone: 17000 }, [VEIL]: { meadow: .10, halls: .80, cave: 0, dusk: .10, wind: .60, big: .22, small: 0, tone: 7000 } };
const SCALE = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24]; // the major pentatonic of the score
export class Sound {
  constructor() { this.on = true; this.music = true; this.buf = {}; this.loops = {}; this.cx = null; this.lv = { meadow: 0, halls: 0, cave: 0, dusk: 0, wind: 0, big: .1, small: .1, tone: 12000 }; this.muf = 1; this.up = 0; this.pausedAt = false; }
  async load() { // decode while the pictures load; nothing plays until the first tap
    const OC = window.OfflineAudioContext || window.webkitOfflineAudioContext; if (!OC || !(window.AudioContext || window.webkitAudioContext)) return; const base = new URL('../audio/', import.meta.url).href, dc = new OC(1, 1, 44100), dec = b => new Promise((ok, no) => { const p = dc.decodeAudioData(b, ok, no); if (p && p.catch) p.catch(no); });
    try { this.meta = await (await fetch(base + 'loops.json')).json(); await Promise.all([...HITS.map(n => [n, '.wav']), ...BEDS.map(n => [n, '.mp3'])].map(async ([n, e]) => { try { this.buf[n] = await dec(await (await fetch(base + n + e)).arrayBuffer()); } catch (err) { console.warn('sound', n, err); } })); } catch (err) { console.warn('sound', err); }
    if (this.cx) this.beds(); // arrived after the first tap
  }
  unlock() { // must be called from a tap or a key press
    if (!this.cx) { const AC = window.AudioContext || window.webkitAudioContext; if (!AC || !this.meta) return; try { this.cx = new AC({ latencyHint: 'interactive' }); } catch { return; } this.graph(); } if (this.cx.state !== 'running' && !this.held) this.cx.resume().catch(() => { });
  }
  graph() {
    const c = this.cx, g = (v = 1) => { const n = c.createGain(); n.gain.value = v; return n; }, comp = c.createDynamicsCompressor(); comp.threshold.value = -14; comp.knee.value = 12; comp.ratio.value = 4; comp.attack.value = .004; comp.release.value = .18; this.out = g(this.on ? .9 : 0); comp.connect(this.out); this.out.connect(c.destination);
    this.lpf = c.createBiquadFilter(); this.lpf.type = 'lowpass'; this.lpf.frequency.value = 18000; this.lpf.connect(comp); this.fx = g(1); this.fx.connect(this.lpf); this.bed = g(1); this.bed.connect(this.lpf); this.mus = g(this.music ? .62 : 0); this.mlp = c.createBiquadFilter(); this.mlp.type = 'lowpass'; this.mlp.frequency.value = 18000; this.mus.connect(this.mlp); this.mlp.connect(comp); this.ui = g(1); this.ui.connect(comp);
    const ir = (rt, f, pre, seed) => { const sr = c.sampleRate, n = Math.floor(sr * rt * 1.15), b = c.createBuffer(2, n, sr); let s = seed; const R = () => { s = Math.imul(s, 1664525) + 1013904223 | 0; return s / 2147483648; }; for (let k = 0; k < 2; k++) { const d = b.getChannelData(k); let y = 0, e = 0; for (let i = 0; i < n; i++) { const t = i / sr, a = 1 - Math.exp(-6.2832 * f * Math.exp(-t * 1.3 / rt) / sr); y += (R() - y) * a; const v = t < pre ? 0 : y * Math.exp(-6.9 * t / rt) * Math.min(1, (t - pre) / .012); d[i] = v; e += v * v; } e = 1 / Math.sqrt(e); for (let i = 0; i < n; i++) d[i] *= e; } return b; };
    this.big = g(0); this.small = g(0); for (const [n, rt, f, pre, sd] of [['big', 2.7, 5200, .028, 7], ['small', 1.25, 4200, .008, 19]]) { const v = c.createConvolver(); v.normalize = false; v.buffer = ir(rt, f, pre, sd); this[n].connect(v); v.connect(this.lpf); } this.fx.connect(this.big); this.fx.connect(this.small);
    this.beds();
  }
  beds() { // start the long loops, silent, all in step
    const c = this.cx, at = c.currentTime + .06; for (const n of BEDS) { const b = this.buf[n]; if (!b || this.loops[n]) continue; const s = c.createBufferSource(), v = c.createGain(), [a, L] = this.meta[n]; v.gain.value = 0; s.buffer = b; s.loop = true; s.loopStart = a; s.loopEnd = Math.min(b.duration, a + L); s.connect(v); v.connect(n.startsWith('music') ? this.mus : this.bed); this.at0 ??= at; s.start(at, a + (at - this.at0) % L); this.loops[n] = { s, v }; }
  }
  set on(v) { this._on = v; if (this.out) this.out.gain.setTargetAtTime(v ? .9 : 0, this.cx.currentTime, .03); } get on() { return this._on; }
  setMusic(v) { this.music = v; if (this.mus) this.mus.gain.setTargetAtTime(v ? .62 : 0, this.cx.currentTime, .15); }
  pause(p) { this.held = p; if (!this.cx) return; if (p) this.cx.suspend().catch(() => { }); else this.cx.resume().catch(() => { }); }
  begin(kids) { this.up = 0; this.play('tap', { to: 'ui', g: .7 }); this.play('whinny', { g: .46, r: (kids ? 1.14 : 1) * (.96 + Math.random() * .1), at: .22 }); }
  play(n, { g = 1, r = 1, pan = 0, to = 'fx', at = 0 } = {}) {
    const c = this.cx, b = this.buf[n]; if (!c || !b || c.state !== 'running' || !this._on) return null; const s = c.createBufferSource(), v = c.createGain(); s.buffer = b; s.playbackRate.value = r; v.gain.value = g; s.connect(v); let o = v; if (pan && c.createStereoPanner) { o = c.createStereoPanner(); o.pan.value = clamp(pan, -1, 1); v.connect(o); } o.connect(this[to]); s.start(c.currentTime + at); return { s, v, o };
  }
  event(e, p = {}) {
    if (!this.cx) return; const j = (a, b) => a + Math.random() * (b - a), two = () => (Math.random() < .5 ? 0 : 1);
    if (e === 'step') { if (this.where === 'title' && !p.hind) return; const b = p.hind ? 4 : 0; let i; do i = b + Math.floor(Math.random() * 4); while (i === this.li); this.li = i; this.play('step' + i, { g: j(.24, .33) * (.8 + p.v / 110) * (this.where === 'title' ? .5 : 1), r: j(.95, 1.06), pan: p.side * .08 }); }
    else if (e === 'jump') this.play('jump', { g: .50, r: j(.97, 1.05) }); else if (e === 'land') { this.play('land' + two(), { g: clamp(.30 + Math.abs(p.v) * .018, .32, .72), r: j(.97, 1.04) }); if (Math.random() < .22) this.play('snort', { g: .26, r: j(1, 1.15), at: .12 }); }
    else if (e === 'slide') this.play('slide', { g: .55, r: j(.96, 1.05) }); else if (e === 'up') this.play('step' + (4 + Math.floor(Math.random() * 4)), { g: .42, r: .96 });
    else if (e === 'switch') this.play('switch' + two(), { g: .46, r: j(.96, 1.07), pan: p.d * .25 }); else if (e === 'edge') this.play('step2', { g: .25, r: .8, pan: p.d * .3 });
    else if (e === 'coin') this.play('coin', { g: .36, r: 2 ** (SCALE[Math.min(p.n || 0, SCALE.length - 1)] / 12) * .5 }); else if (e === 'clear') this.play('over', { g: p.type === 'low' ? .62 : .28, r: p.type === 'low' ? j(.85, .95) : j(1.05, 1.2), pan: p.x * .2 });
    else if (e === 'bump') { this.play('bump', { g: .72 }); this.play('nicker', { g: .34, r: 1.12, at: .30 }); } else if (e === 'heart') this.play('heart', { to: 'ui', g: .62 });
    else if (e === 'crash') { this.muf = .06; if (p.why === 'fall') this.play('fall', { g: .75 }); else { this.play('crash', { g: .9 }); this.play('thud', { g: .5, at: .34, r: .95 }); this.play('snort', { g: .40, at: .85, r: .95 }); } } else if (e === 'thicket') this.play('thicket', { g: .75 }); else if (e === 'over') this.play(p.record ? 'best' : 'done', { to: 'ui', g: .75, at: .1 });
  }
  // every change is queued in the audio engine, so send only those that can be heard
  glide(p, v, k) { if (p.sent !== undefined && Math.abs(v - p.sent) < Math.max(.002, Math.abs(p.sent) * .012)) return; p.sent = v; p.setTargetAtTime(v, this.cx.currentTime, k); }
  // once a frame: blend the beds of the place she is running through
  update(dt, s) {
    this.where = s.state; const c = this.cx; if (!c || c.state !== 'running') return; const P = PLACE[s.type], L = this.lv; for (const k in P) L[k] = damp(L[k], P[k], 2.2, dt); const f = clamp((s.u - 8) / 26, 0, 1), set = (n, v, r = 1) => { const l = this.loops[n]; if (l) { this.glide(l.v.gain, v, .06); if (r !== 1) this.glide(l.s.playbackRate, r, .1); } }, quiet = s.state === 'title' ? .6 : 1;
    for (const n of ['meadow', 'halls', 'cave', 'dusk']) set(n, L[n] * .85 * quiet); set('wind', L.wind * (.12 + .85 * f * f + .2 * f) * quiet * (s.dead ? .35 : 1), .82 + f * .42);
    this.glide(this.big.gain, L.big, .1); this.glide(this.small.gain, L.small, .1); this.muf = s.dead ? damp(this.muf, .26, 1.4, dt) : damp(this.muf, 1, 3, dt); this.glide(this.lpf.frequency, Math.max(320, L.tone * this.muf ** 1.6), .03);
    // the score grows with the run: air, then the gallop, then the tune takes flight (sooner for the little ones, who came for the tune)
    const run = s.state === 'play' && !s.dead; this.up = damp(this.up, run ? 1 : 0, run ? 1.6 : 2.6, dt); const hi = run ? clamp((s.s - (s.kids ? 90 : 300)) / (s.kids ? 90 : 220), 0, 1) : 0; this.hi = damp(this.hi || 0, hi, run ? .8 : 3, dt); set('music1', lerp(1, .85, this.up)); set('music2', this.up * .92); set('music3', this.hi * .90); this.glide(this.mlp.frequency, s.dead ? 520 : 18000, s.dead ? .12 : .4);
  }
}
