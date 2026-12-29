// Everything you hear. Short hits are WAV files, long beds are MP3 loops, and two impulse responses give each place its echo.
import { VALLEY, HALLS, CAVE, DUSK, VEIL, clamp, lerp, damp } from './config.js';
const HITS = ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'step7', 'land0', 'land1', 'jump', 'switch0', 'switch1', 'slide', 'coin', 'crash', 'thud', 'fall', 'thicket', 'over', 'tap', 'whinny', 'nicker', 'snort', 'bump', 'heart', 'best', 'done'], BEDS = ['wind', 'meadow', 'halls', 'cave', 'dusk', 'music1', 'music2', 'music3'];
// how each place sounds: levels of the beds, and how much of every hit goes to the wide echo and the close one
const PLACE = { [VALLEY]: { meadow: .95, halls: .10, cave: 0, dusk: 0, wind: .26, big: .08, small: .10, tone: 17000 }, [HALLS]: { meadow: .06, halls: .95, cave: 0, dusk: 0, wind: .52, big: .16, small: 0, tone: 18000 }, [CAVE]: { meadow: 0, halls: .10, cave: .95, dusk: 0, wind: .22, big: .44, small: .22, tone: 13500 }, [DUSK]: { meadow: 0, halls: .20, cave: 0, dusk: .95, wind: .30, big: .14, small: .04, tone: 17000 }, [VEIL]: { meadow: .10, halls: .80, cave: 0, dusk: .10, wind: .60, big: .22, small: 0, tone: 7000 } };
const MUSIC = .82; // over everything else, but not by much
const LEAD = .15, LOOP = { wind: 16, meadow: 24, halls: 24, cave: 24, dusk: 24, music1: 320 / 9, music2: 320 / 9, music3: 320 / 9 }; // seconds before each loop begins, and how long it is
const IPHONE = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1); // or an iPad, which says that it is a Mac
const SCALE = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24]; // the major pentatonic of the score
let hush = ''; const quiet = () => hush ||= (() => { // half a second of silence as a WAV file: a header, then nothing but noughts
  const n = 22051 * 4, b = new Uint8Array(45), d = new DataView(b.buffer), put = (o, t) => [...t].forEach((q, i) => { b[o + i] = q.charCodeAt(0); }); put(0, 'RIFF'); put(8, 'WAVEfmt '); put(36, 'data'); for (const [o, v] of [[4, 36 + n], [16, 16], [24, 44100], [28, 176400], [40, n]]) d.setUint32(o, v, true); for (const [o, v] of [[20, 1], [22, 2], [32, 4], [34, 16]]) d.setUint16(o, v, true);
  return 'data:audio/wav;base64,' + btoa(String.fromCharCode(...b)) + 'A'.repeat((n - 1) / 3 * 4);
})();
export class Sound {
  constructor() { this.on = true; this.music = true; this.buf = {}; this.loops = {}; this.cx = null; this.lv = { meadow: 0, halls: 0, cave: 0, dusk: 0, wind: 0, big: .1, small: .1, tone: 12000 }; this.muf = 1; this.up = 0; this.held = false; this.late = []; this.seen = -1; this.still = 0; this.ran = false; }
  async load() { // decode while the pictures load; nothing plays until the first tap
    const OC = window.OfflineAudioContext || window.webkitOfflineAudioContext; if (!OC || !(window.AudioContext || window.webkitAudioContext)) return; const dc = new OC(1, 1, 44100);
    await Promise.all([...HITS.map(n => n + '.wav'), ...BEDS.map(n => n + '.mp3')].map(async f => { for (let again = 0; again < 2; again++) { if (await this.one(f, dc)) return; await new Promise(go => setTimeout(go, 1500)); } this.late.push(f); }));
  }
  async one(f, c) {
    try { const b = await (await fetch(new URL('../audio/' + f, import.meta.url))).arrayBuffer(); this.buf[f.slice(0, -4)] = await new Promise((ok, no) => { const p = c.decodeAudioData(b, ok, no); if (p && p.catch) p.catch(no); }); if (this.cx) this.beds(); /* arrived after the first tap */ return true; } catch (err) { console.warn('sound', f, err); return false; }
  }
  // An iPhone on silent mutes the sounds a web page makes, but not a page that is playing a recording, as with a video. So ask to be treated as one.
  // Inside another page the wish is quietly turned down, so there, and to be sure, a recording of nothing plays along, which has the same effect.
  // Both are given up when the game is quiet, so that other apps get their sound back
  media(on) {
    if (this.asked !== on) { this.asked = on; try { if (navigator.audioSession) navigator.audioSession.type = on ? 'playback' : 'auto'; } catch { /* not allowed here */ } } if (!IPHONE) return; let h = this.hush;
    if (!on) { if (h && h.src) { h.pause(); h.removeAttribute('src'); h.load(); } return; }
    if (!h) { h = this.hush = document.createElement('audio'); h.loop = true; h.preload = 'auto'; h.setAttribute('playsinline', ''); h.setAttribute('x-webkit-airplay', 'deny'); h.disableRemotePlayback = true; try { navigator.mediaSession.metadata = new MediaMetadata({ title: 'Cloudline' }); for (const k of ['play', 'pause']) navigator.mediaSession.setActionHandler(k, () => { }); } catch { /* no such thing here */ } }
    if (!h.src) h.src = quiet(); if (h.paused) { const p = h.play(); if (p && p.catch) p.catch(() => { }); }
  }
  // to be called from a tap or a key press, the only time a browser lets a page start to make a sound
  unlock() {
    if (!this.cx) { const AC = window.AudioContext || window.webkitAudioContext; if (!AC || !this._on || this.held) return; this.media(true); try { this.cx = new AC({ latencyHint: 'interactive' }); } catch { return; } this.born = performance.now(); const c = this.cx, s = c.createBufferSource(); s.buffer = c.createBuffer(1, 1, c.sampleRate); s.connect(c.destination); s.start(); /* some phones want a sound to have been started by the tap itself */ this.graph(); }
    this.wake();
  }
  // and from every tap after that: a phone call, another app or a change of headphones can stop the sound at any time
  wake() {
    const c = this.cx; if (!c || this.held || !this._on) return; this.media(true); for (const f of this.late.splice(0)) this.one(f, c); /* whatever did not load gets one more chance */ if (c.state !== 'running') c.resume().catch(() => { }); else if (this.still > 1.5) { this.still = 0; this.cx = null; this.loops = {}; this.at0 = undefined; c.close().catch(() => { }); this.unlock(); } // says that it is running, but its clock has stopped: start afresh
  }
  // how it is going, in words, for the options and pause screens
  say() {
    const all = HITS.length + BEDS.length, n = all - Object.keys(this.buf).length; if (!this.cx || !this._on || (!this.ran && performance.now() - this.born < 1000)) return ''; return 'Sound: ' + (this.still > 1.5 ? 'stalled, tap to restart it' : !this.ran ? `not started by the browser (${this.cx.state})` : 'working') + (n ? `, but ${n} of ${all} parts did not arrive.` : '.');
  }
  graph() {
    const c = this.cx, g = (v = 1) => { const n = c.createGain(); n.gain.value = v; return n; }, comp = c.createDynamicsCompressor(); comp.threshold.value = -12; comp.knee.value = 10; comp.ratio.value = 3; comp.attack.value = .004; comp.release.value = .16; this.out = g(this.on ? .9 : 0); comp.connect(this.out); this.out.connect(c.destination);
    this.lpf = c.createBiquadFilter(); this.lpf.type = 'lowpass'; this.lpf.frequency.value = 18000; this.lpf.connect(comp); this.fx = g(1); this.fx.connect(this.lpf); this.bed = g(1); this.bed.connect(this.lpf); this.mus = g(this.music ? MUSIC : 0); this.mlp = c.createBiquadFilter(); this.mlp.type = 'lowpass'; this.mlp.frequency.value = 18000; this.mus.connect(this.mlp); this.mlp.connect(comp); this.ui = g(1); this.ui.connect(comp);
    const ir = (rt, f, pre, seed) => { const sr = c.sampleRate, n = Math.floor(sr * rt * 1.15), b = c.createBuffer(2, n, sr); let s = seed; const R = () => { s = Math.imul(s, 1664525) + 1013904223 | 0; return s / 2147483648; }; for (let k = 0; k < 2; k++) { const d = b.getChannelData(k); let y = 0, e = 0; for (let i = 0; i < n; i++) { const t = i / sr, a = 1 - Math.exp(-6.2832 * f * Math.exp(-t * 1.3 / rt) / sr); y += (R() - y) * a; const v = t < pre ? 0 : y * Math.exp(-6.9 * t / rt) * Math.min(1, (t - pre) / .012); d[i] = v; e += v * v; } e = 1 / Math.sqrt(e); for (let i = 0; i < n; i++) d[i] *= e; } return b; };
    this.big = g(0); this.small = g(0); for (const [n, rt, f, pre, sd] of [['big', 2.7, 5200, .028, 7], ['small', 1.25, 4200, .008, 19]]) { const v = c.createConvolver(); v.normalize = false; v.buffer = ir(rt, f, pre, sd); this[n].connect(v); v.connect(this.lpf); } this.fx.connect(this.big); this.fx.connect(this.small);
    this.beds();
  }
  beds() { // start the long loops, silent, all in step
    const c = this.cx, at = c.currentTime + .06; for (const n of BEDS) { const b = this.buf[n]; if (!b || this.loops[n]) continue; const s = c.createBufferSource(), v = c.createGain(), a = LEAD, L = LOOP[n]; v.gain.value = 0; s.buffer = b; s.loop = true; s.loopStart = a; s.loopEnd = Math.min(b.duration, a + L); s.connect(v); v.connect(n.startsWith('music') ? this.mus : this.bed); this.at0 ??= at; s.start(at, a + (at - this.at0) % L); this.loops[n] = { s, v }; }
  }
  set on(v) { this._on = v; const c = this.cx; if (!c) return; this.out.gain.setTargetAtTime(v ? .9 : 0, c.currentTime, .03); if (v) this.wake(); else setTimeout(() => { if (!this._on && this.cx) { this.media(false); this.cx.suspend().catch(() => { }); } }, 200); } get on() { return this._on; }
  setMusic(v) { this.music = v; if (this.mus) this.mus.gain.setTargetAtTime(v ? MUSIC : 0, this.cx.currentTime, .15); }
  pause(p) { this.held = p; if (!this.cx) return; if (p) { this.media(false); this.cx.suspend().catch(() => { }); } else this.wake(); }
  begin(kids) { this.up = 0; this.play('tap', { to: 'ui', g: .7 }); this.play('whinny', { g: .46, r: (kids ? 1.14 : 1) * (.96 + Math.random() * .1), at: .22 }); }
  play(n, { g = 1, r = 1, pan = 0, to = 'fx', at = 0 } = {}) {
    const c = this.cx, b = this.buf[n]; if (!c || !b || c.state !== 'running' || !this._on) return null; const s = c.createBufferSource(), v = c.createGain(); s.buffer = b; s.playbackRate.value = r; v.gain.value = g; s.connect(v); let o = v; if (pan && c.createStereoPanner) { o = c.createStereoPanner(); o.pan.value = clamp(pan, -1, 1); v.connect(o); } o.connect(this[to]); s.start(c.currentTime + at); return { s, v, o };
  }
  event(e, p = {}) {
    if (!this.cx) return; const j = (a, b) => a + Math.random() * (b - a), two = () => (Math.random() < .5 ? 0 : 1);
    if (e === 'step') { if (this.where === 'title' && !p.hind) return; const b = p.hind ? 4 : 0; let i; do i = b + Math.floor(Math.random() * 4); while (i === this.li); this.li = i; this.play('step' + i, { g: j(.28, .38) * (.8 + p.v / 110) * (this.where === 'title' ? .5 : 1), r: j(.95, 1.06), pan: p.side * .08 }); }
    else if (e === 'jump') this.play('jump', { g: .42, r: j(.97, 1.05) }); else if (e === 'land') { this.play('land' + two(), { g: clamp(.25 + Math.abs(p.v) * .015, .27, .60), r: j(.97, 1.04) }); if (Math.random() < .22) this.play('snort', { g: .26, r: j(1, 1.15), at: .12 }); }
    else if (e === 'slide') this.play('slide', { g: .46, r: j(.96, 1.05) }); else if (e === 'up') this.play('step' + (4 + Math.floor(Math.random() * 4)), { g: .42, r: .96 });
    else if (e === 'switch') this.play('switch' + two(), { g: .38, r: j(.96, 1.07), pan: p.d * .25 }); else if (e === 'edge') this.play('step2', { g: .25, r: .8, pan: p.d * .3 });
    else if (e === 'coin') this.play('coin', { g: .15, r: 2 ** (SCALE[Math.min(p.n || 0, SCALE.length - 1)] / 12) * .5 }); else if (e === 'clear') this.play('over', { g: p.type === 'low' ? .50 : .23, r: p.type === 'low' ? j(.85, .95) : j(1.05, 1.2), pan: p.x * .2 });
    else if (e === 'bump') { this.play('bump', { g: .72 }); this.play('nicker', { g: .34, r: 1.12, at: .30 }); } else if (e === 'heart') this.play('heart', { to: 'ui', g: .62 });
    else if (e === 'tap') this.play('tap', { to: 'ui', g: .45 }); else if (e === 'try') { this.play('coin', { to: 'ui', g: .22, r: 2 ** (SCALE[Math.floor(Math.random() * 5)] / 12) * .5 }); this.play('switch' + two(), { g: .16, r: 1.2 }); } else if (e === 'buy') { this.play('best', { to: 'ui', g: .62 }); this.play('nicker', { g: .42, r: 1.08, at: .55 }); }
    else if (e === 'crash') { this.muf = .06; if (p.why === 'fall') this.play('fall', { g: .75 }); else { this.play('crash', { g: .9 }); this.play('thud', { g: .5, at: .34, r: .95 }); this.play('snort', { g: .40, at: .85, r: .95 }); } } else if (e === 'thicket') this.play('thicket', { g: .75 }); else if (e === 'over') this.play(p.record ? 'best' : 'done', { to: 'ui', g: .75, at: .1 });
  }
  // every change is queued in the audio engine, so send only those that can be heard
  glide(p, v, k) { if (p.sent !== undefined && Math.abs(v - p.sent) < Math.max(.002, Math.abs(p.sent) * .012)) return; p.sent = v; p.setTargetAtTime(v, this.cx.currentTime, k); }
  // once a frame: blend the beds of the place she is running through
  update(dt, s) {
    this.where = s.state; const c = this.cx; if (!c || c.state !== 'running') return; if (c.currentTime === this.seen) this.still += dt; else { this.seen = c.currentTime; this.still = 0; this.ran = true; } const P = PLACE[s.type], L = this.lv; for (const k in P) L[k] = damp(L[k], P[k], 2.2, dt); const f = clamp((s.u - 8) / 26, 0, 1), set = (n, v, r = 1) => { const l = this.loops[n]; if (l) { this.glide(l.v.gain, v, .06); if (r !== 1) this.glide(l.s.playbackRate, r, .1); } }, quiet = s.state === 'title' ? .6 : 1;
    for (const n of ['meadow', 'halls', 'cave', 'dusk']) set(n, L[n] * .85 * quiet); set('wind', L.wind * (.12 + .85 * f * f + .2 * f) * quiet * (s.dead ? .35 : 1), .82 + f * .42);
    this.glide(this.big.gain, L.big, .1); this.glide(this.small.gain, L.small, .1); this.muf = s.dead ? damp(this.muf, .26, 1.4, dt) : damp(this.muf, 1, 3, dt); this.glide(this.lpf.frequency, Math.max(320, L.tone * this.muf ** 1.6), .03);
    // the score grows with the run: air, then the gallop, then the tune takes flight (sooner for the little ones, who came for the tune)
    const run = s.state === 'play' && !s.dead; this.up = damp(this.up, run ? 1 : 0, run ? 1.6 : 2.6, dt); const hi = run ? clamp((s.s - (s.kids ? 20 : 40)) / (s.kids ? 60 : 100), 0, 1) : 0; this.hi = damp(this.hi || 0, hi, run ? .8 : 3, dt); set('music1', lerp(1, .85, this.up)); set('music2', this.up * .92); set('music3', this.hi * .90); this.glide(this.mlp.frequency, s.dead ? 520 : 18000, s.dead ? .12 : .4);
  }
}
