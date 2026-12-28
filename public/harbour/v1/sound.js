// Sounds are made on the spot; the voice is recorded lines. Everything waits for the first touch, as iPads require.
let ctx, out, sea, voice, lines, now, muted = false; const cache = {};
const env = (g, t, a, peak, d) => { g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(peak, t + a); g.gain.exponentialRampToValueAtTime(.0001, t + a + d); };
export function wake() {
  try {
    if (navigator.audioSession && navigator.audioSession.type !== 'playback') navigator.audioSession.type = 'playback'; // or an iPad in silent mode plays nothing
    if (!ctx) { ctx = new (window.AudioContext || window.webkitAudioContext)(); out = ctx.createGain(); out.connect(ctx.destination); voice = ctx.createGain(); voice.gain.value = 1.25; voice.connect(out);
      const n = ctx.sampleRate * 4, b = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0); let l = 0; for (let i = 0; i < n; i++) { l = l * .985 + (Math.random() * 2 - 1) * .1; d[i] = l; } for (let i = 0; i < 4000; i++) { const k = i / 4000; d[i] = d[i] * k + d[n - 4000 + i] * (1 - k); }
      const s = ctx.createBufferSource(); s.buffer = b; s.loop = true; s.loopEnd = (n - 4000) / ctx.sampleRate; const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 620; sea = ctx.createGain(); sea.gain.value = .05; const lfo = ctx.createOscillator(), lg = ctx.createGain(); lfo.frequency.value = .17; lg.gain.value = .022; lfo.connect(lg).connect(sea.gain); lfo.start(); s.connect(f).connect(sea).connect(out); s.start(); mute(muted); }
    if (ctx.state !== 'running') ctx.resume().catch(() => {});
  } catch {}
}
export const mute = m => { muted = m; if (out) out.gain.setTargetAtTime(m ? 0 : 1, ctx.currentTime, .05); if (m) hush(); };
const tone = (f, t, d, v, type = 'sine', to) => { const o = ctx.createOscillator(), g = ctx.createGain(); o.type = type; o.frequency.setValueAtTime(f, t); if (to) o.frequency.exponentialRampToValueAtTime(to, t + d); env(g, t, .006, v, d); o.connect(g).connect(out); o.start(t); o.stop(t + d + .1); };
const safe = f => (...a) => { if (ctx && ctx.state === 'running' && !muted) try { f(ctx.currentTime + .005, ...a); } catch {} };
const SC = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24], hz = i => 262 * 2 ** (SC[Math.min(i, 10)] / 12);
export const hop = safe((t, i = 0) => { const f = hz(i); tone(f, t, .32, .16); tone(f * 3.95, t, .09, .05); tone(150, t, .06, .09, 'triangle', 80); });
export const tap = safe(t => { tone(520, t, .05, .06, 'triangle', 300); });
export const chime = safe(t => [0, 2, 4, 5].forEach((n, i) => { tone(hz(n + 2), t + i * .085, .7, .1); tone(hz(n + 2) * 2, t + i * .085, .4, .03); }));
export const soft = safe(t => { tone(233, t, .22, .09); tone(196, t + .14, .34, .09); });
export const flap = safe((t, up) => { tone(up ? 210 : 480, t, .20, .07, 'triangle', up ? 520 : 190); tone(up ? 900 : 700, t + (up ? .16 : .19), .05, .04, 'triangle'); });
export const lamp = safe(t => { [1568, 2093, 2637].forEach((f, i) => tone(f, t + i * .07, 1.3, .05)); });
export const horn = safe((t, d = .7) => { const f = ctx.createBiquadFilter(), g = ctx.createGain(); f.type = 'lowpass'; f.frequency.value = 760; g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(.12, t + .07); g.gain.setValueAtTime(.12, t + d - .12); g.gain.linearRampToValueAtTime(0, t + d); for (const h of [155.6, 196, 233.1, 155.9]) { const o = ctx.createOscillator(); o.type = 'sawtooth'; o.frequency.setValueAtTime(h * .97, t); o.frequency.linearRampToValueAtTime(h, t + .08); o.connect(f); o.start(t); o.stop(t + d + .05); } f.connect(g).connect(out); });
let packs = {}; /** The voice comes in packs, one for each game, fetched when it is needed. */
export const loadVoice = (id = 'core') => packs[id] ??= fetch(`./assets/voice-${id}.json`).then(r => r.json()).catch(() => ({}));
export function hush() { if (now) { try { now.stop(); } catch {} now = null; } }
/** Say a line; resolves when it ends (or straight away if there is no sound). */
export async function say(k) {
  hush(); if (!ctx || muted || ctx.state !== 'running' || !k) return; const L = Object.assign({}, ...await Promise.all(Object.values(packs))); if (!L[k]) return;
  try { const b = cache[k] ??= await ctx.decodeAudioData(Uint8Array.from(atob(L[k]), c => c.charCodeAt(0)).buffer); hush(); const s = ctx.createBufferSource(); s.buffer = b; s.connect(voice); now = s; await new Promise(r => { s.onended = r; s.start(); setTimeout(r, b.duration * 1000 + 250); }); } catch {}
}
addEventListener('visibilitychange', () => { if (ctx) document.hidden ? ctx.suspend() : ctx.resume(); });
export const bell = safe(t => { for (const [f, v, d] of [[2093, .13, 1.5], [4210, .05, .8], [5890, .03, .5]]) tone(f, t, d, v); });
export const pop = safe((t, i = 0) => { tone(420 + i * 40, t, .09, .09, 'triangle', 760 + i * 50); });
export const thud = safe(t => { tone(150, t, .12, .12, 'triangle', 70); });
