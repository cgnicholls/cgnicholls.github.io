// Asking the browser for 3D drawing. A tablet may say no once and yes a moment later. It may also hand over a drawing surface that is
// already dead, and go on doing so for one kind of request while other kinds work: browsers keep one connection to the graphics chip for
// each kind, and when one breaks it stays broken. So ask for each kind in turn, more than once. A canvas keeps the first surface it is
// given, dead or not, so every request needs a new canvas. If the answer stays no, find out why, so that the page can say what would help.
const pause = ms => new Promise(f => setTimeout(f, ms)), near = (a, b) => Math.abs(a - b) < 17; // some browsers alter a colour a little, on purpose, when a page reads it back
const UA = navigator.userAgent, APPLE = /iPhone|iPad|iPod/.test(UA) || (/Mac/.test(navigator.platform) && navigator.maxTouchPoints > 1), IT = /iPhone/.test(UA) ? 'iPhone' : 'iPad';
const KINDS = { fast: { powerPreference: 'high-performance' }, plain: {}, frugal: { powerPreference: 'low-power' }, full: { antialias: true, depth: true } }, BARE = { antialias: false, depth: false, stencil: false, alpha: false };
const ORDER = APPLE ? ['plain', 'fast', 'frugal', 'full'] : ['fast', 'plain', 'frugal', 'full']; // an iPad has only one chip, so all kinds are equally quick there. Most games ask for the fast one: so begin with another, and one game's trouble is not another's
// Does it draw? Send a colour and see whether it comes back. That waits for the chip, so a dead one is found out here
function trouble(gl) {
  if (!gl) return 'refused'; if (gl.isContextLost()) return 'dead'; const b = new Uint8Array(4), dot = (...c) => { gl.clearColor(...c); gl.clear(gl.COLOR_BUFFER_BIT); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, b); };
  dot(.4, .8, .2, 1); const ok = near(b[0], 102) && near(b[1], 204) && near(b[2], 51); dot(0, 0, 0, 1); return gl.isContextLost() ? 'dead' : ok ? '' : 'mute';
}
function ask(c, api, w) {
  let gl = null, why = '', said = ''; const heard = e => { said = e.statusMessage || ''; }; c.addEventListener('webglcontextcreationerror', heard);
  try { gl = c.getContext(api, w); why = trouble(gl); if (!gl && said) why = said; } catch (e) { why = String(e && e.message || e); } c.removeEventListener('webglcontextcreationerror', heard); return { gl: !why || why === 'mute' ? gl : null, why };
}
export async function ask3d(canvas, more = {}) {
  const log = {}; let first = true, spare = null; const use = (c, gl, kind, sure) => { if (c !== canvas) canvas.replaceWith(c); return { gl, canvas: c, kind, sure }; };
  for (const wait of [0, 250, 800, 1500]) {
    if (wait) await pause(wait); if (!window.WebGL2RenderingContext) break;
    for (const name of ORDER) {
      const calm = first, c = calm ? canvas : canvas.cloneNode(false), { gl, why } = ask(c, 'webgl2', { ...(name === 'full' ? {} : BARE), ...KINDS[name], ...more }); first = false; log[name] = why || 'alive'; if (!gl) continue;
      if (!calm) await pause(40); /* where one has died, make sure of the next */ if (gl.isContextLost()) { log[name] = 'died'; continue; }
      if (!why) return use(c, gl, name, true); if (!spare) spare = [c, gl, name]; else { const x = gl.getExtension('WEBGL_lose_context'); x && x.loseContext(); }
    }
    if (spare) { if (!spare[1].isContextLost()) return use(...spare, false); /* it may well draw, only this browser won't let a page read colours back */ spare = null; }
  }
  const old = {}; if (window.WebGLRenderingContext) for (const name of ['fast', 'plain', 'frugal']) { const { gl, why } = ask(document.createElement('canvas'), 'webgl', KINDS[name]); old[name] = why || 'alive'; if (gl) old.has = ['EXT_color_buffer_half_float', 'OES_texture_half_float_linear', 'WEBGL_depth_texture', 'ANGLE_instanced_arrays', 'WEBGL_draw_buffers', 'EXT_shader_texture_lod', 'OES_standard_derivatives'].map(e => gl.getExtension(e) ? 'y' : 'n').join(''); }
  let gpu = 'no'; try { const a = navigator.gpu && await Promise.race([navigator.gpu.requestAdapter(), pause(2500)]); if (a) { gpu = `yes ${(a.info && (a.info.architecture || a.info.vendor)) || ''}`.trim(); const d = await Promise.race([a.requestDevice(), pause(2500)]); gpu += d ? ', starts' : ', stalls'; d && d.destroy(); } } catch (e) { gpu = 'fails'; }
  return { gl: null, canvas, ...reason(log, old, gpu) };
}
export const machine = () => `${[...UA.matchAll(/(?:OS|CriOS|FxiOS|EdgiOS|Version|Chrome|Firefox|Edg)[ /][\d._]+/g)].map(m => m[0].replaceAll('_', '.').replace('/', ' ')).join(', ')}. Screen ${screen.width} × ${screen.height} × ${+(+devicePixelRatio).toFixed(2)}.`;
function reason(log, old, gpu) {
  const os = +(UA.match(/OS (\d+)_/) || [])[1] || 0, has = k => k in window, words = o => Object.entries(o).filter(([k]) => k !== 'has').map(([k, v]) => `${k} ${v}`).join(', '); let say, again = false;
  if (has('WebGL2RenderingContext')) { say = APPLE ? `This ${IT} is not giving websites any 3D drawing at the moment. Turn the ${IT} off and on again, then come back here.` : 'This browser would not start 3D drawing just now. Close it completely, open it again and come back here.'; again = true; }
  else if (has('WebGLRenderingContext') || (os && os < 15)) say = APPLE ? `This ${IT} needs a newer system to play: version 15 or later. Look in Settings, General, Software Update.` : 'This browser is too old for the game’s 3D drawing (WebGL 2). An up-to-date Chrome, Safari, Edge or Firefox will run it.';
  else say = APPLE ? `3D drawing is switched off in this browser. On an ${IT} that is usually Lockdown Mode, which you can turn off for this site alone: in Safari, open the page menu beside the address, then Website Settings.` : '3D drawing (WebGL) is switched off in this browser. Turn on graphics acceleration in its settings, then reload the page.';
  return { say, again, about: `${machine()} WebGL 2: ${has('WebGL2RenderingContext') ? words(log) : 'missing'}. WebGL 1: ${has('WebGLRenderingContext') ? words(old) + (old.has ? ` (${old.has})` : '') : 'missing'}. WebGPU: ${gpu}.${has('WebAssembly') ? '' : ' No WebAssembly.'}${has('indexedDB') ? '' : ' No storage.'}`.slice(0, 480) };
}
// When a chip has been asked for too much, Safari may say nothing: the page goes on drawing, and nothing arrives. So send it a colour
// now and then, and see whether the same colour comes back. This waits for the chip, so it is for quiet moments
export function pulse(r, THREE, sure) {
  const gl = r.getContext(), t = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false }), b = new Uint8Array(4), c = new THREE.Color(); let n = 0;
  return () => { if (gl.isContextLost()) return false; if (!sure) return true; n = n % 5 + 1; c.setRGB(n * .16, .5, 1 - n * .16); b.fill(0); r.setRenderTarget(t); r.setClearColor(c, 1); r.clear(true, false, false); r.readRenderTargetPixels(t, 0, 0, 1, 1, b); r.setRenderTarget(null); r.setClearColor(0, 0); return !gl.isContextLost() && near(b[0], n * 40.8) && near(b[1], 127.5); };
}
// Has the finished picture reached the page? To be asked straight after drawing one
export function arrived(canvas) {
  try { const k = document.createElement('canvas'), n = k.width = k.height = 12, x = k.getContext('2d', { willReadFrequently: true }); x.drawImage(canvas, 0, 0, n, n); const d = x.getImageData(0, 0, n, n).data; let lit = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 40 && d[i] + d[i + 1] + d[i + 2] > 24) lit++; return lit > 8; } catch { return true; }
}
// The levels of detail, lightest first. If the last start broke down, begin one level lower for a week. If the chip itself gave up, for three months
const LADDER = ['low', 'medium', 'tablet', 'high', 'ultra'], below = t => LADDER[Math.max(0, LADDER.indexOf(t) - 1)];
export const cautious = store => {
  const was = store.get('opening', null), now = Date.now(); let cap = store.get('cap', null); if (!Array.isArray(cap) || now - cap[1] > (cap[2] || 7) * 864e5) cap = null;
  if (LADDER.includes(was)) { cap = [below(was), now, 7]; store.set('cap', cap); } store.set('opening', null);
  return tier => cap && LADDER.indexOf(cap[0]) < LADDER.indexOf(tier) ? cap[0] : tier;
};
// While the game loads, leave a note of its level. It goes when the picture has been seen, or when the page is left in the usual way: so one that is still there at the next start means that the page broke down
export function note(store, tier) {
  let on = true; const see = () => { if (on) store.set('opening', document.hidden ? null : tier); }; see(); document.addEventListener('visibilitychange', see); addEventListener('pagehide', () => { if (on) store.set('opening', null); });
  return (seen = true) => { on = false; store.set('opening', null); if (seen) try { sessionStorage.removeItem('again'); } catch { /* not kept */ } };
}
// The chip has given up at this level: write down where, and start again a level lower, on whichever connection still works. Not for ever, though
export const tries = () => { try { return +sessionStorage.getItem('again') || 0; } catch { return 9; } };
export function again(store, tier, kind, where, days = 90) {
  store.set('fell', [...(store.get('fell', null) || []), `${tier} ${kind}, ${where}`].slice(-6)); if (days) store.set('cap', [LADDER.indexOf(tier) > 1 ? 'medium' : 'low', Date.now(), days]); /* in big steps: there are only three connections to use up */ store.set('opening', null);
  const n = tries(); try { sessionStorage.setItem('again', n + 1); } catch { /* not kept */ } return n < 4;
}
