// Asking the browser for 3D drawing. A tablet that has just been short of memory may say no once and yes a moment later, so ask more
// than once, in simpler ways, and for a new canvas too. If the answer stays no, find out why, so that the page can say what would help.
const pause = ms => new Promise(f => setTimeout(f, ms));
export async function ask3d(canvas, more = {}) {
  const plain = { antialias: false, depth: false, stencil: false, alpha: false, ...more }, ways = [{ ...plain, powerPreference: 'high-performance' }, plain, more, { antialias: true, depth: true, ...more }]; let why = '', n = 0;
  const ask = (c, w, kind = 'webgl2') => { n++; const heard = e => { why = e.statusMessage || why; }; c.addEventListener('webglcontextcreationerror', heard); try { const gl = c.getContext(kind, w); if (gl && !gl.isContextLost()) return gl; if (gl) why = 'lost at once'; } catch (e) { why = String(e && e.message || e); } finally { c.removeEventListener('webglcontextcreationerror', heard); } return null; };
  for (const wait of [0, 250, 700, 1500]) {
    if (wait) await pause(wait); for (const w of ways) { const gl = ask(canvas, w); if (gl) return { gl, canvas }; } if (!window.WebGL2RenderingContext) break;
    const c = canvas.cloneNode(false); for (const w of ways) { const gl = ask(c, w); if (gl) { canvas.replaceWith(c); return { gl, canvas: c }; } } // perhaps it is this one canvas that will not do
  }
  const old = !!window.WebGLRenderingContext && !!ask(document.createElement('canvas'), {}, 'webgl'); return { gl: null, canvas, ...reason(why, n, old) };
}
function reason(why, n, old) {
  const ua = navigator.userAgent, apple = /iPhone|iPad|iPod/.test(ua) || (/Mac/.test(navigator.platform) && navigator.maxTouchPoints > 1), it = /iPhone/.test(ua) ? 'iPhone' : 'iPad', os = +(ua.match(/OS (\d+)_/) || [])[1] || 0, has = k => k in window; let say, again = false;
  if (has('WebGL2RenderingContext')) { say = 'This browser would not start 3D drawing just now. Close its other tabs, then close the browser completely, open it again and come back here.'; again = true; }
  else if (has('WebGLRenderingContext') || (os && os < 15)) say = apple ? `This ${it} needs a newer system to play: version 15 or later. Look in Settings, General, Software Update.` : 'This browser is too old for the game’s 3D drawing (WebGL 2). An up-to-date Chrome, Safari, Edge or Firefox will run it.';
  else say = apple ? `3D drawing is switched off in this browser. On an ${it} that is usually Lockdown Mode, which you can turn off for this site alone: in Safari, open the page menu beside the address, then Website Settings.` : '3D drawing (WebGL) is switched off in this browser. Turn on graphics acceleration in its settings, then reload the page.';
  const about = [...ua.matchAll(/(?:OS|CriOS|FxiOS|EdgiOS|Version|Chrome|Firefox|Edg)[ /][\d._]+/g)].map(m => m[0].replaceAll('_', '.').replace('/', ' ')).join(', ');
  return { say, again, about: `${about}. Asked ${n} times. WebGL 2: ${has('WebGL2RenderingContext') ? 'known, refused' : 'missing'}. WebGL 1: ${old ? 'works' : has('WebGLRenderingContext') ? 'known, refused' : 'missing'}.${has('WebAssembly') ? '' : ' No WebAssembly.'}${has('indexedDB') ? '' : ' No storage.'} WebGPU: ${navigator.gpu ? 'yes' : 'no'}.${why ? ` ${why}` : ''}`.slice(0, 320) };
}
// The levels of detail, lightest first. If the last start never reached the title, or the device threw the pictures away,
// the memory was probably not enough: begin one level lower for a week
const LADDER = ['low', 'medium', 'tablet', 'high', 'ultra'], WEEK = 6048e5;
export const cautious = store => {
  const was = store.get('opening', null), now = Date.now(); let cap = store.get('cap', null); if (!cap || now - cap[1] > WEEK) cap = null;
  if (LADDER.includes(was)) { cap = [LADDER[Math.max(0, LADDER.indexOf(was) - 1)], now]; store.set('cap', cap); } store.set('opening', null);
  return tier => cap && LADDER.indexOf(cap[0]) < LADDER.indexOf(tier) ? cap[0] : tier;
};
