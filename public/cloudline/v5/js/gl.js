// Asking the browser for 3D drawing. A tablet that has just been short of memory may say no once and yes a moment later, so ask more
// than once, and more simply each time. If the answer stays no, find out why, so that the page can say what would help.
const pause = ms => new Promise(f => setTimeout(f, ms));
export async function ask3d(canvas, more = {}) {
  const plain = { antialias: false, depth: false, stencil: false, alpha: false, ...more }, ways = [{ ...plain, powerPreference: 'high-performance' }, plain, more]; let why = '';
  canvas.addEventListener('webglcontextcreationerror', e => { why = e.statusMessage || why; });
  for (const wait of [0, 250, 700, 1500]) { if (wait) await pause(wait); for (const w of ways) { let gl = null; try { gl = canvas.getContext('webgl2', w); } catch (e) { why = String(e && e.message || e); } if (gl && !gl.isContextLost()) return { gl }; } if (!window.WebGL2RenderingContext) break; }
  return { gl: null, ...reason(why) };
}
function reason(why) {
  const ua = navigator.userAgent, apple = /iPhone|iPad|iPod/.test(ua) || (/Mac/.test(navigator.platform) && navigator.maxTouchPoints > 1), it = /iPhone/.test(ua) ? 'iPhone' : 'iPad', os = +(ua.match(/OS (\d+)_/) || [])[1] || 0; let say, again = false;
  if (window.WebGL2RenderingContext) { say = 'This browser would not start 3D drawing just now. Close its other tabs, then close the browser completely, open it again and come back here.'; again = true; }
  else if (window.WebGLRenderingContext || (os && os < 15)) say = apple ? `This ${it} needs a newer system to play: version 15 or later. Look in Settings, General, Software Update.` : 'This browser is too old for the game’s 3D drawing (WebGL 2). An up-to-date Chrome, Safari, Edge or Firefox will run it.';
  else say = apple ? `3D drawing is switched off in this browser. On an ${it} that is usually Lockdown Mode: look in Settings, Privacy & Security, Lockdown Mode, Configure Web Browsing.` : '3D drawing (WebGL) is switched off in this browser. Turn on graphics acceleration in its settings, then reload the page.';
  const about = [...ua.matchAll(/(?:OS|CriOS|FxiOS|EdgiOS|Version|Chrome|Firefox|Edg)[ /][\d._]+/g)].map(m => m[0].replaceAll('_', '.').replace('/', ' ')).join(', ');
  return { say, again, about: `${about}. WebGL ${window.WebGLRenderingContext ? 1 : 'none'}${window.WebGL2RenderingContext ? ' and 2' : ''}${why ? `. ${why}` : ''}`.slice(0, 240) };
}
// The levels of detail, lightest first. If the last start never reached the title, or the device threw the pictures away,
// the memory was probably not enough: begin one level lower for a week
const LADDER = ['low', 'medium', 'tablet', 'high', 'ultra'], WEEK = 6048e5;
export const cautious = store => {
  const was = store.get('opening', null), now = Date.now(); let cap = store.get('cap', null); if (!cap || now - cap[1] > WEEK) cap = null;
  if (LADDER.includes(was)) { cap = [LADDER[Math.max(0, LADDER.indexOf(was) - 1)], now]; store.set('cap', cap); } store.set('opening', null);
  return tier => cap && LADDER.indexOf(cap[0]) < LADDER.indexOf(tier) ? cap[0] : tier;
};
