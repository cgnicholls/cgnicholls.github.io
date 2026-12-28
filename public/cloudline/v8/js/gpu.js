// Fewer messages to the graphics driver, for the same picture.
const LISTS = ['uniform1fv', 'uniform2fv', 'uniform3fv', 'uniform4fv', 'uniform1iv'];
export function thrifty(gl) {
  // The library sends every list of numbers again for every material it draws, though most have not changed since the last picture.
  // On a phone each one is a message to another process, so repeats stop here
  const sent = new WeakMap(); for (const name of LISTS) {
    const send = gl[name].bind(gl); gl[name] = (at, v) => { if (!at) return; const n = v.length, old = sent.get(at); if (old && old.length === n) { let i = 0; while (i < n && old[i] === v[i]) i++; if (i === n) return; for (; i < n; i++) old[i] = v[i]; } else sent.set(at, Float64Array.from(v)); send(at, v); };
  }
  // A value that is the same for a whole triangle is taken from its last corner. Apple's chips take it from the first, and there the browser
  // rewrites the shape for every draw to make up the difference. Any corner will do here, so ask for the first; if that cannot be had, do without
  const first = gl.getExtension('WEBGL_provoking_vertex'); if (first) first.provokingVertexWEBGL(first.FIRST_VERTEX_CONVENTION_WEBGL); return first ? 'flat' : '';
}
// told that part of a picture will not be looked at again, a phone's chip need not write it out to memory
// Browsers have had trouble with this before, so a device that may not cope is spared it: it saves a little time and changes nothing in the picture
export const spare = { it: false }, forget = (gl, part) => { if (!spare.it) gl.invalidateFramebuffer(gl.FRAMEBUFFER, [part]); };
