// Loads every file the game needs and turns it into three.js objects.
import * as THREE from '../lib/three.module.min.js';
const BASE = new URL('../assets/', import.meta.url).href;
export const A = { tex: {}, geo: {}, man: null };

async function bytes(name, on) {
  const r = await fetch(BASE + name); if (!r.ok) throw new Error(name + ' ' + r.status);
  if (!r.body || !on) { const b = await r.arrayBuffer(); on && on(b.byteLength); return b; }
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; on(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out.buffer;
}
// model data is base64 inside .json: raw binary files are not served to everyone the page can be shared with
const packed = (name, on) => bytes(name, on).then(b => { const s = new TextDecoder().decode(b), a = s.indexOf(':"') + 2, t = atob(s.slice(a, s.lastIndexOf('"'))), o = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) o[i] = t.charCodeAt(i); return o.buffer; });
async function image(name, on) {
  const b = await bytes(name, on), url = URL.createObjectURL(new Blob([b], { type: name.endsWith('png') ? 'image/png' : name.endsWith('webp') ? 'image/webp' : 'image/jpeg' }));
  const im = new Image(); im.decoding = 'async'; im.src = url; await im.decode(); URL.revokeObjectURL(url); return im;
}
export function pixels(im, w = im.width, h = im.height, flip = false) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' });
  if (flip) { g.translate(0, h); g.scale(1, -1); } g.drawImage(im, 0, 0, w, h); return g.getImageData(0, 0, w, h).data;
}
function tex(im, { flip = true, srgb = false, wrap = false, mips = true, aniso = 1, max = 0 } = {}) {
  if (max && im.width > max) { const c = document.createElement('canvas'); c.width = max; c.height = Math.round(im.height * max / im.width); const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(im, 0, 0, c.width, c.height); im = c; }
  const t = new THREE.Texture(im); t.flipY = flip; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.wrapS = t.wrapT = wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  t.generateMipmaps = mips; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true; return t;
}
function arrayTex(ims, size, srgb, aniso, flip = true) {
  const n = ims.length, data = new Uint8Array(size * size * 4 * n); ims.forEach((im, i) => data.set(pixels(im, size, size, flip), size * size * 4 * i));
  const t = new THREE.DataArrayTexture(data, size, size, n); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true;
  t.onUpdate = () => { t.image.data = null; t.onUpdate = null; }; return t;
}
function geometry(m, buf) {
  const g = new THREE.BufferGeometry(), at = (T, o, n, k, norm) => new THREE.BufferAttribute(new T(buf, o, n * k), k, norm);
  g.setAttribute('position', at(Float32Array, m.p, m.v, 3)); g.setAttribute('normal', at(Int8Array, m.n, m.v, 4, true)); g.setAttribute('uv', at(Float32Array, m.uv, m.v, 2));
  g.setAttribute('uv1', at(Uint16Array, m.uv1, m.v, 2, true)); g.setAttribute('color', at(Uint8Array, m.c, m.v, 4, true)); g.setAttribute('surf', at(Uint8Array, m.s, m.v, 4, false));
  g.setIndex(at(m.big ? Uint32Array : Uint16Array, m.ix, m.i, 1)); g.boundingBox = new THREE.Box3(new THREE.Vector3(...m.min), new THREE.Vector3(...m.max)); return g;
}
export async function load(q, progress) {
  const man = A.man = JSON.parse(new TextDecoder().decode(await bytes('geo.json'))); let got = 0; const on = n => { got += n; progress(got / man.bytes); };
  const L = q.texSize, an = q.aniso, jobs = [];
  const I = {}, im = n => jobs.push(image(n, on).then(x => { I[n] = x; }));
  jobs.push(packed('geo-data.json', on).then(b => { for (const k in man.meshes) A.geo[k] = geometry(man.meshes[k], b); }));
  for (let i = 0; i < 16; i++) { const p = String(i).padStart(2, '0'); im(`t${p}a.jpg`); im(`t${p}n.jpg`); }
  for (const k in man.lm) im(`lm_${k}.jpg`);
  man.images.forEach(im);
  let rm; jobs.push(bytes('runner.json', on).then(b => { rm = JSON.parse(new TextDecoder().decode(b)); }), packed('runner-data.json', on).then(b => { A.runBuf = b; })); for (const k of ['run_body_a', 'run_body_n', 'run_head_a', 'run_head_n']) im(k + '.jpg');
  await Promise.all(jobs); A.runMan = rm; const lite = L < 1024 ? 1024 : 0; A.runT = { bodyA: tex(I['run_body_a.jpg'], { srgb: true, aniso: an, max: lite }), bodyN: tex(I['run_body_n.jpg'], { aniso: an, max: lite }), headA: tex(I['run_head_a.jpg'], { srgb: true, aniso: an }), headN: tex(I['run_head_n.jpg'], { aniso: an }) };
  const lay = k => Array.from({ length: 16 }, (_, i) => I[`t${String(i).padStart(2, '0')}${k}.jpg`]);
  A.tex.alb = arrayTex(lay('a'), L, true, an); await 0; A.tex.nrm = arrayTex(lay('n'), L, false, an); await 0;
  for (const k in man.lm) A.tex['lm_' + k] = tex(I[`lm_${k}.jpg`], { flip: false, mips: true });
  A.tex.env = arrayTex(['station', 'brick', 'tunnel', 'bridge'].map(k => I[`env_${k}.jpg`]), 512, false, 1, false); A.tex.env.generateMipmaps = false; A.tex.env.minFilter = THREE.LinearFilter; A.tex.env.wrapT = THREE.ClampToEdgeWrapping;
  { const [w, h, d] = man.volDims, px = pixels(I['vol.png']), W = w * d, out = new Uint8Array(w * h * d * 4);
    for (let z = 0; z < d; z++) for (let y = 0; y < h; y++) { const s = (y * W + z * w) * 4; out.set(px.subarray(s, s + w * 4), (z * h + y) * w * 4); }
    const t = A.tex.vol = new THREE.Data3DTexture(out, w, h, d); t.format = THREE.RGBAFormat; t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; t.wrapR = THREE.RepeatWrapping; t.unpackAlignment = 1; t.needsUpdate = true; }
  A.tex.roof = tex(I['roofmask.jpg'], { flip: false, aniso: an }); A.tex.sky = tex(I['sky.jpg'], { flip: true, mips: false });
  for (const [k, n, o] of [['signs', 'signs.png', { srgb: true, aniso: an }], ['decals', 'decals.jpg', { srgb: true, aniso: an }], ['posters', 'posters.jpg', { srgb: true, aniso: 4 }], ['inside', 'inside.jpg', { srgb: true, aniso: 2 }], ['driver', 'driver.png', { srgb: true }], ['people', 'people.png', { srgb: true }], ['facade', 'facade.jpg', { srgb: true, aniso: an }], ['facadeE', 'facade_e.jpg', { srgb: false, aniso: an }]]) if (I[n]) A.tex[k] = tex(I[n], o);
  return A;
}
