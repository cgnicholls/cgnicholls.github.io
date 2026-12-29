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
const json = (name, on) => bytes(name, on).then(b => JSON.parse(new TextDecoder().decode(b)));
async function image(name, on) {
  const b = await bytes(name, on), url = URL.createObjectURL(new Blob([b], { type: name.endsWith('png') ? 'image/png' : name.endsWith('webp') ? 'image/webp' : 'image/jpeg' }));
  const im = new Image(); im.decoding = 'async'; im.src = url; await im.decode(); URL.revokeObjectURL(url); return im;
}
let cv = null; function pixels(im, w = im.width, h = im.height) { cv ||= document.createElement('canvas'); if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } const g = cv.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' }); g.imageSmoothingQuality = 'high'; g.clearRect(0, 0, w, h); g.drawImage(im, 0, 0, w, h); return g.getImageData(0, 0, w, h).data; }
const setup = (t, { srgb = false, wrap = false, mips = true, aniso = 1 } = {}) => { t.flipY = false; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.wrapS = t.wrapT = wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.generateMipmaps = mips; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true; return t; };
function tex(im, o = {}) { if (o.max && im.width > o.max) { const c = document.createElement('canvas'); c.width = o.max; c.height = Math.round(im.height * o.max / im.width); const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(im, 0, 0, c.width, c.height); im = c; } return setup(new THREE.Texture(im), o); }
export const picture = async (name, o) => tex(await image(name), o); // one more picture, fetched when it is wanted
function withAlpha(im, mask, size, o) { const [w, h] = Array.isArray(size) ? size : [size, size], p = pixels(im, w, h).slice(), m = pixels(mask, w, h); for (let i = 3; i < p.length; i += 4) p[i] = m[i - 3]; const t = new THREE.DataTexture(new Uint8Array(p.buffer), w, h); t.format = THREE.RGBAFormat; return setup(t, o); }
function arrayTex(n, size, fill, o) { const N = size * size * 4, data = new Uint8Array(N * n); for (let i = 0; i < n; i++) fill(data, i * N, i); const t = new THREE.DataArrayTexture(data, size, size, n); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; setup(t, o); t.onUpdate = () => { t.image.data = null; t.onUpdate = null; }; return t; }
function geometry(m, buf) {
  const g = new THREE.BufferGeometry(), at = (T, o, n, k, norm) => new THREE.BufferAttribute(new T(buf, o, n * k), k, norm);
  const wide = (o, k, lo, st) => { const q = new Uint16Array(buf, o, m.v * k), f = new Float32Array(m.v * k); for (let i = 0; i < f.length; i++) f[i] = lo[i % k] + q[i] * st[i % k]; return new THREE.BufferAttribute(f, k); }; // stored as 16-bit fractions of the mesh's own box
  g.setAttribute('position', wide(m.p, 3, m.p0, m.p1)); g.setAttribute('normal', at(Int8Array, m.n, m.v, 4, true)); g.setAttribute('uv', wide(m.uv, 2, m.uv0, m.uv1)); g.setAttribute('color', at(Uint8Array, m.c, m.v, 4, true)); g.setAttribute('surf', at(Uint8Array, m.s, m.v, 4, false));
  g.setIndex(at(m.big ? Uint32Array : Uint16Array, m.ix, m.i, 1)); g.boundingBox = new THREE.Box3(new THREE.Vector3(...m.min), new THREE.Vector3(...m.max)); return g;
}
export async function load(q, progress, give = async () => { }) { // give: hand a picture to the chip and wait until it is there
  const man = A.man = await json('files.json'), lite = q.texSize < 1024, big = q.cardSize > 1024 && man.big || null, all = (lite ? man.bytesLite : man.bytes) + (big?.bytes || 0), alike = big ? new Map([...big.cards.map(i => [`c${String(i).padStart(2, '0')}.jpg`, `c${String(i).padStart(2, '0')}x.webp`]), ...big.masks.map(i => [`ca${i}.jpg`, `ca${i}x.jpg`])]) : new Map(), sf = lite ? 't' : 's'; let got = 0; const on = n => { got += n; progress(Math.min(1, got / all)); }, an = q.aniso, I = {}, jobs = [], im = n => jobs.push(image(n, on).then(x => { I[n] = x; }));
  for (const k of man.geo) { let m, b; jobs.push(Promise.all([json(k + '.json', on).then(x => { m = x; }), packed(k + '-data.json', on).then(x => { b = x; })]).then(() => { for (const n in m.meshes) A.geo[n] = geometry(m.meshes[n], b); Object.assign(A.man, { [k]: { ...m, meshes: null } }); })); }
  jobs.push(json('uni.json', on).then(x => { A.uniMan = x; }), packed('uni-data.json', on).then(x => { A.uniBuf = x; })); man.images.forEach(n => alike.has(n) ? jobs.push(image(alike.get(n), on).then(x => { I[n] = x; }, () => image(n, on).then(x => { I[n] = x; }))) : im(n)); /* the best level has the trees at twice the size */ for (let i = 0; i < man.surfaces; i++) for (const k of 'an') im(`${sf}${String(i).padStart(2, '0')}${k}.jpg`); await Promise.all(jobs);
  const L = q.texSize, two = i => String(i).padStart(2, '0'), T = A.tex;
  T.alb = arrayTex(man.surfaces, L, (d, o, i) => d.set(pixels(I[`${sf}${two(i)}a.jpg`], L, L), o), { srgb: true, wrap: true, aniso: an }); await give(T.alb, 'alb'); T.nrm = arrayTex(man.surfaces, L, (d, o, i) => d.set(pixels(I[`${sf}${two(i)}n.jpg`], L, L), o), { wrap: true, aniso: q.lite ? 1 : an }); await give(T.nrm, 'nrm');
  { const C = q.cardSize, n = man.cards.n, masks = []; for (let i = 0; i < Math.ceil(n / 3); i++) masks.push(pixels(I[`ca${i}.jpg`], C, C).slice()); await 0; T.cards = arrayTex(n, C, (d, o, i) => { const p = pixels(I[`c${two(i)}.jpg`], C, C), m = masks[i / 3 | 0], k = i % 3; d.set(p, o); for (let j = 0; j < C * C; j++) d[o + j * 4 + 3] = m[j * 4 + k]; }, { srgb: true, aniso: Math.min(2, an) }); } await give(T.cards, 'cards');
  T.leaves = withAlpha(I['leaves_a.jpg'], I['leaves_m.jpg'], L < 1024 ? [1024, 512] : [2048, 1024], { srgb: true, aniso: Math.min(4, an) }); await give(T.leaves, 'leaves'); T.hair = withAlpha(I['hair_a.jpg'], I['hair_m.jpg'], 1024, { aniso: Math.min(8, an * 2) }); await give(T.hair, 'hair');
  T.uniA = tex(I['uni_a.jpg'], { srgb: true, aniso: an, max: L < 1024 ? 1024 : 0 }); T.uniD = tex(I['uni_d.jpg'], {}); T.cook = tex(I['cookie.jpg'], { wrap: true, aniso: an }); T.sea = tex(I['sea.jpg'], { srgb: true, wrap: true, aniso: an }); T.sky = tex(I['sky_a.jpg'], {}); T.skyB = tex(I['sky_b.jpg'], {}); T.feather = tex(I['feather.jpg'], { aniso: Math.min(4, an) });
  for (const n of ['uniA', 'uniD', 'cook', 'sea', 'sky', 'skyB', 'feather']) await give(T[n], n); return A;
}
