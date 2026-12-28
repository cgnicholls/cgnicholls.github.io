// The harbour: sky, water, ferries, jetty and furry passengers. The game (game.js) moves them.
import * as T from 'three';
const A = './assets/', V3 = T.Vector3, clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
export const SUN = new V3(.78, .62, -.30).normalize();
const N_LAYERS = 11;

export async function makeWorld(canvas, onProgress, opts = {}) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.12;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap; renderer.shadowMap.autoUpdate = false;
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(40, 1, .5, 220);
  let done = 0, total = 0; const tick = p => { total++; return p.then(x => (onProgress?.(++done / total), x)); };
  const json = n => tick(fetch(A + n + '.json').then(r => { if (!r.ok) throw Error(n); return r.json(); }));
  const tl = new T.TextureLoader(), pic = (n, o = {}) => tick(tl.loadAsync(A + n)).then(t => { if (o.srgb) t.colorSpace = T.SRGBColorSpace; if (o.tile) t.wrapS = t.wrapT = T.RepeatWrapping; t.flipY = !!o.flip; t.anisotropy = o.an ?? 4; return t; });
  const [sky, shore, waves, deckD, deckN, woodD, woodN, animals, boatG, boatL, jettyG, jettyL, ...rest] = await Promise.all([
    json('sky'), pic('shore.jpg', { srgb: 1, flip: 1 }), pic('waves.png', { tile: 1 }), pic('deck_d.jpg', { srgb: 1, tile: 1, an: 8 }), pic('deck_n.jpg', { tile: 1, an: 8 }), pic('wood_d.jpg', { srgb: 1, tile: 1 }), pic('wood_n.jpg', { tile: 1 }),
    json('animals'), json('boat'), pic('boat_light.jpg'), json('jetty'), pic('jetty_light.jpg'),
    ...['luggage', 'buoy', 'ring'].flatMap(n => [json(n), pic(n + '_col.jpg', { srgb: 1, flip: 1 })]), pic('island.webp', { srgb: 1, flip: 1 }).catch(() => null), ...['cloud_bank', 'cloud_wisp'].map(n => pic(n + '.webp', { flip: 1, an: 2 }).then(t => { t.wrapS = T.RepeatWrapping; return t; }))]);

  // ---------- light ----------
  { const b = new Uint8Array(bytes(sky.d)), n = sky.w * sky.h, f = new Uint16Array(n * 4), H = v => T.DataUtils.toHalfFloat(Math.min(v, 65000)); // half floats: iPads can't smooth full ones, and read them as black
    for (let i = 0; i < n; i++) { const e = 2 ** (b[i * 4 + 3] - 128) / 255; const y = sky.h - 1 - (i / sky.w | 0), k = (y * sky.w + i % sky.w) * 4; f[k] = H(b[i * 4] * e); f[k + 1] = H(b[i * 4 + 1] * e); f[k + 2] = H(b[i * 4 + 2] * e); f[k + 3] = H(1); }
    const t = new T.DataTexture(f, sky.w, sky.h, T.RGBAFormat, T.HalfFloatType); t.mapping = T.EquirectangularReflectionMapping; t.minFilter = t.magFilter = T.LinearFilter; t.colorSpace = T.LinearSRGBColorSpace; t.needsUpdate = true;
    const g = new T.PMREMGenerator(renderer); scene.environment = g.fromEquirectangular(t).texture; scene.environmentIntensity = 1.25; g.dispose(); }
  const sun = new T.DirectionalLight('#ffdcae', 3.5); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0006; sun.shadow.normalBias = .018; sun.shadow.radius = 3.5;
  scene.add(sun, sun.target);

  // ---------- solid things ----------
  const geo = g => { const G = new T.BufferGeometry(), a = (n, C, s, k, nm) => G.setAttribute(n, new T.BufferAttribute(new C(bytes(g[k])), s, nm));
    const q = new Int16Array(bytes(g.p)), p = new Float32Array(g.nv * 3); for (let i = 0; i < g.nv; i++) for (let j = 0; j < 3; j++) p[i * 3 + j] = q[i * 4 + j] / g.q; G.setAttribute('position', new T.BufferAttribute(p, 3));
    const m = new Int16Array(bytes(g.n)), nn = new Int16Array(g.nv * 3); for (let i = 0; i < g.nv; i++) for (let j = 0; j < 3; j++) nn[i * 3 + j] = m[i * 4 + j] * 1.09 | 0; G.setAttribute('normal', new T.BufferAttribute(nn, 3, true));
    a('uv1', Uint16Array, 2, 'l', true); const t = new Int16Array(bytes(g.t)), u = new Float32Array(t.length); for (let i = 0; i < t.length; i++) u[i] = t[i] / (g.ts || 2000); G.setAttribute('uv', new T.BufferAttribute(u, 2)); a('tint', Uint8Array, 4, 'c', true);
    G.setIndex(new T.BufferAttribute(new (g.w == 4 ? Uint32Array : Uint16Array)(bytes(g.i)), 1)); return G; };
  // Baked daylight is stored as a square root; the sun and moving shadows are added live.
  const baked = (m, L, o = {}) => { const U = { bakeL: { value: L }, paint: { value: o.paint || new T.Color('#fff') }, wn: { value: o.normal || null } };
    m.onBeforeCompile = s => { Object.assign(s.uniforms, U);
      s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 tint;attribute vec2 uv1;varying vec4 vT;varying vec2 vL,vU;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvT=tint;vL=uv1;vU=uv;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform sampler2D bakeL;uniform vec3 paint;uniform sampler2D wn;varying vec4 vT;varying vec2 vL,vU;')
        .replace('#include <map_fragment>', o.wood ? `float kd=vT.a;vec3 tc=pow(vT.rgb,vec3(2.2));vec4 wt=texture2D(map,vU);vec4 wq=texture2D(wn,vU);float isW=step(.25,kd)*step(kd,.75),isM=step(.75,kd);
          vec3 pc=mix(tc,paint,step(.97,min(min(vT.r,vT.g),vT.b)));diffuseColor.rgb=mix(pc,mix(vec3(dot(wt.rgb,vec3(.3,.6,.1))),wt.rgb,${o.sat || '1.'})*${o.wood},isW);if(isW>.5)diffuseColor.rgb*=mix(vec3(1.),tc*${o.tint || '2.2'},.8);` : '#include <map_fragment>')
        .replace('#include <roughnessmap_fragment>', o.wood ? `float roughnessFactor=mix(${o.rp || '.34'},clamp(wq.b*${o.rw || '.8'},.05,1.),isW);roughnessFactor=mix(roughnessFactor,.26,isM);` : '#include <roughnessmap_fragment>')
        .replace('#include <metalnessmap_fragment>', o.wood ? 'float metalnessFactor=isM;' : '#include <metalnessmap_fragment>')
        .replace('#include <normal_fragment_maps>', o.wood ? `if(isW>.5){vec2 s=(wq.xy*2.-1.)*${o.bump || '.8'};vec3 q0=dFdx(-vViewPosition),q1=dFdy(-vViewPosition);vec2 st0=dFdx(vU),st1=dFdy(vU);vec3 c1=cross(q1,normal),c0=cross(normal,q0);vec3 tt=c1*st0.x+c0*st1.x,bb=c1*st0.y+c0*st1.y;float mx=max(dot(tt,tt),dot(bb,bb));if(mx>0.)normal=normalize(normal*sqrt(max(1.-dot(s,s),.1))+(tt*s.x+bb*s.y)/sqrt(mx));}` : '')
        .replace('#include <lights_fragment_maps>', `#include <lights_fragment_maps>
          vec3 bl=${o.vert ? 'vT.rgb' : 'texture2D(bakeL,vL).rgb'};bl=bl*bl*2.;float occ=clamp(dot(bl,vec3(.4,.4,.2))*1.5,0.,1.);iblIrradiance=vec3(0.);irradiance=bl*PI*${o.amb || '1.35'};radiance*=mix(.12,1.,occ);`); };
    m.customProgramCacheKey = () => JSON.stringify(o.wood || 0) + (o.tint || '') + (o.amb || '') + (o.vert || ''); m.U = U; return m; };
  const std = o => new T.MeshStandardMaterial({ roughness: .6, ...o });
  const solid = (g, m, o = {}) => { const x = new T.Mesh(g, m); x.castShadow = o.cast ?? true; x.receiveShadow = true; return x; };
  const jetty = solid(geo(jettyG), baked(std({ map: deckD }), jettyL, { wood: '1.28', normal: deckN, tint: '2.35', rw: '.95', bump: '1.' }), { cast: false }); scene.add(jetty);
  const props = {}; ['luggage', 'buoy', 'ring'].forEach((n, i) => { const m = solid(geo(rest[i * 2]), baked(std({ map: rest[i * 2 + 1], roughness: n == 'ring' || n == 'buoy' ? .45 : .72}), null, { vert: 1 })); props[n] = m; scene.add(m); });
  props.ring.rotation.x = -.12;

  // ---------- ferries ----------
  const boatGeo = geo(boatG), flagG = new T.PlaneGeometry(.62, .4, 12, 4); flagG.translate(.33, 0, 0);
  const cushG = (() => { const p = [[0, .0], [.23, 0], [.262, .02], [.268, .045], [.25, .075], [.18, .09], [0, .094]].map(a => new T.Vector2(...a)); return new T.LatheGeometry(p, 30); })();
  const cushM = std({ color: '#c8323a', roughness: .82 }), spot = blob();
  function blob() { const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d'), r = g.createRadialGradient(32, 32, 4, 32, 32, 32); r.addColorStop(0, 'rgba(0,0,0,.62)'); r.addColorStop(.55, 'rgba(0,0,0,.34)'); r.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = r; g.fillRect(0, 0, 64, 64); return new T.CanvasTexture(c); }
  const seats = []; for (const [z, y] of [[-.42, .636], [.42, .346]]) for (let i = -2; i < 3; i++) seats.push(new V3(i * .88, y, z));
  const makeBoat = (paint, flag) => { const g = new T.Group(), hull = solid(boatGeo, baked(std({ map: woodD }), boatL, { wood: '2.1', sat: '.62', normal: woodN, paint: new T.Color(paint), tint: '1.9', rw: '.62', bump: '.5' })); g.add(hull);
    const f = new T.Mesh(flagG.clone(), std({ color: flag, side: 2, roughness: .8 })); f.position.set(2.41, 1.98, 0); f.castShadow = true; g.add(f);
    const cushions = new T.InstancedMesh(cushG, cushM, 10); cushions.receiveShadow = cushions.castShadow = true; cushions.count = 0; g.add(cushions);
    scene.add(g); return { g, f, hull, cushions, seats, home: new V3(), dx: 0, speed: 0, setCushions(ix) { const m = new T.Matrix4(); ix.forEach((s, i) => cushions.setMatrixAt(i, m.makeTranslation(seats[s].x, seats[s].y, seats[s].z))); cushions.count = ix.length; cushions.instanceMatrix.needsUpdate = true; } }; };
  const boats = [makeBoat('#0f6b73', '#f2b632'), makeBoat('#c2402f', '#2b7ea3')];
  // a striped blind on the first ferry, for the quick look game: set(0) is rolled up, set(1) is right down
  { const c = document.createElement('canvas'); c.width = 1024; c.height = 256; const g = c.getContext('2d'), n = 11, w = 1024 / n; for (let i = 0; i < n; i++) { g.fillStyle = i % 2 ? '#fbf0d8' : '#cf3d2f'; g.fillRect(i * w, 0, w + 1, 256); const q = g.createLinearGradient(i * w, 0, (i + 1) * w, 0); q.addColorStop(0, 'rgba(60,20,10,.22)'); q.addColorStop(.3, 'rgba(255,255,255,.10)'); q.addColorStop(1, 'rgba(60,20,10,.16)'); g.fillStyle = q; g.fillRect(i * w, 0, w + 1, 256); } g.strokeStyle = 'rgba(90,60,30,.10)'; for (let y = 0; y < 256; y += 3) { g.beginPath(); g.moveTo(0, y); g.lineTo(1024, y); g.stroke(); }
    const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; const B = new T.Group(), top = 2.62, H = 2.06, X = 4.62, brass = std({ color: '#c79a4b', roughness: .35, metalness: .7 }), oak = std({ map: woodD, roughness: .7 }), cloth = new T.Mesh(new T.PlaneGeometry(X - .12, 1).translate(0, -.5, 0), std({ map: t, roughness: .9, side: 2 })), roll = new T.Mesh(new T.CylinderGeometry(.1, .1, X - .1, 20).rotateZ(Math.PI / 2), std({ map: t, roughness: .9 })), bar = new T.Mesh(new T.CylinderGeometry(.035, .035, X - .04, 12).rotateZ(Math.PI / 2), oak);
    for (const s of [-1, 1]) { const p = new T.Mesh(new T.CylinderGeometry(.04, .045, 2.35, 14), oak), k = new T.Mesh(new T.SphereGeometry(.075, 16, 12), brass); p.position.set(s * X / 2, top - 1.17, .98); k.position.set(s * X / 2, top + .08, .98); p.castShadow = true; B.add(p, k); }
    roll.position.set(0, top, .98); cloth.position.set(0, top, 1.05); B.add(roll, cloth, bar); B.visible = false; boats[0].g.add(B); boats[0].blind = { g: B, v: 0, set(v) { this.v = v; const y = Math.max(.02, H * v); cloth.scale.y = y; cloth.visible = v > .01; bar.position.set(0, top - y, 1.05); roll.scale.set(1, 1.35 - .5 * v, 1.35 - .5 * v); } }; boats[0].blind.set(1); }

  // ---------- passengers ----------
  const CAP = 24, kinds = Object.keys(animals), herd = {}, jackets = { rabbit: '#e9542b', fox: '#1f7f8c', bear: '#f0b429', penguin: '#e9542b', panda: '#d8405a', cat: '#2f6db0', duck: '#d8405a', koala: '#f0b429' };
  const furTime = { value: 0 };
  for (const k of kinds) { const a = animals[k], g = o => { const G = new T.BufferGeometry(), q = new Int16Array(bytes(o.p)), p = new Float32Array(q.length); for (let i = 0; i < q.length; i++) p[i] = q[i] / 20000; G.setAttribute('position', new T.BufferAttribute(p, 3)); G.setAttribute('normal', new T.BufferAttribute(new Int8Array(bytes(o.n)), 4, true)); G.setAttribute('tint', new T.BufferAttribute(new Uint8Array(bytes(o.c)), 4, true)); G.setAttribute('shade', new T.BufferAttribute(new Uint8Array(bytes(o.a)), 4, true)); G.setIndex(new T.BufferAttribute(new Uint16Array(bytes(o.i)), 1)); return G; };
    const skin = g(a.fur), coat = g(a.coat), shells = new T.BufferGeometry(); // the same skin repeated outwards, cut into strands
    { const n = a.coat.nv, m = N_LAYERS, order = [...Array(m).keys()].sort((x, y) => y % 2 - x % 2 || x - y); shells.half = Math.floor(m / 2); for (const [nm, C, s, nr] of [['position', Float32Array, 3, false], ['normal', Int8Array, 4, true], ['tint', Uint8Array, 4, true], ['shade', Uint8Array, 4, true]]) { const src = coat.attributes[nm].array, d = new C(src.length * m); for (let l = 0; l < m; l++) d.set(src, l * src.length); if (nm == 'shade') for (let l = 0; l < m; l++) for (let i = 0; i < n; i++) d[(l * n + i) * 4 + 1] = Math.round((l + 1) / m * 255); shells.setAttribute(nm, new T.BufferAttribute(d, s, nr)); }
      const ix = coat.index.array, I = new Uint32Array(ix.length * m); for (let l = 0; l < m; l++) for (let i = 0; i < ix.length; i++) I[l * ix.length + i] = ix[i] + order[l] * n; shells.setDrawRange(0, Infinity); shells.setIndex(new T.BufferAttribute(I, 1)); }
    const furM = shell => { const m = new T.MeshStandardMaterial({ roughness: .92 }); m.onBeforeCompile = s => { s.uniforms.uT = furTime;
        s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 tint,shade;varying vec4 vT,vS;varying vec3 vP;').replace('#include <begin_vertex>', `vec3 transformed=position;vT=tint;vS=shade;vP=position;
          ${shell ? 'float L=.046*tint.a*1.6;float h=shade.g;vec3 comb=vec3(sin(position.y*23.+position.x*17.)*.18,-.55,sin(position.x*31.)*.12);transformed+=(normal.xyz+comb*h)*L*h*(tint.a>.02?1.:0.);' : ''}`);
        s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec4 vT,vS;varying vec3 vP;float h3(vec3 p);float vn(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);vec2 e=vec2(0.,1.);return mix(mix(mix(h3(i),h3(i+e.yxx),f.x),mix(h3(i+e.xyx),h3(i+e.yyx),f.x),f.y),mix(mix(h3(i+e.xxy),h3(i+e.yxy),f.x),mix(h3(i+e.xyy),h3(i+e.yyy),f.x),f.y),f.z);}float h3(vec3 p){p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.x+p.y)*p.z);}`)
          .replace('#include <map_fragment>', `vec3 c=pow(vT.rgb,vec3(2.2));float n1=vn(vP*vec3(46.,20.,46.)),n2=vn(vP*vec3(95.,40.,95.));${shell ? `if(vT.a<.03)discard;vec3 q=vP*vec3(158.,120.,158.)+n1*.8;vec3 id=floor(q);float r=h3(id);vec3 f=fract(q)-.5;float len=.45+.55*r;if(vS.g>len||dot(f,f)>mix(.62,.10,vS.g/len))discard;c*=mix(.5,1.2,vS.g)*(.8+.42*r);` : 'c*=mix(1.,.62,step(.03,vT.a));'}c*=(.74+.34*n1)*(.80+.40*n2)*${k == 'duck' ? 'vec3(1.42,1.22,1.)' : k == 'penguin' ? '1.' : '1.12'};diffuseColor.rgb=c;`)
          .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>\nfloat ao=vS.r*vS.r;reflectedLight.indirectDiffuse*=ao;reflectedLight.indirectSpecular*=ao*.35;reflectedLight.directDiffuse*=mix(.55,1.,ao);
            vec3 vv=normalize(vViewPosition);float rim=pow(1.-clamp(dot(normal,vv),0.,1.),2.5);reflectedLight.directDiffuse+=diffuseColor.rgb*rim*ao*vec3(1.,.82,.6)*.38;`); };
      m.customProgramCacheKey = () => 'fur' + shell + k; return m; };
    const eyeM = new T.MeshStandardMaterial({ roughness: .06, envMapIntensity: .35 }); eyeM.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\nattribute vec4 tint;attribute float blink;varying vec4 vT;`).replace('#include <begin_vertex>', `vec3 transformed=position;vT=tint;if(tint.a>.5)transformed.y=mix(position.y,${a.eyes.ey.toFixed(3)},blink*.94);`); s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec4 vT;').replace('#include <map_fragment>', 'diffuseColor.rgb=pow(vT.rgb,vec3(2.2));').replace('#include <roughnessmap_fragment>', 'float roughnessFactor=mix(.42,.12,step(.5,vT.a));').replace('#include <opaque_fragment>', 'if(vT.a>.5){vec3 q=normalize(normal);outgoingLight+=vec3(1.,.97,.9)*(smoothstep(.93,.97,dot(q,normalize(vec3(-.34,.42,.84))))*.95);}\n#include <opaque_fragment>'); }; eyeM.customProgramCacheKey = () => 'eye' + a.eyes.ey;
    const jacM = new T.MeshStandardMaterial({ roughness: .55, color: jackets[k] }); jacM.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 tint,shade;varying vec4 vT,vS;varying vec3 vP;').replace('#include <begin_vertex>', 'vec3 transformed=position;vT=tint;vS=shade;vP=position;'); s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec4 vT,vS;varying vec3 vP;').replace('#include <map_fragment>', 'diffuseColor.rgb=mix(diffuseColor.rgb*1.25,vec3(.9,.88,.8),smoothstep(.026,.021,abs(vP.y-.335)));float w=sin(vP.x*260.)*sin(vP.y*260.);diffuseColor.rgb*=.95+.07*w;').replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\nreflectedLight.indirectDiffuse*=vS.r;reflectedLight.indirectSpecular*=vS.r*.6;'); }; jacM.customProgramCacheKey = () => 'jac';
    const E = g(a.eyes); E.setAttribute('blink', new T.InstancedBufferAttribute(new Float32Array(CAP), 1));
    const im = (G, M, cast) => { const x = new T.InstancedMesh(G, M, CAP); x.count = 0; x.frustumCulled = false; x.castShadow = cast; x.receiveShadow = false; scene.add(x); return x; };
    const h = herd[k] = { skin: im(skin, furM(0), true), fur: im(shells, furM(1), false), jacket: im(g(a.jacket), jacM, true), eyes: im(E, eyeM, false) }; h.fur.layers.set(1); }
  cam.layers.enable(1);
  const spots = new T.InstancedMesh(new T.PlaneGeometry(.95, .8).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ map: spot, transparent: true, depthWrite: false, toneMapped: false }), 48); spots.count = 0; spots.frustumCulled = false; spots.renderOrder = 2; scene.add(spots);

  // ---------- far shore, island ----------
  const BZ = -74, BW = 128, bh = BW * shore.image.height / shore.image.width, waterV = (.515 - .4985) / (.515 - .22);
  // the photo carries on past each edge as its own mirror image, for very wide windows
  shore.wrapS = T.MirroredRepeatWrapping; shore.repeat.x = 3; shore.offset.x = -1; shore.needsUpdate = true;
  const back = new T.Mesh(new T.PlaneGeometry(BW * 3, bh), new T.MeshBasicMaterial({ map: shore, toneMapped: false, fog: false, color: new T.Color(1.16, 1.03, .92) })); back.position.set(-3, bh / 2 - bh * waterV, BZ); scene.add(back); scene.background = new T.Color(0.417,0.481,0.626); // sky above the photo, seen in steep reflections

  const isl = rest[6]; let island = null; if (isl) { const w = 19.6, h = w * isl.image.height / isl.image.width; island = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ map: isl, transparent: true, toneMapped: false, alphaTest: .02 })); island.position.set(9, h / 2 - .16, -34); scene.add(island); }

  // ---------- harbour lights ----------
  const NB = 20, bulbs = new T.InstancedMesh(new T.SphereGeometry(.115, 16, 12).scale(1, 1.22, 1), new T.MeshStandardMaterial({ roughness: .12, metalness: 0, emissive: '#ffffff' }), NB), caps = new T.InstancedMesh(new T.CylinderGeometry(.05, .06, .12, 12), std({ color: '#22252a', roughness: .5 }), NB);
  bulbs.instanceColor = new T.InstancedBufferAttribute(new Float32Array(NB * 3), 3); bulbs.material.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <emissivemap_fragment>', 'totalEmissiveRadiance=vColor*vColor*1.;').replace('#include <color_fragment>', 'diffuseColor.rgb=mix(vec3(.30,.30,.28),vColor*.45,step(1.,max(vColor.r,max(vColor.g,vColor.b))));'); };
  bulbs.frustumCulled = caps.frustumCulled = false; const wireG = new T.BufferGeometry(), wire = new T.Mesh(wireG, std({ color: '#1b1d20' })); wire.frustumCulled = false;
  const glowT = (() => { const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d'), r = g.createRadialGradient(64, 64, 2, 64, 64, 64); r.addColorStop(0, 'rgba(255,214,140,.95)'); r.addColorStop(.2, 'rgba(255,180,90,.38)'); r.addColorStop(1, 'rgba(255,150,60,0)'); g.fillStyle = r; g.fillRect(0, 0, 128, 128); return new T.CanvasTexture(c); })();
  const glows = [...Array(NB)].map(() => { const s = new T.Sprite(new T.SpriteMaterial({ map: glowT, blending: T.AdditiveBlending, transparent: true, depthWrite: false, toneMapped: false, opacity: 0 })); s.scale.setScalar(1.15); scene.add(s); return s; });
  const posts = [0, 1].map(() => { const p = new T.Mesh(new T.CylinderGeometry(.085, .12, 7.4, 16), std({ map: deckD, roughness: .9 })); p.castShadow = true; scene.add(p); return p; }); scene.add(bulbs, caps, wire);
  const lit = new Float32Array(NB), litTo = new Float32Array(NB), hue = [[2.1, 1.55, .85], [2.2, .75, .7], [.7, 1.9, 1.2], [.7, 1.2, 2.3], [2., .8, 2.]], pass = new Uint8Array(NB);
  const strungAt = (t, w, y, z) => new V3(-w + 2 * w * t, y - .62 * (1 - (((t * 2) % 1) * 2 - 1) ** 2), z);
  function hangLights(w, y, z) { const pts = []; for (let i = 0; i <= 80; i++) pts.push(strungAt(i / 80 * .99999, w, y, z)); wire.geometry.dispose(); wire.geometry = new T.TubeGeometry(new T.CatmullRomCurve3(pts), 160, .017, 5); const m = new T.Matrix4();
    for (let i = 0; i < NB; i++) { const p = strungAt((i + .5) / NB, w, y, z); bulbs.setMatrixAt(i, m.makeTranslation(p.x, p.y - .23, p.z)); caps.setMatrixAt(i, m.makeTranslation(p.x, p.y - .07, p.z)); glows[i].position.set(p.x, p.y - .23, p.z + .12); } bulbs.instanceMatrix.needsUpdate = caps.instanceMatrix.needsUpdate = true; posts[0].position.set(-w, y - 3.5, z); posts[1].position.set(w, y - 3.5, z); }

  // ---------- water ----------
  const rt = new T.WebGLRenderTarget(8, 8, { type: T.HalfFloatType, samples: 0 }), mir = new T.PerspectiveCamera(), texM = new T.Matrix4();
  const W = { rf: { value: rt.texture }, wv: { value: waves }, tM: { value: texM }, t: { value: 0 }, eye: { value: new V3() }, sun: { value: SUN }, b0: { value: new T.Vector4() }, b1: { value: new T.Vector4() }, mist: { value: 0 } };
  const water = new T.Mesh(new T.PlaneGeometry(260, 130, 1, 1).rotateX(-Math.PI / 2).translate(0, 0, -30), new T.ShaderMaterial({ uniforms: W, vertexShader: 'varying vec3 P;varying vec4 S;uniform mat4 tM;void main(){vec4 w=modelMatrix*vec4(position,1.);P=w.xyz;S=tM*w;gl_Position=projectionMatrix*viewMatrix*w;}',
    fragmentShader: `varying vec3 P;varying vec4 S;uniform sampler2D rf,wv;uniform float t;uniform vec3 eye,sun;uniform vec4 b0,b1;
    vec2 wav(vec2 p){return texture2D(wv,p).rg*2.-1.;}
    float hull(vec4 b,vec2 p,out vec2 d){vec2 q=p-b.xy;vec2 e=vec2(clamp(q.x,-2.2,2.2),0.);d=q-e;float r=length(d);d/=max(r,.001);return r-.98;}
    void main(){vec2 p=P.xz;float dist=length(eye-P);vec2 s=wav(p*.052+vec2(t*.011,t*.007))*.9+wav(p.yx*.13+vec2(-t*.017,t*.013))*.7+wav(p*.31+vec2(t*.03,-t*.024))*.42;s*=.135*mix(1.,.45,smoothstep(20.,70.,dist));
      float dark=1.,foam=0.;for(int i=0;i<2;i++){vec4 b=i==0?b0:b1;vec2 d;float r=hull(b,p,d);s+=d*sin(r*9.-t*3.2)*.05*exp(-max(r,0.)*1.5);dark*=mix(.42,1.,smoothstep(-.05,.9,r));float n=wav(p*.7+t*.02).x;foam+=(1.-smoothstep(.0,.16+.10*n,r))*step(0.,r+.2)*.28;
        float v=abs(b.z);vec2 q=p-b.xy;float bx=-sign(b.z)*q.x;float wk=smoothstep(2.6,3.4,bx)*(1.-smoothstep(3.4,13.,bx))*smoothstep(.55+bx*.16,.1,abs(q.y))*min(1.,v*.35);foam+=wk*(.32+.5*max(0.,wav(p*.9+vec2(t*.1,0.)).x));}
      vec3 N=normalize(vec3(-s.x,1.,-s.y)),V=normalize(eye-P);vec2 uv=S.xy/S.w+vec2(N.x,-abs(N.z)*.9)*.62*(6./(dist*.55+3.))*mix(.35,1.,dark)*mix(.25,1.,smoothstep(1.6,-5.,p.y));uv=clamp(uv,.002,.998);
      vec3 r=texture2D(rf,uv).rgb;float f=.03+.97*pow(1.-max(dot(N,V),0.),5.);f=clamp(f*1.25+.05,0.,.9);
      vec3 deep=mix(vec3(.012,.082,.092),vec3(.035,.17,.17),smoothstep(-.3,.5,s.x*3.+s.y*3.));deep*=dark;vec3 c=mix(deep,r,f*mix(.8,1.,dark));
      vec3 h=normalize(V+sun);float sp=pow(max(dot(normalize(vec3(-s.x*1.9,1.,-s.y*1.9)),h),0.),420.);c+=vec3(1.,.83,.58)*sp*5.*dark;c=mix(c,vec3(.86,.9,.88),clamp(foam,0.,.75));c*=mix(1.,.10,smoothstep(1.45,1.75,p.y));
      gl_FragColor=vec4(c,1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }` })); scene.add(water);
  water.material.toneMapped = true;
  const clipP = new T.Plane(), cp = new T.Vector4(), qv = new T.Vector4();
  function mirror() { mir.fov = cam.fov; mir.aspect = cam.aspect; mir.near = cam.near; mir.far = cam.far; mir.position.set(cam.position.x, -cam.position.y, cam.position.z); mir.up.set(0, -1, 0); const d = new V3(); cam.getWorldDirection(d); d.y *= -1; mir.up.set(0, 1, 0); mir.lookAt(mir.position.clone().add(d)); mir.projectionMatrix.copy(cam.projectionMatrix); mir.updateMatrixWorld(); mir.matrixWorldInverse.copy(mir.matrixWorld).invert();
    texM.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1).multiply(mir.projectionMatrix).multiply(mir.matrixWorldInverse);
    clipP.set(new V3(0, 1, 0), .02).applyMatrix4(mir.matrixWorldInverse); cp.set(clipP.normal.x, clipP.normal.y, clipP.normal.z, clipP.constant); const e = mir.projectionMatrix.elements; qv.set((Math.sign(cp.x) + e[8]) / e[0], (Math.sign(cp.y) + e[9]) / e[5], -1, (1 + e[10]) / e[14]); cp.multiplyScalar(2 / cp.dot(qv)); e[2] = cp.x; e[6] = cp.y; e[10] = cp.z + 1; e[14] = cp.w;
    const away = [water, spots, jetty, props.luggage, props.ring, ...banks], was = away.map(o => o.visible); away.forEach(o => o.visible = false); const tm = renderer.toneMapping; renderer.toneMapping = T.NoToneMapping; const su = renderer.shadowMap.needsUpdate; renderer.shadowMap.needsUpdate = false; back.material.color.setRGB(.9, .76, .66); renderer.setRenderTarget(rt); renderer.clear(); renderer.render(scene, mir); renderer.setRenderTarget(null); back.material.color.setRGB(1.16, 1.03, .92); renderer.toneMapping = tm; renderer.shadowMap.needsUpdate = su; away.forEach((o, i) => o.visible = was[i]); }

  // ---------- funnel steam and mist ----------
  const cloud = al => { const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d'); for (let i = 0; i < 46; i++) { const a = i * 2.4, r = 30 * Math.sqrt(i / 46), x = 64 + r * Math.cos(a), y = 64 + r * Math.sin(a), q = 14 + (i * 37 % 13), G = g.createRadialGradient(x, y, 0, x, y, q); G.addColorStop(0, `rgba(255,255,255,${al})`); G.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = G; g.fillRect(0, 0, 128, 128); } return new T.CanvasTexture(c); }, puffT = cloud(.16), fogT = cloud(.34);
  const puffs = [...Array(26)].map(() => { const s = new T.Sprite(new T.SpriteMaterial({ map: puffT, transparent: true, depthWrite: false, opacity: 0, toneMapped: false, color: '#fff6ea' })); s.visible = false; scene.add(s); return { s, a: 9, v: new V3() }; }); let pi = 0;
  const puff = (p, big = 1) => { const q = puffs[pi++ % puffs.length]; q.a = 0; q.big = big; q.s.visible = true; q.s.position.copy(p); q.v.set(.12 + Math.random() * .12, .55 + Math.random() * .2, -.05); };
  // Banks of rendered cloud standing one behind another. Each picture is carried along two overlapping flows, so it billows without ever jumping back.
  const mist = { v: 0, to: 0 }, bankG = new T.PlaneGeometry(1, 1).translate(0, .5, 0), banks = [...Array(6)].map((_, i) => { const m = new T.Mesh(bankG, new T.ShaderMaterial({ transparent: true, depthWrite: false, premultipliedAlpha: true, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor,
    uniforms: { map: { value: null }, t: { value: 0 }, v: { value: 0 }, size: { value: new T.Vector2(1, 1) }, off: { value: 0 }, run: { value: .01 }, foot: { value: new T.Vector2(-9, -8) }, haze: { value: new T.Vector4(.8, .8, .84, 0) } },
    vertexShader: 'varying vec2 U;varying vec3 P;uniform vec2 size;uniform float off;void main(){vec4 w=modelMatrix*vec4(position,1.);P=w.xyz;U=vec2(position.x*size.x+off,position.y*size.y);gl_Position=projectionMatrix*viewMatrix*w;}',
    fragmentShader: `varying vec2 U;varying vec3 P;uniform sampler2D map;uniform float t,v,run;uniform vec2 foot;uniform vec4 haze;
    vec2 curl(vec2 p){return vec2(sin(p.y*9.+t*.11)+.6*cos(p.x*12.566-p.y*13.+t*.07),sin(p.x*12.566+t*.09)+.6*cos(p.x*18.85+p.y*8.-t*.13));}
    vec4 pick(vec2 u){vec4 c=texture2D(map,u);c.rgb*=c.a;return c;}
    void main(){vec2 u=U+vec2(t*run,0.);vec2 f=curl(u)*.011+vec2(0.,-.016);float a=fract(t*.075),b=fract(a+.5);
      vec4 c=mix(pick(u+f*(a-.5)*2.),pick(u+f*(b-.5)*2.+vec2(0.,.0)),abs(a*2.-1.));
      float low=texture2D(map,vec2(u.x*2.3+.17,.33+.06*sin(u.x*12.566)),4.).r;low=smoothstep(.62,.86,low);float lump=texture2D(map,u*vec2(2.,1.)+vec2(.31,-.12),4.5).r,cut=v*2.1-(.75*u.y+1.1*(1.-lump)); // grows from the water up, a billow at a time
      c*=smoothstep(0.,.42,cut)*smoothstep(foot.x,foot.y,P.y-(foot.y-foot.x)*(1.1*(1.-low)+.3*sin(P.x*1.7+t*.15)))*smoothstep(1.,.93,U.y);
      c.rgb=mix(c.rgb,haze.rgb*c.a,haze.a);c.rgb=mix(c.rgb,vec3(.82,.81,.86)*c.a,.25*smoothstep(.42,.0,U.y));float l=c.a>.001?c.g/c.a:0.;c.rgb*=mix(vec3(.965,.97,1.),vec3(1.012,.995,.965),smoothstep(.72,.96,l));gl_FragColor=c;}` })); m.renderOrder = 4 + i; m.visible = false; m.frustumCulled = false; scene.add(m); return m; });
  let lean = false; function setBanks(L) { banks.forEach((m, i) => { const b = L[i], q = m.material.uniforms; m.on = !!b && !(lean && !i); if (!b) return; const tex = b.wisp ? rest[8] : rest[7], w = 60, h = 4 * b.s; m.scale.set(w, h, 1); m.position.set(0, b.y, b.z); q.map.value = tex; q.size.value.set(w / (9 * b.s), 1); q.off.value = b.off; q.run.value = b.run; q.foot.value.set(...(b.foot || [-9, -8])); q.haze.value.w = b.haze || 0; }); }


  // ---------- frame ----------
  const M = new T.Matrix4(), Q = new T.Quaternion(), EU = new T.Euler(), PP = new V3(), SC = new V3(), folk = new Set(); let time = 0, bw = 2, bh2 = 2, layout = null;
  function setLayout(L, w, h, ratio) { layout = L; renderer.setPixelRatio(ratio); renderer.setSize(w, h, false); bw = w; bh2 = h; rt.setSize(Math.round(w * ratio * .5), Math.round(h * ratio * .5)); cam.aspect = w / h; cam.fov = L.fov; cam.position.set(...L.cam); cam.rotation.set(0, 0, 0); cam.lookAt(...L.look); if (L.shift) cam.setViewOffset(w, h, 0, L.shift * h, w, h); else cam.clearViewOffset(); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    boats.forEach((b, i) => b.home.set(...L.boats[i])); jetty.position.set(0, 0, L.jetty || 0); for (const k in L.props) { const p = L.props[k]; props[k].visible = !!p; if (p) { props[k].position.set(p[0], p[1], p[2]); props[k].rotation.y = p[3] || 0; } } hangLights(...L.lights); setBanks(L.mist);
    const S = L.span; sun.position.copy(SUN).multiplyScalar(40).add(new V3(0, 0, L.sunZ || 0)); sun.target.position.set(0, 0, L.sunZ || 0); const c = sun.shadow.camera; c.left = -S; c.right = S; c.top = S * .72; c.bottom = -S * .72; c.near = 10; c.far = 75; c.updateProjectionMatrix(); if (island) { const k = L.isle[1], hh = island.geometry.parameters.height; island.scale.setScalar(k); island.position.set(L.isle[0], (hh / 2 - .16) * k, -34); } jetty.position.x = L.jettyX || 0; }
  function place(p) { const h = herd[p.kind], i = h.n++; PP.set(p.pos.x, p.pos.y, p.pos.z); if (p.boat) { p.boat.g.updateMatrixWorld(); PP.applyMatrix4(p.boat.g.matrixWorld); } const s = p.size ?? 1, q = p.squash || 0; EU.set(p.lean || 0, p.yaw || 0, (p.roll || 0) + (p.boat ? p.boat.g.rotation.z : 0)); Q.setFromEuler(EU); const br = 1 + .008 * Math.sin(time * 2.2 + p.phase); M.compose(PP, Q, SC.set(s * (1 + q * .5), s * br * (1 - q), s * (1 + q * .5)));
    h.skin.setMatrixAt(i, M); h.fur.setMatrixAt(i, M); h.jacket.setMatrixAt(i, M); h.eyes.setMatrixAt(i, M); h.eyes.geometry.attributes.blink.setX(i, p.blink || 0);
    if (spots.count < 48 && (p.air || 0) < .9) { M.compose(new V3(PP.x, (p.floor ?? PP.y) + .012, PP.z), new T.Quaternion(), SC.setScalar(s * (1 - (p.air || 0)))); spots.setMatrixAt(spots.count++, M); } }
  function frame(dt) { time += dt; W.t.value = time;
    boats.forEach((b, i) => { const g = b.g, y = Math.sin(time * 1.1 + i * 2) * .018 + Math.sin(time * .7 + i) * .012 + (b.dip || 0); g.position.set(b.home.x + b.dx, y, b.home.z); g.rotation.set(Math.sin(time * .9 + i * 1.3) * .008, 0, Math.sin(time * .8 + i * 2.1) * .009 + clamp(b.speed * .004, -.03, .03)); W['b' + i].value.set(g.position.x, g.position.z, b.speed, 0);
      const a = b.f.geometry.attributes.position; for (let k = 0; k < a.count; k++) { const x = a.getX(k); a.setZ(k, Math.sin(x * 9 - time * 6 + i) * .06 * x * 1.6); } a.needsUpdate = true; });
    for (const k of kinds) herd[k].n = 0; spots.count = 0; for (const p of folk) if (!p.hidden) { p.nextBlink ??= time + Math.random() * 5; const d = time - p.nextBlink; p.blink = d > 0 && d < .16 ? Math.sin(d / .16 * Math.PI) : 0; if (d > .2) p.nextBlink = time + 2 + Math.random() * 4; place(p); }
    for (const k of kinds) { const h = herd[k]; for (const x of [h.skin, h.fur, h.jacket, h.eyes]) { x.count = h.n; x.visible = h.n > 0; x.instanceMatrix.needsUpdate = true; } h.eyes.geometry.attributes.blink.needsUpdate = true; } spots.instanceMatrix.needsUpdate = true;
    for (let i = 0; i < NB; i++) { lit[i] += (litTo[i] - lit[i]) * Math.min(1, dt * 3); const f = lit[i] * (.94 + .06 * Math.sin(time * 3 + i * 5)); bulbs.setColorAt(i, new T.Color(.12 + hue[pass[i]][0] * f, .11 + hue[pass[i]][1] * f, .1 + hue[pass[i]][2] * f)); glows[i].material.opacity = f * .85; glows[i].visible = f > .02; } bulbs.instanceColor.needsUpdate = true;
    for (const q of puffs) if (q.s.visible) { q.a += dt; const k = q.a / 2.6; if (k > 1) { q.s.visible = false; continue; } q.s.position.addScaledVector(q.v, dt); q.s.scale.setScalar(q.big * (.25 + k * 1.1)); q.s.material.opacity = .85 * (1 - k) * Math.min(1, k * 8); }
    mist.v += (mist.to - mist.v) * Math.min(1, dt * 2.6); banks.forEach((m, i) => { m.visible = m.on && mist.v > .01; if (!m.visible) return; const q = m.material.uniforms; q.t.value = time; q.v.value = clamp(mist.v * 1.12 - .03 * i); });
    renderer.shadowMap.needsUpdate = true; mirror(); renderer.render(scene, cam); }
  const screen = v => { const p = v.clone().project(cam); return [(p.x + 1) / 2 * bw, (1 - p.y) / 2 * bh2]; };
  return { T, V3, renderer, scene, cam, boats, seats, props, folk, kinds, herd, water, sun, back, island, mist, puff, setLayout, frame, screen, setLit: (i, v) => { litTo[i] = v ? 1 : 0; pass[i] = Math.max(0, Math.min(4, v - 1)); }, NB, info: () => renderer.info, setFur: on => cam.layers[on ? 'enable' : 'disable'](1), thin: () => { lean = true; banks[0].on = false; for (const k of kinds) { const g = herd[k].fur.geometry; g.setDrawRange(0, g.index.count * 5 / 11); } } };
}
