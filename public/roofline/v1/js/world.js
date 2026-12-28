// Streams the line ahead of the runner: architecture, rolling stock, props. Everything repeated is instanced.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { fullTri } from './post.js';
import { Scenery } from './scenery.js';
import { LANE, OUTER, ROOF, CAR, GAP, PITCH, MODULE, STATION, BRICK, TUNNEL, BRIDGE, ABUT, SPAN, SIDE, SUN, hash, clamp, lerp } from './config.js';
const V3 = THREE.Vector3, V4 = THREE.Vector4;
const FOGC = [[.200, .142, .092], [.080, .060, .046], [.140, .150, .160], [0, 0, 0]], FOGD = [.0066, .0072, .0060, .00138];
export class World {
  constructor(r, q, A) {
    this.r = r; this.q = q; this.A = A; const T = A.tex, M = A.man, u = v => ({ value: v });
    this.main = new THREE.Scene(); this.refl = new THREE.Scene(); this.shad = new THREE.Scene(); for (const s of [this.main, this.refl, this.shad]) s.matrixWorldAutoUpdate = false;
    const vs = ['station', 'brick', 'tunnel', 'bridge'].map(k => M.vol[k].scale);
    const O = M.outdoor;
    this.U = {
      uCam: u(new V3()), uTime: u(0), uSunDir: u(new V3(...SUN)), uSunCol: u(new V3(4.2, 2.62, 1.52).multiplyScalar(O * .76)), uSS: u(new Float32Array(7)), uST: u(new Int32Array(6)),
      uVolS: u(new V4(...vs)), uVolL: u(new V4(...MODULE)), uFogC: u(FOGC.map(c => new V3(...c))), uFogD: u(new V4(...FOGD)), uEavg: u(new V4(.75, .32, .42, 1.1)), uHazeSun: u(new V3(.62, .385, .275)), uHazeSky: u(new V3(.150, .166, .218)),
      tVol: u(T.vol), tEnv: u(T.env), tAlb: u(T.alb), tNrm: u(T.nrm), tRoof: u(T.roof), tRefl: u(null), tShadow: u(null), uShM: u(new THREE.Matrix4()), uShP: u(new V3(1 / 2048, 0, 1.6)), tSky: u(T.sky), uSkyS: u(1.75), uInvVP: u(new THREE.Matrix4()),
      tSigns: u(T.signs), tDecals: u(T.decals), tInside: u(T.inside || T.posters), tDriver: u(T.driver || T.posters), tPosters: u(T.posters), tPeople: u(T.people || T.posters), tFacade: u(T.facade || T.posters), tFacadeE: u(T.facadeE || T.posters),
      uInvRes: u(new THREE.Vector2()), uFoc: u(600), uClipY: u(ROOF), uReflOn: u(q.refl ? 1 : 0), uLid: u(new V4()), uBlob: u([new V3(0, -9, 0), new V3(0, -9, 0), new V3(0, -9, 0)]), uSunOn: u(1),
    };
    this.batches = []; this.build(); this.scenery = new Scenery(this); this.sky();
    // render targets for the mirror and the sun
    if (q.shadow) { const t = this.sm = new THREE.WebGLRenderTarget(q.shadow, q.shadow, { depthBuffer: true, generateMipmaps: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }); t.depthTexture = new THREE.DepthTexture(q.shadow, q.shadow, THREE.UnsignedIntType); t.depthTexture.compareFunction = THREE.LessEqualCompare; t.depthTexture.minFilter = t.depthTexture.magFilter = THREE.LinearFilter; this.U.tShadow.value = t.depthTexture; r.setRenderTarget(t); r.clear(); }
    else { const d = new THREE.DepthTexture(1, 1, THREE.UnsignedIntType); d.compareFunction = THREE.LessEqualCompare; const t = this.sm0 = new THREE.WebGLRenderTarget(1, 1, { depthTexture: d }); r.setRenderTarget(t); r.clear(); this.U.tShadow.value = d; }
    this.U.uShP.value.x = 1 / (q.shadow || 1); this.sc = new THREE.Camera(); this.rc = new THREE.Camera(); for (const c of [this.sc, this.rc]) { c.matrixAutoUpdate = false; c.matrixWorldAutoUpdate = false; }
    this.M4 = new THREE.Matrix4(); this.mirror = new THREE.Matrix4().set(1, 0, 0, 0, 0, -1, 0, 2 * ROOF, 0, 0, 1, 0, 0, 0, 0, 1);
  }
  mat(vs, fs, o = {}, extra = {}, defs = {}) {
    if (this.q.hq) defs = { HQ: 1, ...defs };
    return new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs, fragmentShader: fs, uniforms: { ...this.U, ...extra }, defines: defs, side: THREE.FrontSide, ...o });
  }
  // one instanced mesh, shared by up to three passes
  batch(geo, cap, mats, order = 0) {
    const g = new THREE.InstancedBufferGeometry(); g.index = geo.index; for (const k in geo.attributes) g.setAttribute(k, geo.attributes[k]);
    const a = new Float32Array(cap * 4), b = new Float32Array(cap * 4), ia = new THREE.InstancedBufferAttribute(a, 4).setUsage(THREE.DynamicDrawUsage), ib = new THREE.InstancedBufferAttribute(b, 4).setUsage(THREE.DynamicDrawUsage); g.setAttribute('iA', ia); g.setAttribute('iB', ib); g.instanceCount = 0;
    const B = { g, a, b, ia, ib, cap, zc: 0, n: 0, nr: 0, ns: 0, add(x, y, z, w, p, q, r, s) { if (this.n >= cap) return; const i = this.n++ * 4; a[i] = x; a[i + 1] = y; a[i + 2] = z; a[i + 3] = w; b[i] = p; b[i + 1] = q; b[i + 2] = r; b[i + 3] = s; if (z > B.zc - 165) this.nr = this.n; if (z > B.zc - 125) this.ns = this.n; }, set(on) { this.n = this.nr = this.ns = 0; } };
    const put = (sc, m, key) => { if (!m) return; const o = new THREE.Mesh(g, m); o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = order; o.onBeforeRender = () => { g.instanceCount = B[key]; }; sc.add(o); B['m' + key] = o; };
    put(this.main, mats.main, 'n'); put(this.refl, mats.refl, 'nr'); put(this.shad, mats.depth, 'ns'); this.batches.push(B); return B;
  }
  build() {
    const { A, q } = this, g = A.geo, T = A.tex, L = A.man.lm, u = v => ({ value: v }), DS = THREE.DoubleSide, BS = THREE.BackSide;
    this.depth = this.mat(G.depthVS, G.depthFS, { side: DS }); this.depthCoin = this.mat(G.depthVS, G.depthFS, { side: DS }, {}, { COIN: 1 });
    const stat = (name, cap, out, o = {}) => { const ex = { tLm: u(T['lm_' + name]), uLmS: u(L[name].scale), uSunOn: u(out ? 1 : 0) }; return this.batch(g[name], cap, { main: this.mat(G.staticVS, G.staticFS, o, ex), refl: q.refl && this.mat(G.staticVS, G.staticFS, { side: o.side === DS ? DS : BS }, ex, { REFL: 1 }), depth: this.depth }, 1); };
    this.mod = [stat('station', 20, 0), stat('brick', 20, 0), stat('tunnel', 26, 0), stat('bridge', 26, 1)];
    this.tower = stat('tower', 4, 1); this.gantry = stat('gantry_frame', 14, 1); this.abut = stat('abutment', 2, 1); this.portal = stat('portal', 2, 1); this.stEnd = stat('station_end', 3, 0);
    const dm = this.mat(G.dynVS, G.dynFS), dr = q.refl && this.mat(G.dynVS, G.dynFS, { side: BS }, {}, { REFL: 1 }), dd = this.mat(G.dynVS, G.dynFS, { side: DS }), dn = this.depth;
    const cap = [44, 60, 140]; this.car = [0, 1, 2, 3].map(k => [0, 1, 2].map(l => this.batch(g[`car${k}${l}`], cap[l], { main: dm, depth: dn }, 0)));
    this.joint = [this.batch(g.joint0, 40, { main: dd, refl: null, depth: dn }), this.batch(g.joint1, 90, { main: dd })];
    this.cabT = this.batch(g.cab_tail, 30, { main: dd, depth: dn }); this.cabH = this.batch(g.cab_head, 20, { main: dd, depth: dn });
    this.track = [this.batch(g.track0, 40, { main: dm }), this.batch(g.track1, 90, { main: dm })];
    this.lowbar = this.batch(g.lowbar, 24, { main: dm, refl: dr, depth: dn }); this.barrier = this.batch(g.barrier, 24, { main: dm, refl: dr, depth: dn }); this.unit = this.batch(g.unit, 16, { main: dm, refl: dr, depth: dn });
    this.coin = this.batch(g.coin, 120, { main: this.mat(G.dynVS, G.dynFS, {}, {}, { COIN: 1 }), refl: q.refl && this.mat(G.dynVS, G.dynFS, { side: BS }, {}, { COIN: 1, REFL: 1 }), depth: this.depthCoin });
    const cm = this.mat(G.dynVS, G.dynFS, { side: DS }), cr = q.refl && this.mat(G.dynVS, G.dynFS, { side: DS }, {}, { REFL: 1 });
    this.cable = [this.batch(g.cable_main, 3, { main: cm, refl: cr, depth: dn }), this.batch(g.cable_side, 3, { main: cm, refl: cr, depth: dn })];
    const wm = this.mat(G.wireVS, G.wireFS, { side: DS, transparent: true, depthWrite: false }); this.wire = [this.batch(g.wires_main, 3, { main: wm, refl: q.refl && wm }, 20), this.batch(g.wires_side, 3, { main: wm, refl: q.refl && wm }, 20)];
    // skylight shafts
    { const c = new THREE.CylinderGeometry(1, 1, 1, 20, 1, true); c.translate(0, .5, 0); const m = this.mat(G.shaftVS, G.shaftFS, { side: BS, transparent: true, depthWrite: false, depthTest: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor }); this.shaft = this.batch(c, 30, { main: m, refl: q.refl && m }, 30); }
    // back-lit posters along the platforms
    { const P = A.man.posters, n = P.length, p = [], uv = [], id = [], ix = []; P.forEach(([x, y, z, w, h, nx], i) => { const k = i * 4; for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { p.push(x, y + b * h / 2, z - a * nx * w / 2); uv.push(a * .5 + .5, b * .5 + .5); id.push(i, nx, 0, 0); } ix.push(k, k + 1, k + 2, k, k + 2, k + 3); });
      const o = new THREE.BufferGeometry(); o.setAttribute('position', new THREE.BufferAttribute(new Float32Array(p), 3)); o.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uv), 2)); o.setAttribute('pid', new THREE.BufferAttribute(new Float32Array(id), 4)); o.setIndex(ix);
      this.poster = this.batch(o, 20, { main: this.mat(G.HEAD + `in vec3 position; in vec2 uv; in vec4 pid; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix,projectionMatrix; out vec3 vP; out vec2 v; flat out float id; void main(){ vP=position+iA.xyz; v=uv; id=floor(fract(sin(dot(vec2(pid.x,iA.w),vec2(12.99,78.23)))*4375.85)*12.); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`, G.HEAD + G.WORLD + G.FOG + `in vec3 vP; in vec2 v; flat in float id; uniform sampler2D tPosters; layout(location=0) out vec4 o; void main(){ vec2 c=vec2(mod(id,4.),2.-floor(id/4.)); vec2 q=clamp(v,.006,.994); vec3 t=texture(tPosters,vec2((c.x+q.x)*.25,(c.y+q.y)/3.)).rgb; float e=smoothstep(0.,.05,min(min(v.x,1.-v.x),min(v.y,1.-v.y))); vec3 L=t*(1.5+.7*e)*(.8+.35*v.y); L=fog(L,vP,false); o=vec4(L,gl_FragCoord.w); }`, { side: DS }) }, 2); }
    // glows round lamps
    { const o = new THREE.PlaneGeometry(2, 2); this.glow = this.batch(o, 220, { main: this.mat(G.HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix,projectionMatrix; out vec2 v; out vec3 vP; flat out vec4 vB; void main(){ v=position.xy; vec4 p=viewMatrix*vec4(iA.xyz,1.); p.xyz*=1.-.25/max(1.,-p.z); p.xy+=v*iA.w; vP=iA.xyz; vB=vec4(iB.rgb*smoothstep(.7,3.6,-p.z),iB.w); gl_Position=projectionMatrix*p; }`, G.HEAD + G.WORLD + G.FOG + `in vec2 v; in vec3 vP; flat in vec4 vB; layout(location=0) out vec4 o; void main(){ float r=length(v); if(r>1.) discard; float g=exp(-r*r*26.)*1.2+pow(1.-r,3.)*.16; float s=exp(-abs(v.y)*34.)*pow(1.-abs(v.x),4.)*.35*vB.w; o=vec4(fog(vB.rgb*(g+s),vP,false)-fog(vec3(0.),vP,false),0.); }`, { transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor }) }, 40); }
  }
  sky() {
    const mk = d => { const o = new THREE.Mesh(fullTri, this.mat(G.skyVS, G.skyFS, { depthWrite: false, depthFunc: THREE.LessEqualDepth, side: THREE.DoubleSide }, {}, d)); o.frustumCulled = false; o.renderOrder = 10; return o; };
    this.main.add(mk({})); if (this.q.refl) this.refl.add(mk({ REFL: 1 }));
  }
  // --- per frame ----------------------------------------------------------------------
  // seg: [{type,s0,s1,...}], o: origin, cam: camera distance along the line, ent: {trains, obs, coins}
  fill(seg, o, cs, ent, time) {
    for (const b of this.batches) { b.set(); b.zc = -(cs - o); } const { q, U } = this, far = q.far, S = U.uSS.value, Ty = U.uST.value; let first = seg.findIndex(g => g.s1 > cs - 30); if (first < 0) first = seg.length - 1;
    for (let i = 0; i < 6; i++) { const g = seg[first + i]; S[i] = g ? g.s0 - o : 1e6 + i; Ty[i] = g ? g.type : Ty[Math.max(0, i - 1)]; } const l = seg[Math.min(seg.length, first + 6) - 1]; for (let i = 0; i < 7; i++) if (S[i] >= 1e6) S[i] = l.s1 - o; S[6] = l.s1 - o; if (first + 6 >= seg.length) { S[6] = l.s1 - o + 400; }
    let outdoors = false;
    for (let k = first; k < seg.length; k++) {
      const g = seg[k]; if (g.s0 > cs + far) break; const L = MODULE[g.type]; let a = g.s0, end = g.s1;
      if (g.type === BRIDGE) { a += ABUT; if (g.s0 < cs + 170 && g.s1 > cs) outdoors = true; }
      for (let s = a, i = 0; s < end - .5; s += L, i++) { if (s + L < cs - 6) continue; if (s > cs + far) break; const z = -(s - o); this.mod[g.type].add(0, 0, z, hash(k * 97 + i), 1, 0, 0, 0);
        if (g.type === STATION) { if (s < cs + 130) this.scenery.crowd(s, z, Math.round(s * 3) + 7, true); if (s < cs + 220) this.poster.add(0, 0, z, k * 31 + i, 0, 0, 0, 0); for (const d of [6, 18]) if (s + d > cs - 4) this.shaft.add(0, 12.56, z - d, .062, -.9, .7, ROOF - .02, 1.36); } }
      if (g.type === STATION && g.s1 < cs + far) this.stEnd.add(0, 0, -(g.s1 - o), 0, 1, 0, 0, 0);
      if (g.type === BRIDGE) this.bridge(g, o, cs, far);
    }
    this.outdoors = outdoors; this.scenery.update(seg, first, o, cs); this.stock(ent, o, cs, time);
    for (const b of this.batches) { if (b.mn) b.mn.visible = b.n > 0; if (b.mnr) b.mnr.visible = b.nr > 0; if (b.mns) b.mns.visible = b.ns > 0; if (b.n) { b.ia.clearUpdateRanges(); b.ib.clearUpdateRanges(); b.ia.addUpdateRange(0, b.n * 4); b.ib.addUpdateRange(0, b.n * 4); b.ia.needsUpdate = b.ib.needsUpdate = true; } }
  }
  bridge(g, o, cs, far) {
    const z = s => -(s - o), near = (s, m = 20) => s > cs - m && s < cs + far; if (near(g.s0, ABUT + 4)) this.abut.add(0, 0, z(g.s0), 0, 1, 0, 0, 0); if (near(g.s1)) this.portal.add(0, 0, z(g.s1), 0, 1, 0, 0, 0);
    const t0 = g.s0 + ABUT + SIDE; for (let i = 0; i <= g.spans; i++) { const s = t0 + i * SPAN; if (s > cs - 12 && s < cs + far + 160) this.tower.add(0, 0, z(s), 0, 1, 0, 0, 0); if (i < g.spans && s + SPAN > cs && s < cs + far) { this.cable[0].add(0, 0, z(s), .5, 1, 0, 0, 0); this.wire[0].add(0, 0, z(s), 0, 1, 0, 0, 0); } }
    if (t0 > cs && t0 - SIDE < cs + far) { this.cable[1].add(0, 0, z(t0), .5, -1, 0, 0, 0); this.wire[1].add(0, 0, z(t0), 0, -1, 0, 0, 0); } const t1 = t0 + g.spans * SPAN; if (t1 + SIDE > cs && t1 < cs + far) { this.cable[1].add(0, 0, z(t1), .5, 1, 0, 0, 0); this.wire[1].add(0, 0, z(t1), 0, 1, 0, 0, 0); }
    for (let s = g.s0 + ABUT + 36; s < g.s1 - 20; s += 48) if (near(s, 4) && Math.abs(((s - t0) % SPAN + SPAN) % SPAN) > 9) this.gantry.add(0, 0, z(s), 0, 1, 0, 0, 0);
  }
  stock(ent, o, cs, time) {
    const { q } = this, far = q.far, cover = [[], [], [], [], []], lane = x => x < -6 ? 0 : x < -1 ? 1 : x < 1 ? 2 : x < 6 ? 3 : 4;
    for (const t of ent.trains) {
      const len = t.n * PITCH - GAP, s0 = t.s; if (s0 + len < cs - 8 || s0 > cs + far) continue; cover[lane(t.x)].push([s0, s0 + len]); const vf = t.vf || 1;
      for (let i = 0; i < t.n; i++) {
        const s = s0 + i * PITCH, d = s - cs; if (d + CAR < -6) continue; if (d > far) break; const k = t.kinds[i % t.kinds.length], lod = d < q.lod0 ? 0 : d < q.lod1 ? 1 : 2, z = -(s - o); this.car[k][lod].add(t.x, 0, z, t.seed + i * .137, vf, k, t.lit, t.route);
        if (i < t.n - 1 && d < 170) this.joint[d < 46 ? 0 : 1].add(t.x, 0, z - CAR, .3, vf, 0, 0, 0);
      }
      if (s0 > cs - 2 && s0 < cs + 240) { const z = -(s0 - o); (t.head ? this.cabH : this.cabT).add(t.x, 0, z, .3 + (t.seed % .5), vf, 0, t.lit, t.route); const c = t.head ? [3.2, 3.0, 2.6] : [1.1, .05, .03], sz = t.head ? 1.05 : .38, far1 = s0 - cs; if (far1 < 200) for (const d of [-1, 1]) this.glow.add(t.x + d * (t.head ? .91 : 1.13), 1.46, z + .32, sz * (1 + far1 * .006), ...c, t.head ? 1 : 0); }
    }
    for (let k = 0; k < 5; k++) { const x = [-OUTER, -LANE, 0, LANE, OUTER][k], C = cover[k]; for (let s = Math.floor((cs - 6) / 12) * 12; s < cs + 190; s += 12) { let hid = false; for (const [a, b] of C) if (a < s + 1 && b > s + 11.5) { hid = true; break; } if (!hid) this.track[s < cs + 44 ? 0 : 1].add(x, 0, -(s - o), hash(s * 7 + k), 1, 0, 0, 0); } }
    for (const b of ent.obs) { const s = b.s, d = s - cs; if (d < -3 || d > 230) continue; const z = -(s - o), B = b.type === 'low' ? this.lowbar : b.type === 'bar' ? this.barrier : this.unit; B.add(b.x, ROOF, z, 1.01 + hash(b.id * 13) * .9, b.vf || 1, 0, 0, 0);
      if (d < 160 && b.type === 'low') { const on = t => ((time * 1.35 + (1.01 + hash(b.id * 13) * .9) * .37 + t) % 1) > .5; for (const e of [0, .5]) if (on(e)) this.glow.add(b.x + (e ? .8 : -.8), ROOF + 1.52, z + .14, .55, 2.4, .16, .08, .4); for (const e of [-1.3, 1.3]) this.glow.add(b.x + e, ROOF + 3.17, z, .34, 1.4, .08, .04, 0); }
      if (d < 120 && b.type === 'bar') for (const e of [-1.02, 1.02]) this.glow.add(b.x + e, ROOF + 1.18, z, .30, 1.3, .42, .04, 0); }
    for (const c of ent.coins) { const d = c.s - cs; if (c.got || d < -2 || d > 150) continue; this.coin.add(c.x, ROOF + c.y, -(c.s - o), 1, time * 3.1 + c.s * .22, c.k || 1, 0, 0); }
    if (ent.fly) for (const c of ent.fly) { this.coin.add(c.x, c.y, c.z, 1, c.a, c.k, 1, 0); if (c.t < .45) { const f = 1 - c.t / .45; this.glow.add(c.x, c.y, c.z, .75 * f + .12, 2.6 * f, 1.7 * f, .55 * f, .8); } }
    if (this.fx) this.fx.draw(o);
  }
  // --- passes -------------------------------------------------------------------------
  shadow(cam) {
    const U = this.U; if (!this.q.shadow || !this.outdoors) { U.uShP.value.y = 0; return; } U.uShP.value.y = 1; const c = this.sc, d = U.uSunDir.value, zc = cam.z - 40, S = 0;
    // light space: x' lateral, y' up. The slice from just behind the camera to ~95 m ahead projects to a compact rectangle.
    const r = this._r || (this._r = new V3()), up = this._u || (this._u = new V3()); r.set(-d.z, 0, d.x).normalize(); up.crossVectors(d, r).negate(); if (up.y < 0) up.negate(); r.crossVectors(up, d);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; const p = this._p || (this._p = new V3()); for (const z of [cam.z + 5, cam.z - 88]) for (const x of [-12.5, 12.5]) for (const y of [0, 8.5]) { p.set(x, y, z); const a = p.dot(r), b = p.dot(up); x0 = Math.min(x0, a); x1 = Math.max(x1, a); y0 = Math.min(y0, b); y1 = Math.max(y1, b); }
    const w = Math.ceil(x1 - x0) + 1, h = Math.ceil(y1 - y0) + 1, n = this.q.shadow, tx = w / n, ty = h / n; x0 = Math.floor(x0 / tx) * tx; y0 = Math.floor(y0 / ty) * ty; const D = 340, cz = cam.z - 40, zc0 = p.set(0, 5, cz).dot(d);
    const e = c.matrixWorldInverse.elements; e[0] = r.x; e[4] = r.y; e[8] = r.z; e[12] = 0; e[1] = up.x; e[5] = up.y; e[9] = up.z; e[13] = 0; e[2] = d.x; e[6] = d.y; e[10] = d.z; e[14] = 0; e[3] = e[7] = e[11] = 0; e[15] = 1;
    c.projectionMatrix.makeOrthographic(x0, x0 + w, y0 + h, y0, -(zc0 + D), -(zc0 - 130)); c.projectionMatrixInverse.copy(c.projectionMatrix).invert(); c.matrixWorld.copy(c.matrixWorldInverse).invert();
    U.uShM.value.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5 - .0006, 0, 0, 0, 1).multiply(c.projectionMatrix).multiply(c.matrixWorldInverse); const R = this.r; this.begin(this.sm); R.render(this.shad, c);
  }
  begin(rt) { const R = this.r, b = R.state.buffers; R.setRenderTarget(rt); b.depth.setMask(true); b.color.setMask(true); R.clear(); }
  reflect(cam, V, P, rt) {
    const c = this.rc, U = this.U; c.matrixWorldInverse.multiplyMatrices(V, this.mirror); c.matrixWorld.copy(c.matrixWorldInverse).invert(); c.projectionMatrix.copy(P); c.projectionMatrixInverse.copy(P).invert();
    this._c = this._c || new V3(); this._c.copy(U.uCam.value); U.uCam.value.set(cam.x, 2 * ROOF - cam.y, cam.z); U.uInvVP.value.multiplyMatrices(P, c.matrixWorldInverse).invert(); const R = this.r; this.begin(rt); R.render(this.refl, c); U.uCam.value.copy(this._c);
  }
}
