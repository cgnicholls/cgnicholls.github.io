// The runner: skinned mesh, motion-capture playback with inertial blending, procedural lean, and a ragdoll for crashes.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { ROOF, clamp, damp, lerp, smooth } from './config.js';
const mulQ = (o, i, a, j, b, k) => { const ax = a[j], ay = a[j + 1], az = a[j + 2], aw = a[j + 3], bx = b[k], by = b[k + 1], bz = b[k + 2], bw = b[k + 3]; o[i] = aw * bx + ax * bw + ay * bz - az * by; o[i + 1] = aw * by - ax * bz + ay * bw + az * bx; o[i + 2] = aw * bz + ax * by - ay * bx + az * bw; o[i + 3] = aw * bw - ax * bx - ay * by - az * bz; };
const nlerp = (o, i, a, j, b, k, t) => { const s = a[j] * b[k] + a[j + 1] * b[k + 1] + a[j + 2] * b[k + 2] + a[j + 3] * b[k + 3] < 0 ? -t : t, u = 1 - t; let x = a[j] * u + b[k] * s, y = a[j + 1] * u + b[k + 1] * s, z = a[j + 2] * u + b[k + 2] * s, w = a[j + 3] * u + b[k + 3] * s; const l = 1 / Math.hypot(x, y, z, w); o[i] = x * l; o[i + 1] = y * l; o[i + 2] = z * l; o[i + 3] = w * l; };
const rotV = (q, i, x, y, z, o) => { const a = q[i], b = q[i + 1], c = q[i + 2], w = q[i + 3], u = 2 * (b * z - c * y), v = 2 * (c * x - a * z), t = 2 * (a * y - b * x); o[0] = x + w * u + b * t - c * v; o[1] = y + w * v + c * u - a * t; o[2] = z + w * t + a * v - b * u; };
const VS = G.HEAD + G.WORLD + /* glsl */`
in vec3 position; in vec4 normal; in vec2 uv; in vec4 si; in vec4 sw; in vec4 color; uniform mat4 viewMatrix, projectionMatrix; uniform vec4 uB[126]; uniform vec4 uWind; uniform vec3 uAt;
out vec3 vP; out vec3 vN; out vec2 vUv; out vec3 vR;
void main(){ vec4 a=vec4(0.),b=vec4(0.),c=vec4(0.); for(int i=0;i<4;i++){ int k=int(si[i]+.5)*3; float w=sw[i]; a+=uB[k]*w; b+=uB[k+1]*w; c+=uB[k+2]*w; }
  vec4 p=vec4(position,1.); vec3 q=vec3(dot(a,p),dot(b,p),dot(c,p)); vec3 n=normalize(vec3(dot(a.xyz,normal.xyz),dot(b.xyz,normal.xyz),dot(c.xyz,normal.xyz)));
  // cloth caught by the wind: hem and hood
  float f=color.r*uWind.x; float ph=position.x*23.+position.y*17.+position.z*9.; q+=n*f*(.012*sin(uTime*31.+ph)+.009*sin(uTime*47.-ph*1.7))+vec3(uWind.y*.02,.010,.022)*f*(.8+.2*sin(uTime*19.+position.y*8.));
  vP=q+uAt; vN=n; vUv=uv; vR=vec3(color.g*255./40.,color.a,smoothstep(-.45,-.75,normal.y)); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const FS = G.HEAD + G.WORLD + G.VOLUME + G.ENV + G.SHADOW + G.FOG + G.BUMP + /* glsl */`
in vec3 vP; in vec3 vN; in vec2 vUv; in vec3 vR; uniform sampler2D tA, tN; uniform float uClipY, uFlash; layout(location=0) out vec4 o;
void main(){
#ifdef REFL
  if(vP.y<uClipY-.01) discard;
#endif
  vec3 V=uCam-vP; float dist=length(V); V/=dist; vec3 N=normalize(vN); if(!gl_FrontFacing) N=-N; vec3 al=texture(tA,vUv).rgb; vec3 nt=texture(tN,vUv).xyz; int r=int(vR.x+.5); if(r==1) al*=vec3(.46,.50,.58); if(r==2) al=mix(al*.92,vec3(.022,.022,.026),vR.z);
#ifdef REFL
  vec3 Nd=normalize(vN);
#else
  vec3 Nd=bump(N,vP,vUv,nt.xy,r==4?.8:1.35);
#endif
  float w; int nx; int k=segAt(-vP.z,w,nx); int t=uST[k]; float ao=vR.y; vec3 q=vP; q.y=max(q.y+.35,uClipY+.55); vec3 E=ambient(q,Nd,k,nx,w); E=mix(E,ambient(q,N,k,nx,w),.25)*(.24+.76*ao*ao); E*=.62+.42*smoothstep(-.7,.9,Nd.y); float rough=clamp(nt.z,.05,1.); float nv=max(dot(Nd,V),.03);
  // light bounced up from the roof under him
  E+=ambient(vec3(vP.x,uClipY+.55,vP.z),vec3(0.,1.,0.),k,nx,w)*.13*max(0.,.55-.45*Nd.y)*ao;
  vec3 f0=vec3(.04); vec3 L=al*E/PI; L+=env(vP,reflect(-V,Nd),rough,t)*G_envBRDF(f0,rough,nv)*ao*clamp(dot(E,vec3(.33))/uEavg[t]*1.4,0.,1.);
  if(r==0){ float s=pow(1.-nv,4.); L+=(al*.9+.006)*E/PI*s*.55; }              // sheen of the shell fabric
  float nl=dot(Nd,uSunDir); if(t==3||nx==3){ float s=sunVis(vP,N,t); if(s>0.){ float d=r>=3?clamp((nl+.25)/1.25,0.,1.):max(nl,0.); L+=uSunCol*s*(al/PI*d+f0*min(ggx(Nd,V,uSunDir,max(rough,.25)),6.)*step(0.,nl)); float rim=pow(1.-nv,3.)*max(dot(-V,uSunDir),0.); L+=uSunCol*s*(al*.9+.02)*rim*.35; } }
  L+=vec3(1.,.75,.35)*uFlash*pow(1.-nv,2.)*.8;
  L=fog(L,vP,false);
#ifdef REFL
  o=vec4(L,vP.y-uClipY);
#else
  o=vec4(L,-.25);
#endif
}`.replace('G_envBRDF', 'envBRDF');
const DVS = G.HEAD + `in vec3 position; in vec4 si; in vec4 sw; uniform mat4 viewMatrix, projectionMatrix; uniform vec4 uB[126]; uniform vec3 uAt; void main(){ vec4 a=vec4(0.),b=vec4(0.),c=vec4(0.); for(int i=0;i<4;i++){ int k=int(si[i]+.5)*3; float w=sw[i]; a+=uB[k]*w; b+=uB[k+1]*w; c+=uB[k+2]*w; } vec4 p=vec4(position,1.); gl_Position=projectionMatrix*(viewMatrix*vec4(vec3(dot(a,p),dot(b,p),dot(c,p))+uAt,1.)); }`;
export class Runner {
  constructor(world, man, buf, T) {
    this.man = man; const n = this.n = man.bones.length, u = v => ({ value: v }); this.par = man.bones.map(b => b.p); this.id = Object.fromEntries(man.bones.map((b, i) => [b.n, i]));
    this.off = new Float32Array(n * 3); this.rq = new Float32Array(n * 4); this.rt = new Float32Array(n * 3); const v = [0, 0, 0];
    man.bones.forEach((b, i) => { this.rq.set(b.q, i * 4); this.rt.set(b.t, i * 3); if (b.p >= 0) { const q = [-man.bones[b.p].q[0], -man.bones[b.p].q[1], -man.bones[b.p].q[2], man.bones[b.p].q[3]], t = man.bones[b.p].t; rotV(q, 0, b.t[0] - t[0], b.t[1] - t[1], b.t[2] - t[2], v); this.off.set(v, i * 3); } });
    this.clip = {}; for (const k in man.clips) { const c = man.clips[k]; this.clip[k] = { ...c, Q: new Int16Array(buf, c.q, c.n * n * 4), T: new Float32Array(buf, c.t, c.n * 3) }; }
    this.q = new Float32Array(n * 4); this.p = new Float32Array(3); this.tq = new Float32Array(n * 4); this.tp = new Float32Array(3); this.oq = new Float32Array(n * 4); this.op = new Float32Array(3); this.gq = new Float32Array(n * 4); this.gt = new Float32Array(n * 3); this.s1 = new Float32Array(n * 4); this.p1 = new Float32Array(3);
    this.blend = 0; this.blendT = 1; this.phase = 0; this.mode = 'idle'; this.t = 0; this.lean = 0; this.yaw = 0; this.pitch = 0; this.pos = new THREE.Vector3(); this.B = Array.from({ length: 126 }, () => new THREE.Vector4()); this.rag = null; this.root = new Float32Array([0, 0, 0, 1]);
    const g = new THREE.BufferGeometry(), at = (A, o, c, k, N) => new THREE.BufferAttribute(new A(buf, o, c * k), k, N); g.setAttribute('position', at(Float32Array, man.p, man.v, 3)); g.setAttribute('normal', at(Int8Array, man.n, man.v, 4, true)); g.setAttribute('uv', at(Float32Array, man.uv, man.v, 2)); g.setAttribute('si', at(Uint8Array, man.si, man.v, 4)); g.setAttribute('sw', at(Uint8Array, man.sw, man.v, 4, true)); g.setAttribute('color', at(Uint8Array, man.c, man.v, 4, true)); g.setIndex(at(man.big ? Uint32Array : Uint16Array, man.ix, man.i, 1));
    this.U = { uB: u(this.B), uWind: u(new THREE.Vector4()), uAt: u(new THREE.Vector3()), uFlash: u(0) }; this.objs = [];
    const mk = (sc, m, a, c) => { const h = new THREE.BufferGeometry(); for (const k in g.attributes) h.setAttribute(k, g.attributes[k]); h.setIndex(g.index); h.setDrawRange(a, c); const o = new THREE.Mesh(h, m); o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = -1; sc.add(o); this.objs.push(o); return o; };
    for (const [a, c, k] of [[0, man.body, 'body'], [man.body, man.i - man.body, 'head']]) { const ex = { ...this.U, tA: u(T[k + 'A']), tN: u(T[k + 'N']) }; mk(world.main, world.mat(VS, FS, { side: THREE.DoubleSide }, ex), a, c); if (world.q.refl) mk(world.refl, world.mat(VS, FS, { side: THREE.DoubleSide }, ex, { REFL: 1 }), a, c); }
    mk(world.shad, world.mat(DVS, G.depthFS, { side: THREE.DoubleSide }, this.U), 0, man.i); this.world = world; this.sample('idle', 0, true, this.q, this.p); this.pose();
  }
  set visible(v) { for (const o of this.objs) o.visible = v; }
  sample(name, f, loop, Q, P) { // f in frames
    const c = this.clip[name], n = this.n; let i = Math.floor(f), t = f - i, j; if (loop) { i = ((i % c.n) + c.n) % c.n; j = (i + 1) % c.n; } else { i = clamp(i, 0, c.n - 1); j = Math.min(i + 1, c.n - 1); if (f < 0) t = 0; }
    for (let k = 0, a = i * n * 4, b = j * n * 4; k < n * 4; k += 4) nlerp(Q, k, c.Q, a + k, c.Q, b + k, t); for (let k = 0; k < 3; k++) P[k] = c.T[i * 3 + k] * (1 - t) + c.T[j * 3 + k] * t;
  }
  mix(Q, P, Q2, P2, w) { for (let k = 0; k < this.n * 4; k += 4) nlerp(Q, k, Q, k, Q2, k, w); for (let k = 0; k < 3; k++) P[k] = lerp(P[k], P2[k], w); }
  // what the clips say right now, before blending
  target(s) {
    const Q = this.tq, P = this.tp; this.side = this.side || 1;
    if (this.mode === 'run') { this.sample('run', this.phase * 18, true, Q, P); this.sample('run2', this.phase * 16 + 8, true, this.s1, this.p1); this.mix(Q, P, this.s1, this.p1, clamp((s.speed - 20) / 16, 0, .6)); }
    else if (this.mode === 'air') { const c = this.clip[this.leap]; this.sample(this.leap, c.air + clamp(s.air, -.05, 1.0) * c.len, false, Q, P); }
    else if (this.mode === 'land') { const c = this.clip[this.leap]; this.sample(this.leap, c.air + c.len + this.t * 60, false, Q, P); }
    else if (this.mode === 'slide') this.sample(this.side > 0 ? 'slideL' : 'slideR', this.t * 15, true, Q, P);
    else if (this.mode === 'fall') { const c = this.clip[this.leap]; this.sample(this.leap, c.air + c.len * (.62 + .10 * Math.sin(this.t * 9)), false, Q, P); }
    else this.sample('idle', this.t * 15, true, Q, P);
  }
  go(mode, T = .14, s) { // switch clip; the difference to the old pose dies away over T seconds
    const n = this.n; this.mode = mode; this.t = 0; this.target(s); const iq = [0, 0, 0, 0]; for (let k = 0; k < n * 4; k += 4) { iq[0] = -this.tq[k]; iq[1] = -this.tq[k + 1]; iq[2] = -this.tq[k + 2]; iq[3] = this.tq[k + 3]; mulQ(this.oq, k, this.q, k, iq, 0); if (this.oq[k + 3] < 0) for (let j = 0; j < 4; j++) this.oq[k + j] *= -1; } for (let k = 0; k < 3; k++) this.op[k] = this.p[k] - this.tp[k]; this.blend = this.blendT = T;
  }
  jump(s) { this.leap = (this.phase + .12) % 1 < .5 ? 'leapA' : 'leapB'; this.go('air', .11, s); }
  update(dt, s) { // s: {speed, air, lean, yaw, pitch, x, y, z, wind}
    this.t += dt; if (this.rag) { this.ragStep(dt); return; }
    if (this.mode === 'run') { const r = (1.28 + .60 * smooth(12, 36, s.speed)) / .6; const a = this.phase; this.phase = (this.phase + dt * r * (s.rate || 1)) % 1; const h = v => (a < v && this.phase >= v) || (a > this.phase && (v > a || v <= this.phase)); this.step = h(.08) ? -1 : h(.58) ? 1 : 0; } else this.step = 0;
    if (this.mode === 'land' && this.t > .17) { this.phase = this.leap === 'leapA' ? .36 : .86; this.go('run', .20, s); }
    this.target(s); const n = this.n, w = this.blend > 0 ? (x => x * x * x * (x * (6 * x - 15) + 10))(clamp(this.blend / this.blendT, 0, 1)) : 0; this.blend -= dt; const I = [0, 0, 0, 1], t = [0, 0, 0, 1];
    for (let k = 0; k < n * 4; k += 4) { if (w > 0) { nlerp(t, 0, I, 0, this.oq, k, w); mulQ(this.q, k, t, 0, this.tq, k); } else for (let j = 0; j < 4; j++) this.q[k + j] = this.tq[k + j]; } for (let k = 0; k < 3; k++) this.p[k] = this.tp[k] + this.op[k] * w;
    this.lean = damp(this.lean, s.lean || 0, 16, dt); this.yaw = damp(this.yaw, s.yaw || 0, 14, dt); this.pitch = damp(this.pitch, s.pitch || 0, 12, dt); this.pos.set(s.x, s.y, s.z); this.U.uWind.value.set(s.wind || 0, -(s.lean || 0), 0, 0); this.pose();
  }
  rootQ() { const a = this.lean / 2, b = this.yaw / 2, c = this.pitch / 2, r = [0, 0, Math.sin(a), Math.cos(a)], y = [0, Math.sin(b), 0, Math.cos(b)], x = [Math.sin(c), 0, 0, Math.cos(c)], t = [0, 0, 0, 0]; mulQ(t, 0, r, 0, y, 0); mulQ(this.root, 0, t, 0, x, 0); return this.root; }
  pose() {
    const { n, q, p, gq, gt, par, off } = this, r = this.rootQ(), v = [0, 0, 0]; mulQ(gq, 0, r, 0, q, 0); rotV(r, 0, p[0], p[1], p[2], v); gt[0] = v[0]; gt[1] = v[1]; gt[2] = v[2];
    // shoulders follow the turn of the head and hips a little less, so leans read through the spine
    for (let i = 1; i < n; i++) { const a = par[i]; mulQ(gq, i * 4, gq, a * 4, q, i * 4); rotV(gq, a * 4, off[i * 3], off[i * 3 + 1], off[i * 3 + 2], v); gt[i * 3] = gt[a * 3] + v[0]; gt[i * 3 + 1] = gt[a * 3 + 1] + v[1]; gt[i * 3 + 2] = gt[a * 3 + 2] + v[2]; } this.write();
  }
  write() { // bone matrix times inverse rest
    const { n, gq, gt, rq, rt, B } = this, d = [0, 0, 0, 0], c = [0, 0, 0, 0], v = [0, 0, 0]; for (let i = 0; i < n; i++) { const k = i * 4; c[0] = -rq[k]; c[1] = -rq[k + 1]; c[2] = -rq[k + 2]; c[3] = rq[k + 3]; mulQ(d, 0, gq, k, c, 0); rotV(d, 0, rt[i * 3], rt[i * 3 + 1], rt[i * 3 + 2], v); const [x, y, z, w] = d; B[i * 3].set(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), gt[i * 3] - v[0]); B[i * 3 + 1].set(2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), gt[i * 3 + 1] - v[1]); B[i * 3 + 2].set(2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), gt[i * 3 + 2] - v[2]); }
    this.U.uAt.value.copy(this.pos);
  }
  joint(name, o = new THREE.Vector3()) { const i = this.id[name] * 3; return o.set(this.gt[i], this.gt[i + 1], this.gt[i + 2]).add(this.pos); }
  // --- ragdoll: points and sticks, then bones are swung to follow the points -------------------------------
  ragStart(vel, ground, hit, wall) {
    const J = ['Pelvis', 'L Thigh', 'R Thigh', 'L Calf', 'R Calf', 'L Foot', 'R Foot', 'L UpperArm', 'R UpperArm', 'L Forearm', 'R Forearm', 'L Hand', 'R Hand', 'Neck', 'Head'], P = J.map(k => this.joint(k)); P[14].y += .14; const ix = Object.fromEntries(J.map((k, i) => [k, i])), S = []; const st = (a, b, k = 1, lo) => S.push([ix[a], ix[b], P[ix[a]].distanceTo(P[ix[b]]), k, lo]);
    const T = ['Pelvis', 'L Thigh', 'R Thigh', 'L UpperArm', 'R UpperArm', 'Neck']; for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) st(T[i], T[j]); st('Neck', 'Head'); st('Head', 'L UpperArm', .5); st('Head', 'R UpperArm', .5); st('Head', 'Pelvis', .3); for (const s of ['L ', 'R ']) { st(s + 'Thigh', s + 'Calf'); st(s + 'Calf', s + 'Foot'); st(s + 'UpperArm', s + 'Forearm'); st(s + 'Forearm', s + 'Hand'); S.push([ix[s + 'Thigh'], ix[s + 'Foot'], .46, 1, 1], [ix[s + 'UpperArm'], ix[s + 'Hand'], .28, 1, 1]); } S.push([ix['L Calf'], ix['R Calf'], .20, 1, 1], [ix['L Foot'], ix['R Foot'], .16, 1, 1], [ix['Head'], ix['Pelvis'], .52, 1, 1]);
    const V = P.map((p, i) => { const v = vel.clone(); if (hit) hit(J[i], p, v); return v; }), rad = J.map(k => /Hand|Foot/.test(k) ? .06 : /Head/.test(k) ? .12 : /Pelvis|Thigh|UpperArm/.test(k) ? .13 : .08);
    this.rag = { J, ix, P, V, S, rad, ground, wall, O: P.map(p => p.clone()), t: 0, g0: this.gq.slice(), t0: this.gt.slice(), at: this.pos.clone(), P0: P.map(p => p.clone()) };
  }
  ragStep(dt) {
    const R = this.rag; R.t += dt; const N = 6, h = Math.min(dt, .04) / N; if (h > 0) for (let k = 0; k < N; k++) {
      R.P.forEach((p, i) => { R.O[i].copy(p); R.V[i].y -= 15 * h; R.V[i].multiplyScalar(1 - .12 * h); p.addScaledVector(R.V[i], h); });
      for (let it = 0; it < 7; it++) { for (const [a, b, l, s, lo] of R.S) { const A = R.P[a], B = R.P[b], dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z, d = Math.hypot(dx, dy, dz) || 1e-6; if (lo && d >= l) continue; const f = (d - l) / d * .5 * s; A.x += dx * f; A.y += dy * f; A.z += dz * f; B.x -= dx * f; B.y -= dy * f; B.z -= dz * f; } R.P.forEach((p, i) => { if (R.wall) R.wall(p, i, R.rad[i]); const g = R.ground(p.x, p.z, p.y) + R.rad[i]; if (p.y < g) p.y = g; }); }
      R.P.forEach((p, i) => { R.V[i].copy(p).sub(R.O[i]).multiplyScalar(1 / h); if (R.V[i].y > 4.2) R.V[i].y = 4.2; const g = R.ground(p.x, p.z, p.y) + R.rad[i]; if (p.y <= g + .012) { const f = Math.max(0, 1 - 3.4 * h); R.V[i].x *= f; R.V[i].z *= f; if (R.V[i].y > 0) R.V[i].y *= .35; } });
    }
    const { P, P0, ix } = R, V3 = THREE.Vector3, F = (Q) => { const up = new V3().copy(Q[ix['Neck']]).sub(Q[ix['Pelvis']]).normalize(), r = new V3().copy(Q[ix['R UpperArm']]).sub(Q[ix['L UpperArm']]).add(new V3().copy(Q[ix['R Thigh']]).sub(Q[ix['L Thigh']])).normalize(), b = new V3().crossVectors(r, up).normalize(); r.crossVectors(up, b); return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(r, up, b)); };
    const dT = F(P).multiply(F(P0).invert()), base = new THREE.Quaternion(), d0 = new V3(), d1 = new V3(), q = new THREE.Quaternion(), g = new THREE.Quaternion(), G = this.gq, seg = { 'L UpperArm': 'L Forearm', 'R UpperArm': 'R Forearm', 'L Forearm': 'L Hand', 'R Forearm': 'R Hand', 'L Thigh': 'L Calf', 'R Thigh': 'R Calf', 'L Calf': 'L Foot', 'R Calf': 'R Foot' }, rot = {};
    this.man.bones.forEach((b, i) => { const k = b.n; if (seg[k]) { d0.copy(P0[ix[seg[k]]]).sub(P0[ix[k]]).normalize().applyQuaternion(dT); d1.copy(P[ix[seg[k]]]).sub(P[ix[k]]).normalize(); rot[k] = q.setFromUnitVectors(d0, d1).clone().multiply(dT); } else if (b.p >= 0 && rot[this.man.bones[b.p].n] && !/Clavicle|Thigh/.test(k)) rot[k] = rot[this.man.bones[b.p].n]; else rot[k] = dT; g.set(R.g0[i * 4], R.g0[i * 4 + 1], R.g0[i * 4 + 2], R.g0[i * 4 + 3]).premultiply(rot[k]); G[i * 4] = g.x; G[i * 4 + 1] = g.y; G[i * 4 + 2] = g.z; G[i * 4 + 3] = g.w; });
    this.pos.copy(P[0]); const v = [0, 0, 0], T = this.gt, o = this.off; T[0] = T[1] = T[2] = 0; for (let i = 1; i < this.n; i++) { const a = this.par[i]; rotV(G, a * 4, o[i * 3], o[i * 3 + 1], o[i * 3 + 2], v); for (let k = 0; k < 3; k++) T[i * 3 + k] = T[a * 3 + k] + v[k]; } this.write();
  }
}
