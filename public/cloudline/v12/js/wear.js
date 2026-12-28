// What she wears: crowns, saddles, necklaces. Each was modelled on her own back or head and moves with the same bones, so nothing slips.
// Everything she has on is joined into one shape, so dressing up costs one more drawing however much she wears.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { SKIN, BOUNCE, lin } from './uni.js';
export const SLOTS = ['saddle', 'crown', 'neck'], COLS = 8; // each may use up to eight colours
const VS = G.HEAD + SKIN + /* glsl */`
in vec4 position, normal; in vec2 uv; in vec4 mat; in vec4 si; in vec4 sw; uniform vec3 uPal[${SLOTS.length * COLS}]; uniform mat4 viewMatrix, projectionMatrix; out vec3 vP, vN; out vec4 vC, vQ; FLAT out vec2 vM;
void main(){ vec4 a,b,c; skin(si,sw,a,b,c); vec4 p=vec4(position.xyz*2.,1.); vP=vec3(dot(a,p),dot(b,p),dot(c,p))+uAt; vec3 n=normal.xyz; vN=vec3(dot(a.xyz,n),dot(b.xyz,n),dot(c.xyz,n)); vC=vec4(uPal[int(mat.y+.5)],normal.w); vQ=vec4(uv*4.,position.w*.0625,0.); vM=mat.xz; gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const FS = G.HEAD + G.WORLD + G.SHADOW + G.FOG + G.BUMP + BOUNCE + /* glsl */`
in vec3 vP, vN; in vec4 vC, vQ; FLAT in vec2 vM; uniform float uFlash; layout(location=0) out vec4 o;
// what a mirror there would show: a bright sky with clouds in it, the land, and the rainbow underfoot
vec3 seen(vec3 P,vec3 R,int t){ vec3 q=R*R; q*=q; q/=q.x+q.y+q.z; vec3 a=q.x*uAS[t]+q.y*(R.y>0.?uAU[t]*1.25:uAD[t]*.55)+q.z*(R.z<0.?uAF[t]:uAB[t]); float b=sin(R.x*5.3+R.z*3.1+1.)*sin(R.y*7.1-R.x*2.3+R.z*1.7); a*=.62+.78*smoothstep(-.25,.65,b); a*=mix(.50,1.,smoothstep(-.12,.10,R.y));
  if(R.y<-.02){ float x=(P.x-uBow.x+R.x*(P.y-uBow.y)/-R.y)/1.42; a+=bow(x)*uBow.z*5.*smoothstep(1.15,.85,abs(x))*smoothstep(.02,.30,-R.y); } return a/PI; }
float hash1(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
void main(){ vec3 V=uCam-vP; float dist=length(V); V/=dist; vec3 N=normalize(vN); if(dot(N,V)<0.&&(vM.x>6.5||abs(vM.x-5.)<.5)) N=-N; int m=int(vM.x+.5),par=int(vM.y+.5); vec3 al=vC.rgb; float ao=vC.a,d=vQ.z; vec2 u=vQ.xy; int k=segAt(-vP.z),t=uST[k]; vec3 L=sunDir(t); vec3 N0=N; float px=fwidth(u.x)+fwidth(u.y);
  float cut=1., gloss=0.;
  if(m<=2){ // cloth, velvet, leather
    if(par==1){ vec2 q=vec2(u.x+abs(u.y),u.x-abs(u.y))/.066; vec2 f=fract(q)-.5,w=abs(f); float e=.5-max(w.x,w.y); float fade=smoothstep(.022,.006,px); vec2 g=vec2(f.x*w.x*w.x*w.x,f.y*w.y*w.y*w.y)*16.; N=bump(N,vP,u,.5+.5*vec2(-(g.x+g.y),-(g.x-g.y)*sign(u.y))*fade,.75); cut*=mix(1.,.62+.38*smoothstep(.0,.055,e),fade*smoothstep(.006,.014,d)); }
    if(par==5){ vec2 q=vec2(u.x*17.,u.y*17.); q.x+=.5*mod(floor(q.y),2.); }
    if(par==3){ vec2 q=u/.052; q.x+=.5*mod(floor(q.y),2.); vec2 f=fract(q)-.5; float a=atan(f.y,f.x),r=length(f),s=smoothstep(.03,-.03,r-.17*(.72+.28*cos(a*5.))); al=mix(al,uPalT,s*.85*smoothstep(.030,.008,px)*step(.022,d)); gloss=s; }
    if(m==2){ float st=smoothstep(.0016,.0006,abs(d-.0075))*step(.45,fract((u.x+u.y*1.3)*62.))*smoothstep(.006,.002,px)*step(1.5,float(par)); al=mix(al,uPalT,st*.8); cut*=1.-.35*smoothstep(.0022,.0008,abs(d-.0075))*(1.-st)*smoothstep(.006,.002,px); }
  } else if(m==4){ float ph=u.x*95.+u.y; float w=6.2832*ph,fade=smoothstep(.9,.25,fwidth(ph)); N=bump(N,vP,vec2(u.x*95.,u.y),vec2(.5+.5*cos(w)*fade),.85); cut*=mix(.80,.55+.45*sin(w)*.5+.225,fade); }
  else if(m==11){ float w=u.x*6.2832*22.,fade=smoothstep(.12,.03,fwidth(u.x)); N=bump(N,vP,vec2(u.x,u.y),vec2(.5+.5*cos(w)*fade,.5),.8); cut*=mix(1.1,.95+.40*sin(w),fade); ao=.35+.65*ao; }
  float nv=clamp(dot(N,V),0.,1.),aa=ao*(.4+.6*ao); vec3 E=ambient(vP,N,k)*(t==3?1.25:t==2?1.5:1.),R=reflect(-V,N),B=bounce(vP,N); float s=shade(vP,N0,t)*flecks(vP,t,dist*.4)*smoothstep(-.1,.12,dot(N0,L)),nl=max(dot(N,L),0.); vec3 S=uSunC[t]*s,c;
  if(m==3||m==4||m==11||gloss>.5){ vec3 F=al+(1.-al)*pow(1.-nv,5.)*.7; float ro=m==3?.22:.34; c=seen(vP,R,t)*F*(.30+.70*ao)*1.15*cut+al*E/PI*(m==3?.10:.30)*ao*cut+S*F*min(ggx(N,V,L,ro),12.)*(m==3?.9:.6)*cut; }
  else if(m==5){ vec3 Q=refract(-V,N,.62),I=reflect(Q,normalize(N0+vec3(.31,.2,-.17)*sin(vP.yzx*300.))); vec3 dp=al*al*.75+al*.10; c=dp*(seen(vP,I,t)*1.15+seen(vP,-Q,t)*.45+.12)+dp*pow(max(dot(-Q,L),0.),6.)*uSunC[t]*s*.35; c+=seen(vP,R,t)*(.045+.95*pow(1.-nv,5.))+S*pow(max(dot(R,L),0.),220.)*1.6; }
  else if(m==6){ vec3 pe=.5+.5*cos(6.2832*(nv*1.1+vec3(.02,.35,.68))); c=al*(E+B)/PI*(.35+.65*ao)*.9+S*al/PI*clamp(dot(N,L)*.75+.25,0.,1.)+seen(vP,R,t)*(.07+.5*pow(1.-nv,4.))*mix(vec3(1.),pe*1.5,.4)+S*min(ggx(N,V,L,.20),12.)*.05+pe*pow(1.-nv,1.6)*.10*E/PI; }
  else if(m==7||m==8){ vec3 Bk=ambient(vP,-N,k); float g=vQ.y; vec3 a2=m==7?al*mix(vec3(.86,.70,.74),vec3(1.04),smoothstep(.0,.75,g)):al; c=(a2*E+a2*a2*Bk*.45)/PI*(.30+.70*ao)+S*(a2/PI*(clamp(dot(N,L)*.8+.2,0.,1.)+max(-dot(N,L),0.)*.5))*(.4+.6*ao)+E*.020*pow(1.-nv,2.); }
  else if(m==9){ vec3 Q=refract(-V,N,.76); c=al*(seen(vP,Q,t)*1.05+seen(vP,-Q,t)*.35+.22+.55*u.y*u.y)+seen(vP,R,t)*(.08+.92*pow(1.-nv,4.))*1.25+S*pow(max(dot(R,L),0.),160.)*1.5+(al*.6+.4)*pow(1.-nv,2.)*.22*E; }
  else if(m==10){ vec3 F=al+(1.-al)*pow(1.-nv,5.)*.7; c=seen(vP,R,t)*F*1.25*(.4+.6*ao)+S*F*min(ggx(N,V,L,.26),12.)*.8+al*al*(.42+.16*sin(uTime*2.3+vP.x*31.+vP.z*17.)); }
  else { float f=pow(1.-nv,m==1?2.2:4.); float w=m==2?0.:.15; c=al*(E+B*.6)/PI*aa*cut*(m==1?.80:1.)+S*al/PI*clamp((dot(N,L)+w)/(1.+w),0.,1.)*cut*(.4+.6*ao); if(m==1) c+=(al*.85+.05)*(E/PI*.9+S*.10*nl)*f*ao*cut; else if(m==2) c+=seen(vP,R,t)*(.035+.35*f)*(.3+.7*ao)*cut+S*min(ggx(N,V,L,.42),6.)*.05*cut; else c+=al*E/PI*f*.5; }
  c+=vec3(1.,.55,.80)*uFlash*(.25+pow(1.-nv,2.)*1.2); o=vec4(c*uAir.a+uAir.rgb,1.); }`;
const DVS = G.HEAD + SKIN + `in vec4 position, si, sw; uniform mat4 viewMatrix, projectionMatrix; void main(){ vec4 a,b,c; skin(si,sw,a,b,c); vec4 p=vec4(position.xyz*2.,1.); gl_Position=projectionMatrix*(viewMatrix*vec4(vec3(dot(a,p),dot(b,p),dot(c,p))+uAt,1.)); }`;
export class Wear {
  constructor(world, uni) {
    const blank = this.blank = new THREE.BufferGeometry(); for (const [k, T, n, nm] of [['position', Int16Array, 4, true], ['normal', Int8Array, 4, true], ['uv', Int16Array, 2, true], ['mat', Uint8Array, 4, false], ['si', Uint8Array, 4, false], ['sw', Uint8Array, 4, true]]) blank.setAttribute(k, new THREE.BufferAttribute(new T(3 * n), n, nm)); blank.setIndex(new THREE.BufferAttribute(new Uint16Array([0, 1, 2]), 1)); blank.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 3); // nothing at all, drawn once while the game loads so that the shader is ready
    this.U = { ...uni.U, uPal: { value: Array.from({ length: SLOTS.length * COLS }, () => new THREE.Vector3(1, 1, 1)) }, uPalT: { value: new THREE.Vector3(1, .8, .4) } }; this.on = {}; this.kit = null; this.objs = [];
    const FX = FS.replace('uniform float uFlash;', 'uniform float uFlash; uniform vec3 uPalT;'), put = (sc, m, order) => { const o = new THREE.Mesh(blank, m); o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = order; o.visible = false; sc.add(o); this.objs.push(o); }; put(world.main, world.mat(VS, FX, { side: THREE.DoubleSide }, this.U), -2.75); put(world.shad, world.mat(DVS, G.depthFS, { side: THREE.DoubleSide }, this.U), 0);
  }
  async load(url = new URL('../assets/wear.json', import.meta.url).href) { this.kit ||= fetch(url).then(r => { if (!r.ok) throw new Error('wear ' + r.status); return r.json(); }).then(j => { const s = atob(j.data), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); return { items: j.items, bits: j.bits, buf: b.buffer }; }).catch(e => { this.kit = null; throw e; }); return this.kit; }
  // on: { saddle: { shape, pal: ['#rrggbb', ...] }, ... }
  async dress(on) {
    const kit = Object.values(on).some(Boolean) ? await this.load() : null, list = SLOTS.map((s, i) => [i, on[s] && on[s].shape]).filter(e => e[1]); SLOTS.forEach((s, i) => { if (on[s]) on[s].pal.forEach((h, j) => this.U.uPal.value[i * COLS + j].set(...hex(h))); }); if (on.saddle) this.U.uPalT.value.copy(this.U.uPal.value[1]);
    const key = list.join(); if (key === this.key) return; this.key = key; const was = this.geos; this.geos = list.length ? ['', '.s'].map(q => join(kit, list, q)) : null; for (const g of was || []) g.dispose(); this.show();
  }
  lod(k) { if (k !== this.k) { this.k = k; this.show(); } }
  set visible(v) { this.seen = v; this.show(); }
  show(prime) { for (const o of this.objs) { o.visible = prime || (!!this.geos && this.seen !== false); o.geometry = this.geos ? this.geos[this.k || 0] : this.blank; } }
}
export const hex = h => lin(parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16));
// one shape out of many: each thing's own points, and the pearls, stones, flowers and bells set in place on it. q: the lighter make, for a run
function join(kit, list, q) {
  const parts = []; let nv = 0, ni = 0; const add = (e, i, at) => { parts.push([e, i, at, nv, ni]); nv += e.v; ni += e.i; }; for (const [i, shape] of list) { const e = kit.items[shape + q]; add(e, i); for (const at of e.at || []) add(kit.bits[at[0] + q], i, at); }
  const P = new Int16Array(nv * 4), N = new Int8Array(nv * 4), T = new Int16Array(nv * 2), K = new Uint8Array(nv * 4), I = new Uint8Array(nv * 4), W = new Uint8Array(nv * 4), X = new (nv > 65535 ? Uint32Array : Uint16Array)(ni), b = kit.buf;
  for (const [e, slot, at, v0, i0] of parts) {
    const p = new Int16Array(b, e.p, e.v * 4), n = new Int8Array(b, e.n, e.v * 4), k = new Uint8Array(b, e.m, e.v * 4), ix = new Uint16Array(b, e.ix, e.i); T.set(new Int16Array(b, e.uv, e.v * 2), v0 * 2); K.set(k, v0 * 4); for (let j = 0; j < e.i; j++) X[i0 + j] = ix[j] + v0;
    if (!at) { P.set(p, v0 * 4); N.set(n, v0 * 4); I.set(new Uint8Array(b, e.si, e.v * 4), v0 * 4); W.set(new Uint8Array(b, e.sw, e.v * 4), v0 * 4); for (let j = 0; j < e.v; j++) K[(v0 + j) * 4 + 1] += slot * COLS; continue; }
    const [, m, si, sw, col] = at, c = 32767 / 2, u = 127 / Math.max(1e-9, Math.hypot(m[0], m[3], m[6]) * 127); // where it goes, how it is turned and how large
    for (let j = 0; j < e.v; j++) { const o = (v0 + j) * 4, a = j * 4, x = p[a], y = p[a + 1], z = p[a + 2], f = n[a] * u, g = n[a + 1] * u, h = n[a + 2] * u; P[o] = m[0] * x + m[1] * y + m[2] * z + m[9] * c; P[o + 1] = m[3] * x + m[4] * y + m[5] * z + m[10] * c; P[o + 2] = m[6] * x + m[7] * y + m[8] * z + m[11] * c; P[o + 3] = p[a + 3]; N[o] = m[0] * f + m[1] * g + m[2] * h; N[o + 1] = m[3] * f + m[4] * g + m[5] * h; N[o + 2] = m[6] * f + m[7] * g + m[8] * h; N[o + 3] = n[a + 3]; I.set(si, o); W.set(sw, o); K[o + 1] = col[k[a + 1]] + slot * COLS; }
  }
  const g = new THREE.BufferGeometry(), set = (name, a, k, nm) => g.setAttribute(name, new THREE.BufferAttribute(a, k, nm)); set('position', P, 4, true); set('normal', N, 4, true); set('uv', T, 2, true); set('mat', K, 4, false); set('si', I, 4, false); set('sw', W, 4, true); g.setIndex(new THREE.BufferAttribute(X, 1)); g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 3); return g;
}
