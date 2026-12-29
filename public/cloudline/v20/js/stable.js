// The stable: a timber hall on the clouds where the unicorns live. How daylight fills it was worked out ahead of time and lies on sheets of
// its own; the low sun through the windows, her shade, the shine of floor and gold, roses, straw and dust are added here as they are drawn.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { picture } from './assets.js';
import { ROOF, HALLS } from './config.js';
const V3 = THREE.Vector3, V4 = THREE.Vector4, BASE = new URL('../assets/home/', import.meta.url).href, WOODS = ['wood', 'paint', 'stone', 'floor', 'straw'];
export const HOMESUN = [.5126, .6428, -.5693]; // towards the sun, as it stands while she is at home
const bright = (r, g, b) => new V3(r, g, b);

// --- shared by everything in the hall. Its own axes are turned half round from the world's: she looks out of the picture there
const HALL = /* glsl */`uniform sampler2D tHE; uniform vec3 uHB0,uHB1,uHO,uHome; vec3 un(vec3 c){ return c*c*8.; } vec3 own(vec3 v){ return vec3(-v.x,v.y,-v.z); }
// the hall as a polished thing at P sees it in direction R; l: how blurred
vec3 hall(vec3 P,vec3 R,float l){ vec3 p=own(P-uHome),r=own(R)+vec3(1e-5); vec3 t=max((uHB1-p)/r,(uHB0-p)/r); vec3 q=normalize(p+r*max(.05,min(t.x,min(t.y,t.z)))-uHO); return un(textureLod(tHE,vec2(atan(q.x,-q.z)*.15915494+.5,.5-asin(clamp(q.y,-1.,1.))*.31830989),l).rgb); }
`;
const VS = G.HEAD + `in vec4 p,n,u,c; uniform mat4 viewMatrix,projectionMatrix; uniform vec3 uP0,uP1,uHome; uniform vec2 uUm; out vec3 vP,vN,vC; out vec2 vUv,vL; FLAT out vec2 vK;
void main(){ vec3 q=uP0+p.xyz*uP1; vP=vec3(-q.x,q.y,-q.z)+uHome; vN=vec3(-n.x,n.y,-n.z); vUv=u.xy*uUm; vL=u.zw; vC=c.rgb*c.rgb*1.5; vK=vec2(floor(c.a*255.+.5),floor(p.w*65535.+.5)); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
// four kinds of surface, each with a short program of its own: gold; glass and flame (GLASS); the polished floor (FLOOR); timber, paint, stone and straw
const IN = `in vec3 vP,vN,vC; in vec2 vUv,vL; FLAT in vec2 vK; uniform sampler2D tHL,tHS; uniform float uGleam; layout(location=0) out vec4 o; `;
const GOLD = G.HEAD + G.WORLD + G.SHADOW + G.BUMP + HALL + IN + `void main(){ vec3 V=uCam-vP; float dist=length(V); V/=dist; vec3 N=normalize(vN),L=sunDir(1),R=reflect(-V,N); float nv=max(dot(N,V),.03); vec3 E=un(texture(tHL,vL).rgb),S=uSunC[1]*texture(tHS,vL).rgb; float occ=clamp(dot(E,vec3(.33))*.62,.12,1.); vec3 F=vec3(1.,.72,.31)*mix(vec3(1.),vC,.5); vec3 c=F*(hall(vP,R,1.6)*(.30+.80*occ)+E*.05+S*(min(ggx(N,V,L,.26),9.)*.55)); c+=pow(1.-nv,5.)*hall(vP,R,1.)*.4; o=vec4(c,gl_FragCoord.w); }`;
const GLASS = G.HEAD + G.WORLD + HALL + IN + `void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN); float nv=max(dot(N,V),0.),w=1.-nv; vec3 sh=hall(vP,reflect(-V,N),1.);
  // panes lit from outside, with lead between them
  vec2 e=vec2(abs(fract(vUv.x+.5)-.5)*.17,min(vUv.y,1.-vUv.y)*.085),fw=vec2(fwidth(vUv.x)*.17,fwidth(vUv.y)*.085); float ld=min(smoothstep(.0035,.0035+max(fw.x,.0012),e.x),smoothstep(.0045,.0045+max(fw.y,.0012),e.y)); float g=.5+.5*sin(vUv.x*3.1+floor(vUv.x+.5)*4.7)*sin(vUv.y*5.+vUv.x*1.7+vP.z*2.1); vec3 k=vC*(.70+.50*g)*(1.+.25*sin(floor(vUv.x+.5)*12.9+vC.g*7.)); vec3 c=mix(vec3(.05,.045,.05),k*2.1+k*k*.7,ld)+sh*.05;
  c=mix(c,vec3(1.5,.86,.38)*(.55+.45*uGleam)+sh*(.05+.5*w*w),step(39.,vK.y)); // the pale glass of a lamp
  c=mix(c,vec3(3.4,2.25,.75)*(.75+.25*uGleam)*(.8+.35*nv)+sh*.1,step(40.5,vK.y)); // the star over the door
  c=mix(c,vec3(13.,6.6,2.)*(.8+.2*uGleam),step(8.5,vK.x)); o=vec4(c,gl_FragCoord.w); }`;
const FS = G.HEAD + G.WORLD + G.SHADOW + G.BUMP + HALL + IN + `uniform sampler2DArray tHA; uniform vec4 uBlob[5];
#ifndef LITE
uniform sampler2DArray tHN; uniform sampler2D tHD;
#endif
#ifdef MIRROR
uniform sampler2D tHM; uniform vec2 uInvRes;
#endif
float under(vec4 b){ vec3 d=b.xyz-vP; float h=max(d.y,0.); return 1.-.62*exp(-dot(d.xz,d.xz)/(b.w*b.w*(1.+h*h*9.))*1.4)/(1.+h*h*14.); }
void main(){ float m=vK.x; vec3 V=uCam-vP; float dist=length(V); V/=dist; vec3 N0=normalize(vN),N=N0,L=sunDir(1); float k=max(m-1.,0.),tx=step(m,5.5); vec4 a=texture(tHA,vec3(vUv,min(k,4.))); vec3 al=vC*mix(vec3(1.),a.rgb,tx); float is1=1.-step(.5,abs(m-1.)),is6=1.-step(.5,abs(m-6.)),is11=step(10.5,m),is5=1.-step(.5,abs(m-5.)); al*=mix(vec3(1.),vec3(.80,.74,.68),is1)*mix(vec3(1.),vec3(.055,.050,.052),is11)*mix(vec3(1.),vec3(.85,.56,.20),is6);
#ifdef LITE
  float rough=.5;
#else
  vec3 n=texture(tHN,vec3(vUv,min(k,4.))).rgb; float rough=mix(.45,n.b,tx); N=bump(N0,vP,vUv,mix(vec2(.5),n.rg,tx),(1.1+.4*is5)*smoothstep(26.,6.,dist));
#endif
  vec3 E=un(texture(tHL,vL).rgb);
#ifndef LITE
  vec3 D=own(texture(tHD,vL).rgb*2.-1.); E*=clamp(1.+(dot(D,N)-dot(D,N0))/max(dot(D,N0),.30),.30,2.3);
#endif
  vec3 vis=texture(tHS,vL).rgb;
#ifdef FLOOR
  float sh=shade(vP,N0,1); E*=under(uBlob[0])*under(uBlob[1])*under(uBlob[2])*under(uBlob[3])*under(uBlob[4]);
#else
  float sh=1.;
#endif
  vec3 S=uSunC[1]*vis*sh; float nl=max(dot(N,L),0.),nv=max(dot(N,V),.03),occ=clamp(dot(E,vec3(.33))*.62,.12,1.); vec3 c=al/PI*(E+S*(nl+is5*.22*pow(max(dot(-V,L),0.),2.)));
#ifdef FLOOR
  float is4=1.-step(.5,abs(m-4.)),f=mix(.035+.62*pow(1.-nv,4.2)*mix(.6,1.,is4),.7,is6);
 #ifdef MIRROR
  vec2 q=gl_FragCoord.xy*uInvRes+N.xz*.030; float l=mix(2.8,1.1+rough*3.4,is4); vec3 r=textureLod(tHM,q,l).rgb*.55+textureLod(tHM,q,l+1.7).rgb*.45;
 #else
  vec3 r=hall(vP,reflect(-V,normalize(mix(N0,N,.35))),mix(3.2,1.9,is4))*mix(.55,1.,occ);
 #endif
  r*=mix(vec3(1.),vec3(1.3,.9,.4),is6); c=c*(1.-f*.8)+min(r,vec3(7.))*f; c+=S*min(ggx(N,V,L,max(rough*.6,.18)),7.)*.045;
#elif !defined(LITE)
  float is2=1.-step(.5,abs(m-2.)),g=(.030+.015*is2+.02*is11)+.42*pow(1.-nv,5.)*(1.-rough)+is6*.4; c+=hall(vP,reflect(-V,N),1.5+rough*4.5)*g*occ+S*min(ggx(N,V,L,max(rough,.22)),6.)*(.032+.018*is2);
#endif
  c=c*.985+vec3(.010,.009,.010)*min(dist*.25,3.); o=vec4(c,gl_FragCoord.w); }`;
// --- things that stand about in numbers: each brings its own light (E1 before it, E2 behind it, V how much sun, D where most light comes from)
const MANY = `in vec4 iP,iQ,iE,iF,iG,iD; uniform mat4 viewMatrix,projectionMatrix; uniform vec3 uHome; uniform float uTime; out vec3 vP,vN,vE,vB,vS,vD; vec3 qr(vec4 q,vec3 v){ return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
void lit(){ vE=iE.rgb*iE.rgb*8.; vec3 b=vec3(iE.a,iF.rg); vB=b*b*8.; vS=vec3(iF.ba,iG.r); vD=vec3(-iD.x,iD.y,-iD.z); }
`, SEEN = `in vec3 vP,vN,vE,vB,vS,vD; `;
const LVS = G.HEAD + MANY + `in vec3 p; in vec4 n; in vec2 u; out vec2 vUv; out vec2 vT; void main(){ lit(); vec3 q=p; float t=uTime*1.3+iP.x*7.+iP.z*3.; q.z+=q.y*q.y*.10*sin(t)+q.x*q.y*.06*sin(t*1.7); vec3 w=iP.xyz+qr(iQ,q*iP.w); vP=vec3(-w.x,w.y,-w.z)+uHome; vec3 k=qr(iQ,n.xyz); vN=vec3(-k.x,k.y,-k.z); float id=floor(iG.g*255.+.5); vUv=(vec2(mod(id,4.),floor(id*.25))+vec2(u.x,1.-u.y))*vec2(.25,.5); vT=vec2(iG.b*1.5,id); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const LFS = G.HEAD + G.WORLD + G.SHADOW + G.BUMP + HALL + SEEN + `in vec2 vUv,vT; uniform sampler2D tHF,tHG; layout(location=0) out vec4 o; void main(){ vec4 x=texture(tHF,vUv); if((x.a-.5)/max(fwidth(x.a),.10)+.5<.5) discard; vec3 V=normalize(uCam-vP),N0=normalize(vN),L=sunDir(1); float sd=gl_FrontFacing?1.:-1.; vec3 N=N0*sd;
#ifndef LITE
  N=bump(N,vP,vUv,texture(tHG,vUv).rg,1.5);
#endif
  vec3 al=x.rgb*x.rgb*vec3(.52,.60,.42)*vT.x,th=al*vec3(1.25,1.35,.45); if(sd<0.) al=mix(al,vec3(dot(al,vec3(.33)))*vec3(1.,1.12,.9),.35)*1.15; vec3 E=sd>0.?vE:vB,B=sd>0.?vB:vE,S=uSunC[1]*vS; float nl=dot(N,L); E*=clamp(1.+dot(vD,N-N0*sd)*1.1,.4,1.9); vec3 c=(al*E+th*B*.55+S*(al*max(nl,0.)+th*max(-nl,0.)*.85))/PI; vec3 R=reflect(-V,N); float f=.035+.35*pow(1.-max(dot(N,V),0.),5.); c+=hall(vP,R,3.2)*f*clamp(dot(E,vec3(.4)),.15,1.)*.8+S*min(ggx(N,V,L,.42),4.)*.04; o=vec4(c,gl_FragCoord.w); }`;
const RVS = G.HEAD + MANY + `in vec3 p; in vec4 n,c; out vec3 vK; FLAT out vec2 vT; void main(){ lit(); vec3 w=iP.xyz+qr(iQ,p*iP.w); vP=vec3(-w.x,w.y,-w.z)+uHome; vec3 k=qr(iQ,n.xyz); vN=vec3(-k.x,k.y,-k.z); vK=c.rgb; vT=vec2(floor(iG.g*255.+.5),iG.b*1.5); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const RFS = G.HEAD + G.WORLD + G.BUMP + SEEN + `in vec3 vK; FLAT in vec2 vT; layout(location=0) out vec4 o; void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN),L=sunDir(1); if(dot(N,V)<0.) N=-N; int k=int(vT.x+.5); vec3 a=k==0?vec3(.93,.20,.36):k==1?vec3(.97,.62,.66):k==2?vec3(.98,.86,.70):vec3(.95,.38,.50),b=k==0?vec3(.98,.46,.58):k==1?vec3(1.,.86,.86):k==2?vec3(1.,.96,.88):vec3(1.,.66,.70); vec3 al=mix(a*vec3(.80,.62,.60),b,smoothstep(.15,1.,vK.r)*.75+.25*vK.g)*vT.y; al=mix(vec3(.55,.62,.25)*.8,al,smoothstep(.0,.22,vK.r)); float ao=vK.b*vK.b; vec3 S=uSunC[1]*vS; float nl=dot(N,L); vec3 E=vE*clamp(1.+dot(vD,N)*.7-.25,.35,1.7);
  vec3 c=al/PI*(E*(.22+.78*ao)+S*(clamp(nl*.75+.25,0.,1.)*(.35+.65*ao)+max(-nl,0.)*.40))+al*al/PI*(vE*.30+S*.16)*(1.-ao)*.8; float w=pow(1.-max(dot(N,V),0.),3.); c+=E*.05*w+S*w*.03; o=vec4(c,gl_FragCoord.w); }`;
const SVS = G.HEAD + MANY + `in vec3 p; in vec4 n; out vec3 vC; void main(){ lit(); vec3 q=p*vec3(.0042,iP.w,.0024); q.z+=(p.y-.5)*(p.y-.5)*iP.w*.10*(fract(iP.x*91.7)-.3); q=qr(iQ,q)+iP.xyz; vP=vec3(-q.x,q.y,-q.z)+uHome; vec3 k=qr(iQ,n.xyz); vN=vec3(-k.x,k.y,-k.z); vC=mix(vec3(.80,.60,.24),vec3(.88,.74,.42),fract(iP.z*57.3))*iG.b*1.5; gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const SFS = G.HEAD + G.WORLD + G.SHADOW + G.BUMP + SEEN + `in vec3 vC; layout(location=0) out vec4 o; void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN),L=sunDir(1); vec3 S=uSunC[1]*vS*shade(vP,vec3(0.,1.,0.),1); vec3 c=vC/PI*(vE+S*clamp(dot(N,L)*.8+.2,0.,1.))+S*min(ggx(N,V,L,.35),3.)*.03; o=vec4(c,gl_FragCoord.w); }`;
const TVS = G.HEAD + `in vec3 p; in vec4 n,e; uniform mat4 viewMatrix,projectionMatrix; uniform vec3 uHome; out vec3 vP,vN,vE; out float vS; void main(){ vP=vec3(-p.x,p.y,-p.z)+uHome; vN=vec3(-n.x,n.y,-n.z); vE=e.rgb*e.rgb*8.; vS=n.w; gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const TFS = G.HEAD + G.WORLD + `in vec3 vP,vN,vE; in float vS; layout(location=0) out vec4 o; void main(){ vec3 N=normalize(vN); vec3 al=mix(vec3(.11,.16,.05),vec3(.20,.13,.07),smoothstep(.2,1.4,sin(vP.y*9.+vP.x*5.)+1.)); o=vec4(al/PI*(vE+uSunC[1]*vS*max(dot(N,sunDir(1)),0.)),gl_FragCoord.w); }`;
// names, in gold leaf on the boards
const NVS = G.HEAD + `in vec3 p; in vec2 u; uniform mat4 viewMatrix,projectionMatrix; uniform vec3 uHome; out vec3 vP; out vec2 vUv; void main(){ vP=vec3(-p.x,p.y,-p.z)+uHome; vUv=u; gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const NFS = G.HEAD + G.WORLD + HALL + `in vec3 vP; in vec2 vUv; uniform sampler2D tHW; uniform float uOn[10]; layout(location=0) out vec4 o; void main(){ float a=texture(tHW,vUv).r; vec3 V=normalize(uCam-vP); vec2 g=vec2(dFdx(a),dFdy(a)); vec3 N=normalize(vec3(0.,0.,-1.)+vec3(g*.8,0.)); vec3 c=vec3(1.,.74,.34)*(hall(vP,reflect(-V,N),2.2)*.75+.55); o=vec4(c*a,a); }`;
// dust in the sunbeams: seen only where the sun comes through
const DVS = G.HEAD + `in vec3 position; in vec4 iA; uniform mat4 viewMatrix,projectionMatrix; uniform vec3 uHome,uSunD[2]; uniform vec4 uHK; uniform float uTime,uFoc; uniform sampler2D tHK; out vec2 vQ; out vec3 vC; void main(){ vec3 q=fract(iA.xyz+vec3(sin(uTime*.05+iA.w*40.)*.05,uTime*.004*(iA.w-.3),uTime*.003))*vec3(4.2,3.6,15.)+vec3(-2.1,.05,-11.); q+=.12*sin(uTime*(.3+iA.w*.3)+iA.zxy*30.); vec3 s=vec3(-uSunD[0].x,uSunD[0].y,-uSunD[0].z); vec2 k=q.xz-s.xz/s.y*q.y; vec3 v=textureLod(tHK,(k-uHK.xz)/uHK.yw,1.).rgb; vec3 w=vec3(-q.x,q.y,-q.z)+uHome; vec4 e=viewMatrix*vec4(w,1.); float tw=.55+.45*sin(uTime*(1.+iA.w*2.)+iA.x*60.),z=.0032+.0045*iA.w; float r=max(z,.9*-e.z/uFoc); vC=v*vec3(3.4,2.9,2.2)*tw*(z*z/(r*r))*smoothstep(.6,1.6,-e.z); e.xy+=position.xy*r*2.; vQ=position.xy; gl_Position=projectionMatrix*e; }`;
const DFS = G.HEAD + `in vec2 vQ; in vec3 vC; layout(location=0) out vec4 o; void main(){ float d=dot(vQ,vQ); o=vec4(vC*exp(-d*4.5)*step(d,1.),0.); }`;
// sunbeams as soft panes of light, for whoever cannot have them worked out in the air itself
const BVS = G.HEAD + `in vec3 p; in vec3 u; uniform mat4 viewMatrix,projectionMatrix; uniform vec3 uHome; out vec3 vQ; out vec3 vP; void main(){ vP=vec3(-p.x,p.y,-p.z)+uHome; vQ=u; gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const BFS = G.HEAD + `in vec3 vQ,vP; uniform vec3 uCam; uniform float uTime; layout(location=0) out vec4 o; void main(){ float e=smoothstep(0.,.35,vQ.x)*smoothstep(1.,.65,vQ.x),n=.75+.25*sin(vQ.x*9.+vQ.z*5.+uTime*.12)*sin(vQ.x*23.+uTime*.07); float d=length(vP-uCam); o=vec4(vec3(1.,.86,.66)*e*n*mix(.13,.035,vQ.y)*smoothstep(.8,3.2,d),0.); }`;

const sub = (b, [o, n, t]) => new ({ uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array, uint32: Uint32Array, float32: Float32Array })[t](b, o, n);
async function shape(name) { const r = await fetch(BASE + name + '.json'); if (!r.ok) throw new Error(name + ' ' + r.status); const j = await r.json(), s = atob(j.data), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); delete j.data; j.get = k => sub(b.buffer, j.at[k]); return j; }
function stack(pics, size, srgb, aniso) { // several pictures in one, drawn at one size
  const c = document.createElement('canvas'), N = size * size * 4, data = new Uint8Array(N * pics.length); c.width = c.height = size; const g = c.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' }); g.imageSmoothingQuality = 'high'; pics.forEach((t, i) => { g.drawImage(t.image, 0, 0, size, size); data.set(g.getImageData(0, 0, size, size).data, N * i); }); const t = new THREE.DataArrayTexture(data, size, size, pics.length); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true; t.onUpdate = () => { t.image.data = null; t.onUpdate = null; }; return t;
}
export class Stable {
  constructor(world) { this.world = world; this.q = world.q; this.objs = []; this.on = false; this.ready = null; this.gate = {}; this.t = 0; }
  // everything is fetched once, when it is first wanted. give: hand a picture to the chip and wait until it is there
  load(give = async () => { }) { return this.ready ||= this._load(give).catch(e => { this.ready = null; throw e; }); }
  async _load(give) {
    const { q, world } = this, lite = !!q.lite, name = lite ? 'light' : 'full', s = lite ? 't' : '', big = q.texSize >= 2048 ? 2048 : q.texSize, an = q.aniso, o = { mips: false }, wa = WOODS.map(k => picture(`home/${k}${s}_a.webp`, {})), wn = WOODS.map(k => picture(`home/${k}${s}_n.webp`, {}));
    const [d, L, S, D, E, K, F, N] = await Promise.all([shape(name), picture(`home/${name}_l.webp`, o), picture(`home/${name}_s.webp`, o), lite ? null : picture(`home/${name}_d.webp`, o), picture('home/hall.webp', {}), picture('home/sun.webp', {}), picture('home/leaf_a.webp', { srgb: false, aniso: Math.min(4, an) }), lite ? null : picture('home/leaf_n.webp', {})]), A = stack(await Promise.all(wa), big, true, an), B = stack(await Promise.all(wn), big, false, lite ? 2 : an);
    for (const [t, n] of [[A, 'hA'], [B, 'hN'], [L, 'hL'], [S, 'hS'], [E, 'hE'], [K, 'hK'], [F, 'hF']]) await give(t, n); this.d = this.far = d; const v = x => ({ value: x }), u = this.u = { tHA: v(A), tHN: v(B), tHL: v(L), tHS: v(S), tHD: v(D), tHE: v(E), tHK: v(K), tHF: v(F), tHG: v(N), tHM: v(null), uHB0: v(bright(-2.6, 0, -12.6)), uHB1: v(bright(2.6, 6.2, 9.5)), uHO: v(bright(0, 1.55, 0)), uHome: v(new V3(0, ROOF, 0)), uP0: v(new V3(...d.p0)), uP1: v(new V3(...d.p1)), uUm: v(new THREE.Vector2(...d.um)), uGleam: v(1), uHK: v(new V4(...this.far.sun)) }; this.sunK = K;
    const M = world.main, put = (g, m, order) => { const x = new THREE.Mesh(g, m); x.frustumCulled = false; x.matrixAutoUpdate = false; x.renderOrder = order; x.visible = false; M.add(x); this.objs.push(x); return x; }, at = (k, n, norm) => new THREE.BufferAttribute(d.get(k), n, norm), defs = { ...(q.mirror ? { MIRROR: 1 } : {}) };
    { const base = { p: at('p', 4, true), n: at('n', 4, true), u: at('u', 4, true), c: at('c', 4, true) }, ix = new THREE.BufferAttribute(d.get('i'), 1), part = ([a, n]) => { const g = new THREE.BufferGeometry(); for (const k in base) g.setAttribute(k, base[k]); g.setIndex(ix); g.setDrawRange(a, n); return g; }, floor = world.mat(VS, FS, {}, u, { FLOOR: 1, ...defs }), rest = world.mat(VS, FS, {}, u); this.floor = put(part(d.runs[0]), floor, -4.2); this.walls = put(part(d.runs[1]), rest, -2.2); put(part(d.runs[2]), world.mat(VS, GOLD, {}, u), -2.15); put(part(d.runs[3]), world.mat(VS, GLASS, {}, u), -2.12); for (let i = 1; i <= 10; i++) this.gate[i] = put(part(d.runs[3 + i]), rest, -2.1); }
    // leaves, roses, straw, stems
    const many = (k, g, n0 = 0, n1 = 1e9) => { const P = d.get(k), n = P.length / 4, e = Math.min(n, n1), I = new THREE.InstancedInterleavedBuffer(d.get(k + 'E'), 12), ia = (a, z, nm) => new THREE.InstancedBufferAttribute(a.subarray(n0 * z, e * z), z, nm); const h = new THREE.InstancedBufferGeometry(); for (const x in g.at) h.setAttribute(x, g.at[x]); h.setIndex(g.ix); h.setAttribute('iP', ia(P, 4)); h.setAttribute('iQ', ia(d.get(k + 'Q'), 4, true)); h.setAttribute('iD', ia(d.get(k + 'D'), 4, true)); const E8 = new THREE.InstancedInterleavedBuffer(d.get(k + 'E').subarray(n0 * 12, e * 12), 12); ['iE', 'iF', 'iG'].forEach((x, i) => h.setAttribute(x, new THREE.InterleavedBufferAttribute(E8, 4, i * 4, true))); h.instanceCount = e - n0; return h; }, DS = THREE.DoubleSide;
    const small = this.small = []; small.push(put(many('leaf', { at: { p: at('lp', 3), n: at('ln', 4, true), u: at('lu', 2) }, ix: at('li', 1) }), world.mat(LVS, LFS, { side: DS }, u), -2.0));
    { const m = world.mat(RVS, RFS, { side: DS }, u), P = d.get('rose'), n = P.length / 4, near = z => { let i = 0; while (i < n && P[i * 4 + 2] > z) i++; return i; }, fine = q.near ? 3.5 : 0, cut = lite ? [0, near(-5)] : [near(-6.5 - fine), near(-10.5 - fine)], r = i => ({ at: { p: at(`r${i}p`, 3), n: at(`r${i}n`, 4, true), c: at(`r${i}c`, 4, true) }, ix: at(`r${i}i`, 1) }), k = lite ? 1 : 0; [[0, cut[0], q.near ? 0 : 1 - k], [cut[0], cut[1], 1 - k], [cut[1], n, 2 - k]].forEach(([a, b, i]) => { if (b > a) small.push(put(many('rose', r(i), a, b), m, -2.05)); }); }
    { const p = [], n = [], ix = []; for (const [nx, nz, c] of [[0, 1, [[-1, 1], [1, 1]]], [1, 0, [[1, 1], [1, -1]]], [0, -1, [[1, -1], [-1, -1]]], [-1, 0, [[-1, -1], [-1, 1]]]]) { const a = p.length / 3; for (const y of [0, .5, 1]) for (const [x, z] of c) { p.push(x * .5, y, z * .5); n.push(nx * 127, 0, nz * 127, 0); } for (const j of [0, 2]) ix.push(a + j, a + j + 1, a + j + 3, a + j, a + j + 3, a + j + 2); } small.push(put(many('straw', { at: { p: new THREE.BufferAttribute(new Float32Array(p), 3), n: new THREE.BufferAttribute(new Int8Array(n), 4, true) }, ix: new THREE.BufferAttribute(new Uint16Array(ix), 1) }), world.mat(SVS, SFS, { side: DS }, u), -2.02)); }
    { const g = new THREE.BufferGeometry(); g.setAttribute('p', at('sp', 3)); g.setAttribute('n', at('sn', 4, true)); g.setAttribute('e', at('se', 4, true)); g.setIndex(at('si', 1)); put(g, world.mat(TVS, TFS, {}, u), -2.04); }
    // dust, and for the lighter pictures the beams
    const add = { transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor };
    { const n = lite ? 260 : 1100, a = new Float32Array(n * 4), g = new THREE.InstancedBufferGeometry(); let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647; for (let i = 0; i < a.length; i++) a[i] = rnd(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute('iA', new THREE.InstancedBufferAttribute(a, 4)); g.instanceCount = n; put(g, world.mat(DVS, DFS, add, u), 47); }
    if (!q.air) { const p = [], w = [], ix = [], B = 2.77, D3 = [-HOMESUN[0], HOMESUN[1], -HOMESUN[2]]; for (let k = -4; k <= 2; k++) for (let j = 0; j < 3; j++) { const zc = k * B, low = k > 0 ? 1.2 : 3.35, y0 = low + (4.7 - low) * (j + .2) / 3, y1 = low + (4.7 - low) * (j + 1) / 3, a = p.length / 3, len = Math.min(6.2, y0 / D3[1]); for (const e of [0, 1]) for (const [z, y, i] of [[zc - .95, y0, 0], [zc + .95, y1, 1]]) { p.push(-2.44 - D3[0] * len * e, y - D3[1] * len * e, z - D3[2] * len * e); w.push(i, e, k * 1.7 + j); } ix.push(a, a + 1, a + 3, a, a + 3, a + 2); } const g = new THREE.BufferGeometry(); g.setAttribute('p', new THREE.BufferAttribute(new Float32Array(p), 3)); g.setAttribute('u', new THREE.BufferAttribute(new Float32Array(w), 3)); g.setIndex(ix); put(g, world.mat(BVS, BFS, { side: DS, ...add }, u), 45); }
    this.boards = null; return this;
  }
  // the names on the boards. who: { stall number: name }
  names(who, font) {
    const c = this.sheet ||= document.createElement('canvas'), W = 1024, H = 1280, g = c.getContext('2d'); c.width = W; c.height = H; g.fillStyle = '#000'; g.fillRect(0, 0, W, H); g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle';
    for (const i in who) { const k = i - 1, x = (k % 2) * 512 + 256, y = (k >> 1) * 256 + 128; let z = 168; g.font = `600 ${z}px ${font}`; const w = g.measureText(who[i]).width; if (w > 440) { z *= 440 / w; g.font = `600 ${z}px ${font}`; } g.fillText(who[i], x, y + z * .04); }
    if (this.boards) { this.u.tHW.value.needsUpdate = true; return; } const t = new THREE.CanvasTexture(c); t.flipY = false; t.colorSpace = THREE.NoColorSpace; t.anisotropy = this.q.aniso; this.u.tHW = { value: t }; const p = [], u = [], ix = []; for (const s of this.d.signs) { const k = s.stall - 1, a = p.length / 3, [x, y, z] = s.at, e = [(k % 2) * .5, (k >> 1) * .2]; for (const [i, j] of [[0, 0], [1, 0], [1, 1], [0, 1]]) { p.push(x + (i - .5) * .54, y + (.5 - j) * .27, z + .002); u.push(e[0] + i * .5, e[1] + j * .2); } ix.push(a, a + 3, a + 2, a, a + 2, a + 1); }
    const g3 = new THREE.BufferGeometry(); g3.setAttribute('p', new THREE.BufferAttribute(new Float32Array(p), 3)); g3.setAttribute('u', new THREE.BufferAttribute(new Float32Array(u), 2)); g3.setIndex(ix); const m = new THREE.Mesh(g3, this.world.mat(NVS, NFS, { transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor }, this.u)); m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = 40; m.visible = this.on; this.world.main.add(m); this.objs.push(m); this.boards = m;
  }
  // open: which stalls' unicorns have come to live here
  show(on, open = this.open) { this.on = on; this.open = open; for (const o of this.objs) o.visible = on; if (on && open) for (const i in this.gate) this.gate[i].visible = !open.has(+i); }
  place(x, z) { this.u.uHome.value.set(x, ROOF, z); }
  step(dt) { this.t += dt; const t = this.t; if (this.u) this.u.uGleam.value = .93 + .05 * Math.sin(t * 7.3) * Math.sin(t * 3.1) + .03 * Math.sin(t * 17.); }
  // lamps and the strings of little lights glow a little into the air
  glow(G) { const h = this.u.uHome.value, k = this.u.uGleam.value; for (const [x, y, z] of this.d.lamps) if (z < 3) { G.add(h.x - x, h.y + y, h.z - z, .62, .62 * k, .34 * k, .13 * k, 0); } for (const [i, [x, y, z]] of this.d.bulbs.entries()) if (z < 2.5) { const w = .75 + .25 * Math.sin(this.t * 1.7 + i * 2.4); G.add(h.x - x, h.y + y, h.z - z, .085, 2.6 * w, 1.75 * w, .85 * w, 0); } }
}
// light on whoever stands in the hall, for the shaders that everything else uses: from six sides, as worked out on the spot
export const homely = (e, k = 1) => ({ AU: e[2].map(v => v * k), AD: e[3].map(v => v * k), AS: e[0].map((v, i) => (v + e[1][i]) * .5 * k), AF: e[4].map(v => v * k), AB: e[5].map(v => v * k) });
export { HALLS };
