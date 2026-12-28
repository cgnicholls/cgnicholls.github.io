// What lies beyond the bridge: a city on the left, the river with the sun on it, a far bank in the haze. Also the people on the platforms.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { rng, lerp, ABUT, SIDE, SPAN } from './config.js';
const FOGOUT = /* glsl */`
vec3 fogOut(vec3 col,vec3 P,float dens){ // tunnel air up to the bridge, then open air all the way
  vec3 D=P-uCam; float L=length(D); vec3 d=D/L; float s0=-uCam.z,s1=-P.z,ds=max(s1-s0,.01),T=1.; vec3 acc=vec3(0.); float used=0.;
  for(int i=0;i<6;i++){ if(uST[i]==3||uSS[i]>s1) break; float a=max(s0,uSS[i]),b=min(s1,uSS[i+1]); if(b>a){ float l=L*(b-a)/ds; used+=l; float k=exp(-l*uFogD[uST[i]]); acc+=T*(1.-k)*uFogC[uST[i]]; T*=k; } }
  float k=exp(-(L-used)*dens*exp(-max(P.y-5.,0.)*.0060)); acc+=T*(1.-k)*fogCol(3,d); T*=k; return col*T+acc; }
`;
const CITYVS = G.HEAD + /* glsl */`in vec3 position; in vec3 normal; in vec4 iP; in vec4 iS; in vec4 iT; uniform mat4 viewMatrix, projectionMatrix; uniform float uZ, uLen; out vec3 vP; out vec3 vL; flat out vec3 vN; flat out vec4 vS; flat out vec4 vT;
void main(){ vec3 p=position*iS.xyz; vL=p; vN=normal; vS=iS; vT=iT; vP=p+iP.xyz+vec3(0.,0.,uZ-iP.w*uLen); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const CITYFS = G.HEAD + G.WORLD + G.VOLUME + G.FOG + G.SKYTEX + FOGOUT + /* glsl */`
in vec3 vP; in vec3 vL; flat in vec3 vN; flat in vec4 vS; flat in vec4 vT; uniform int uCk; layout(location=0) out vec4 o;
float h1(vec2 p){ return fract(sin(dot(p,vec2(41.3,289.1))+vS.w*917.)*43758.5453); }
float bx(vec2 f,vec2 a,vec2 b,vec2 w){ vec2 l=smoothstep(a-w,a+w,f)*(1.-smoothstep(b-w,b+w,f)); return l.x*l.y; }
void main(){ vec3 V=normalize(uCam-vP),N=vN; int st=int(floor(vT.w)); float seed=vS.w; vec3 alb=vT.rgb; vec2 u=abs(N.x)>.5?vec2(vL.z,vL.y):vec2(vL.x,vL.y); vec3 E=volume(uCk,vec3(sign(N.x)*4.,9.5,-uSS[uCk]-60.),N);
  float low=.35+.65*smoothstep(-6.,70.,vP.y); E*=low; vec3 L; float sh=smoothstep(0.,26.,vP.y-(-8.+seed*seed*74.)); float nl=max(dot(N,uSunDir),0.);
  if(N.y>.5||st==3){ vec3 a=st==3?vec3(.050,.055,.050)*(.7+.6*h1(floor(vP.xz/19.))):alb*.55; L=a*(E+uSunCol*nl*(st==3?.35:sh)*1.)/PI; }
  else {
    float bay=st==2?1.55:mix(1.75,2.7,fract(seed*7.7)),fl=st==2?3.7:3.35; vec2 g=u/vec2(bay,fl)+vec2(.5,0.); vec2 id=floor(g),f=fract(g),w=max(fwidth(g)*.75,vec2(.012)); vec2 a=st==2?vec2(.045,.10):vec2(.27-.08*fract(seed*3.1),.20),b=st==2?vec2(.955,.97):vec2(.73+.08*fract(seed*3.1),.80); float area=(b.x-a.x)*(b.y-a.y); float win=mix(bx(f,a,b,min(w,.45)),area,smoothstep(.45,1.1,max(w.x,w.y)));
    // cornices, piers and plant floors break up the grid
    float band=st==2?0.:step(.86,fract(g.y/11.+seed)); float top=st==2?0.:step(vS.y-5.2,vL.y); band=max(band,top); win*=1.-band; float bays=floor(3.+fract(seed*5.3)*2.99), pr=st==2?0.:smoothstep(.13,.07,min(fract(g.x/bays),1.-fract(g.x/bays))*bays/2.); win*=1.-pr; alb*=1.+.16*pr+.10*top; alb*=1.-.55*smoothstep(1.1,0.,abs(vS.y-5.6-vL.y))*(1.-step(1.9,float(st))); float pier=st==1?smoothstep(.10,.06,abs(fract(g.x/3.)-.5)-.40):0.; win*=1.-pier*.7; alb*=1.-.22*band*(1.-top); alb*=.86+.28*h1(vec2(floor(g.x/3.),7.));
    vec3 dirt=alb*(.80+.20*smoothstep(0.,40.,vL.y)); vec3 wall=dirt*(E+uSunCol*nl*sh)/PI;
    float r1=h1(id),r2=h1(id+17.3); vec3 nn=normalize(N+vec3(r1-.5,r2-.5,r1*r2-.25)*(st==2?.030:.055)*(1.-abs(N))); vec3 R=reflect(-V,nn); float up=smoothstep(-.02,.10,R.y); vec3 sky=skyTex(normalize(vec3(R.x,max(R.y,.015),R.z))); sky=min(sky,vec3(9.)); vec3 opp=vec3(.055,.060,.075)*(.5+r2); // the block across the street
    float open=N.x>.5?smoothstep(14.,60.,vP.y+20.+seed*30.):smoothstep(30.,110.,vP.y-20.); vec3 rf=mix(opp,sky,open*up); float fr=(st==2?.20:.10)+.80*pow(1.-max(dot(V,N),0.),5.); fr=min(fr,.85); vec3 room=vec3(.018,.020,.024)*(1.+2.*r2); float on=step(st==2?.955:.93,r1); room+=on*vec3(1.05,.66,.30)*(.35+.9*r2); vec3 pane=mix(room,rf*(st==2?vT.rgb*.6+.55:vec3(1.)),fr);
    pane+=uSunCol*pow(max(dot(R,uSunDir),0.),220.)*.5*sh*(N.x>.5?1.:0.); L=mix(wall,pane,win); }
  L=fogOut(L,vP,.00100);
#ifdef REFL
  o=vec4(L,14.);
#else
  o=vec4(L,gl_FragCoord.w);
#endif
}`;
const WATERVS = G.HEAD + `in vec3 position; uniform mat4 viewMatrix, projectionMatrix; uniform vec3 uCam; uniform float uWy; out vec3 vP; void main(){ vP=vec3(position.x*3600.+uCam.x+1500.,uWy,position.y*3600.+uCam.z-3000.); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const WATERFS = G.HEAD + G.WORLD + G.FOG + G.SKYTEX + FOGOUT + /* glsl */`in vec3 vP; uniform float uOz; layout(location=0) out vec4 o;
float n2(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); vec4 h=fract(sin(vec4(0.,1.,57.,58.)+mod(i.x,289.)+mod(i.y,289.)*57.)*43758.5453); return mix(mix(h.x,h.y,f.x),mix(h.z,h.w,f.x),f.y); }
void main(){ vec3 D=uCam-vP; float d=length(D); vec3 V=D/d; vec2 p=vec2(vP.x,vP.z-uOz); float t=uTime,e=.35,near=exp(-d*.0045); vec2 q=p*.16+vec2(t*.22,t*.10); float a=n2(q),bx=n2(q+vec2(e,0.)),by=n2(q+vec2(0.,e)); vec2 s=vec2(a-bx,a-by)/e*.34; q=p*.047+vec2(-t*.05,t*.09); a=n2(q); s+=vec2(a-n2(q+vec2(e,0.)),a-n2(q+vec2(0.,e)))/e*.22; q=p*.55-vec2(t*.5,t*.3); a=n2(q); s+=vec2(a-n2(q+vec2(e,0.)),a-n2(q+vec2(0.,e)))/e*.24*near; s*=.30+.70*near;
  vec3 N=normalize(vec3(s.x*.5,1.,s.y*.5)); vec3 R=reflect(-V,N); R.y=abs(R.y)+.03; R=normalize(R); float f=.02+.98*pow(1.-max(dot(V,N),0.),5.); f=min(f,.72); vec3 L=mix(vec3(.012,.026,.034),skyTex(R)*.82,f);
  vec3 H=normalize(V+uSunDir); vec2 m=H.xz/H.y-s*.30; float sg=.085+.03*(1.-near); float D2=exp(-dot(m,m)/(2.*sg*sg))*.42; float sp=mix(1.,smoothstep(.52,.80,n2(p*.42+vec2(t*.9,-t*.7)))*3.2,.80*near+.12); L+=uSunCol*D2*sp*(.10+f)*2.6; L=min(L,vec3(12.)); L=fogOut(L,vP,.00100); o=vec4(L,gl_FragCoord.w); }`;
const FOLKVS = G.HEAD + G.WORLD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; out vec3 vP; out vec2 v; flat out vec4 vA; void main(){ vec2 f=normalize(uCam.xz-iA.xz); vec3 r=vec3(f.y,0.,-f.x); float sx=iB.y; v=vec2(position.x*sx*.5+.5,position.y*.5+.5); vP=iA.xyz+r*position.x*.5*iB.z+vec3(0.,(position.y*.5+.5)*2.*iB.z-.02,0.); vA=vec4(iB.x,iA.w,0.,0.); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const FOLKFS = G.HEAD + G.WORLD + G.VOLUME + G.FOG + `in vec3 vP; in vec2 v; flat in vec4 vA; uniform sampler2D tPeople; layout(location=0) out vec4 o; void main(){ vec4 c=texture(tPeople,vec2((vA.x+clamp(v.x,.01,.99))/8.,v.y)); if(c.a<.45) discard; float w; int nx; int k=segAt(-vP.z,w,nx); vec3 q=vP; q.x=clamp(q.x,-11.5,11.5); q.y+=.3; vec3 E=ambient(q,normalize(vec3(uCam.x-vP.x,1.2,uCam.z-vP.z)),k,nx,w); vec3 a=pow(c.rgb/max(c.a,.5),vec3(2.2))*(.62+.5*fract(vA.y*7.3)); vec3 L=a*E*(.55+.55*v.y)/PI*1.15; L=fog(L,vP,false); o=vec4(L,gl_FragCoord.w); }`;

export class Scenery {
  constructor(world) {
    this.w = world; const u = v => ({ value: v }), DS = THREE.DoubleSide; this.U = { uZ: u(0), uLen: u(0), uCk: u(0), uWy: u(-34), uOz: u(0) };
    const list = city(), g = new THREE.InstancedBufferGeometry(), b = new THREE.BoxGeometry(1, 1, 1); b.translate(0, .5, 0); g.index = b.index; g.setAttribute('position', b.attributes.position); g.setAttribute('normal', b.attributes.normal);
    const n = list.length, P = new Float32Array(n * 4), S = new Float32Array(n * 4), T = new Float32Array(n * 4); list.forEach((c, i) => { P.set([c.x, c.y, -c.d, c.end ? 1 : 0], i * 4); S.set([c.w, c.h, c.l, c.seed], i * 4); T.set([...c.tint, c.style + .5], i * 4); }); g.setAttribute('iP', new THREE.InstancedBufferAttribute(P, 4)); g.setAttribute('iS', new THREE.InstancedBufferAttribute(S, 4)); g.setAttribute('iT', new THREE.InstancedBufferAttribute(T, 4)); g.instanceCount = n;
    const mesh = (geo, m, sc, order) => { const o = new THREE.Mesh(geo, m); o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = order; o.visible = false; sc.add(o); return o; };
    this.out = [mesh(g, world.mat(CITYVS, CITYFS, {}, this.U), world.main, 4)]; if (world.q.refl) this.out.push(mesh(g, world.mat(CITYVS, CITYFS, { side: THREE.BackSide }, this.U, { REFL: 1 }), world.refl, 4));
    const wq = new THREE.PlaneGeometry(1, 1, 1, 1); this.out.push(mesh(wq, world.mat(WATERVS, WATERFS, { side: DS }, this.U), world.main, 5));
    const fq = new THREE.PlaneGeometry(2, 2); this.folk = world.batch(fq, 120, { main: world.mat(FOLKVS, FOLKFS, { side: DS }) }, 3);
  }
  update(seg, first, o, cs) {
    let g = null, k = 0; for (let i = 0; i < 6 && seg[first + i]; i++) if (seg[first + i].type === 3) { g = seg[first + i]; k = i; break; } const on = !!g && g.s0 < cs + 200 && g.s1 > cs - 4; for (const m of this.out) m.visible = on; if (on) { this.U.uZ.value = -(g.s0 - o); this.U.uLen.value = g.s1 - g.s0; this.U.uCk.value = k; this.U.uOz.value = -(o % 28800); }
  }
  crowd(s, z, key, near) { // people waiting along one bay of the station
    const R = rng(key * 7919 + 13); for (const side of [-1, 1]) { const n = 2 + Math.floor(R() * 5.5); for (let i = 0; i < n; i++) { const d = R() * 24, x = R() < .4 ? 11.9 + R() * 1.5 : 14.9 + R() * 1.8; const c = Math.floor(R() * 8), f = R() < .5 ? -1 : 1, h = .95 + R() * .1, q = R(); if (!near) continue; this.folk.add(side * x, 1.25, z - d, q, c, f, h, 0); } }
  }
}
// a fixed town plan, in metres from the start of the bridge, or from its far end for the blocks the line runs into; d runs along the line
function city() {
  const R = rng(1889), L = ABUT + 2 * SIDE + SPAN, out = [], stone = [[.46, .39, .31], [.40, .34, .28], [.50, .44, .37], [.36, .20, .14], [.33, .17, .115], [.42, .29, .21]], conc = [[.44, .43, .42], [.35, .355, .37], [.52, .50, .47]], glass = [[.20, .27, .33], [.16, .21, .26], [.25, .30, .34], [.30, .27, .22]];
  let end = false; const put = (x, d, w, l, y, h, style, tint, seed) => out.push({ x, d, w, l, y, h, style, tint, seed, end }), G0 = -26, pick = a => a[Math.floor(R() * a.length)];
  put(-1040, L / 2 + 500, 2000, 3200, -40, 14, 3, [1, 1, 1], .1); // ground, up to the embankment
  const tower = (x, d, w, l, h, kind) => { const seed = R(), st = kind ?? (R() < .42 ? 0 : R() < .45 ? 1 : 2), t = pick([stone, conc, glass][st]).map(v => v * (.85 + R() * .3)); if (h < 60 || R() < .25) { put(x, d, w, l, G0, h, st, t, seed); if (st !== 2 && R() < .7) put(x + (R() - .5) * w * .4, d, w * .3, l * .3, G0 + h, 4 + R() * 5, 1, conc[1], seed); return; } let y = G0, W = w, D = l, left = h; const steps = 2 + Math.floor(R() * 2.4); for (let i = 0; i < steps; i++) { const hh = i === steps - 1 ? left : left * (.42 + R() * .2); put(x, d, W, D, y, hh, st, t, seed); y += hh; left -= hh; const k = .62 + R() * .2; W *= k; D *= .62 + R() * .2; } if (R() < .6) put(x, d, Math.max(1.2, W * .12), Math.max(1.2, D * .12), y, 14 + R() * 34, 1, conc[1], seed); };
  // blocks: low by the water, tall behind
  for (let d = -40; d < L + 900; d += 46 + R() * 14) for (let r = 0; r < 9; r++) { const x = -66 - r * 52 - R() * 12 - (r > 3 ? (r - 3) * 14 : 0); if (R() < .10) continue; const w = 26 + R() * 18, l = 28 + R() * 16; let h = r === 0 ? 14 + R() * 26 : r === 1 ? 26 + R() * 62 : 60 + R() * R() * 170 + (r < 6 ? 30 : 0); const core = Math.exp(-(((d - 420) / 330) ** 2)); h *= .72 + .75 * core; tower(x - (r > 4 ? R() * 30 : 0), d + R() * 10, w, l, h); }
  // beyond the end of the bridge, across the line
  end = true; for (let x = -40; x < 330; x += 44 + R() * 18) for (let r = 0; r < 4; r++) { if (R() < .16) continue; tower(x, 120 + r * 74 + R() * 24, 28 + R() * 18, 28 + R() * 16, (24 + R() * 40) * (1 + r * .55) * (x > 150 ? .62 : 1)); } put(140, 700, 520, 1240, -40, 14, 3, [1, 1, 1], .1); end = false;
  // the far bank
  put(2400, 1500, 1500, 6000, -40, 9, 3, [1, 1, 1], .3); for (let i = 0; i < 120; i++) { const x = 1700 + R() * 900, d = -300 + R() * 3600; put(x, d, 40 + R() * 70, 40 + R() * 60, -31, 14 + R() * R() * 110, 1, conc[1], R()); }
  return out;
}
