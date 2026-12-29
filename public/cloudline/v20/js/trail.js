// Magic trails: what a unicorn leaves in the air behind her. Small shapes, each worked out in the shader, that drift back from her tail.
// They travel along with her at first, so that they stay in sight, and are gone before they reach the camera.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { ROOF, hash } from './config.js';
const R = Math.random;
// rate: how many a second in a run; life: for how long; size: least and most; up: how fast they rise; spin; wob: how far they sway
const SORTS = {
  dust: { k: 1, rate: 72, life: [.8, 1.6], size: [.050, .175], up: .10, spin: 1.5, wob: .55 },
  hearts: { k: 2, rate: 20, life: [1.2, 1.9], size: [.065, .125], up: .42, spin: .5, wob: .35 },
  stars: { k: 3, rate: 22, life: [1.1, 1.9], size: [.055, .130], up: .02, spin: 3, wob: .25 },
  flowers: { k: 4, rate: 22, life: [1.2, 2.0], size: [.055, .105], up: -.16, spin: 2.4, wob: .5 },
  bubbles: { k: 5, rate: 17, life: [1.4, 2.3], size: [.050, .155], up: .38, spin: 0, wob: .40 },
  snow: { k: 6, rate: 24, life: [1.3, 2.1], size: [.050, .110], up: -.22, spin: 1.1, wob: .45 },
  butterflies: { k: 7, rate: 7.5, life: [2.0, 3.0], size: [.095, .150], up: .20, spin: 0, wob: 1.1 },
};
const VS = G.HEAD + /* glsl */`in vec3 position; in vec4 iA, iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec3 uCam; uniform float uTime; out vec2 v; out vec3 vP, vR, vU; FLAT out vec3 vI; out float vF;
void main(){ v=position.xy; float se=iB.y; vec3 r=vec3(viewMatrix[0][0],viewMatrix[1][0],viewMatrix[2][0]),u=vec3(viewMatrix[0][1],viewMatrix[1][1],viewMatrix[2][1]),f=cross(r,u);
#if KIND==7
  float a=.15+1.10*(.5+.5*sin(uTime*(15.+7.*se)+se*40.)),h=iB.x; vec3 F=normalize(vec3(sin(h),.50,-cos(h))),S=normalize(cross(F,vec3(0.,1.,0.))),U=cross(S,F); vP=iA.xyz+(S*v.x*cos(a)+F*v.y+U*abs(v.x)*sin(a))*iA.w; vR=S*cos(a)+U*sign(v.x)*sin(a); vU=F;
#else
  float c=cos(iB.x),s=sin(iB.x),t=(KIND==4||KIND==6)?.95*sin(uTime*(1.1+se)+se*30.):KIND==3?.55*sin(uTime*1.7+se*30.):.0; vec3 r2=r*c+u*s,u2=u*c-r*s; u2=normalize(u2*cos(t)+f*sin(t)); vR=r2; vU=u2; vP=iA.xyz+(r2*v.x+u2*v.y)*iA.w;
#endif
  vI=vec3(se,iB.z,iB.w); vF=smoothstep(1.0,2.5,length(iA.xyz-uCam)); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const FS = G.HEAD + G.WORLD + G.FOG + /* glsl */`in vec2 v; in vec3 vP, vR, vU; FLAT in vec3 vI; in float vF; layout(location=0) out vec4 o;
float h1(float x){ return fract(sin(x*127.1)*43758.5453); }
vec3 gay(float x){ return .5+.5*cos(6.2832*(x+vec3(0.,.67,.33))); }
#if KIND==2
float sd(vec2 p){ p=p*vec2(1.12,1.12)+vec2(0.,.52); p.x=abs(p.x); if(p.y+p.x>1.) return (length(p-vec2(.25,.75))-.35355)/1.12; vec2 a=p-vec2(0.,1.),b=p-.5*max(p.x+p.y,0.); return sqrt(min(dot(a,a),dot(b,b)))*sign(p.x-p.y)/1.12; }
#elif KIND==3
float sd(vec2 p){ const vec2 k1=vec2(.809016994375,-.587785252292),k2=vec2(-k1.x,k1.y); float r=.80; p.x=abs(p.x); p-=2.*max(dot(k1,p),0.)*k1; p-=2.*max(dot(k2,p),0.)*k2; p.x=abs(p.x); p.y-=r; vec2 ba=.50*vec2(-k1.y,k1.x)-vec2(0.,1.); float h=clamp(dot(p,ba)/dot(ba,ba),0.,r); return length(p-ba*h)*sign(p.y*ba.x-p.x*ba.y)-.10; }
#endif
void main(){ float al=vI.z*vF; if(al<.004) discard; float se=floor(vI.x*255.+.5)/255.,px=fwidth(v.x)+.002,l=length(v); vec3 V=normalize(uCam-vP),Nz=normalize(cross(vR,vU)); if(dot(Nz,V)<0.) Nz=-Nz; int k=segAt(-vP.z),t=uST[k]; vec3 L=sunDir(t),E0=ambient(vP,Nz,k); float lum=dot(E0,vec3(.33)); vec3 col=vec3(1.),n=vec3(0.,0.,1.),add=vec3(0.); float a=0.,gloss=0.,trans=.35;
#if KIND==1
  float tw=.55+.45*sin(uTime*(5.+9.*se)+se*50.),x=abs(v.x),y=abs(v.y); vec3 g=gay(se*3.+vI.y*.4),c=mix(g*g,vec3(1.,.93,.80),.18); add=(c*(exp(-l*5.)*.75+(exp(-x*26.-y*3.4)+exp(-y*26.-x*3.4))*1.1)+vec3(1.,.97,.92)*exp(-l*l*60.)*1.6)*smoothstep(1.,.65,l)*tw*(.35+.62*lum); a=exp(-l*l*9.)*.30*tw*smoothstep(1.,.6,l); col=c;
#elif KIND==2||KIND==3
  float s0=sd(v),e=.03; vec2 g=vec2(sd(v+vec2(e,0.))-s0,sd(v+vec2(0.,e))-s0)/e; float q=clamp(-s0/(KIND==2?.34:.22),0.,1.); n=normalize(vec3(g*(1.-q)*1.15,.40+q)); a=smoothstep(px,-px*.3,s0); gloss=1.;
  float h=h1(se*91.); vec3 c=KIND==2?mix(vec3(.93,.055,.20),mix(vec3(1.,.22,.50),vec3(.78,.14,.80),step(.72,h)),step(.38,h)):h<.45?vec3(1.,.62,.08):h<.63?vec3(1.,.26,.52):h<.81?vec3(.20,.56,1.):vec3(.55,.28,.98); col=c; add=c*exp(-max(s0,0.)*9.)*smoothstep(1.,.7,l)*(1.-a)*.16*lum;
#elif KIND==4
  float an=atan(v.y,v.x),p5=.5+.5*cos(an*5.+se*6.),r=.60+.36*sqrt(p5),h=h1(se*57.); a=smoothstep(px,-px,l-r); n=normalize(vec3(v*(.35-.5*l)+.24*vec2(-sin(an),cos(an))*sin(an*5.+se*6.)*l,1.)); vec3 c=h<.34?vec3(.98,.36,.60):h<.58?vec3(1.,.74,.84):h<.78?vec3(.62,.42,.98):h<.90?vec3(1.,.60,.16):vec3(.95,.93,.98); col=mix(c*vec3(.95,.62,.80),c,smoothstep(.12,.62,l))*(.86+.18*p5); float m=smoothstep(.20+px,.20-px,l); col=mix(col,vec3(1.,.70,.10)*(.8+.3*sin(l*60.)),m); trans=.6;
#elif KIND==5
  float pop=smoothstep(.93,1.,vI.y),q=l*(1.02+.10*sin(atan(v.y,v.x)*2.+uTime*3.+se*20.)*.35); float z=sqrt(max(0.,1.-min(q*q,1.))); n=normalize(vec3(v,z+.05)); float rim=pow(clamp(q,0.,1.),5.),in_=smoothstep(1.,1.-px*1.6,q); vec3 film=gay(z*1.7+v.y*.55+.25*sin(v.x*3.+uTime*.9+se*9.)+se); vec3 sky=ambient(vP,reflect(-V,normalize(vR*n.x+vU*n.y+Nz*n.z)),k); add=in_*(1.-pop)*(sky*film*(.05+.62*rim)*.62+sky*.035+(smoothstep(.17,.06,length((v-vec2(-.40,.44))*vec2(1.,1.5)))*.55+smoothstep(.10,.03,length(v-vec2(.42,-.40)))*.22)*(E0*.55+uSunC[t]*.04)); a=in_*(.05+.20*rim)*(1.-pop); col=vec3(.75,.85,1.); trans=.2;
#elif KIND==6
  float an=atan(v.y,v.x),w=1.04720,b=abs(mod(an+w*.5,w)-w*.5); vec2 q=vec2(cos(b),sin(b))*l; float d=q.y-.026; float h=h1(se*33.),h2=h1(se*77.); d=max(d,l-.94); for(int i=0;i<3;i++){ float c0=.26+.23*float(i)+.05*h,ln=(.30-.07*float(i))*(.7+.6*h2); vec2 z=q-vec2(c0,0.); vec2 u=vec2(z.x*.5+z.y*.866,-z.x*.866+z.y*.5); d=min(d,max(abs(u.y)-.020,max(u.x-ln,-u.x))); } d=min(d,abs(l-(.13+.05*h2))-.022); a=smoothstep(px*.9,-px*.6,d); n=normalize(vec3(.35*sin(an*6.),.35*cos(an*6.),1.)); col=vec3(.86,.95,1.); add=vec3(.55,.80,1.)*(exp(-max(d,0.)*16.)*.10+exp(-l*l*20.)*.12)*smoothstep(1.,.6,l)*lum; gloss=.6; trans=.7;
#else
  vec2 q=vec2(abs(v.x),v.y); vec2 u1=q-vec2(.50,.30),u2=q-vec2(.36,-.40); u1=mat2(.80,-.60,.60,.80)*u1; u2=mat2(.86,.50,-.50,.86)*u2; float w1=length(u1*vec2(1./.56,1./.36))-1.,w2=length(u2*vec2(1./.40,1./.31))-1.,d=min(w1*.36,w2*.31),h=h1(se*41.); float bd=length(vec2(q.x*1.,max(abs(v.y+.05)-.36,0.)))-.045; a=max(smoothstep(px,-px,d),smoothstep(px,-px,bd)); vec3 c=h<.30?vec3(.10,.40,1.):h<.52?vec3(1.,.42,.06):h<.74?vec3(1.,.30,.62):h<.90?vec3(.58,.30,1.):vec3(1.,.84,.16); float ed=smoothstep(-.115,-.045,d); col=mix(c*(1.05-.35*length(q)),c*c*.6+vec3(1.,.9,.8)*.12,smoothstep(.55,.0,q.x)*.35); col=mix(col,vec3(.015,.010,.03),ed*.92); float dots=smoothstep(.055,.030,abs(d+.055))*smoothstep(.35,.75,sin(atan(q.y,q.x)*17.)); col=mix(col,vec3(1.),dots*.85); float vein=smoothstep(.030,.0,abs(fract(atan(q.y+.02,q.x)*3.6)-.5)*q.x); col=mix(col,col*.35,vein*.45*(1.-ed)); col=mix(col,vec3(.02,.015,.02),smoothstep(px,-px,bd)); gloss=.18; trans=.8;
#endif
  if(a<.003&&max(add.x,max(add.y,add.z))<.002) discard; vec3 N=normalize(vR*n.x+vU*n.y+Nz*n.z); if(dot(N,V)<0.) N=normalize(N-V*dot(N,V)*1.02); float nl=dot(N,L),nv=clamp(dot(N,V),0.,1.); vec3 E=ambient(vP,N,k)*.80+ambient(vP,-N,k)*.22+E0*.25,S=uSunC[t]; vec3 lit=col*(E*1.08+S*(max(nl,0.)*.62+trans*max(-nl,0.)*.6+.06))/PI; vec3 H=normalize(V+L); lit+=gloss*(S*pow(max(dot(N,H),0.),70.)*.20+(E0*.55)*smoothstep(.93,.99,dot(N,normalize(V+vR*-.35+vU*.55)))*.55+E*pow(1.-nv,3.)*.16);
  o=vec4((lit*uAir.a+uAir.rgb)*a+add*uAir.a,a)*al; }`;
export class Trail {
  constructor(world) {
    this.w = world; this.lite = !!world.q.lite; this.cap = this.lite ? 54 : 120; this.p = []; this.mats = {}; this.due = 0; const g = this.g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 0, -1, 0, 1, -1, 0, -1, 1, 0, 0, 1, 0, 1, 1, 0]), 3)); g.setIndex([0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4]);
    this.buf = new THREE.InstancedInterleavedBuffer(new Float32Array(this.cap * 8), 8); this.buf.setUsage(THREE.DynamicDrawUsage); g.setAttribute('iA', new THREE.InterleavedBufferAttribute(this.buf, 4, 0)); g.setAttribute('iB', new THREE.InterleavedBufferAttribute(this.buf, 4, 4)); g.instanceCount = 0; const o = this.o = new THREE.Mesh(g); o.frustumCulled = false; o.matrixAutoUpdate = false; o.renderOrder = 48; o.visible = false; world.main.add(o);
  }
  wear(id) { const s = SORTS[id] || null; if (s === this.sort) return; this.sort = s; this.p.length = 0; this.due = 0; this.o.visible = false; if (!s) return; this.o.material = this.mats[s.k] ||= this.w.mat(VS, FS, { side: THREE.DoubleSide, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor }, {}, { KIND: s.k }); }
  clear() { this.p.length = 0; this.due = 0; }
  // at: where she is (x across, y above the rainbow, s along it), u: how fast she goes, how: 'run', 'stand' or 'off'
  step(dt, at, how) {
    const S = this.sort; this.at = at.s; if (!S || dt <= 0) return; const stand = how === 'stand', many = this.lite ? .52 : 1, Q = this.p;
    if (how !== 'off') { this.due += dt * S.rate * many * (stand ? .42 : 1); while (this.due > 1) { this.due--; if (Q.length >= this.cap) break; const se = Math.floor(R() * 256) / 255, big = S.size[0] + (S.size[1] - S.size[0]) * R() ** 1.7, life = (S.life[0] + (S.life[1] - S.life[0]) * R()) * (stand ? 1.7 : 1), q = R() * 6.283, d = .75 + R() * .7;
      Q.push(stand ? { x: at.x + Math.cos(q) * d, y: at.y + .15 + R() * 1.7, r: Math.sin(q) * d * 1.25, vx: Math.cos(q) * .10, vr: Math.sin(q) * .10, life, se, big, a: R() * 6.283, t: 0 } : { x: at.x + (R() + R() - 1) * .92, y: at.y + .20 + R() * 1.55, r: -.70 - R() * .70, vx: (R() - .5) * .8, vr: -(.35 + R() * .95), life, se, big: big * 1.38, a: R() * 6.283, t: 0 }); } }
    for (let i = Q.length - 1; i >= 0; i--) { const p = Q[i]; p.t += dt; if (p.t > p.life) { Q.splice(i, 1); continue; } const w = p.se * 50 + p.t * (2.1 + 1.6 * p.se), m = S.wob * (stand ? .5 : 1); p.x += (p.vx + Math.sin(w) * m) * dt; p.y = Math.max(.05, p.y + (S.up * (.7 + .6 * p.se) + Math.cos(w * 1.31) * m * .55) * dt); if (!stand) p.vr -= dt * .75; p.r += (p.vr + Math.sin(w * .8 + 2) * m * .3) * dt; p.a += (p.se - .5) * 2 * S.spin * dt; if (S.k === 7) p.a = Math.cos(w) * .8 + (stand ? p.se * 6.283 : 0); }
  }
  draw(o) { // o: where the world's own zero lies along the way
    const D = this.buf.array, S = this.sort; let n = 0; if (S) for (const p of this.p) { const e = Math.min(1, p.t * 5, (p.life - p.t) * 3.2), i = n++ * 8, grow = S.k === 5 ? 1 + .35 * Math.max(0, (p.t / p.life - .93) / .07) : .55 + .45 * Math.min(1, p.t * 4); D[i] = p.x; D[i + 1] = ROOF + p.y; D[i + 2] = -(this.at + p.r - o); D[i + 3] = p.big * grow; D[i + 4] = S.k === 2 ? Math.sin(p.a) * .45 : p.a; D[i + 5] = p.se; D[i + 6] = p.t / p.life; D[i + 7] = e; } this.g.instanceCount = n; this.o.visible = n > 0; if (n) this.buf.needsUpdate = true;
  }
  prime(on) { if (!this.sort) return; if (on) { this.buf.array.fill(0); this.g.instanceCount = 1; this.buf.needsUpdate = true; } this.o.visible = on; }
}
