// What she collects: primroses, whose five petals are each the shape of a heart. They hang above the rainbow facing her, nodding a little.
// Three meshes cut from one formula: a coarser one takes over where a flower is a dozen dots across, and again where it is four, so nothing is seen to change on the way in.
import * as THREE from '../lib/three.module.min.js';
import * as G from './glsl.js';
import { ROOF, smooth } from './config.js';
const HALF = 37.6 * Math.PI / 180, DIP = .43;
// one petal: r from 0 at the heart to 1 at the rim, t from -1 to 1 across. Returns the point and its distance from the middle
function petal(r, t, i) {
  const s = Math.abs(t), R = s < DIP ? .835 + .165 * Math.pow(Math.sin(s / DIP * Math.PI / 2), .9) : .46 + .54 * Math.sqrt(Math.max(0, 1 - Math.pow((s - DIP) / (1 - DIP), 2.1)));
  const q = r * R, th = t * HALF * (1.07 - .10 * smooth(.45, 1, r)) + i * Math.PI * .4, lobe = Math.exp(-Math.pow((s - .47) / .27, 2)), w = .5 + .5 * Math.sin(i * 2.4 + 1);
  const z = .20 * q - (.20 + .07 * w) * q * q * q + .105 * q * lobe + .062 * t * Math.sin(Math.PI * Math.min(1, q * 1.05)) + .022 * q * q * Math.sin(t * 5.2 + i * 1.9) + .05 * (w - .5) * q;
  return [Math.sin(th) * q, Math.cos(th) * q, z, q];
}
function flower(rows, cols, m) {
  const P = [], N = [], U = [], ix = []; for (let i = 0; i < 5; i++) { const b = P.length / 3, n = cols.length;
    for (const r of rows) for (const t of cols) { const e = .012, p = petal(r, t, i), a = petal(Math.min(1, r + e), t, i), c = petal(Math.max(0, r - e), t, i), d = petal(Math.max(r, .03), Math.min(1, t + e), i), f = petal(Math.max(r, .03), Math.max(-1, t - e), i), u = [d[0] - f[0], d[1] - f[1], d[2] - f[2]], v = [a[0] - c[0], a[1] - c[1], a[2] - c[2]]; let q = [v[2] * u[1] - v[1] * u[2], v[0] * u[2] - v[2] * u[0], v[1] * u[0] - v[0] * u[1]]; const l = Math.hypot(...q) || 1, k = q[2] < 0 ? -1 / l : 1 / l; P.push(p[0], p[1], p[2]); N.push(q[0] * k, q[1] * k, q[2] * k); U.push(t, p[3], i); }
    for (let y = 0; y < rows.length - 1; y++) for (let x = 0; x < n - 1; x++) { const k = b + y * n + x; if (y) ix.push(k, k + 1, k + n + 1); ix.push(k, k + n + 1, k + n); } }
  { const b = P.length / 3; P.push(0, 0, .085); N.push(0, 0, 1); U.push(0, 0, 9); for (let j = 1; j <= 3; j++) for (let k = 0; k < m; k++) { const a = j / 3 * 1.7, th = k / m * Math.PI * 2, q = Math.sin(a), h = Math.cos(a); P.push(Math.cos(th) * q * .068, Math.sin(th) * q * .068, .03 + .055 * h); N.push(Math.cos(th) * q, Math.sin(th) * q, h); U.push(th, a, 9); const n = (k + 1) % m; if (j === 1) ix.push(b, b + 1 + k, b + 1 + n); else { const p = b + 1 + (j - 2) * m, r = p + m; ix.push(p + k, r + k, r + n, p + k, r + n, p + n); } } } // the round green stigma
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3)); g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(N), 3)); g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(U), 3)); g.setIndex(ix); return g;
}
const VS = G.HEAD + `in vec3 position, normal, uv; in vec4 iA, iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec2 uRng;` + G.WORLD + G.FOG + G.SKYTEX + `out vec3 vP, vN, vU; out vec4 vMi; flat out vec2 vF; flat out int vSg; flat out vec3 vF3;
// iA: where, and how big. iB: turned by, flash, colour, where it is in its nodding
vec3 pose(vec3 p){ float c=cos(iB.x),s=sin(iB.x); p=vec3(c*p.x-s*p.y,s*p.x+c*p.y,p.z); float a=-.26+.13*sin(iB.w*1.31+1.); c=cos(a);s=sin(a); p=vec3(p.x,c*p.y-s*p.z,s*p.y+c*p.z); a=.34*sin(iB.w); c=cos(a);s=sin(a); return vec3(c*p.x+s*p.z,p.y,c*p.z-s*p.x); }
void main(){ vP=pose(position)*iA.w+iA.xyz; vN=pose(normal); vF3=pose(vec3(0.,0.,1.)); vU=uv; vF=iB.yz; vMi=air(vP,uRng); vSg=segAt(-vP.z); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
const FS = G.HEAD + G.WORLD + G.BUMP + `in vec3 vP, vN, vU; in vec4 vMi; flat in vec2 vF; flat in int vSg; flat in vec3 vF3; layout(location=0) out vec4 o;
const vec3 RIM[5]=vec3[5](vec3(1.,.70,.035),vec3(.95,.095,.36),vec3(.10,.33,.98),vec3(1.,.20,.085),vec3(.50,.17,.93)), PALE[5]=vec3[5](vec3(1.,.90,.42),vec3(1.,.66,.80),vec3(.74,.89,1.),vec3(1.,.70,.46),vec3(.88,.76,1.));
void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN); int c=int(vF.y+.5),t=uST[vSg]; float q=vU.y,x=vU.x,s=abs(x); vec3 L=sunDir(t),al; float ao,e=1.,v=0.,own=t==2?.40:t==3?.16:.10;
  if(vU.z>8.){ al=mix(vec3(.95,.86,.16),vec3(.45,.62,.06),smoothstep(.1,1.3,q))*(.88+.12*sin(x*9.)*sin(q*11.)); ao=mix(1.,.45,smoothstep(.7,1.6,q)); own*=.5; }
  else { // fine veins fan out from the heart and fork halfway; they fade before they are too small to draw
    float a=x*5.5,f=fwidth(a)*1.3,g1=fract(a+.5)-.5,g2=fract(a*2.+.5)-.5; v=(1.-smoothstep(.04,.16+f,abs(g1)))*(1.-smoothstep(.25,.8,f)); v+=(1.-smoothstep(.06,.22+f*2.,abs(g2)))*smoothstep(.42,.62,q)*.6*(1.-smoothstep(.12,.4,f)); v*=smoothstep(.12,.34,q)*(1.-smoothstep(.70,1.02,q)*.65);
    N=bump(N,vP,vec2(x,q),vec2(.5-g1*.9*(1.-smoothstep(.2,.7,f))*smoothstep(.15,.4,q)+.0,.5),.34); if(!gl_FrontFacing) N=-N;
    float eye=.30+.085*cos(x*PI)-.02*v,w=fwidth(q); e=1.-smoothstep(eye-.03-w,eye+.03+w,q); // the golden star in the middle
    al=mix(PALE[c],RIM[c],smoothstep(eye-.03,eye+.20+.10*s,q+v*.09)); al=mix(al,al*al*vec3(1.02,.95,1.),v*.55); al=mix(al,min(al*1.12+.06,1.),smoothstep(.80,1.,q)*.6); al*=1.-.10*fract(vU.z*.618);
    al=mix(al,c==0?mix(vec3(1.,.22,.01),vec3(1.,.42,.015),q*3.):mix(vec3(1.,.36,.01),vec3(1.,.74,.04),q*3.2),e);
    ao=mix(.30,1.,smoothstep(.04,.34,q))*mix(1.,.55,smoothstep(.70,1.,-x)*smoothstep(.12,.3,q)); }
  float nl=dot(N,L); vec3 E=ambient(vP,N,vSg); if(t==2) E*=1.7; vec3 B=ambient(vP,-N,vSg),S=uSunC[t],thin=mix(al,al*al,.45); float back=max(-nl,0.);
  vec3 col=al*E/PI*ao*.92+thin*B/PI*.34*ao+S/PI*(al*max(nl,0.)*ao+thin*(back*.90+.07)*(1.-.35*v)*(1.-.5*e)*(.5+.5*ao));
  float fr=pow(1.-clamp(dot(N,V),0.,1.),3.); col+=E/PI*mix(vec3(1.),al,.5)*fr*.45; col+=S*min(ggx(N,V,L,.40),4.)*.04*(1.-e*.5);
  col+=mix(RIM[c],vec3(1.,.55,.08),e*.7)*(own+vF.x*2.2); o=vec4(col*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
const TINT = [[1.5, .95, .25], [1.5, .42, .85], [.45, .85, 1.6], [1.5, .55, .32], [1.05, .55, 1.6]];
const cut = n => { const a = []; for (let i = -n; i <= n; i++) a.push(i / n); return a; }, bend = a => a.map(t => Math.sign(t) * (Math.abs(t) < .5 ? Math.abs(t) * 2 * DIP : DIP + (1 - DIP) * Math.pow((Math.abs(t) - .5) * 2, .82))); // cuts gathered so that the notch, the top of each lobe and the shoulder all fall on one
export class Flowers {
  constructor(world) { const w = this.w = world, m = w.mat(VS, FS, { side: THREE.DoubleSide }, w.lineR), B = (r, n, k, cap, o) => w.batch(flower(r, bend(cut(n)), k), cap, { main: m }, o); this.b = [B([0, .16, .36, .6, .84, 1], 8, 10, 60, .2), B([0, .36, .75, 1], 4, 5, 90, .22), B([0, .55, 1], 2, 3, 240, .23)]; }
  draw(ent, o, cs, time) {
    const { b, w } = this, G = w.glow, far = w.q.line[1] + 4; for (const c of ent.coins) { if (c.got) continue; const d = c.s - cs; if (d < -1 || d > far) continue; const p = time * 1.7 - c.s * .16, y = ROOF + c.y + Math.sin(time * 2.1 - c.s * .4) * .05, z = -(c.s - o), k = c.k ?? 1, i = c.c || 0; b[d < 60 ? 0 : d < 150 ? 1 : 2].add(c.x, y, z, .385 * k, time * .55 + c.s * .7, 0, i, p);
      if (d < 170) { const T = TINT[i], e = .13 * k * (1 - smooth(60, 170, d)); G.add(c.x, y, z, 1.05, T[0] * e, T[1] * e, T[2] * e, 0); if (d < 70) { const tw = Math.pow(Math.max(0, Math.sin(time * 2.9 + c.s * 1.7)), 18) * (1 - smooth(30, 70, d)); if (tw > .05) G.add(c.x - .17 * k, y + .24 * k, z + .14, .30 * tw, 2.1 * tw, 2.0 * tw, 1.8 * tw, 1); } } }
    for (const c of ent.fly || []) if (c.p) b[0].add(c.x, c.y, c.z, .385 * c.k, c.a + c.t * 7, .4 * (1 - c.t), c.c || 0, 0);
  }
}
