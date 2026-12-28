// Everything between the raw HDR image and the screen: bloom, sun rays, motion blur, film grade.
import * as THREE from '../lib/three.module.min.js';
import { HEAD } from './glsl.js';
const VS = HEAD + `in vec3 position; out vec2 v; void main(){ v=position.xy*.5+.5; gl_Position=vec4(position.xy,0.,1.); }`;
const tri = new THREE.BufferGeometry(); tri.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
export const fullTri = tri;
const cam = new THREE.Camera(), scene = new THREE.Scene(), quad = new THREE.Mesh(tri, null); quad.frustumCulled = false; scene.add(quad); scene.matrixWorldAutoUpdate = false;
const mk = (fs, uniforms, o = {}) => new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VS, fragmentShader: HEAD + 'in vec2 v; layout(location=0) out vec4 o;\n' + fs, uniforms, depthTest: false, depthWrite: false, ...o });
export class Post {
  constructor(r, q) {
    this.r = r; this.q = q; const u = k => ({ value: k });
    this.down = mk(`uniform sampler2D t; uniform vec2 px,sc; uniform float first; vec3 s(vec2 d){ return min(texture(t,min(v*sc+d*px,sc-px*.5)).rgb,vec3(60.)); } float k(vec3 c){ return first>.5?1./(1.+max(c.r,max(c.g,c.b))):1.; }
      void main(){ vec3 a=s(vec2(-2,2)),b=s(vec2(0,2)),c=s(vec2(2,2)),d=s(vec2(-2,0)),e=s(vec2(0)),f=s(vec2(2,0)),g=s(vec2(-2,-2)),h=s(vec2(0,-2)),i=s(vec2(2,-2)),j=s(vec2(-1,1)),l=s(vec2(1,1)),m=s(vec2(-1,-1)),n=s(vec2(1,-1));
      vec3 A=(j+l+m+n)*.25,B=(a+b+d+e)*.25,C=(b+c+e+f)*.25,D=(d+e+g+h)*.25,E=(e+f+h+i)*.25; float w0=k(A)*.5,w1=k(B)*.125,w2=k(C)*.125,w3=k(D)*.125,w4=k(E)*.125; o=vec4((A*w0+B*w1+C*w2+D*w3+E*w4)/(w0+w1+w2+w3+w4),1.); }`, { t: u(null), px: u(new THREE.Vector2()), sc: u(new THREE.Vector2(1, 1)), first: u(0) });
    this.up = mk(`uniform sampler2D t; uniform vec2 px; uniform float k; void main(){ vec3 c=texture(t,v).rgb*4.; c+=(texture(t,v+vec2(px.x,0.)).rgb+texture(t,v-vec2(px.x,0.)).rgb+texture(t,v+vec2(0.,px.y)).rgb+texture(t,v-vec2(0.,px.y)).rgb)*2.; c+=texture(t,v+px).rgb+texture(t,v-px).rgb+texture(t,v+vec2(px.x,-px.y)).rgb+texture(t,v+vec2(-px.x,px.y)).rgb; o=vec4(c/16.*k,1.); }`, { t: u(null), px: u(new THREE.Vector2()), k: u(1) }, { blending: THREE.AdditiveBlending, transparent: true });
    this.mask = mk(`uniform sampler2D t,b; uniform vec2 sun,sc; uniform float asp; void main(){ float a=texture(t,v*sc).a; vec3 c=texture(b,v).rgb; vec2 d=(v-sun)*vec2(asp,1.); float s=exp(-dot(d,d)*5.); o=vec4(min(c,vec3(5.))*step(abs(a),2e-4)*s,1.); }`, { t: u(null), b: u(null), sun: u(new THREE.Vector2()), sc: u(new THREE.Vector2(1, 1)), asp: u(1) });
    this.ray = mk(`uniform sampler2D t; uniform vec2 sun; uniform float len; void main(){ vec2 d=(sun-v)*len/12.; vec3 c=vec3(0.); float w=1.,s=0.; vec2 p=v; for(int i=0;i<12;i++){ c+=texture(t,p).rgb*w; s+=w; w*=.94; p+=d; } o=vec4(c/s,1.); }`, { t: u(null), sun: u(new THREE.Vector2()), len: u(.5) });
    // while she is being dressed, everything well behind her goes soft, as in a portrait. Only what is far off is gathered, so that she never bleeds into it
    this.back = mk(`uniform sampler2D t; uniform vec2 sc; void main(){ vec4 c=texture(t,v*sc); float m=smoothstep(.15,.06,c.a); o=vec4(min(c.rgb,vec3(12.))*m,m); }`, { t: u(null), sc: u(new THREE.Vector2(1, 1)) });
    this.soft = mk(`uniform sampler2D t; uniform vec2 px; void main(){ vec4 c=vec4(0.); float w=0.; for(int i=0;i<16;i++){ float r=sqrt((float(i)+.5)/16.),a=float(i)*2.39996; float k=1.-.35*r*r; c+=texture(t,v+vec2(cos(a),sin(a))*r*px)*k; w+=k; } o=c/w; }`, { t: u(null), px: u(new THREE.Vector2()) });
    this.final = mk(`uniform sampler2D t,b,g; uniform vec2 res,foe,lat,sc,mx; uniform float dof,mb,time,bloom,rays,vig,sat,con,expo,fade,ca,gn,hurt; uniform vec3 lift,gain;
      vec3 aces(vec3 x){ x=mat3(.59719,.076,.0284,.35458,.90834,.13383,.04823,.01566,.83777)*x; x=(x*(x+.0245786)-.000090537)/(x*(.983729*x+.4329510)+.238081); return clamp(mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602)*x,0.,1.); }
      float n(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
      void main(){ vec4 c0=texture(t,v*sc); vec3 c=c0.rgb; float a=c0.a; vec2 q=v-foe;
        if(mb>0.&&a>1e-4){ vec2 d=(q*a+lat*a)*mb; float l=length(d*vec2(res.x/res.y,1.)); float mx=.075; if(l>mx) d*=mx/l; float px=l*res.y; if(px>1.){ float j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+time*7.13)*.7-.35; float w=1.; int N=min(TAPS,int(px*.5)+3); for(int i=0;i<N;i++){ float k=(float(i)+.5+j)/float(N)-.5; vec4 s=texture(t,min((v+d*k)*sc,mx)); float ok=step(1e-5,s.a+1e-4*step(0.,s.a)); c+=s.rgb*ok; w+=ok; } c/=w; } }
        if(dof>0.){ vec4 z=texture(g,v); c=mix(c,z.rgb/max(z.a,.002),smoothstep(.15,.06,a)*dof*step(.004,z.a)); }
        c+=texture(b,v).rgb*bloom; if(rays>0.) c+=texture(g,v).rgb*rays;
        c*=expo; vec2 e=v*2.-1.; e.x*=mix(1.,res.x/res.y,.35); c*=1.-vig*smoothstep(.35,1.9,dot(e,e));
        c=aces(c*1.55); c=pow(c,vec3(1./2.2)); c=max(c*(gain-lift)+lift,0.); float y=dot(c,vec3(.2126,.7152,.0722)); c=mix(vec3(y),c,sat*(1.-.75*hurt)); c=mix(c,c*c*(3.-2.*c),con); c*=mix(vec3(1.),vec3(1.05,.86,.84),hurt*.6);
        float gr=n(gl_FragCoord.xy+fract(time)*vec2(91.7,37.3))-.5; c+=gr*gn*(1.-.6*y); o=vec4(c*fade,1.); }`.replace('TAPS', q.mbTaps), Object.fromEntries(['t', 'b', 'g', 'dof', 'mb', 'time', 'bloom', 'rays', 'vig', 'sat', 'con', 'expo', 'fade', 'ca', 'gn', 'hurt'].map(k => [k, u(0)]).concat([['sc', u(new THREE.Vector2(1, 1))], ['mx', u(new THREE.Vector2(1, 1))], ['res', u(new THREE.Vector2())], ['foe', u(new THREE.Vector2())], ['lat', u(new THREE.Vector2())], ['lift', u(new THREE.Vector3())], ['gain', u(new THREE.Vector3(1, 1, 1))]])));
    // the last step: smooth the stair-steps, then enlarge to the screen's own fine grid with a sharp filter, so the 3D picture itself can be smaller
    this.fxaa = mk(`uniform sampler2D t; uniform vec2 px,sc; uniform float sharp; vec3 T(vec2 p){ return texture(t,min(p,sc-px*.5)).rgb; } float l(vec3 c){ return dot(c,vec3(.299,.587,.114)); }
      vec3 crisp(vec2 u){ vec2 P=u/px,c=floor(P-.5)+.5,f=P-c; vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2,m=(c+w2/w)*px,a=(c-1.)*px,b=(c+2.)*px; vec4 k=vec4(w.x*w0.y,w0.x*w.y,w3.x*w.y,w.x*w3.y); float e=w.x*w.y; return (T(vec2(m.x,a.y))*k.x+T(vec2(a.x,m.y))*k.y+T(m)*e+T(vec2(b.x,m.y))*k.z+T(vec2(m.x,b.y))*k.w)/(k.x+k.y+k.z+k.w+e); }
      void main(){ vec2 u=v*sc; vec3 m=T(u),nw=T(u+vec2(-1,-1)*px),ne=T(u+vec2(1,-1)*px),sw=T(u+vec2(-1,1)*px),se=T(u+vec2(1,1)*px); float a=l(nw),b=l(ne),c=l(sw),d=l(se),e=l(m); float lo=min(e,min(min(a,b),min(c,d))),hi=max(e,max(max(a,b),max(c,d))); vec3 r=m; if(hi-lo<FLAT){ o=vec4(m,1.); return; }
        if(hi-lo>max(.05,hi*.16)){ vec2 g=vec2(-((a+b)-(c+d)),(a+c)-(b+d)); float k=1./(min(abs(g.x),abs(g.y))+max((a+b+c+d)*.03125,.0078)); g=clamp(g*k,-6.,6.)*px; vec3 A=.5*(T(u+g*(1./3.-.5))+T(u+g*(2./3.-.5))); vec3 B=A*.5+.25*(T(u-g*.5)+T(u+g*.5)); float L=l(B); r=(L<lo||L>hi)?A:B; vec3 av=(nw+ne+sw+se)*.25; r=clamp(r+(r-av)*sharp*.5,min(r,av)-.04,max(r,av)+.04); }
        else { r=crisp(u); vec3 av=(nw+ne+sw+se)*.25; r=clamp(r+(r-av)*sharp,min(m,av)-.07,max(m,av)+.07); } o=vec4(r,1.); }`.replace('FLAT', '.014'), { t: u(null), px: u(new THREE.Vector2()), sc: u(new THREE.Vector2(1, 1)), sharp: u(q.lite ? .46 : .32) });
    this.size(4, 4);
  }
  size(w, h) {
    if (this.w === w && this.h === h) return; this.w = w; this.h = h; const o = { type: THREE.HalfFloatType, depthBuffer: false, magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, generateMipmaps: false };
    for (const t of this.all || []) t.dispose(); const R = (a, b, k = o) => new THREE.WebGLRenderTarget(Math.max(1, a | 0), Math.max(1, b | 0), k); this.b = []; let a = w >> 1, b = h >> 1; for (let i = 0; i < 6 && Math.min(a, b) > 3; i++) { this.b.push(R(a, b)); a >>= 1; b >>= 1; }
    this.g = [R(w >> 2, h >> 2), R(w >> 2, h >> 2)]; this.ldr = R(w, h, { depthBuffer: false, magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, generateMipmaps: false }); this.all = [...this.b, ...this.g, this.ldr]; this.region(w, h);
  }
  // draw only this much of the buffers from now on: nothing is rebuilt, so the change costs nothing
  region(w, h) { this.rw = w; this.rh = h; this.sx = w / this.w; this.sy = h / this.h; this.ldr.viewport.set(0, 0, w, h); }
  // a phone's chip works in tiles: told that a picture starts empty, it need not fetch the old one from memory first
  pass(m, target, over = false) { quad.material = m; this.r.setRenderTarget(target); if (!over) this.r.clear(true, false, false); this.r.render(scene, cam); }
  run(src, p, target = null) {
    const { b, g, w, h, rw, rh, sx, sy } = this; let t = src; const D = this.down.uniforms, Up = this.up.uniforms;
    for (let i = 0; i < b.length; i++) { D.t.value = t; D.px.value.set(1 / (i ? b[i - 1].width : w), 1 / (i ? b[i - 1].height : h)); D.first.value = i ? 0 : 1; D.sc.value.set(i ? 1 : sx, i ? 1 : sy); this.pass(this.down, b[i]); t = b[i].texture; }
    const dof = p.dof > .01, rays = !dof && p.rays > .004; if (dof) { const B = this.back.uniforms, S = this.soft.uniforms, a = w / h; B.t.value = src; B.sc.value.set(sx, sy); this.pass(this.back, g[0]); for (const [i, r] of [[0, .012], [1, .0065]]) { S.t.value = g[i].texture; S.px.value.set(r / Math.min(a, 1) * Math.min(1, a), r * a / Math.min(a, 1) * Math.min(1, a)); this.pass(this.soft, g[1 - i]); } } if (rays) { const M = this.mask.uniforms, Y = this.ray.uniforms; M.t.value = src; M.b.value = b[0].texture; M.sun.value.copy(p.sun); M.asp.value = w / h; M.sc.value.set(sx, sy); this.pass(this.mask, g[0]); Y.sun.value.copy(p.sun); Y.t.value = g[0].texture; Y.len.value = .085; this.pass(this.ray, g[1]); Y.t.value = g[1].texture; Y.len.value = .7; this.pass(this.ray, g[0]); }
    for (let i = b.length - 1; i > 0; i--) { Up.t.value = b[i].texture; Up.px.value.set(1 / b[i].width, 1 / b[i].height); Up.k.value = .92; this.pass(this.up, b[i - 1], true); }
    const F = this.final.uniforms; F.t.value = src; F.b.value = b[0].texture; F.g.value = g[0].texture; F.res.value.set(rw, rh); F.sc.value.set(sx, sy); F.mx.value.set(sx - .5 / w, sy - .5 / h); for (const k in p) if (F[k] && k !== 'rays') { const v = F[k].value; v && v.copy ? v.copy(p[k]) : F[k].value = p[k]; } F.rays.value = rays ? p.rays : 0; F.bloom.value = p.bloom / b.length;
    if (this.q.fxaa) { this.pass(this.final, this.ldr); this.fxaa.uniforms.t.value = this.ldr.texture; this.fxaa.uniforms.px.value.set(1 / w, 1 / h); this.fxaa.uniforms.sc.value.set(sx, sy); this.pass(this.fxaa, target); } else this.pass(this.final, target);
  }
}
