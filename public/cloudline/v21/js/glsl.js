// Shader library. Clouds, trees and islands are ray-traced ahead of time on to layered cut-outs; everything near is lit here:
// soft sky light by direction, one sun, a shadow map near the unicorn, and the blue of distance.
export const HEAD = /* glsl */`
precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler2DShadow;
#define PI 3.14159265
`;
const MOUTH = `bool mouth(vec2 q){ q=(q-vec2(0.,3.9))/vec2(10.6,9.6); return dot(q,q)<1.; }`; // the opening of the cave, seen from the front
export const WORLD = /* glsl */`
uniform vec3 uCam; uniform float uTime, uOrg; uniform vec3 uSunD[2], uSunC[5]; uniform vec4 uAir; // the haze between the camera and the unicorn, worked out once a frame
uniform float uSS[7]; uniform int uST[6];                      // where each place starts, and which one it is
uniform vec3 uAU[5], uAS[5], uAF[5], uAB[5], uAD[5];           // sky light from above, the sides, ahead, behind, below
uniform vec3 uFogC[5], uFogS[5]; uniform float uFogD[5];       // colour of the air, its glow towards the sun, how thick it is
uniform vec3 uTint[15]; vec3 tint(int t,vec3 c){ return uTint[t*3]*c.r+uTint[t*3+1]*c.g+uTint[t*3+2]*c.b; } // the season: what has become of the colours of plants, rock and crystals in each place
int segAt(float s){ int k=0; for(int i=1;i<6;i++) if(s>=uSS[i]) k=i; return k; }
uniform float uMt; uniform int uMi; uniform vec2 uPast;        // the mountain ahead: where it stands and its number in the list of places. The bank of cloud: where it ends, how much of what follows shows yet
`+MOUTH+`
bool aside(vec3 P){ float s0=-uCam.z; return uMi<9&&!mouth(mix(uCam.xy,P.xy,(uMt-s0)/max(-P.z-s0,1e-3))); } // is P seen past the side of the mountain, not through its cave?
vec3 sunDir(int t){ return uSunD[t==3?1:0]; }
vec3 amb1(int t,vec3 N){ vec3 q=N*N; return q.x*uAS[t]+q.y*(N.y>0.?uAU[t]:uAD[t])+q.z*(N.z<0.?uAF[t]:uAB[t]); }
vec3 ambient(vec3 P,vec3 N,int k){ float s=-P.z,d0=s-uSS[k],d1=uSS[k+1]-s; vec3 a=amb1(uST[k],N); if(d1<24.) a=mix(a,amb1(uST[min(k+1,5)],N),.5*exp(-max(d1,0.)*.2)); if(k>0&&d0<24.) a=mix(a,amb1(uST[k-1],N),.5*exp(-max(d0,0.)*.2)); return a; }
// the rainbow colours, red on the left to violet on the right: x from -1 to 1. Worked out once, in world.js, and looked up from then on
uniform sampler2D tBow; vec3 bow(float x){ return texture(tBow,vec2(clamp(x*.5+.5,0.,1.)*(255./256.)+.5/256.,.5)).rgb; }
`;
export const SHADOW = /* glsl */`
uniform sampler2D tCook; uniform sampler2DShadow tShadow; uniform mat4 uShM; uniform vec4 uShP; uniform int uShT; uniform vec4 uCk,uCr; // texel size, how strong, softness, how far; which sun it was drawn for
float ign(vec2 p){ return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715)))); }
// slow cloud shadows out in the open, shafts of light in the cave, the windows' pattern in the stable
float flecks(vec3 P,int t,float dist){ vec3 s=sunDir(t); vec2 u=vec2(P.x,P.z-uOrg)-s.xz/s.y*(P.y-3.75); float g=texture(tCook,u*uCk.xy+uCk.zw).g; return t==2?smoothstep(.60,.80,g)*1.1:uCr.x+uCr.y*smoothstep(uCr.z,uCr.w,g); } // uCk: where on that picture; uCr: how dark its shadows are
// far: what stands in for the shadows beyond the reach of the map. A crown full of its own shadows would otherwise grow darker as she comes near
float shade(vec3 P,vec3 N,int t,float far){
  if(uShP.y<.01||(t==3?1:0)!=uShT) return far; vec3 L=sunDir(t); vec3 q=(uShM*vec4(P+N*.045+L*.02,1.)).xyz; vec2 e=min(q.xy,1.-q.xy); float ed=smoothstep(0.,.05,min(e.x,e.y))*uShP.y*(1.-smoothstep(uShP.w*.42,uShP.w,length(P-uCam))); if(ed<=0.||q.z>=1.) return ed<=0.?far:1.;
  float a=ign(gl_FragCoord.xy)*6.2832, s=0.; vec2 cs=vec2(cos(a),sin(a)); mat2 r=mat2(cs.x,cs.y,-cs.y,cs.x); vec2 k=uShP.xx*uShP.z;
#ifdef LITE
  s+=texture(tShadow,vec3(q.xy+r*vec2(-.33,-.85)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.88,.10)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(-.40,.72)*k,q.z)); return mix(far,s/3.,ed);
#endif
  s+=texture(tShadow,vec3(q.xy+r*vec2(-.33,-.93)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.88,-.42)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.36,.80)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(-.82,.36)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.06,-.12)*k,q.z));
#ifdef HQ
  s+=texture(tShadow,vec3(q.xy+r*vec2(-1.5,-.5)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.5,-1.5)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(1.5,.6)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(-.5,1.55)*k,q.z)); s*=5./9.;
#endif
  return mix(far,s*.2,ed); }
float shade(vec3 P,vec3 N,int t){ return shade(P,N,t,1.); }
`;
export const FOG = /* glsl */`
vec3 fogCol(int t,vec3 d){ float m=max(dot(d,sunDir(t)),0.); float m2=m*m,m4=m2*m2,m8=m4*m4; return uFogC[t]*mix(.80,1.10,smoothstep(-.30,.30,d.y))+uFogS[t]*(.55*m2*m+.6*m8*m8); }
// the air between the camera and P: colour added (rgb) and how much of what lies behind comes through (a)
vec4 mist(vec3 P){ vec3 D=P-uCam; float L=length(D); vec3 d=D/L; float s0=min(-uCam.z,-P.z),s1=max(-uCam.z,-P.z),T=1.; vec3 acc=vec3(0.); float ds=s1-s0; if(ds<.01) return vec4(0.,0.,0.,1.); bool by=aside(P);
  for(int i=0;i<6;i++){ if(uSS[i]>s1) break; float a=max(s0,uSS[i]),b=min(s1,uSS[i+1]); if(b>a){ int t=by&&i>=uMi?uST[uMi-1]:uST[i]; float k=exp(-L*(b-a)/ds*uFogD[t]); acc+=T*(1.-k)*fogCol(t,d); T*=k; } }
  return vec4(acc,T); }
vec3 fog(vec3 col,vec3 P){ vec4 m=mist(P); return col*m.a+m.rgb; }
`;
export const SKYTEX = /* glsl */`uniform sampler2D tSky, tSkyB; uniform float uSkyK; uniform vec3 uSkyT[6]; // day's sky and evening's: overhead, at the horizon, the clouds in it
vec2 skyUv(vec3 d){ float az=atan(d.x,-d.z)*57.29578,el=asin(clamp(d.y,-1.,1.))*57.29578; float b=abs(az); vec2 u=vec2(b<75.?az/150.+.5:.5+sign(az)*(180.-b)/210.,1.-(el+4.)/68.); return clamp(u,.001,.999); }
bool hole(vec3 d){ return uMi<9&&mouth(uCam.xy+d.xy*((uMt+uCam.z)/max(-d.z,1e-3))); } // does this ray go into the cave's mouth?
vec3 dyed(vec3 c,vec2 u,float k){ float hi=max(c.r,max(c.g,c.b)),lo=min(c.r,min(c.g,c.b)),f=smoothstep(.96,.42,u.y),w=smoothstep(.62,.22,(hi-lo)/max(hi,1e-3)); return c*mix(mix(mix(uSkyT[1],uSkyT[0],f),mix(uSkyT[4],uSkyT[3],f),k),mix(uSkyT[2],uSkyT[5],k),w); }
vec3 skyMix(vec2 u,float k,float l){ vec3 c=k<1.?textureLod(tSky,u,l).rgb:vec3(0.); if(k>0.) c=mix(c,textureLod(tSkyB,u,l).rgb,k); return dyed(pow(c,vec3(2.2))*3.,u,k); }
vec3 haze(vec3 d,float k){ vec2 u=skyUv(normalize(vec3(d.x,.035*length(d.xz),d.z))); u.x=clamp(u.x,.03,.97); return skyMix(u,k,5.); }
vec3 sky1(vec3 d,float k,float l){ return mix(skyMix(skyUv(d),k,l),haze(d,k),smoothstep(.075,.0,d.y)); }
// what is seen beyond the end of the cave or of the bank of cloud from inside it
vec3 beyond(vec3 L,vec3 d){ int kc=segAt(-uCam.z),tc=uST[kc]; if(tc==2||tc==4){ float s0=-uCam.z,l=min((uSS[kc+1]-s0)/max(-d.z,.02),tc==4?150.:260.); if(tc==4) l*=smoothstep(uSS[kc]-2.,uSS[kc]+9.,s0); float k=exp(-l*uFogD[tc]); L=L*k+(1.-k)*fogCol(tc,d); } return L; }
// from outside, a ray that goes into the cave's mouth comes out at sunset: the evening L, the air of the cave in front of it, then the air on this side. Far off it melts away as the mountain does
vec3 through(vec3 day,vec3 L,vec3 d){ float D=(uMt+uCam.z)/max(-d.z,.02),f=smoothstep(760.,330.,D); if(uMt>uPast.x) f*=uPast.y; if(f<=0.) return day; float k=exp(-(uSS[uMi+1]-uSS[uMi])/max(-d.z,.02)*uFogD[2]); L=L*k+(1.-k)*fogCol(2,d); vec4 m=mist(uCam+d*D); return mix(day,L*m.a+m.rgb,f); }
vec3 sky0(vec3 d){ vec3 L=beyond(sky1(d,uSkyK,4.),d); return hole(d)?through(L,sky1(d,1.,4.),d):L; }
// the air in front of P; and in the last of the distance everything melts into the sky behind it, long before it could be seen to begin
vec4 air(vec3 P,vec2 r){ vec4 m=mist(P); vec3 D=P-uCam; float d=length(D),k=1.-smoothstep(r.x,r.y,d); if(-P.z>uPast.x) k*=uPast.y; if(k<1.){ m*=k; m.rgb+=sky0(D/d)*(1.-k); } return m; }
`;
export const BUMP = /* glsl */`
vec3 bump(vec3 N,vec3 p,vec2 uv,vec2 n,float k){ vec3 a=dFdx(p),b=dFdy(p); vec2 c=dFdx(uv),d=dFdy(uv); vec3 u=cross(b,N),v=cross(N,a); vec3 T=u*c.x+v*d.x,B=u*c.y+v*d.y; float i=inversesqrt(max(max(dot(T,T),dot(B,B)),1e-20)); n=(n*2.-1.)*k; return normalize(T*i*n.x+B*i*n.y+N*sqrt(max(.05,1.-dot(n,n)))); }
float ggx(vec3 N,vec3 V,vec3 L,float r){ vec3 H=normalize(V+L); float a=r*r,nh=max(dot(N,H),0.),d=nh*nh*(a*a-1.)+1.; float nl=max(dot(N,L),0.),nv=max(dot(N,V),.02); float D=a*a/(PI*d*d); float G=.5/mix(2.*nl*nv,nl+nv,a); return D*G*nl; }
`;
export const depthFS = HEAD + `layout(location=0) out vec4 oCol; void main(){ oCol=vec4(1.); }`;
// --- logs, bark, rock: two photographed surfaces blended by height, so moss settles into the cracks ------------------------
const VIN = /* glsl */`
in vec3 position; in vec4 normal; in vec2 uv; in vec4 color; in vec4 surf; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix;
`;
// colour thrown up by the rainbow in this lane on to whatever stands on it
const GLOWUP = /* glsl */`vec3 glowUp(vec3 P,vec3 N){ float h=P.y-3.75; if(h<-.2||h>2.6||abs(P.x)>5.2) return vec3(0.); float x=P.x-3.4*floor(P.x/3.4+.5); float d=clamp(.45-.55*N.y,0.,1.); return mix(bow(x/1.42),vec3(.8,.72,.85),smoothstep(.1,1.5,h)*.7)*d*d*3.4*exp(-max(h,0.)*1.1)*smoothstep(1.75,1.3,abs(x)); }`;
export const surfVS = HEAD + VIN + WORLD + FOG + SKYTEX + `uniform vec2 uRng; out vec3 vP, vN; out vec2 vUv; out vec4 vCol; out float vW; FLAT out float vFd; FLAT out vec4 vId; out vec4 vMi;
void main(){ vec3 p=position,n=normal.xyz; float f=iB.x<0.?-1.:1.; p.x*=f; n.x*=f; p*=iB.y; p.y+=iB.z; vP=p+iA.xyz; vN=n; vUv=uv+vec2(0.,iB.w); vCol=vec4(color.rgb*2.,color.a); vW=surf.z/255.; vId=vec4(surf.xyw,float(segAt(-vP.z-(surf.w>2.5?26.:0.)))); vFd=iA.w; vMi=air(vP,uRng); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const surfFS = HEAD + WORLD + SHADOW + BUMP + GLOWUP + `in vec3 vP, vN; in vec2 vUv; in vec4 vCol; in float vW; FLAT in float vFd; FLAT in vec4 vId; in vec4 vMi; uniform sampler2DArray tAlb, tNrm; layout(location=0) out vec4 o;
void main(){ if(vFd!=0.){ float g=ign(gl_FragCoord.xy); if(vFd>0.?g>=vFd:g<-vFd) discard; } /* two levels of detail trade places grain by grain */ vec3 V=uCam-vP; float dist=length(V); V/=dist; if(dist<3.6&&vP.y>uCam.y-3.&&vP.y<uCam.y+.4&&abs(V.x)<.8&&ign(gl_FragCoord.xy)>smoothstep(1.6,3.6,dist)) discard; vec3 N=normalize(vN); float la=floor(vId.x+.5),lb=floor(vId.y+.5); bool rock=vId.z>2.5; int sg=int(vId.w+.5); vec2 u0=vUv; if(rock) u0*=.36; vec3 al=texture(tAlb,vec3(u0,la)).rgb,nt=texture(tNrm,vec3(u0,la)).xyz; if(rock){ vec3 a2=texture(tAlb,vec3(vUv.yx*.83+.3,la)).rgb; al=mix(al,a2,.35)*(.70+.75*texture(tCook,vP.xy*.021).g)*vec3(1.25,1.10,1.28); } float moss=0.; int t=uST[sg];
  if(vW>.01){ vec2 ub=vUv*1.27; vec3 b=texture(tAlb,vec3(ub,lb)).rgb,nb=texture(tNrm,vec3(ub,lb)).xyz; float ya=dot(al,vec3(.3,.6,.1)),yb=dot(b,vec3(.3,.6,.1)); moss=smoothstep(.36,.60,vW+(.5-ya/(ya+.10))*.55+(yb/(yb+.10)-.5)*.42); if(t==2) b*=vec3(.55,.42,.95); else b=tint(t,b); al=mix(al,b,moss); nt=mix(nt,nb,moss); }
  al*=vCol.rgb; vec3 Nd=bump(N,vP,vUv,nt.xy,mix(1.25,1.1,moss)); float ao=vCol.a; ao*=ao*.35+.65; vec3 L=sunDir(t); float nv=max(dot(Nd,V),.03),rough=clamp(nt.z,.2,1.);
  vec3 E=ambient(vP,Nd,sg)*ao; if(t==2){ float s=uOrg-vP.z; E*=.35+1.5*mix(vec3(1.25,.50,1.05),vec3(.38,.95,1.30),.5+.5*sin(s*.115+vP.x*.16+sin(s*.031)*2.)); E=tint(2,E); } E+=glowUp(vP,Nd)*(.3+.7*ao); vec3 c=al*E/PI; c+=E*(.010+.07*pow(1.-nv,4.)*(1.-rough*.5))*(1.-.7*moss); c+=al*E/PI*moss*pow(1.-nv,3.)*.8;
  float nl=dot(Nd,L),s=shade(vP,N,t)*flecks(vP,t,dist); s*=smoothstep(-.08,.12,dot(N,L)); if(s>0.){ float w=moss*.35; c+=uSunC[t]*s*al/PI*clamp((nl+w)/(1.+w),0.,1.); if(moss<.9) c+=uSunC[t]*s*.04*min(ggx(Nd,V,L,max(rough,.28)),4.)*(1.-moss)*max(ao,.3); }
  o=vec4(c*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
export const surfDVS = HEAD + VIN + `void main(){ vec3 p=position; p.x*=iB.x<0.?-1.:1.; p*=iB.y; p.y+=iB.z; gl_Position=projectionMatrix*(viewMatrix*vec4(p+iA.xyz,1.)); }`;
// --- blossom, leaves, grass near the rainbow -----------------------------------------------------------------------------------
const SWAY = `vec3 sway(vec3 p,vec3 w,float k,float ph){ float s=w.x*.9+(w.z-uOrg)*.55+ph; vec2 a=vec2(sin(uTime*1.7+s)+.5*sin(uTime*4.1+s*2.3),cos(uTime*1.3+s*1.4)+.4*sin(uTime*5.3+s*1.7)); return p+vec3(a.x,-.35*abs(a.y),a.y)*k*.026; }`;
export const leafVS = HEAD + VIN + WORLD + FOG + SKYTEX + SWAY + `uniform vec2 uRng; out vec3 vP, vN; out vec2 vUv; out vec4 vCol; out vec4 vMi; FLAT out float vSg;
void main(){ vec3 p=position,n=normal.xyz; float f=iB.x<0.?-1.:1.; p.x*=f; n.x*=f; p*=iB.y; p.y+=iB.z; p=sway(p,p+iA.xyz,normal.w,iA.w); vP=p+iA.xyz; vN=n; vUv=uv; vCol=vec4(color.rgb*2.,color.a); vMi=air(vP,uRng); vSg=float(segAt(-vP.z)); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const leafFS = HEAD + WORLD + SHADOW + GLOWUP + `in vec3 vP, vN; in vec2 vUv; in vec4 vCol; in vec4 vMi; FLAT in float vSg; uniform sampler2D tLeaves; uniform vec4 uHer; layout(location=0) out vec4 o;
void main(){ vec4 x=texture(tLeaves,vUv); float a=(x.a-.5)/max(fwidth(x.a),.12)+.5; if(a<.5) discard; vec3 V=uCam-vP; float dist=length(V); V/=dist; if(dist<3.2&&vP.y>uCam.y-2.4&&ign(gl_FragCoord.xy)>smoothstep(1.,3.2,dist)) discard; if(1./gl_FragCoord.w<uHer.w-.5){ vec2 e=(gl_FragCoord.xy-uHer.xy)/uHer.z; if(fract(dot(vCol.rgb,vec3(41.7,97.3,23.9))+floor(vUv.x*8.)*.37+floor(vUv.y*8.)*.61)>smoothstep(.55,1.25,length(e*vec2(1.,.72)))) discard; } vec3 N=normalize(vN),al=x.rgb*vCol.rgb; int sg=int(vSg+.5),t=uST[sg]; vec3 L=sunDir(t); float ao=vCol.a; bool green=al.g>al.r*1.25; al=tint(t,al); vec3 th=green?al*vec3(1.35,1.45,.55):al*vec3(1.08,.86,.92);
  vec3 E=ambient(vP,N,sg)*.75+ambient(vP,V,sg)*.25,B=ambient(vP,-N,sg); if(t==2) E*=1.5; vec3 c=(al*(E+glowUp(vP,N)*.6)+th*B*.35)/PI*ao; float nl=dot(N,L),s=shade(vP,N*.4+V*.6,t,.60)*flecks(vP,t,dist)*(.35+.65*ao); c+=uSunC[t]*s*(al/PI*clamp(nl*.75+.25,0.,1.)+th/PI*max(-nl,0.)*.75*pow(max(dot(-V,L)*.5+.5,0.),2.)); c+=E*(.02+.06*pow(1.-max(dot(N,V),0.),2.))*ao; o=vec4(c*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
export const leafDVS = HEAD + VIN + `out vec2 vUv; void main(){ vec3 p=position; p.x*=iB.x<0.?-1.:1.; p*=iB.y; p.y+=iB.z; vUv=uv; gl_Position=projectionMatrix*(viewMatrix*vec4(p+iA.xyz,1.)); }`;
export const leafDFS = HEAD + `in vec2 vUv; uniform sampler2D tLeaves; layout(location=0) out vec4 o; void main(){ if(texture(tLeaves,vUv).a<.45) discard; o=vec4(1.); }`;
// --- the rainbow: seven bands of light with a skin of glass --------------------------------------------------------------------
// only the stretch that can be seen is sent, cut into short lengths so that the haze can be worked out at their corners. iB: its own number twice, where the stretch begins along the rainbow, how long the whole rainbow is
export const ribVS = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec2 uRng;` + WORLD + FOG + SKYTEX + `out vec3 vP; out vec4 vQ, vMi; FLAT out vec2 vI; void main(){ float x=position.x; vP=vec3(iA.x+x*1.47,iA.y-.075*x*x,iA.z-position.z*iA.w); float a=position.z*iA.w+iB.z; vQ=vec4(x,uOrg-vP.z,a,iB.w-a); vI=iB.xy; vMi=air(vP,uRng); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
// Built up in steps (RIB), so that a device which cannot take one of them can have the rainbow without it: 1 and 2 are the light one below,
// 3 to 8 this one, and 8 is the whole rainbow. There are no loops and no branches in here: the chip of one iPad stopped for good on an earlier version that had them
export const ribFS = HEAD + WORLD + SHADOW + `in vec3 vP; in vec4 vQ, vMi; FLAT in vec2 vI; uniform vec4 uBlob[5]; uniform vec4 uRip[4]; uniform vec3 uRibK[5]; layout(location=0) out vec4 o;
float under(vec4 b){ vec3 d=b.xyz-vP; float h=max(d.y,0.); return 1.-.55*exp(-dot(d.xz,d.xz)/(b.w*b.w*(1.+h*h*9.))*1.4)/(1.+h*h*14.); }
float ring(vec4 q){ float g=(length((vP.xz-q.xy)*vec2(1.,.8))-.10-q.z*3.0)*9.; return q.w*exp(-g*g); }
void main(){ vec3 V=uCam-vP; float dist=length(V); V/=dist; float x=vQ.x,s=vQ.y,at=-vP.z; int k=int(dot(step(vec4(uSS[1],uSS[2],uSS[3],uSS[4]),vec4(at)),vec4(1.))+step(uSS[5],at)+.5),t=uST[k]; vec3 L=sunDir(t),N=normalize(vec3(.10*x,1.,0.));
  float a=at-uSS[k],b=uSS[k+1]-at,gs=t==2||t==3?smoothstep(0.,9.,min(a,b)):1.; vec3 G=mix(uRibK[t],uRibK[uST[min(k+1,5)]],.5*(1.-smoothstep(0.,9.,b))); G=mix(G,uRibK[uST[max(k-1,0)]],k>0?.5*(1.-smoothstep(0.,9.,a)):0.); // the light of one place runs over into the next
  vec2 w=vec2(x*.16+vI.x,s*.021); float n=texture(tCook,w-vec2(0.,uTime*.012)).g,f=texture(tCook,vec2(x*.62+vI.x,s*.009-uTime*.045)).r; float x1=x+(n-.5)*.10*smoothstep(60.,8.,dist); vec3 c=bow(x1*1.02),b1=bow(x1); float y=dot(c,vec3(.3,.6,.1)); c=mix(c,vec3(1.),.05+.09*smoothstep(.55,.95,f))*(.84+.42*n)*G; c*=1.+.16*(1.-y);
  float sh=1.;
#if RIB > 3
  sh=shade(vP,N,t); c*=mix(.62,1.,sh);
#endif
#if RIB > 4
  c*=under(uBlob[0])*under(uBlob[1])*under(uBlob[2])*under(uBlob[3])*under(uBlob[4]); // the shade under her hooves and her body
#endif
#if RIB > 5
  float nv=max(dot(N,V),0.),f1=1.-nv,f2=f1*f1,fr=.05+.70*f2*f2*f1; vec3 R=reflect(-V,N); c+=ambient(vP,vec3(R.x,max(R.y,.05),R.z),k)/PI*fr*.55; c+=uSunC[t]*sh*gs*pow(max(dot(normalize(vec3(R.x*.55,R.y,R.z)),normalize(vec3(L.x*.55,L.y,L.z))),0.),90.)*.16; // sky and sun lying on the glass
#endif
#if RIB > 6
  c+=(vec3(1.,.95,.9)+b1*.8)*.62*(ring(uRip[0])+ring(uRip[1])+ring(uRip[2])+ring(uRip[3])); // rings of light where a hoof came down
#endif
#if RIB > 7 && !defined(LITE)
  { vec2 g=vec2(x*9.+vI.x*17.,s*6.),i=floor(g); float h=fract(sin(dot(i,vec2(12.9898,78.233)))*43758.5453); vec2 q=(fract(g)-.5-vec2(fract(h*71.)-.5,fract(h*131.)-.5)*.6)*vec2(1.,1.5); float tw=pow(max(sin(uTime*(2.+4.*fract(h*37.))+h*90.),0.),14.); c+=vec3(1.5,1.4,1.5)*step(.90,h)*tw*smoothstep(.16,.02,length(q))*smoothstep(34.,18.,dist)*1.6; }
#endif
  float e=(abs(x)-.955)/.030; c=mix(c,vec3(1.75,1.70,1.80)*G,exp(-e*e)*.50); c=mix(c,vec3(1.9,1.8,1.9)*G,min((exp(-vQ.z*1.5)+exp(-vQ.w*1.9))*.62,.85)); // a clear bright rim, brightest where a rainbow begins or ends
  o=vec4(c*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
// the light one, made only of what the glow along its edges is made of: bands of colour laid over what lies behind
export const ribVS0 = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec2 uRng;` + WORLD + FOG + `out vec4 vQ; out vec3 vP; void main(){ float x=position.x,a=position.z*iA.w; vec3 P=vec3(iA.x+x*1.47,iA.y-.075*x*x,iA.z-a); float k=mist(P).a*(1.-smoothstep(uRng.x,uRng.y,length(P-uCam))); if(-P.z>uPast.x) k*=uPast.y; a+=iB.z; vQ=vec4(x,a,iB.w-a,k); vP=P; gl_Position=projectionMatrix*(viewMatrix*vec4(P,1.)); }`;
export const ribFS0 = HEAD + WORLD + SHADOW + `in vec4 vQ; in vec3 vP; uniform vec3 uRibK[5]; layout(location=0) out vec4 o; void main(){ float x=vQ.x; int t=uST[segAt(-vP.z)]; vec3 G=uRibK[t]; float n=texture(tCook,vec2(x*.16,(uOrg-vP.z)*.021-uTime*.012)).g; vec3 c=mix(bow(x*1.02+(n-.5)*.10),vec3(1.),.09)*(.84+.42*n)*G*1.08;
#if RIB > 1
  c*=mix(.62,1.,shade(vP,vec3(0.,1.,0.),t));
#endif
  float e=(abs(x)-.955)/.030; c=mix(c,vec3(1.75,1.70,1.80)*G,exp(-e*e)*.50); c=mix(c,vec3(1.9,1.8,1.9)*G,min((exp(-max(vQ.y,0.)*1.5)+exp(-max(vQ.z,0.)*1.9))*.62,.85)); o=vec4(c,1.)*(vQ.w*.97); }`;
export const auraVS = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec2 uRng;` + WORLD + FOG + `out vec4 vQ; out float vZ; void main(){ float x=position.x,a=position.z*(iA.w+1.2); vec3 P=vec3(iA.x+x*1.47,iA.y-.075-.10*(abs(x)-1.),iA.z-a+.6); float k=mist(P).a*(1.-smoothstep(uRng.x,uRng.y,length(P-uCam))); if(-P.z>uPast.x) k*=uPast.y; a+=iB.z; vQ=vec4(x,a,iB.w+1.2-a,k); vZ=P.z; gl_Position=projectionMatrix*(viewMatrix*vec4(P,1.)); }`;
export const auraFS = HEAD + WORLD + `in vec4 vQ; in float vZ; uniform vec3 uRibK[5]; layout(location=0) out vec4 o; void main(){ float d=(abs(vQ.x)-1.)/.42; float a=pow(max(1.-d,0.),3.)*smoothstep(0.,1.2,vQ.y)*smoothstep(0.,1.2,vQ.z); o=vec4(bow(sign(vQ.x))*uRibK[uST[segAt(-vZ)]]*a*.42*vQ.w,0.); }`;
// --- crystals: flat faces, light trapped inside ------------------------------------------------------------------------------------
export const cryVS = HEAD + VIN + WORLD + FOG + SKYTEX + `uniform vec2 uRng; out vec3 vP, vN, vC; out vec3 vU; out vec4 vMi; FLAT out float vSg; void main(){ float c=cos(iB.z),s=sin(iB.z),C=cos(iA.w),S=sin(iA.w); vec3 p=position*iB.x,n=normal.xyz; p=vec3(c*p.x+s*p.z,p.y,c*p.z-s*p.x); n=vec3(c*n.x+s*n.z,n.y,c*n.z-s*n.x); p=vec3(C*p.x-S*p.y,S*p.x+C*p.y,p.z); n=vec3(C*n.x-S*n.y,S*n.x+C*n.y,n.z); vP=p+iA.xyz; vN=n; float h=iB.y; vC=h<.34?mix(vec3(.50,.17,.98),vec3(.80,.26,.98),h*3.):h<.67?mix(vec3(1.,.26,.62),vec3(1.,.46,.72),(h-.33)*3.):mix(vec3(.16,.62,1.),vec3(.22,.95,.92),(h-.66)*3.); vC=tint(2,vC*color.rgb*2.); vU=vec3(uv,color.a); vMi=air(vP,uRng); vSg=float(segAt(-vP.z)); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const cryFS = HEAD + WORLD + `in vec3 vP, vN, vC; in vec3 vU; in vec4 vMi; FLAT in float vSg; uniform sampler2D tCook; layout(location=0) out vec4 o; void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN); float nv=clamp(dot(N,V),0.,1.),fr=pow(1.-nv,3.); int sg=int(vSg+.5),t=uST[sg]; float h=vU.y; float vein=texture(tCook,vec2(vU.x*.11+vP.x*.05,h*.35+vP.z*.03)).r; float ed=max(min(vU.x,1.-vU.x),0.); vec3 R=reflect(-V,N),Q=refract(-V,N,.68); float dark=t==2?1.:.55; float pulse=.85+.15*sin(uTime*1.3+vP.z*.4+vP.x);
  vec3 c=vC*(.10+1.05*pow(1.-h,2.)+.62*h*h*h)*pulse*(.60+.8*vein)*1.35*dark; c+=vC*ambient(vP,Q,sg)/PI*(1.1-.5*h)*.9; c+=ambient(vP,R,sg)/PI*(.10+.75*fr)*1.25; vec3 L=sunDir(t); c+=(t==2?vec3(1.6,1.3,2.2):uSunC[t]*.55)*(pow(max(dot(R,L),0.),46.)+.6*pow(max(dot(R,normalize(vec3(-.5,.6,.55))),0.),30.)); c+=mix(vec3(1.),vC,.4)*exp(-ed*26.)*(.35+.8*fr)*(t==2?.9:1.2)*vU.z; c+=vec3(1.7,1.6,1.8)*pow(max(sin(uTime*2.1+dot(N,vec3(9.,17.,23.))),0.),40.)*smoothstep(.55,1.,h)*.7; o=vec4(c*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
// --- the paper theatre: ray-traced layers, premultiplied, drawn far to near. Clouds keep the light of the morning sun, the whole sky
// and the evening sun apart (red, green, blue), so that one cloud can be lit for any place
export const cardVS = HEAD + `invariant gl_Position; in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec4 uKind[48]; uniform highp sampler2D tOut; uniform float uNC, uBack, uSkyK, uFoc; uniform vec3 uCA[5], uCG[5], uCB[5];` + WORLD + FOG + `out vec3 vU, vL; out vec4 vM; out float vF, vS; FLAT out vec3 vA, vG, vB; FLAT out float vK;
void main(){ int k=int(iA.w+.5),j=int(position.y+.5),c=position.z>.5?14:0; vec4 K=uKind[k]; float d=abs(uCam.z-iA.z);
  // each card is cut to the outline of what is on it, looked up band by band, with a dot and a half to spare
  vec2 e=texelFetch(tOut,ivec2(c+j,k),0).rg,f=texelFetch(tOut,ivec2(c+13,k),0).rg,pd=position.z>.5?vec2(0.):vec2(1.5*d/uFoc)/max(abs(iB.xy),vec2(.01)); vec2 q=clamp(vec2(mix(e.x-pd.x,e.y+pd.x,position.x),mix(f.x+pd.y,f.y-pd.y,position.y/12.)),0.,1.); float l=floor(K.y),v0=(K.y-l)*2.,ph=fract(iA.x*.137+iB.x*.071)*6.2832; vU=vec3(K.x+q.x*K.z,v0+(1.-q.y)*K.w,l); bool cl=iA.w<uNC-.5,bk=iB.z<0.; float h=q.y*q.y; float sx=cl?0.:(sin(uTime*.8+ph)+.4*sin(uTime*2.1+ph*2.1+q.x*5.))*.045*h*min(abs(iB.y)*.12,1.); vec3 P=vec3(iA.x+q.x*iB.x+sx,iA.y+q.y*iB.y,iA.z); vS=cl&&!bk?P.y+10.+sin(P.x*.31+ph)*.5+sin(P.x*.83+ph*2.)*.3:9.; int t=uST[segAt(-P.z)]; float br=abs(iB.z);
  if(bk){ // the great clouds at the very horizon: one set for the morning, one for the evening. Evening's can already be seen through the cave, morning's cannot
    bool eve=iB.z<-1.5; t=eve?3:0; br=1.; vec3 D=normalize(P-uCam); vM=vec4(fogCol(t,D)*.30,.70); vF=eve?uSkyK:1.-uSkyK; vS=(P.y+14.)*.11; vL=vec3(0.); int kc=segAt(-uCam.z),kx=uMi<9?uMi:kc; bool ah=uMi<9;
    if(ah){ float s0=-uCam.z,r=(uMt-s0)/max(-P.z-s0,1.); vL=vec3(mix(uCam.xy,P.xy,r),eve?3.:2.); if(eve) vF=smoothstep(760.,330.,(uMt-s0)/max(-D.z,.02))*(uMt>uPast.x?uPast.y:1.); }
    if(eve&&(ah||uST[kc]==2)){ vec4 a=mist(uCam+D*((uSS[kx+1]+uCam.z)/max(-D.z,.02))); vM=vec4(vM.rgb*a.a+a.rgb,vM.a*a.a); } }
  else { vM=mist(P); vL=vec3(P.xy,cl&&t==4?1.:0.); // iB.w: from how far away it can be seen. It fades in over more than half of that, so that nothing is ever seen to arrive
    float th=cl?smoothstep(uCam.y-2.6,uCam.y-.4,iA.y+iB.y)*(1.-smoothstep(uCam.y-.4,uCam.y+2.,iA.y)):0.; vF=(1.-smoothstep(iB.w*.42,iB.w,d))*smoothstep(mix(.6,2.,th),mix(2.8,13.,th),d); if(-P.z>uPast.x) vF*=uPast.y; } // a cloud the camera has to fly through thins out in time
  if(cl){ vA=uCA[t]*br; vG=uCG[t]*br; vB=uCB[t]*br; if(uBack>.5){ vA=uCB[t]*.62*br; vB*=.10; } } else { vA=uTint[t*3]*1.5*br; vG=uTint[t*3+1]*1.5*br; vB=uTint[t*3+2]*1.5*br; }
  vK=1./max(d,.1); gl_Position=projectionMatrix*(viewMatrix*vec4(P,1.)); if(position.z<.5) gl_Position.z+=2e-6*gl_Position.w; }`; // the soft edges lie a hair behind the solid middles, which are cut differently
const DECK = '\n' + MOUTH + `\n#define DECK vec3(.475,.780,.058)\n#define SOFT if(vL.z>1.5){ if(mouth(vL.xy)!=(vL.z>2.5)) discard; } else if(vL.z>.5) c*=mix(smoothstep(0.,2.6,abs(vL.y-3.75)),1.,smoothstep(4.9,6.4,abs(vL.x)));\n`; // how much of each light the sea of clouds sends back; and how a bank of cloud thins where a rainbow runs into it
export const coreFS = HEAD + DECK + `in vec3 vU, vL; in vec4 vM; in float vF, vS; FLAT in vec3 vA, vG, vB; FLAT in float vK; uniform sampler2DArray tCards; layout(location=0) out vec4 o; void main(){ vec4 c=texture(tCards,vU); SOFT if(c.a*vF*smoothstep(.2,4.5,vS)<.93) discard; c.rgb=mix(c.rgb,DECK*c.a,smoothstep(8.8,1.5,vS)*.88); o=vec4((c.r*vA+c.g*vG+c.b*vB)/c.a*vM.a+vM.rgb,vK); }`;
export const cardFS = HEAD + DECK + `in vec3 vU, vL; in vec4 vM; in float vF, vS; FLAT in vec3 vA, vG, vB; FLAT in float vK; uniform sampler2DArray tCards; layout(location=0) out vec4 o; void main(){ vec4 c=texture(tCards,vU)*vF*smoothstep(.2,4.5,vS); SOFT if(c.a<.004) discard; c.rgb=mix(c.rgb,DECK*c.a,smoothstep(8.8,1.5,vS)*.88); o=vec4((c.r*vA+c.g*vG+c.b*vB)*vM.a+vM.rgb*c.a,c.a); }`;
// --- sky ------------------------------------------------------------------------------------------------------------------------------
export const skyVS = HEAD + `in vec3 position; uniform mat4 uInvVP; out vec3 vD; uniform vec3 uCam; void main(){ gl_Position=vec4(position.xy,1.,1.); vec4 p=uInvVP*vec4(position.xy,1.,1.); vD=p.xyz/p.w-uCam; }`;
export const skyFS = HEAD + `in vec3 vD; uniform vec3 uNight[2]; uniform sampler2D tCook; layout(location=0) out vec4 oCol;` + WORLD + FOG + SKYTEX + `
vec3 lowSun(vec3 d){ float m=dot(d,uSunD[1]); return uSunC[3]*(smoothstep(.99955,.99985,m)*3.2+pow(max(m,0.),900.)*.35+pow(max(m,0.),70.)*.05); }
void main(){ vec3 d=normalize(vD); bool h=hole(d); float K=uSkyK; vec2 u=skyUv(d); vec3 L=K<1.?texture(tSky,u).rgb:vec3(0.); if(K>0.) L=mix(L,texture(tSkyB,u).rgb,K); L=dyed(pow(L,vec3(2.2))*3.,u,K); if(d.y<.075) L=mix(L,haze(d,K),smoothstep(.075,.0,d.y));
  if(K>.01) L+=K*lowSun(d);
  vec3 nt=mix(uNight[0],uNight[1],K); // stars, northern lights, a moon
  if(nt.x>.02){ float dark=step(1.2,nt.x),a0=mix(.16,.015,dark); if(d.y>a0){ vec2 g=vec2(atan(d.x,-d.z)*60.,d.y*70.),i=floor(g); float h=fract(sin(dot(i,vec2(12.9898,78.233)))*43758.5453); if(h>mix(.955,.86,dark)){ vec2 q=fract(g)-.5-(vec2(fract(h*91.),fract(h*53.))-.5)*.7; L+=nt.x*vec3(1.3,1.25,1.4)*smoothstep(mix(.10,.035+.075*fract(h*37.),dark),.0,length(q))*(.55+.45*sin(uTime*(1.5+3.*fract(h*17.))+h*50.))*smoothstep(a0,mix(.42,.10,dark),d.y); } } }
  if(nt.y>.02){ float az=atan(d.x,-d.z),T=uTime*.11; vec2 e=vec2(.075+.040*sin(az*2.3+T)+.018*sin(az*5.9-T*1.7),.150+.050*sin(az*1.7-T*.8+2.)+.022*sin(az*4.7+T*1.3)),y=vec2(d.y)-e; vec2 ray=.55+.45*sin(vec2(az*58.+2.6*sin(az*13.+T*3.),az*41.+3.1*sin(az*9.-T*2.4)+1.)); vec2 c=smoothstep(vec2(-.012),vec2(.012),y)*exp(-max(y,0.)*vec2(9.,6.5))*(.45+.55*ray)*(.55+.45*sin(vec2(az*3.1-T,az*2.2+T*1.4+1.))); L+=nt.y*(c.x*mix(vec3(.10,1.15,.55),vec3(.55,.25,1.15),smoothstep(.02,.20,y.x))+c.y*.8*mix(vec3(.10,.85,.80),vec3(.85,.22,.95),smoothstep(.02,.24,y.y))); }
  if(nt.z>.02){ vec3 md=vec3(-.2985,.1691,-.9393); float m=dot(d,md),disc=smoothstep(.99905,.99925,m); vec2 e=(d-md*m).xy; L=mix(L,vec3(1.75,1.68,1.50)*(.62+.55*texture(tCook,e*2.1+.31).g),disc*nt.z)+nt.z*vec3(.42,.50,.80)*(pow(max(m,0.),900.)*.55+pow(max(m,0.),60.)*.10)*(1.-disc); }
  if(K<.99) { float ca=dot(d,normalize(vec3(-.50,-.36,-.80))); if(ca>.648&&ca<.743&&d.y>-.03){ float x=(acos(ca)-.80)/.052; float a=smoothstep(1.2,.55,abs(x))*smoothstep(-.03,.10,d.y)*smoothstep(.75,.25,d.y); L+=bow(-x)*a*.30*(1.-K); } } // a second, far-off rainbow
  L=beyond(L,d); if(h) L=through(L,sky1(d,1.,0.)+lowSun(d),d); oCol=vec4(L,0.); }`;
// --- the ground of each place: a flower meadow, or a sea of clouds to the horizon --------------------------------------------------------
export const floorVS = HEAD + `in vec3 position; uniform vec3 uCam; uniform float uLev, uTurn; uniform mat4 viewMatrix, projectionMatrix; out vec3 vP; void main(){ vP=vec3(position.x*uTurn+uCam.x,mix(uLev,uCam.y-.02,position.y),position.z*uTurn+uCam.z); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const floorFS = HEAD + WORLD + SHADOW + FOG + SKYTEX + `in vec3 vP; uniform sampler2DArray tAlb; uniform vec4 uLawn; layout(location=0) out vec4 o;
void main(){ float s=-vP.z; int k=segAt(s); if(uST[k]!=0||s<uSS[k]+1.5+sin(vP.x*.6)*1.1+sin(vP.x*1.7+2.)*.5||s>uSS[k+1]-1.5-sin(vP.x*.7+1.)*.9-sin(vP.x*1.9)*.4) discard; vec2 w=vec2(vP.x,vP.z-uOrg); float g=texture(tCook,w/47.).g,d=length(uCam-vP); vec3 a=texture(tAlb,vec3(w/6.,4.)).rgb;
#ifndef LITE
  a=mix(a,texture(tAlb,vec3(vec2(w.y*.8+w.x*.6,w.x*.8-w.y*.6)/9.7,4.)).rgb,.5*smoothstep(.35,.65,g));
#endif
  float la=dot(a,vec3(.3,.6,.1)); a=mix(tint(0,a),uLawn.rgb*(.42+1.1*la),uLawn.a);
  vec3 c=a*1.5*(.80+.42*g)*(.82+.18*flecks(vP,0,d)); c*=mix(vec3(1.),vec3(1.10,1.02,.86),smoothstep(.3,.7,texture(tCook,w/131.).g)); c=fog(c,vP); float hz=smoothstep(110.,470.,d); if(s>uPast.x) hz=1.-(1.-hz)*uPast.y; vec3 dd=(vP-uCam)/d; if(hz>0.) c=mix(c,beyond(haze(dd,uSkyK),dd),hz); o=vec4(c,gl_FragCoord.w); }`;
export const seaFS = HEAD + WORLD + SHADOW + FOG + SKYTEX + `in vec3 vP; uniform sampler2D tSea; uniform vec3 uCA[5], uCG[5], uCB[5]; layout(location=0) out vec4 o;
void main(){ float s=-vP.z; int k=segAt(s); bool by=aside(vP); if(by&&k>=uMi) k=uMi-1; int t=uST[k]; vec3 D=vP-uCam; float d=length(D); vec2 w=vec2(vP.x,vP.z-uOrg)+vec2(uTime*.35,0.); vec3 c=texture(tSea,w/67.).rgb;
#ifndef LITE
  c=mix(c,texture(tSea,vec2(w.y,-w.x)/151.+.37).rgb,.45); 
#endif
  float g=.80+.40*texture(tCook,w/260.).g; vec3 l=uCA[t]*c.r+uCG[t]*c.g+uCB[t]*c.b; { float d0=s-uSS[k],d1=uSS[k+1]-s; int n=d0<d1?uST[max(k-1,0)]:by&&k+1>=uMi?t:uST[min(k+1,5)]; float e=.5*smoothstep(20.,0.,min(d0,d1)+4.*(g-1.)*5.); if(e>0.) l=mix(l,uCA[n]*c.r+uCG[n]*c.g+uCB[n]*c.b,e); } if(s>uPast.x&&uPast.y<1.) l=mix(uCA[3]*c.r+uCG[3]*c.g+uCB[3]*c.b,l,uPast.y); l*=g; vec4 m=mist(vP); l=l*m.a+m.rgb; float fz=smoothstep(60.,760.,d); if(fz>0.){ D/=d; vec3 far=beyond(haze(D,uSkyK),D); if(!by&&uMi<9&&hole(D)) far=through(far,haze(D,1.),D); l=mix(l,far,fz); } o=vec4(l,gl_FragCoord.w); }`;
// --- air: shafts of light, soft lights ----------------------------------------------------------------------------------------------------
export const beamVS = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix;` + WORLD + FOG + `out vec2 vQ; out vec3 vC; out vec3 vP;
void main(){ int t=uST[segAt(-iA.z)]; vec3 d=normalize(vec3(iB.z,1.,iB.w)); vec3 b=iA.xyz+d*(position.y*iB.x); vec3 v=uCam-b; vec3 s=normalize(cross(d,v)); vP=b+s*position.x*iA.w*(1.-.55*position.y); vQ=position.xy; float z=uCam.z-iA.z; vec4 m=mist(vP); vC=(t==2?mix(vec3(6.,3.2,9.),vec3(3.,6.,9.),fract(iA.z*.137)):uSunC[t])*iB.y*m.a*smoothstep(2.5,13.,z); gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const beamFS = HEAD + `in vec2 vQ; in vec3 vC; in vec3 vP; uniform float uTime, uOrg; uniform sampler2D tCook; layout(location=0) out vec4 o; void main(){ float r=1.-vQ.x*vQ.x; float n=texture(tCook,vec2(vP.x*.05+vQ.x*.12,(vP.z-uOrg)*.013+uTime*.004)).g; float e=r*r*smoothstep(0.,.14,vQ.y)*smoothstep(1.,.45,vQ.y)*(.35+1.1*n); o=vec4(vC*e,0.); }`;
export const glowVS = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix,projectionMatrix; out vec2 v; out vec3 vP; FLAT out vec4 vB; void main(){ v=position.xy; vec4 p=viewMatrix*vec4(iA.xyz,1.); p.xyz*=1.-.12/max(1.,-p.z); p.xy+=v*iA.w; vP=iA.xyz; vB=vec4(iB.rgb*smoothstep(.5,2.6,-p.z),iB.w); gl_Position=projectionMatrix*p; }`;
// w above one: a four-pointed star instead of a round glow
export const glowFS = HEAD + WORLD + FOG + `in vec2 v; in vec3 vP; FLAT in vec4 vB; layout(location=0) out vec4 o; void main(){ float r=length(v); if(r>1.) discard; float g=exp(-r*r*26.)*1.2+pow(1.-r,3.)*.16; if(vB.w>.5){ vec2 q=abs(v); g=max(0.,1.-r)*(exp(-min(q.x,q.y)*26.)*exp(-max(q.x,q.y)*3.2)*1.5+exp(-r*r*60.)*2.); } o=vec4(vB.rgb*g*mist(vP).a,0.); }`;
