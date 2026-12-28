// Shader library. Lighting model: baked irradiance (lightmaps on the architecture, an ambient-cube volume on
// everything that moves), prefiltered panoramas for glossy reflections, a mirrored render for the wet roofs,
// and one shadow-mapped sun outdoors.
export const HEAD = /* glsl */`
precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler3D; precision highp sampler2DShadow;
#define PI 3.14159265
`;
export const WORLD = /* glsl */`
uniform vec3 uCam; uniform float uTime; uniform vec3 uSunDir, uSunCol;
uniform float uSS[7]; uniform int uST[6];            // where each location starts, and which one it is
uniform vec4 uVolS, uVolL; uniform vec3 uFogC[4]; uniform vec4 uFogD; uniform vec4 uEavg; uniform vec3 uHazeSun, uHazeSky;
int segAt(float s, out float w, out int nx){ int k=0; for(int i=0;i<6;i++) if(s>=uSS[i]) k=i; float d=uSS[k+1]-s; nx=uST[min(k+1,5)]; w=smoothstep(-1.,3.,3.-d)*step(d,3.); return k; }
`;
export const VOLUME = /* glsl */`
uniform sampler3D tVol;
vec3 volT(int t,int dir,vec3 c){ vec3 q=texture(tVol,vec3(c.x,(float(t*60+dir*10)+c.y)/240.,c.z)).rgb; return pow(q,vec3(2.2)); }
vec3 volume(int k,vec3 P,vec3 N){ int t=uST[k]; vec3 c=vec3((clamp(P.x+12.,0.,24.)/24.*23.+.5)/24.,clamp((P.y-.85)/1.15+.5,.5,9.5),(-P.z-uSS[k])/uVolL[t]); vec3 n2=N*N;
  return (n2.x*volT(t,N.x>0.?0:1,c)+n2.y*volT(t,N.y>0.?2:3,c)+n2.z*volT(t,N.z>0.?4:5,c))*uVolS[t]; }
vec3 ambient(vec3 P,vec3 N,int k,int nx,float w){ vec3 a=volume(k,P,N); if(w>.001) a=mix(a,volume(min(k+1,5),P,N),w*.5); return a; }
`;
export const ENV = /* glsl */`
uniform sampler2DArray tEnv;
vec3 envL(vec2 u,int l,int t){ vec4 r=l==0?vec4(0.,0.,1.,.5):l==1?vec4(0.,.5,.5,.25):l==2?vec4(.5,.5,.5,.25):l==3?vec4(0.,.75,.5,.25):vec4(.5,.75,.5,.25); vec2 h=vec2(.75)/512.; return texture(tEnv,vec3(clamp(r.xy+u*r.zw,r.xy+h,r.xy+r.zw-h),float(t))).rgb; }
vec3 env(vec3 P,vec3 R,float rough,int t){
  vec3 d=R; if(t<3){ // the room is a corridor: aim at the wall the ray really meets
    vec3 b=vec3(R.x>0.?12.6:-12.6,R.y>0.?12.4:.0,0.); float a=min(abs((b.x-P.x)/(abs(R.x)<1e-4?1e-4:R.x)),abs((b.y-P.y)/(abs(R.y)<1e-4?1e-4:R.y))); a=min(a,60.); vec3 H=P+R*a; float L=uVolL[t]; float z=mod(-H.z-uSS[0],L)-L*.5; d=normalize(vec3(H.x,H.y-5.7,mix(H.z-P.z,-z,.0)+ (a>25.?R.z*4.:0.))); }
  vec2 u=vec2(.5+atan(d.x,-d.z)/(2.*PI),.5-asin(clamp(d.y,-1.,1.))/PI); float l=clamp(rough,0.,1.)*4.; int i=int(l); float f=l-float(i);
  vec3 c=mix(envL(u,i,t),envL(u,min(i+1,4),t),f); return (exp2(c*9.3243)-1.)/16.; }
vec3 envBRDF(vec3 f0,float r,float nv){ vec4 q=r*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04); float a=min(q.x*q.x,exp2(-9.28*nv))*q.x+q.y; vec2 ab=vec2(-1.04,1.04)*a+q.zw; return f0*ab.x+ab.y; }
`;
export const SHADOW = /* glsl */`
uniform sampler2DShadow tShadow; uniform mat4 uShM; uniform vec3 uShP; // texel size, 1 if on, softness
float ign(vec2 p){ return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715)))); }
float sunVis(vec3 P,vec3 N,int t){
  float far=t==3?.86:0.; if(uShP.y<.5) return far; vec3 q=(uShM*vec4(P+N*.07+uSunDir*.02,1.)).xyz; vec2 e=min(q.xy,1.-q.xy); float ed=smoothstep(0.,.04,min(e.x,e.y)); if(ed<=0.) return far;
  float a=ign(gl_FragCoord.xy)*6.2832, s=0.; mat2 r=mat2(cos(a),sin(a),-sin(a),cos(a)); vec2 k=uShP.xx*vec2(1.,1.)*uShP.z;
  s+=texture(tShadow,vec3(q.xy+r*vec2(-.33,-.93)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.88,-.42)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.36,.80)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(-.82,.36)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.06,-.12)*k,q.z));
#ifdef HQ
  s+=texture(tShadow,vec3(q.xy+r*vec2(-1.5,-.5)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(.5,-1.5)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(1.5,.6)*k,q.z)); s+=texture(tShadow,vec3(q.xy+r*vec2(-.5,1.55)*k,q.z)); s*=5./9.;
#endif
  return mix(far,s*.2,ed); }
`;
export const FOG = /* glsl */`
vec3 fogCol(int t,vec3 d){ if(t<3) return uFogC[t]; float m=max(dot(d,uSunDir),0.); return mix(uHazeSky,uHazeSun,.62*pow(m,6.)+.38*pow(m,48.)); }
vec3 fog(vec3 col,vec3 P,bool sky){ vec3 D=P-uCam; float L=length(D); vec3 d=D/L; float s0=-uCam.z,s1=-P.z,T=1.; vec3 acc=vec3(0.); float ds=s1-s0; if(ds<.01){ return col; }
  for(int i=0;i<6;i++){ float a=max(s0,uSS[i]),b=min(s1,uSS[i+1]); if(b>a){ int t=uST[i]; if(sky&&t==3) break; float l=L*(b-a)/ds; float dn=uFogD[t]; if(t==3) dn*=exp(-max(P.y-20.,0.)*.004); float k=exp(-l*dn); acc+=T*(1.-k)*fogCol(t,d); T*=k; } }
  return col*T+acc; }
`;
export const BUMP = /* glsl */`
vec3 bump(vec3 N,vec3 p,vec2 uv,vec2 n,float k){ vec3 a=dFdx(p),b=dFdy(p); vec2 c=dFdx(uv),d=dFdy(uv); vec3 u=cross(b,N),v=cross(N,a); vec3 T=u*c.x+v*d.x,B=u*c.y+v*d.y; float i=inversesqrt(max(max(dot(T,T),dot(B,B)),1e-20)); n=(n*2.-1.)*k; return normalize(T*i*n.x+B*i*n.y+N*sqrt(max(.05,1.-dot(n,n)))); }
float ggx(vec3 N,vec3 V,vec3 L,float r){ vec3 H=normalize(V+L); float a=r*r,nh=max(dot(N,H),0.),d=nh*nh*(a*a-1.)+1.; float nl=max(dot(N,L),0.),nv=max(dot(N,V),.02); float D=a*a/(PI*d*d); float G=.5/mix(2.*nl*nv,nl+nv,a); return D*G*nl; }
`;
const VIN = /* glsl */`
in vec3 position; in vec4 normal; in vec2 uv; in vec2 uv1; in vec4 color; in vec4 surf; in vec4 iA; in vec4 iB;
uniform mat4 viewMatrix, projectionMatrix;
out vec3 vP; out vec3 vN; out vec2 vUv; out vec2 vUv1; out vec4 vCol; out vec3 vSrf; flat out ivec2 vId; flat out vec4 vA; flat out vec4 vB;
`;
const FIN = /* glsl */`
in vec3 vP; in vec3 vN; in vec2 vUv; in vec2 vUv1; in vec4 vCol; in vec3 vSrf; flat in ivec2 vId; flat in vec4 vA; flat in vec4 vB;
uniform sampler2DArray tAlb, tNrm; uniform float uClipY; layout(location=0) out vec4 oCol;
`;
// architecture ----------------------------------------------------------------
export const staticVS = HEAD + VIN + WORLD + `
#ifndef REFL
` + VOLUME + `
out vec3 vDom;
#endif
void main(){ vec3 p=position; vec3 n=normal.xyz; float zs=iB.x<0.?-1.:1.; p.z*=zs; n.z*=zs; vP=p+iA.xyz; vN=n; vUv=uv; vUv1=uv1; vCol=vec4(color.rgb*2.,color.a); vSrf=vec3(surf.y*.01,surf.z/255.,surf.w/255.); vId=ivec2(int(surf.x+.5),int(normal.w*127.+.5)); vA=iA; vB=iB;
#ifndef REFL
  // direction most of the light comes from, so surface relief shows under baked light
  float w; int nx; int k=segAt(-vP.z,w,nx); vec3 q=vP+n*.5; vec3 e=vec3(0.);
  e.x=dot(volume(k,q,vec3(1,0,0))-volume(k,q,vec3(-1,0,0)),vec3(.33)); e.y=dot(volume(k,q,vec3(0,1,0))-volume(k,q,vec3(0,-1,0)),vec3(.33)); e.z=dot(volume(k,q,vec3(0,0,1))-volume(k,q,vec3(0,0,-1)),vec3(.33));
  float m=dot(volume(k,q,n)+volume(k,q,vec3(0,1,0)),vec3(.33)); vDom=clamp(e/max(m,1e-3),-1.6,1.6);
#endif
  gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const staticFS = HEAD + FIN + WORLD + ENV + SHADOW + FOG + BUMP + `
uniform sampler2D tLm; uniform float uLmS; uniform float uSunOn;
#ifndef REFL
in vec3 vDom;
#endif
void main(){
#ifdef REFL
  if(vP.y<uClipY) discard;
#endif
  vec3 L; float e=vSrf.z; vec3 V=uCam-vP; float dist=length(V); V/=dist; vec3 N=normalize(vN);
  if(e>.01){ L=vCol.rgb*e*e*32.*mix(1.,.28,smoothstep(45.,190.,dist)); }  // far lamps are smaller than a pixel: calm them so they do not twinkle
  else {
    float ly=float(vId.x); vec3 alb=texture(tAlb,vec3(vUv,ly)).rgb*vCol.rgb; vec3 nt=texture(tNrm,vec3(vUv,ly)).xyz; vec3 E=pow(texture(tLm,vUv1).rgb,vec3(2.2))*uLmS; float metal=vSrf.y,rough=clamp(nt.z*vSrf.x,.05,1.);
#ifdef REFL
    L=alb*(1.-metal*.6)*E/PI; if(uSunOn>.5){ float nl=dot(N,uSunDir); if(nl>0.) L+=alb/PI*uSunCol*nl*sunVis(vP,N,3); }
#else
    vec3 Nd=bump(N,vP,vUv,nt.xy,1.); E*=clamp(1.+1.5*dot(Nd-N,vDom),.35,2.2);
    float w; int nx; int k=segAt(-vP.z,w,nx); int t=uST[k]; float nv=max(dot(Nd,V),.03); vec3 f0=mix(vec3(.04),alb,metal);
    L=alb*(1.-metal)*E/PI;
    float occ=clamp(dot(E,vec3(.33))/uEavg[t],0.,1.); L+=env(vP,reflect(-V,Nd),rough,t)*envBRDF(f0,rough,nv)*occ;
    if(uSunOn>.5){ float nl=dot(Nd,uSunDir); if(nl>0.&&dot(N,uSunDir)>-.05){ float s=sunVis(vP,N,3)*smoothstep(-.05,.1,dot(N,uSunDir)); L+=uSunCol*s*(alb*(1.-metal)/PI*nl+f0*min(ggx(Nd,V,uSunDir,max(rough,.12)),12.)); } }
#endif
  }
  L=fog(L,vP,false);
#ifdef REFL
  oCol=vec4(L,vP.y-uClipY);
#else
  oCol=vec4(L,gl_FragCoord.w);
#endif
}`;
// rolling stock and props -------------------------------------------------------
export const dynVS = HEAD + VIN + WORLD + `
#ifdef COIN
out vec3 vL;
#endif
void main(){ vec3 p=position; vec3 n=normal.xyz;
#ifdef COIN
  vL=p; float a=iB.x,c=cos(a),s=sin(a); p*=iB.y; p.xz=mat2(c,-s,s,c)*p.xz; n.xz=mat2(c,-s,s,c)*n.xz;
#else
  float zs=iB.x<0.?-1.:1.; p.z*=zs; n.z*=zs;   // |iB.x| carries how fast the object closes on us, for motion blur
#endif
  vP=p+iA.xyz; vN=n; vUv=uv; vUv1=uv1; vCol=vec4(color.rgb*2.,color.a); vSrf=vec3(surf.y*.01,surf.z/255.,surf.w/255.); vId=ivec2(int(surf.x+.5),int(normal.w*127.+.5)); vA=iA; vB=iB; gl_Position=projectionMatrix*(viewMatrix*vec4(vP,1.)); }`;
export const dynFS = HEAD + FIN + WORLD + VOLUME + ENV + SHADOW + FOG + BUMP + `
uniform sampler2D tRoof, tRefl, tSigns, tDecals, tInside, tDriver; uniform vec2 uInvRes; uniform vec4 uLid; uniform float uReflOn; uniform vec3 uBlob[3]; uniform float uFoc;
#ifdef COIN
in vec3 vL;
#endif
// mirrored scene, blurred more the further the reflected thing is from the surface
vec3 planar(vec2 uv,vec3 Nd,vec3 V,float dist,float rough){
  float vy=max(V.y,.06); vec2 o=vec2(Nd.x,-Nd.z)*.30/(1.+dist*.06); o.y*=.8; float h=textureLod(tRefl,uv+o*.4,2.5).a; h=clamp(h,.0,14.);
  float dr=h/vy, rc=dr*(rough*rough*1.05+.004), px=rc*uFoc/(dist+dr); float st=clamp(.55/vy,1.,3.2); float lod=clamp(log2(px*.62+1.),0.,6.5); vec2 q=vec2(0.,px*st*.42)*uInvRes; o*=min(1.,h*.35+.06);
  vec3 c=textureLod(tRefl,uv+o,lod).rgb*.30; c+=textureLod(tRefl,uv+o+q,lod).rgb*.22; c+=textureLod(tRefl,uv+o-q,lod).rgb*.22; c+=textureLod(tRefl,uv+o+q*2.1,lod+.4).rgb*.13; c+=textureLod(tRefl,uv+o-q*2.1,lod+.4).rgb*.13; return c; }
float blob(vec3 P){ float a=1.; for(int i=0;i<3;i++){ vec3 d=uBlob[i]-P; float h=max(d.y,.02); if(d.y<-.1) continue; float r=length(d.xz)/(.17+h*.55); a*=1.-.62*exp(-r*r*1.6)/(1.+h*h*2.2); } return a; }
vec3 inside(vec2 q,vec3 V,float s,out float spec){ // look through the window at the lit interior
  vec3 d=-V; float dx=max(abs(d.x),.12); float t=2.55/dx; vec2 far=q+vec2(d.z,d.y)*t; vec3 c;
  float ty=d.y>0.?(3.28-q.y)/max(d.y,1e-3):(1.12-q.y)/min(d.y,-1e-3);
  if(ty<t){ vec2 z=vec2(q.x+d.z*ty,ty*dx); c=d.y>0.?mix(vec3(.55,.53,.48),vec3(6.5,6.2,5.6),smoothstep(.10,.03,abs(z.y-1.28)-.10)):vec3(.092,.086,.080)*(.90+.10*step(.5,fract(z.x*1.7)))*(.75+.35*smoothstep(.2,2.4,z.y)); }
  else c=texture(tInside,vec2(fract(-far.x/16.+s*.37),.5+.5*clamp((far.y-1.12)/2.16,0.,1.))).rgb*2.2;
  float tm=.72/dx; vec2 m=q+vec2(d.z,d.y)*tm; if(m.y>1.1&&m.y<3.27){ vec4 p=texture(tInside,vec2(fract(-m.x/16.+s*.61),.5*clamp((m.y-1.12)/2.16,0.,1.))); float k=smoothstep(.02,.06,max(p.r,max(p.g,p.b))); c=mix(c,p.rgb*1.9,k); }
  return c; }
void main(){
#ifdef REFL
  if(vP.y<uClipY+.012) discard;
#endif
  vec3 V=uCam-vP; float dist=length(V); V/=dist; vec3 N=normalize(vN); int fl=vId.y; float e=vSrf.z; vec3 L=vec3(0.);
#ifndef REFL
  if(vP.y>uClipY+.36&&dist<3.4){ float f=smoothstep(1.1,3.4,dist); if(ign(gl_FragCoord.xy)>f*1.02) discard; }  // gantries melt away as the camera goes through them
#endif
  float w; int nx; int k=segAt(-vP.z,w,nx); int t=uST[k];
  if(fl==6){ float on=vA.w>1.?step(.5,fract(uTime*1.35+vA.w*.37+(vP.x>vA.x?.5:0.))):1.; L=mix(vCol.rgb*.12,vCol.rgb*e*e*32.*(vA.w>1.?1.25:1.),on); }
  else if(e>.01) L=vCol.rgb*e*e*32.;
  else {
    float ly=float(vId.x),metal=vSrf.y,ao=vCol.a; vec2 tuv=vUv+vec2(fract(vA.w*7.31),fract(vA.w*3.17)); vec3 alb=texture(tAlb,vec3(tuv,ly)).rgb*vCol.rgb; vec3 nt=texture(tNrm,vec3(tuv,ly)).xyz; float rough=clamp(nt.z*vSrf.x,.05,1.),bk=1.,wet=0.; bool roof=fl==1||fl==7;
    if(fl==3){ alb=texture(tDecals,vUv).rgb; alb*=alb*.35+.65; rough=.42; }
    if(roof){ vec3 m=texture(tRoof,vec2((vB.y+clamp(vUv1.x,.002,.998))*.25,vUv1.y)).rgb; float a=fl==7?min(1.,m.r*1.2+.1):m.r; ao=fl==7?ao:min(ao*1.25+.05,1.)*a; float g=m.g; alb*=mix(vec3(1.),vec3(.40,.36,.31),g*(fl==7?.45:1.)); wet=m.b*(fl==7?.5:1.); rough=clamp(rough+g*.20-.05,.06,1.); rough=mix(rough,.085,wet*.80); alb*=1.-.30*wet; bk=1.-.75*wet; metal*=1.-.35*g; }
#ifdef COIN
    { vec2 q=vL.xy/.34; float r=length(q); float a=atan(q.x,q.y); q.x=abs(q.x); vec2 s0=vec2(.40,-.06),s1=vec2(0.,.33); vec2 pa=q-s0,ba=s1-s0; float roof=length(pa-ba*clamp(dot(pa,ba)/dot(ba,ba),0.,1.)), line=length(vec2(max(q.x-.40,0.),q.y+.33)); float h=smoothstep(.118,.075,min(roof,line))*step(abs(vL.z),.2)+smoothstep(.70,.73,r)*smoothstep(.79,.76,r)*.6; float edge=step(.985,r)*(.5+.5*sin(a*90.)); alb=mix(vec3(.93,.60,.17),vec3(1.,.80,.36),clamp(h,0.,1.)); alb*=1.-.35*edge; rough=mix(.30,.20,clamp(h,0.,1.)); vec2 g=vec2(dFdx(h),dFdy(h)); vec3 X=dFdx(vP),Y=dFdy(vP); N=normalize(N-(X*g.x/max(dot(X,X),1e-8)+Y*g.y/max(dot(Y,Y),1e-8))*.010*(1.-smoothstep(12.,30.,dist))); metal=1.; ao=1.; }
    vec3 Nd=N;
#elif defined(REFL)
    vec3 Nd=N;
#else
    vec3 Nd=bump(N,vP,tuv,nt.xy,bk*(roof?.55:1.));
#endif
    vec3 q=vP+N*.42; q.y=max(q.y,.9); vec3 E=ambient(q,Nd,k,nx,w)*ao; float nv=max(dot(Nd,V),.03); vec3 f0=mix(vec3(.04),alb,metal);
#ifndef REFL
    if(roof&&dist<26.) { float b=blob(vP); E*=b; ao*=mix(1.,b,.6); }
#endif
    if(fl==4){ L=vec3(0.); vec2 u=vUv; float r=vB.w; bool front=u.y>=2.; if(!front) u.x=1.-u.x; u.y=front?u.y-2.:u.y; u.y=(floor(r)+1.-clamp(u.y,.03,.97))/8.; vec3 c=texture(tSigns,vec2(u.x,1.-u.y)).rgb; L=c*c*vec3(9.); alb=vec3(.02); rough=.25; f0=vec3(.04); metal=0.; }
    if(fl==2){ float sp; vec3 c=inside(vUv,V,vA.w,sp); float lit=vB.z; L=c*lit*vec3(.50,.435,.335); alb=vec3(.01); rough=.07; f0=vec3(.045); metal=0.; Nd=N; nv=max(dot(N,V),.03); }
    if(fl==5){ vec4 c=vec4(0.); vec2 u=vUv; if(u.x<.334){ u.x*=3.; u+=vec2(V.x/max(V.z,.2),-V.y/max(V.z,.2))*vec2(.10,.08); c=texture(tDriver,clamp(u,.01,.99)); } L=c.rgb*c.a*.55*max(E*.5+.10,vec3(.05)); alb=vec3(.012); rough=.09; f0=vec3(.05); metal=0.; Nd=N; nv=max(dot(N,V),.03); }
    L+=alb*(1.-metal)*E/PI; vec3 R=reflect(-V,Nd); vec3 br=envBRDF(f0,rough,nv); vec3 ev;
#ifndef REFL
    if(roof&&uReflOn>.5&&N.y>.72&&vP.y>uClipY-.16&&vP.y<uClipY+.07){ ev=planar(gl_FragCoord.xy*uInvRes,vec3(Nd.x,Nd.y,Nd.z),V,dist,rough); float fz=smoothstep(.72,.9,N.y); if(fz<1.) ev=mix(env(vP,R,rough,t),ev,fz); br+=wet*(.02+.55*pow(1.-nv,4.))*(1.-br); }
    else
#endif
      ev=env(vP,R,rough,t);
    float occ=clamp(dot(E,vec3(.33))/uEavg[t]*1.5+(fl==2||fl==5?.25:0.),0.,1.); occ=roof?mix(1.,ao,.8):occ*(.35+.65*ao); L+=ev*br*occ;
    float nl=dot(Nd,uSunDir); if(nl>0.&&(t==3||w>0.||nx==3)){ float s=sunVis(vP,N,t)*smoothstep(-.03,.08,dot(N,uSunDir)); if(s>0.) L+=uSunCol*s*(alb*(1.-metal)/PI*nl+(f0+wet*.04)*min(ggx(Nd,V,uSunDir,max(rough*(roof?1.25:1.),.14)),roof?7.:12.)); }
  }
  L=fog(L,vP,false);
#ifdef REFL
  oCol=vec4(L,vP.y-uClipY);
#elif defined(COIN)
  oCol=vB.z>.5?vec4(L*1.25,-.25):vec4(L,gl_FragCoord.w);  // coins on their way to the counter travel with the camera, so they do not smear
#else
  oCol=vec4(L,gl_FragCoord.w*abs(vB.x));
#endif
}`;
// sun depth ---------------------------------------------------------------------
export const depthVS = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix;
void main(){ vec3 p=position;
#ifdef COIN
 float a=iB.x,c=cos(a),s=sin(a); p*=iB.y; p.xz=mat2(c,-s,s,c)*p.xz;
#else
 p.z*=iB.x<0.?-1.:1.;
#endif
 gl_Position=projectionMatrix*(viewMatrix*vec4(p+iA.xyz,1.)); }`;
export const depthFS = HEAD + `layout(location=0) out vec4 oCol; void main(){ oCol=vec4(1.); }`;

// sky, drawn where nothing else is ------------------------------------------------
export const skyVS = HEAD + `in vec3 position; uniform mat4 uInvVP; out vec3 vD; uniform vec3 uCam; void main(){ gl_Position=vec4(position.xy,1.,1.); vec4 p=uInvVP*vec4(position.xy,1.,1.); vD=p.xyz/p.w-uCam; }`;
export const SKYTEX = /* glsl */`uniform sampler2D tSky; uniform float uSkyS;
vec3 skyTex(vec3 d){ float az=atan(d.x,-d.z)*57.29578,el=asin(clamp(d.y,-1.,1.))*57.29578; vec2 u=vec2(az/150.+.5,(el+4.)/68.); u.x=u.x<0.?-u.x:u.x>1.?2.-u.x:u.x; vec3 c=pow(texture(tSky,clamp(u,.001,.999)).rgb,vec3(2.2))*uSkyS; float l=dot(c,vec3(.2126,.7152,.0722)); c=max(mix(vec3(l),c,1.14),vec3(0.))/(1.+max(l-.9,0.)*.35); float g=clamp((c.r-c.b)/max(c.r,.02),0.,1.); float b=clamp((c.b-c.r)/max(c.b,.02)*1.6,0.,1.); return c*mix(mix(vec3(.96,1.,1.10),vec3(.66,.94,1.50),b),vec3(1.05,.90,1.24),g); }
`;
export const skyFS = HEAD + `in vec3 vD; layout(location=0) out vec4 oCol;` + WORLD + FOG + SKYTEX + `
void main(){ vec3 d=normalize(vD); vec3 L=skyTex(d); float m=dot(d,uSunDir); 
#ifndef REFL
  L+=uSunCol*(smoothstep(.99982,.99992,m)*7.+pow(max(m,0.),1400.)*.55+pow(max(m,0.),160.)*.045);
#else
  L+=uSunCol*pow(max(m,0.),60.)*.10;
#endif
  L=fog(L,uCam+d*3000.,true);
#ifdef REFL
  oCol=vec4(L,14.);
#else
  oCol=vec4(L,0.);
#endif
}`;
// cables and ropes: ribbons that never get thinner than a pixel, fading instead ------
export const wireVS = HEAD + `in vec3 position; in vec4 normal; in vec2 uv; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; uniform vec3 uCam; uniform float uFoc; out vec3 vP; out float vS; out float vF; out vec3 vT;
void main(){ vec3 p=position; vec3 t=normal.xyz; float zs=iB.x<0.?-1.:1.; p.z*=zs; t.z*=zs; p+=iA.xyz; vec3 v=uCam-p; float d=length(v); vec3 s=normalize(cross(t,v/d)); float px=d/uFoc*1.15; float r=max(uv.y,px*.5); vF=min(1.,uv.y/r); p+=s*uv.x*r; vP=p; vS=uv.x; vT=t; gl_Position=projectionMatrix*(viewMatrix*vec4(p,1.)); }`;
export const wireFS = HEAD + WORLD + VOLUME + FOG + `in vec3 vP; in float vS; in float vF; in vec3 vT; layout(location=0) out vec4 oCol;
void main(){ vec3 V=normalize(uCam-vP); vec3 s=normalize(cross(vT,V)); vec3 N=normalize(s*vS+cross(s,vT)*sqrt(max(0.,1.-vS*vS))*sign(dot(cross(s,vT),V))); float w; int nx; int k=segAt(-vP.z,w,nx); vec3 a=vec3(.20,.19,.18); vec3 L=a*volume(k,vP,N)/PI; vec3 H=normalize(V+uSunDir); float th=dot(vT,H); float an=pow(max(0.,1.-th*th),24.); L+=uSunCol*(a/PI*max(dot(N,uSunDir),0.)+an*.16*step(0.,dot(N,uSunDir)+.35)); L=fog(L,vP,false); oCol=vec4(L,vF*.92); }`;
// light falling from the round skylights: closed form along the view ray -------------
export const shaftVS = HEAD + `in vec3 position; in vec4 iA; in vec4 iB; uniform mat4 viewMatrix, projectionMatrix; out vec3 vP; flat out vec4 vA; flat out vec4 vB; void main(){ vec3 p=position; float y=p.y; vec2 tilt=vec2(iB.x,iB.y)*(1.-y); p.xz*=iB.w*(1.+.30*(1.-y)); p.xz+=tilt; p.y=mix(iB.z,iA.y,y); p.xz+=iA.xz; vP=p; vA=iA; vB=iB; gl_Position=projectionMatrix*(viewMatrix*vec4(p,1.)); }`;
export const shaftFS = HEAD + WORLD + FOG + `in vec3 vP; flat in vec4 vA; flat in vec4 vB; layout(location=0) out vec4 oCol;
float n2(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); vec4 h=fract(sin(vec4(0.,1.,57.,58.)+i.x+i.y*57.)*43758.5453); return mix(mix(h.x,h.y,f.x),mix(h.z,h.w,f.x),f.y); }
void main(){ vec3 d=normalize(vP-uCam); float y0=vB.z,y1=vA.y; vec3 top=vA.xyz,bot=vec3(vA.x+vB.x,y0,vA.z+vB.y); vec3 ax=(bot-top)/(top.y-y0); // axis per metre of drop
  float R=vB.w*1.16; vec2 o=uCam.xz-top.xz-(ax.xz)*(top.y-uCam.y), e=d.xz+ax.xz*d.y; float A=dot(e,e),B=dot(o,e),C=dot(o,o)-R*R; float q=B*B-A*C; if(q<=0.) discard; q=sqrt(q); float t0=(-B-q)/A,t1=(-B+q)/A;
  float ya=(y0-uCam.y)/d.y,yb=(y1-uCam.y)/d.y; t0=max(t0,max(0.,min(ya,yb))); t1=min(t1,max(ya,yb)); if(t1<=t0) discard;
  vec3 m=uCam+d*(t0+t1)*.5; vec2 c=o+e*(-B/A); float r=clamp(1.-dot(c,c)/(R*R),0.,1.); float I=(t1-t0)*r*(.55+.45*r); float h=clamp((m.y-y0)/(y1-y0),0.,1.);
  float dust=.72+.56*n2(vec2(m.y*.55-uTime*.10,m.x*1.4+m.z*.9+uTime*.05))*n2(m.xz*1.1+vec2(uTime*.07,m.y*.7)); vec3 L=vec3(.88,.95,1.)*I*mix(.62,1.,h)*dust*vA.w; float zc=length(uCam.xz-m.xz); float far=exp(-zc*.010)*smoothstep(1.,15.,zc)*smoothstep(0.,.13,h); oCol=vec4(L*far,0.); }`;
