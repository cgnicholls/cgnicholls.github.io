// Programs for the best picture only: what a strong laptop or desktop can draw on top of what everyone gets.
import { HEAD, WORLD, SHADOW } from './glsl.js';
// The rainbow as a sheet of glass a hand thick. Light runs along inside it at two depths, fine threads and grains of glitter catch the sun as
// she passes, and the world above lies in its surface
export const ribFineFS = HEAD + WORLD + SHADOW + `in vec3 vP; in vec4 vQ, vMi; FLAT in vec2 vI; uniform vec4 uBlob[5], uRip[4]; uniform vec3 uRibK[5]; uniform sampler2D tHM; uniform vec2 uInvRes; uniform float uFoc; layout(location=0) out vec4 o;
float under(vec4 b){ vec3 d=b.xyz-vP; float h=max(d.y,0.); return 1.-.62*exp(-dot(d.xz,d.xz)/(b.w*b.w*(1.+h*h*9.))*1.4)/(1.+h*h*14.); }
vec3 h3(vec2 p){ vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973)); q+=dot(q,q.yxz+33.33); return fract((q.xxy+q.yzz)*q.zyx); }
vec3 wave(vec4 q){ vec2 d=(vP.xz-q.xy)*vec2(1.,.8); float r=length(d)+1e-4,g=(r-.10-q.z*3.)*7.,e=q.w*exp(-g*g); return vec3(d/r*g*e,e); } // the slope of a ring running out from a hoof, and how bright it is
// grains of glitter, z to the metre: each lies at an angle of its own and flashes when that sends light to the eye
float grains(vec2 u,float z,vec3 V,vec3 L,float px){ vec2 g=u*z,i=floor(g),f=fract(g)-.5; vec3 h=h3(i+z); f-=(h.xy-.5)*.6; float r=length(f),s=.10+.20*h.z*h.z; vec3 n=normalize(vec3((h.x-.5)*.9,1.,(h.y-.5)*.9)); float a=pow(max(dot(n,normalize(V+L)),0.),60.)*2.2+pow(.5+.5*sin(dot(V,vec3(97.,61.,83.)*(h.zxy-.3))+h.y*40.),40.)*.55; return a*step(.86,h.z)*smoothstep(s+px*z,s*.35,r)*smoothstep(.55,.12,px*z); }
void main(){ vec3 V=uCam-vP; float dist=length(V); V/=dist; float x=vQ.x,s=vQ.y,at=-vP.z; int k=int(dot(step(vec4(uSS[1],uSS[2],uSS[3],uSS[4]),vec4(at)),vec4(1.))+step(uSS[5],at)+.5),t=uST[k]; vec3 L=sunDir(t); float px=dist/uFoc;
  float a=at-uSS[k],b=uSS[k+1]-at,gs=t==2||t==3?smoothstep(0.,9.,min(a,b)):1.; vec3 G=mix(uRibK[t],uRibK[uST[min(k+1,5)]],.5*(1.-smoothstep(0.,9.,b))); G=mix(G,uRibK[uST[max(k-1,0)]],k>0?.5*(1.-smoothstep(0.,9.,a)):0.);
  vec3 W=wave(uRip[0])+wave(uRip[1])+wave(uRip[2])+wave(uRip[3]); vec2 u=vec2(x*1.47,s),dp=clamp(V.xz/max(V.y,.10),-6.,6.)*vec2(-1.,1.); // where a line of sight arrives deeper down
  float near=smoothstep(46.,10.,dist); vec2 u1=u+dp*.055,u2=u+dp*.15; float n0=texture(tCook,vec2(u.x*.109+vI.x,u.y*.021-uTime*.012)).g,n1=texture(tCook,vec2(u1.x*.31+vI.x*3.,u1.y*.052-uTime*.020)).g,n2=texture(tCook,vec2(u2.x*.42-vI.x,u2.y*.0085-uTime*.045)).r,n3=texture(tCook,vec2(u1.x*1.9+vI.x*5.,u1.y*.030-uTime*.030)).r;
  float x1=x+((n0-.5)*.10+(n1-.5)*.05)*smoothstep(60.,8.,dist)+W.x*.05; vec3 c=bow(x1*1.02),b1=bow(x1); float y=dot(c,vec3(.3,.6,.1)); c=mix(c,c*c*1.10,.46); // deeper colour inside the glass
  float silk=smoothstep(.56,.97,n3)*smoothstep(.35,.8,n2),vein=smoothstep(.55,.95,n2); c=mix(c,vec3(1.),.02+.10*vein+.16*silk*near)*(.70+.40*n0+.34*(n1-.35)*near)*G; c*=1.+.16*(1.-y); c+=b1*G*silk*.28*near;
  float sh=shade(vP,vec3(0.,1.,0.),t); c*=mix(vec3(.60,.58,.68),vec3(1.),sh); c*=under(uBlob[0])*under(uBlob[1])*under(uBlob[2])*under(uBlob[3])*under(uBlob[4]);
  vec3 N=normalize(vec3(.10*x+(n1-.5)*.035*near+W.x*.16,1.,(n0-.5)*.03*near+W.y*.16)); float nv=max(dot(N,V),0.),f1=1.-nv,fr=.095+.44*pow(f1,3.4); vec3 R=reflect(-V,N);
  vec2 q=gl_FragCoord.xy*uInvRes+vec2(N.x-.10*x,N.z)*.10; float lod=.5+.9*n1; vec3 r=textureLod(tHM,q,lod).rgb*.75+textureLod(tHM,q,lod+2.4).rgb*.25; c=c*(1.-fr*.85)+min(r,vec3(9.))*fr*1.05;
  c+=uSunC[t]*sh*gs*(pow(max(dot(normalize(vec3(R.x*.55,R.y,R.z)),normalize(vec3(L.x*.55,L.y,L.z))),0.),90.)*.16+pow(max(dot(R,L),0.),900.)*.8);
  float gl=grains(u,46.,V,L,px)*.62+grains(u+.37,105.,V,L,px)*.55+grains(u2,21.,V,L,px)*.30; c+=(mix(vec3(1.),b1*1.5,.55)*.9+uSunC[t]*.18*gs*sh)*gl*G; // tinted by the band each grain lies in
  c+=(vec3(1.,.95,.9)+b1*.8)*.62*W.z; // rings of light where a hoof came down
  c+=(.5+.5*cos(6.2832*(nv*1.3+x*.6+vec3(0.,.33,.67))))*f1*f1*f1*.10*G; // mother-of-pearl towards the distance
  float ax=abs(x),e=(ax-.962)/.022,e2=(ax-.905)/.010; c=mix(c,vec3(1.85,1.80,1.90)*G,exp(-e*e)*.62); c+=b1*G*(exp(-e2*e2)*.30+exp(-max(1.-ax,0.)*26.)*.35); c=mix(c,vec3(1.9,1.8,1.9)*G,min((exp(-vQ.z*1.5)+exp(-vQ.w*1.9))*.62,.85));
  o=vec4(c*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
// A crystal as a clear six-sided column. A line of sight goes in through one face, bends, and is thrown about inside until it finds a way
// out; what it meets there, red, green and blue each a little apart, is what one sees. h: where the point begins (below nothing: this face
// is part of the point)
export const cryFineVS = (vs) => vs.replace('FLAT out float vSg;', 'FLAT out float vSg; out float vH;').replace('void main(){', 'void main(){ vH=normal.w*1.007874;');
export const cryFineFS = HEAD + WORLD + `in vec3 vP, vN, vC; in vec3 vU; in vec4 vMi; in float vH; FLAT in float vSg; uniform sampler2D tCook; layout(location=0) out vec4 o; int sg,t;
vec3 room(vec3 R){ vec3 a=ambient(vP,R,sg)/PI; float b=sin(R.x*5.3+R.z*3.1+1.+vP.z*.11)*sin(R.y*7.1-R.x*2.3+R.z*1.7); a*=.34+1.9*smoothstep(-.15,.75,b); // what lies around, broken into bright and dark, and the lamps in it
  if(t==2) a+=vec3(2.3,1.0,1.9)*pow(max(dot(R,vec3(-.62,.52,-.59)),0.),24.)+vec3(.6,1.4,2.4)*pow(max(dot(R,vec3(.70,.38,-.60)),0.),24.)+vec3(2.2,1.9,2.7)*pow(max(dot(R,vec3(.10,.96,.26)),0.),36.); else a+=uSunC[t]*.5*pow(max(dot(R,sunDir(t)),0.),90.); return a; }
void main(){ sg=int(vSg+.5); t=uST[sg]; vec3 V=normalize(uCam-vP),N=normalize(vN); float h=vU.y,tip=step(vH,0.),h0=abs(vH),pulse=.85+.15*sin(uTime*1.3+vP.z*.4+vP.x);
  // how wide this face is, and which way the column runs
  vec3 x1=dFdx(vP),x2=dFdy(vP); vec2 d1=dFdx(vU.xy),d2=dFdy(vU.xy); float det=d1.x*d2.y-d2.x*d1.y; det=(det<0.?-1.:1.)*max(abs(det),1e-9); vec3 Pu=(x1*d2.y-x2*d1.y)/det,Pv=(x2*d1.x-x1*d2.x)/det,E=normalize(Pu-N*dot(Pu,N)+1e-5),A=cross(E,N); if(dot(A,Pv)<0.) A=-A; float w=clamp(length(Pu),.03,1.6),lg=max(length(Pv),.1);
  float du=min(vU.x,1.-vU.x); if(tip>.5) du=max(du-.5*clamp((h-h0)/(1.-h0),0.,1.),0.); float dv=abs(h-h0)*lg; // how far to the nearest edge
  float r=.866*w,len=0.,hh=h,inner=0.; vec3 Q=refract(-V,N,.655),D=Q; vec2 p=vec2((vU.x-.5)*w,-r);
  for(int b=0;b<3;b++){ vec2 q=vec2(dot(Q,E),-dot(Q,N)),m=vec2(0.,1.); float s=9.; for(int i=0;i<6;i++){ float a=float(i)*1.0471976; vec2 k=vec2(sin(a),-cos(a)); float d=dot(q,k); if(d>1e-3){ float x=(r-dot(p,k))/d; if(x<s){ s=x; m=k; } } } s=clamp(s,0.,3.*w); p+=q*s; len+=s; hh+=dot(Q,A)*s/lg; float l=abs(dot(p,vec2(-m.y,m.x)))/w; inner+=smoothstep(.455,.497,l)*(b==0?1.:.55); vec3 K=E*m.x-N*m.y; if(tip>.5||hh>h0) K=normalize(K+A*.62); D=refract(Q,-K,1.527); if(dot(D,D)>.01) break; Q=reflect(Q,K); D=Q; }
  vec3 tr=exp(log(clamp(vC*.92+.04,.05,.97))*len/(w*1.35)); vec3 e=normalize(D),dd=cross(e,A)*.045; vec3 li=vec3(room(normalize(e+dd)).r,room(e).g,room(normalize(e-dd)).b);
  float fog=texture(tCook,vec2(dot(vP+D*.1,E)*.8+vH*3.,dot(vP,A)*.33)).r,low=1.-clamp(hh,0.,1.);
  vec3 c=li*tr*1.75+vC*(1.15*low*low*low+.13)*pulse*(.55+.9*fog)*(t==2?1.:.6)+vC*tr*inner*.55; // milky and glowing where it grows from the rock, clear towards its point
  float st=texture(tCook,vec2(.37+vP.x*.01,h*lg*1.9)).g-.5,nv=max(dot(N,V),0.),fr=.05+.95*pow(1.-nv,5.); vec3 R=reflect(-V,normalize(N+A*st*.16*(1.-tip))); c=c*(1.-fr)+room(R)*fr*1.5+(t==2?vec3(1.6,1.3,2.2):uSunC[t]*.6)*(pow(max(dot(R,sunDir(t)),0.),70.)+.7*pow(max(dot(R,normalize(vec3(-.5,.6,.55))),0.),60.));
  float px=length(fwidth(vP))*.7,bw=.010+.006*w,ew=max(bw,px*1.4),ed=(1.-smoothstep(ew*.35,ew,du*w))*bw/ew; ed=max(ed,(1.-smoothstep(ew*.35,ew,dv))*bw/ew*.8); c=mix(c,vC*.75+vec3(.62,.60,.70)*(t==2?1.:.8)+room(normalize(N+V*.3))*.35,ed*.72*smoothstep(.02,.35,h)); // worn edges catch the light
  c+=vec3(1.7,1.6,1.8)*pow(max(sin(uTime*2.1+dot(N,vec3(9.,17.,23.))),0.),60.)*smoothstep(.45,1.,h)*.45; o=vec4(c*vMi.a+vMi.rgb,gl_FragCoord.w); }`;
