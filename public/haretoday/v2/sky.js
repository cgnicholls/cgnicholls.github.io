/* The far world: sky, sun or moon, clouds or aurora, and four layers of hills, drawn by one shader.
   N0 is the old half of the day and N1 the new one; W is how far the change has spread from the hare. */
const Sky = (() => {
  const cv = document.getElementById('sky');
  const gl = cv.getContext('webgl', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  let U = null, scale = 1;
  const frag = `
precision highp float;
uniform vec2 R,C; uniform float T,X,Y,N0,N1,W,B,S,H;
float h1(float n){return fract(sin(n*12.9898)*43758.547);}
float h2(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.547);}
float n1(float x){float i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(h1(i),h1(i+1.),f);}
float n2(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<4;i++){s+=a*n2(p);p=p*2.03+7.1;a*=.5;}return s;}
float hill(float x,float k){return n1(x/430.+k)*1.+n1(x/140.+k*3.)*.28;}
float trees(float x,float w,float k,float tall){
  float r=0.;
  for(int j=-1;j<=1;j++){float c=floor(x/w)+float(j);float q=h1(c+k*17.);if(q<.4)continue;
    float cx=(c+.5+(h1(c+k*5.)-.5)*.8)*w,th=tall*(.6+.6*h1(c+k*9.)),pop=step(.8,q);float hw=mix(tall*(.55+.35*h1(c+k*3.)),tall*.2,pop);th*=mix(.85,2.1,pop);
    float u=(x-cx)/hw,e=1.-u*u;if(e>0.)r=max(r,th*pow(e,mix(.55,.85,pop))*(.84+.16*abs(sin(u*mix(5.5,2.,pop)+q*40.)))+tall*.06*n1(x/tall*9.));}
  return r;}
void main(){
  vec2 f=gl_FragCoord.xy; vec2 q=(f-vec2(0.,H))/S;
  float d=distance(f,C)/S; float n=mix(N0,N1,smoothstep(W+14.,W-14.,d));
  float rim=smoothstep(60.,0.,abs(d-W))*step(1.,W)*step(W,3900.);
  float up=clamp(q.y/620.,0.,1.);
  vec3 day=mix(vec3(1.,.90,.68),vec3(.99,.62,.42),smoothstep(0.,.42,up)); day=mix(day,vec3(.80,.24,.22),smoothstep(.34,1.,up));
  vec3 nig=mix(vec3(.42,.76,.70),vec3(.07,.40,.45),smoothstep(0.,.36,up)); nig=mix(nig,vec3(.012,.11,.16),smoothstep(.28,1.,up));
  vec2 sp=vec2(R.x/S*.70-X*.004,205.); sp.x=max(sp.x,R.x/S*.5); float sd=length(q-sp), sr=104.+B*3.;
  // day
  if(n<.999){
    float cl=fbm(vec2(q.x*.0021+X*.00006+T*.006,q.y*.0085)); float band=smoothstep(.50,.72,cl)*smoothstep(.02,.2,up);
    day+=vec3(.95,.55,.25)*.42*exp(-max(sd-sr,0.)/120.);
    vec3 sun=mix(vec3(1.,.97,.84),vec3(1.,.84,.5),smoothstep(0.,1.,sd/sr)); sun-=.05*step(.5,fract(sd/26.));
    day=mix(day,sun,smoothstep(1.5,-1.5,sd-sr));
    day=mix(day,mix(vec3(1.,.80,.62),vec3(1.,.95,.84),smoothstep(.5,.8,fbm(vec2(q.x*.0021+X*.00006+T*.006,(q.y+16.)*.0085)))),band*.8);
  }
  // night
  if(n>.001){
    vec2 g=(q+vec2(X*.012,0.))/34.; vec2 id=floor(g); float s=h2(id); vec2 o=vec2(h1(s*91.),h1(s*57.))*.7+.15;
    nig+=vec3(.85,1.,.95)*smoothstep(.09*s,.0,length(fract(g)-o))*step(.80,s)*(.55+.45*sin(T*2.+s*90.))*smoothstep(.12,.5,up);
    float cu=fbm(vec2(q.x*.0032+X*.0001+T*.03,T*.04)); float y0=.36+.34*cu; float a=smoothstep(y0,y0+.015,up)*exp(-(up-y0)*5.5);
    a*=.45+.55*n1(q.x*.045+X*.002+cu*22.); nig+=mix(vec3(.35,.95,.66),vec3(.72,.42,.72),clamp((up-y0)*3.2,0.,1.))*a*.62;
    nig+=vec3(.45,.85,.76)*.34*exp(-max(sd-sr,0.)/95.);
    vec2 m=(q-sp)/sr; float cr=smoothstep(.45,.62,fbm(m*2.1+4.)); vec3 moon=mix(vec3(.95,1.,.95),vec3(.72,.88,.86),cr*.8); moon*=1.-.22*smoothstep(.1,1.2,length(m-vec2(-.35,.3)));
    nig=mix(nig,moon,smoothstep(1.5,-1.5,sd-sr));
  }
  vec3 col=mix(day,nig,n);
  float px=1.2/S;
  for(int i=0;i<4;i++){
    float k=float(i); float par=.025+.045*k+.03*k*k; float x=q.x+X*par+k*2000.;
    float top=(i==0?118.:i==1?64.:i==2?2.:-104.)-Y*par*.8; float am=i==0?118.:i==1?86.:i==2?80.:74.;
    float y0=top+am*(hill(x,k*3.7+1.)-.5),y=y0; if(i>0){float w=i==1?26.:i==2?58.:150.;y+=trees(x,w,k,i==1?13.:i==2?30.:74.)*smoothstep(.36,.6,n1(x/(w*7.)+k*9.));}
    vec3 a=i==0?vec3(.95,.62,.48):i==1?vec3(.80,.40,.36):i==2?vec3(.56,.22,.27):vec3(.30,.09,.17);
    vec3 b=i==0?vec3(.20,.53,.54):i==1?vec3(.09,.38,.42):i==2?vec3(.035,.24,.29):vec3(.01,.115,.155);
    vec3 c=mix(a,b,n); vec3 mist=mix(vec3(1.,.80,.60),vec3(.36,.70,.66),n);
    c=mix(c,mist,(1.-k*.27)*.5*smoothstep(0.,190.,y0-q.y)); c+=.045*smoothstep(22.,0.,y-q.y)*(1.-n*.4);
    col=mix(col,c,smoothstep(px,-px,q.y-y));
  }
  col+=rim*mix(vec3(.42,.32,.14),vec3(.22,.42,.36),N1);
  col+=(h2(f)-.5)/160.;
  gl_FragColor=vec4(col,1.);
}`;
  if (gl) {
    const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); return o; };
    const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, 'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}')); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, frag)); gl.linkProgram(p);
    if (gl.getProgramParameter(p, gl.LINK_STATUS)) {
      gl.useProgram(p); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.bindAttribLocation(p, 0, 'a'); const a = gl.getAttribLocation(p, 'a'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
      U = {}; for (const n of ['R', 'C', 'T', 'X', 'Y', 'N0', 'N1', 'W', 'B', 'S', 'H']) U[n] = gl.getUniformLocation(p, n);
    }
  }
  return {
    ok: !!U,
    size(w, h, k) { scale = k; cv.width = Math.round(w * k); cv.height = Math.round(h * k); if (gl) gl.viewport(0, 0, cv.width, cv.height); },
    // cx, cy: the hare on screen; hz: the horizon, from the top; all in CSS pixels
    draw(o) {
      if (!U) return; const k = scale;
      gl.uniform2f(U.R, cv.width, cv.height); gl.uniform2f(U.C, o.cx * k, cv.height - o.cy * k); gl.uniform1f(U.T, o.t % 1000); gl.uniform1f(U.X, o.x); gl.uniform1f(U.Y, o.y);
      gl.uniform1f(U.N0, o.n0); gl.uniform1f(U.N1, o.n1); gl.uniform1f(U.W, o.w); gl.uniform1f(U.B, o.beat); gl.uniform1f(U.S, o.s * k); gl.uniform1f(U.H, cv.height - o.hz * k);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  };
})();
