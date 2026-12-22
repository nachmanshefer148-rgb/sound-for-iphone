/* splits a stereo 44.1 kHz recording into the singing voice and everything else.
   Model: Deezer Spleeter 2stems (MIT), run on the device with ONNX Runtime Web 1.18 (MIT).
   The single-thread build is used on purpose: it needs no shared WebAssembly memory,
   which iPhone Safari often refuses with "Out of memory". */
import * as ort from './ort-core.mjs';
const N=4096,HOP=1024,T=512,F=1024,PAD=64,STEP=T-2*PAD;
const SIMD=(()=>{try{return WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]));}catch(_){return false;}})();
const WASM=SIMD?{name:'ort-wasm-simd.wasm',size:10595041}:{name:'ort-wasm.wasm',size:9758086};
let session=null;
async function get(url,from,to){
  let r;try{r=await fetch(url);}catch(_){throw new Error('NET');}
  if(!r.ok)throw new Error('NET '+r.status);
  const total=+r.headers.get('content-length')||from.size;
  if(!r.body||!r.body.getReader){const b=new Uint8Array(await r.arrayBuffer());postMessage({t:'load',p:to});return b;}
  const rd=r.body.getReader(),parts=[];let n=0;
  for(;;){const {done,value}=await rd.read();if(done)break;parts.push(value);n+=value.length;postMessage({t:'load',p:from.at+(to-from.at)*Math.min(1,n/total)});}
  const out=new Uint8Array(n);let o=0;for(const p of parts){out.set(p,o);o+=p.length;}return out;
}
const rev=new Uint16Array(N),cs=new Float64Array(N/2),sn=new Float64Array(N/2),win=new Float64Array(N);
for(let i=0,b=Math.log2(N);i<N;i++){let r=0;for(let k=0;k<b;k++)if(i>>k&1)r|=1<<(b-1-k);rev[i]=r;win[i]=0.5-0.5*Math.cos(2*Math.PI*i/N);}
for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=-Math.sin(2*Math.PI*i/N);}
function fft(re,im){
  for(let i=0;i<N;i++){const j=rev[i];if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t;}}
  for(let h=1;h<N;h<<=1){const s=N/(h<<1);for(let i=0;i<N;i+=h<<1)for(let j=0,k=0;j<h;j++,k+=s){const a=i+j,b=a+h,x=re[b]*cs[k]-im[b]*sn[k],y=re[b]*sn[k]+im[b]*cs[k];re[b]=re[a]-x;im[b]=im[a]-y;re[a]+=x;im[a]+=y;}}
}
async function run(L,R){
  const len=L.length,frames=Math.ceil(len/HOP)+3,oL=new Float32Array(len),oR=new Float32Array(len);
  const re=new Float64Array(N),im=new Float64Array(N),mL=new Float64Array(N/2+1),mR=new Float64Array(N/2+1);
  const load=f=>{const s=f*HOP-(N-HOP);for(let i=0;i<N;i++){const k=s+i,ok=k>=0&&k<len;re[i]=ok?L[k]*win[i]:0;im[i]=ok?R[k]*win[i]:0;}fft(re,im);};
  const x=new Float32Array(2*T*F);
  for(let f0=0;f0<frames;f0+=STEP){
    x.fill(0);
    for(let t=0;t<T;t++){const f=f0-PAD+t;if(f<0||f>=frames)continue;load(f);
      for(let k=0;k<F;k++){const j=(N-k)&(N-1),a=re[k]+re[j],b=im[k]-im[j],c=im[k]+im[j],d=re[j]-re[k];x[t*F+k]=0.5*Math.sqrt(a*a+b*b);x[(T+t)*F+k]=0.5*Math.sqrt(c*c+d*d);}}
    const res=await session.run({x:new ort.Tensor('float32',x,[1,2,T,F])}),m=res.mask.data;
    for(let t=PAD;t<PAD+STEP;t++){
      const f=f0-PAD+t;if(f>=frames)break;load(f);
      let aL=0,aR=0;for(let k=0;k<F;k++){mL[k]=m[t*F+k];mR[k]=m[(T+t)*F+k];if(k>=F-200){aL+=mL[k];aR+=mR[k];}}
      for(let k=F;k<=N/2;k++){mL[k]=aL/200;mR[k]=aR/200;}
      for(let k=0;k<=N/2;k++){
        const j=(N-k)&(N-1),lr=0.5*(re[k]+re[j])*mL[k],li=0.5*(im[k]-im[j])*mL[k],rr=0.5*(im[k]+im[j])*mR[k],ri=0.5*(re[j]-re[k])*mR[k];
        re[k]=lr-ri;im[k]=li+rr;if(j!==k){re[j]=lr+ri;im[j]=rr-li;}
      }
      for(let i=0;i<N;i++)im[i]=-im[i];fft(re,im);
      const s=f*HOP-(N-HOP),g=1/(N*1.5);for(let i=0;i<N;i++){const k=s+i;if(k>=0&&k<len){oL[k]+=re[i]*win[i]*g;oR[k]-=im[i]*win[i]*g;}}
    }
    postMessage({t:'run',p:Math.min(1,(f0+STEP)/frames)});
  }
  return [oL,oR];
}
/* plain Hebrew for the user, with the browser's own words kept for troubleshooting */
function explain(err){
  const raw=String((err&&err.message)||err||'');
  if(/^NET/.test(raw))return 'הורדת מנוע ההפרדה נכשלה. בדקו שיש אינטרנט ונסו שוב.'+(raw.length>3?' ('+raw.slice(4)+')':'');
  if(/memory|allocation|RangeError/i.test(raw))return 'לא היה מספיק זיכרון בטלפון להפרדה. סגרו אפליקציות אחרות ונסו שוב, או נסו קטע קצר יותר. ('+raw+')';
  return 'ההפרדה נכשלה: '+raw;
}
/* ---------- high-quality mode: MDX-Net vocal model "Kim Vocal 2" (from the open UVR model collection). It works on the full
   complex spectrum up to 22 kHz, where the fast model sees magnitudes up to 11 kHz, and is far cleaner, but about thirty times heavier. ---------- */
const QN=7680,QH=1024,QF=3072,QT=256,QCH=QH*(QT-1),QTR=QN/2,QGEN=QCH-2*QTR,QM=16384;
let hq=null,blu=null;
function fftN(re,im,n,inv){
  for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t;}}
  for(let len=2;len<=n;len<<=1){const ang=2*Math.PI/len*(inv?1:-1),wr=Math.cos(ang),wi=Math.sin(ang),h=len>>1;
    for(let i=0;i<n;i+=len){let cr=1,ci=0;for(let j=0;j<h;j++){const a=i+j,b=a+h,br=re[b]*cr-im[b]*ci,bi=re[b]*ci+im[b]*cr;re[b]=re[a]-br;im[b]=im[a]-bi;re[a]+=br;im[a]+=bi;const t=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=t;}}}
  if(inv)for(let i=0;i<n;i++){re[i]/=n;im[i]/=n;}
}
/* a 7680-point transform is not a power of two, so it is done as a chirp convolution (Bluestein) on 16384 points */
function bluInit(){
  const cr=new Float64Array(QN),ci=new Float64Array(QN),br=new Float64Array(QM),bi=new Float64Array(QM);
  for(let n=0;n<QN;n++){const a=Math.PI*((n*n)%(2*QN))/QN;cr[n]=Math.cos(a);ci[n]=-Math.sin(a);}
  for(let n=0;n<QN;n++){br[n]=cr[n];bi[n]=-ci[n];if(n){br[QM-n]=cr[n];bi[QM-n]=-ci[n];}}
  fftN(br,bi,QM,false);
  blu={cr,ci,br,bi,ar:new Float64Array(QM),ai:new Float64Array(QM),win:Float64Array.from({length:QN},(_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/QN))};
}
/* in place: (xr,xi) of length 7680 -> its DFT (inv: unscaled inverse) */
function dft(xr,xi,inv){
  const {cr,ci,br,bi,ar,ai}=blu;if(inv)for(let n=0;n<QN;n++)xi[n]=-xi[n];
  ar.fill(0);ai.fill(0);for(let n=0;n<QN;n++){ar[n]=xr[n]*cr[n]-xi[n]*ci[n];ai[n]=xr[n]*ci[n]+xi[n]*cr[n];}
  fftN(ar,ai,QM,false);for(let k=0;k<QM;k++){const r=ar[k]*br[k]-ai[k]*bi[k];ai[k]=ar[k]*bi[k]+ai[k]*br[k];ar[k]=r;}
  fftN(ar,ai,QM,true);for(let k=0;k<QN;k++){xr[k]=ar[k]*cr[k]-ai[k]*ci[k];xi[k]=ar[k]*ci[k]+ai[k]*cr[k];}
  if(inv)for(let n=0;n<QN;n++)xi[n]=-xi[n];
}
async function runHQ(L,R){
  const len=L.length,pad=QGEN-len%QGEN,total=len+pad,oL=new Float32Array(len),oR=new Float32Array(len),win=blu.win;
  const xr=new Float64Array(QN),xi=new Float64Array(QN),sp=new Float32Array(4*QF*QT),PL=QCH+QN,cl=new Float32Array(PL),cr2=new Float32Array(PL),ol=new Float64Array(PL),or=new Float64Array(PL),env=new Float64Array(PL);
  for(let m=0;m<QT;m++)for(let i=0;i<QN;i++)env[m*QH+i]+=win[i]*win[i];
  const chunks=total/QGEN;let ci=0;
  for(let st=0;st<total;st+=QGEN,ci++){
    /* the chunk, with the reflect padding the model was trained with */
    const at=k=>{const g=st-QTR+k;return g>=0&&g<len?g:-1;};
    for(let i=0;i<PL;i++){let k=i-QN/2;if(k<0)k=-k;else if(k>=QCH)k=2*(QCH-1)-k;const g=at(k);cl[i]=g<0?0:L[g];cr2[i]=g<0?0:R[g];}
    for(let m=0;m<QT;m++){
      const o=m*QH;for(let i=0;i<QN;i++){xr[i]=cl[o+i]*win[i];xi[i]=cr2[o+i]*win[i];}
      dft(xr,xi,false);
      for(let k=0;k<QF;k++){const j=k?QN-k:0,ar=xr[k],ai=xi[k],br=xr[j],bi=xi[j],q=k*QT+m;
        sp[q]=0.5*(ar+br);sp[QF*QT+q]=0.5*(ai-bi);sp[2*QF*QT+q]=0.5*(ai+bi);sp[3*QF*QT+q]=0.5*(br-ar);}
    }
    postMessage({t:'run',p:(ci+0.1)/chunks});
    const res=await hq.run({input:new ort.Tensor('float32',sp,[1,4,QF,QT])}),y=res.output.data;
    ol.fill(0);or.fill(0);
    for(let m=0;m<QT;m++){
      xr.fill(0);xi.fill(0);
      for(let k=0;k<QF;k++){const q=k*QT+m,lr=y[q],li=y[QF*QT+q],rr=y[2*QF*QT+q],ri=y[3*QF*QT+q],j=k?QN-k:0;
        xr[k]=lr-ri;xi[k]=li+rr;if(j!==k){xr[j]=lr+ri;xi[j]=rr-li;}}
      dft(xr,xi,true);const o=m*QH;for(let i=0;i<QN;i++){ol[o+i]+=xr[i]/QN*win[i];or[o+i]+=xi[i]/QN*win[i];}
    }
    for(let k=QTR;k<QTR+QGEN;k++){const g=st-QTR+k;if(g>=0&&g<len){const i=k+QN/2;oL[g]=ol[i]/env[i]*1.009;oR[g]=or[i]/env[i]*1.009;}}
    postMessage({t:'run',p:(ci+1)/chunks});
  }
  return [oL,oR];
}
let ortReady=false;
async function initOrt(share){
  if(ortReady)return;
  const wasm=await get('./'+WASM.name,{at:0,size:WASM.size},share);
  const url=URL.createObjectURL(new Blob([wasm],{type:'application/wasm'}));
  ort.env.wasm.numThreads=1;ort.env.wasm.simd=SIMD;ort.env.wasm.proxy=false;
  ort.env.wasm.wasmPaths={'ort-wasm-simd.wasm':url,'ort-wasm.wasm':url};ortReady=true;
}
onmessage=async e=>{
  try{
    let out;
    if(e.data.hq){
      if(!hq){
        if(session){try{await session.release();}catch(_){}session=null;}
        await initOrt(0.12);const P=[22253072,22253072,22253070],parts=[];let done=0;const tot=66759214;
        for(let i=0;i<3;i++){parts.push(await get('./mdx.'+i+'.bin',{at:0.12+0.88*done/tot,size:P[i]},0.12+0.88*(done+P[i])/tot));done+=P[i];}
        const all=new Uint8Array(parts.reduce((a,p)=>a+p.length,0));let o=0;for(const p of parts){all.set(p,o);o+=p.length;}parts.length=0;
        postMessage({t:'prep'});
        hq=await ort.InferenceSession.create(all,{executionProviders:['wasm'],graphOptimizationLevel:'all'});bluInit();
      }
      out=await runHQ(e.data.L,e.data.R);
    }else{
      if(!session){
        if(hq){try{await hq.release();}catch(_){}hq=null;}
        await initOrt(0.4);
        const model=await get('./vocals.bin',{at:0.4,size:19687050},1);
        session=await ort.InferenceSession.create(model,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
      }
      out=await run(e.data.L,e.data.R);
    }
    postMessage({t:'done',L:out[0],R:out[1]},[out[0].buffer,out[1].buffer]);
  }catch(err){postMessage({t:'err',m:explain(err)});}
};
