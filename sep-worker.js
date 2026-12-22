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
onmessage=async e=>{
  try{
    if(!session){
      const wasm=await get('./'+WASM.name,{at:0,size:WASM.size},0.4);
      const url=URL.createObjectURL(new Blob([wasm],{type:'application/wasm'}));
      ort.env.wasm.numThreads=1;ort.env.wasm.simd=SIMD;ort.env.wasm.proxy=false;
      ort.env.wasm.wasmPaths={'ort-wasm-simd.wasm':url,'ort-wasm.wasm':url};
      const model=await get('./vocals.bin',{at:0.4,size:19687050},1);
      session=await ort.InferenceSession.create(model,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
    }
    const [l,r]=await run(e.data.L,e.data.R);postMessage({t:'done',L:l,R:r},[l.buffer,r.buffer]);
  }catch(err){postMessage({t:'err',m:explain(err)});}
};
