/* offline support: the app shell is saved on first open; the separation engine (about 30MB) is saved the first time it is used */
const V='kv-c949ce3d';
const SHELL=['./','./index.html','./manifest.webmanifest','./icon.png','./icon-180.png','./he.woff2','./la.woff2','./sep-worker.js','./ort-core.mjs'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(V).then(c=>Promise.all(SHELL.map(u=>c.add(u).catch(()=>null)))).then(()=>self.skipWaiting()));});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x!==V&&x!=='kv-engine').map(x=>caches.delete(x)))).then(()=>self.clients.claim()));});
self.addEventListener('fetch',e=>{
  const r=e.request,u=new URL(r.url);if(r.method!=='GET'||u.origin!==location.origin)return;
  const big=/\.(wasm|bin)$/.test(u.pathname);
  if(r.mode==='navigate'){e.respondWith(fetch(r).then(x=>{if(x.ok){const y=x.clone();caches.open(V).then(c=>c.put('./index.html',y));}return x;}).catch(()=>caches.match('./index.html',{cacheName:V})));return;}
  e.respondWith(caches.match(r,{ignoreSearch:true}).then(h=>h||fetch(r).then(x=>{if(x.ok&&x.status===200){const y=x.clone();caches.open(big?'kv-engine':V).then(c=>c.put(r,y)).catch(()=>{});}return x;})));
});
