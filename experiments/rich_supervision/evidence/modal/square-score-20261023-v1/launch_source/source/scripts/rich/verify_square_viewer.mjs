// Actual browser playback/source/layout checks in dedicated Chrome on port 9231.
import {writeFile} from 'node:fs/promises';
const output=process.argv[2],url=process.argv[3];if(!output||!url)throw Error('Pass viewer directory and URL');
const target=await(await fetch('http://127.0.0.1:9231/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);if(p){pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result)}}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));const until=async expression=>{for(let i=0;i<80;i++){if(await evaluate(expression))return;await delay(250)}throw Error('Timed out '+expression)};
let methodCount,episodeCount;const ready="[0,1].every(i=>document.getElementById('video'+i).readyState>=2)";
await call('Page.enable');await call('Runtime.enable');await call('Network.enable');await call('Network.setCacheDisabled',{cacheDisabled:true});await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url});
await until("document.getElementById('episode')?.options.length>0&&"+ready);
const binding=await evaluate("(async()=>{const d=await fetch('data.json').then(r=>r.json());const c=v=>Array.isArray(v)?v.map(c):v&&typeof v==='object'?Object.fromEntries(Object.keys(v).sort().map(k=>[k,c(v[k])])):v;return {sourceMatches:JSON.stringify(c(d))===JSON.stringify(c(RECOVERY_DATA)),findingMatches:document.getElementById('finding').textContent===d.finding,scores:[...document.querySelectorAll('#scores tr')].map(r=>r.children[1].textContent),expected:d.methods.map(m=>`${m.successes}/${d.rows.length}`)}})()");
if(!binding.sourceMatches||!binding.findingMatches||JSON.stringify(binding.scores)!==JSON.stringify(binding.expected))throw Error('Source/score mismatch');
methodCount=await evaluate('RECOVERY_DATA.methods.length');episodeCount=await evaluate('RECOVERY_DATA.rows.length');
const methods=[];for(let i=0;i<methodCount;i++){
 await evaluate(`document.getElementById('right').value=${i};document.getElementById('right').dispatchEvent(new Event('change'))`);await until(ready);
 methods.push(await evaluate("({label:document.getElementById('name1').textContent,width:document.getElementById('video1').videoWidth,source:document.getElementById('video1').getAttribute('src'),expected:RECOVERY_DATA.rows[Number(document.getElementById('episode').value)].attempts[Number(document.getElementById('right').value)].video})"));
 if(methods.at(-1).width!==224||methods.at(-1).source!==methods.at(-1).expected)throw Error('Method video binding failed');
}
const episodes=[];for(let i=0;i<episodeCount;i++){
 await evaluate(`document.getElementById('episode').value=${i};document.getElementById('episode').dispatchEvent(new Event('change'))`);await until(ready);
 episodes.push(await evaluate("document.getElementById('detail').textContent"));
}
await evaluate("document.getElementById('episode').value=0;document.getElementById('episode').dispatchEvent(new Event('change'))");await until(ready);
await evaluate("document.getElementById('play').click()");await delay(850);
const playback=await evaluate("[0,1].map(i=>document.getElementById('video'+i).currentTime)");if(playback.some(t=>t<.3))throw Error('Playback did not advance');
await evaluate("document.getElementById('pause').click();const s=document.getElementById('seek');s.value=Math.min(2,...[0,1].map(i=>document.getElementById('video'+i).duration/2));s.dispatchEvent(new Event('input'))");await delay(300);
const seeking=await evaluate("[0,1].map(i=>document.getElementById('video'+i).currentTime)");const expectedSeek=await evaluate("Math.min(2,...[0,1].map(i=>document.getElementById('video'+i).duration/2))");if(seeking.some(t=>Math.abs(t-expectedSeek)>.15))throw Error('Seeking failed');
await evaluate("document.getElementById('speed').value=2;document.getElementById('speed').dispatchEvent(new Event('change'))");
const rates=await evaluate("[0,1].map(i=>document.getElementById('video'+i).playbackRate)");if(rates.some(r=>r!==2))throw Error('Playback speed failed');
const range=await evaluate("fetch(document.getElementById('video0').currentSrc,{headers:{Range:'bytes=100-199'}}).then(async r=>({status:r.status,bytes:(await r.arrayBuffer()).byteLength}))");if(range.status!==206||range.bytes!==100)throw Error('Video byte range failed');
async function capture(name,width,mobile){
 await call('Emulation.setDeviceMetricsOverride',{width,height:1000,deviceScaleFactor:1,mobile});await delay(200);
 const height=Math.ceil(await evaluate('document.body.getBoundingClientRect().bottom+scrollY+32'));await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile});
 await evaluate("Promise.all([0,1].map(i=>new Promise((resolve,reject)=>{const v=document.getElementById('video'+i),t=setTimeout(()=>reject(Error('No painted frame')),5000);v.requestVideoFrameCallback(()=>{clearTimeout(t);resolve()});v.currentTime=v.currentTime<.15?.2:0})))");await delay(200);
 const decoded=await evaluate("[0,1].map(i=>{const c=document.createElement('canvas');c.width=c.height=32;const ctx=c.getContext('2d');ctx.drawImage(document.getElementById('video'+i),0,0,32,32);const p=ctx.getImageData(0,0,32,32).data;let sum=0,lo=255,hi=0;for(let j=0;j<p.length;j++)if(j%4!==3){sum+=p[j];lo=Math.min(lo,p[j]);hi=Math.max(hi,p[j])}return {mean:sum/3072,range:hi-lo}})");
 if(decoded.some(x=>x.mean<10||x.range<10))throw Error('Black/empty frame');const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});await writeFile(output+'/'+name,Buffer.from(shot.data,'base64'));return decoded;
}
const desktop=await capture('viewer_desktop.png',1280,false);
await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await delay(200);
const mobile=await evaluate("({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,stacked:document.getElementById('video1').getBoundingClientRect().top>=document.getElementById('video0').getBoundingClientRect().bottom})");if(mobile.width!==390||mobile.scrollWidth>mobile.width||!mobile.stacked)throw Error('Mobile overflow/layout failed');
const mobileFrames=await capture('viewer_mobile.png',390,true);
if(errors.length||await evaluate("document.getElementById('error').textContent"))throw Error('Browser exception');
const receipt={status:'passed',checked_at:new Date().toISOString(),url,binding,methods,episodes,playback,seeking,rates,range,desktop,mobile,mobileFrames,uncaught_exceptions:errors.length};await writeFile(output+'/browser_validation.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify({status:'passed',methods:methods.length,episodes:episodes.length,mobile}));ws.close();
