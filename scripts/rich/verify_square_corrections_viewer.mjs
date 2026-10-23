// Verify real source binding, video decoding, playback and responsive layout.
import {writeFile} from 'node:fs/promises';
const output=process.argv[2],url=process.argv[3];
const target=await(await fetch('http://127.0.0.1:9233/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));const until=async expression=>{for(let i=0;i<100;i++){if(await evaluate(expression))return;await delay(150)}throw Error('Timed out '+expression)};
const ready="['lv','rv'].every(k=>document.getElementById(k).readyState>=2)";
await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url});
await until("document.getElementById('episode')?.options.length===30&&document.getElementById('left').options.length===10&&"+ready);
const binding=await evaluate("(async()=>{const d=await fetch('viewer.json').then(r=>r.json());return {methods:d.methods.map(m=>m.key),episodes:d.episodes,reused:d.methods.filter(m=>m.reused).length}})()");
if(binding.methods.length!==10||binding.episodes.length!==30||binding.reused!==2)throw Error('Source population mismatch');
const checks=[];
for(const episode of binding.episodes){
 await evaluate(`document.getElementById('episode').value=${JSON.stringify(episode)};document.getElementById('episode').dispatchEvent(new Event('change'))`);await until(ready);
 const result=await evaluate("(async()=>{const d=await fetch('viewer.json').then(r=>r.json()),e=document.getElementById('episode').value;return ['left','right'].map((s,i)=>{const k=document.getElementById(s).value,v=document.getElementById(i?'rv':'lv');return {source:v.getAttribute('src'),expected:'media/'+k+'/'+e+'.mp4',decoded:v.videoWidth===224,display:document.getElementById(i?'rs':'ls').textContent,expectedDisplay:d.outcomes[k][e]?'Native success':'Native failure'}})})()");
 if(result.some(r=>r.source!==r.expected||!r.decoded||r.display!==r.expectedDisplay))throw Error('Episode source binding failed');checks.push({episode,result});
}
for(const key of binding.methods){await evaluate(`document.getElementById('right').value=${JSON.stringify(key)};document.getElementById('right').dispatchEvent(new Event('change'))`);await until(ready)}
await evaluate("document.getElementById('play').click()");await delay(800);const playback=await evaluate("['lv','rv'].map(k=>document.getElementById(k).currentTime)");if(playback.some(t=>t<.3))throw Error('Playback did not advance');
await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true}).then(r=>writeFile(output+'/viewer_desktop.png',Buffer.from(r.data,'base64')));
await call('Emulation.setDeviceMetricsOverride',{width:390,height:1100,deviceScaleFactor:1,mobile:true});await delay(200);
const mobile=await evaluate("({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,stacked:document.getElementById('rv').getBoundingClientRect().top>=document.getElementById('lv').getBoundingClientRect().bottom,videoWidth:document.getElementById('lv').getBoundingClientRect().width})");
if(mobile.width!==390||mobile.scrollWidth!==390||!mobile.stacked||mobile.videoWidth<300)throw Error('Mobile playback layout failed');
await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true}).then(r=>writeFile(output+'/viewer_mobile.png',Buffer.from(r.data,'base64')));
if(errors.length)throw Error('Uncaught browser exception');
await writeFile(output+'/browser_validation.json',JSON.stringify({status:'passed',checked_at:new Date().toISOString(),binding,checks,playback,mobile,uncaught_exceptions:errors.length},null,2)+'\n');
await call('Page.close');ws.close();
