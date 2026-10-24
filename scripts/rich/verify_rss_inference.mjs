// Validate recorded native policy clips. No synthetic outcomes or annotations.
import {writeFile} from 'node:fs/promises';
const output=process.argv[2],url=process.argv[3],debugPort=process.argv[4]||'9236';
const target=await(await fetch(`http://127.0.0.1:${debugPort}/json/new?about:blank`,{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);
let id=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const until=async expression=>{for(let i=0;i<100;i++){if(await evaluate(expression))return;await delay(100)}throw Error('Timed out '+expression)};
await call('Page.enable');await call('Runtime.enable');
await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1100,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url});
const ready="['lv','rv'].every(k=>document.getElementById(k)?.readyState>=2)";
await until(ready);
const manifest=await evaluate("fetch('viewer.json').then(r=>r.json())");
if(manifest.methods.length!==38||manifest.episodes.length!==50)throw Error('Incomplete locked confirmation matrix');
const checks=[];
for(const method of manifest.methods){
 const key=JSON.stringify(method.key);await evaluate(`document.getElementById('right').value=${key};document.getElementById('right').dispatchEvent(new Event('change'))`);await until(ready);
 const row=await evaluate("({src:document.getElementById('rv').getAttribute('src'),width:document.getElementById('rv').videoWidth,outcome:document.getElementById('rs').textContent})");
 const ep=manifest.episodes[0];
 if(row.src!==`media/${method.key}/${ep}.mp4`||row.width!==224||row.outcome!==(manifest.outcomes[method.key][ep]?'Native success':'Native failure'))throw Error('Method/media/outcome binding mismatch');
 checks.push(row);
}
for(const ep of manifest.episodes){
 await evaluate(`document.getElementById('episode').value=${JSON.stringify(ep)};document.getElementById('episode').dispatchEvent(new Event('change'))`);await until(ready);
 const row=await evaluate("['lv','rv'].map(k=>document.getElementById(k).getAttribute('src'))");
 if(row.some(src=>!src.endsWith('/'+ep+'.mp4')))throw Error('Episode binding mismatch');
}
await evaluate("document.getElementById('play').click()");await until("['lv','rv'].every(k=>document.getElementById(k).currentTime>.1)");
await evaluate("document.getElementById('restart').click()");await until("['lv','rv'].every(k=>document.getElementById(k).currentTime<.2)");
await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true}).then(r=>writeFile(output+'/inference_desktop.png',Buffer.from(r.data,'base64')));
await call('Emulation.setDeviceMetricsOverride',{width:390,height:1100,deviceScaleFactor:1,mobile:true});await delay(200);
const mobile=await evaluate("({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,stacked:document.getElementById('rv').getBoundingClientRect().top>document.getElementById('lv').getBoundingClientRect().bottom})");
if(mobile.width!==390||mobile.scrollWidth!==390||!mobile.stacked)throw Error('Mobile layout mismatch');
await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true}).then(r=>writeFile(output+'/inference_mobile.png',Buffer.from(r.data,'base64')));
if(errors.length||await evaluate("document.getElementById('error').textContent"))throw Error('Browser exceptions');
await writeFile(output+'/inference_validation.json',JSON.stringify({status:'passed',checked_at:new Date().toISOString(),methods:38,episodes:50,real_recordings:true,method_checks:checks,mobile,policy_rollouts_submitted:0},null,2)+'\n');
await call('Page.close');ws.close();
