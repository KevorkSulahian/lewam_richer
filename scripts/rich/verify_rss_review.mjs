// QA uses an isolated copy and annotation file; never generate real human labels.
import {writeFile} from 'node:fs/promises';
const output=process.argv[2],url=process.argv[3],debugPort=process.argv[4]||'9235';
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
const ready="['leftVideo','rightVideo'].every(k=>document.getElementById(k)?.readyState>=2)";
await until("document.getElementById('position')?.textContent==='Pair 1 of 40'&&"+ready);
const manifest=await evaluate("fetch('/review.json').then(r=>r.json())");
if(manifest.count!==40||JSON.stringify(manifest).includes('reset_video'))throw Error('Blinding/count mismatch');
const checks=[];
for(let i=0;i<40;i++){
 if(i){await evaluate("document.getElementById('next').click()");await until(ready)}
 const row=await evaluate("({position:document.getElementById('position').textContent,sources:['left','right'].map(s=>({src:document.getElementById(s+'Video').getAttribute('src'),width:document.getElementById(s+'Video').videoWidth})),scroll:document.documentElement.scrollWidth})");
 if(row.position!==`Pair ${i+1} of 40`||row.sources.some((s,j)=>s.src!==manifest.cases[i].clips[j?'right':'left']||s.width!==224)||row.scroll>1280)throw Error('Source/layout binding failed');
 checks.push(row);
}
await evaluate("document.getElementById('play').click()");
await until(`['leftVideo','rightVideo'].every(k=>document.getElementById(k).currentTime>=${manifest.cases[39].takeover_seconds-.6}&&!document.getElementById(k).paused)`);
const playback=await evaluate("['leftVideo','rightVideo'].map(k=>document.getElementById(k).currentTime)");
if(playback.some(t=>t<manifest.cases[39].takeover_seconds-.6))throw Error('Video did not advance');
await evaluate("document.getElementById('left').value='preserved';document.getElementById('right').value='ambiguous';document.getElementById('save').click()");
await until("document.getElementById('status').textContent==='Judgment saved.'");
const saved=await evaluate("fetch('/annotations').then(r=>r.json())");
if(saved.length!==1||saved[0].case_id!==manifest.cases[39].case_id)throw Error('QA annotation not persisted');
const invalid=await evaluate("fetch('/annotations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({case_id:'unknown',left:'preserved',right:'ambiguous',note:'',manifest_sha256:'wrong'})}).then(r=>r.status)");
if(invalid!==400)throw Error('Invalid annotation was accepted');
await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true}).then(r=>writeFile(output+'/review_desktop.png',Buffer.from(r.data,'base64')));
await call('Emulation.setDeviceMetricsOverride',{width:390,height:1100,deviceScaleFactor:1,mobile:true});await delay(150);
const mobile=await evaluate("({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,stacked:document.getElementById('rightVideo').getBoundingClientRect().top>document.getElementById('leftVideo').getBoundingClientRect().bottom})");
if(mobile.width!==390||mobile.scrollWidth!==390||!mobile.stacked)throw Error('Mobile layout failed');
await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true}).then(r=>writeFile(output+'/review_mobile.png',Buffer.from(r.data,'base64')));
if(errors.length)throw Error('Uncaught browser exceptions');
await writeFile(output+'/browser_validation.json',JSON.stringify({status:'passed',checked_at:new Date().toISOString(),qa_copy_only:true,
 real_human_annotations_created:0,manifest_sha256:manifest.manifest_sha256,checks,playback,mobile,invalid_annotation_status:invalid},null,2)+'\n');
await call('Page.close');ws.close();
