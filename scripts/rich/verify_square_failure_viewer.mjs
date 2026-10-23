// Real playback, per-case evidence binding and responsive report checks.
import {writeFile} from 'node:fs/promises';
const output=process.argv[2],url=process.argv[3],cdp=process.argv[4]||'http://127.0.0.1:9232';
if(!output||!url)throw Error('Pass output directory and viewer URL');
const target=await(await fetch(cdp+'/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));const until=async expression=>{for(let i=0;i<100;i++){if(await evaluate(expression))return;await delay(200)}throw Error('Timed out '+expression)};
const ready="[0,1].every(i=>document.getElementById('video'+i).readyState>=2)";
await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url});
await until("document.getElementById('review')?.options.length===12&&"+ready);
const binding=await evaluate("(async()=>{const d=await fetch('data.json').then(r=>r.json());const c=v=>Array.isArray(v)?v.map(c):v&&typeof v==='object'?Object.fromEntries(Object.keys(v).sort().map(k=>[k,c(v[k])])):v;return {sourceMatches:JSON.stringify(c(d))===JSON.stringify(c(SQUARE_FAILURE_DATA)),findingMatches:document.getElementById('finding').textContent===d.finding,counts:[d.methods.length,d.rows.length,d.reviewCases.length],scores:[...document.querySelectorAll('#scores tr')].map(r=>r.children[1].textContent),expected:d.methods.map(m=>`${m.successes}/30`)}})()");
if(!binding.sourceMatches||!binding.findingMatches||JSON.stringify(binding.counts)!=='[20,30,12]'||JSON.stringify(binding.scores)!==JSON.stringify(binding.expected))throw Error('Report source/count mismatch');
const reviews=[];for(let i=0;i<12;i++){
 await evaluate(`document.getElementById('review').value=${i};document.getElementById('review').dispatchEvent(new Event('change'))`);await until(ready);
 const result=await evaluate("(()=>{const d=SQUARE_FAILURE_DATA,c=d.reviewCases[Number(document.getElementById('review').value)],row=d.rows[Number(document.getElementById('episode').value)],left=Number(document.getElementById('left').value),right=Number(document.getElementById('right').value);return {episode:row.episode,expectedEpisode:c.episode_id,leftMatches:d.methods[left].key===c.method,rightMatches:d.methods[right].key===c.peer,stages:[0,1].map((j)=>({displayed:document.getElementById('stage'+j).textContent,expected:row.attempts[[left,right][j]].category_label,source:document.getElementById('video'+j).getAttribute('src'),expectedSource:row.attempts[[left,right][j]].video,width:document.getElementById('video'+j).videoWidth}))}})()");
 if(result.episode!==result.expectedEpisode||!result.leftMatches||!result.rightMatches||result.stages.some(x=>x.displayed!==x.expected||x.source!==x.expectedSource||x.width!==224))throw Error('Primary failure binding mismatch');reviews.push(result);
}
for(let i=0;i<20;i++){await evaluate(`document.getElementById('right').value=${i};document.getElementById('right').dispatchEvent(new Event('change'))`);await until(ready)}
await evaluate("document.getElementById('review').value=0;document.getElementById('review').dispatchEvent(new Event('change'))");await until(ready);
await evaluate("document.getElementById('play').click()");await delay(800);
const playback=await evaluate("[0,1].map(i=>document.getElementById('video'+i).currentTime)");if(playback.some(t=>t<.3))throw Error('Playback did not advance');
await evaluate("document.getElementById('pause').click();document.querySelector('#events0 button:not(:disabled)').click()");await delay(250);
const eventSeek=await evaluate("(()=>{const d=SQUARE_FAILURE_DATA,row=d.rows[Number(document.getElementById('episode').value)].attempts[Number(document.getElementById('left').value)],step=row.first_grasp??row.peak_height_step;return {expected:(step+1)/20,actual:[0,1].map(i=>document.getElementById('video'+i).currentTime),durations:[0,1].map(i=>document.getElementById('video'+i).duration)}})()");
if(eventSeek.actual.some((t,i)=>Math.abs(t-Math.min(eventSeek.expected,eventSeek.durations[i]-.01))>.15))throw Error('Event time binding failed');
const charts=await evaluate("[...document.querySelectorAll('img.chart')].map(i=>({src:i.getAttribute('src'),loaded:i.complete&&i.naturalWidth>0}))");if(charts.length!==3||charts.some(x=>!x.loaded))throw Error('Chart load failed');
async function capture(name,width,mobile){
 await call('Emulation.setDeviceMetricsOverride',{width,height:1000,deviceScaleFactor:1,mobile});await delay(200);
 const height=Math.ceil(await evaluate('document.body.getBoundingClientRect().bottom+scrollY+32'));await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile});
 const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});await writeFile(output+'/'+name,Buffer.from(shot.data,'base64'));
}
await capture('failure_viewer_desktop.png',1280,false);
await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await delay(200);
const mobile=await evaluate("({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,stacked:document.getElementById('video1').getBoundingClientRect().top>=document.getElementById('video0').getBoundingClientRect().bottom})");
if(mobile.width!==390||mobile.scrollWidth!==390||!mobile.stacked)throw Error('Mobile layout failed');await capture('failure_viewer_mobile.png',390,true);
if(errors.length||await evaluate("document.getElementById('error').textContent"))throw Error('Browser exception');
const receipt={status:'passed',checked_at:new Date().toISOString(),url,binding,reviews,methods_checked:20,playback,eventSeek,charts,mobile,uncaught_exceptions:errors.length};
await writeFile(output+'/browser_validation.json',JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify({status:'passed',reviews:reviews.length,methods:20,mobile}));ws.close();
