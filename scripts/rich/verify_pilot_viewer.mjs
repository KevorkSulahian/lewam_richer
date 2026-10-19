// Exercise the actual HTML/video artifact through Chrome's DevTools protocol.
// Start Chrome with --remote-debugging-port=9224 and serve the viewer on 4174.
import {writeFile,mkdir} from 'node:fs/promises';
const output=process.argv[2]||'/home/hero/lewam_richer/artifacts/q_pilot_inference';
const url=process.argv[3]||'http://127.0.0.1:4174/';
await mkdir(output,{recursive:true});
const target=await (await fetch('http://127.0.0.1:9224/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);
let id=0;const pending=new Map(),errors=[];
ws.onmessage=event=>{const data=JSON.parse(event.data);if(data.id){const p=pending.get(data.id);if(p){pending.delete(data.id);data.error?p.reject(Error(JSON.stringify(data.error))):p.resolve(data.result)}}else if(data.method==='Runtime.exceptionThrown')errors.push(data.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const next=++id;pending.set(next,{resolve,reject});ws.send(JSON.stringify({id:next,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const until=async expression=>{for(let i=0;i<60;i++){if(await evaluate(expression))return;await delay(300)}throw Error('Timed out: '+expression)};
await call('Page.enable');await call('Runtime.enable');
await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});
await call('Page.navigate',{url});
await until("document.getElementById('episode')?.options.length===20 && document.getElementById('video0').readyState>=2 && document.getElementById('video1').readyState>=2");
const initial=await evaluate("({a:document.getElementById('rate0').textContent,b:document.getElementById('rate1').textContent,rows:document.querySelectorAll('#rows tr').length,videoWidths:[document.getElementById('video0').videoWidth,document.getElementById('video1').videoWidth]})");
if(initial.rows!==20||initial.videoWidths.some(x=>x!==224))throw Error('Wrong outcome rows or decoded video widths');
await evaluate("document.getElementById('play').click()");await delay(1400);
const playback=await evaluate("({a:document.getElementById('video0').currentTime,b:document.getElementById('video1').currentTime,error:document.getElementById('error').textContent})");
if(playback.a<=.1||playback.b<=.1||Math.abs(playback.a-playback.b)>.5||playback.error)throw Error('Paired playback failed: '+JSON.stringify(playback));
await evaluate("document.getElementById('pause').click()");
const filters=[];
for(const group of ['Both succeed','A only','B-oracle only','Both fail','All episodes']){
 const result=await evaluate(`(()=>{const f=document.getElementById('filter');f.value=${JSON.stringify(group)};f.dispatchEvent(new Event('change'));return {group:f.value,count:document.getElementById('episode').options.length,expected:PILOT_DATA.rows.filter(r=>f.value==='All episodes'||r.group===f.value).length,empty:!document.getElementById('empty').hidden}})()`);
 if(result.count!==result.expected||result.empty!==(result.expected===0))throw Error('Filter mismatch');filters.push(result);
}
await until("document.getElementById('video0').readyState>=2 && document.getElementById('video1').readyState>=2");
await evaluate("document.getElementById('seek').value=10;document.getElementById('seek').dispatchEvent(new Event('input'))");await delay(500);
const seek=await evaluate("[document.getElementById('video0').currentTime,document.getElementById('video1').currentTime]");
if(seek.some(x=>Math.abs(x-10)>.15))throw Error('Paired seek failed');
await evaluate("document.getElementById('speed').value=4;document.getElementById('speed').dispatchEvent(new Event('change'))");
if(!(await evaluate("[document.getElementById('video0'),document.getElementById('video1')].every(v=>v.playbackRate===4)")))throw Error('Speed selection failed');
await evaluate("document.getElementById('reset').click()");await delay(300);
let shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
await writeFile(output+'/viewer_desktop.png',Buffer.from(shot.data,'base64'));
await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await delay(500);
const mobile=await evaluate("({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,stacked:document.getElementById('video1').getBoundingClientRect().top>=document.getElementById('video0').getBoundingClientRect().bottom})");
if(mobile.scrollWidth>mobile.width||!mobile.stacked)throw Error('Mobile overflow or incorrect video stacking');
shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
await writeFile(output+'/viewer_mobile.png',Buffer.from(shot.data,'base64'));
if(errors.length)throw Error('Browser exceptions '+JSON.stringify(errors));
const result={status:'passed',browser:(await call('Browser.getVersion')).product,url,initial,playback,filters,seek,mobile,uncaught_exceptions:errors.length,checked_at:new Date().toISOString()};
await writeFile(output+'/browser_validation.json',JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result,null,2));ws.close();
