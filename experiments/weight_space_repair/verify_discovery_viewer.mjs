// Local CDP verification of evidence binding, video playback and responsive layout.
import {writeFile} from 'node:fs/promises';
const [output,url,cdp='http://127.0.0.1:9237']=process.argv.slice(2);
if(!output||!url)throw Error('Pass artifact directory and local viewer URL');
const target=await(await fetch(cdp+'/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);
await new Promise(resolve=>ws.onopen=resolve);
let next=0;const pending=new Map(),errors=[];
ws.onmessage=event=>{const d=JSON.parse(event.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++next;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const until=async expression=>{for(let i=0;i<35;i++){if(await evaluate(expression))return;await delay(200)}throw Error('Not rendered/ready within 7 seconds: '+expression)};
await call('Page.enable');await call('Runtime.enable');
await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});
await call('Page.navigate',{url});
await until("document.getElementById('player')?.readyState>=2&&document.querySelector('img').naturalWidth>0");
const source=await evaluate("fetch('summary.json').then(r=>r.json())");
const checks=[];
for(let i=0;i<source.episodes;i++){
 await evaluate(`selectCase(${i})`);
 await until("document.getElementById('player').readyState>=2");
 const check=await evaluate(`(()=>{const p=document.getElementById('player'),r=rows.find(r=>r.index===${i});return {index:r.index,width:p.videoWidth,duration:p.duration,expected:(r.steps+1)/20,source:p.getAttribute('src'),caption:document.getElementById('caption').textContent,category:r.category}})()`);
 if(check.width!==224||Math.abs(check.duration-check.expected)>.1||check.source!==`videos/${String(i).padStart(3,'0')}.mp4`||!check.caption.includes(check.category.replaceAll('_',' ')))throw Error('Video evidence binding mismatch');
 checks.push(check);
}
await evaluate("filterCases('false')");
const failures=await evaluate("[...document.querySelectorAll('.case')].filter(b=>getComputedStyle(b).display!=='none').length");
if(failures!==source.failures)throw Error('Failure filter count mismatch');
await evaluate("filterCases('true')");
const successes=await evaluate("[...document.querySelectorAll('.case')].filter(b=>getComputedStyle(b).display!=='none').length");
if(successes!==source.successes)throw Error('Success filter count mismatch');
await evaluate("filterCases('all');selectCase(0);document.getElementById('player').muted=true");
await until("document.getElementById('player').readyState>=2");
await evaluate("document.getElementById('player').play()");await delay(800);
const playback=await evaluate("document.getElementById('player').currentTime");
if(playback<.3)throw Error('Playback did not advance');
await evaluate("document.getElementById('player').pause();document.getElementById('player').currentTime=1");
await until("Math.abs(document.getElementById('player').currentTime-1)<.1&&!document.getElementById('player').seeking");
async function screenshot(name,width,mobile){
 await call('Emulation.setDeviceMetricsOverride',{width,height:1000,deviceScaleFactor:1,mobile});
 await delay(200);
 const overflow=await evaluate('document.documentElement.scrollWidth>innerWidth');
 if(overflow)throw Error('Horizontal overflow');
 const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
 await writeFile(output+'/'+name,Buffer.from(shot.data,'base64'));
}
await screenshot('viewer_desktop.png',1280,false);
await screenshot('viewer_mobile.png',390,true);
await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:'dark'}]});
await screenshot('viewer_dark.png',1280,false);
if(errors.length)throw Error('Uncaught browser exceptions');
const receipt={status:'passed',url,episodes:source.episodes,video_checks:checks,filter_counts:{successes,failures},playback_seconds:playback,seek_verified:true,desktop_mobile_dark_verified:true,uncaught_exceptions:errors.length};
await writeFile(output+'/browser_validation.json',JSON.stringify(receipt,null,2)+'\n');
console.log(JSON.stringify({status:'passed',episodes:source.episodes,successes,failures}));
ws.close();
