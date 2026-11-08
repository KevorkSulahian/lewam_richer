import {writeFile} from 'node:fs/promises';
const [output,url,cdp='http://127.0.0.1:9237']=process.argv.slice(2);
if(!output||!url)throw Error('Pass paired artifact directory and local viewer URL');
const target=await(await fetch(cdp+'/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);
let id=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(Error(JSON.stringify(d.error))):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
const call=(method,params={})=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))});
const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
const delay=ms=>new Promise(r=>setTimeout(r,ms));const until=async expression=>{for(let i=0;i<35;i++){if(await evaluate(expression))return;await delay(200)}throw Error('Seven-second rendering/readiness deadline exceeded')};
await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url});
await until("document.getElementById('player')?.readyState>=2&&document.querySelector('img').naturalWidth>0");
const source=await evaluate("fetch('cases.json').then(r=>r.json())");
if(source.length!==16||await evaluate("document.querySelectorAll('#case option').length")!==16)throw Error('Missing cases');
const checks=[];
for(const row of source)for(const policy of ['original','rich']){
 await evaluate(`selectCase(${row.index});setPolicy('${policy}')`);await until("document.getElementById('player').readyState>=2");
 const value=await evaluate("(()=>{const p=document.getElementById('player');return {src:p.getAttribute('src'),width:p.videoWidth,duration:p.duration,caption:document.getElementById('caption').textContent,title:document.getElementById('selected').textContent}})()");
 const expected=row[policy];
 if(value.src!==expected.video||value.width!==224||Math.abs(value.duration-(expected.steps+1)/20)>.1||!value.caption.includes(expected.category.replaceAll('_',' '))||!value.title.endsWith(expected.success?'Success':'Failure'))throw Error('Source/policy/outcome binding mismatch');
 checks.push({index:row.index,policy,...value});
}
await evaluate("selectCase(0);setPolicy('rich');document.getElementById('player').muted=true");await until("document.getElementById('player').readyState>=2");await evaluate("document.getElementById('player').play()");await delay(800);
const playback=await evaluate("document.getElementById('player').currentTime");if(playback<.3)throw Error('Playback did not advance');await evaluate("document.getElementById('player').pause();document.getElementById('player').currentTime=1");
await until("!document.getElementById('player').seeking&&Math.abs(document.getElementById('player').currentTime-1)<.1");
async function capture(name,width,mobile){await call('Emulation.setDeviceMetricsOverride',{width,height:1000,deviceScaleFactor:1,mobile});await delay(200);if(await evaluate('document.documentElement.scrollWidth>innerWidth'))throw Error('Horizontal overflow');const s=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});await writeFile(output+'/'+name,Buffer.from(s.data,'base64'))}
await capture('paired_desktop.png',1280,false);await capture('paired_mobile.png',390,true);await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:'dark'}]});await capture('paired_dark.png',1280,false);
if(errors.length)throw Error('Uncaught browser exception');
await writeFile(output+'/browser_validation.json',JSON.stringify({status:'passed',url,cases:16,recordings:32,checks,playback_seconds:playback,seek_verified:true,desktop_mobile_dark_verified:true,uncaught_exceptions:errors.length},null,2)+'\n');console.log(JSON.stringify({status:'passed',cases:16,recordings:32}));ws.close();
