// Sample animation frames in a dedicated Mac Chrome tab with its own profile.
// Headless rendering keeps this test independent of whether another window covers the test tab.
import {spawn} from 'node:child_process';
import {mkdtemp, readFile, writeFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const profile=await mkdtemp(join(tmpdir(),'soarm-mac-render-'));
const chrome=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',[
  '--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking',
  '--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1280,900',
  '--user-data-dir='+profile,'about:blank'
],{stdio:'ignore'});
const closed=new Promise(resolve=>chrome.once('exit',resolve));
let ws;
try{
  let port;
  for(let i=0;i<100&&!port;i++){
    try{port=Number((await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0])}catch{await delay(100)}
  }
  if(!port)throw Error('Chrome did not expose its isolated test tab');
  const page=(await (await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(p=>p.type==='page');
  ws=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
  let id=0;const pending=new Map();
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(!pending.has(m.id))return;
    const [ok,fail]=pending.get(m.id);pending.delete(m.id);m.error?fail(Error(m.error.message)):ok(m.result)};
  const send=(method,params={})=>new Promise((ok,fail)=>{const n=++id;pending.set(n,[ok,fail]);ws.send(JSON.stringify({id:n,method,params}))});
  const evaluate=async(expression)=>{const v=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,timeout:43000});if(v.exceptionDetails)throw Error(v.exceptionDetails.exception?.description??'Page evaluation failed');return v.result.value};
  const reports=[];
  for(const port of [18780,18781]){
    const address='http://127.0.0.1:'+port+'/';
    await send('Page.navigate',{url:address});
    let ready=false;
    for(let i=0;i<180&&!ready;i++){
      await delay(125);
      try{ready=await evaluate("document.visibilityState==='visible' && location.href==="+JSON.stringify(address)+" && document.querySelector('#ids')?.childElementCount>0")}catch{}
    }
    if(!ready)throw Error('No annotated frame at '+port);
    const samples=await evaluate(`new Promise(resolve=>{
      const rows=[], started=performance.now();let ticks=0,last;
      function paint(){
        ticks++;const canvas=document.getElementById('cam'),m=typeof meta==='undefined'?null:meta;
        const seq=canvas.dataset.seq||m?.seq;
        if(seq && String(seq)!==last){last=String(seq);rows.push({t:performance.now(),seq:last})}
        if(performance.now()-started>=30000)resolve({rows,ticks,visible:document.visibilityState,width:canvas.width,height:canvas.height,elapsed:performance.now()-started});
        else requestAnimationFrame(paint)
      }requestAnimationFrame(paint)
    })`);
    const {rows,ticks,elapsed,visible,width,height}=samples;
    if(rows.length<2||visible!=='visible')throw Error('Too few displayed frames at '+port);
    const gaps=rows.slice(1).map((r,i)=>r.t-rows[i].t).sort((a,b)=>a-b);
    reports.push({port,unique:rows.length,seconds:+(elapsed/1000).toFixed(2),fps:+((rows.length-1)*1000/(rows.at(-1).t-rows[0].t)).toFixed(2),
      animation_hz:+(ticks*1000/elapsed).toFixed(1),interval_p95_ms:+gaps[Math.ceil(.95*gaps.length)-1].toFixed(1),width,height,first:rows[0].seq,last:rows.at(-1).seq});
    console.log(reports.at(-1));
  }
  await writeFile(new URL('./mac-frames.json',import.meta.url),JSON.stringify({method:'Dedicated Mac Chrome headless compositor, native requestAnimationFrame and camera sequence, no frame injection',results:reports},null,2));
}finally{
  ws?.close();chrome.kill('SIGTERM');await Promise.race([closed,delay(3000)]);
  if(chrome.exitCode===null && chrome.signalCode===null){chrome.kill('SIGKILL');await closed}
  await rm(profile,{force:true,recursive:true,maxRetries:3,retryDelay:250});
}
