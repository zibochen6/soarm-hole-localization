// Sample animation frames in a dedicated Mac Chrome tab with its own profile.
// Headless rendering keeps this test independent of whether another window covers the test tab.
import {spawn} from 'node:child_process';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

export async function withChrome(action) {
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
  return await action({send,evaluate});
}finally{
  ws?.close();chrome.kill('SIGTERM');await Promise.race([closed,delay(3000)]);
  if(chrome.exitCode===null && chrome.signalCode===null){chrome.kill('SIGKILL');await closed}
  await rm(profile,{force:true,recursive:true,maxRetries:3,retryDelay:250});
}
}
