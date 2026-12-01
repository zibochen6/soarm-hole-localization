// Run the camera replays and their isolated operator browser on the station.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawn,execFileSync} from 'node:child_process';
import {setTimeout as sleep} from 'node:timers/promises';

const options=process.argv.slice(2);
const board=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const out=path.resolve(options[0] || path.join(board,'measurements',new Date().toISOString().replaceAll(':','-')));
const base=process.env.SOARM_REPLAY_URL || (path.basename(board)==='fixed-view-18848' ? 'http://127.0.0.1:18849' : 'http://127.0.0.1:18848');
fs.mkdirSync(out,{recursive:true});
const browserCache=process.env.PLAYWRIGHT_BROWSERS_PATH || path.join(os.homedir(),'.cache/ms-playwright');
function findChrome() {
  const paths=[process.env.CHROME_BIN,'/usr/bin/chromium','/usr/bin/chromium-browser','/usr/bin/google-chrome'];
  if (fs.existsSync(browserCache)) {
    const builds=fs.readdirSync(browserCache).filter(s=>/^chromium-\d+$/.test(s))
      .sort((a,b)=>Number(b.split('-')[1])-Number(a.split('-')[1]));
    for(const name of builds) paths.push(path.join(browserCache,name,'chrome-linux-arm64','chrome'));
  }
  for(const file of paths.filter(Boolean)) {
    try {fs.accessSync(file,fs.constants.X_OK);return file;} catch {}
  }
  throw Error('请在 Jetson 安装 Chromium，或用 CHROME_BIN 指定已有的浏览器。');
}
const chrome=findChrome();
function boardRun(...args){
  return execFileSync('python3',[path.join(board,'qa/board.py'),...args],{encoding:'utf8'}).trim();
}
async function until(fn,ms=60000){
  const end=Date.now()+ms;
  let why='';
  while(Date.now()<end){try{const value=await fn();if(value)return value;}catch(e){why=String(e);}await sleep(180);}
  throw Error('timeout '+why);
}
async function browser(){
  const profile=fs.mkdtempSync(path.join(os.tmpdir(),'soarm-bench-chrome-'));
  const proc=spawn(chrome,['--headless=new','--remote-debugging-pipe','--disable-background-timer-throttling',
    '--disable-renderer-backgrounding','--disable-background-networking','--no-first-run','--no-default-browser-check',
    '--window-size=1380,900','--user-data-dir='+profile,'about:blank'],{stdio:['ignore','ignore','ignore','pipe','pipe']});
  const waiters=new Map(), errors=[];let id=0, buf='';
  proc.stdio[4].setEncoding('utf8');
  proc.stdio[4].on('data',s=>{
    buf+=s; let at;
    while((at=buf.indexOf('\0'))>=0){
      const m=JSON.parse(buf.slice(0,at));buf=buf.slice(at+1);
      if(m.id && waiters.has(m.id)){const {ok,bad}=waiters.get(m.id);waiters.delete(m.id);
        if(m.error)bad(Error(m.error.message));else ok(m.result);}
      if(m.method==='Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text);
    }
  });
  const cdp=(method,params={},sessionId)=>new Promise((ok,bad)=>{
    const n=++id,t=setTimeout(()=>{waiters.delete(n);bad(Error(method+' timed out'));},10000);
    waiters.set(n,{ok:x=>{clearTimeout(t);ok(x)},bad:e=>{clearTimeout(t);bad(e)}});
    proc.stdio[3].write(JSON.stringify({id:n,method,params,sessionId})+'\0');
  });
  const target=(await cdp('Target.createTarget',{url:'about:blank'})).targetId;
  const session=(await cdp('Target.attachToTarget',{targetId:target,flatten:true})).sessionId;
  await cdp('Runtime.enable',{},session);
  return {errors, async open(url){errors.length=0;await cdp('Page.navigate',{url},session);},
    async eval(expression){const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true},session);
      if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
      return r.result.value;},
    async close(){await cdp('Browser.close').catch(()=>proc.kill());await until(()=>proc.exitCode!==null||proc.signalCode,4000).catch(()=>proc.kill());fs.rmSync(profile,{force:true,recursive:true,maxRetries:4});}};
}
let page;
try {
  page=await browser();
  const calibration=`(async()=>{const a=[]; for(let i=0;i<12;i++){const t=performance.now();
    const d=await(await fetch('/clock',{cache:'no-store'})).json(),e=performance.now();
    a.push({rtt:e-t,delta:d.monotonic-(t+e)/2000});}return a.sort((a,b)=>a.rtt-b.rtt)[0];})()`;
  const model='8869a299c68f74b45b2feb42174ab84a606622c2fe8bfceb4fa5508acbca54a9';
  const rounds=Number(options[1]||2);
  for(let r=0;r<rounds;r++)for(const side of ['L','R'])for(const variant of (r%2?['baseline','candidate']:['candidate','baseline'])){
    const resultFile=path.join(out,`${r+1}-${variant}-${side}.json`);
    if(fs.existsSync(resultFile))continue;
    const launch=JSON.parse(boardRun('replay','--side',side,'--variant',variant));
    const name=launch.container,run=path.basename(launch.state);
    try {
      await until(()=>fs.existsSync(path.join(launch.state,'ready')));
      await until(async()=>{const resp=await fetch(base+'/status',{signal:AbortSignal.timeout(1000)});return resp.ok;});
      const query='?bench='+run+(process.env.SOARM_TEST_FIELD_TIMING==='1'?'&timing=1':'');
      await page.open(base+'/'+query);
      await until(()=>page.eval("location.search==="+JSON.stringify(query)+" && !!window.soarmBench && !document.hidden"));
      const clock=await page.eval(calibration);
      const start=JSON.parse(boardRun('go','--name',name)).start;
      await sleep(13800);
      const painted=await page.eval('window.soarmBench');
      const preview=await page.eval("typeof previewDraws==='undefined'?[]:previewDraws");
      const data=JSON.parse(execFileSync('python3',[path.join(board,'qa/replay_result.py'),run],{encoding:'utf8',maxBuffer:8e6}));
      const health=await(await fetch(base+'/status')).json();
      const sheet=await(await fetch(base+'/api/inspection')).json();
      const fieldVisits=process.env.SOARM_TEST_FIELD_TIMING==='1' ? await page.eval(
        "Object.keys(sessionStorage).filter(k=>k.startsWith('soarm.18847.timing.v1.')).map(k=>JSON.parse(sessionStorage[k])).filter(v=>v.stream===picture?.stream || window.soarmBench.marks.some(m=>m.stream===v.stream))") : [];
      const snapshot={variant,side,round:r+1,start,clock,painted,preview,health,fieldVisits,machine:sheet.machine,guidance:sheet.workflow.guidance,
        errors:[...page.errors],...data};
      if(snapshot.quick_check!=='ok'||snapshot.bad_links||snapshot.errors.length||!painted.camera||
          (snapshot.health.classification?.model!==model || snapshot.models.some(id=>id!==model))){
        fs.writeFileSync(resultFile+'.failed',JSON.stringify(snapshot));throw Error('Replay verification failed '+JSON.stringify(snapshot.errors));
      }
      fs.writeFileSync(resultFile,JSON.stringify(snapshot));
      console.log(variant,side,'round',r+1,'painted',painted.marks.length,'first visible seconds',
        painted.marks.length?(clock.delta+painted.marks[0].t/1000-data.first_camera).toFixed(3):null);
      await page.open('about:blank');
    } finally {boardRun('remove-replay','--name',name);}
  }
} finally {if(page)await page.close();}
