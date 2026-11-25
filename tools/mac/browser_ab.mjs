// Compare alternating releases without sharing tabs, camera queues or a desktop profile.
import {spawn} from 'node:child_process';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {withChrome} from './chrome.mjs';

const seconds=Number(process.env.SOARM_BENCH_SECONDS || 30);
if(!Number.isInteger(seconds)||seconds<5||seconds>35)throw Error('Set 5 to 35 seconds');
const observerCode=await readFile(new URL('../../lowlatency/source_clock.py',import.meta.url),'utf8');
const ports = process.argv.slice(2).map(Number);
if (!ports.length || ports.some(p => !Number.isInteger(p) || p < 1 || p > 65535)) throw Error('Pass forwarded ports in measurement order');
const output = process.env.SOARM_BENCH_OUTPUT || 'bench-output';
const host = process.env.SOARM_HOST || 'seeed@192.168.3.166';
await mkdir(output, {recursive:true});
const percentile = (values, p) => values.length ? +[...values].sort((a,b)=>a-b)[Math.ceil(values.length*p)-1].toFixed(2) : null;
async function clock(base) {
  const samples = [];
  for (let i=0; i<12; i++) {
    const start = performance.timeOrigin+performance.now();
    const {monotonic} = await (await fetch(base+'/clock')).json();
    const finish = performance.timeOrigin+performance.now();
    samples.push({rtt:finish-start, offset:(start+finish)/2-monotonic*1000});
  }
  return samples.sort((a,b)=>a.rtt-b.rtt)[0];
}
function observeSource() {
  const child=spawn('ssh',['-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ForwardAgent=no','-o','ForwardX11=no',host,'python3 -u - '+(seconds+6)+' --stream'],{stdio:['pipe','pipe','inherit']});
  child.stdin.end(observerCode);
  return new Promise((resolve,reject)=>{
    let pending='',done=false;
    const stamps={};
    const finish=(err)=>{
      if(done)return;
      done=true;clearTimeout(timer);child.kill();
      if(err)reject(err);else resolve(stamps);
    };
    const timer=setTimeout(()=>finish(Error('Source clock timed out')),1000*(seconds+22));
    child.stdout.on('data',part=>{
      pending+=part.toString();
      const rows=pending.split('\n');pending=rows.pop();
      for(const row of rows){
        if(row==='END'){finish();return}
        const [seq,stamp]=row.split(' ');
        if(!/^\d+$/.test(seq)||!Number.isFinite(+stamp)){finish(Error('Invalid source timestamp'));return}
        stamps[seq]=+stamp;
      }
    });
    child.on('error',finish);child.on('close',()=>{if(!done)finish(Error('Source clock ended early'))});
  });
}
function samplePage(duration) {
  return new Promise(resolve=>{
    const started=performance.now(), wall=performance.timeOrigin;
    const frames=[], paints=[], parts={wait:[],readback:[],labels:[]};
    const seen=new Map();
    function commit() {
      const d=document.querySelector('#cam').dataset;
      if(!d.seq)return;
      let row=seen.get(d.seq);
      if(!row){row={seq:d.seq,t:wall+performance.now(),blankFirst:!Number(d.points)};seen.set(d.seq,row);frames.push(row)}
      if(!row.anchor && Number(d.points) && d.anchor && d.overlay===d.seq){row.anchor=d.anchor;row.mark=wall+performance.now()}
    }
    const obs=new MutationObserver(commit);obs.observe(document.querySelector('#cam'),{attributes:true});
    const waitOriginal=waitForDetection,paintOriginal=paint;
    const proto=Object.getPrototypeOf(probeCtx),getOriginal=proto.getImageData;
    waitForDetection=async function(...args){const s=performance.now();try{return await waitOriginal(...args)}finally{parts.wait.push(performance.now()-s)}};
    paint=function(...args){const s=performance.now();try{return paintOriginal(...args)}finally{parts.labels.push(performance.now()-s)}};
    proto.getImageData=function(...args){const s=performance.now();try{return getOriginal.apply(this,args)}finally{parts.readback.push(performance.now()-s)}};
    function tick() {
      const seq=document.querySelector('#cam').dataset.seq;
      if(seq&&paints.at(-1)?.seq!==seq)paints.push({seq,t:performance.now()});
      if(performance.now()-started<duration){requestAnimationFrame(tick);return}
      obs.disconnect();waitForDetection=waitOriginal;paint=paintOriginal;proto.getImageData=getOriginal;
      resolve({started:wall+started,ended:wall+performance.now(),visible:document.visibilityState,frames,paints,parts});
    }
    requestAnimationFrame(tick);
  });
}
await withChrome(async ({send,evaluate})=>{
  const report=[];
  for(const [i,port] of ports.entries()) {
    await send('Page.navigate',{url:'about:blank'});await delay(6500);
    const base='http://127.0.0.1:'+port;
    await send('Page.navigate',{url:base+'/'});
    let ready=false;
    for(let n=0;n<150&&!ready;n++){await delay(120);ready=await evaluate("!!document.querySelector('#ids button')").catch(()=>false)}
    if(!ready)throw Error('No annotated frame at '+base);
    const before=await clock(base),source=observeSource();
    const stationURL=process.env.SOARM_STATION_URL;
    const station=async()=>stationURL ? (await (await fetch(stationURL+'/status')).json()).counts.requests : null;
    const stationStart=await station();
    const startStatus=await (await fetch(base+'/status')).json();
    await delay(2200);
    const page=await evaluate('('+samplePage.toString()+')('+seconds*1000+')');
    const after=await clock(base), endStatus=await (await fetch(base+'/status')).json();
    const stamps=await source,offset=(before.offset+after.offset)/2;
    if(page.visible!=='visible'||page.paints.length<2)throw Error('No visible animation frames');
    const sourceWindow=Object.values(stamps).filter(s=>s*1000+offset>=page.started && s*1000+offset<=page.ended);
    const anchor=[], preview=[];
    for(const f of page.frames){if(stamps[f.seq])preview.push(f.t-offset-1000*stamps[f.seq]);if(f.anchor&&stamps[f.anchor])anchor.push(f.mark-offset-1000*stamps[f.anchor])}
    if(anchor.length<page.frames.length/2)throw Error('Too few paired anchor frames at '+port);
    const elapsed=(page.ended-page.started)/1000;
    const gaps=page.paints.slice(1).map((r,n)=>r.t-page.paints[n].t);
    const row={round:i+1,port,revision:endStatus.revision||'baseline',seconds:+elapsed.toFixed(2),source_fps:+(sourceWindow.length/elapsed).toFixed(2),rendered_fps:+(page.paints.length/elapsed).toFixed(2),canvas_frames:page.frames.length,paint_frames:page.paints.length,blank_first:page.frames.filter(f=>f.blankFirst).length,anchor_pairs:anchor.length,anchor_p95_ms:percentile(anchor,.95),preview_p95_ms:percentile(preview,.95),frame_gap_p95_ms:percentile(gaps,.95),clock_bound_ms:+(Math.max(before.rtt,after.rtt)/2+Math.abs(before.offset-after.offset)/2).toFixed(2),browser_stage_p95_ms:Object.fromEntries(Object.entries(page.parts).map(([k,v])=>[k,percentile(v,.95)])),server:endStatus.timings,station_requests:stationStart===null?null:(await station())-stationStart,refinements:endStatus.counts.refined-startStatus.counts.refined};
    report.push(row);await writeFile(join(output,'round-'+(i+1)+'.json'),JSON.stringify({row,page,stamps,before,after}));await writeFile(join(output,'browser-ab.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(row));
  }
});
