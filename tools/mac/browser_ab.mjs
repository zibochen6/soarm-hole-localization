// Compare alternating releases without sharing tabs, camera queues or a desktop profile.
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {withChrome} from './chrome.mjs';

const seconds=Number(process.env.SOARM_BENCH_SECONDS || 30);
const warmSeconds=Number(process.env.SOARM_BENCH_WARMUP || 8);
if(!Number.isInteger(warmSeconds)||warmSeconds<0||warmSeconds>60)throw Error('Warm-up must be 0 to 60 seconds');
if(!Number.isInteger(seconds)||seconds<5||seconds>35)throw Error('Set 5 to 35 seconds');
const ports = process.argv.slice(2).map(Number);
if (!ports.length || ports.some(p => !Number.isInteger(p) || p < 1 || p > 65535)) throw Error('Pass forwarded ports in measurement order');
const output = process.env.SOARM_BENCH_OUTPUT || 'bench-output';
const sourceURL = process.env.SOARM_CLOCK_URL || 'http://127.0.0.1:23884';
await mkdir(output, {recursive:true});
const percentile = (values, p) => values.length ? +[...values].sort((a,b)=>a-b)[Math.ceil(values.length*p)-1].toFixed(2) : null;
async function readJSON(url) {
  const response = await fetch(url, {signal:AbortSignal.timeout(5000)});
  if (!response.ok) throw Error('HTTP ' + response.status + ' at ' + url);
  return response.json();
}
async function clock(base) {
  const samples = [];
  for (let i=0; i<12; i++) {
    const start = performance.timeOrigin+performance.now();
    const {monotonic} = await readJSON(base+'/clock');
    const finish = performance.timeOrigin+performance.now();
    samples.push({rtt:finish-start, offset:(start+finish)/2-monotonic*1000});
  }
  return samples.sort((a,b)=>a.rtt-b.rtt)[0];
}
async function observeSource(start) {
  const stamps={};
  let cursor=start;
  const until=performance.now()+(seconds+5)*1000;
  while(performance.now()<until){
    const response=await fetch(sourceURL+'/recent?since='+cursor,{signal:AbortSignal.timeout(5000)});
    if(!response.ok)throw Error('Source clock returned '+response.status);
    const rows=await response.json();
    Object.assign(stamps,rows);
    cursor=Math.max(cursor,...Object.values(rows));
    await delay(800);
  }
  return stamps;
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
      if(!row.anchor && Number(d.points) && d.anchor && d.overlay===d.seq){row.anchor=d.anchor;row.mark=wall+performance.now();row.oldestAtPreview=d.oldest===''?null:Number(d.oldest)}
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
  const anchorsByRelease = new Map();
  for(const [i,port] of ports.entries()) {
    await send('Page.navigate',{url:'about:blank'});await delay(6500);
    const base='http://127.0.0.1:'+port;
    await send('Page.navigate',{url:base+'/'});
    let ready=false;
    for(let n=0;n<150&&!ready;n++){await delay(120);ready=await evaluate("!!document.querySelector('#ids button')").catch(()=>false)}
    if(!ready&&!await evaluate("!!document.querySelector('#cam').dataset.seq"))
      throw Error('No live camera frame at '+base);
    await delay(warmSeconds*1000);
    const warmed=await readJSON(base+'/status');
    if(!warmed.counts.native || !warmed.counts.refined)throw Error('Both model paths must run before a steady-state sample');
    const before=await clock(base);
    const source=observeSource((performance.timeOrigin+performance.now()-before.offset)/1000-.1)
      .then(stamps=>({stamps}), error=>({error}));
    const stationURL=process.env.SOARM_STATION_URL;
    const station=async()=>stationURL ? (await readJSON(stationURL+'/status')).counts.requests : null;
    const stationStart=await station();
    const startStatus=await readJSON(base+'/status');
    await delay(2200);
    const startWall=Date.now();
    const page=await evaluate('('+samplePage.toString()+')('+seconds*1000+')');
    const wallElapsed=Date.now()-startWall;
    if(wallElapsed>(seconds+6)*1000 || Math.abs(wallElapsed-(page.ended-page.started))>5000)
      throw Error('Mac clock jumped or the browser suspended during the measurement');
    const after=await clock(base), endStatus=await readJSON(base+'/status');
    const observed=await source;
    if(observed.error)throw observed.error;
    const stamps=observed.stamps,offset=(before.offset+after.offset)/2;
    if(page.visible!=='visible'||page.paints.length<2)throw Error('No visible animation frames');
    const sourceWindow=Object.values(stamps).filter(s=>s*1000+offset>=page.started && s*1000+offset<=page.ended);
    const anchor=[], preview=[], oldest=[];
    for(const f of page.frames){
      if(stamps[f.seq])preview.push(f.t-offset-1000*stamps[f.seq]);
      if(f.anchor&&stamps[f.anchor])anchor.push(f.mark-offset-1000*stamps[f.anchor]);
      if(f.mark && Number.isFinite(f.oldestAtPreview) && stamps[f.seq])oldest.push(f.oldestAtPreview+f.mark-offset-1000*stamps[f.seq]);
    }

    const elapsed=(page.ended-page.started)/1000;
    const gaps=page.paints.slice(1).map((r,n)=>r.t-page.paints[n].t);
    sourceWindow.sort((a,b)=>a-b);
    const sourceGaps=sourceWindow.slice(1).map((v,n)=>1000*(v-sourceWindow[n]));
    const row={round:i+1,port,revision:endStatus.revision||'baseline',seconds:+elapsed.toFixed(2),warmup_seconds:warmSeconds,source_fps:+(sourceWindow.length/elapsed).toFixed(2),rendered_fps:+(page.paints.length/elapsed).toFixed(2),canvas_frames:page.frames.length,paint_frames:page.paints.length,blank_first:page.frames.filter(f=>f.blankFirst).length,anchor_pairs:anchor.length,anchor_coverage:+(anchor.length/page.frames.length).toFixed(3),anchor_p95_ms:percentile(anchor,.95),preview_p95_ms:percentile(preview,.95),frame_gap_p95_ms:percentile(gaps,.95),max_frame_gap_ms:percentile(gaps,1),source_gap_p95_ms:percentile(sourceGaps,.95),max_source_gap_ms:percentile(sourceGaps,1),oldest_hole_p95_ms:percentile(oldest,.95),clock_bound_ms:+(Math.max(before.rtt,after.rtt)/2+Math.abs(before.offset-after.offset)/2).toFixed(2),browser_stage_p95_ms:Object.fromEntries(Object.entries(page.parts).map(([k,v])=>[k,percentile(v,.95)])),server:endStatus.timings,station_requests:stationStart===null?null:(await station())-stationStart,refinements:endStatus.counts.refined-startStatus.counts.refined};
    report.push(row);
    await writeFile(join(output,'round-'+(i+1)+'.json'),JSON.stringify({row,page,stamps,before,after}));
    await writeFile(join(output,'browser-ab.json'),JSON.stringify(report,null,2));
    const key = port + '/' + row.revision;
    const samples = anchorsByRelease.get(key) ?? [];
    samples.push(...anchor);
    anchorsByRelease.set(key, samples);
    const pooled = Array.from(anchorsByRelease, ([release, ages]) => ({
      release, exact_pairs:ages.length, anchor_p95_ms:percentile(ages,.95)
    }));
    await writeFile(join(output,'browser-pooled.json'), JSON.stringify(pooled,null,2));
    console.log(JSON.stringify(row));
  }
});
