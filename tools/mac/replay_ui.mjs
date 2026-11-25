// Replay the same annotated pixels and packet delays through both real pages.
import {createServer} from 'node:http';
import {spawnSync} from 'node:child_process';
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {withChrome} from './chrome.mjs';

const [dataRoot,beforeHTML,afterHTML,output]=process.argv.slice(2);
if(!output)throw Error('Usage: node replay_ui.mjs DATA_ROOT BEFORE_HTML AFTER_HTML OUTPUT_JSON');
const readJSON=async p=>JSON.parse(await readFile(p,'utf8'));
const review=join(dataRoot,'review'), results=await readJSON(join(dataRoot,'lowlatency/results.json'));
const photo=results.photos.find(r=>r.truth.L20?.state==='visible' && r.refined.points.some(p=>p[0]==='L20'));
const [x,y]=photo.truth.L20.xy.map(Math.round);
const original=await readFile(join(review,photo.photo));
const mask=spawnSync('ffmpeg',['-v','error','-i','pipe:0','-vf',`drawbox=x=${x-15}:y=${y-15}:w=31:h=31:color=0x6f92ba:t=fill`,'-frames:v','1','-f','image2pipe','-vcodec','mjpeg','pipe:1'],{input:original});
if(mask.status!==0)throw Error(mask.stderr.toString());
const scenes={cover:[{jpeg:original,side:'L',points:[{id:'L20',x,y}]},{jpeg:mask.stdout,side:'U',points:[]}]};
for(const scene of ['static','left','right']){
  const frames=results.video.filter(r=>r.scene===scene).slice(25,108);
  scenes[scene]=await Promise.all(frames.map(async r=>({jpeg:await readFile(join(review,r.photo)),side:r.candidate.side,points:r.candidate.points.map(([id,x,y])=>({id,x,y}))})));
}
const pages={baseline:await readFile(beforeHTML),candidate:await readFile(afterHTML)};
let scene,version,epoch=0,start=0;
const server=createServer(async(req,res)=>{
  const u=new URL(req.url,'http://localhost');
  if(u.pathname==='/'){
    scene=u.searchParams.get('scene');version=u.searchParams.get('version');epoch++;start=performance.now();
    res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});res.end(pages[version]);return;
  }
  if(!['/video','/points'].includes(u.pathname)){res.writeHead(404);res.end();return}
  const tick=scene==='cover'?38:60,prev=Number(u.searchParams.get('cursor')??u.searchParams.get('after')??-1),session=epoch;
  if(prev>=0)await delay(Math.max(0,start+(prev+1)*tick-performance.now()));
  if(session!==epoch){res.writeHead(503);res.end();return}
  const seq=Math.max(0,Math.floor((performance.now()-start)/tick));
  const rows=scenes[scene],r=rows[scene==='cover'?Math.floor(seq/5)%2:seq%rows.length];
  if(u.pathname==='/video'){
    res.writeHead(200,{'Content-Type':'image/jpeg','Cache-Control':'no-store','X-Camera-Seq':String(seq),'X-Hole-Frame':String(seq),'X-Stream-ID':String(session)});res.end(r.jpeg);
  }else{
    await delay(seq%10===4?75:6);
    res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'});
    res.end(JSON.stringify({seq:String(seq),version:seq,keyframe:String(seq),stream:String(session),side:r.side,points:r.points,width:450,height:800,anchor_age_ms:0}));
  }
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
function observe(scene){
  return new Promise(resolve=>{
    const start=performance.now(),seen=new Set(),covered=new Set(),uncovered=new Set(),gaps=[],stages={wait:[],readback:[],labels:[]};
    let firstBlank=0,bad=0,lastPaint=start;
    const old=drawConfirmedHoles, read=Object.getPrototypeOf(probeCtx).getImageData, proto=Object.getPrototypeOf(probeCtx),wait=waitForDetection,draw=paint;
    const pct=a=>a.length?+[...a].sort((x,y)=>x-y)[Math.ceil(.95*a.length)-1].toFixed(2):null;
    proto.getImageData=function(...a){const t=performance.now();try{return read.apply(this,a)}finally{stages.readback.push(performance.now()-t)}};
    waitForDetection=async function(...a){const t=performance.now();try{return await wait(...a)}finally{stages.wait.push(performance.now()-t)}};
    paint=function(...a){const t=performance.now();try{return draw(...a)}finally{stages.labels.push(performance.now()-t)}};
    drawConfirmedHoles=function(...a){
      const value=old(...a),seq=Number(picture.seq),marked=meta.points.some(p=>p.id==='L20');
      if(!seen.has(seq)){seen.add(seq);if(!meta.points.length)firstBlank++;gaps.push(performance.now()-lastPaint);lastPaint=performance.now()}
      if(scene==='cover'){if(Math.floor(seq/5)%2){covered.add(Math.floor(seq/10));if(marked)bad++}else if(marked)uncovered.add(Math.floor(seq/10))}
      return value;
    };
    const timer=setInterval(()=>{
      const enough=scene==='cover'?covered.size>=31&&uncovered.size>=30:seen.size>=83;
      if(!enough && performance.now()-start<22000)return;
      clearInterval(timer);drawConfirmedHoles=old;proto.getImageData=read;waitForDetection=wait;paint=draw;
      resolve({frames:seen.size,firstBlank,covered:covered.size,uncoveredWithMark:uncovered.size,staleOnCover:bad,frameGapP95:pct(gaps),stagesP95:Object.fromEntries(Object.entries(stages).map(([k,v])=>[k,pct(v)]))});
    },30);
  });
}
try{
  await withChrome(async({send,evaluate})=>{
    const report=[];
    for(const kind of ['static','left','right','cover'])for(const build of ['baseline','candidate']){
      await send('Page.navigate',{url:`http://127.0.0.1:${server.address().port}/?scene=${kind}&version=${build}`});
      for(let i=0;i<120;i++){if(await evaluate("document.querySelector('#ids button')!==null").catch(()=>false))break;await delay(70)}
      const result=await evaluate('('+observe.toString()+')('+JSON.stringify(kind)+')');
      if(kind==='cover'&&(result.staleOnCover||result.covered<30||result.uncoveredWithMark<30))throw Error(JSON.stringify(result));
      if(kind==='static'){
        const interaction=await evaluate(`(async()=>{const button=document.querySelector('#ids button');if(!button)return false;button.click();const selected=button.classList.contains('active');document.querySelector('#toggle').click();const seq=stage.dataset.seq;await new Promise(ok=>setTimeout(ok,300));const paused=stage.dataset.seq===seq;document.querySelector('#toggle').click();for(let i=0;i<40;i++){await new Promise(ok=>setTimeout(ok,50));if(stage.dataset.seq&&stage.dataset.seq!==seq)return selected&&paused}return false})()`);
        if(!interaction)throw Error('Pause, selection or resume failed for '+build);
      }
      report.push({scene:kind,build,...result});await writeFile(output,JSON.stringify(report,null,2));console.log(JSON.stringify(report.at(-1)));
    }
  });
}finally{server.closeAllConnections();server.close()}
