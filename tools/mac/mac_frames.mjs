import {writeFile} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import {withChrome} from './chrome.mjs';

await withChrome(async ({send,evaluate})=>{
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
  await writeFile(process.env.SOARM_BENCH_OUTPUT || 'mac-frames.json',JSON.stringify({method:'Dedicated Mac Chrome headless compositor, native requestAnimationFrame and camera sequence, no frame injection',results:reports},null,2));
});
