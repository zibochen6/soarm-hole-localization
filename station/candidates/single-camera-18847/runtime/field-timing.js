// Opt-in field measurement. Store each visit separately so refresh and repeated sides retain provenance.
(() => {
  if (new URLSearchParams(location.search).get('timing')!=='1') return;
  const prefix='soarm.18847.timing.v1.';
  let clock=null, latest=null, scheduled=false, visit=null, key='';
  async function calibrate() {
    const points=[];
    try {
      for (let i=0;i<8;i++) {
        const a=performance.now(), response=await fetch('/clock',{cache:'no-store',signal:AbortSignal.timeout(1600)});
        if (!response.ok) return;
        const d=await response.json(), b=performance.now();
        points.push({rtt_ms:b-a,offset_s:d.monotonic-(a+b)/2000});
      }
      clock=points.sort((a,b)=>a.rtt_ms-b.rtt_ms)[0];
    } catch {clock=null;}
  }
  calibrate(); setInterval(()=>{if(!document.hidden)calibrate();},60000);
  function observe(){
    scheduled=false;
    const d=latest;
    if(!clock || !d || document.hidden)return;
    const {sheet,side,frame,yes,stable}=d,w=sheet.workflow;
    const captureTime=Number(frame.arrival);
    if(frame.arrival==null || !Number.isFinite(captureTime))return;
    const id=prefix+[frame.stream,sheet.piece.id,side,w.active_from].join('.');
    if(key!==id){
      key=id;
      visit=JSON.parse(sessionStorage.getItem(id)||'null') || {
        stream:frame.stream,piece:sheet.piece.id,side,active_from:w.active_from,
        first_verified_frame:{seq:String(frame.seq),at:captureTime},marks:[],milestones:{}
      };
    }
    const t=performance.now()/1000+clock.offset_s, seq=String(frame.seq), revision=sheet.piece.revision;
    let dirty=!visit.saved;
    const stamp=()=>({at:t,seq,revision,clock_rtt_ms:clock.rtt_ms});
    for(const [hole,state] of Object.entries(stable)){
      const c=sheet.commits?.[hole];
      if(!c || c.state!==state || sheet.manual?.[hole] || c.photo!==sheet.machine[hole]?.photo
         || visit.marks.some(m=>m.hole===hole && m.photo===c.photo))continue;
      visit.marks.push({...stamp(),hole,state,photo:c.photo,source_seq:c.seq,commit_at:c.at,commit_revision:c.revision});
      if(!visit.milestones.first_stable)visit.milestones.first_stable=stamp();
      dirty=true;
    }
    for(const [name,reached] of [['remaining_three',sheet.catalog[side].length-yes<=3],
                                 ['turn_allowed',document.querySelector('#station')?.dataset.state==='turn'],
                                 ['passed',document.querySelector('#station')?.dataset.state==='pass']]){
      if(reached && !visit.milestones[name]){visit.milestones[name]=stamp();dirty=true;}
    }
    if(dirty){visit.saved=true;try {sessionStorage.setItem(id,JSON.stringify(visit));}
      catch {document.getElementById('export-field-timing').textContent='测时空间已满，请导出记录';}}
  }
  window.soarmFieldTiming={draw(sheet,side,frame,counts,stable){
    if (!side || !frame || !sheet?.piece || !counts || frame.stream!==sheet.workflow.stream || document.hidden){
      latest=null;return;
    }
    latest={sheet,side,frame,yes:counts.yes[side],stable};
    if(!scheduled){scheduled=true;requestAnimationFrame(observe);}
  }};
  const button=document.getElementById('export-field-timing');
  button.hidden=false;
  button.onclick=()=>{
    const visits=Object.keys(sessionStorage).filter(k=>k.startsWith(prefix)).map(k=>JSON.parse(sessionStorage[k]));
    const blob=new Blob([JSON.stringify({origin:location.origin,exported:new Date().toISOString(),
      preview_draws:typeof previewDraws==='undefined'?[]:previewDraws,visits},null,2)],{type:'application/json'});
    const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='soarm-screen-timing.json';
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
})();
