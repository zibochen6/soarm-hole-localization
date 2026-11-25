// Usage: ego-browser nodejs < browser_samples.mjs . Set the intended URL in the kept task tab first.
const t=await taskSpace('SOARM 孔位延迟验证'), p=t.page('p1');
const url=await p.evaluate(()=>location.href);
await p.waitForFunction(()=>document.visibilityState==='visible' && !!document.querySelector('#cam'));
if(await p.evaluate(()=>document.querySelector('#toggle').textContent==='继续'))await p.click('#toggle');
await p.waitForFunction(()=>document.querySelector('#ids').childElementCount>0,undefined,{timeout:25000});
await p.evaluate(()=>{
  window.soarmSamples=[];window.soarmCompositor=[];window.soarmMeasureEnd=performance.now()+32700;
  let last='';
  function sample(){
    const stage=document.querySelector('#cam'), split=!!stage.dataset.seq;
    const info=typeof meta==='undefined'?null:meta;
    const seq=split?stage.dataset.seq:info?.seq;
    if(!seq)return;
    const snapshot={seq:String(seq),t:performance.timeOrigin+performance.now(),anchor:info?.keyframe??null,
      overlay:split?stage.dataset.overlay===seq:!!info, n:info?.points?.length??0,visible:!document.hidden,
      age:split?stage.dataset.age:null,oldest:split?stage.dataset.oldest:null,
      bad:info?.points?.some(p=>p.id==='L27'||p.id==='L28')??false};
    return snapshot;
  }
  // Canvas and the sequence/overlay DOM updates are committed in the same JavaScript task.
  // Track those commits independently of Chromium's background animation pacing.
  const watcher=new MutationObserver(()=>{
    if(performance.now()>window.soarmMeasureEnd){watcher.disconnect();return}
    const state=sample();if(!state)return;
    const key=[state.seq,state.anchor,state.n,state.overlay].join('/');
    if(key!==last){window.soarmSamples.push(state);last=key}
  });
  watcher.observe(document.querySelector('#cam'),{attributes:true});
  watcher.observe(document.querySelector('#seq'),{subtree:true,characterData:true,childList:true});
  function onPaint(){
    if(performance.now()>window.soarmMeasureEnd)return;
    const state=sample();if(state)window.soarmCompositor.push(state);
    requestAnimationFrame(onPaint);
  }requestAnimationFrame(onPaint);
});
await p.waitForFunction(()=>performance.now()>=window.soarmMeasureEnd,undefined,{timeout:44000});
const frames=await p.evaluate(()=>window.soarmSamples);
const fs=await import('node:fs/promises');
const directory='/Users/chenzibo/data/project/Jetson/tmp/datasets/soarm-hole-v7/lowlatency';
await fs.writeFile(directory+'/browser-'+new URL(url).port+'.json',JSON.stringify(frames));
const paints=await p.evaluate(()=>window.soarmCompositor);
await fs.writeFile(directory+'/compositor-'+new URL(url).port+'.json',JSON.stringify(paints));
console.log(url,frames.length,new Set(frames.map(x=>x.seq)).size);
