// Exercise the operator controls and both review modes on a forwarded station URL.
import {setTimeout as delay} from 'node:timers/promises';
import {withChrome} from './chrome.mjs';

const base=new URL(process.argv[2] || 'http://127.0.0.1:18781');
await withChrome(async ({send,evaluate})=>{
  async function until(expression){
    for(let i=0;i<100;i++){
      if(await evaluate(expression).catch(()=>false))return;
      await delay(150);
    }
    throw Error('Timed out waiting for '+expression);
  }
  await send('Page.navigate',{url:new URL('/compare',base).href});
  await until("document.querySelector('#status')?.textContent.includes('1 / 51')");
  await evaluate("document.querySelector('#next').click()");
  await until("document.querySelector('#status').textContent.includes('2 / 51')");
  await evaluate("const stage=document.querySelector('#stage');stage.value='first';stage.dispatchEvent(new Event('change'))");
  await until("document.querySelector('#status').textContent.includes('1 / 51')");
  await evaluate("const mode=document.querySelector('#mode');mode.value='video';mode.dispatchEvent(new Event('change'))");
  await until("document.querySelector('#status').textContent.includes('1 / 1069')");
  await until("['old','candidate'].every(id=>document.getElementById(id).getContext('2d').getImageData(20,20,1,1).data[3]===255)");
  await send('Page.navigate',{url:base.href});
  await until("!!document.querySelector('#ids button')");
  const selected=await evaluate("const b=document.querySelector('#ids button');b.click();b.dataset.hole");
  await until("!!document.querySelector('#ids button.active')");
  await evaluate("document.querySelector('#toggle').click()");
  const paused=await evaluate("document.querySelector('#cam').dataset.seq");
  await delay(400);
  if(await evaluate("document.querySelector('#cam').dataset.seq")!==paused)throw Error('Pause advanced a frame');
  await evaluate("document.querySelector('#toggle').click()");
  await until("Number(document.querySelector('#cam').dataset.seq)>"+Number(paused));
  console.log(JSON.stringify({photos:51,video:1069,selected,paused,resumed:await evaluate("document.querySelector('#cam').dataset.seq")}));
});

