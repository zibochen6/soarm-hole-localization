const $=id=>document.getElementById(id);
let state, busy=false, editing=false, revision="", error="";
function node(tag,text){const e=document.createElement(tag); if(text!==undefined)e.textContent=text;return e}
function options(select,items,chosen){select.replaceChildren(...items.map(([value,text])=>new Option(text,value)));if(items.some(i=>i[0]===chosen))select.value=chosen}
async function refresh(){const r=await fetch("/api/state");if(!r.ok)throw Error("无法读取会话");state=await r.json();render()}
async function action(route,payload={}){
 if(busy)return;busy=true;error="";render();
 try{const r=await fetch("/api/"+route,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session:state.session?.id,...payload})});const result=await r.json();if(!r.ok)throw Error(result.error);if(route==="new"||route==="resume")editing=false}
 catch(e){error=e.message}finally{busy=false;await refresh().catch(e=>{$("notice").textContent=e.message})}
}
function showGuide(){
 const key=$("slots").value,labels={L:"左面",R:"右面",straight:"稍微打开肘部，让一个关节和相邻连杆入画",bent:"折回前臂，让侧面看出拐角",raised:"保持肘部大致不动，抬腕让爪尖朝上"};
 const [s,p,a]=key.split("-");
 if(key==="hand")$("guide").textContent="把机械臂移出画面，录下手进入、停留和离开的过程。";
 else if(key==="background")$("guide").textContent="把手和机械臂移出画面，记录空工位。";
 else if(labels[s])$("guide").textContent="先让"+labels[s]+"朝向相机，"+labels[p]+"。"+(a==="turn"?"手进入遮挡关节，再移开，缓慢翻到另一面并停稳。":"保持这一面，左右移动，靠近一个关节，再退回开始的位置。");
}
$("slots").onchange=showGuide;
function render(){
 if(!state)return;const s=state.session,rec=state.recording,picks=s?.selected||{};
 const disabled=busy||!!rec||!s||!state.camera;
 $("camera").textContent=state.camera?"● 相机在线":"○ 等待原尺寸画面";
 $("setup").hidden=!!s&&!editing;$("sessions").disabled=busy||!!rec||!s;$("newForm").disabled=busy||!!rec||!s;
 $("newForm").textContent=editing?"取消新建":"新建会话";$("setup").querySelector("button").disabled=busy||!!rec;
 $("free").textContent="剩余空间 "+state.free_gib+" GiB";$("path").textContent=state.root+(s?"/"+s.id:"");$("notice").textContent=error||state.notice||(!state.camera?"正在等待相机主码流。如持续等待，请检查相机连接数或本机原帧共享接口。":"");
 $("partial").disabled=disabled;
 const stamp=JSON.stringify([s?.id,picks,state.sessions,busy,!!rec,state.camera]);
 if(stamp!==revision){revision=stamp;
 const partials=Object.keys(picks).filter(slot=>slot.startsWith("partial-"));
 $("partialCount").textContent=partials.length+" 张";
 $("lastPartial").hidden=!partials.length;
 $("lastPartial").onclick=()=>{
   $("full").src="/photo/"+s.id+"/"+picks[partials[partials.length-1]];
   $("zoom").showModal();
 };
 options($("sessions"),state.sessions.map(v=>[v.id,v.specimen+" · "+v.operator+" · "+v.batch+" · "+v.id.slice(0,15)]),s?.id);
 const grid=node("div");grid.className="grid";Object.entries(state.photos).forEach(([key,label])=>{
 const row=node("div");row.className="photo";const name=picks[key];if(name){let im=node("img");im.alt=label+"原图";im.src="/photo/"+s.id+"/"+name;const open=()=>{$("full").src=im.src;$("zoom").showModal()};im.onclick=open;im.tabIndex=0;im.onkeydown=e=>{if(e.key==="Enter")open()};row.append(im)}
 row.append(node("strong",label));const b=node("button",name?"重拍":"拍摄");b.disabled=disabled;b.onclick=()=>action("photo",{slot:key});row.append(b);grid.append(row)});
 $("photos").replaceChildren(grid);$("count").textContent=Object.keys(state.photos).filter(k=>picks[k]).length+" / 6";
 const selected=$("slots").value;options($("slots"),Object.entries(state.clips).map(([k,v])=>[k,(picks["clip-"+k]?"✓ ":"")+v]),rec?.slot||selected);
 $("clipcount").textContent=Object.keys(state.clips).filter(k=>picks["clip-"+k]).length+" / "+Object.keys(state.clips).length;showGuide();}
 $("slots").disabled=!!rec||busy;$("seconds").disabled=!!rec||busy;
 $("record").disabled=busy||!s||(!state.camera&&!rec);$("record").textContent=rec?"结束并保存":"开始录像";
 $("timer").textContent=rec?"录像中 · 剩余 "+Math.max(0,Math.ceil(rec.seconds-rec.elapsed))+" 秒":"";
}
$("partial").onclick=()=>action("photo",{slot:"partial-"+crypto.randomUUID().replaceAll("-","")});
$("newForm").onclick=()=>{editing=!editing;render()};$("setup").onsubmit=e=>{e.preventDefault();action("new",Object.fromEntries(new FormData(e.target)))};
$("sessions").onchange=e=>action("resume",{id:e.target.value});$("record").onclick=()=>{if(state.recording)action("stop",{recording:state.recording.id});else if($("seconds").reportValidity())action("record",{slot:$("slots").value,seconds:Number($("seconds").value)})};
$("dismiss").onclick=()=>$("zoom").close();
async function poll(){try{if(!busy)await refresh()}catch(e){$("notice").textContent=e.message}setTimeout(poll,700)}
const preview = new LiveVideo($("live"), () => {
  $("live").hidden = !preview.online;
  $("offline").hidden = preview.online;
});
preview.onReconnect = () => !document.hidden;
function updatePreview() {
  if (document.hidden) preview.pause();
  else if (!preview.live) preview.start();
}
document.addEventListener("visibilitychange", updatePreview);
window.addEventListener("pagehide", () => preview.pause());
window.addEventListener("pageshow", updatePreview);
poll();
updatePreview();
