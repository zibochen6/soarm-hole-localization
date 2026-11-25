"use strict";
const $=id=>document.getElementById(id);
const palette=["#f6cc46","#83ea71","#62c8ff","#e39cff","#ffab66","#5ee7ce","#fc8185","#f59ed8","#ace777"];
const stateText={visible:"可见",occluded:"遮挡",out_of_frame:"出画",uncertain:"待确认"};
const stageText={region:"未检出区域框",keypoint:"无有效孔心候选",filter:"孔缘或同板规则",side:"朝向筛选",track:"跨帧跟踪撤标",shown:"已显示"};
const reasonText={reference:"参考点与当帧区域不符",material:"孔缘周围被遮挡",relative:"同板位移不一致"};
const modes={test:"51 张回归对比",video:"实拍回放",audit:"全部标注",catalog:"孔号底图",scores:"验收成绩"};
const get=async path=>{const r=await fetch(path,{cache:"no-store"});if(!r.ok)throw Error(path+" · "+r.status);return r.json()};
const activeId=id=>id!=="L27" && id!=="L28";
let audit=[],test=[],video=[],catalog=[],results={},gates={},groups={},active="test",rows=[],pos=0,timer=0;
const NS="http://www.w3.org/2000/svg";
function el(tag,attrs={},text=""){const e=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text)e.textContent=text;return e}
function theTruth(r){return active==="test"&&$("legacy").checked?{...r.truth,...r.original_truth}:r.truth||{}}
function sceneTitle(r){return r.scene==="8f88823d850b"?"右面停稳 · 冻结后新摆位":r.sceneName}
function groupOf(id){return groups[id]||""}
function allowed(id){return activeId(id)&&(!$("group").value||groupOf(id)===$("group").value)}
function match(t,p){return !!(t&&t.state==="visible"&&p&&Math.hypot(p.x-t.xy[0],p.y-t.xy[1])<=5)}
function indexed(out){return Object.fromEntries((out?.points||[]).map(p=>[p.id,p]))}
function losses(r){const t=theTruth(r),a=indexed(r.v6),b=indexed(r.v7);return Object.keys(t).filter(id=>allowed(id)&&match(t[id],a[id])&&!match(t[id],b[id]))}
function bin(r){if(r.yaw==null||r.pitch==null)return "unknown";const a=Math.max(Math.abs(r.yaw),Math.abs(r.pitch));return a<=10?"0":a<=20?"1":a<=30?"2":"outside"}
function stop(){clearTimeout(timer);timer=0;$("play").textContent="播放"}
function setMode(name){stop();active=name;pos=0;for(const b of $("tabs").children)b.setAttribute("aria-pressed",String(b.dataset.tab===name));$("scores").hidden=name!=="scores";$("catalog").hidden=name!=="catalog";$("viewer").hidden=["scores","catalog"].includes(name);$("filters").hidden=name==="scores";
$("angle").parentNode.hidden=name==="catalog";$("sceneLabel").hidden=name!=="video";$("lossLabel").hidden=!["test","video"].includes(name);$("legacyLabel").hidden=name!=="test";$("play").hidden=name!=="video";refresh()}
function refresh(){let source=active==="test"?test:active==="video"?video:audit;const group=$("group").value,side=$("side").value,angle=$("angle").value;
if(active==="catalog"){const list=catalog.filter(c=>(!side||c.id[0]===side)&&(!group||c.group===group));$("catalog").replaceChildren(...list.map(c=>{const b=document.createElement("button"),im=new Image;im.src=c.img;im.alt=c.group+" "+c.id;im.loading="lazy";b.append(im,document.createTextNode(c.id+" · #"+c.number));b.onclick=()=>{$("group").value=c.group;$("side").value=c.id[0];$("angle").value="";setMode("audit");pos=Math.max(0,rows.findIndex(r=>r.number===c.number));draw()};return b}));$("status").textContent=list.length+" 个孔号，每个底图可跳转到来源照片。";return}
if(active==="scores"){scorePage();return}
rows=source.filter(r=>(!side||r.side===side)&&(!angle||angle===bin(r))&&(!group||Object.values(theTruth(r)).some(t=>t.group===group)||r.v7?.boxes?.[group]||r.v6?.boxes?.[group])&&(active!=="video"||!$("scene").value||r.scene===$("scene").value)&&(!["test","video"].includes(active)||!$("loss").checked||losses(r).length));
pos=Math.min(pos,Math.max(0,rows.length-1));$("status").textContent=modes[active]+" · "+rows.length+" 张";draw()}
function symbol(svg,x,y,color,kind){const w=3.3,attrs={stroke:color,"stroke-width":1.1,fill:"none"};if(kind==="ring"){svg.append(el("circle",{cx:x,cy:y,r:3.1,...attrs}));return}
const d=kind==="miss"?`M${x-w} ${y-w} l${2*w} ${2*w} M${x-w} ${y+w} l${2*w} ${-2*w}`:`M${x-w} ${y} h${2*w} M${x} ${y-w} v${2*w}`;svg.append(el("path",{d,...attrs}))}
function displayBoxes(out) {
    const boxes = {...(out?.boxes || {})};
    const verified = {};
    for (const p of out?.points || []) {
        const group = groupOf(p.id);
        if (group && !boxes[group] && p.method === "measured-layout") (verified[group] ||= []).push(p);
    }
    for (const [group, points] of Object.entries(verified)) {
        if (points.length < 3) continue;
        const x = points.map(p => p.x), y = points.map(p => p.y);
        boxes[group] = {xyxy: [Math.max(0,Math.min(...x)-9),Math.max(0,Math.min(...y)-9),
            Math.min(450,Math.max(...x)+9),Math.min(800,Math.max(...y)+9)], pass:"rims"};
    }
    return boxes;
}
function pane(title,r,out,annotation=false){const block=document.createElement("div");block.className="pane";const h=document.createElement("h3");h.textContent=title;const svg=el("svg",{viewBox:"0 0 450 800",role:"img","aria-label":title});svg.append(el("image",{href:r.photo,width:450,height:800}));const truth=theTruth(r),pred=indexed(out),box=annotation?r.boxes:displayBoxes(out);
const color=id=>palette[(parseInt((groupOf(id)||"_G01").slice(-2),10)-1)%9];
if($("boxes").checked)for(const [n,v] of Object.entries(box||{})){if($("group").value&&n!==$("group").value)continue;const [x,y,X,Y]=v.xyxy||v,c=palette[Number(n.slice(-2))-1];svg.append(el("rect",{x,y,width:X-x,height:Y-y,fill:"none",stroke:c,"stroke-width":.9,"stroke-dasharray":v.pass==="rims"?"1 2":v.pass==="native-crop"?"3 1":"none"}));svg.append(el("text",{x:x+1,y:Math.max(8,y-1),fill:c,class:"boxname"},v.pass==="rims"?n+" 孔缘":n))}
for(const [id,t] of Object.entries(truth)){if(!allowed(id)||t.state!=="visible"||!t.xy)continue;const [x,y]=t.xy;
if(annotation){if(!$("truth").checked)continue;symbol(svg,x,y,color(id),"ring");if($("ids").checked)svg.append(el("text",{x:x+3,y:y-3,fill:color(id)},id));continue}
if($("truth").checked){const hit=match(t,pred[id]);symbol(svg,x,y,hit?"white":"#ff795f",hit?"truth":"miss");if(!hit&&$("ids").checked)svg.append(el("text",{x:x-3,y:y+7,fill:"#ff927b"},id))}}
for(const p of Object.values(pred)){if(!allowed(p.id))continue;const t=truth[p.id],c=(t&&t.state!=="uncertain"&&!match(t,p))?"#d982ff":color(p.id);
symbol(svg,p.x,p.y,c,"ring");if($("ids").checked)svg.append(el("text",{x:p.x+3,y:p.y-3,fill:c},p.id))}
if (r.number) {
    const source = audit.find(item => item.number===r.number);
    if(source){const a=document.createElement("a");a.href="native/"+String(r.number).padStart(3,"0")+source.file.slice(source.file.lastIndexOf(".")).toLowerCase();
        a.target="_blank";a.rel="noopener";a.textContent="查看原图";h.append(" · ",a)}
}
block.append(h,svg);return block}
function draw(){const r=rows[pos];$("pair").replaceChildren();$("traceRows").replaceChildren();$("empty").hidden=!!r;$("meta").textContent="";$("number").value=r?pos+1:"";$("number").max=rows.length;$("count").textContent="/ "+rows.length;$("prev").disabled=!r||pos===0;$("next").disabled=!r||pos===rows.length-1;$("pair").className="pair"+(active==="audit"?" single":"")+($("zoom").checked?" zoom":"");if(!r)return;
const label=(r.side==="L"?"左面":r.side==="R"?"右面":"朝向待定")+" · "+(r.sceneName?sceneTitle(r)+" · 帧 "+r.seq+" · "+r.t.toFixed(2)+" 秒":"照片 #"+r.number);
const lost=active!=="audit"?losses(r):[];$("meta").textContent=label+(bin(r)==="unknown"?" · 未测角":" · 水平 "+r.yaw+"° / 俯仰 "+r.pitch+"°")+(lost.length?" · 退步 "+lost.join("、"):"")+(active==="audit"&&r.split==="pending"?" · 待确认，训练已排除":"");
if(active==="audit")$("pair").append(pane("复核标注",r,null,true));else $("pair").append(pane("v6-l25-r2",r,r.v6),pane("v7 候选",r,r.v7));
const t=theTruth(r),names=new Set([...Object.keys(t),...Object.keys(indexed(r.v6)),...Object.keys(indexed(r.v7))]);for(const id of [...names].filter(allowed).sort()){const tr=document.createElement("tr");let arr=[id,stateText[t[id]?.state]||"本帧未标定"];
for(const out of [r.v6,r.v7]){const p=indexed(out)[id],detail=out?.trace?.[id];arr.push(p?(match(t[id],p)?"命中":t[id]?.state==="visible"?"孔心超差":t[id]?"已显示":"已显示，待核")+(detail?.method?" · "+detail.method:""):((stageText[detail?.stage]||"—")+(detail?.reason?" · "+(reasonText[detail.reason]||detail.reason):"")))}
for(const a of arr){const td=tr.insertCell();td.textContent=a}$("traceRows").append(tr)}}
function scorePage(){$("status").textContent=gates.eligible?"已通过上线验收":"候选尚未通过全部上线门槛";const sec=$("scores");sec.replaceChildren();const heading=document.createElement("h2");heading.textContent="固定 51 张历史回归";sec.append(heading);function table(head,data){const t=document.createElement("table");for(const row of [head,...data]){const tr=t.insertRow();for(const v of row)tr.insertCell().textContent=v}sec.append(t)}
const vals=k=>["v6","v7"].map(m=>results.models?.[m]?.scores.fixed[k]||{});const m=vals("common");const row=(n,k)=>[n,...m.map(v=>v[k]??"—")];table(["指标","v6","v7"],[["共同孔命中",...m.map(v=>v.tp+"/"+v.visible)],row("错号","wrong_id"),row("遮挡误报","occluded_fp"),row("出画误报","out_of_frame_fp"),...["L20-L21","R13-R17","L25"].map(k=>[k,...vals(k).map(v=>v.tp+"/"+v.visible)]),...["L26"].map(k=>{const v=results.models?.v7?.scores.reviewed[k]||{};return[k,"原版无孔号",v.tp+"/"+v.visible]})]);
function section(title){const h=document.createElement("h2");h.textContent=title;sec.append(h)}
function percent(x){return x==null?"待采或待标":(100*x).toFixed(1)+"%"}
section("有实测角度的独立盲测");
table(["朝向","角度","可见孔次","召回率","精确率","新增孔命中"],gates.angles.map(b=>[b.side,b.band+"°",b.visible,percent(b.recall),percent(b.precision),b.new.visible?b.new.tp+"/"+b.new.visible:"待采或待标"]));
const p=document.createElement("p");p.textContent=gates.note;sec.append(p);
section("未测角录像 · 停稳时整组同时命中");
table(["孔组","v6","v7"],Object.entries(gates.diagnostic.static).map(([k,v])=>[k,...["v6","v7"].map(m=>v[m]+"/"+v.frames+" · "+percent(v.frames?v[m]/v.frames:null))]));
const fresh=video.filter(r=>r.scene==="8f88823d850b"&&r.complete);
if(fresh.length){const n=fresh.reduce((a,r)=>a+Object.values(r.truth).filter(t=>t.state==="visible").length,0);
    const hits=m=>fresh.reduce((a,r)=>a+Object.entries(r.truth).filter(([id,t])=>match(t,indexed(r[m])[id])).length,0);
    const d=document.createElement("p");d.textContent="冻结后另采右面停稳 "+fresh.length+" 帧，共核对 "+n+" 个可见孔次。v6 命中 "+hits("v6")+" 个，v7 命中 "+hits("v7")+" 个。";sec.append(d)}
section("未测角录像 · 慢转时最长整组漏检");
table(["片段 / 孔组","已标定可计时帧","v6","v7"],gates.diagnostic.motion.map(v=>[v.scene+" / "+v.group,v.frames,v.v6.toFixed(2)+" 秒",v.v7.toFixed(2)+" 秒"]));
if(gates.latency){section("Jetson 实时 · 两路同时观测");const l=gates.latency;table(["指标","v6","v7"],[["独立显示帧","unique"],["画面更新 P50（毫秒）","updates_p50_ms"],["画面更新 P95（毫秒）","updates_p95_ms"],["定位锚帧滞后 P50（毫秒）","anchor_lag_p50_ms"]].map(([title,key])=>[title,...["v6","v7"].map(m=>l[m][key]??"未测得")]))}
}
for(const b of $("tabs").children)b.onclick=()=>setMode(b.dataset.tab);
for(const k of ["side","group","angle","loss","legacy","scene"])$(k).onchange=()=>{stop();pos=0;refresh()};
for(const k of ["boxes","truth","ids","zoom"])$(k).onchange=draw;
function advance(d){pos=Math.max(0,Math.min(rows.length-1,pos+d));draw()}
$("prev").onclick=()=>{stop();advance(-1)};$("next").onclick=()=>{stop();advance(1)};$("number").onchange=()=>{stop();pos=Math.min(rows.length-1,Math.max(0,Number($("number").value)-1||0));draw()};
$("play").onclick=()=>{if(timer){stop();return}if(!rows.length)return;if(pos===rows.length-1)pos=0;$("play").textContent="暂停";function tick(){if(pos>=rows.length-1){stop();return}const a=rows[pos].t,b=rows[pos+1].t;timer=setTimeout(()=>{advance(1);tick()},Math.max(45,Math.min(650,(b-a)*1000)))}tick()};
window.addEventListener("keydown",e=>{if(["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName)||$("viewer").hidden)return;if(["ArrowRight","ArrowLeft"].includes(e.key)){e.preventDefault();stop();advance(e.key==="ArrowRight"?1:-1)}});
function openLocation(){
    const q=new URLSearchParams(location.hash.slice(1));
    const mode=q.has("scene")?"video":q.has("photo")?"audit":q.has("scores")?"scores":"test";
    $("side").value=q.get("side")||"";$("group").value=q.get("group")||"";$("angle").value="";
    $("scene").value=q.get("scene")||"";$("loss").checked=q.get("regressions")==="1";
    setMode(mode);
    const id=Number(q.get("photo")||q.get("frame"));
    if(id && (mode==="test"||mode==="audit")){const i=rows.findIndex(r=>r.number===id);if(i>=0){pos=i;draw()}}
}
(async()=>{try{[audit,test,video,catalog,results,gates]=await Promise.all(["audit","regression","replay","catalog","results","acceptance"].map(x=>get(x+".json")));catalog=catalog.filter(c=>activeId(c.id));groups=Object.fromEntries(catalog.map(c=>[c.id,c.group]));for(const g of [...new Set(Object.values(groups))])$("group").add(new Option(g,g));$("scene").add(new Option("全部片段",""));for(const s of new Map(video.map(r=>[r.scene,sceneTitle(r)])))$("scene").add(new Option(s[1],s[0]));openLocation();window.addEventListener("hashchange",openLocation)}catch(e){$("status").textContent="数据加载失败 · "+e.message}})();
