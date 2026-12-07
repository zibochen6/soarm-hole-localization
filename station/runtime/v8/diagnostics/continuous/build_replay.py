"""Build a read-only, self-contained walkthrough from an isolated inspection database."""
from base64 import b64encode
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE))
from test_continuous_inspection import StationFixture, VERSIONS
from inspection_progress import CATALOG
from presence_pixels import roi

HERE = Path(__file__).resolve().parent
GUIDE = BASE.parents[2]/'workspace/soarm-screw-inspection/data-collection/presence-guides'


def data_url(raw, kind):
    return 'data:image/'+kind+';base64,'+b64encode(raw).decode()


def build(folder):
    fixture = StationFixture(folder)
    store = fixture.store
    pictures, points, patches = {},{},{}
    guide = json.loads((GUIDE/'collect-points.json').read_bytes())
    for side in 'LR':
        frame = cv2.imread(str(GUIDE/f'collect-{side}.jpg'))
        coords = guide[side]['points']
        for h,(x,y) in coords.items():
            patch,_,_ = roi(frame,(x*frame.shape[1]/450,y*frame.shape[0]/800),18)
            if patch is not None:
                patches[h] = patch
        points[side] = [dict(id=h,x=x,y=y) for h,(x,y) in coords.items()]
        display = cv2.resize(frame,(360,640),interpolation=cv2.INTER_AREA)
        pictures[side] = data_url(cv2.imencode('.jpg',display)[1].tobytes(),'jpeg')
    pictures['U'] = data_url((HERE/'empty-8173282.jpg').read_bytes(),'jpeg')
    points['U'] = []
    steps = []
    def snapshot(title, side):
        steps.append(dict(title=title,side=side,sheet=deepcopy(store.summary())))
    def votes(side,states):
        for _ in range(5):
            fixture.seq += 1
            fixture.clock += .15
            store.arrived(fixture.stream,fixture.seq,fixture.clock,side,False)
            token = store.token(fixture.stream,fixture.clock)
            store.record(token,fixture.stream,fixture.seq,fixture.clock,side,
                         [(h,VERSIONS[h],v,patches[h]) for h,v in states.items()])
    snapshot('空台等待','U')
    fixture.feed('L',6)
    store.configure(VERSIONS,True)
    votes('L',{h:'installed' for h in CATALOG['L']})
    snapshot('左面先到','L')
    fixture.feed('L',5,visible=False,occluded=True)
    fixture.feed('R',6)
    snapshot('遮挡后核对原件','R')
    fixture.verify_return('R')
    votes('R',{h:'missing' if h=='R17' else 'installed' for h in CATALOG['R']})
    snapshot('空孔阻止放行','R')
    votes('R',{'R17':'installed'})
    snapshot('补装后通过','R')
    fixture.feed('L',6,visible=False,empty=True)
    snapshot('旧件已移出','U')
    fixture.feed('R',6)
    votes('R',{h:'installed' for h in CATALOG['R']})
    snapshot('下一台右面先到','R')
    fixture.feed('L',6)
    fixture.verify_return('L')
    votes('L',{h:'installed' for h in CATALOG['L']})
    fixture.feed('L',6,visible=False,occluded=True)
    fixture.feed('R',6)
    snapshot('交接被遮住','R')
    assert store.phase=='handoff_hold'
    store.change(dict(action='confirm_changeover',piece=2,revision=store.state['revision']))
    fixture.feed('R',6)
    snapshot('确认后开始新件','R')
    fixture.feed('R',6,visible=False,empty=True)
    snapshot('未通过便取走','U')
    assert store.phase=='return_required' and store.state['id']==3
    media = {}
    for photo,pid,hole,raw in store.db.execute('SELECT id,piece,hole,jpeg FROM photos'):
        key='/api/inspection/photo?piece='+str(pid)+'&hole='+hole+'&photo='+str(photo)
        media[key]=data_url(raw,'png' if raw.startswith(b'\x89PNG') else 'jpeg')
    store.db.close()
    return dict(steps=steps,pictures=pictures,points=points,media=media)


def main():
    with tempfile.TemporaryDirectory() as folder:
        replay = build(folder)
    html=(BASE/'inspection.html').read_text()
    css=(BASE/'inspection.css').read_text()
    js=(BASE/'inspection.js').read_text()
    shim="""const replay=REPLAY_DATA; let index=0,meta=null,previousImage=null;
 const sel=document.getElementById('cases');
 replay.steps.forEach((s,i)=>sel.add(new Option(s.title,i)));
 function paint() {
   if (!meta) return;
   const g=document.getElementById('marks').getContext('2d');
   g.clearRect(0,0,450,800);g.font='bold 10px monospace';
   for(const p of meta.points){g.strokeStyle='#0d3438';g.lineWidth=3;g.beginPath();g.arc(p.x,p.y,4,0,Math.PI*2);g.stroke();g.strokeStyle='#83e8de';g.lineWidth=1.3;g.stroke();g.fillStyle='#a5fffb';g.strokeText(p.id,p.x+5,p.y-5);g.fillText(p.id,p.x+5,p.y-5);}
 }
 function selectStep(i) {
   index=i;sel.value=i;const s=replay.steps[i], side=s.side, image=new Image();
   meta={width:450,height:800,points:replay.points[side]};
   image.onload=()=>{if(index!==i)return;previousImage=image;document.getElementById('cam').getContext('2d').drawImage(image,0,0,450,800);paint();};
   image.src=replay.pictures[side];
   document.getElementById('side').textContent={L:'左面回放',R:'右面回放',U:'空台回放'}[side];
   document.getElementById('count').textContent='';
   window.inspectionRecording?.onChange?.();
 }
 window.inspectionRecording={
   photo:url=>replay.media[url],
   read(options){
     if(options?.method==='POST'){
       if(!['handoff_hold','identity_hold','return_required'].includes(replay.steps[index].sheet.workflow.phase))throw Error('当前没有交接或待核工件');
       selectStep(index+1);
     }
     return replay.steps[index].sheet;
   }
 };
 sel.onchange=()=>selectStep(Number(sel.value));selectStep(0);""".replace('REPLAY_DATA',json.dumps(replay,ensure_ascii=False,separators=(',',':')))
    html=html.replace('data-continuous>', 'data-continuous data-replay>')
    html=html.replace('<title>SOARM · 装配检查</title>','<title>SOARM · 连续检查流程回放</title>')
    head=html.index('<link rel="stylesheet"')
    html=html[:head]+'<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'; img-src data:"><style>'+css+' .replaybar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:0 0 16px;color:var(--amber)}select{font:inherit;max-width:100%}</style>'+html[html.index('</head>'):]
    toolbar='<div class="replaybar"><label for="cases">流程回放</label><select id="cases"></select><small>实拍参考画面 · 螺丝判定使用测试输入</small></div>'
    html=html.replace('</header>','</header>'+toolbar).replace('<div class="tools"><a href="/compare">同帧对照</a><button id="toggle" type="button">暂停</button></div>','')
    out=html.replace('</body>','<script>'+shim+'</script><script>'+js+'</script></body>')
    (HERE/'replay.html').write_text(out)
    print([(s['title'],s['sheet']['workflow']['phase']) for s in replay['steps']])

if __name__=='__main__':
    main()
