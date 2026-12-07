"""Create an offline, self-contained same-frame comparison for the operator station."""
import base64
import json
from pathlib import Path
import cv2

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'turn-results.json').read_bytes())
screws=json.loads((HERE/'screw-results.json').read_bytes())
def media(path, width):
    image=cv2.imread(str(path))
    resized=cv2.resize(image,(width,round(width*image.shape[0]/image.shape[1])),interpolation=cv2.INTER_AREA if image.shape[1]>width else cv2.INTER_LINEAR)
    return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',resized,[cv2.IMWRITE_JPEG_QUALITY,87])[1]).decode()
def state(row):
    if row['phase'] in ('identity_hold','return_required','handoff_hold'): return '暂停记入，核对工件'
    if row['active']: return ('左面' if row['active']=='L' else '右面')+'可记入当前工件'
    return '等待可靠孔位'
clips={}
for name,pair in data.items():
    folder=HERE/'camera'/name
    after=pair['after']['log']; before=pair['before']['log']
    first=next(i for i,r in enumerate(after) if r['active']==name[-1])
    indices=sorted(set(max(0,min(len(after)-1,first+n)) for n in (-44,-18,-10,-5,0,6,14,28)))
    clips[name]=[dict(seq=after[i]['seq'],time=after[i]['t'],new=state(after[i]),old=state(before[i]),
                      image=media(folder/(str(after[i]['seq'])+'.jpg'),320)) for i in indices]
old=HERE.parents[1]/'diagnostics/binary-pilot'
proofs=[('L20 · 实物为空孔',old/'L20-evidence.png'),('L20 · 实物补装后，孔底被挡',old/'post-repair/L20-native-crop.png'),
        ('L20 · 本次确认已装的原帧',next(iter(sorted((HERE/'native').glob('*-L20.png')))))]
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOARM · 翻面实拍对照</title><style>*{box-sizing:border-box}body{margin:0;background:#10191b;color:#e9f4ef;font:16px/1.55 system-ui,sans-serif}main{max-width:940px;margin:auto;padding:24px}a{color:#a4dfd0}h1{font-size:28px}section{margin:22px 0;padding:16px 20px;border:1px solid #375352;border-radius:10px}h2{font-size:20px;margin:0 0 8px}p{color:#bfceca}.frame{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap}#arm{width:min(220px,100%);border-radius:6px}.after{color:#a5e3c2}.before{color:#efd299}input{width:100%;accent-color:#96ddca}button{background:#203134;color:#e5f3eb;border:1px solid #52706d;padding:7px 15px;border-radius:5px;cursor:pointer}button[aria-pressed=true]{background:#9ad4c4;color:#152323}figure{margin:0}figcaption{font-size:14px}.crops{display:flex;gap:15px;flex-wrap:wrap}.crops img{width:95px;height:95px;border-radius:8px}small{color:#bdd0ca}</style>
<main><a href="/">返回实时检查</a><h1>翻面实拍对照</h1><p>同一相机帧送入升级前后的工件识别程序。两段录像各自从空白工件库开始回放。</p>
<section><h2>翻面时能否继续记录</h2><p><button data-clip="L-R">左翻右</button> <button data-clip="R-L">右翻左</button></p><div class="frame"><img id="arm" alt="现场相机原画面"><div><strong id="seq"></strong><p class="before" id="old"></p><p class="after" id="fresh"></p><label for="slider">查看前后帧</label><input id="slider" type="range" min="0" step="1"><small id="time"></small></div></div></section>
<section><h2>同一孔号在不同角度的实物对照</h2><div class="crops">PROOFS</div><p>左侧两张的实物状态相反，当前取景里都只看见孔壁。试运行在这个角度提示复看。本次左翻回位后，13 张独立 L20 原图均判已装。</p></section></main>
<script>const clips=CLIPS;let clip;const get=id=>document.getElementById(id);function draw(){const f=clip[Number(get('slider').value)];get('arm').src=f.image;get('seq').textContent='相机帧 #'+f.seq;get('time').textContent='录像第 '+f.time.toFixed(2)+' 秒';get('old').textContent='升级前 · '+f.old;get('fresh').textContent='升级后 · '+f.new;}
function choose(name){clip=clips[name];document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.clip===name)));get('slider').max=clip.length-1;get('slider').value=clip.findIndex(f=>f.old!==f.new && f.old.includes('暂停'));draw();}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>choose(b.dataset.clip));get('slider').oninput=draw;choose('L-R');</script></html>'''
html=html.replace('PROOFS',''.join('<figure><img alt="'+title+'" src="'+media(path,115)+'"><figcaption>'+title+'</figcaption></figure>' for title,path in proofs)).replace('CLIPS',json.dumps(clips,ensure_ascii=False,separators=(',',':')))
(HERE/'index.html').write_text(html)
