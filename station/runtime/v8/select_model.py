"""Select checkpoints on restored validation photos and separate validation sessions. Blind is inaccessible here."""
import hashlib
import json
import math
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from probe import ROOT as V7, preview, write
from v7_predict import observe
from publish import score
TRIAL=Path('/trial')
def read(p):return json.loads(p.read_text())
def pool():
    rows=[]
    for r in read(V7/'lowlatency/data-manifest.json')['images']:
        if r['split']=='val':rows.append(('old34',V7/r['source']/r['file'],r['truth']))
    assert len(rows)==34
    for path in sorted((TRIAL/'independent').glob('*/clip.json')):
        d=read(path)
        if d['role']!='val':continue
        annotations=read(path.parent/'truth.json')
        ids=np.unique(np.linspace(0,len(annotations)-1,12).round().astype(int))
        for i in ids:
            r=annotations[i]
            rows.append(('independent-'+d['side'],path.parent/'native'/(r['seq']+'.jpg'),r['truth']))
    assert {s for s,_,_ in rows}=={'old34','independent-L','independent-R'}
    return [(s,cv2.resize(cv2.imread(str(p)),(450,800),interpolation=cv2.INTER_AREA),t) for s,p,t in rows]
def evaluate(net,rows,schema):
    parts={}
    for group,im,truth in rows:
        result=net.predict(im,imgsz=640,device=0,conf=.22,iou=.70,max_det=40,verbose=False)[0]
        boxes,raw=observe(result,schema)
        points=[(n,q.tolist()) for g in raw.values() for n,(q,c) in g.items() if c>=.55]
        hits,error,fp=score(truth,points);total=sum(v['state']=='visible' for v in truth.values())
        rec=parts.setdefault(group,dict(tp=0,visible=0,fp=0,errors=[]))
        rec['tp']+=len(hits);rec['visible']+=total;rec['fp']+=len(fp);rec['errors'].extend(error.values())
    for r in parts.values():
        r['f1']=2*r['tp']/(r['visible']+r['tp']+r['fp'])
        r['p90']=float(np.percentile(r.pop('errors'),90))
    return parts
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2)
    schema=read(V7/'lowlatency/schema.json')['classes'];rows=pool()
    roots=[TRIAL/'training/hardcases/weights',TRIAL/'training/hardcases-40/weights']
    files=[p for folder in roots if folder.is_dir() for p in [*sorted(folder.glob('epoch*.pt')),folder/'best.pt',folder/'last.pt']]
    values=[]
    for fp in files:
        if not fp.exists():continue
        result=evaluate(YOLO(str(fp),task='pose'),rows,schema)
        values.append(dict(checkpoint=str(fp.relative_to(TRIAL)),scores=result,macro_f1=float(np.mean([s['f1'] for s in result.values()]))))
        print(fp.name,round(values[-1]['macro_f1'],5),flush=True)
    best=max(values,key=lambda r:(r['macro_f1'],-r['scores']['old34']['p90']))
    # Export inference weights only even for periodic training checkpoints.
    network=YOLO(str(TRIAL/best['checkpoint']),task='pose')
    network.save(str(TRIAL/'best.pt'))
    from ultralytics.utils.torch_utils import strip_optimizer
    strip_optimizer(str(TRIAL/'best.pt'))
    digest=hashlib.sha256((TRIAL/'best.pt').read_bytes()).hexdigest()
    write(TRIAL/'selection.json',dict(sha256=digest,selected=best,validation=values,validation_frames=len(rows),criterion='equal mean of old34, independent-L and independent-R 5px raw-pose F1'))
if __name__=='__main__':main()
