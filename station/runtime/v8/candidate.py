"""Trial locator. All positions are measured on the current camera frame in 450 x 800 coordinates."""
import json
import math
import os
from pathlib import Path

import numpy as np

from split_locator import Observation, SplitLocator, combine
from v7_predict import observe
from rim import add_rims, fit_center

ROOT = Path(__file__).resolve().parent

def ungroup(raw):
    return {n:[float(xy[0]),float(xy[1]),confidence] for group in raw.values() for n,(xy,confidence) in group.items()}

def center_of_box(box):
    x,y,X,Y=box['xyxy']
    return complex((x+X)/2,(y+Y)/2)

class Candidate(SplitLocator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.examples=json.loads((ROOT/'layouts.json').read_text())
        selection=ROOT/'radius.json'
        radius=json.loads(selection.read_text())['chosen'] if selection.is_file() else 9
        self.radius=float(os.environ.get('SOARM_RIM_RADIUS',radius))
        self.crop_job=None

    def prepare(self,*args,**kwargs):
        work=super().prepare(*args,**kwargs)
        _,raw=observe(work.prediction,self.slots)
        out=add_rims(work.native,work.quick.output,self.slots,ungroup(raw),self.radius)
        work.quick.output=out
        side=out['side']
        if side in ('L','R'):
            present={p['id'] for p in out['points']}
            work.missing=frozenset(n for n in self.groups if n.startswith(side) and n not in present)
        for p in out['points']:
            out['trace'].setdefault(p['id'],{}).update(stage='shown',method=p['method'])
        return work

    def predict(self,image):
        # detailed() holds full_lock. Its legacy code requests the whole arm, then optional plate crops.
        job=self.crop_job
        if job is None:return super().predict(image)
        if job['whole'] is None:
            job['whole']=super().predict(image)
            return job['whole']
        if job['used']:return job['whole'].new()
        job['used']=True
        return self.run_pose(image,urgent=False)

    def project(self,side,name,boxes):
        if name in boxes and boxes[name]['confidence']>=.4:return center_of_box(boxes[name])
        current={g:center_of_box(b) for g,b in boxes.items() if g.startswith(side) and b['confidence']>=.55}
        best=None
        for template in self.examples[side]:
            shared=sorted(current.keys()&template.keys())
            if name not in template or len(shared)<3:continue
            a=np.array([complex(*template[g]) for g in shared]); b=np.array([current[g] for g in shared])
            near=complex(*template[name]); w=1/(35+np.abs(near-a))
            w/=w.sum()
            A=np.sum(w*a);B=np.sum(w*b);d=np.sum(w*np.abs(a-A)**2)
            if d<100:continue
            transform=np.sum(w*np.conj(a-A)*(b-B))/d
            if not .48<abs(transform)<1.8:continue
            residual=np.sum(w*np.abs((a-A)*transform+B-b))
            if best is None or residual<best[0]:best=(residual,(near-A)*transform+B)
        return best[1] if best is not None and best[0]<23 else None

    def supplementary_crop(self,native,out):
        side=out['side'];present={p['id'] for p in out['points']}
        if side not in ('L','R') or len(present)<3:return
        options=[]
        for cid,g in self.slots.items():
            name=g['name'];names=set(filter(None,g['slots']))
            if not name.startswith(side) or len(names)<2 or names<=present:continue
            options.append((len(names&present)/len(names),-len(names),int(cid),name,names))
        for _,__,cid,name,names in sorted(options):
            target=self.project(side,name,out['boxes'])
            if target is None:continue
            xy=np.array([target.real,target.imag]); bounds=np.r_[np.maximum([0,0],xy-[91,96]),np.minimum([450,800],xy+[91,96])]
            scale=native.shape[1]/450
            x,y,X,Y=np.rint(scale*bounds).astype(int)
            if min(X-x,Y-y)<35*scale:continue
            self.crop_job['used']=True
            tile=self.run_pose(native[y:Y,x:X],urgent=False)
            boxes,groups=observe(tile,self.slots,shift=(x/scale,y/scale),multiplier=1/scale)
            out.setdefault('windows',{})[name]=bounds.round(1).tolist()
            if cid not in boxes or boxes[cid]['confidence']<.54:break
            raw=ungroup({cid:groups[cid]})
            verified={}
            for n,(px,py,conf) in raw.items():
                if conf<.77:continue
                center=fit_center(native,(px,py),4.5)
                if center is not None:verified[n]=center
            if len(verified)<2 or any(len([o for o,q in verified.items() if math.dist(q,p)<5.8])>1 for p in verified.values()):break
            if any(math.dist(p,[q['x'],q['y']])>5 for n,p in verified.items() for q in out['points'] if q['id']==n):break
            out['boxes'][name]={**boxes[cid],'pass':'native-crop'}
            for n,p in verified.items():
                if n in present or any(math.dist(p,(q['x'],q['y']))<5.8 for q in out['points']):continue
                out['points'].append(dict(id=n,x=round(float(p[0]),2),y=round(float(p[1]),2),method='context-rim'))
                out['trace'][n]=dict(stage='shown',method='context-rim',raw_xy=raw[n][:2],confidence=raw[n][2])
            out['points'].sort(key=lambda p:p['id'])
            break

    def detailed(self,native,ref=None,rule='full'):
        self.crop_job={'whole':None,'used':False}
        try:
            out=super().detailed(native,ref,rule)
            raw={n:[*t['raw_xy'],t['confidence']] for n,t in out['trace'].items() if 'raw_xy' in t}
            out=add_rims(native,out,self.slots,raw,self.radius)
            if not self.crop_job['used']:self.supplementary_crop(native,out)
            out['local_passes']=int(self.crop_job['used'])
            return out
        finally:self.crop_job=None

def combine_candidate(quick,refined,groups):
    if refined is None or quick.seq!=refined.seq:return combine(quick,refined,groups)
    if quick.output['side']=='U':return refined
    if refined.output['side']!=quick.output['side']:return quick
    picked={p['id']:p for p in refined.output['points']}
    for p in quick.output['points']:
        if p['id'] not in picked and all(math.dist((p['x'],p['y']),(q['x'],q['y']))>=5.8 for q in picked.values()):
            picked[p['id']]=p
    return Observation(quick.seq,quick.stamp,quick.gray,{**quick.output,'points':sorted(picked.values(),key=lambda p:p['id'])})
