import importlib.util, sys, json, time, cv2, numpy as np
from pathlib import Path
from types import SimpleNamespace
root=Path('/trial/diagnostics/checklist-faces')
sys.path[:0]=[str(root/'candidate'),'/trial']
from candidate_live import StationLocator, make_model, live
from dataclasses import replace
cv2.setNumThreads(2)
model=StationLocator(make_model('both'))
# Feed exactly the same model outputs and capture stamps to both station revisions.
spec=importlib.util.spec_from_file_location('station_rev2','/trial/candidate_live.py')
oldmodule=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldmodule)
class Measured:
 backend='replay'
 def __init__(self):
  self.groups=model.groups
 def prepare(self,*args,**kwargs):
  return replace(self.work,quick=replace(self.work.quick))
raw=Measured();base=oldmodule.StationLocator(raw);candidate=StationLocator(raw)
paths=sorted((root/'station-motion').glob('*.jpg'));start=int(paths[0].stem)
imgs=[cv2.imread(str(p)) for p in paths]
data={}
for step in (1,3):
 prev=new=None;rows=[]
 t0=time.monotonic()
 for idx,(p,im) in enumerate(zip(paths,imgs)):
  seq=int(p.stem);stamp=t0+(seq-start)/20
  if idx%step==0:
   cv2.setRNGSeed(41);raw.work=model.model.prepare(seq,stamp,im,continuous=True)
   prev=base.prepare(seq,stamp,im,continuous=True).quick
   new=candidate.prepare(seq,stamp,im,continuous=True).quick
  gray=cv2.cvtColor(cv2.resize(im,(450,800),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
  def displayed(anchor):
   pts=anchor.output['points'] if anchor.seq==seq else live.verified_transfer(anchor.gray,gray,anchor.output['points'])
   return sorted(p['id'] for p in pts)
  rows.append({'seq':seq,'before':displayed(prev),'after':displayed(new),'method':(new.output['points'] or [{}])[0].get('method')})
 data[str(step)]=rows;print('step',step,'frames',len(paths),'before_all',sum(len(p['before'])==5 for p in rows),'after_all',sum(len(p['after'])==5 for p in rows),'empty',sum(not p['after'] for p in rows),flush=True)
# Inject an independent acquisition loss after a real close-up anchor, then obscure
# one opening at a time, the whole plate, expire the anchor and reset the counter.
image=cv2.imread(str(root/'reported-close.jpg'));t=time.monotonic()
def covered(mask,delta,seq):
 candidate.jaw_anchor=None
 raw.work=model.model.prepare(100,t,image)
 acquired=candidate.prepare(100,t,image,continuous=True).quick
 original={p['id']:p for p in acquired.output['points']};assert len(original)==6
 im=image.copy()
 if mask=='all': im[:,:,:]=100
 elif mask:
  xy=(round(original[mask]['x']*im.shape[1]/450),round(original[mask]['y']*im.shape[0]/800)); cv2.circle(im,xy,25,(85,150,200),-1)
 g=cv2.cvtColor(cv2.resize(im,(450,800),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
 raw.work=replace(raw.work,quick=replace(raw.work.quick,gray=g,seq=seq,stamp=t+delta,output=dict(side='U',points=[],trace={},boxes={})))
 regular=candidate.jaws.recover
 try:
  candidate.jaws.recover=lambda im,out,gray:out
  got=candidate.prepare(seq,t+delta,im,continuous=True).quick.output['points']
 finally:candidate.jaws.recover=regular
 return got
data['masked']={}
for mask in ('R01','R02','R03','R04','R05','R06','all',None):
 result=covered(mask,.15,103); ids=[p['id'] for p in result]
 assert mask not in ids and (mask!='all' or not ids) and (mask is not None or len(ids)==6) and all(p['origin_seq']==100 for p in result), (mask,result)
 data['masked'][str(mask)]=ids
assert not covered(None,.45,109) and not covered(None,.2,99)
open('/tmp/soarm-close-motion.json','w').write(json.dumps(data))
