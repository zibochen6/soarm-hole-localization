import importlib.util, sys, time,json
from pathlib import Path
base=Path('/trial/diagnostics/checklist-faces')
stage=base/'candidate'
sys.path[:0]=[str(stage),'/trial']
from candidate_live import StationLocator, make_model
import cv2
spec=importlib.util.spec_from_file_location('old_jaws',base/'before-jaw-close/jaw_recovery.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
old=prev.JawRecovery()
model=StationLocator(make_model('both'))
cv2.setNumThreads(2)
files=sorted(base.glob('*.jpg'))+sorted(Path('/trial/diagnostics/gripper-front').glob('*.jpg'))
files=[p for p in files if not p.stem.startswith('jaw-compare')]
data={}
for i,p in enumerate(files):
 image=cv2.imread(str(p));cv2.setRNGSeed(41)
 work=model.model.prepare(i+1,time.monotonic(),image)
 obs=work.quick
 t=time.monotonic()
 before=old.recover(image,obs.output,obs.gray)
 after=model.jaws.recover(image,obs.output,obs.gray)
 data[p.name]={'raw_side':obs.output['side'],'boxes':list(obs.output['boxes']),'before':[x['id'] for x in before['points']],'side':after['side'],'points':after['points']}
 if p.stem in ('reported-close','turn-7301004','hand-7306271','turn-7301108'):
  full=model.capture_full(cv2.resize(image,(720,1280),interpolation=cv2.INTER_AREA) if image.shape[0]*9 != image.shape[1]*16 else image);data[p.name]['full']=[x['id'] for x in full['points']]
open('/tmp/soarm-close-proof.json','w').write(json.dumps(data))
print('complete',len(data),[(n, v['before'],[q['id'] for q in v['points']]) for n,v in data.items() if 'full' in v])
