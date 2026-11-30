"""Lock validation choice, rules and grouped data before any final blind evaluation."""
import hashlib
import json
from pathlib import Path
import shutil
from publish import save
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((ROOT/'selection.json').read_text())
restored=s['selected']['checkpoint']=='training/hardcases/weights/last.pt'
round19=ROOT/'round19'
if restored:
    saved=json.loads((round19/'selection.json').read_text())
    shutil.copyfile(round19/'best.pt',ROOT/'best.pt')
    s['sha256']=saved['sha256']
    s['engine_sha256']=saved['engine_sha256']
    if digest(ROOT/'pose-fp32.engine')!=s['engine_sha256']:raise ValueError('19th epoch engine changed')
else:
    for name in ('stages','metrics'):
        folder=round19/name
        folder.mkdir(exist_ok=True)
        for tag in ('weights','both'):
            src=ROOT/name/tag
            if src.is_dir():src.rename(folder/tag)
save(ROOT/'selection.json',s)
save(ROOT/'frozen.json',dict(weights=s['sha256'],checkpoint=s['selected']['checkpoint'],data=digest(ROOT/'field-training/manifest.json'),training_manifest=digest(ROOT/'dataset-manifest.json'),
  radius=json.loads((ROOT/'radius.json').read_text())['chosen'],files={n:digest(ROOT/n) for n in ('candidate.py','rim.py','layouts.json','schema.json','timed_playback.py','evaluate_trial.py')},
  use_19th_epoch=restored,training_role='train',selection_role='val'))
print('using 19th epoch',restored,'checkpoint',s['selected']['checkpoint'],flush=True)
