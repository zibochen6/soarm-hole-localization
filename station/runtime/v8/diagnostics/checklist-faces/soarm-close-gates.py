from pathlib import Path
import sys,time,json,cv2
root=Path('/trial/diagnostics/checklist-faces')
sys.path[:0]=[str(root/'candidate'),'/trial']
from candidate_live import station_model
from evaluate_trial import release
cv2.setNumThreads(2)
model=station_model()
part=Path('/tmp/soarm-close-gates');part.mkdir(exist_ok=True)
# Redirect this evaluator's output; the station never serves these test observations.
release.HERE=part
real={}
for p in sorted((root/'archive-field').glob('*.jpg'))[:8]:
 im=cv2.imread(str(p));cv2.setRNGSeed(41); out=model.prepare(int(p.stem),time.monotonic(),im).quick.output
 real[p.name]=out['points']
(part/'sequence.json').write_text(json.dumps(real))
print('archive',len(real),[p['id'] for p in next(iter(real.values()))],flush=True)
release.photos(model)
