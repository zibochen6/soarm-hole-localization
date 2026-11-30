"""Validate R12's image-space search radius before scoring the test or blind rounds."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from probe import preview,write
from evaluate_trial import make_model,release
from rim import add_rims
from v7_predict import observe
from candidate import ungroup
from publish import score
ROOT=Path('/trial')
def main():
    model=make_model('baseline')
    rows=[(release.ev.photo(r),r['truth']) for r in release.ev.load(release.ROOT/'review/audit.json') if r.get('original_split')=='val' and r['side']=='R']
    for path in sorted((ROOT/'independent').glob('*/clip.json')):
        d=json.loads(path.read_text())
        if (d['role'],d['side'])!=('val','R'):continue
        ann=json.loads((path.parent/'truth.json').read_text())
        for i in np.linspace(0,len(ann)-1,24).round().astype(int):
            r=ann[i]
            rows.append((cv2.imread(str(path.parent/'native'/(r['seq']+'.jpg'))),r['truth']))
    scores={radius:{'hit':0,'visible':0,'fp':0,'errors':[]} for radius in (6,9,12)}
    for i,(im,truth) in enumerate(rows):
        work=model.prepare(i,time.monotonic(),preview(im));_,raw=observe(work.prediction,model.slots)
        for r,s in scores.items():
            out=add_rims(work.native,work.quick.output,model.slots,ungroup(raw),r)
            p=[(q['id'],[q['x'],q['y']]) for q in out['points'] if q['id']=='R12']
            hits,err,fp=score({'R12':truth['R12']},p)
            s['hit']+=len(hits);s['visible']+=truth['R12']['state']=='visible';s['fp']+=len(fp);s['errors']+=list(err.values())
    for s in scores.values():s['p90']=round(float(np.percentile(s.pop('errors'),90)),4)
    # If statistically indistinguishable, retain the 9-pixel preset rather than fitting noise.
    chosen=max(scores,key=lambda r:(scores[r]['hit']-scores[r]['fp'],-scores[r]['p90'],-abs(r-9)))
    write(ROOT/'radius.json',dict(chosen=chosen,rows=len(rows),scores=scores))
    print(chosen,scores,flush=True)
if __name__=='__main__':main()
