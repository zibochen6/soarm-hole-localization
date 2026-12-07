"""Exercise live ownership and the ONNX-to-SQLite path on the actual 720x1280 camera recordings."""
from bisect import bisect_left
from pathlib import Path
import json,sys,tempfile
from unittest.mock import patch
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from binary_trial import BinaryTrial
from continuous_inspection import ALL,ContinuousProgress
from station_scene import StationObserver


def check(folder, model, minimum_interval):
    rows=json.loads((folder/'frames.json').read_bytes())
    stamps=[r['t'] for r in rows];seqs=[int(r['meta']['seq']) for r in rows]
    origins=dict(zip(seqs,stamps))
    for r in rows:
        meta=r['meta']
        for p in meta['points']:
            k=int(p.get('origin_seq',meta['keyframe']));i=bisect_left(seqs,k)
            if k not in origins and 0<i<len(rows):
                origins[k]=stamps[i-1]+(stamps[i]-stamps[i-1])*(k-seqs[i-1])/(seqs[i]-seqs[i-1])
    at=stamps[0];last_exposure=-1e8;consumed=set();new_side=folder.name[-1]
    with tempfile.TemporaryDirectory() as temp, patch('time.monotonic',lambda:at):
        db=ContinuousProgress(temp,binary_pilot=True)
        db.configure(dict.fromkeys(ALL,model.version),True)
        obs=StationObserver(db,ROOT/'diagnostics/continuous/empty-station.png')
        after=[]; snapshots=[]; previous={}
        for r in rows:
            at=r['t'];meta=r['meta'];jpg=(folder/r['file']).read_bytes();seq=int(meta['seq'])
            obs.observe(meta,jpg,at,origins)
            if not meta['points'] or not meta['keyframe'] or meta['keyframe'] in consumed or at-last_exposure<minimum_interval:continue
            consumed.add(meta['keyframe']);last_exposure=at
            token=db.token(meta['stream'],at)
            raw=cv2.imdecode(np.frombuffer(jpg,np.uint8),1)
            holes,patches=model.predict(raw,cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY),meta['points'],meta['side'])
            db.record(token,meta['stream'],seq,at,meta['side'],model.observations(holes,patches),holes)
            current={h:m['state'] for h,m in db.machine.items()}
            assert all(current[h]=='installed' for h,v in previous.items() if v=='installed')
            previous=current
            if meta['side']==new_side:
                record={h:v for h,v in current.items() if h.startswith(new_side) and v in ('installed','missing')}
                after.append(dict(seq=seq,t=round(at-stamps[0],3),results=record))
            snapshots.append(dict(seq=seq,t=round(at-stamps[0],3),side=meta['side'],owned=bool(token and db.side==meta['side'])))
        events=db.db.execute('SELECT DISTINCT piece,phase FROM cycle_events').fetchall()
        assert events==[(1,'inspecting')]
        result=dict(sampling='fresh paired camera JPEGs (720x1280), actual frozen ONNX and actual persisted evidence',frames=len(rows),
                    events=events,after=after,minimum_interval_s=minimum_interval,
                    first_stable=next((x for x in after if x['results']),None),
                    final_totals={s:sum(h[0]==s and v=='installed' for h,v in previous.items()) for s in 'LR'})
        db.db.close()
        return result

if __name__=='__main__':
    cv2.setNumThreads(1)
    model=BinaryTrial(ROOT.parent/'soarm-presence-binary/20261126-first')
    results={d.name:{kind:check(d,model,step) for kind,step in [('sampled',.65),('each_independent_anchor',0)]}
             for d in sorted((HERE/'camera').iterdir()) if (d/'frames.json').is_file()}
    (HERE/'video-ledger.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    for name,runs in results.items():
        for kind,r in runs.items():print(name,kind,r['final_totals'],r['first_stable'])
