"""Use archived operator-labelled observations in a disposable candidate ledger."""
import json
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, '/trial')
from binary_trial import BinaryTrial
from continuous_inspection import ALL, CATALOG, ContinuousProgress
cv2.setNumThreads(2)

qa = Path(__file__).resolve().parent
model = BinaryTrial(Path('/trial/binary-candidate'))
stream = 'archived-challenge'
tile = np.full((32, 32, 3), 128, np.uint8)
clock = [100.]
def record(store, side, seq, stamp, holes, patches, selection=None):
    clock[0] = stamp
    assert store.arrived(stream, seq, stamp, side, False)
    token = store.token(stream, stamp)
    assert store.record(token, stream, seq, stamp, side, model.observations(holes, patches), holes, selection)

def replay(hole, frames, mixed, seed_others=True):
    with tempfile.TemporaryDirectory() as folder, patch('time.monotonic', side_effect=lambda: clock[0]):
        clock[0] = 100.
        store = ContinuousProgress(folder, binary_pilot=True)
        with closing(store.db):
            store.configure(dict.fromkeys(ALL, model.version), True)
            store.interrupt(stream)
            if seed_others:
                for side in [s for s in 'LR' if s != hole[0]] + [hole[0]]:
                    raw = {h: dict(state='installed', review=False, confidence=.999, reason='') for h in CATALOG[side] if h != hole}
                    for seq in range(1, 5):
                        record(store, side, seq+int(side==hole[0])*5, clock[0]+.26, raw, dict.fromkeys(raw,tile))
                assert sum(m['state']=='installed' for m in store.effective().values())==52
            base = frames[0][1]
            initial = clock[0]+.3
            trace = []
            for i, (seq, stamp, row, img) in enumerate(frames):
                record(store, hole[0], seq, initial+stamp-base, {hole:row}, {hole:img}, {hole} if mixed and i%4 else None)
                trace.append(store.effective().get(hole,{}).get('state'))
            evidence = store.db.execute('SELECT state,frame FROM machine_evidence WHERE hole=? ORDER BY id',(hole,)).fetchall()
            return dict(final=trace[-1],ever_green='installed' in trace,
                        pass_events=store.db.execute("SELECT count(*) FROM cycle_events WHERE phase='passed'").fetchone()[0],
                        evidence=evidence)

def operator_field():
    frames=[]
    for f in sorted((qa/'field').glob('*.json')):
        d=json.loads(f.read_bytes()); assert d['expected']['R17']=='missing' and d['truth_source']=='operator current workpiece'
        r=d['holes']['R17']; im=cv2.imread(str(f.with_suffix('.jpg')));x,y=round(r['x']),round(r['y'])
        frames.append((int(d['seq']),d['stamp'],r,im[y-12:y+13,x-12:x+13]))
    assert len(frames)==5
    outcome={k:replay('R17',frames,k=='full_and_fast') for k in ('full','full_and_fast')}
    assert all(o['final']=='missing' and not o['ever_green'] and not o['pass_events'] for o in outcome.values())
    return dict(hole='R17',sample='operator current workpiece',source='archived native model outputs and matching preview crops; other 52 holes seeded installed',frame_ids=[f[0] for f in frames],votes=[f[2]['state'] if not f[2]['review'] else 'unclear' for f in frames],outcomes=outcome)

def current_model_pixels():
    directory = qa/'native'
    votes={}
    for f in sorted(directory.glob('*-R17.png')):
        meta=json.loads(f.with_name(f.name.split('-')[0]+'.json').read_bytes())
        point=next(p for p in meta['points'] if p['id']=='R17')
        img=cv2.imread(str(f))
        probs=model.probabilities([img],['R17'])[0]; state=model.config['classes'][int(probs.argmax())]
        reason=point.get('quality','') or model.views.reason('R17',img,state)
        votes[meta['seq']]='unclear' if reason or probs.max()<model.config['review_below'] else state
    assert len(votes)==14 and 'installed' not in votes.values()
    return dict(source='archived native R17 crops; state recorded on the separate operator-labelled right-side series',counts=dict(Counter(votes.values())),votes=votes)

def empty_rounds(score_current):
    predictions = json.loads((qa/'held-out.json').read_bytes())
    groups=defaultdict(list)
    with ZipFile(qa/'dataset.zip') as z:
        samples={s['id']:s for s in json.loads(z.read('manifest.json'))['samples']}
        by_hole = defaultdict(list)
        for a in predictions:
            if a['truth']!='missing':
                continue
            s=samples[a['id']]; img=cv2.imdecode(np.frombuffer(z.read('crops/'+s['file']),np.uint8),cv2.IMREAD_COLOR)
            by_hole[a['hole']].append((a,s,img))
        for hole, clips in by_hole.items():
          scores = (model.probabilities([c[2] for c in clips], [hole]*len(clips))
                    if score_current else [None]*len(clips))
          for (a,s,img), probs in zip(clips,scores):
            a = dict(a)
            if probs is not None:
                a.update(predicted=model.config['classes'][int(probs.argmax())],confidence=float(probs.max()),
                         review=probs.max()<model.config['review_below'])
            reason=s['reason'] or model.views.reason(a['hole'],img,a['predicted'])
            row=dict(state=a['predicted'],review=a['review'] or bool(reason),confidence=a['confidence'],reason=reason,
                     x=(s['x']+.5)*450/s['width']-.5,y=(s['y']+.5)*800/s['height']-.5)
            groups[(a['hole'], a['round_id'])].append((int(s['seq']),s['created'],row,img))
    rounds=[]
    for (hole, group), frames in sorted(groups.items()):
        frames.sort(key=lambda f:f[1])
        runs={k:replay(hole,frames,k=='full_and_fast') for k in ('full','full_and_fast')}
        rounds.append(dict(hole=hole,group=group,n=len(frames),runs=runs))
    return dict(source=('current ONNX on training-overlapping archived crops' if score_current else 'archived out-of-fold scores') + '; original timestamps, synthetic 52 installed, no localization replay',n=sum(r['n'] for r in rounds),rounds=rounds)

if __name__=='__main__':
    assert model.field_trial_votes
    result=dict(model=model.version,field=operator_field(),native=current_model_pixels(),
                historical=empty_rounds(False),current=empty_rounds(True))
    print(json.dumps(result,ensure_ascii=False))
    for series in (result['historical'],result['current']):
        assert series['n']==1145 and len(series['rounds'])==19
        assert not any(run['pass_events'] or run['ever_green']
                       for group in series['rounds'] for run in group['runs'].values())
