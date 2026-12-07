"""Replay paired live exposures against a private workpiece ledger; never modify the station."""
import argparse
from bisect import bisect_left
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from binary_trial import BinaryTrial
from continuous_inspection import ALL


def load(path, name):
    spec = spec_from_file_location(name,path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(folder, implementation, scores):
    scene = load(implementation/'station_scene.py','replay_scene')
    ledger = load(implementation/'continuous_inspection.py','replay_ledger')
    frames = json.loads((folder/'frames.json').read_bytes())
    seqs = [int(row['meta']['seq']) for row in frames]
    stamps = [row['t'] for row in frames]
    model = object.__new__(BinaryTrial)
    model.version = next((s['model'] for s in scores), 'replay')
    # Receivers polled JPEG and point packets independently. The exact native
    # anchor can be between sampled JPEGs. Interpolate its camera time only.
    clock = dict(zip(seqs,stamps))
    for row in frames:
        meta = row['meta']
        for pt in meta['points']:
            origin=int(pt.get('origin_seq',meta['keyframe']))
            i=bisect_left(seqs,origin)
            if origin not in clock and 0<i<len(seqs):
                clock[origin] = stamps[i-1] + (stamps[i]-stamps[i-1])*(origin-seqs[i-1])/(seqs[i]-seqs[i-1])
    selected = [s for s in scores if s['stream']==frames[0]['meta']['stream'] and stamps[0]<=s['stamp']<=stamps[-1]]
    log, native, at, si = [], [], stamps[0], 0
    with tempfile.TemporaryDirectory() as tmp, patch('time.monotonic',lambda:at):
        store=ledger.ContinuousProgress(tmp,binary_pilot=True)
        store.configure(dict.fromkeys(ALL,model.version),True)
        observer=scene.StationObserver(store,ROOT/'diagnostics/continuous/empty-station.png')
        for row in frames:
            at=row['t']; meta=row['meta']; jpeg=(folder/row['file']).read_bytes()
            observer.observe(meta,jpeg,at,clock)
            # For camera clips with captured native scores, report exact model
            # votes separately. This diagnostic never substitutes preview crops
            # for the full-resolution evidence photographs stored by production.
            while si<len(selected) and selected[si]['stamp']<=at:
                s=selected[si]; si+=1
                native.append(dict(seq=s['seq'],side=s['side'],owned=bool(store.token(s['stream'],s['stamp']) and store.side==s['side']),
                                   usable=sum(not h['review'] for h in s['holes'].values())))
            log.append(dict(seq=int(meta['seq']),t=round(at-stamps[0],3),side=meta['side'],
                            independent=observer.anchor,owner=store.owner,active=store.side if store.owner else None,
                            phase=store.phase,piece=store.piece_id()))
        events=store.db.execute('SELECT piece,phase,frame FROM cycle_events ORDER BY id').fetchall()
        store.db.close()
    return dict(frames=len(frames),first=seqs[0],last=seqs[-1],events=events,
                accepted={s:sum(r['active']==s for r in log) for s in 'LR'},native=native,log=log)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--baseline',type=Path);args=arg.parse_args()
    cv2.setNumThreads(1)
    path=HERE/'native-scores.jsonl'
    scores=[json.loads(l) for l in path.read_text().splitlines() if l.endswith('}')] if path.exists() else []
    results={}
    for f in sorted((HERE/'camera').glob('*/frames.json')):
        results[f.parent.name]={}
        for key,where in [('before',args.baseline),('after',ROOT)]:
            if where is None:continue
            run=replay(f.parent,where,scores);results[f.parent.name][key]=run
            print(f.parent.name,key,run['events'],run['accepted'],len(run['native']))
    (HERE/'turn-results.json').write_text(json.dumps(results,separators=(',',':')))
