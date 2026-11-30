"""Run cold comparisons and the original time-faithful 1069-frame release test using the live model."""
import argparse
import json
import os
from pathlib import Path
import time
import cv2
import torch
from probe import SplitLocator, preview, write
import live
import evaluate_release as release
from candidate import Candidate, combine_candidate

ROOT=Path('/trial')
def make_model(variant):
    weights='/trial/pose-fp32.engine' if variant in ('both','weights') else '/work/lowlatency/engine/pose-fp32.engine'
    if variant in ('both','rules'):
        live.combine=combine_candidate
        radius=ROOT/'radius.json'
        if radius.exists():os.environ['SOARM_RIM_RADIUS']=str(json.loads(radius.read_text())['chosen'])
        return Candidate(weights)
    return SplitLocator(weights)
def check_independent(model, folder, role):
    if role=='blind' and not (ROOT/'frozen.json').exists():return
    for source in sorted((ROOT/'independent').glob('*/clip.json')):
        meta=json.loads(source.read_text())
        if meta['role']!=role:continue
        data=[]
        for frame in meta['frames']:
            seq=frame['seq'];native=cv2.imread(str(source.parent/'native'/(seq+'.jpg')))
            cv2.setRNGSeed(41)
            tic=time.monotonic()
            quick=model.prepare(int(seq),tic,preview(native)).quick.output
            qtime=time.monotonic()
            full=model.capture_full(native)
            data.append(dict(seq=seq,side=meta['side'],quick=release.compact(quick),full=release.compact(full),quick_ms=1000*(qtime-tic),full_ms=1000*(time.monotonic()-qtime)))
        write(folder/(meta['session']+'.json'),data)
        print(meta['session'],len(data),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['baseline','rules','weights','both'])
    p.add_argument('modes',nargs='+',choices=['photos','archive','hard','val','blind','independent-playback'])
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2);release.ev.fixture_checks()
    model=make_model(a.variant)
    src=release.HERE;dst=ROOT/'metrics'/a.variant;dst.mkdir(exist_ok=True,parents=True)
    release.HERE=dst
    model.capture_full(release.ev.photo(next(r for r in release.ev.load(release.ROOT/'review/audit.json') if r['split']=='val')))
    for mode in a.modes:
        if mode=='photos':release.photos(model)
        elif mode in ('val','blind'):check_independent(model,dst,mode)
        else:
            from timed_playback import replay
            replay(model,dst,mode)
if __name__=='__main__':main()
