"""Save frame-aligned stages using the deployed split pipeline, never writing to the baseline."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/work')
sys.path.insert(0, str(ROOT / 'lowlatency'))
from split_locator import SplitLocator
from v7_predict import observe

def preview(image):
    small = cv2.resize(image, (720, 1280), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 89])[1], cv2.IMREAD_COLOR)

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.partial')
    part.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))
    part.replace(path)

def run(model, directory):
    clips = []
    for source in sorted((ROOT / 'field').glob('20261125-*/*/clip.json')):
        meta = json.loads(source.read_text())
        if meta['clip'] not in CLIPS: continue
        frames = meta['frames']
        mid = len(frames)//2
        clips.append((source.parent, meta, frames[mid:mid+1], frames[:mid]+frames[mid+1:]))
    if len(clips) != 11: raise ValueError('Missing hard-case clips')
    for pass_no in (2,3):
        for clip in clips:
            folder, meta = clip[:2]
            for frame in clip[pass_no]:
                seq = frame['seq']
                path = directory / (seq + '.json')
                if path.exists(): continue
                image = cv2.imread(str(folder / frame['file']))
                cv2.setRNGSeed(41)
                start = time.monotonic()
                work = model.prepare(int(seq), start, preview(image))
                elapsed = time.monotonic() - start
                boxes, raw = observe(work.prediction, model.slots)
                full = model.capture_full(image)
                write(path, dict(seq=seq, clip=meta['clip'], side=meta['side'], quick=work.quick.output,
                    full=full, boxes={model.slots[str(k)]['name']:v for k,v in boxes.items()},
                    raw={n:[*np.round(p,2).tolist(), round(c,4)] for values in raw.values() for n,(p,c) in values.items()},
                    quick_ms=round(elapsed*1000,2), total_ms=round(1000*(time.monotonic()-start),2)))
            print(meta['clip'], pass_no, flush=True)

CLIPS = ['7af48f8bd647','81ae78cb82c0','5be02bc3e3f7','78856c49e17d','f47561db53c4','2b48f11e60b6','a1dc92efc22b','b3e2713b26cd','7b6f0b90df63','3f92ec3c3174','4fc428514f92']

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('variant', choices=['baseline','rules','weights','both'])
    parser.add_argument('--weights', default=os.environ.get('SOARM_ENGINE','/work/lowlatency/engine/pose-fp32.engine'))
    args=parser.parse_args()
    cv2.setNumThreads(2)
    if args.variant in ('rules','both'):
        from candidate import Candidate
        model = Candidate(args.weights)
    else: model = SplitLocator(args.weights)
    run(model, Path('/trial/stages') / args.variant)
