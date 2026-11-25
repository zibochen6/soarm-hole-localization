"""One pose model, with an interactive first pass and an on-demand full resolution refinement."""
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'runtime'), os.environ.get('SOARM_PILOT', '/pilot'), str(ROOT)]
from guard import GuardedPilot, filtered
from live_predict import center_near
from track import follow
from pose_backend import OrinPosePredictor
from v7_predict import SIZE, observe, ellipse_center, plastic


@dataclass
class Observation:
    seq: int
    stamp: float
    gray: np.ndarray
    output: dict
    probe: np.ndarray | None = None


@dataclass
class Work:
    native: np.ndarray
    small: np.ndarray
    prediction: object
    quick: Observation
    missing: frozenset
    pose_ms: float


class SplitLocator(GuardedPilot):
    def __init__(self, weights=None, device=0):
        super().__init__(weights or ROOT / 'best.pt', ROOT / 'schema.json', device=device)
        self.backend = Path(weights or ROOT / 'best.pt').name
        self.rule = json.loads((ROOT / 'selection.json').read_text())['rule']
        self.gpu = threading.Condition()
        self.busy = False
        self.urgent = 0
        self.full_lock = threading.Lock()
        self.full_timings = None
        self.pixel_reference = None
        self.cached_whole = None
        self.engine = str(weights or '').endswith('.engine')
        if self.engine:
            self.pose.task = 'pose'
            self.pose.overrides['task'] = 'pose'

        preview = os.environ.get('SOARM_PREVIEW_ENGINE') if self.engine else None
        self.preview = YOLO(preview, task='pose') if preview else self.pose
        if preview:
            self.preview.task = 'pose'
            self.preview.overrides['task'] = 'pose'
        self.preview_backend = Path(preview).name if preview else self.backend

    def run_pose(self, image, urgent):
        waiting = time.monotonic()
        with self.gpu:
            if urgent:
                self.urgent += 1
            try:
                self.gpu.wait_for(lambda: not self.busy and (urgent or not self.urgent))
                self.busy = True
            finally:
                if urgent:
                    self.urgent -= 1
        acquired = time.monotonic()
        try:
            predictor = self.preview if urgent else self.pose
            result = predictor.predict(image, device=self.device, imgsz=640, conf=.22, iou=.70,
                                       max_det=40, half=False, predictor=OrinPosePredictor if self.engine else None, verbose=False)[0]
            # Copy the small detection tensors once, before another thread enters the GPU.
            return result.cpu()
        finally:
            if not urgent and self.full_timings is not None:
                self.full_timings['gpu_wait_ms'] += 1000 * (acquired - waiting)
                self.full_timings['full_pose_ms'] += 1000 * (time.monotonic() - acquired)
            with self.gpu:
                self.busy = False
                self.gpu.notify_all()

    def predict(self, image):
        # The frozen v7 refinement calls predict on the whole image first, then on missing boards.
        # Reuse only the exact whole-image result from this job. Captures use the same full_lock.
        cached = self.cached_whole
        self.cached_whole = None
        if cached is not None and image.shape == cached.small.shape and np.array_equal(image, cached.small):
            return cached.prediction
        return self.run_pose(image, urgent=False)

    def prepare(self, seq, stamp, native, *, continuous=False, planes=None, inference=None):
        if planes is None:
            small = cv2.resize(native, SIZE, interpolation=cv2.INTER_AREA) if native.shape[1] != SIZE[0] else native
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            small, gray = planes
        if inference is None:
            started = time.monotonic()
            prediction = self.run_pose(small, urgent=True)
            pose_ms = 1000 * (time.monotonic() - started)
        else:
            prediction, pose_ms = inference
        boxes, raw = observe(prediction, self.slots)
        # The first pass only measures the pixels around actual model slots. Board searches
        # and reference feature matching run in refine(), where they cannot hold up a new anchor.
        votes = {s:sum(b['confidence'] for k,b in boxes.items() if (k < 9) == (s == 'L') and b['confidence'] >= .45) for s in 'LR'}
        side = max(votes, key=votes.get)
        other = 'R' if side == 'L' else 'L'
        if votes[side] < 1.25 or votes[other] >= .65*votes[side]:
            side = 'U'
        # If a freshly predicted slot agrees with a directly measured center on an unchanged
        # patch, that center already has current-image evidence. Always reacquire after 0.8s.
        cached = {}
        origin = self.pixel_reference if continuous else None
        if origin and origin.output['side']==side and origin.seq<seq and 0<stamp-origin.stamp<=.8:
            old_points=origin.output['points']
            stable=stationary_centers(origin.gray,gray,old_points)
            cached={p['id']:p for p,ok in zip(old_points,stable) if ok}
        else:
            origin=None
        points = {}
        missing = set()
        trace = {}
        for cid, box in boxes.items():
            if side not in ('L','R') or (cid < 9) != (side == 'L') or box['confidence'] < .35:
                continue
            group = self.slots[str(cid)]
            measured = {}
            for name, (xy, confidence) in raw[cid].items():
                trace[name] = dict(raw_xy=xy.tolist(), confidence=confidence, stage='filter')
                if confidence < .55: continue
                old=cached.get(name)
                if old is not None and math.dist(xy,(old['x'],old['y']))<=3.3:
                    measured[name]=dict(old,method='pixel-and-model')
                    continue
                center = center_near(gray, *xy)
                method = 'model'
                if center is None and confidence >= .76 and box['confidence'] >= .45:
                    center = ellipse_center(native, xy, native.shape[1]/SIZE[0], small)
                    method = 'native-rim'
                if center is not None:
                    measured[name] = dict(id=name, x=round(float(center[0]),2), y=round(float(center[1]),2), method=method)
            slots = [n for n in group['slots'] if n]
            if len(measured) >= 2 or len(slots) <= 2:
                for n,p in measured.items():
                    if p['method'] == 'native-rim' and len(measured) < 2 and raw[cid][n][1] < .9: continue
                    if all(math.dist((p['x'],p['y']),(q['x'],q['y'])) >= 5.8 for q in points.values()):
                        points[n] = p
            missing.update(set(slots) - points.keys())
        priority = ({'R13','R14','R15','R16','R17'} if side == 'R' else {'L20','L21','L26'})
        missing.update(priority - points.keys())
        public_boxes = {self.slots[str(cid)]['name']: b for cid, b in boxes.items()}
        out = dict(side=side if points else 'U', points=sorted(points.values(), key=lambda p:p['id']), boxes=public_boxes, trace=trace)
        # First-pass methods have no reference or projected plate shifts. The frozen material
        # rule rejects an isolated center on non-plastic, including in ellipse_center itself.
        if 'material' in self.choice:
            counts = {}
            for name in points:
                group = self.groups[name]
                counts[group] = counts.get(group, 0) + 1
            flags = {name:'material' for name,p in points.items() if counts[self.groups[name]] <= 2
                     and not plastic(small, np.array([p['x'],p['y']] ))}
            out = filtered(out, flags, self.choice)
        observation=Observation(seq,stamp,gray,out)
        if continuous and origin is None:
            self.pixel_reference=observation
        return Work(native, small, prediction, observation, frozenset(missing), pose_ms)

    def refine(self, work):
        with self.full_lock:
            self.cached_whole = work if self.preview is self.pose else None
            try:
                output = self.detailed(work.native, rule=self.rule)
            finally:
                self.cached_whole = None
        return Observation(work.quick.seq, work.quick.stamp, work.quick.gray, output)

    def capture_full(self, native, timings=None):
        start = time.monotonic()
        with self.full_lock:
            try:
                if timings is not None:
                    timings.update(full_lock_ms=1000 * (time.monotonic() - start),
                                   gpu_wait_ms=0., full_pose_ms=0.)
                self.full_timings = timings
                return self.detailed(native, rule=self.rule)
            finally:
                self.full_timings = None


def stationary_centers(origin,gray,points, *, scale=1., strict=False):
    if not points or origin.shape != gray.shape:
        return np.zeros(len(points),dtype=bool)
    # A stationary mark still needs evidence on this frame. Compare its actual
    # surrounding texture before spending an optical-flow solve on moving centers.
    radius=6
    xy=np.rint((np.array([(p['x'],p['y']) for p in points])+.5)*scale-.5).astype(np.int32)
    valid=(xy[:,0]>=radius)&(xy[:,0]<gray.shape[1]-radius)&(xy[:,1]>=radius)&(xy[:,1]<gray.shape[0]-radius)
    shift=np.arange(-radius,radius+1,dtype=np.int32)
    xx=np.clip(xy[:,0,None,None]+shift[None,None,:],0,gray.shape[1]-1)
    yy=np.clip(xy[:,1,None,None]+shift[None,:,None],0,gray.shape[0]-1)
    old=origin[yy,xx].astype(np.float32); new=gray[yy,xx].astype(np.float32)
    delta=np.abs(new-old)
    central=delta[:,4:9,4:9].mean((1,2))
    old-=old.mean((1,2),keepdims=True);new-=new.mean((1,2),keepdims=True)
    a=(old*old).sum((1,2));b=(new*new).sum((1,2))
    correlation=(old*new).sum((1,2))/np.sqrt(np.maximum(a*b,1))
    if strict:
        return valid&(delta.mean((1,2))<=2)&(central<=2.3)&(correlation>=.985)&(np.minimum(a,b)>=64*169)
    stable=valid&(delta.mean((1,2))<=4.5)&(central<=5)&(correlation>=.955)&(np.minimum(a,b)>=36*169)
    return stable


def verified_transfer(origin, gray, points, stationary=False):
    if not points or origin.shape!=gray.shape:return []
    stable=stationary_centers(origin,gray,points)
    output=[p for p,yes in zip(points,stable) if yes]
    if len(output)==len(points):return output
    remaining=[p for p,yes in zip(points,stable) if not yes]
    output.extend(follow(origin, gray, remaining, stationary_only=stationary))
    return sorted(output,key=lambda p:p['id'])


def combine(quick, refined, groups):
    """Transfer a slow result once, directly from its source pixels to the latest independently measured board."""
    if refined is None or refined.seq > quick.seq or quick.stamp - refined.stamp > 2.8:
        return quick
    if quick.seq == refined.seq:
        return refined
    if quick.output['side'] == 'U' or quick.output['side'] != refined.output['side']:
        return quick
    direct = {p['id']:p for p in quick.output['points']}
    moved = {p['id']:p for p in verified_transfer(refined.gray, quick.gray, refined.output['points'])}
    def xy(p): return p['x'], p['y']
    agreeing = {n for n in direct.keys() & moved.keys() if math.dist(xy(direct[n]), xy(moved[n])) <= 4}
    merged = dict(direct)
    for n, p in moved.items():
        if n in agreeing:
            merged[n] = dict(p, method='reconfirmed')
            continue
        if n in direct or any(math.dist(xy(p), xy(q)) < 6 for q in merged.values()):
            continue
        peers = [a for a in agreeing if groups[a] == groups[n]]
        raw = quick.output['trace'].get(n, {})
        raw_agrees = raw.get('confidence', 0) >= .65 and math.dist(xy(p), raw['raw_xy']) <= 6
        stationary = False
        if len(agreeing) >= 3 and not peers and not raw_agrees:
            # Permit a missing *whole* plate only when the original measured hole and
            # its immediate surroundings are still present at the same image location.
            old = next((q for q in refined.output['points'] if q['id'] == n), None)
            if old and math.dist(xy(old),xy(p)) <= 1.5:
                a=cv2.getRectSubPix(refined.gray,(17,17),xy(old))
                b=cv2.getRectSubPix(quick.gray,(17,17),xy(p))
                stationary=min(a.std(),b.std())>=7 and abs(a.mean()-b.mean())<10 and cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0]>=.94
        if len(peers) >= 2 or (peers and raw_agrees) or (raw_agrees and len(agreeing) >= 3) or stationary:
            merged[n] = dict(p, method='reconfirmed', origin_seq=quick.seq if raw_agrees else refined.seq)
    return Observation(quick.seq, quick.stamp, quick.gray, {**quick.output, 'points': sorted(merged.values(), key=lambda p:p['id'])}, quick.probe)
