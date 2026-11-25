"""Low-latency SOARM trial. Preview and confirmed pixel coordinates have independent latest-value feeds."""
import json
import os
import struct
import threading
import time
import uuid
from collections import deque
from http.client import HTTPException
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import cv2
import numpy as np
from split_locator import ROOT, SIZE, SplitLocator, Observation, combine, verified_transfer, stationary_centers
from capture import camera
from live_web import Handler as ExistingHandler, SOURCE
from continuity import BoardContinuity

HERE = Path(__file__).resolve().parent
ERRORS = (OSError, ValueError, RuntimeError, cv2.error, EOFError, struct.error, HTTPException)


def gray_preview(jpeg):
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape[0]*9 != gray.shape[1]*16:
        raise ValueError('Invalid preview geometry')
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)


def jpeg_probe(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)


def preview_transfer(anchor, jpeg, probe):
    points = anchor.output['points']
    if not points:
        return []
    if (anchor.probe is None or probe is None or probe.shape != anchor.probe.shape
            or probe.shape[0] * SIZE[0] != probe.shape[1] * SIZE[1]):
        return verified_transfer(anchor.gray, gray_preview(jpeg), points)
    # A static shortcut needs the same JPEG luma scale, a distinct dark texture and
    # near-identical pixels. Every other point receives the original full-resolution check.
    stable = stationary_centers(anchor.probe, probe, points, scale=probe.shape[1]/SIZE[0], strict=True)
    fixed = [point for point, ok in zip(points, stable) if ok]
    if len(fixed) == len(points):
        return fixed
    moving = [point for point, ok in zip(points, stable) if not ok]
    fixed.extend(verified_transfer(anchor.gray, gray_preview(jpeg), moving))
    return sorted(fixed, key=lambda point: point['id'])


class Live:
    def __init__(self, model, camera_source=camera):
        self.model = model
        self.camera_source = camera_source
        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.stream_id = uuid.uuid4().hex
        self.packet = self.overlay = self.compatible = self.prediction = None
        self.anchors = deque(maxlen=12)
        self.stamps = {}
        self.last_request = 0.
        self.version = 0
        self.refined = self.pending = None
        self.refining = False
        self.view = 'U'
        self.generation = 0
        self.last_ref = -1e9
        self.last_search = None
        self.timings = {k:deque(maxlen=500) for k in ('quick_ms','refine_ms','render_ms','input_ms','pose_ms','raw_fetch_ms','full_lock_ms','gpu_wait_ms','full_pose_ms','reference_ms','local_search_ms')}
        self.counts = dict(native=0, refined=0, shown=0, video=0, requests=0)

    def awake(self):
        return time.monotonic() - self.last_request < 6

    def reset_scene(self):
        # Called inside changed, also when the camera counter restarts.
        self.generation += 1
        self.pending = self.refined = None
        self.anchors.clear()
        self.last_search = None
        self.last_ref = -1e9

    def read(self):
        while not self.stop.is_set():
            if not self.awake():
                self.stop.wait(.1); continue
            try:
                with urlopen(SOURCE, timeout=2) as feed:
                    while self.awake() and not self.stop.is_set():
                        seq, size = struct.unpack('!QI', feed.read(12))
                        if not 0 < size <= 4_000_000: raise ValueError('Invalid JPEG size')
                        jpeg = feed.read(size)
                        if len(jpeg) != size: raise EOFError()
                        self.publish(seq, jpeg)
            except ERRORS as error:
                print('preview', str(error)[:100], flush=True); self.stop.wait(.15)

    def publish(self, seq, jpeg):
        now = time.monotonic()
        with self.changed:
            if self.packet and (seq < self.packet[1] or now-self.packet[2] > 1):
                self.reset_scene(); self.view = 'U'; self.stamps.clear(); self.stream_id = uuid.uuid4().hex
                self.overlay = self.compatible = self.prediction = None
            if self.packet and seq == self.packet[1]: return
            self.version += 1
            self.packet = (self.version, seq, now, jpeg, self.stream_id)
            self.stamps[seq] = now
            if len(self.stamps) > 100: del self.stamps[next(iter(self.stamps))]
            self.counts['video'] += 1
            self.changed.notify_all()

    def infer_preview(self):
        # One in-flight GPU job and one handoff. Slow clients never create a frame queue.
        last = None
        while not self.stop.is_set():
            if not self.awake():
                self.stop.wait(.06)
                continue
            try:
                with self.changed:
                    def ready():
                        return (self.packet is not None and self.packet[0] != last
                                and self.prediction is None)
                    if not self.changed.wait_for(ready, timeout=.25):
                        continue
                    last, seq, stamp, jpeg, stream_id = self.packet
                started = time.monotonic()
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                small = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA) if image.shape[1] != SIZE[0] else image
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                acquired = time.monotonic()
                prediction = self.model.run_pose(small, urgent=True)
                pose_ms = 1000 * (time.monotonic() - acquired)
                with self.changed:
                    if stream_id == self.stream_id:
                        self.prediction = (seq, stamp, stream_id, image, small, gray, prediction,
                                           started, acquired, pose_ms, jpeg)
                        self.changed.notify_all()
                del image, small, gray, prediction
            except ERRORS as error:
                print('pose', str(error)[:120], flush=True)
                self.stop.wait(.12)

    def quick(self):
        last_stream = None
        while not self.stop.is_set():
            try:
                with self.changed:
                    if not self.changed.wait_for(lambda: self.prediction is not None, timeout=.25):
                        continue
                    seq, stamp, stream_id, image, small, gray, prediction, start, acquired, pose_ms, jpeg = self.prediction
                    self.prediction = None
                    self.changed.notify_all()
                if last_stream != stream_id:
                    self.model.pixel_reference = None
                    last_stream = stream_id
                work = self.model.prepare(seq, stamp, image, continuous=True, planes=(small,gray),
                                          inference=(prediction,pose_ms))
                quick, missing = work.quick, work.missing
                quick.probe = jpeg_probe(jpeg)
                del work, image, small, gray, prediction
                with self.changed:
                    if stream_id != self.stream_id: continue
                    side = quick.output['side']
                    if side != self.view:
                        self.reset_scene(); self.view = side
                    refined = self.refined
                    generation = self.generation
                anchor = combine(quick, refined, self.model.groups)
                now = time.monotonic()
                with self.changed:
                    if generation != self.generation: continue
                    self.anchors.append(anchor)
                    self.counts['native'] += 1
                    self.timings['input_ms'].append(1000*(acquired-start))
                    self.timings['quick_ms'].append(1000*(now-start))
                    self.timings['pose_ms'].append(pose_ms)
                    confirmed = {p['id'] for p in anchor.output['points']}
                    need = bool(missing-confirmed) or (refined is not None and missing and now-refined.stamp > .8)
                    signature={p['id']:(p['x'],p['y']) for p in quick.output['points']}
                    same=False
                    if self.last_search:
                        common=signature.keys() & self.last_search.keys()
                        same=(len(common)>=3 and len(common)>=.75*max(len(signature),len(self.last_search))
                              and np.median([np.linalg.norm(np.subtract(signature[k],self.last_search[k])) for k in common])<2)
                    interval=2.15 if same else (.55 if side!='U' else 1.2)
                    if (refined is None or need) and not self.refining and now-self.last_ref >= interval:
                        # The worker acquires its own native frame. Retain only the scene generation.
                        self.pending = generation
                        self.last_search = signature
                    self.changed.notify_all()
            except ERRORS as error:
                print('quick', str(error)[:120], flush=True); self.stop.wait(.12)

    def refine(self):
        continuity = BoardContinuity(self.model.groups)
        previous_generation = None
        while not self.stop.is_set():
            with self.changed:
                if not self.changed.wait_for(lambda:self.pending is not None or self.stop.is_set(), timeout=.4): continue
                if self.stop.is_set(): return
                generation = self.pending; self.pending = None
                self.refining = True; start = self.last_ref = time.monotonic()
            try:
                seq,native=self.camera_source()
                details = {'raw_fetch_ms': 1000 * (time.monotonic() - start)}
                with self.changed:
                    if generation != self.generation: continue
                    source_stamp = self.stamps.get(seq,start)
                # JPEG anchors and native captures can have different camera sequence IDs.
                # Keep the refinement on the true source image and recheck before transfer.
                native_gray=cv2.cvtColor(cv2.resize(native,SIZE,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                result=Observation(seq,source_stamp,native_gray,self.model.capture_full(native, details))
                if generation != previous_generation:
                    continuity.previous = None
                previous_generation = generation
                result.output = continuity.confirm(result.gray, result.output, result.stamp)
                with self.changed:
                    if generation == self.generation and self.awake():
                        self.refined = result
                        self.counts['refined'] += 1
                        for name, value in details.items():
                            self.timings[name].append(value)
                        self.timings['refine_ms'].append(1000*(time.monotonic()-start))
                        self.changed.notify_all()
            except ERRORS as error:
                print('refinement', str(error)[:120], flush=True)
            finally:
                with self.changed: self.refining = False

    def render(self):
        last = -1
        while not self.stop.is_set():
            with self.changed:
                if not self.changed.wait_for(lambda:self.packet and self.packet[0]!=last,timeout=.4): continue
                last, seq, stamp, jpeg, stream_id = self.packet
                available = bool(self.anchors)
            started = time.monotonic()
            try:
                probe = jpeg_probe(jpeg) if available else None
            except ERRORS:
                probe = None
            # An independent measurement can finish while the JPEG is being decoded.
            with self.changed:
                if self.stream_id != stream_id:
                    continue
                anchor = next((a for a in reversed(self.anchors) if a.seq <= seq and 0 <= stamp-self.stamps.get(a.seq,a.stamp) <= .45), None)
                key_stamp = self.stamps.get(anchor.seq) if anchor else None
                generation = self.generation
            side = 'U'; points = []; key = None
            if anchor:
                key = anchor.seq
                try:
                    if key == seq:
                        points = anchor.output['points']
                    else:
                        points = preview_transfer(anchor, jpeg, probe)
                    if points: side=anchor.output['side']
                except ERRORS: points=[]
            age = round(1000*(stamp-key_stamp),1) if key_stamp is not None else None
            with self.changed:
                if self.stream_id != stream_id or self.generation != generation: continue
                data = dict(seq=str(seq), keyframe=str(key) if key is not None else None, side=side, points=points,
                            stream=stream_id, version=last, width=450, height=800, anchor_age_ms=age)
                origin_stamps = [self.stamps.get(p.get('origin_seq',key)) for p in points]
                data['oldest_confirmation_ms'] = (round(1000*(stamp-min(origin_stamps)),1)
                      if origin_stamps and all(t is not None for t in origin_stamps) else None)
                self.overlay = (last, stamp, data)
                self.compatible = (last, stamp, json.dumps(data,separators=(',',':')), jpeg)
                self.timings['render_ms'].append(1000*(time.monotonic()-started)); self.counts['shown'] += 1
                self.changed.notify_all()

    def latest(self, field, previous):
        with self.changed:
            self.last_request = time.monotonic(); self.counts['requests'] += 1
            def fresh():
                item = getattr(self,field)
                return item is not None and item[0] != previous and time.monotonic()-item[2 if field=='packet' else 1] < .5
            return getattr(self,field) if self.changed.wait_for(fresh, timeout=1.25) else None

    def frame(self, previous): return self.latest('compatible', previous)

    def status(self):
        with self.changed:
            return dict(revision=os.environ.get('SOARM_REVISION'), stream=self.stream_id, camera_seq=self.packet[1] if self.packet else None, counts=dict(self.counts),
                        backend=self.model.backend, preview_backend=self.model.preview_backend,
                        timings={k:[round(float(x),1) for x in np.percentile(v,(50,95))] for k,v in self.timings.items() if v})

    def capture(self):
        seq, image = self.camera_source(); height,width = image.shape[:2]
        out = self.model.capture_full(image)
        points = [dict(id=p['id'],group=self.model.groups[p['id']],method=p['method'],
                       x=(p['x']+.5)*width/450-.5,y=(p['y']+.5)*height/800-.5) for p in out['points']]
        ok, data = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION,2])
        if not ok: raise ValueError('Could not encode native image')
        return data.tobytes(), json.dumps(dict(seq=str(seq),side=out['side'],width=width,height=height,points=points),separators=(',',':'))


class Handler(ExistingHandler):
    def do_GET(self):
        url = urlsplit(self.path); stream = self.server.stream
        prev = url.query.removeprefix('after='); previous = int(prev) if prev.isdecimal() and len(prev)<17 else -1
        if url.path in ('/video','/points'):
            item = stream.latest('packet' if url.path=='/video' else 'overlay', previous)
            if item is None: return self.send_error(503,'Waiting for camera')
            if url.path == '/video':
                version, seq, arrival, jpeg, sid = item
                return self.image_response('image/jpeg',jpeg,{'X-Hole-Frame':str(version),'X-Camera-Seq':str(seq),'X-Stream-ID':sid,'X-Preview-Mono':str(arrival)})
            return self.image_response('application/json',json.dumps(item[2],separators=(',',':')).encode(),{})
        if url.path == '/clock': return self.image_response('application/json',json.dumps(dict(monotonic=time.monotonic())).encode(),{})
        if url.path == '/status': return self.image_response('application/json',json.dumps(stream.status()).encode(),{})
        if url.path in ('/','/compare','/results.json'):
            path = HERE / {'/':'live.html','/compare':'compare.html','/results.json':'results.json'}[url.path]
            if url.path == '/results.json':
                path = Path(os.environ.get('SOARM_REVIEW_RESULTS', path))
            if not path.is_file(): return self.send_error(404)
            return self.image_response('application/json' if path.suffix=='.json' else 'text/html; charset=utf-8',path.read_bytes(),{})
        if url.path.startswith('/sample/'):
            review=(ROOT/'review').resolve(); path=(review/url.path.removeprefix('/sample/')).resolve()
            if review in path.parents and path.suffix=='.jpg' and path.is_file():
                return self.image_response('image/jpeg',path.read_bytes(),{})
            return self.send_error(404)
        super().do_GET()


if __name__=='__main__':
    cv2.setNumThreads(2)
    model = SplitLocator(os.environ.get('SOARM_ENGINE'))
    stream = Live(model)
    server = ThreadingHTTPServer(('127.0.0.1', int(os.environ.get('SOARM_PORT','18781'))),Handler)
    server.stream=stream
    server.model_version={'pose.engine':'v7-rt-fp16','pose-fp32.engine':'v7-rt-fp32'}.get(model.backend,'v7-rt-pytorch')
    for fn in (stream.read, stream.infer_preview, stream.quick, stream.refine, stream.render): threading.Thread(target=fn,daemon=True).start()
    try: server.serve_forever()
    finally: stream.stop.set(); server.server_close()
