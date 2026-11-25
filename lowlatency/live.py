"""Low-latency SOARM trial. Preview and confirmed pixel coordinates have independent latest-value feeds."""
import json
import os
import struct
import sys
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
from split_locator import ROOT, SIZE, SplitLocator, Observation, combine, verified_transfer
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


class Live:
    def __init__(self, model, camera_source=camera):
        # The JPEG/overlay worker shares the interpreter with Python geometry checks.
        # Bound its wait for the GIL below the shortest recorded camera burst interval.
        sys.setswitchinterval(min(sys.getswitchinterval(), .001))
        self.model = model
        self.camera_source = camera_source
        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.stream_id = uuid.uuid4().hex
        self.packet = self.overlay = self.compatible = self.progress = None
        self.anchors = deque(maxlen=12)
        self.stamps = {}
        self.last_request = 0.
        self.version = self.delivery = 0
        self.refined = self.pending = self.pending_merge = None
        self.refining = False
        self.view = 'U'
        self.generation = 0
        self.last_ref = -1e9
        self.last_search = None
        self.timings = {k:deque(maxlen=500) for k in ('quick_ms','refine_ms','render_ms','input_ms','pose_ms','raw_fetch_ms','full_lock_ms','gpu_wait_ms','full_pose_ms','reference_ms','local_search_ms','merge_ms')}
        self.counts = dict(native=0, refined=0, shown=0, video=0, requests=0)

    def awake(self):
        return time.monotonic() - self.last_request < 6

    def reset_scene(self):
        # Called inside changed, also when the camera counter restarts.
        self.generation += 1
        self.pending = self.pending_merge = self.refined = self.progress = None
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
                self.overlay = self.compatible = None
            if self.packet and seq == self.packet[1]: return
            self.version += 1
            self.packet = (self.version, seq, now, jpeg, self.stream_id)
            self.stamps[seq] = now
            if len(self.stamps) > 100: del self.stamps[next(iter(self.stamps))]
            self.counts['video'] += 1
            self.changed.notify_all()

    def quick(self):
        last = None
        last_stream = None
        while not self.stop.is_set():
            if not self.awake():
                self.stop.wait(.06)
                continue
            try:
                with self.changed:
                    if not self.changed.wait_for(lambda: self.packet and self.packet[0] != last, timeout=.3):
                        continue
                    last, seq, stamp, jpeg, stream_id = self.packet
                start = time.monotonic()
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                acquired = time.monotonic()
                if stream_id != last_stream:
                    self.model.pixel_reference = None
                    last_stream = stream_id
                work = self.model.prepare(seq, stamp, image, continuous=True)
                quick, missing, pose_ms = work.quick, work.missing, work.pose_ms
                del work, image
                with self.changed:
                    if stream_id != self.stream_id: continue
                    side = quick.output['side']
                    if side != self.view:
                        self.reset_scene(); self.view = side
                    refined = self.refined
                    # Direct points were measured on this preview. A ready native
                    # result for the same frame can be used without any transfer.
                    ready = refined if refined is not None and refined.seq == seq else quick
                    self.anchors.append(ready)
                    self.pending_merge = (self.generation, quick, refined, missing, ready)
                    now = time.monotonic()
                    self.counts['native'] += 1
                    self.timings['input_ms'].append(1000*(acquired-start))
                    self.timings['quick_ms'].append(1000*(now-start))
                    self.timings['pose_ms'].append(pose_ms)
                    self.changed.notify_all()
            except ERRORS as error:
                print('quick', str(error)[:120], flush=True); self.stop.wait(.12)

    def reconcile(self):
        # Transferring supplementary native holes can require two optical-flow
        # solves. Only one queued preview can wait behind the current solve.
        while not self.stop.is_set():
            with self.changed:
                self.changed.wait_for(lambda: self.pending_merge is not None or self.stop.is_set(), timeout=.4)
                if self.stop.is_set():
                    return
                if self.pending_merge is None:
                    continue
                generation, quick, refined, missing, ready = self.pending_merge
                self.pending_merge = None
            started = time.monotonic()
            try:
                anchor = combine(quick, refined, self.model.groups)
                now = time.monotonic()
                with self.changed:
                    if generation != self.generation:
                        continue
                    # A late solve may improve an older anchor. Preserve camera order
                    # and never overwrite a more recent independent measurement.
                    if anchor is not ready:
                        for index in range(len(self.anchors) - 1, -1, -1):
                            if self.anchors[index] is ready:
                                self.anchors[index] = anchor
                                break
                    self.timings['merge_ms'].append(1000*(now-started))
                    side = quick.output['side']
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
                        self.pending = generation
                        self.last_search = signature
                    self.changed.notify_all()
            except ERRORS as error:
                print('reconcile', str(error)[:120], flush=True); self.stop.wait(.12)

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
                if not self.changed.wait_for(lambda: self.packet and self.packet[0] != last, timeout=.4):
                    continue
                packet = self.packet
                last, seq, stamp, jpeg, stream_id = packet
                available = bool(self.anchors)
            started = time.monotonic()
            try:
                gray = gray_preview(jpeg) if available else None
            except ERRORS:
                gray = None
            with self.changed:
                if self.stream_id != stream_id:
                    continue
                generation = self.generation
                anchor = next((a for a in reversed(self.anchors) if a.seq <= seq
                               and 0 <= stamp-self.stamps.get(a.seq, a.stamp) <= .45), None)
            def emit(points, complete):
                self.publish_points(packet, generation, anchor, points, complete, started)
            points = []
            if anchor:
                try:
                    if anchor.seq == seq:
                        points = anchor.output['points']
                    elif gray is not None:
                        points = verified_transfer(anchor.gray, gray, anchor.output['points'],
                                                   on_stable=lambda verified: emit(verified, False))
                except ERRORS:
                    points = []
            emit(points, True)

    def publish_points(self, packet, generation, anchor, points, complete, started):
        version, seq, stamp, jpeg, stream_id = packet
        with self.changed:
            if self.stream_id != stream_id or self.generation != generation:
                return
            key = anchor.seq if anchor is not None else None
            origins = [self.stamps.get(p.get('origin_seq', key)) for p in points]
            key_stamp = self.stamps.get(key)
            self.delivery += 1
            data = dict(seq=str(seq), version=version, stream=stream_id, width=450, height=800,
                        keyframe=str(key) if key is not None else None,
                        side=anchor.output['side'] if points else 'U', points=list(points),
                        delivery=self.delivery, complete=complete,
                        anchor_age_ms=round(1000*(stamp-key_stamp),1) if key_stamp is not None else None,
                        oldest_confirmation_ms=round(1000*(stamp-min(origins)),1)
                        if origins and all(t is not None for t in origins) else None)
            self.progress = (self.delivery, stamp, data)
            if complete:
                self.overlay = (version, stamp, data)
                self.compatible = (version, stamp, json.dumps(data,separators=(',',':')), jpeg)
                self.timings['render_ms'].append(1000*(time.monotonic()-started))
                self.counts['shown'] += 1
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
        incremental = url.path == '/points' and url.query.startswith('cursor=')
        prev = url.query.removeprefix('cursor=' if incremental else 'after='); previous = int(prev) if prev.isdecimal() and len(prev)<17 else -1
        if url.path in ('/video','/points'):
            field = 'packet' if url.path=='/video' else ('progress' if incremental else 'overlay')
            item = stream.latest(field, previous)
            if item is None: return self.send_error(503,'Waiting for camera')
            if url.path == '/video':
                version, seq, arrival, jpeg, sid = item
                return self.image_response('image/jpeg',jpeg,{'X-Hole-Frame':str(version),'X-Camera-Seq':str(seq),'X-Stream-ID':sid,'X-Preview-Mono':str(arrival),'X-SOARM-Preview-Engine':stream.model.preview_backend})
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
    for fn in (stream.read, stream.quick, stream.reconcile, stream.refine, stream.render): threading.Thread(target=fn,daemon=True).start()
    try: server.serve_forever()
    finally: stream.stop.set(); server.server_close()
