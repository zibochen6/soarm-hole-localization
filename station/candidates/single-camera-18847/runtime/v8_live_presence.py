"""Classify the native still already being localized by V8. Preview and evidence have separate lifetimes."""

import json
from pathlib import Path
import sqlite3
import threading
from time import monotonic
from urllib.parse import urlsplit

import cv2
import numpy as np

from binary_trial import BinaryTrial
from evaluate_trial import live
from inspection_pace import neighbor_points, stationary_holes
from presence_pixels import extract
from split_locator import stationary_centers
from v8_presence import Approved, TARGETS, ELIGIBLE
from station_qualification import qualified

ROOT = Path(__file__).resolve().parent


class PresenceLive(live.Live):
    def __init__(self, model):
        super().__init__(model)
        self.approved = Approved(ROOT / 'presence-models')
        self.presence_job = self.presence_data = None
        self.presence_request = -1e6
        self.presence_active = False
        self.presence_count = 0
        self.progress = None
        self.trial_request = -1e6
        self.trial_entry_refine = False
        self.trial_entry_job = self.trial_entry_sample = None
        self.debug_request = -1e6
        self.debug_data = None
        self.binary_sample = None
        self.full_sample = None
        self.entry_exposures = ()
        self.entry_sampler = None
        self.trial_model = self.trial_data = None
        self.trial_error = ''
        self.binary_pilot = False
        self.binary_versions = {}
        self.binary_health = dict(batches=0, accepted=0, full_batches=0, fast_batches=0, classified_holes=0)

    def start_binary_pilot(self):
        self.trial_model = BinaryTrial(ROOT / 'binary-candidate')
        self.binary_health['model'] = self.trial_model.version
        self.binary_versions = dict.fromkeys(ELIGIBLE, self.trial_model.version)
        self.binary_pilot = True
        self.progress.configure(self.binary_versions, True)

    def start_trial_entry(self, meta, jpeg, stamp, origins, generation):
        stream, side = meta['stream'], meta['side']
        token = self.progress.token(stream, stamp)
        points = [p for p in meta['points'] if p['id'] in ELIGIBLE and p['id'].startswith(side)
                  and (origin := int(p.get('origin_seq', meta['keyframe']))) in origins
                  and self.progress.since <= origins[origin] <= stamp and stamp-origins[origin] <= .45]
        with self.changed:
            if not token or stream != self.stream_id or generation != self.generation:
                return
            self.trial_entry_refine = True
            if points:
                self.trial_entry_job = (stream, generation, meta['seq'], stamp, side, token, jpeg, points)
            self.changed.notify_all()

    def classify_trial_entry(self, job):
        # The matched video frame is for immediate visual feedback only. Native captures supply all votes.
        stream, generation, seq, stamp, side, token, jpeg, points = job
        if monotonic()-stamp > 1.5 or self.progress.debug_owner_since(token,stream,side,stamp) is None:
            return
        image = cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            return
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        holes, _ = self.trial_model.predict(image, gray, points, side)
        with self.changed:
            if stream == self.stream_id and generation == self.generation:
                self.trial_entry_sample = dict(stream=stream,generation=generation,seq=str(seq),
                                               stamp=stamp,side=side,token=token,holes=holes)

    def trial_live_frame(self):
        with self.changed:
            now=monotonic()
            samples = sorted((s for s in (self.trial_entry_sample,self.binary_sample) if s),
                             key=lambda s:s['stamp'],reverse=True)
            for sample in samples:
                stream,side,stamp,token = (sample[k] for k in ('stream','side','stamp','token'))
                if stream!=self.stream_id or sample['generation']!=self.generation or not 0<=now-stamp<=1.5:
                    continue
                boundary=self.progress.debug_owner_since(token,stream,side,stamp)
                if boundary is None:
                    continue
                holes={h:('unclear' if row['review'] else row['state'])
                       for h,row in sample['holes'].items() if row['state'] in ('installed','missing')}
                if holes:
                    return dict(piece=token[0],stream=stream,side=side,seq=sample['seq'],active_from=boundary,
                                age_ms=round((now-stamp)*1000),holes=holes)
            return None

    def classify_binary(self, job):
        stream, generation, seq, stamp, image, _, side, points, token, fast = job
        try:
            if self.trial_model is None:
                self.trial_model = BinaryTrial(ROOT / 'binary-candidate')
            started = monotonic()
            diagnostic = fast is None and started-max(self.trial_request, self.debug_request) < 4
            targets = None
            if self.binary_pilot and not diagnostic:
                targets = self.progress.classification_targets(token, stream, side, stamp)
                if fast is not None:
                    targets &= fast[1]
            holes, patches = {}, {}
            if targets is None or targets:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                holes, patches = self.trial_model.predict(image, gray, points, side, targets)
            inference_ms = round((monotonic() - started) * 1000)
            preview = None
            if fast is None and monotonic() - self.trial_request < 4:
                preview = self.trial_model.preview(image, side, holes)
            with self.changed:
                if stream != self.stream_id or generation != self.generation:
                    return
                self.trial_error = ''
                sample = dict(stream=stream, generation=generation, seq=str(seq), stamp=stamp,
                              side=side, token=token, holes=holes)
                self.binary_sample = sample
                if fast is None:
                    self.full_sample = ((stream,generation,token,seq),
                                        {h for h,r in holes.items() if not r['review']})
                if diagnostic or not self.binary_pilot:
                    self.debug_data = sample
                if preview is not None:
                    self.trial_data = dict(preview, stream=stream, generation=generation, seq=str(seq), stamp=stamp)
                accepted = False
                age = monotonic() - stamp
                if self.binary_pilot:
                    self.progress.configure(self.binary_versions, True)
                    if token and side in ('L','R') and 0 <= age <= 2:
                        sampled = fast[0] if fast is not None else None
                        accepted = self.progress.record(token, stream, int(seq), stamp, side,
                                                        self.trial_model.observations(holes, patches), holes, sampled)
                self.binary_health = dict(model=self.trial_model.version, seq=str(seq), side=side,
                                          holes=len(patches), age_ms=round(age*1000), inference_ms=inference_ms,
                                          batches=self.binary_health['batches'] + bool(patches),
                                          accepted=self.binary_health['accepted'] + bool(accepted and patches),
                                          source='full' if fast is None else 'stationary',
                                          full_batches=self.binary_health['full_batches'] + (fast is None),
                                          fast_batches=self.binary_health['fast_batches'] + (fast is not None),
                                          classified_holes=self.binary_health['classified_holes'] + len(patches))
        except (OSError, ValueError, KeyError, TypeError, cv2.error, sqlite3.Error) as error:
            with self.changed:
                self.trial_data = None
                self.debug_data = None
                self.trial_error = '分类暂不可用，请暂缓换台'
                if self.binary_pilot:
                    self.progress.configure({}, False)
            print('binary classification', str(error)[:160], flush=True)

    def trial_frame(self):
        with self.changed:
            now = self.trial_request = monotonic()
            data = self.trial_data
            if (data and data['generation'] == self.generation and data['stream'] == self.stream_id
                    and now - data['stamp'] <= 3):
                return dict(data, age_ms=int(1000*(now-data['stamp'])))
            return dict(seq=None, holes={}, reason=self.trial_error or '等待新的 V8 同帧画面')

    def debug_frame(self):
        with self.changed:
            now = self.debug_request = monotonic()
            data = self.debug_data
            if not (data and self.progress and data['generation'] == self.generation
                    and data['stream'] == self.stream_id and 0 <= now-data['stamp'] <= 2.5):
                return dict(seq=None, holes={})
            boundary = self.progress.debug_owner_since(data['token'], data['stream'], data['side'], data['stamp'])
            if boundary is None:
                return dict(seq=None, holes={})
            holes = {hole: {key: row[key] for key in ('installed', 'missing', 'review') if key in row}
                     for hole, row in data['holes'].items()}
            return dict(seq=data['seq'], stream=data['stream'], side=data['side'], piece=data['token'][0],
                        active_from=boundary, age_ms=round(1000*(now-data['stamp'])), holes=holes)


    def awake(self):
        return self.progress is not None or super().awake()

    def evidence(self):
        with self.changed:
            now = monotonic()
            self.presence_request = now
            data = self.presence_data
            if (
                data
                and data['stream'] == self.stream_id
                and data['generation'] == self.generation
                and now - data['stamp'] <= 2.0
            ):
                return dict(data, age_ms=round(1000 * (now - data['stamp'])))
            return dict(
                stream=self.stream_id,
                seq=None,
                holes=[],
                approved=list(self.approved.active),
                frames=self.presence_count,
                reason='等待新的同帧孔口',
            )

    def paired_stamp(self, generation, seq):
        # Called under changed. /original and /video can arrive in either order.
        if seq not in self.stamps:
            self.changed.wait_for(lambda: generation != self.generation or seq in self.stamps
                                  or (self.packet and self.packet[1] > seq), timeout=.12)
        return self.stamps.get(seq) if generation == self.generation else None

    def sample_entry(self, owner, first_seq, first_stamp, exposures):
        stream, generation, token = owner
        last = first_seq
        try:
            for offset in (.27, .54):
                if self.stop.wait(max(0, first_stamp + offset - monotonic())):
                    return
                with self.changed:
                    if generation != self.generation or stream != self.stream_id:
                        return
                seq, native = self.camera_source()
                with self.changed:
                    stamp = self.paired_stamp(generation, seq)
                    if stamp is None or self.progress.token(stream, stamp) != token:
                        return
                    if seq > last and stamp > first_stamp:
                        exposures.append((seq, stamp, native))
                        last = seq
        except live.ERRORS as error:
            print('entry capture', str(error)[:140], flush=True)

    def stationary_selection(self, reference, quick, seq, stamp, gray, owner, targets):
        pool = targets & {p['id'] for p in reference.output['points']}
        full = self.full_sample
        if full and full[0] == (*owner, reference.seq):
            pool &= full[1]
        if not pool:
            return None
        matched = pool & stationary_holes(reference, quick, seq, stamp, gray, stationary_centers)
        # Preselect using the independent full frame. Every selected but invisible
        # hole consumes an abstention whenever this sample is used.
        return (pool, matched) if matched else None

    def classify_entry_exposures(self, job, entry):
        reference, exposures = entry
        stream, generation, _, _, _, _, side, _, token, _ = job
        owner = (stream, generation, token)
        for seq, stamp, native in exposures:
            with self.changed:
                if (self.generation != generation or self.stream_id != stream or monotonic()-stamp > 2
                        or not self.full_sample or self.full_sample[0] != (*owner, reference.seq)):
                    return
                quick = next((a for a in reversed(self.anchors) if a.seq <= seq), None)
            targets = self.progress.classification_targets(token, stream, side, stamp)
            gray = cv2.cvtColor(cv2.resize(native, live.SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            selection = self.stationary_selection(reference, quick, seq, stamp, gray, owner, targets)
            if selection:
                points = neighbor_points(reference.output['points'], quick.output['points'])
                self.classify_binary((stream, generation, seq, stamp, native, gray, side, points, token, selection))

    def refine(self):
        # Share one full-resolution V8 pass. The reference/continuity path stays on the locator thread.
        continuity = live.BoardContinuity(self.model.groups)
        previous_generation = None
        reference = reference_owner = previous_capture = None
        last_capture = float('-inf')
        active_targets = False
        entry_generation, entry_started = None, 0.
        while not self.stop.is_set():
            with self.changed:
                self.changed.wait_for(
                    lambda: self.pending is not None or self.trial_entry_refine or self.stop.is_set(),
                    timeout=.08 if active_targets else .2
                )
                if self.stop.is_set():
                    return
                now = monotonic()
                if self.binary_pilot and self.progress.phase in ('waiting','trial_ready'):
                    if self.packet is None:
                        self.changed.wait(timeout=.08)
                        continue
                    if entry_generation != self.generation:
                        entry_generation, entry_started = self.generation, now
                    if now-entry_started < .45 and not self.trial_entry_refine:
                        # Let the quick pass establish ownership before spending a full
                        # localization on a frame the ledger cannot accept. If it cannot
                        # acquire this view on its own, full localization still follows.
                        self.changed.wait(timeout=.05)
                        continue
                if self.pending is None:
                    if not self.trial_entry_refine and not (
                        (self.progress is not None or now - max(self.presence_request,self.trial_request,self.debug_request) < 3)
                        and (self.binary_pilot or self.presence_active or now-max(self.trial_request,self.debug_request) < 4)
                        and now - last_capture >= (.30 if active_targets else .6)
                        and self.awake()
                    ):
                        continue
                    generation = self.generation
                else:
                    generation = self.pending[0] if isinstance(self.pending, tuple) else self.pending
                force_full = self.trial_entry_refine
                self.pending = None
                self.trial_entry_refine = False
                self.refining = True
                start = last_capture = now
            try:
                seq, native = self.camera_source()
                with self.changed:
                    exact_stamp = self.paired_stamp(generation, seq) if self.binary_pilot else self.stamps.get(seq)
                    if generation != self.generation:
                        continue
                    stream = self.stream_id
                    if previous_capture == (generation, seq):
                        continue
                    previous_capture = (generation, seq)
                    stamp = exact_stamp if exact_stamp is not None else start
                    quick = next((a for a in reversed(self.anchors) if a.seq <= seq), None)
                gray = cv2.cvtColor(
                    cv2.resize(native, live.SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
                )
                token = self.progress.token(stream, stamp) if self.progress and (exact_stamp is not None or not self.binary_pilot) else None
                if (self.binary_pilot and token is None and self.progress.token(stream, monotonic())
                        and now-max(self.trial_request, self.debug_request, self.presence_request) >= 4):
                    # Entry can be recognized between two native exposures. The
                    # just-fetched frame predates the new owner and cannot vote.
                    active_targets, last_capture = True, float('-inf')
                    self.stop.wait(.035)
                    continue
                owner = (stream, generation, token)
                side = quick.output['side'] if quick else 'U'
                targets = self.progress.classification_targets(token, stream, side, stamp) if self.binary_pilot else set()
                active_targets = bool(targets)
                fast = None
                diagnostic_due = (now-max(self.trial_request,self.debug_request) < 4
                                  and now-self.last_ref >= 1.2)
                if (targets and not force_full and reference is not None and reference_owner == owner
                        and not diagnostic_due and now-self.presence_request >= 4):
                    fast = self.stationary_selection(reference, quick, seq, stamp, gray, owner, targets)
                    if fast and len(targets) <= 6 and targets != fast[1] and stamp-reference.stamp >= .9:
                        # Give hard-to-locate remaining holes their normal full-frame cadence
                        # even when an adjacent hole can still use stationary samples.
                        fast = None
                entry = []
                if fast is None:
                    if (targets and reference_owner != owner and now-self.presence_request >= 4
                            and not (self.entry_sampler and self.entry_sampler.is_alive())):
                        # Capture at most two actual exposures during the first expensive
                        # localization for this owner. The classifier processes them in order.
                        self.entry_sampler = threading.Thread(target=self.sample_entry,
                            args=(owner, seq, stamp, entry), name='soarm-entry-exposures', daemon=True)
                        self.entry_sampler.start()
                    self.last_ref = start
                    points = self.model.capture_full(native)
                    reference = live.Observation(seq,stamp,gray,points)
                    reference_owner = owner
                else:
                    points = dict(side=side,points=neighbor_points(reference.output['points'],quick.output['points']))
                with self.changed:
                    if generation != self.generation:
                        continue
                    if (self.binary_pilot or (self.progress and self.presence_active)
                            or monotonic()-max(self.presence_request,self.trial_request,self.debug_request) < 4):
                        self.entry_exposures = (reference, tuple(entry)) if entry else ()
                        self.presence_job = (
                            stream,
                            generation,
                            seq,
                            stamp,
                            native,
                            gray,
                            points['side'],
                            [dict(p) for p in points['points']],
                            token,
                            fast,
                        )
                        self.changed.notify_all()
                if fast is not None:
                    # The display and the next fast exposure always retain the independent full anchor.
                    continue
                if generation != previous_generation:
                    continuity.previous = None
                    previous_generation = generation
                result = live.Observation(seq, stamp, gray, points)
                result.output = continuity.confirm(gray, points, stamp)
                with self.changed:
                    if generation == self.generation and self.awake():
                        self.refined = result
                        self.counts['refined'] += 1
                        self.timings['refine_ms'].append(1000 * (monotonic() - start))
                        self.changed.notify_all()
            except live.ERRORS as error:
                print('refinement', str(error)[:140], flush=True)
            finally:
                with self.changed:
                    self.refining = False

    def classify(self):
        while not self.stop.is_set():
            with self.changed:
                self.changed.wait_for(
                    lambda: self.presence_job is not None or self.trial_entry_job is not None
                    or self.stop.is_set(), timeout=0.8
                )
                if self.stop.is_set():
                    return
                job = self.presence_job
                self.presence_job = None
                entry, self.entry_exposures = self.entry_exposures, ()
                entry_job, self.trial_entry_job = self.trial_entry_job, None
            try:
                if self.binary_pilot:
                    if entry_job:
                        try:
                            self.classify_trial_entry(entry_job)
                        except (ValueError, KeyError, TypeError, cv2.error) as error:
                            print('trial entry preview', str(error)[:150], flush=True)
                    if job:
                        self.classify_binary(job)
                        if entry:
                            self.classify_entry_exposures(job, entry)
                    if monotonic() - self.presence_request >= 4:
                        continue
                self.approved.reload()
                self.presence_active = bool(self.approved.active)
                if self.progress and not self.binary_pilot:
                    versions = self.approved.versions
                    self.progress.configure(versions, qualified(self.approved.root, versions))
                if not job:
                    continue
                stream, generation, seq, stamp, image, gray, side, points, token, _ = job
                h, w = image.shape[:2]
                native_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                rows = []
                info = []
                centers = [
                    ((p['x'] + 0.5) * w / 450 - 0.5, (p['y'] + 0.5) * h / 800 - 0.5) for p in points
                ]
                for p, xy in zip(points, centers):
                    hole = p['id']
                    if (hole not in ELIGIBLE or not hole.startswith(side) or
                            hole not in self.approved.active and hole not in TARGETS):
                        continue
                    group = self.model.groups[hole]
                    nearby = [
                        pt for q, pt in zip(points, centers) if self.model.groups[q['id']] == group
                    ]
                    patch, _, _, reason = extract(image, native_gray, xy, nearby)
                    conflict = any(
                        q is not p
                        and (q['id'] == hole or np.hypot(q['x'] - p['x'], q['y'] - p['y']) < 6)
                        for q in points
                    )
                    x, y = round(p['x']), round(p['y'])
                    valid = not conflict and 5 <= x < 445 and 5 <= y < 795
                    reference = gray[y - 5 : y + 6, x - 5 : x + 6].flatten().tolist() if valid else []
                    rows.append(dict(hole=hole, patch=patch if valid else None, reason=reason))
                    info.append(
                        dict(
                            hole=hole,
                            x=p['x'],
                            y=p['y'],
                            signature=reference,
                            reason='孔号冲突或边缘' if not valid else reason,
                        )
                    )
                started = monotonic()
                votes = self.approved.predict(rows)
                for item, vote in zip(info, votes):
                    item['state'] = 'unclear' if item['reason'] else vote
                    if item['hole'] not in self.approved.active and not item['reason']:
                        item['reason'] = '待实物验收'
                current = False
                with self.changed:
                    if generation == self.generation and stream == self.stream_id:
                        current = True
                        self.presence_count += 1
                        self.presence_data = dict(
                            stream=stream,
                            generation=generation,
                            seq=str(seq),
                            stamp=stamp,
                            side=side,
                            holes=info,
                            approved=list(self.approved.active),
                            frames=self.presence_count,
                            inference_ms=round((monotonic() - started) * 1000, 2),
                            model_error=self.approved.error,
                        )
                if current and self.progress and not self.binary_pilot and token and monotonic()-stamp <= 1.5:
                    observations = [(i['hole'], self.approved.versions[i['hole']], i['state'], row['patch'])
                                    for i, row in zip(info,rows) if i['hole'] in self.approved.versions]
                    self.progress.record(token,stream,seq,stamp,side,observations,{i['hole']:i for i in info})
                if current and not self.binary_pilot and monotonic()-max(self.trial_request,self.debug_request) < 4:
                    self.classify_binary(job)
            except (OSError, KeyError, TypeError, ValueError, cv2.error, sqlite3.Error) as error:
                with self.changed:
                    self.presence_data = None
                print('presence', str(error)[:140], flush=True)


class PresenceRoutes:
    def image_response(self, mime, data, headers):
        if (
            urlsplit(self.path).path == '/'
            and mime.startswith('text/html')
            and b'data-continuous' not in data
            and b'/v8-presence.js' not in data
        ):
            data = data.replace(b'</html>', b'<script defer src="/v8-presence.js"></script></html>')
        return super().image_response(mime, data, headers)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/binary-trial':
            return self.image_response('text/html; charset=utf-8',(ROOT/'binary-trial.html').read_bytes(),{})
        if path == '/api/binary-trial':
            return self.image_response('application/json',json.dumps(self.server.stream.trial_frame()).encode(),{})
        if path == '/api/inspection/debug':
            return self.json_response(200,self.server.stream.debug_frame())
        if path == '/api/presence':
            return self.image_response(
                'application/json', json.dumps(self.server.stream.evidence()).encode(), {}
            )
        if path == '/v8-presence.js':
            return self.image_response(
                'text/javascript; charset=utf-8', (ROOT / 'v8-presence.js').read_bytes(), {}
            )
        return super().do_GET()
