"""Camera evidence for entry and departure at the fixed inspection bench."""
from dataclasses import dataclass
from math import dist
from pathlib import Path

import cv2
import numpy as np


class BenchScene:
    size = (144, 256)

    def __init__(self, reference):
        self.path = Path(reference)
        self.reference = cv2.imread(str(self.path)) if self.path.is_file() else None
        if self.reference is not None and self.reference.shape != (256, 144, 3):
            raise ValueError('空台参考图尺寸不符')

    def thumbnail(self, jpeg):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if image is None or image.shape[0]*9 != image.shape[1]*16:
            raise ValueError('相机画幅不符')
        return cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)

    def foreground(self, image):
        if self.reference is None:
            return None
        delta = cv2.absdiff(image, self.reference).max(axis=2)
        # Exclude the burnt-in clock and camera name at the bottom of the image.
        return (delta[4:236, 3:141] > 25).astype(np.uint8)

    def empty(self, image):
        mask = self.foreground(image)
        if mask is None or mask.mean() > .022:
            return False
        return cv2.blur(mask.astype(np.float32), (12, 12)).max() < .38

    def continuous(self, old, image):
        """Unchanged object pixels, excluding static bench, can witness a short occlusion."""
        if old is None:
            return False
        a, b = self.foreground(old), self.foreground(image)
        if a is None:
            return False
        old_roi, roi = old[4:236, 3:141], image[4:236, 3:141]
        stable = (cv2.absdiff(old_roi, roi).max(axis=2) < 15) & (a > 0) & (b > 0)
        # Require both texture and a substantial proportion of the smaller silhouette.
        edges = cv2.Canny(old_roi, 35, 95) > 0
        return stable.sum() > max(150, .38 * min(a.sum(), b.sum())) and (stable & edges).sum() >= 32

    def same_stationary_pose(self, old, image):
        a, b = self.foreground(old), self.foreground(image)
        if a is None or b is None:
            return False
        old_roi, roi = old[4:236, 3:141], image[4:236, 3:141]
        union = (a | b).sum()
        stable = (a & b).astype(bool) & (cv2.absdiff(old_roi, roi).max(axis=2) < 15)
        # Compare directly to the last independently identified face. Never
        # chain these matches through motion or the unoccupied background.
        return (union >= 260 and stable.sum() >= .82*union
                and (stable & (cv2.Canny(old_roi,35,95)>0)).sum() >= 32)

    def follows(self, old, image):
        """Track the arm between adjacent exposures, even while numbered plates are edge-on."""
        if self.continuous(old, image):
            return True
        if old is None or self.reference is None:
            return False
        a, b = (x[4:236,3:141] for x in (old,image))
        def parts(frame, foreground):
            lo, hi = frame.min(axis=2), frame.max(axis=2)
            # The light moulded links / jaws can be followed through a change of face.
            return np.uint8((lo > 78) & (hi-lo < 55) & (foreground != 0))
        start = parts(a,self.foreground(old))
        end = parts(b,self.foreground(image))
        if min(start.sum(),end.sum()) < 140:
            return False
        gray = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        nxt = cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
        features = cv2.goodFeaturesToTrack(gray,72,.015,4,mask=start)
        if features is None or len(features) < 6:
            return False
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray,nxt,features,None,winSize=(15,15),maxLevel=2)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(nxt,gray,moved,None,winSize=(15,15),maxLevel=2)
        origin, target = features[:,0], moved[:,0]
        good = (ok[:,0] != 0) & (valid[:,0] != 0)
        good &= np.linalg.norm(back[:,0]-origin,axis=1) < 1.25
        good &= np.linalg.norm(target-origin,axis=1) < 23
        x,y = np.rint(target).astype(int).T
        good &= (x>=0) & (x<end.shape[1]) & (y>=0) & (y<end.shape[0])
        nearby = cv2.dilate(end,np.ones((5,5),np.uint8))
        good &= nearby[y.clip(0,end.shape[0]-1),x.clip(0,end.shape[1]-1)] != 0
        matched = target[good]
        return (len(matched) >= max(6,.20*len(origin))
                and cv2.contourArea(cv2.convexHull(matched)) >= 110)


@dataclass
class EntryPose:
    context: tuple
    points: dict
    first: float
    latest: float
    samples: int = 1


class StationObserver:
    """Only fresh, independent pose origins can establish an incoming workpiece."""

    def __init__(self, store, reference, *, stationary_bridge=False):
        self.store = store
        self.stationary_bridge = stationary_bridge
        self.face_witness = None
        self.bench = BenchScene(reference)
        self.stream = self.frame = self.anchor = None
        self.boundary = -1
        self.last_sample = self.last_seen = self.empty_since = None
        self.hits = 0
        self.hit_side = None
        self.unmatched_since = None
        self.candidate = None
        self.resume_generation = store.resume_generation
        self.witness = store.saved_view()
        self.witness_piece = store.piece_id()
        self.trial_ready_since = None
        self.entry_pose = None
        self.lost = self.concealed = False
        self.qr = cv2.QRCodeDetector()
        self.last_code_scan = -100.
        self.last_code = None
        self.store.calibrated = self.bench.reference is not None

    def object_code(self, jpeg, points, thumbnail):
        # Optional physical serial on the arm. A label on the wall must never identify a piece.
        if len(points) < 3:
            return None
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        h, w = image.shape[:2]
        hull = cv2.convexHull(np.asarray([(p['x']*w/450, p['y']*h/800) for p in points], np.float32))
        if cv2.contourArea(hull) < h*w*.025:
            return None
        x,y,bw,bh = cv2.boundingRect(hull)
        code, corners, _ = self.qr.detectAndDecode(image[y:y+bh, x:x+bw])
        if corners is None or not code.startswith('SOARM:') or not 6 < len(code) <= 80:
            return None
        if any(cv2.pointPolygonTest(hull, (float(u+x),float(v+y)), False) < 0 for u,v in corners[0]):
            return None
        silhouette = self.bench.foreground(thumbnail)
        if silhouette is None:
            return None
        quad = (corners[0]+[x,y]) * [self.bench.size[0]/w, self.bench.size[1]/h] - [3,4]
        region = np.zeros_like(silhouette)
        cv2.fillConvexPoly(region,quad.astype(np.int32),1)
        if region.sum() < 12 or (region & silhouette).sum() < .70*region.sum():
            return None
        return code

    def check_gap(self, stamp):
        if (self.witness_piece == self.store.piece_id() and self.last_sample is not None
                and stamp-self.last_sample > .65 and not self.concealed):
            # There is no exposure witnessing a departure during a camera outage.
            self.store.identity_lost(self.frame, camera_gap=True)
            self.entry_pose = None
            self.lost = self.concealed = True

    def stable_trial_entry(self, handoff, meta, independent, anchor, origin_time):
        piece, old_stream, boundary = handoff
        if meta['stream'] == old_stream and anchor <= boundary:
            self.entry_pose = None
            return False
        # Optical-flow repeats from the same localization cannot vote for entry.
        points = {p['id']: (p['x'], p['y']) for p in independent
                  if int(p.get('origin_seq', meta['keyframe'])) == anchor}
        if len(points) < 3:
            self.entry_pose = None
            return False
        context = (piece, meta['stream'], meta['side'])
        pose = self.entry_pose
        if pose and pose.context == context and 0 < origin_time-pose.latest <= .55:
            common = points.keys() & pose.points.keys()
            stable = [points[h] for h in common if dist(points[h], pose.points[h]) <= 8]
            if len(stable) >= max(3, .75*len(common)):
                xs, ys = zip(*stable)
                if max(max(xs)-min(xs), max(ys)-min(ys)) >= 32:
                    pose.samples += 1
                    pose.latest = origin_time
                    return pose.samples >= 3 and origin_time-pose.first >= .20
        self.entry_pose = EntryPose(context, points, origin_time, origin_time)
        return False

    def observe(self, meta, jpeg, stamp, origins):
        stream, frame = meta['stream'], int(meta['seq'])
        piece = self.store.piece_id()
        trial_ready = self.store.awaiting_trial_entry(piece)
        tracked = piece is not None and not trial_ready
        ready_since = self.store.since if trial_ready else None
        if piece != self.witness_piece or (trial_ready and ready_since != self.trial_ready_since):
            if stamp < self.store.since:
                return
            self.witness = self.candidate = self.last_code = self.unmatched_since = self.hit_side = None
            self.face_witness = None
            self.entry_pose = None
            self.last_sample = self.last_seen = self.empty_since = None
            self.lost = self.concealed = False
            self.hits = 0
            self.witness_piece = piece
            self.boundary = self.frame if self.frame is not None else -1
        self.trial_ready_since = ready_since
        switched = stream != self.stream
        if switched:
            reconnected = self.stream is not None or self.store.phase in ('identity_hold','return_required','handoff_hold')
            self.stream, self.frame, self.anchor = stream, None, None
            self.face_witness = None
            self.entry_pose = None
            self.boundary = -1
            self.last_sample = self.last_seen = self.empty_since = None
            self.hits = 0
            self.last_code = None
            self.lost = self.concealed = reconnected
            self.unmatched_since = self.hit_side = None
            self.store.interrupt(stream)
            if reconnected and self.store.identity_lost(None):
                return
        if self.frame is not None and frame <= self.frame:
            return
        key = meta['keyframe']
        independent = [p for p in meta['points'] if p['id'] in self.store.required and key is not None
                       and p['id'].startswith(meta['side']) and (origin := int(p.get('origin_seq', key))) <= frame
                       and origin > self.boundary and origin in origins and 0 <= stamp-origins[origin] <= .45
                       and (not trial_ready or origins[origin] >= self.store.since)]
        unique = not meta.get('preview_only') and len({p['id'] for p in independent}) >= 2
        anchor = max((int(p.get('origin_seq',key)) for p in independent), default=-1)
        new_anchor = unique and (self.anchor is None or anchor > self.anchor)
        if not new_anchor and self.last_sample is not None and stamp-self.last_sample < .12:
            return
        gap = self.last_sample is not None and stamp-self.last_sample > .65
        previous_sample = self.last_sample
        self.frame, self.last_sample = frame, stamp
        image = self.bench.thumbnail(jpeg)
        if self.store.resume_generation != self.resume_generation:
            self.resume_generation = self.store.resume_generation
            self.witness = self.candidate
            self.unmatched_since = self.hit_side = None
            self.lost = self.concealed = False
            self.hits = 0
        if gap:
            self.entry_pose = None
            self.unmatched_since = None
            self.empty_since = None
            self.hits = 0
            self.lost = self.concealed = True
            self.store.interrupt(stream)
            if self.store.identity_lost(frame, camera_gap=True):
                return
        if self.bench.empty(image):
            self.entry_pose = None
            self.boundary = frame
            self.last_code = None
            self.hits = 0
            if self.empty_since is None:
                self.empty_since = stamp
            self.store.pause_observations()
            self.store.not_visible()
            if tracked and stamp-self.empty_since >= .36:
                self.store.departed(frame)
                self.lost = self.concealed = False
            return
        linked = self.witness is None or self.bench.follows(self.witness,image)
        if self.empty_since is not None and tracked:
            single_glimpse = (self.store.binary_pilot and self.store.phase == 'passed' and linked
                              and not self.lost and previous_sample == self.empty_since)
            if not single_glimpse:
                self.lost = self.concealed = True
                if self.store.interrupted_exit():
                    return
        self.empty_since = None
        if linked:
            self.unmatched_since = None
            if tracked and not self.lost:
                self.witness = image
        else:
            self.store.pause_observations()
            if self.unmatched_since is None:
                self.unmatched_since = stamp
            if stamp-self.unmatched_since >= .35:
                if not self.concealed:
                    self.lost = self.concealed = True
                    if self.store.identity_lost(frame):
                        return
                elif (not unique and self.store.binary_pilot and self.store.calibrated and
                      self.store.phase == 'handoff_hold' and not self.store.serial and not self.store.trial_handoff()):
                    self.store.possible_changeover(frame, observed_exit=True)
        if not unique:
            self.entry_pose = None
            if self.stationary_bridge and linked and not self.lost and self.face_witness:
                old, confirmed_side = self.face_witness
                if (meta['side'] in ('U',confirmed_side) and self.bench.same_stationary_pose(old,image)
                        and self.store.observe_stationary(stream,stamp,confirmed_side)):
                    self.last_seen = stamp
                    return False
            self.store.not_visible()
            if not linked or self.last_seen is None or stamp-self.last_seen > .45:
                self.store.pause_observations()
                self.hits = 0
            return
        if not new_anchor:
            return
        side = meta['side']
        if self.hit_side != side or self.last_seen is None or stamp-self.last_seen > .85:
            self.hits = 0
            self.store.pause_observations()
        self.hit_side = side
        self.anchor, self.last_seen = anchor, stamp
        self.hits += 1
        handoff = self.store.trial_handoff()
        stable_entry = handoff and self.stable_trial_entry(handoff, meta, independent, anchor, origins[anchor])
        if not handoff:
            self.entry_pose = None
        if self.hits < 2 or (not linked and not self.lost):
            return
        code = None
        if self.store.needs_serial() and stamp-self.last_code_scan >= (0.45 if self.last_code else 2.0):
            self.last_code_scan = stamp
            observed = self.object_code(jpeg, independent, image)
            if observed and observed == self.last_code:
                code = observed
            self.last_code = observed
        self.candidate = image
        if self.concealed:
            self.store.possible_changeover(frame)
        saved = self.store.arrived(stream, frame, stamp, side, self.lost, code,
                                   handoff_piece=handoff[0] if stable_entry else None)
        if saved:
            self.witness = image
            self.face_witness = (image,side)
            self.witness_piece = self.store.piece_id()
            self.store.save_view(image, stamp)
            self.lost = self.concealed = False
        return saved and (trial_ready or self.witness_piece != piece)
