"""Current-frame evidence for a stationary face, and feedback from distinct exposures."""
from math import dist


def stationary_holes(reference, quick, seq, stamp, gray, stationary_centers):
    """Return eligible IDs only. reference is an independent full native localization."""
    if (quick is None or not reference.seq <= quick.seq <= seq or seq <= reference.seq
            or not 0 <= stamp-quick.stamp <= .45 or not 0 < stamp-reference.stamp <= 2.2
            or reference.output['side'] not in ('L', 'R') or quick.output['side'] != reference.output['side']
            or quick.output.get('jaw_only') or reference.output.get('jaw_only')):
        return set()
    points, latest = reference.output['points'], quick.output['points']
    current = {p['id']: p for p in latest}
    ids = {p['id'] for p in points}
    if (len(ids) < 3 or len(ids) != len(points) or len(current) != len(latest)
            or len(current.keys() & ids) < .7*len(ids)):
        return set()
    # A reprojected preview mark alone cannot identify a hole. Require a directly
    # localized mark in the quick pass as well as stationary texture on THIS native frame.
    trace = quick.output.get('trace', {})
    stable = stationary_centers(reference.gray, gray, points)
    verified = set()
    for p, still in zip(points, stable):
        h = p['id']
        q = current.get(h)
        if q is None:
            continue
        if (still and dist((p['x'],p['y']), (q['x'],q['y'])) <= 3
                and q.get('origin_seq',quick.seq)==quick.seq and trace.get(h,{}).get('stage')=='shown'):
            verified.add(h)
    return verified if len(verified) >= max(3, .55*len(ids)) else set()


def neighbor_points(reference, quick):
    """Keep new and displaced neighbor positions as obstacles for native cropping."""
    centers = {p['id']:(p['x'],p['y']) for p in reference}
    return [*reference, *(p for p in quick if p['id'] not in centers
                          or dist(centers[p['id']],(p['x'],p['y'])) > 2)]


class FaceProgress:
    def __init__(self):
        self.owner = None
        self.frame = -1
        self.issues = {}
        self.repeated = {}
        self.issue_frames = {}
        self.since = self.stamp = 0.
        self.installed = frozenset()

    def observe(self, owner, frame, stamp, installed, issues, entered, examined=None):
        if stamp < entered or (owner == self.owner and (frame <= self.frame or stamp < self.stamp)):
            return
        if owner != self.owner or installed != self.installed:
            self.since = entered if owner != self.owner else stamp
            self.issues = {}
            self.repeated = {}
            self.issue_frames.clear()
            self.owner, self.installed = owner, installed
        for h in (self.issues.keys() | issues.keys()) if examined is None else examined:
            issue = issues.get(h)
            if issue and self.issues.get(h) == issue:
                self.repeated[h] = (issue,stamp)
                self.issue_frames[h] = frame
            else:
                self.repeated.pop(h,None)
            if issue:
                self.issues[h] = issue
            else:
                self.issues.pop(h,None)
        self.frame, self.stamp = frame, stamp

    def stalled(self, owner, now):
        if owner != self.owner or self.stamp-self.since < 3 or not 0 <= now-self.stamp <= 2:
            return {}
        return {h:issue for h,(issue,stamp) in self.repeated.items() if 0 <= now-stamp <= 2}
