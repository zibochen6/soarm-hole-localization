"""Same-frame comparison of structural keypoints and the production rim locator."""
from collections import Counter
import json
from threading import Condition, Thread
from time import monotonic

import cv2
import numpy as np

import right_inspection as base
import screw_classification as classification
import installed_reference


SCALE = .5


def working_gray(upright):
    reduced = cv2.resize(upright, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)


class PartReference:
    def __init__(self, sift, image, group, holes):
        self.holes = group['holes']
        mask = np.zeros(image.shape, np.uint8)
        polygon = np.int32([np.rint(np.array(a['center']) * SCALE) for a in group['anchors']])
        if len(polygon) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(polygon), 255)
        for a in group['anchors']:
            cv2.circle(mask, tuple(np.rint(np.array(a['center']) * SCALE).astype(int)),
                       round(a['radius'] * SCALE), 255, -1)
        # Suppress descriptors that depend on the screw head, including their support.
        self.points = []
        self.features = None
        for h in holes:
            cv2.circle(mask, tuple(np.rint(np.array(h['center']) * SCALE).astype(int)),
                       round(max(h['size']) * SCALE / 2), 0, -1)
        points, desc = sift.detectAndCompute(image, mask)
        if desc is None:
            return
        clearance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        keep = [i for i, p in enumerate(points) if clearance[round(p.pt[1]), round(p.pt[0])] > 2 * p.size]
        if keep:
            self.points = np.float32([points[i].pt for i in keep]) / SCALE
            self.features = desc[keep]

    def predict(self, matcher, points, features):
        if self.features is None or features is None or len(features) < 2:
            return {}
        pairs = matcher.knnMatch(self.features, features, k=2)
        unique = {}
        for pair in pairs:
            if len(pair) == 2 and pair[0].distance < .78 * pair[1].distance:
                best = pair[0]
                if best.trainIdx not in unique or best.distance < unique[best.trainIdx].distance:
                    unique[best.trainIdx] = best
        if len(unique) < 5:
            return {}
        src = np.float32([self.points[m.queryIdx] for m in unique.values()])
        dst = np.float32([points[m.trainIdx].pt for m in unique.values()]) / SCALE
        matrix, inside = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.5)
        if matrix is None:
            return {}
        valid = inside.ravel().astype(bool)
        scale = np.linalg.norm(matrix[0, :2])
        if valid.sum() < 5 or valid.mean() < .55 or not .7 <= scale <= 1.5:
            return {}
        src, dst = src[valid], dst[valid]
        spread = np.linalg.svd(src - src.mean(0), compute_uv=False)
        if spread[1] < 10:
            return {}
        residual = np.linalg.norm(src @ matrix[:, :2].T + matrix[:, 2] - dst, axis=1)
        hull = cv2.convexHull(src)
        result = {}
        for h in self.holes:
            xy = tuple(map(float, h['center']))
            outside = max(0., -cv2.pointPolygonTest(hull, xy, True))
            error = (1.5 + float(np.max(residual))) * (1 + outside / max(10, spread[1]))
            d = float(np.sqrt(np.prod(h['size'])) * scale)
            if error < .25 * d:
                result[h['id']] = (matrix[:, :2] @ xy + matrix[:, 2], d, error)
        return result


def anchored_projection(group, settings, support):
    """Estimate uncertainty from this frame's accepted, off-head structural anchors."""
    spec, anchors = group
    matches = dict(support)
    centers, targets = [], []
    for anchor in anchors:
        target = matches.get(tuple(anchor.center))
        if target is None:
            continue
        if any(np.all(np.abs(anchor.center - h['center']) <=
                      (np.asarray(h['size']) + anchor.patch.shape[::-1]) / 2)
               for h in spec['holes']):
            continue
        centers.append(anchor.center)
        targets.append(target)
    if len(centers) < 3:
        return {}
    centers, targets = np.asarray(centers), np.asarray(targets)
    relative = centers - centers.mean(axis=0)
    spread = np.linalg.svd(relative, compute_uv=False)[1]
    if spread < 10:
        return {}
    # Refit the similarity transform using only patches clear of every head in this group.
    dest = targets - targets.mean(axis=0)
    energy = np.sum(relative ** 2)
    a = np.sum(relative * dest) / energy
    b = np.sum(relative[:, 0] * dest[:, 1] - relative[:, 1] * dest[:, 0]) / energy
    linear = np.array([[a, -b], [b, a]])
    if not .87 <= np.hypot(a, b) <= 1.16 or abs(np.degrees(np.arctan2(b, a))) > 10:
        return {}
    offset = targets.mean(axis=0) - linear @ centers.mean(axis=0)
    errors = np.linalg.norm(centers @ linear.T + offset - targets, axis=1)
    if errors.max() > settings.ransac_px:
        return {}
    matrix = np.column_stack((linear, offset))
    hull = cv2.convexHull(centers.astype(np.float32))
    result = {}
    for h in spec['holes']:
        center = tuple(map(float, h['center']))
        outside = max(0., -cv2.pointPolygonTest(hull, center, True))
        error = (1.5 + max(errors)) * (1 + outside / spread)
        diameter = float(np.sqrt(np.prod(h['size'])) * np.linalg.norm(matrix[0, :2]))
        if error < diameter * .25:
            result[h['id']] = matrix[:, :2] @ center + matrix[:, 2], diameter, error
    return result


class PartLocator:
    def __init__(self, root, active, face):
        self.sift = cv2.SIFT_create(contrastThreshold=.018)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.parts = []
        profile = active['profile']
        configs = [profile]
        bank_path = root / 'part-references' / (face + '.json')
        if bank_path.is_file():
            bank = json.loads(bank_path.read_text())
            if bank['profile_version'] == active['version']:
                configs.extend(bank['poses'])
        self.ids = {h['id'] for g in profile['groups'] for h in g['holes']}
        for config in configs:
            gray = working_gray(base.upright(base.read_image(root / config['reference'])))
            holes = [h for g in config['groups'] for h in g['holes']]
            if not {h['id'] for h in holes} <= self.ids:
                raise ValueError('部件参考姿态含未知孔号')
            self.parts.extend(PartReference(self.sift, gray, group, holes) for group in config['groups'])

    def locate(self, upright, seeds=None):
        candidates = {n: [] for n in self.ids}
        missing = self.ids.difference(seeds or {})
        parts = [part for part in self.parts if any(h['id'] in missing for h in part.holes)]
        if parts:
            points, desc = self.sift.detectAndCompute(working_gray(upright), None)
        for part in parts:
            for n, hit in part.predict(self.matcher, points, desc).items():
                candidates[n].append(hit)
        for n, hit in (seeds or {}).items():
            candidates[n].append(hit)
        found = {}
        rejected = {}
        for n, hits in candidates.items():
            if not hits:
                rejected[n] = '结构关键点不足'
                continue
            center, diameter, error = min(hits, key=lambda hit: hit[2])
            if any(np.linalg.norm(center - other[0]) > .25 * diameter for other in hits):
                rejected[n] = '参考姿态投影冲突'
            else:
                found[n] = (center, diameter, error)
        for n, (xy, d, err) in found.items():
            if any(np.linalg.norm(xy - other) <= err + other_err + .5 * (d + other_d)
                   for k, (other, other_d, other_err) in found.items() if k != n):
                rejected[n] = '相邻孔身份不清'
        return {n: hit for n, hit in found.items() if n not in rejected}, rejected


def verified_seeds(groups, matrices, settings, support):
    seeds = {}
    for group in groups:
        matrix = matrices.get(group[0]['name'])
        if matrix is not None:
            seeds.update(anchored_projection(group, settings, support.get(group[0]['name'], ())))
    return seeds


def compare(locator, upright, baseline, classifier=None, seeds=None):
    start = monotonic()
    seeds = seeds or {}
    # Keep already verified rim locations; run broad recovery only for unresolved groups.
    located = {n: (np.asarray(r.appearance_center), r.diameter, 1.5) for n, r in baseline.items()
               if r.center is not None and r.appearance_center is not None}
    if locator is None:
        found = located
        reasons = {n: row.location_reason for n, row in baseline.items() if n not in found}
    else:
        found, reasons = locator.locate(upright, {**located, **seeds})
    locate_ms = (monotonic() - start) * 1000
    rows, patches, numbers = {}, [], []
    for n, old in baseline.items():
        row = dict(legacy=old.location, center=None, reason=reasons.get(n, ''), status='review')
        if n in found:
            center, diameter, error = found[n]
            patch, quality, reason = classification.roi(upright, center, diameter)
            row.update(center=center.tolist(), diameter=diameter, uncertainty_px=error if locator is not None else None,
                       quality=quality, reason=reason, visible=not reason)
            row['source'] = ('part_rim' if locator is None else 'verified_anchors' if n in seeds
                             else 'rim' if n in located else 'keypoints')
            if old.center is not None:
                row['center_difference_px'] = float(np.linalg.norm(center - old.center))
            if classifier and n in classifier.thresholds and patch is not None and not reason:
                numbers.append(n)
                patches.append(patch)
        rows[n] = row
    if patches:
        for n, score in zip(numbers, classifier.scores(patches)):
            rows[n].update(status=classification.decision(score, classifier.thresholds[n]), score=float(score))
    return dict(rows=rows, locate_ms=round(locate_ms, 1), total_ms=round((monotonic()-start)*1000, 1),
                failures=dict(Counter(r['reason'] for r in rows.values() if r['reason'])))


def scan_trial(frame, gray, rows, targets, models, windows, received):
    matches = []
    for hole, (physical, event) in targets.items():
        row = rows.get(hole, {})
        window = windows.setdefault((hole, event), classification.VoteWindow())
        if not row.get('visible'):
            window.reset()
            continue
        center, diameter = tuple(row['center']), row['diameter']
        ratio, best, reason = installed_reference.match(gray, center, diameter, models[hole])
        _, vote, reason = installed_reference.compare_match(gray, diameter, ratio, best, reason)
        status, _ = window.update(received, center, vote, reason, invalid=vote != 'installed', diameter=diameter)
        if window.fresh and status == 'installed':
            patch, _, rejection = classification.roi(frame, center, diameter)
            if patch is None or rejection:
                continue
            ok, png = cv2.imencode('.png', patch)
            if ok:
                evidence = dict(hole=hole, center=center, diameter=diameter, source=row['source'],
                                ratio=ratio, reason=reason, frames=len(window.votes))
                matches.append((physical, event, evidence, png.tobytes()))
    return matches


class ShadowWorker:
    """Compare the latest frame and report stable trial evidence separately from formal decisions."""
    def __init__(self, root, on_matches):
        self.on_matches = on_matches
        self.root = root
        self.condition = Condition()
        self.pending = self.latest = None
        self.closed = False
        self.thread = Thread(target=self.run, name='part-shadow', daemon=True)
        self.thread.start()

    def submit(self, context, capture, baseline, upright, scan):
        with self.condition:
            self.pending = context, capture, baseline, dict(context.live.transforms), context.live.pose_reason, context.live.support, upright, scan
            self.condition.notify()

    def run(self):
        context = locator = previous_gray = previous_at = None
        scan_key = None
        batch = []
        batch_frames = 0
        windows = {}
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                new, capture, baseline, matrices, pose_reason, support, upright, scan = self.pending
                self.pending = None
            report = dict(face=new.face, version=new.version, frame=capture.seq, received=capture.received)
            try:
                if new is not context:
                    locator = None if new.live.part_locator else PartLocator(self.root, new.active, new.face)
                    context, previous_gray = new, None
                small = cv2.cvtColor(cv2.resize(upright, (90, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                stable = (previous_gray is not None and capture.received - previous_at <= 1.2
                          and np.mean(cv2.absdiff(previous_gray, small) > 12) <= .025)
                previous_gray, previous_at = small, capture.received
                key = (scan[0], scan[1], new) if scan else None
                if key != scan_key or not stable or pose_reason:
                    windows.clear()
                    batch = []
                    batch_frames = 0
                scan_key = key
                if stable and not pose_reason:
                    start = monotonic()
                    seeds = verified_seeds(new.live.groups, matrices, baseline.settings, support)
                    report.update(compare(locator, upright, baseline.rows, new.structural_classifier, seeds))
                    if scan:
                        piece, version, targets = scan
                        if batch_frames >= 8 or not any(n in targets for n in batch):
                            # Keep one group long enough to collect five votes, then visit the rest.
                            names = sorted(targets)
                            last = batch[-1] if batch else ''
                            batch = ([n for n in names if n > last] + [n for n in names if n <= last])[:6]
                            batch_frames = 0
                        batch_frames += 1
                        selected = {n: targets[n] for n in batch if n in targets}
                        matches = scan_trial(upright, baseline.trace.gray, report['rows'], selected,
                                             new.trial_models, windows, capture.received)
                        if matches:
                            self.on_matches(new, capture, piece, version, matches)
                    report['shadow_ms'] = round((monotonic() - start) * 1000, 1)
                else:
                    report.update(rows={}, reason=pose_reason or '等待停稳')
                report['legacy_located'] = baseline.located
                report['legacy_ms'] = round(baseline.elapsed_ms, 1)
                report['age_ms'] = round((monotonic() - capture.received) * 1000)
            except Exception as exc:
                # Diagnostics must stay available even if an optional bank or OpenCV backend fails.
                report.update(rows={}, reason=str(exc))
            with self.condition:
                self.latest = report

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify()
        self.thread.join()
