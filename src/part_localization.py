"""Locate visible rigid hole groups independently in a calibrated camera view."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


SCALE = .5


def reduced(gray):
    return cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def bandpass(image):
    # Local contrast keeps gradual lighting changes from moving the match.
    image = image.astype(np.float32)
    coarse = cv2.resize(image, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    low = cv2.GaussianBlur(coarse, (0, 0), 3)
    return np.clip(image - cv2.resize(low, image.shape[::-1]), -60, 60)


class Part:
    def __init__(self, reference, group):
        self.name = group['name']
        self.centers = np.rint([np.asarray(h['center']) * SCALE for h in group['holes']]).astype(int)
        self.ids = [h['id'] for h in group['holes']]
        self.patches = []
        for hole, (x, y) in zip(group['holes'], self.centers):
            diameter = np.sqrt(np.prod(hole['size'])) * SCALE
            radius = max(12, round(diameter * 1.35))
            patch = cv2.getRectSubPix(reference, (2*radius+1, 2*radius+1), (float(x), float(y)))
            mask = np.ones(patch.shape, np.float32)
            # Limit the influence of the screw drive; an empty hole still has a lip.
            cv2.circle(mask, (radius, radius), max(2, round(diameter * .33)), .12, -1)
            self.patches.append((radius, patch * mask, np.linalg.norm(patch * mask)))
        self.pivot = self.centers.mean(axis=0)
        self.radius = max(r for r, _, _ in self.patches)

    def align(self, image, pose, search):
        margin = self.radius + search
        lo, hi = self.centers.min(0) - margin, self.centers.max(0) + margin
        warp = pose.copy()
        warp[:, 2] += pose[:, :2] @ lo
        tile = cv2.warpAffine(image, warp, tuple((hi-lo+1).tolist()),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        maps = []
        for xy, (rad, template, norm) in zip(self.centers-lo, self.patches):
            x, y = xy
            pad = rad + search
            area = tile[y-pad:y+pad+1, x-pad:x+pad+1]
            corr = cv2.matchTemplate(area, template, cv2.TM_CCORR_NORMED)
            if norm < 20:
                corr.fill(0)
            maps.append(corr)
        # One hand can cover any subset. Unrelated local peaks must not vote for
        # different translations within the same rigid group.
        maps = np.asarray(maps)
        adjusted = np.stack([cv2.dilate(m, np.ones((7, 7), np.uint8)) for m in maps])
        scores = np.sort(.22 * maps + .78 * adjusted, axis=0)
        vote = scores[-min(3, len(scores)):].mean(axis=0)
        _, strength, _, peak = cv2.minMaxLoc(vote)
        offset = np.array(peak) - search
        moved = pose.copy()
        moved[:, 2] += pose[:, :2] @ offset
        return strength, moved, adjusted[:, peak[1], peak[0]]


def estimate(src, dst):
    if len(src) < 4:
        return None, None
    pose, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                 ransacReprojThreshold=3., maxIters=2500)
    if pose is None:
        return None, None
    inside = inliers.ravel().astype(bool)
    points = np.unique(np.round(src[inside], 0), axis=0)
    if (len(points) < 4 or not .6 <= np.linalg.norm(pose[0, :2]) <= 1.8
            or np.linalg.svd(points-points.mean(axis=0), compute_uv=False)[1] < 4):
        return None, inside
    return pose, inside


class VisibleParts:
    def __init__(self, reference, groups):
        self.sift = cv2.SIFT_create(contrastThreshold=.014)
        self.matcher = cv2.BFMatcher()
        gray = reduced(reference)
        filtered = bandpass(gray)
        self.parts = [Part(filtered, group) for group in groups]
        masks = []
        for part in self.parts:
            area = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(area, cv2.convexHull(part.centers.astype(np.int32)), 255)
            masks.append(cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (77, 77))))
        keys, self.descriptors = self.sift.detectAndCompute(gray, np.maximum.reduce(masks))
        self.points = np.float32([k.pt for k in keys]).reshape(-1, 2)
        x, y = np.rint(self.points).astype(int).T
        self.members = [mask[y, x] > 0 for mask in masks]

    def proposals(self, gray):
        shared, local = [], {}
        keys, features = self.sift.detectAndCompute(gray, None)
        if self.descriptors is None or features is None or len(features) < 2:
            return shared, local
        pairs = self.matcher.knnMatch(self.descriptors, features, k=2)
        unique = {}
        for first, second in pairs:
            if first.distance < .87 * second.distance:
                old = unique.get(first.trainIdx)
                if old is None or first.distance < old.distance:
                    unique[first.trainIdx] = first
        if len(unique) < 4:
            return shared, local
        matches = list(unique.values())
        indices = np.array([m.queryIdx for m in matches])
        src = self.points[indices]
        dst = np.float32([keys[m.trainIdx].pt for m in matches])
        for part, member in zip(self.parts, self.members):
            sel = member[indices]
            pose, _ = estimate(src[sel], dst[sel])
            if pose is not None:
                local[part.name] = pose
        # Nearby links may move together. Each such fit is only a search seed;
        # every group still has to agree with current pixels around its holes.
        for _ in range(4):
            pose, inside = estimate(src, dst)
            if inside is None or inside.sum() < 4:
                break
            if pose is not None:
                shared.append(pose)
            src, dst = src[~inside], dst[~inside]
        return shared, local

    def locate(self, gray, previous, recover, seeds=()):
        small = reduced(gray)
        image = bandpass(small)
        shared, local = self.proposals(small) if recover else ([], {})
        transforms, visible = {}, set()
        identities = []
        for part in self.parts:
            guesses = []
            for poses in (previous, *seeds):
                if part.name in poses:
                    old = poses[part.name].copy()
                    old[:, 2] *= SCALE
                    guesses.append((old, 6))
            if part.name in local:
                guesses.append((local[part.name], 10))
            guesses.extend((p, 26) for p in shared)
            hits = [part.align(image, p, radius) for p, radius in guesses]
            if not hits:
                continue
            hits.sort(key=lambda item: -item[0])
            score, pose, confidence = hits[0]
            if recover and score > .3:
                # Perspective and articulation change a link's scale and angle
                # slightly even when a neighbouring link supplies the seed.
                pivot = part.pivot
                anchor = pose[:, :2] @ pivot + pose[:, 2]
                for angle in (-5, 0, 5):
                    for scale in (.94, 1., 1.06):
                        adjustment = cv2.getRotationMatrix2D((0., 0.), angle, scale)
                        linear = pose[:, :2] @ adjustment[:, :2]
                        candidate = np.column_stack((linear, anchor-linear@pivot))
                        hits.append(part.align(image, candidate, 6))
                hits.sort(key=lambda item: -item[0])
                score, pose, confidence = hits[0]
            threshold = .60 if len(part.ids) == 1 else .53
            if score < threshold:
                continue
            positions = part.centers @ pose[:, :2].T + pose[:, 2]
            ambiguous = np.zeros(len(part.ids), dtype=bool)
            for other_score, other, _ in hits[1:]:
                if score - other_score > .055:
                    break
                other_xy = part.centers @ other[:, :2].T + other[:, 2]
                ambiguous |= np.linalg.norm(positions-other_xy, axis=1) > 8
            height, width = small.shape
            for n, (x, y), value, conflict in zip(part.ids, positions, confidence, ambiguous):
                if not conflict and value >= (.35 if score >= .65 else .48) and 0 <= x < width and 0 <= y < height:
                    visible.add(n)
                    identities.append((n, part.name, np.array([x, y])))
            if any(n in visible for n in part.ids):
                full = pose.copy()
                full[:, 2] /= SCALE
                transforms[part.name] = full
        # Identical holes on adjacent links can support competing identities.
        for i, (n, group, center) in enumerate(identities):
            for other, other_group, xy in identities[:i]:
                if group != other_group and np.linalg.norm(center - xy) < 8:
                    visible.difference_update((n, other))
        return transforms, visible

class LivePartSearch:
    """Run broad recovery outside the display loop; recheck every seed on the current frame."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='part-recovery')
        self.future = None
        self.submitted = -float('inf')
        self.owner = self.last_engine = self.last_image = None
        self.last_at = 0.

    def motion(self, engine, small):
        poses = {}
        groups, points = [], []
        for part in engine.part_locator.parts:
            prev = engine.transforms.get(part.name)
            if prev is not None:
                # Tracking image is half the width of the part matcher's working image.
                xy = (part.centers @ prev[:, :2].T + prev[:, 2]*SCALE) * .5
                points.extend(xy.tolist())
                groups.extend([part.name] * len(xy))
        if not points:
            return poses
        src = np.float32(points).reshape(-1, 1, 2)
        dst, forward, _ = cv2.calcOpticalFlowPyrLK(self.last_image, small, src, None)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(small, self.last_image, dst, None)
        valid = (forward.ravel() & reverse.ravel()).astype(bool)
        valid &= np.linalg.norm((back-src).reshape(-1, 2), axis=1) < 1
        shifts = (dst-src).reshape(-1, 2)
        groups = np.asarray(groups)
        for name, old in engine.transforms.items():
            selected = shifts[valid & (groups == name)]
            if len(selected):
                delta = np.median(selected, axis=0)
                if np.linalg.norm(delta) >= 1:
                    pose = old.copy()
                    pose[:, 2] += delta / (.5 * SCALE)
                    poses[name] = pose
        return poses

    def seeds(self, engine, upright, received):
        gray = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        result = []
        if engine is self.last_engine and 0 < received-self.last_at < 1.2:
            result.append(self.motion(engine, small))
        self.last_engine, self.last_image, self.last_at = engine, small, received
        if self.future is not None and self.future.done():
            completed, self.future = self.future, None
            poses, _ = completed.result()
            if engine is self.owner and 0 <= received-self.submitted <= 2.5:
                result.append(poses)
        if self.future is None and (engine is not self.owner or received-self.submitted >= 1.3):
            self.submitted, self.owner = received, engine
            self.future = self.executor.submit(engine.part_locator.locate, gray, {}, True)
        return result

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
