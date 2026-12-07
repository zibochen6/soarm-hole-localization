"""Recover a visible gripper face when v8 cannot establish a whole-arm view."""
import json
from pathlib import Path

import cv2
import numpy as np


REFERENCES = Path(__file__).with_name('jaw_references')
FRAME_WIDTH = 450


def extractor():
    return cv2.ORB_create(nfeatures=1200, edgeThreshold=8, patchSize=23,
                          nlevels=5, scaleFactor=1.18, fastThreshold=8)


def recess_contrast(patch):
    rim = np.r_[patch[:3].ravel(), patch[-3:].ravel(),
                patch[3:-3, :3].ravel(), patch[3:-3, -3:].ravel()]
    return float(np.median(rim) - np.median(patch[8:15, 8:15]))


class JawFace:
    def __init__(self, name, spec):
        self.name = name
        self.tile = cv2.imread(str(REFERENCES / (name + '.png')), cv2.IMREAD_GRAYSCALE)
        if self.tile is None:
            raise ValueError(f'Missing jaw reference {name}')
        self.holes = spec['holes']
        self.appearance = cv2.GaussianBlur(self.tile, (0, 0), 1.6)
        self.side = next(iter(self.holes))[0]
        self.scale = FRAME_WIDTH / spec['reference_width']
        self.mask = np.zeros_like(self.tile)
        cv2.fillPoly(self.mask, [np.int32(spec['mask'])], 255)
        tile = cv2.resize(self.tile, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(self.mask, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
        keys, self.descriptors = extractor().detectAndCompute(tile, mask)
        self.coords = np.float32([k.pt for k in keys]) / self.scale
        self.plate = np.float32([p for n, p in self.holes.items() if n[1:] not in ('01', '02')])

    def register(self, coords, descriptors):
        neighbors = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, descriptors, k=2)
        matches = {}
        for pair in neighbors:
            if len(pair) != 2:
                continue
            best, second = pair
            if best.distance <= 55 and best.distance < .80 * second.distance:
                previous = matches.get(best.trainIdx)
                if previous is None or best.distance < previous.distance:
                    matches[best.trainIdx] = best
        if len(matches) < 9:
            return None
        a = self.coords[[m.queryIdx for m in matches.values()]]
        b = coords[list(matches)]
        matrix, keep = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                            maxIters=350, confidence=.99)
        if matrix is None:
            return None
        inliers = a[keep.ravel().astype(bool)]
        if len(inliers) < 9 or len(inliers) < .46 * len(a):
            return None
        linear = matrix[:, :2]
        scales = np.linalg.svd(linear, compute_uv=False) / self.scale
        if np.linalg.det(linear) <= 0 or scales[1] < .57 or scales[0] > 1.85 or scales[0]/scales[1] > 1.5:
            return None
        # Both the plate and its surroundings must agree. Four similar screw heads
        # alone cannot identify a face. Require genuinely separate image locations.
        cells = np.unique(np.floor(inliers / 12), axis=0)
        if len(cells) < 6 or cv2.contourArea(cv2.convexHull(inliers)) < 800:
            return None
        distance = np.linalg.norm(inliers[:, None, :] - self.plate[None, :, :], axis=2).min(axis=1)
        if np.count_nonzero(distance < 21) < 3 or np.count_nonzero(distance > 29) < 3:
            return None
        return matrix

    def measure(self, native, matrix):
        # Rectify only the jaw, sampling the current source at the resolution of
        # the reference. Never reuse a projected hole without local pixel evidence.
        height, width = native.shape[:2]
        transform = matrix.copy()
        transform[0] *= width / FRAME_WIDTH
        transform[1] *= height / 800
        tile = cv2.warpAffine(native, transform, self.tile.shape[::-1],
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        if tile.ndim == 3:
            tile = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        tile = cv2.GaussianBlur(tile, (0, 0), 1.6)
        points = []
        offsets = []
        for name, center in self.holes.items():
            x, y = np.rint(center).astype(int)
            radius, search = 11, 8
            ref = self.appearance[y-radius:y+radius+1, x-radius:x+radius+1]
            current = tile[y-radius-search:y+radius+search+1, x-radius-search:x+radius+search+1]
            corr = cv2.matchTemplate(current, ref, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(corr)
            if score < .79:
                continue
            matched = current[dy:dy+len(ref), dx:dx+len(ref)]
            # The hole itself must retain contrast. A matching corner or wire at
            # the edge of a patch can survive even when a finger covers the center.
            inner = np.s_[4:-4, 4:-4]
            u, v = ref[inner].astype(np.float32), matched[inner].astype(np.float32)
            u -= u.mean()
            v -= v.mean()
            if np.linalg.norm(v) < max(35, .35 * np.linalg.norm(u)):
                continue
            inner_score = np.sum(u*v) / max(1., np.linalg.norm(u) * np.linalg.norm(v))
            # Highlights rotate inside a screw socket. Allow that difference only
            # when the surrounding rim and the actual dark recess still agree.
            if inner_score < .69 and not (score >= .89 and inner_score >= .48
                                           and recess_contrast(matched) >= max(12, .45 * recess_contrast(ref))):
                continue
            offset = np.array([dx-search, dy-search])
            xy = matrix @ [*(np.array(center) + offset), 1]
            if not (0 <= xy[0] < FRAME_WIDTH and 0 <= xy[1] < 800):
                continue
            offsets.append(offset)
            points.append(dict(id=name, x=round(float(xy[0]), 2), y=round(float(xy[1]), 2),
                               method='jaw-pixels'))
        if len(points) < 3:
            return []
        shift = np.median(offsets, axis=0)
        points = [p for p, offset in zip(points, offsets)
                  if p['id'][1:] in ('01', '02') or np.linalg.norm(offset-shift) <= 6]
        if sum(p['id'][1:] not in ('01', '02') for p in points) < 3:
            return []
        return sorted(points, key=lambda point: point['id'])


class JawRecovery:
    def __init__(self):
        specs = json.loads((REFERENCES / 'profiles.json').read_text())
        self.faces = [JawFace(name, spec) for name, spec in specs.items()]

    @staticmethod
    def features(gray, boxes):
        detector = extractor()
        jaws = [box['xyxy'] for name, box in boxes.items()
                if name.endswith(('_G01', '_G02')) and box['confidence'] >= .22]
        if jaws:
            x, y = np.min(np.asarray(jaws)[:, :2], axis=0)
            right, bottom = np.max(np.asarray(jaws)[:, 2:], axis=0)
            pad = max(62, min(130, max(right-x, bottom-y) * 1.6))
            x, y = max(0, int(x-pad)), max(0, int(y-pad))
            keys, desc = detector.detectAndCompute(gray[y:int(bottom+pad), x:int(right+pad)], None)
            return np.float32([k.pt for k in keys]).reshape(-1, 2) + (x, y), desc
        # Give both halves a feature budget when the network has no jaw proposal.
        # Overlap keeps descriptors valid for a jaw crossing the boundary.
        coords, descriptors = [], []
        mid = len(gray) // 2
        for start, end in ((0, mid+48), (mid-48, len(gray))):
            keys, desc = detector.detectAndCompute(gray[start:end], None)
            if desc is None:
                continue
            xy = np.float32([k.pt for k in keys]) + (0, start)
            keep = xy[:, 1] < mid if start == 0 else xy[:, 1] >= mid
            coords.append(xy[keep])
            descriptors.append(desc[keep])
        if not coords:
            return None, None
        return np.vstack(coords).astype(np.float32), np.vstack(descriptors)

    def recover(self, native, output, gray=None):
        if output['side'] != 'U' or output['points']:
            return output
        if gray is None:
            gray = cv2.cvtColor(cv2.resize(native, (450, 800), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
        coords, descriptors = self.features(gray, output.get('boxes', {}))
        if descriptors is None or len(descriptors) < 9:
            return output
        found = []
        for face in self.faces:
            matrix = face.register(coords, descriptors)
            if matrix is not None:
                points = face.measure(native, matrix)
                if points:
                    found.append((face.side, points))
        if len(found) != 1:
            return output
        side, points = found[0]
        # The continuity pass can promote filtered whole-arm candidates from its
        # previous frame. Only this part has established an identity in this view.
        trace = {p['id']: dict(stage='shown', method=p['method']) for p in points}
        return dict(output, side=side, points=points, trace=trace, jaw_only=True)
