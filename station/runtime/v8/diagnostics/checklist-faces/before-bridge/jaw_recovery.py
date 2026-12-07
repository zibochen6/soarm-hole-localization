"""Recover a visible gripper face when v8 cannot establish a whole-arm view."""
import json
import math
from pathlib import Path

import cv2
import numpy as np


REFERENCES = Path(__file__).with_name('jaw_references')
FRAME_WIDTH = 450
JAW_REVISION = 2
ANGLE = np.arange(24) * (2 * np.pi / 24)


class HoleRim:
    """Measure an opening including its outside rim, at the scale of its jaw."""

    def __init__(self, image, center, axes, finger):
        self.center = np.asarray(center, np.float32)
        major, minor, angle = axes
        radians = np.deg2rad(angle)
        axes_xy = np.column_stack((major * np.cos(ANGLE), minor * np.sin(ANGLE)))
        rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
        self.rays = (axes_xy @ rotation.T).astype(np.float32)
        self.radius = int(np.ceil(1.45 * major))
        # The fixed finger is on another plane; allow parallax as the wrist tilts.
        self.search = int(np.ceil(major * (2.2 if finger else .8)))
        self.patch = self.crop(image, self.radius)
        edge = self.edge_contrast(image, self.center)
        self.support = edge >= 12
        self.min_edge = np.maximum(10, .25 * edge[self.support])
        self.min_texture = max(3., .17 * self.texture(image, self.center))

    def crop(self, image, radius):
        size = 2 * radius + 1
        return cv2.getRectSubPix(image, (size, size), tuple(self.center))

    def samples(self, image, center, fractions):
        xy = center + np.float32(fractions)[:, None, None] * self.rays
        return cv2.remap(image, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR).astype(np.float32)

    def edge_contrast(self, image, center):
        inner, outer = np.split(self.samples(image, center, [.69, .82, 1.15, 1.32]), 2)
        return np.median(outer, axis=0) - np.minimum(*inner)

    def texture(self, image, center):
        inside = self.samples(image, center, [.18, .42, .62])
        return np.percentile(inside, 90) - np.percentile(inside, 10)

    def offset(self, image):
        window = self.crop(image, self.radius + self.search)
        correlation = cv2.matchTemplate(window, self.patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(correlation)
        if score < .78 or np.count_nonzero(self.support) < 8:
            return None
        delta = np.asarray(location) - self.search
        center = (self.center + delta).astype(np.float32)
        if self.texture(image, center) < self.min_texture:
            return None
        supported = self.edge_contrast(image, center)[self.support] >= self.min_edge
        if np.mean(supported) < .65:
            return None
        return delta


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
        self.rims = {name: HoleRim(self.appearance, self.holes[name], axes, name[1:] in ('01', '02'))
                     for name, axes in spec.get('rims', {}).items()}
        self.side = next(iter(self.holes))[0]
        self.scale = FRAME_WIDTH / spec['reference_width']
        self.mask = np.zeros_like(self.tile)
        cv2.fillPoly(self.mask, [np.int32(spec['mask'])], 255)
        tile = cv2.resize(self.tile, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(self.mask, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
        keys, self.descriptors = extractor().detectAndCompute(tile, mask)
        self.coords = np.float32([k.pt for k in keys]) / self.scale
        self.plate = np.float32([p for n, p in self.holes.items() if n[1:] not in ('01', '02')])

    def registrations(self, coords, descriptors):
        neighbors = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, descriptors, k=2)
        matches = {}
        for pair in neighbors:
            if len(pair) != 2:
                continue
            best, second = pair
            if best.distance <= (58 if self.rims else 55) and best.distance < .80 * second.distance:
                previous = matches.get(best.trainIdx)
                if previous is None or best.distance < previous.distance:
                    matches[best.trainIdx] = best
        if len(matches) < 9:
            return
        a = self.coords[[m.queryIdx for m in matches.values()]]
        b = coords[list(matches)]
        fits = [(cv2.estimateAffine2D, 2.5, a, b)]
        if self.rims:
            fits.append((cv2.estimateAffinePartial2D, 3.0, a, b))
            # A moving finger and the screw plate need not share one affine map.
            plate = np.linalg.norm(a[:, None, :] - self.plate[None, :, :], axis=2).min(axis=1) < 62
            if np.count_nonzero(plate) >= 9:
                fits.append((cv2.estimateAffinePartial2D, 3.0, a[plate], b[plate]))
        for fit, threshold, anchors, pixels in fits:
            matrix, keep = fit(anchors, pixels, method=cv2.RANSAC, ransacReprojThreshold=threshold,
                               maxIters=650 if self.rims else 350, confidence=.99)
            if matrix is None:
                continue
            linear = matrix[:, :2]
            if self.rims:
                keep = np.linalg.norm(a @ linear.T + matrix[:, 2] - b, axis=1) < 3.2
            inliers = a[keep.ravel().astype(bool)]
            ratio = .25 if self.rims and len(inliers) >= 14 else .46
            if len(inliers) < 9 or len(inliers) < ratio * len(a):
                continue
            scales = np.linalg.svd(linear, compute_uv=False) / self.scale
            if np.linalg.det(linear) <= 0 or scales[1] < .57 or scales[0] > 1.85 or scales[0]/scales[1] > 1.5:
                continue
            cells = np.unique(np.floor(inliers / 12), axis=0)
            if len(cells) < 6 or cv2.contourArea(cv2.convexHull(inliers)) < 800:
                continue
            distance = np.linalg.norm(inliers[:, None, :] - self.plate[None, :, :], axis=2)
            near = distance.min(axis=1)
            if np.count_nonzero(near < 21) < 3:
                continue
            # A square of similar heads is ambiguous by itself. When few features
            # on the rest of the jaw match, both separate finger openings must
            # be measured too, and the plate must match at three distinct heads.
            needs_finger = np.count_nonzero(near > 29) < 3
            if needs_finger and (not self.rims or np.count_nonzero(distance.min(axis=0) < 21) < 3):
                continue
            yield matrix, needs_finger

    def locate(self, native, coords, descriptors):
        best = []
        for matrix, needs_finger in self.registrations(coords, descriptors):
            points = self.measure(native, matrix)
            if needs_finger and sum(p['id'][1:] in ('01', '02') for p in points) < 2:
                continue
            if len(points) > len(best):
                best = points
            if len(best) == len(self.holes):
                break
        return best

    def texture_offset(self, tile, center):
        x, y = np.rint(center).astype(int)
        radius, search = 11, 8
        ref = self.appearance[y-radius:y+radius+1, x-radius:x+radius+1]
        current = tile[y-radius-search:y+radius+search+1, x-radius-search:x+radius+search+1]
        corr = cv2.matchTemplate(current, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(corr)
        if score < .79:
            return None
        matched = current[dy:dy+len(ref), dx:dx+len(ref)]
        # The center must retain its texture even when a wire at the rim matches.
        inner = np.s_[4:-4, 4:-4]
        u, v = ref[inner].astype(np.float32), matched[inner].astype(np.float32)
        u -= u.mean()
        v -= v.mean()
        if np.linalg.norm(v) < max(35, .35 * np.linalg.norm(u)):
            return None
        score_inner = np.sum(u*v) / max(1., np.linalg.norm(u) * np.linalg.norm(v))
        if score_inner < .69 and not (score >= .89 and score_inner >= .48
                                      and recess_contrast(matched) >= max(12, .45 * recess_contrast(ref))):
            return None
        return np.array([dx-search, dy-search])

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
            rim = self.rims.get(name)
            offset = rim.offset(tile) if rim else self.texture_offset(tile, center)
            if offset is None:
                continue
            xy = matrix @ [*(np.array(center) + offset), 1]
            margin = np.max(np.abs(rim.rays @ matrix[:, :2].T), axis=0) if rim else (0, 0)
            if not (margin[0] <= xy[0] < FRAME_WIDTH-margin[0] and margin[1] <= xy[1] < 800-margin[1]):
                continue
            offsets.append(offset)
            points.append(dict(id=name, x=round(float(xy[0]), 2), y=round(float(xy[1]), 2),
                               method='jaw-rim' if rim else 'jaw-pixels'))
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
        self.jaw_ids = {s: set().union(*(face.holes.keys() for face in self.faces if face.side == s))
                        for s in 'LR'}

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
        side = output['side']
        recorded = {p['id']: p for p in output['points']}
        if side in self.jaw_ids and self.jaw_ids[side] <= recorded.keys():
            return output
        if gray is None:
            gray = cv2.cvtColor(cv2.resize(native, (450, 800), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
        coords, descriptors = self.features(gray, output.get('boxes', {}))
        if descriptors is None or len(descriptors) < 9:
            return output
        found = []
        for face in self.faces:
            if side != 'U' and face.side != side:
                continue
            points = face.locate(native, coords, descriptors)
            if points:
                found.append((face.side, points))
        if not found or len({s for s, _ in found}) != 1:
            return output
        side = found[0][0]
        # Adjacent views can match the same physical jaw. Shared IDs must land
        # on the same pixels before either view can contribute another hole.
        combined = {}
        for _, points in sorted(found, key=lambda match: -len(match[1])):
            for point in points:
                name = point['id']
                existing = recorded.get(name) or combined.get(name)
                if existing and math.hypot(point['x']-existing['x'], point['y']-existing['y']) > 5:
                    return output
                combined.setdefault(name, point)
        additions = {n: p for n, p in combined.items() if n not in recorded and
                     all(math.hypot(p['x']-q['x'], p['y']-q['y']) >= 5.8 for q in recorded.values())}
        if not additions:
            return output
        points = sorted([*recorded.values(), *additions.values()], key=lambda p: p['id'])
        # The continuity pass can promote filtered whole-arm candidates from its
        # previous frame. Only this part has established an identity in this view.
        trace = dict(output.get('trace', {})) if recorded else {}
        trace.update({n: dict(stage='shown', method=p['method']) for n, p in additions.items()})
        return dict(output, side=side, points=points, trace=trace, jaw_only=not recorded)
