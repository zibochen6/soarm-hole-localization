"""In-memory right-wall inspection; registration and visual verdicts are independent."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

import right_inspection as base


@dataclass(frozen=True)
class HoleResult:
    center: tuple | None
    diameter: float
    status: str
    reason: str
    configured: str
    location: str = ''
    quality: float | None = None
    location_reason: str = ''
    appearance_center: tuple | None = None


def confirm_state(history, number, center, status, reason):
    if center is None or status == 'review':
        history.pop(number, None)
        return status, reason
    last, count, old_center = history.get(number, (None, 0, center))
    count = count+1 if status == last and np.linalg.norm(np.subtract(center, old_center)) <= 3 else 1
    history[number] = (status, min(3, count), center)
    return ('review', f'等待连续一致判定 ({count}/3)') if count < 3 else (status, reason)


def response(gray, center, patch, offset, bounds):
    """Template response indexed by a common displacement, even near image edges."""
    x, y = np.asarray(center, dtype=int) + np.asarray(offset, dtype=int)
    r = patch.shape[0] // 2
    bx, by = bounds
    x0, y0 = max(0, x-r-bx), max(0, y-r-by)
    x1, y1 = min(gray.shape[1], x+r+bx+1), min(gray.shape[0], y+r+by+1)
    output = np.full((2*by+1, 2*bx+1), -1, np.float32)
    if x1-x0 < patch.shape[1] or y1-y0 < patch.shape[0]:
        return output
    score = cv2.matchTemplate(gray[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
    lx, ly = x0-(x-r-bx), y0-(y-r-by)
    output[ly:ly+score.shape[0], lx:lx+score.shape[1]] = score
    return output


def joint_registration(gray, anchors, offset=(0, 0), bounds=(200, 200)):
    """Require shared evidence from every structural anchor before moving a hole group."""
    planes = [response(gray, center, patch, offset, bounds) for center, patch in anchors]
    kernel = np.ones((13, 13), np.uint8)
    joint = np.mean([cv2.dilate(plane, kernel) for plane in planes], axis=0)
    _, peak, _, (x, y) = cv2.minMaxLoc(joint)
    other = joint.copy()
    other[max(0, y-14):y+15, max(0, x-14):x+15] = -1
    if peak < .76 or peak - other.max() < .045:
        return None
    src, dst, scores = [], [], []
    for (center, _), plane in zip(anchors, planes):
        x0, y0 = max(0, x-8), max(0, y-8)
        _, score, _, (u, v) = cv2.minMaxLoc(plane[y0:y+9, x0:x+9])
        if score < .55:
            return None
        displacement = np.asarray(offset) + [x0+u-bounds[0], y0+v-bounds[1]]
        src.append(center)
        dst.append(np.asarray(center)+displacement)
        scores.append(score)
    weak_anchor = min(scores) < .58
    if weak_anchor and sum(score >= .84 for score in scores) < 2:
        return None
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    shifts = dst-src
    median = np.median(shifts, axis=0)
    if np.max(np.linalg.norm(shifts-median, axis=1)) > 13:
        return None
    # Use the similarity transform only when all measured anchors agree. Otherwise
    # leave precise centers to the independently validated local hole rims.
    design = np.zeros((len(src)*2, 4))
    design[0::2] = np.column_stack((src[:, 0], -src[:, 1], np.ones(len(src)), np.zeros(len(src))))
    design[1::2] = np.column_stack((src[:, 1], src[:, 0], np.zeros(len(src)), np.ones(len(src))))
    a, b, tx, ty = np.linalg.lstsq(design, dst.ravel(), rcond=None)[0]
    matrix = np.array([[a, -b, tx], [b, a, ty]])
    residual = np.linalg.norm(src@matrix[:, :2].T + matrix[:, 2]-dst, axis=1).max()
    if not (.94 <= np.hypot(a, b) <= 1.06 and abs(np.degrees(np.arctan2(b, a))) <= 5 and residual <= 3):
        if weak_anchor:
            return None
        matrix = np.array([[1, 0, median[0]], [0, 1, median[1]]], dtype=float)
    return matrix, tuple(np.rint(median).astype(int))


ANGLES = np.arange(48)*2*np.pi/48
COS, SIN = np.cos(ANGLES).astype(np.float32), np.sin(ANGLES).astype(np.float32)


def refine_rim(gray, prediction, diameter, search=14):
    """Find a dark circular rim independently of the screw head or slot."""
    center = np.rint(prediction).astype(int)
    radius = diameter/2
    extent = int(np.ceil(radius*1.18+search+4))
    patch = base.crop(gray, tuple(center), extent)
    if patch is None:
        return None
    patch = cv2.GaussianBlur(patch, (3, 3), .7)
    ys, xs = np.mgrid[-search:search+1, -search:search+1]
    offsets = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float32)
    penalty = np.linalg.norm(offsets, axis=1)*.6
    best = None
    for r in np.linspace(.85*radius, 1.15*radius, 6):
        x = extent+offsets[:, 0, None]+r*COS
        y = extent+offsets[:, 1, None]+r*SIN
        outer = cv2.remap(patch, x+2*COS, y+2*SIN, cv2.INTER_LINEAR).astype(np.float32)
        inner = cv2.remap(patch, x-2*COS, y-2*SIN, cv2.INTER_LINEAR).astype(np.float32)
        gradient = outer-inner
        coverage = np.mean(gradient > 10, axis=1)
        # All quadrants need some supporting rim pixels; one straight edge is insufficient.
        quadrants = np.mean((gradient > 10).reshape(-1, 4, 12), axis=2).min(axis=1)
        score = np.mean(np.maximum(gradient, 0), axis=1)+15*coverage-penalty
        score[(coverage < .56) | (quadrants < .25)] = -1
        j = int(np.argmax(score))
        if best is None or score[j] > best[0]:
            best = (float(score[j]), center+offsets[j], float(r))
    if best is None or best[0] < 27:
        return None
    return best[1], 2*best[2]


def visual_state(gray, center, diameter):
    """Conservative prototype: slot texture vs a smooth, enclosed cavity.

    These thresholds are visual hypotheses, not a validated production classifier.
    Both ambiguous and poor-quality observations abstain.
    """
    size = max(13, int(round(diameter)))
    patch = cv2.getRectSubPix(gray, (size, size), tuple(map(float, center)))
    patch = cv2.resize(patch, (41, 41), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[-20:21, -20:21]
    radii = np.hypot(xx, yy)
    interior = radii < 12
    values = patch[interior]
    if np.mean(values >= 248) > .10 or np.mean(values <= 7) > .55:
        return "review", "孔内过曝或阴影遮住细节"
    lap = float(cv2.Laplacian(patch, cv2.CV_32F)[interior].var())
    texture = float(values.std())
    harmonics = []
    for r in (5, 8, 11):
        v = cv2.remap(patch, (20+r*COS)[None, :], (20+r*SIN)[None, :], cv2.INTER_LINEAR)[0]
        harmonics.append(np.mean(v*np.exp(-4j*ANGLES)))
    # A cross should have aligned four-fold structure across more than one radius.
    cross = abs(np.mean(harmonics))
    if lap >= 220 and texture >= 36 and cross >= 7:
        return "installed", "螺丝槽纹理（规则试判）"
    # A smooth bowl must be visibly illuminated, rather than simply black.
    if 30 <= float(np.median(values)) <= 185 and texture <= 32 and lap <= 160 and cross < 5.5:
        return "missing", "连续孔缘内呈平滑空腔（规则试判）"
    return "review", "槽纹与空腔特征不明确"


class LiveInspector:
    def __init__(self, root: Path):
        self.config = base.load_template(root)
        reference = cv2.cvtColor(base.upright(base.read_image(root/self.config['reference'])), cv2.COLOR_BGR2GRAY)
        self.groups = []
        for group in self.config['groups']:
            if not group['enabled']:
                continue
            anchors = []
            for anchor in group['anchors']:
                center = tuple(anchor['center'])
                patch = base.crop(reference, center, anchor['radius'])
                if patch is None or patch.std() < 7:
                    raise ValueError(f"{group['name']} 锚点无效")
                anchors.append((center, patch))
            self.groups.append((group, anchors))
        self.holes = {h['id']: h for group, _ in self.groups for h in group['holes']}
        self.reset()

    def reset(self):
        self.offsets = {}
        self.reacquire_at = {}
        self.rim_offsets = {}
        self.history = {}

    def empty(self, reason):
        return {n: HoleResult(None, h['diameter'], 'review', reason, h['state']) for n, h in self.holes.items()}

    def inspect(self, frame):
        upright = base.upright(frame)
        gray = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY)
        rows = {}
        for group, anchors in self.groups:
            name = group['name']
            prior = self.offsets.get(name)
            registration = joint_registration(gray, anchors, prior, (22, 22)) if prior is not None else None
            if registration is None and monotonic() >= self.reacquire_at.get(name, 0):
                registration = joint_registration(gray, anchors)
                if registration is None:
                    registration = joint_registration(gray, anchors, bounds=(400, 200))
                # A missing group must not monopolize the live frame budget while
                # another group can still be tracked.
                self.reacquire_at[name] = monotonic()+.6 if registration is None else 0
            if registration is not None:
                warp, self.offsets[name] = registration
            else:
                self.offsets.pop(name, None)
            for hole in group['holes']:
                number, configured = hole['id'], hole['state']
                diameter = hole['diameter']
                center, status, reason = None, 'review', '部件定位失败：请确认该部件完整入画并检查复位或遮挡'
                if registration is not None:
                    prediction = warp@[*hole['center'], 1]
                    expected = diameter*np.linalg.norm(warp[0, :2])
                    shift = self.rim_offsets.get(number)
                    rim = refine_rim(gray, prediction+shift, expected, 5) if shift is not None else None
                    if rim is None:
                        rim = refine_rim(gray, prediction, expected)
                    reason = '未找到连续孔缘：遮挡或孔位偏移'
                    if rim is not None:
                        center, diameter = rim
                        if np.linalg.norm(center-prediction) <= 18:
                            self.rim_offsets[number] = center-prediction
                            status, reason = visual_state(gray, center, diameter)
                        else:
                            center = None
                if center is None:
                    self.rim_offsets.pop(number, None)
                status, reason = confirm_state(self.history, number, center, status, reason)
                rows[number] = HoleResult(tuple(map(float, center)) if center is not None else None,
                                          float(diameter), status, reason, configured)
        return upright, rows


def annotated(frame, rows):
    image = frame.copy()
    for number, row in rows.items():
        if row.center is not None:
            base.draw_hole(image, number, row.center, row.diameter, row.status)
    return image
