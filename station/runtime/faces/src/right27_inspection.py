"""Locate the v4 right-wall holes in live frames using independent part transforms."""
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from part_localization import VisibleParts
import aruco_prior
import installed_reference
import screw_validation
import live_inspection as live
import right_inspection as base


PROFILE = Path(__file__).with_name('right27-profile.json')
COARSE_SCALE = 4
COARSE_BOUNDS = 400 // COARSE_SCALE, 200 // COARSE_SCALE
WIDE_TOLERANCE = np.ones((9, 9), np.uint8)
TRACK_SEARCH = 9
SEEDED_SEARCH = 17
WIDE_SEARCH = 24
MATCH_PENALTY = {
    n: np.hypot.outer(np.arange(-n, n + 1), np.arange(-n, n + 1)).astype(np.float32) * .003
    for n in (TRACK_SEARCH, SEEDED_SEARCH, WIDE_SEARCH)
}
RIM_ANGLES = np.arange(32) * (2 * np.pi / 32)
RIM_DIRECTIONS = np.column_stack((np.cos(RIM_ANGLES), np.sin(RIM_ANGLES))).astype(np.float32)


@dataclass(frozen=True)
class LocatorSettings:
    anchor_floor: float = .57
    ransac_px: float = 4
    rim_delta: float = 8
    rim_coverage: float = .48
    rim_score: float = 15


DEFAULT_SETTINGS = LocatorSettings()


@dataclass
class InspectionTrace:
    group: str
    hole: str
    gray: np.ndarray | None = None
    part: dict | None = None
    attempts: list = field(default_factory=list)
    coarse: dict | None = None
    rim: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Anchor:
    center: np.ndarray
    patch: np.ndarray
    coarse_center: tuple
    coarse_patch: np.ndarray


@dataclass(frozen=True)
class Rim:
    center: np.ndarray
    samples: np.ndarray
    shifts: np.ndarray
    penalty: np.ndarray
    extent: np.ndarray
    partial: bool


def load_profile(root):
    path = root / PROFILE.name
    return load_profile_data(json.loads((path if path.exists() else PROFILE).read_text(encoding='utf-8')))


def load_profile_data(data):
    if data['schema'] != 1:
        raise ValueError('27 孔标定文件版本不受支持')
    names = [group['name'] for group in data['groups']]
    if len(set(names)) != len(names):
        raise ValueError('部件组名不能重复')
    for group in data['groups']:
        for hole in group['holes']:
            size = np.asarray(hole['size'], dtype=float)
            if size.shape != (2,) or not np.all((12 <= size) & (size <= 120)):
                raise ValueError(f"{hole['id']} 的孔径无效")
            hole['diameter'] = float(np.sqrt(size.prod()))
    base.validate_template(data)
    if {hole['id'] for group in data['groups'] for hole in group['holes']} != {
        f'R{i:02d}' for i in range(1, 28)
    }:
        raise ValueError('27 孔标定必须包含完整的 R01–R27')
    return data


def coarse_image(gray):
    return cv2.resize(gray, None, fx=1 / COARSE_SCALE, fy=1 / COARSE_SCALE,
                      interpolation=cv2.INTER_AREA)


def anchor_match(gray, anchor, prior, search, settings=DEFAULT_SETTINGS, trace=None):
    predicted = prior[:, :2] @ anchor.center + prior[:, 2]
    x, y = np.rint(predicted).astype(int)
    patch = anchor.patch
    radius = patch.shape[0] // 2
    left = max(0, x - radius - search)
    top = max(0, y - radius - search)
    right = min(gray.shape[1], x + radius + search + 1)
    bottom = min(gray.shape[0], y + radius + search + 1)
    if trace is not None:
        trace.update(reference=anchor.patch, source=anchor.center, predicted=predicted,
                     origin=(left, top))
    if min(right - left, bottom - top) < patch.shape[0]:
        if trace is not None:
            trace['reason'] = '搜索窗口出画'
        return None
    field = gray[top:bottom, left:right]
    linear = prior[:, :2]
    if np.max(np.abs(linear - np.eye(2))) > .013:
        patch = cv2.warpAffine(patch, np.column_stack((linear, radius - linear @ [radius, radius])),
                               patch.shape[::-1], borderMode=cv2.BORDER_REFLECT_101)
    scores = cv2.matchTemplate(field, patch, cv2.TM_CCOEFF_NORMED)
    lx, ly = left - (x - radius - search), top - (y - radius - search)
    penalty = MATCH_PENALTY[search][ly:ly + scores.shape[0], lx:lx + scores.shape[1]]
    penalized = scores - penalty
    _, _, _, (u, v) = cv2.minMaxLoc(penalized)
    score = float(scores[v, u])
    du, dv = u + lx - search, v + ly - search
    if trace is not None:
        trace.update(template=patch, window=field, scores=scores, penalized=penalized,
                     peak=(u, v), score=score, penalized_score=float(penalized[v, u]))
    if score < settings.anchor_floor or max(abs(du), abs(dv)) == search:
        if trace is not None:
            trace['reason'] = '相关分低于门槛' if score < settings.anchor_floor else '峰值落在搜索边界'
        return None
    matched = np.array([x + du, y + dv], dtype=float)
    if 0 < u < scores.shape[1] - 1 and 0 < v < scores.shape[0] - 1:
        before = np.array([scores[v, u - 1], scores[v - 1, u]])
        after = np.array([scores[v, u + 1], scores[v + 1, u]])
        curvature = 2 * score - before - after
        subpixel = np.divide((after - before) * .5, curvature, out=np.zeros(2),
                             where=curvature > 1e-5)
        matched += subpixel.clip(-.5, .5)
    if trace is not None:
        trace['matched'] = matched
    return matched, score


def verify_transform(gray, anchors, prior, search, settings=DEFAULT_SETTINGS, trace=None,
                     keep_linear=False, support=None):
    source, target, scores, indices = [], [], [], []
    for anchor in anchors:
        detail = {} if trace is not None else None
        hit = anchor_match(gray, anchor, prior, search, settings, detail)
        if trace is not None:
            if hit is not None:
                indices.append(len(trace['anchors']))
            trace['anchors'].append(detail)
        if hit is not None:
            source.append(anchor.center)
            target.append(hit[0])
            scores.append(hit[1])
    if len(source) < 3:
        if trace is not None:
            trace['reason'] = '部件锚点不足'
        return None, '部件锚点不足'
    source, target = np.array(source), np.array(target)
    matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                 ransacReprojThreshold=settings.ransac_px, maxIters=48)
    if matrix is not None:
        valid = inliers.ravel().astype(bool)
        supported = source[valid]
        scale = np.hypot(*matrix[0, :2])
        angle = np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))
        spread = (np.linalg.svd(supported - supported.mean(axis=0), compute_uv=False)[1]
                  if len(supported) >= 3 else 0)
        score_floor = .74 if search > TRACK_SEARCH else .68
        median = np.median(np.asarray(scores)[valid]) if valid.any() else 0
        accepted = (len(supported) >= 3 and spread >= 10 and .87 <= scale <= 1.16
                    and abs(angle) <= 10 and median >= score_floor)
        if trace is not None:
            projected = source @ matrix[:, :2].T + matrix[:, 2]
            trace.update(matrix=matrix, scale=float(scale), rotation=float(angle), spread=float(spread),
                         median=float(median), score_floor=score_floor, accepted=bool(accepted))
            for index, inside, point, residual in zip(indices, valid, projected,
                                                      np.linalg.norm(projected - target, axis=1)):
                trace['anchors'][index].update(inlier=bool(inside), projected=point,
                                               error=float(residual))
        if accepted:
            if keep_linear:
                # Anchors validated the seed; refitting scale from the few
                # in-frame anchors would distort rim predictions near edges.
                translation = np.mean(target - source @ prior[:, :2].T, axis=0)
                matrix = np.column_stack((prior[:, :2], translation))
            if support is not None:
                support[:] = [(tuple(xy), tuple(pos))
                              for xy, pos, score in zip(supported, target[valid], np.asarray(scores)[valid])
                              if score >= .74]
            return matrix, ''
    if trace is not None:
        trace['reason'] = '部件锚点几何不一致'
    return None, '部件锚点几何不一致'


def traced_verify(gray, anchors, prior, search, settings, trace, mode, keep_linear=False, support=None):
    attempt = None
    if trace is not None:
        attempt = dict(mode=mode, radius=search, anchors=[], accepted=False)
        trace.attempts.append(attempt)
    return verify_transform(gray, anchors, prior, search, settings, attempt, keep_linear, support)


def reacquire(gray, small, anchors, settings=DEFAULT_SETTINGS, trace=None, support=None):
    planes = [cv2.dilate(live.response(small, anchor.coarse_center, anchor.coarse_patch,
                                       (0, 0), COARSE_BOUNDS), WIDE_TOLERANCE)
              for anchor in anchors]
    stack = np.asarray(planes)
    # One patch can be hidden even when three or more anchors still identify the part.
    joint = (stack.sum(axis=0) - stack.min(axis=0)) / (len(planes) - 1)
    if trace is not None:
        trace.coarse = dict(gray=small, planes=planes, joint=joint.copy(), candidates=[], minimum=.63)
    reason = '未找到可靠部件锚点'
    for index in range(3):
        _, score, _, (x, y) = cv2.minMaxLoc(joint)
        if trace is not None and index == 0:
            trace.coarse.update(peak=(x, y), peak_score=float(score))
        if score < .63:
            break
        offset = (np.array([x, y]) - COARSE_BOUNDS) * COARSE_SCALE
        initial = np.column_stack((np.eye(2), offset))
        if trace is not None:
            trace.coarse['candidates'].append(dict(peak=(x, y), offset=offset, score=float(score)))
        matrix, reason = traced_verify(gray, anchors, initial, WIDE_SEARCH, settings, trace, 'wide', support=support)
        if matrix is not None:
            return matrix, ''
        joint[max(0, y - 9):y + 10, max(0, x - 9):x + 10] = -1
    if trace is not None:
        trace.coarse['reason'] = reason
    return None, reason


def scene_prior(group_centers, transforms):
    """A coarse seed for an untracked part; each part still verifies its own anchors."""
    if len(transforms) < 3:
        return None
    source = np.asarray([group_centers[name] for name in transforms])
    if np.linalg.svd(source - source.mean(axis=0), compute_uv=False)[1] < 55:
        return None
    target = np.asarray([transforms[name] @ [*group_centers[name], 1] for name in transforms])
    matrix, _ = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
                                     ransacReprojThreshold=18, maxIters=50)
    if matrix is not None:
        singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
        if .84 <= singular[1] <= singular[0] <= 1.22 and np.linalg.det(matrix[:, :2]) > 0:
            return matrix
    return None


def make_rim(hole, others):
    center = np.asarray(hole['center'], dtype=np.float32)
    axes = np.asarray(hole['size'], dtype=np.float32) / 2
    nearest = min((np.linalg.norm(center - other['center']) for other in others
                   if other is not hole), default=40)
    limit = min(10, nearest * .29, min(axes) * .70)
    grid = np.arange(-(int(limit) // 2), int(limit) // 2 + 1, dtype=np.float32) * 2
    x, y = np.meshgrid(grid, grid)
    shifts = np.column_stack((x.ravel(), y.ravel()))
    distance = np.linalg.norm(shifts, axis=1)
    shifts, distance = shifts[distance <= limit], distance[distance <= limit]
    radius = axes[None, :] * np.array([.82, .94, 1.06, 1.18], np.float32)[:, None]
    width = np.clip(axes * .15, 1.4, 2.5)
    inner = (radius[:, None, :] - width) * RIM_DIRECTIONS
    outer = (radius[:, None, :] + width) * RIM_DIRECTIONS
    samples = np.concatenate((inner, outer), axis=1)
    samples = (shifts[:, None, None, :] + samples).reshape(-1, 64, 2)
    return Rim(center, samples, np.repeat(shifts, len(radius), axis=0),
               np.repeat(distance * .85, len(radius)), np.abs(samples).max(axis=(0, 1)),
               hole.get('partial_rim', False))


def locate_rim(gray, rim, matrix, settings=DEFAULT_SETTINGS, trace=None):
    linear = matrix[:, :2].astype(np.float32)
    predicted = linear @ rim.center + matrix[:, 2].astype(np.float32)
    margin = np.abs(linear) @ rim.extent
    if trace is not None:
        trace.update(predicted=predicted, margin=margin)
    # Near a frame edge the outer rim ring may clip; require the hole core and
    # inner ring in frame and let quadrant coverage reject missing evidence.
    core = np.abs(linear) @ (rim.extent * .5)
    if (predicted - core < 1).any() or (predicted + core >= (
            gray.shape[1] - 1, gray.shape[0] - 1)).any():
        return None, 'out_of_frame', None
    points = cv2.transform(rim.samples, np.column_stack((linear, predicted)))
    values = cv2.remap(gray, points, None, cv2.INTER_LINEAR)
    difference = values[:, 32:].astype(np.float32) - values[:, :32]
    directions = difference > settings.rim_delta
    quadrant = directions.reshape(-1, 4, 8).mean(axis=2)
    coverage = quadrant.mean(axis=1)
    score = np.clip(difference, 0, 55).mean(axis=1) + 13 * coverage - rim.penalty
    if rim.partial:
        # The shallow R01 lip meets a side edge; require three distinct supported
        # sectors within its calibrated search radius.
        supported = (coverage >= .39) & ((quadrant >= .375).sum(axis=1) >= 3)
        minimum = 17
    else:
        supported = (coverage >= settings.rim_coverage) & (quadrant.min(axis=1) >= .25)
        minimum = settings.rim_score
    if trace is not None:
        raw_scores = score.copy()
    score[~supported] = 0
    best = int(score.argmax())
    quality = float(score[best])
    if trace is not None:
        candidate = best if supported.any() else int(raw_scores.argmax())
        trace.update(points=points[candidate], values=values[candidate], difference=difference[candidate],
                     directions=directions[candidate], quadrant=quadrant[candidate], coverage=coverage,
                     shifts=rim.shifts, scores=score, raw_scores=raw_scores, supported=supported,
                     minimum=minimum, candidate=candidate, accepted=quality >= minimum,
                     centers=rim.shifts @ linear.T + predicted)
    if quality < minimum:
        x, y = np.rint(predicted).astype(int)
        core = gray[y - 4:y + 5, x - 4:x + 5]
        if core.mean() < 15 and core.std() < 6:
            return None, 'occluded', quality
        return None, 'rim_unclear', quality
    return predicted + linear @ rim.shifts[best], 'located', quality


class RightWallInspector:
    def __init__(self, root, config=None, use_samples=True, installed_models=None, validated_models=None,
                 partial_view=False):
        self.root = root
        self.use_samples = use_samples
        self.installed_models = installed_models
        self.validated_models = validated_models
        self.config = load_profile(root) if config is None else deepcopy(config)
        self.markers = aruco_prior.load_calibration(root)
        self.pose_reason = ''
        self._sample_records = None
        self._sample_mtime = None
        self._models = {}
        reference = cv2.cvtColor(base.upright(base.read_image(root / self.config['reference'])),
                                 cv2.COLOR_BGR2GRAY)
        self.reference = reference
        self.part_locator = VisibleParts(reference, self.config['groups']) if partial_view else None
        reduced = coarse_image(reference)
        self.groups = []
        self.holes = {}
        self.rims = {}
        self.group_centers = {}
        for group in self.config['groups']:
            anchors = []
            for item in group['anchors']:
                center, radius = tuple(item['center']), item['radius']
                scaled = tuple(round((axis + .5) / COARSE_SCALE - .5) for axis in center)
                full = base.crop(reference, center, radius)
                small = base.crop(reduced, scaled, max(3, round(radius / COARSE_SCALE)))
                if full is None or small is None or min(full.std(), small.std()) < 5:
                    raise ValueError(f"{group['name']} 锚点无效 {center}")
                anchors.append(Anchor(np.asarray(center), full, scaled, small))
            self.groups.append((group, anchors))
            self.group_centers[group['name']] = np.mean([h['center'] for h in group['holes']], axis=0)
            for hole in group['holes']:
                hole['diameter'] = float(np.sqrt(np.prod(hole['size'])))
                self.holes[hole['id']] = hole
            self.rims.update((h['id'], make_rim(h, group['holes'])) for h in group['holes'])
        self.reset()

    def reset(self):
        self.transforms = {}
        self.reasons = {}
        self.search_from = 0
        self.history = {}

    def tracking_state(self):
        return deepcopy((self.transforms, self.reasons, self.search_from, self.history))

    def restore_tracking(self, state):
        self.transforms, self.reasons, self.search_from, self.history = deepcopy(state)

    def empty(self, reason):
        return {n: live.HoleResult(None, h['diameter'], 'review', reason, h['state'],
                                   'unavailable', location_reason=reason) for n, h in self.holes.items()}

    def _samples_signature(self):
        files = sorted((self.root / 'samples').glob('*.json'))
        return tuple((p.name, p.stat().st_mtime_ns) for p in files)

    def sample_counts(self, number):
        samples = self._hole_samples(number)
        return {kind: len(items) for kind, items in samples.items()}

    def _hole_samples(self, number):
        signature = self._samples_signature()
        if signature != self._sample_mtime:
            self._sample_mtime = signature
            self._sample_records = [json.loads(p.read_text(encoding='utf-8'))['holes']
                                    for p in sorted((self.root / 'samples').glob('*.json'))]
            self._models = {}
        hole = self.holes[number]
        group = next(g for g, _ in self.groups if any(h['id'] == number for h in g['holes']))
        # Same key rule as the pilot sampler (right_inspection.Inspector.sample_key).
        inputs = [self.config['reference'], group['anchors'], group.get('search', WIDE_SEARCH),
                  hole['center'], hole['diameter']]
        key = base.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
        result = {'installed': [], 'missing': []}
        for record in self._sample_records:
            entry = record.get(number)
            if entry and entry['key'] == key:
                result[entry['state']].append(entry['features'])
        return result

    def _model(self, number):
        if number not in self._models:
            self._models[number] = base.fit_states(self._hole_samples(number))
        return self._models[number]

    def reload_samples(self):
        self._sample_mtime = None
        self._models = {}

    def inspect(self, frame, *, settings=DEFAULT_SETTINGS, trace=None, force_group=None, prior=None,
                priority_group=None, part_seeds=None):
        self.support = {group['name']: [] for group, _ in self.groups}
        upright = base.upright(frame)
        gray = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY)
        if trace is not None:
            trace.gray = gray
        if prior is None and self.markers:
            prior, _, reason = aruco_prior.estimate(gray, self.markers)
            self.pose_reason = reason
        else:
            self.pose_reason = ''
        visible = None
        if self.part_locator is None:
            self.align_anchors(gray, settings, trace, force_group, priority_group, prior)
        else:
            recover = part_seeds is None and (self.search_from == 0 or force_group is not None)
            self.transforms, visible = self.part_locator.locate(gray, self.transforms, recover, part_seeds or ())
            self.search_from = (self.search_from + 1) % 4
            if trace is not None:
                group = next(g for g, _ in self.groups if g['name'] == trace.group)
                trace.part = dict(group=trace.group, search=recover,
                                  supported=sum(h['id'] in visible for h in group['holes']),
                                  total=len(group['holes']), pose=self.transforms.get(trace.group))
        rows = {}
        for group, _ in self.groups:
            name = group['name']
            matrix = self.transforms.get(name)
            scale = np.hypot(*matrix[0, :2]) if matrix is not None else 1
            for hole in group['holes']:
                number = hole['id']
                diameter = hole['diameter'] * scale
                center, quality, location = None, None, 'alignment'
                appearance_center = None
                alignment = self.reasons.get(name) or '正在搜索部件位置'
                if visible is not None:
                    alignment = '当前孔周结构不足或孔位出画，请展示该部件'
                if matrix is not None and (visible is None or number in visible):
                    detail = trace.rim if trace is not None and number == trace.hole else None
                    center, location, quality = locate_rim(gray, self.rims[number], matrix, settings, detail)
                    if center is not None and not self.pose_reason:
                        # The strongest rim sector can move several pixels between frames.
                        # Canonical screw crops follow the verified part transform instead.
                        projected = matrix @ [*hole['center'], 1]
                        appearance_center = tuple(map(float, projected))
                    alignment = {'located': '孔缘已核对', 'out_of_frame': '孔位或孔缘出画',
                                 'occluded': '孔口细节消失，疑似遮挡或深阴影',
                                 'rim_unclear': '孔缘不清，检查遮挡、反光或模糊'}[location]
                if center is None:
                    status, reason = 'review', alignment
                elif self.pose_reason:
                    status, reason = 'review', f'场景姿态越界：{self.pose_reason}，请对照标准姿态重摆'
                elif self.validated_models is not None:
                    model = self.validated_models.get(number) if hole['state'] == 'required' else None
                    status, reason = screw_validation.classify(gray, appearance_center, diameter, model)
                elif self.installed_models is not None:
                    status, reason = installed_reference.classify(
                        gray, appearance_center, diameter, self.installed_models.get(number))
                elif self.rims[number].partial:
                    status, reason = 'review', '浅孔孔缘可定位，螺丝状态需复核'
                elif self.use_samples:
                    features, feature_reason = base.describe(gray, center, diameter)
                    if features is None:
                        status, reason = 'review', feature_reason
                    else:
                        status, reason, _ = base.classify(features, self._model(number))
                        if status == 'review' and not reason:
                            counts = self.sample_counts(number)
                            reason = (f"样本不足（已装 {counts['installed']} / 空孔 {counts['missing']}，"
                                      '各需 ≥5 独立样本）')
                else:
                    status, reason = live.visual_state(gray, center, diameter)
                stable_center = (appearance_center if self.installed_models is not None
                                 or self.validated_models is not None else center)
                status, reason = live.confirm_state(self.history, number, stable_center, status, reason)
                rows[number] = live.HoleResult(tuple(map(float, center)) if center is not None else None,
                                               float(diameter), status, reason, hole['state'],
                                               location, quality, alignment, appearance_center)
        return upright, rows

    def align_anchors(self, gray, settings, trace, force_group, priority_group, prior):
        if force_group is not None:
            self.transforms.pop(force_group, None)
        for group, anchors in self.groups:
            name = group['name']
            tracked = self.transforms.get(name)
            if tracked is not None and not aruco_prior.drift_ok(tracked, prior):
                del self.transforms[name]
                self.reasons[name] = '与场景标记先验偏差过大'
                tracked = None
            if tracked is not None:
                detail = trace if trace is not None and trace.group == name else None
                matrix, reason = traced_verify(gray, anchors, tracked, TRACK_SEARCH, settings, detail, 'track', support=self.support[name])
                if matrix is None:
                    del self.transforms[name]
                    self.reasons[name] = reason
                else:
                    self.transforms[name] = matrix

        indices = ((self.search_from + step) % len(self.groups) for step in range(len(self.groups)))
        if priority_group is not None and priority_group not in self.transforms:
            priority = next(i for i, (group, _) in enumerate(self.groups) if group['name'] == priority_group)
            indices = iter(dict.fromkeys((priority, *indices)))
        if force_group is not None:
            indices = (next(i for i, (group, _) in enumerate(self.groups) if group['name'] == force_group),)
        for index in indices:
            group, anchors = self.groups[index]
            name = group['name']
            if name not in self.transforms:
                detail = trace if trace is not None and trace.group == name else None
                seeds = []
                if prior is not None:
                    # Keep the scene linear part: refitting scale from the few
                    # anchors still inside the frame distorts rim predictions.
                    center = self.group_centers[name]
                    offset = prior[:, :2] @ center + prior[:, 2] - center
                    seeds.append(('scene', np.column_stack((prior[:, :2], offset))))
                if force_group is None:
                    scene = scene_prior(self.group_centers, self.transforms)
                    if scene is not None:
                        seeds.append(('parts', scene))
                matrix, reason = None, '正在搜索部件位置'
                for kind, seed in seeds:
                    matrix, _ = traced_verify(gray, anchors, seed, WIDE_SEARCH, settings, detail,
                                              'seed', keep_linear=(kind == 'scene'), support=self.support[name])
                    if matrix is not None:
                        reason = ''
                        break
                if matrix is None:
                    matrix, reason = reacquire(gray, coarse_image(gray), anchors, settings, detail, self.support[name])
                if matrix is not None:
                    self.transforms[name] = matrix
                self.reasons[name] = reason
                # With a scene prior every missing group is cheap to seed, so try
                # them all in one frame; without it keep the round-robin budget.
                if prior is None or force_group is not None:
                    self.search_from = (index + 1) % len(self.groups)
                    break
