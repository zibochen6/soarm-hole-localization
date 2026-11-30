"""Shared ROI preparation, classifier loading, and per-hole temporal decisions."""
from collections import deque
from dataclasses import dataclass, field
import json

import cv2
import numpy as np

import right_inspection as base
import screw_validation


PILOT = ('R01', 'R03', 'R05', 'R10', 'R15', 'R20', 'R22', 'R26')
SIZE = 96
SCHEMA = 'hole-roi-v1'
MINIMUM = {'train': 10, 'validation': 5, 'test': 20}
MAX_AGE = .70
WINDOW_SECONDS = 1.8
WINDOW_FRAMES = 5
MIN_AGREE = 4
y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
MASK = np.hypot(x, y) <= .47 * SIZE
HOG = cv2.HOGDescriptor((SIZE, SIZE), (24, 24), (12, 12), (12, 12), 9)
NORMAL_MEAN = np.array([.485, .456, .406], dtype=np.float32)
NORMAL_STD = np.array([.229, .224, .225], dtype=np.float32)


def roi(image, center, diameter):
    if center is None:
        return None, {}, '孔位未可靠定位'
    side = int(round(diameter * 1.55))
    x, y = center
    half = (side - 1) / 2
    if side < 16 or x - half < 0 or y - half < 0 or x + half >= image.shape[1] or y + half >= image.shape[0]:
        return None, {}, '孔口出画或原图像素不足'
    patch = cv2.getRectSubPix(image, (side, side), (float(x), float(y)))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    axis = np.arange(side) - half
    disk = np.hypot(axis[:, None], axis) <= .34 * side
    inside = gray[disk]
    metrics = dict(luma=float(np.median(inside)), saturation=float(np.mean(inside >= 248)),
                   shadow=float(np.mean(inside <= 7)), focus=float(cv2.Laplacian(gray, cv2.CV_32F)[disk].var()))
    if metrics['saturation'] > .20:
        return patch, metrics, '孔口过曝'
    if metrics['shadow'] > .55:
        return patch, metrics, '孔内阴影过重'
    if metrics['focus'] < 18:
        return patch, metrics, '孔口模糊'
    return patch, metrics, ''


def canonical(patch):
    image = cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    image[~MASK] = np.median(image[MASK], axis=0)
    return image


def gradients(patch):
    gray = cv2.cvtColor(canonical(patch), cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray[MASK], [8, 92])
    gray = np.clip((gray.astype(np.float32) - low) * (255 / max(32, high - low)), 0, 255).astype(np.uint8)
    return HOG.compute(gray).reshape(-1)


def cnn_inputs(patches):
    images = np.stack([canonical(p)[:, :, ::-1] for p in patches]).astype(np.float32) / 255
    return np.ascontiguousarray(((images - NORMAL_MEAN) / NORMAL_STD).transpose(0, 3, 1, 2))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class VoteWindow:
    votes: deque = field(default_factory=lambda: deque(maxlen=WINDOW_FRAMES))
    state: str = 'review'
    anchor: tuple | None = None
    evidence_at: float = float('-inf')
    last_at: float = float('-inf')
    fresh: bool = False
    diameter: float | None = None

    def reset(self):
        self.votes.clear()
        self.state = 'review'
        self.anchor = None
        self.evidence_at = float('-inf')
        self.diameter = None
        self.fresh = False

    def update(self, at, center, vote, reason='', *, invalid=False, diameter=None):
        self.fresh = False
        if at <= self.last_at:
            return self.state, '等待新分析帧'
        if at - self.last_at > MAX_AGE:
            self.reset()
        self.last_at = at
        if invalid or center is None:
            self.reset()
            return 'review', reason
        if self.anchor is not None and (np.linalg.norm(np.subtract(center, self.anchor)) > 3
                                        or (diameter and self.diameter and
                                            abs(diameter - self.diameter) > .15 * self.diameter)):
            self.reset()
        if self.anchor is None:
            self.anchor = center
            self.diameter = diameter
        while self.votes and at - self.votes[0][0] > WINDOW_SECONDS:
            self.votes.popleft()
        if self.state != 'review' and vote not in ('review', self.state):
            self.reset()
            self.anchor = center
            self.diameter = diameter
        self.votes.append((at, vote))
        if len(self.votes) == WINDOW_FRAMES and vote != 'review' and sum(v == vote for _, v in self.votes) >= MIN_AGREE:
            self.state = vote
            self.evidence_at = at
            self.fresh = True
            return self.state, reason
        if self.state != 'review' and at - self.evidence_at <= MAX_AGE:
            if vote == self.state:
                self.evidence_at = at
            return self.state, reason if vote == self.state else '单帧证据偏弱，等待复核'
        self.state = 'review'
        count = max((sum(v == label for _, v in self.votes) for label in screw_validation.LABELS), default=0)
        return self.state, reason if vote == 'review' else f'等待稳定证据（{min(count, 4)}/4）'


def decision(score, thresholds):
    empty, installed = thresholds
    if score is None:
        return 'review'
    if score >= installed:
        return 'installed'
    if score <= empty:
        return 'missing'
    return 'review'


def qualified(report):
    blocked = report.get('blocked', {})
    return (screw_validation.qualifies(report) and blocked.get('review', 0) >= 1
            and not (blocked.get('installed') or blocked.get('missing'))
            and all(sum(report.get(label, {}).values()) >= MINIMUM['test']
                    for label in screw_validation.LABELS))


class Classifier:
    def __init__(self, root, manifest, active, allow_experimental=False):
        if manifest['schema'] != SCHEMA or manifest['identity'] != screw_validation.identity(active):
            raise ValueError('分类模型与当前标定不匹配')
        self.kind = manifest['kind']
        self.digest = manifest['sha256']
        self.approved = frozenset(n for n, counts in manifest['test'].items() if qualified(counts))
        required = {h['id'] for g in active['profile']['groups'] for h in g['holes'] if h['state'] == 'required'}
        self.thresholds = {}
        for number, values in manifest['thresholds'].items():
            low, high = values
            if number in required and (allow_experimental or number in self.approved) and 0 <= low < .5 < high <= 1:
                self.thresholds[number] = (low, high)
        file = root / manifest['file']
        if file.parent != root or base.sha256(file.read_bytes()).hexdigest() != manifest['sha256']:
            raise ValueError('分类模型文件与验收记录不一致')
        if self.kind == 'hog':
            self.model = cv2.ml.SVM_load(str(file))
            self.calibration = manifest['calibration']
        elif self.kind == 'mobilenet':
            self.model = cv2.dnn.readNetFromONNX(str(file))
        else:
            raise ValueError('未知分类模型')

    def scores(self, patches):
        if not patches:
            return np.empty(0)
        if self.kind == 'hog':
            _, raw = self.model.predict(np.stack([gradients(p) for p in patches]), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            scale, offset = self.calibration
            logits = scale * raw.ravel() + offset
        else:
            self.model.setInput(cnn_inputs(patches))
            logits = self.model.forward().ravel()
        if len(logits) != len(patches) or not np.all(np.isfinite(logits)):
            raise ValueError('分类模型输出无效')
        return sigmoid(logits)


def load(root, active, *, experimental=False):
    folder = root / 'roi-classification'
    file = folder / ('trial.json' if experimental else 'approved.json')
    try:
        return Classifier(folder, json.loads(file.read_text()), active, experimental)
    except (OSError, KeyError, ValueError, TypeError, cv2.error):
        return None
