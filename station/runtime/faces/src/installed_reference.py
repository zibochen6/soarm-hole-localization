"""Per-hole appearance model from a confirmed fully assembled right wall."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np

import right_inspection as base


MIN_OBSERVATIONS = 20
RIGHT_HOLES = frozenset(f'R{i:02d}' for i in range(1, 28))
FEATURE_GEOMETRY = 'part_projection_local_contrast_v1'
OFFSETS = ((-2, 0), (2, 0), (0, -2), (0, 2))
ANGLES = np.arange(32) * (2 * np.pi / 32)
SLOT_X = (20 + np.array([5, 8, 11])[:, None] * np.cos(ANGLES)).astype(np.float32)
SLOT_Y = (20 + np.array([5, 8, 11])[:, None] * np.sin(ANGLES)).astype(np.float32)
SLOT_HARMONIC = np.exp(-4j * ANGLES)
INTERIOR = np.hypot(*np.mgrid[-20:21, -20:21]) < 12


def profile_signature(profile):
    payload = json.dumps(profile, sort_keys=True, separators=(',', ':')).encode()
    return base.sha256(payload).hexdigest()


@dataclass(frozen=True)
class InstalledModel:
    examples: np.ndarray
    limit: float

    def matches(self, features):
        return base.distance(features, self.examples) <= self.limit


def fit(examples):
    samples = np.asarray(examples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != base.FEATURE_SIZE:
        raise ValueError('已装样本特征格式无效')
    if not MIN_OBSERVATIONS <= len(samples) <= 56 or not np.all(np.isfinite(samples)):
        raise ValueError('已装样本数量或数值无效')
    distances = [base.distance(sample, np.delete(samples, i, axis=0))
                 for i, sample in enumerate(samples)]
    # Hold out each sample in turn. Bound the tolerance even when training views differ.
    limit = float(np.clip(np.quantile(distances, .90) * 1.8, .030, .060))
    return InstalledModel(samples, limit)


def load(active):
    """Reject stale data after any reference or calibration change."""
    record = active['installed_baseline']
    if (record.get('feature_geometry') != FEATURE_GEOMETRY or record['version'] != active['version']
            or record['profile_sha256'] != profile_signature(active['profile'])):
        raise ValueError('已装样本与当前标定版本不匹配')
    if record['samples'].keys() != RIGHT_HOLES:
        raise ValueError('已装样本未覆盖右面 27 孔')
    return {number: fit(examples) for number, examples in record['samples'].items()}


def load_trial(active, previous):
    """Allow a historical bank only for the very same complete calibration."""
    source = active if 'installed_baseline' in active else previous
    if not source or source.get('profile') != active['profile']:
        return {}
    try:
        return load(source)
    except (ValueError, TypeError, KeyError, AttributeError):
        return {}


def match(gray, center, diameter, model):
    if model is None:
        return None, center, '该孔缺少匹配当前标定的已装样本'
    features, reason = base.describe(gray, center, diameter, normalize_contrast=True)
    if features is None:
        return None, center, reason
    ratio = base.distance(features, model.examples) / model.limit
    if ratio <= 1:
        return ratio, center, ''
    # Search only inside this hole's verified neighborhood, after quality checks.
    x, y = center
    best_center = center
    for dx, dy in OFFSETS:
        shifted = (x + dx, y + dy)
        nearby, _ = base.describe(gray, shifted, diameter, normalize_contrast=True)
        if nearby is None:
            continue
        nearby_ratio = base.distance(nearby, model.examples) / (model.limit * .9)
        if nearby_ratio < ratio:
            ratio, best_center = nearby_ratio, shifted
        if ratio <= 1:
            break
    return ratio, best_center, ''


def classify(gray, center, diameter, model):
    ratio, _, reason = match(gray, center, diameter, model)
    if ratio is not None and ratio <= 1:
        return 'installed', '与该孔已装样本匹配'
    return 'review', reason or '孔内外观偏离已装样本'


def slot_evidence(gray, center, diameter):
    size = max(13, round(diameter))
    patch = cv2.getRectSubPix(gray, (size, size), tuple(map(float, center)))
    patch = cv2.resize(patch, (41, 41), interpolation=cv2.INTER_LINEAR)
    inner = patch[INTERIOR]
    if np.mean(inner >= 248) > .14:
        return False, '孔口反光过强'
    if np.mean(inner <= 7) > .55:
        return False, '孔内阴影过重'
    texture = float(inner.std())
    lap = float(cv2.Laplacian(patch, cv2.CV_32F)[INTERIOR].var())
    if lap < 18:
        return False, '孔内细节偏模糊'
    rings = cv2.remap(patch, SLOT_X, SLOT_Y, cv2.INTER_LINEAR)
    harmonics = np.mean(rings * SLOT_HARMONIC, axis=1)
    amplitudes = np.abs(harmonics)
    phase_agreement = np.real(harmonics[:, None] * harmonics.conj()[None, :])
    aligned = (amplitudes[:, None] >= 7) & (amplitudes[None, :] >= 7)
    coherent = np.any(np.triu(aligned & (phase_agreement >= .7 * np.outer(amplitudes, amplitudes)), 1))
    if 30 <= np.median(inner) <= 185 and texture <= 22 and lap <= 85 and np.max(amplitudes) < 5.5:
        return False, '孔内空腔与已装外观证据冲突'
    return bool(texture >= 30 and lap >= 150 and coherent), ''


def compare(gray, center, diameter, model):
    """Evaluate both rules on the same crop. Trial results never claim an empty hole."""
    return compare_match(gray, diameter, *match(gray, center, diameter, model))


def compare_match(gray, diameter, ratio, best_center, reason):
    if ratio is None:
        return False, 'review', reason
    baseline = ratio <= 1
    slot, conflict = slot_evidence(gray, best_center, diameter)
    if conflict:
        return baseline, 'review', conflict
    if baseline:
        return True, 'installed', '已装样本匹配'
    if ratio <= 1.25 and slot:
        return False, 'installed', '外观接近已装样本，槽纹支持'
    return False, 'review', '孔内外观偏离已装样本' if ratio > 1.25 else '外观接近，槽纹证据不足'


def prepare(active, camera, locate):
    """Return a new candidate. The source calibration and draft stay read-only."""
    samples = defaultdict(list)
    counts = []
    sequence = -1
    for round_index in range(2):
        if round_index:
            sleep(8)
        complete = 0
        for index in range(40):
            end = monotonic() + 6
            while True:
                raw, seq, at, connected, _, _ = camera.snapshot()
                if connected and raw is not None and seq != sequence and monotonic() - at < 1.2:
                    break
                if monotonic() >= end:
                    raise ValueError('相机暂时没有新的原始帧')
                sleep(.05)
            sequence = seq
            upright, rows = locate(raw)
            if index >= 12:
                gray = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY)
                accepted = 0
                for number, row in rows.items():
                    if row.appearance_center is None:
                        continue
                    features, _ = base.describe(gray, row.appearance_center, row.diameter, normalize_contrast=True)
                    if features is not None:
                        samples[number].append(features.tolist())
                        accepted += 1
                complete += accepted == len(RIGHT_HOLES)
            sleep(1.0 if index >= 12 else .04)
        counts.append(complete)
    insufficient = sorted(n for n in RIGHT_HOLES if len(samples[n]) < MIN_OBSERVATIONS)
    if insufficient:
        raise ValueError(f'以下孔的已装样本不足：{"、".join(insufficient)}')

    candidate = deepcopy(active)
    candidate['version'] = uuid4().hex
    for group in candidate['profile']['groups']:
        for hole in group['holes']:
            hole['state'] = 'required'
    candidate['installed_baseline'] = dict(
        version=candidate['version'],
        profile_sha256=profile_signature(candidate['profile']),
        feature_geometry=FEATURE_GEOMETRY,
        samples=dict(samples),
    )
    load(candidate)
    return candidate, counts
