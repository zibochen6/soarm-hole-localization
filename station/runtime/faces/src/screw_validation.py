"""Version-bound, two-class screw verification for the operator page."""
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
from uuid import uuid4

import cv2
import numpy as np

import installed_reference
import live_inspection as live
import right_inspection as base


SCHEMA = 'right-wall-two-class-v1'
MIN_PLACEMENTS = 5
LABELS = ('installed', 'missing')


def identity(active):
    return dict(version=active['version'],
                geometry=installed_reference.profile_signature(active['profile']),
                schema=SCHEMA)


def model_path(root):
    return root / 'screw-validation' / 'approved.json'


@contextmanager
def lock_records(root):
    path = model_path(root).with_name('.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def qualifies(counts):
    installed, missing = (counts.get(label, {}) for label in LABELS)
    full, empty = sum(installed.values()), sum(missing.values())
    return (min(full, empty) >= MIN_PLACEMENTS
            and installed.get('missing', 0) == missing.get('installed', 0) == 0
            and installed.get('installed', 0) * 100 >= 95 * full
            and missing.get('missing', 0) * 100 >= 90 * empty)


def load(root, active):
    try:
        record = json.loads(model_path(root).read_text())
        if record['profile'] != identity(active):
            return {}
        required = {h['id'] for g in active['profile']['groups'] for h in g['holes']
                    if h['state'] == 'required'}
        models = {}
        for hole, item in record['holes'].items():
            if hole in required and qualifies(item['validation']):
                model = base.fit_states(item['training'])
                if model is not None:
                    models[hole] = model
        return models
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def classify(gray, center, diameter, model):
    if model is None:
        return 'review', '该孔待实物样本验收'
    features, reason = base.describe(gray, center, diameter, normalize_contrast=True)
    return (base.classify(features, model)[:2] if features is not None else ('review', reason))


def capture(root, active, engine, tags, frames, placement, split):
    """Store reviewed labels and raw, unscaled crops from one physical placement."""
    required = {h['id'] for g in active['profile']['groups'] for h in g['holes']
                if h['state'] == 'required'}
    if not tags or not tags.keys() <= required or not set(tags.values()) <= set(LABELS):
        raise ValueError('请指定当前右面标定中应装孔及其实际状态')
    if not placement.strip():
        raise ValueError('请提供独立实物摆位编号')
    folder = root / 'screw-validation' / 'captures'
    current = identity(active)
    for previous in records(root, active):
        if previous['placement'] != placement:
            continue
        overlap = tags.keys() & previous['holes'].keys()
        if previous['split'] != split or any(previous['holes'][n]['label'] == tags[n] for n in overlap):
            raise ValueError('该摆位已用于另一数据集或同孔同状态，请重新摆放并使用新编号')

    for _ in range(2 * len(engine.groups)):
        engine.inspect(frames[0])
    holes = {n: {'label': label, 'observations': []} for n, label in tags.items()}
    images = {}
    digests = []
    for i, frame in enumerate(frames, 1):
        digests.append(base.sha256(frame.tobytes()).hexdigest())
        upright, rows = engine.inspect(frame)
        gray = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY)
        for number, item in holes.items():
            row = rows[number]
            center = row.appearance_center
            features, reason = ((None, row.location_reason) if center is None else
                                base.describe(gray, center, row.diameter, normalize_contrast=True))
            if center is not None:
                half = max(36, round(row.diameter))
                roi = base.crop(upright, tuple(map(round, center)), half)
                if roi is not None:
                    images[f'{number}-{i}.png'] = roi.copy()
            item['observations'].append(dict(center=center, features=features.tolist()
                                             if features is not None else None, reason=reason))
    if len(digests) != base.FRAMES or len(set(digests)) != base.FRAMES or any(
            set(digests).intersection(old['frames']) for old in records(root, active)):
        raise ValueError('拍摄帧重复，请用新的实物画面重新采样')
    run = folder / uuid4().hex
    for name, image in images.items():
        base.write_image(run / name, image)
    base.write_json(run / 'labels.json', dict(profile=current, split=split, placement=placement,
                                             frames=digests, holes=holes))
    return run


def records(root, active):
    profile = identity(active)
    for path in sorted((root / 'screw-validation' / 'captures').glob('*/labels.json')):
        record = json.loads(path.read_text())
        if record.get('profile') == profile:
            yield record


def training_example(observations):
    if any(obs['features'] is None for obs in observations) or len(observations) != base.FRAMES:
        return None
    centers = np.asarray([obs['center'] for obs in observations])
    if np.max(np.linalg.norm(centers - centers[0], axis=1)) > 3:
        return None
    return np.median([obs['features'] for obs in observations], axis=0).tolist()


def held_out_result(observations, model):
    history = {}
    result = 'review'
    for obs in observations:
        status, reason, _ = (base.classify(np.asarray(obs['features']), model)
                             if obs['features'] is not None else ('review', '', None))
        result, _ = live.confirm_state(history, 'hole', obs['center'], status, reason)
    return result


def validate(root, active):
    captures = list(records(root, active))
    approved, report = {}, {}
    for group in active['profile']['groups']:
        for hole in group['holes']:
            if hole['state'] != 'required':
                continue
            number = hole['id']
            train = {label: [] for label in LABELS}
            tests = {label: [] for label in LABELS}
            for record in captures:
                item = record['holes'].get(number)
                if item is None:
                    continue
                label, burst = item['label'], item['observations']
                if record['split'] == 'validation':
                    tests[label].append(burst)
                elif (example := training_example(burst)) is not None:
                    train[label].append(example)
            model = base.fit_states(train)
            counts = {label: dict(Counter(held_out_result(burst, model) for burst in tests[label]))
                      for label in LABELS}
            passed = model is not None and qualifies(counts)
            if passed:
                approved[number] = dict(training=train, validation=counts)
            report[number] = dict(training={label: len(train[label]) for label in LABELS},
                                  validation=counts, approved=passed)
    base.write_json(model_path(root), dict(profile=identity(active), holes=approved))
    return report
