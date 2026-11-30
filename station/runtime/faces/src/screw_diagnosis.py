"""Compare human, manual-center and automatically localized ROI decisions on the same frames."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import right_inspection as base
import right27_inspection as core
import screw_classification as clf
import screw_validation as validation
from inspection_shadow import PartLocator, compare, verified_seeds


FIELDS = ('key', 'frame', 'hole', 'x', 'y', 'diameter')
LABELS = {'installed', 'missing', 'review'}


def load_run(run, active):
    record = json.loads((run / 'capture.json').read_text())
    if record['identity'] != validation.identity(active):
        raise ValueError('本批采样与当前标定不一致')
    if not all('original' in frame for frame in record['records']):
        raise ValueError('此历史批次未保留完整原图')
    return record


def prepare(run, active):
    record = load_run(run, active)
    path = run / 'centers.csv'
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for frame in record['records']:
            for hole in record['labels']:
                key = sha256(f"{run.name}/{frame['seq']}/{hole}".encode()).hexdigest()[:20]
                writer.writerow(dict(key=key, frame=frame['seq'], hole=hole))
    return str(path)


def observations(run, record):
    with (run / 'centers.csv').open(newline='') as stream:
        annotations = list(csv.DictReader(stream))
    frames = {str(f['seq']): f for f in record['records']}
    expected = {(k, h) for k in frames for h in record['labels']}
    pairs = {(a['frame'], a['hole']) for a in annotations}
    if pairs != expected or len(annotations) != len(pairs):
        raise ValueError('每帧每个采样孔需要一行，可保留空坐标表示不可见')
    order = {seq: i for i, seq in enumerate(frames)}
    for a in sorted(annotations, key=lambda row: order[row['frame']]):
        frame = frames[a['frame']]
        hole = a['hole']
        key = sha256(f"{run.name}/{frame['seq']}/{hole}".encode()).hexdigest()[:20]
        if a['key'] != key:
            raise ValueError('盲评编号与采样帧不符')
        values = [a[k].strip() for k in ('x', 'y', 'diameter')]
        geometry = tuple(map(float, values)) if any(values) else None
        if geometry and (not np.isfinite(geometry).all() or not 2 <= geometry[2] <= 200):
            raise ValueError('人工标注的坐标或直径无效')
        yield frame, hole, key, geometry


def blind_crops(run, active):
    record = load_run(run, active)
    folder = run / 'blind'
    folder.mkdir(exist_ok=True)
    if (folder / 'votes.csv').exists():
        raise ValueError('该批次已生成盲评表')
    keys = []
    for frame, _, key, geometry in observations(run, record):
        dest = folder / (key + '.png')
        if geometry:
            original = base.read_image(run / frame['original'])
            patch, _, _ = clf.roi(original, geometry[:2], geometry[2])
        else:
            patch = None
        if patch is None:
            dest.unlink(missing_ok=True)
        else:
            base.write_image(dest, patch)
            keys.append(key)
    with (folder / 'votes.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('key', 'vote'))
        writer.writerows((k, '') for k in sorted(keys))
    return str(folder)


def diagnose(run, store, face='R'):
    active = store.active(face)
    record = load_run(run, active)
    with (run / 'blind' / 'votes.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    votes = {r['key']: r['vote'] for r in rows}
    unused = set(votes)
    if len(rows) != len(votes) or not all(v in LABELS for v in votes.values()):
        raise ValueError('请先完成盲评 votes.csv')
    engine = core.RightWallInspector(store.root, active['profile'], validated_models={})
    locator = PartLocator(store.root, active, face)
    folder = store.root if face == 'R' else store.root / 'faces' / face
    model = clf.load(folder / 'structural', active, experimental=True) or clf.load(folder / 'structural', active)
    result = defaultdict(Counter)
    details = []
    last_seq = None
    for frame, hole, key, geometry in observations(run, record):
        if frame['seq'] != last_seq:
            image = base.read_image(run / frame['original'])
            upright, rows = engine.inspect(image)
            if last_seq is None:
                for _ in engine.groups:
                    upright, rows = engine.inspect(image)
            seeds = verified_seeds(engine.groups, engine.transforms, core.DEFAULT_SETTINGS, engine.support)
            candidate = (compare(locator, upright, rows, model, seeds)['rows'] if not engine.pose_reason else {})
            last_seq = frame['seq']
        expected = record['labels'][hole]
        item = candidate.get(hole, {})
        auto = item.get('status', 'review')
        oracle = 'review'
        if geometry:
            patch, _, reason = clf.roi(image, geometry[:2], geometry[2])
            if patch is not None:
                blinded = run / 'blind' / (key + '.png')
                if key not in votes or not blinded.is_file() or not np.array_equal(patch, base.read_image(blinded)):
                    raise ValueError('盲评图、孔心标注或投票记录不一致')
                unused.remove(key)
            if patch is not None and not reason and model and hole in model.thresholds:
                oracle = clf.decision(float(model.scores([patch])[0]), model.thresholds[hole])
        human = votes.get(key, 'review')
        by_hole = result[f'{hole}/{expected}']
        by_hole.update(('frames', 'human_' + human, 'oracle_' + oracle, 'auto_' + auto,
                        'legacy_' + frame['holes'][hole]['reference']))
        if item.get('visible'):
            by_hole['candidate_usable'] += 1
        if not frame['holes'][hole]['reason']:
            by_hole['legacy_usable'] += 1
        delta = (float(np.linalg.norm(np.subtract(geometry[:2], item['center'])))
                 if geometry and item.get('center') is not None else None)
        details.append(dict(frame=frame['seq'], hole=hole, expected=expected, human=human, oracle=oracle,
                            auto=auto, center_error_px=delta, reason=item.get('reason') or
                            ('' if model and hole in model.thresholds else '缺少该孔分类器')))
    if unused:
        raise ValueError('盲评表含多余孔口')
    report = dict(placement=record['placement'], specimen=record.get('specimen'), batch=record.get('batch'),
                  model=model.kind if model else None, counts=dict(result), frames=details)
    base.write_json(run / 'diagnosis.json', report)
    return report['counts']


def station_report(path):
    """Paired observations, one audited physical workpiece per row."""
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('没有独立工件记录')
    seen = set()
    counts = {name: Counter() for name in ('human', 'system')}
    times = defaultdict(list)
    for row in rows:
        specimen = row['specimen'].strip()
        truth = row['truth']
        if not specimen or specimen in seen or truth not in ('pass', 'missing'):
            raise ValueError('需要独立工件编号以及复核真值 pass/missing')
        seen.add(specimen)
        for name in counts:
            outcome = row[name]
            if outcome not in ('pass', 'missing', 'review'):
                raise ValueError('结论需为 pass/missing/review')
            counts[name][f'{truth}/{outcome}'] += 1
        for field in ('human_s', 'system_s', 'feedback_s', 'rescans', 'interventions'):
            value = float(row[field])
            if (not np.isfinite(value) or value < 0 or
                    (field in ('rescans', 'interventions') and not value.is_integer()) or
                    (field in ('human_s', 'system_s') and value == 0)):
                raise ValueError('耗时或操作次数无效')
            times[field].append(value)
    times['saved_s'] = np.subtract(times['human_s'], times['system_s'])
    timing = {key: dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)))
              for key, values in times.items()}
    return dict(workpieces=len(rows), confusion=counts, timing=timing,
                rescans=int(sum(times['rescans'])), interventions=int(sum(times['interventions'])))
