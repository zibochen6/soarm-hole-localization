"""Record independent SOARM bursts and compare ROI classifiers on the same holdout."""
import argparse
from collections import Counter
import json
import re
from shutil import rmtree
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np

import inspection_references as refs
import installed_reference
from inspection_shadow import PartLocator, compare as compare_parts, verified_seeds
from live_inspection import confirm_state
import poe_preview
import right27_inspection as locator
import right_inspection as base
import screw_classification as clf
import screw_validation as validation


LABELS = (*validation.LABELS, 'blocked')
CONDITIONS = ('baseline', 'locked', 'diffused')


def fresh(camera, seq, at, deadline, interval):
    while monotonic() < deadline:
        frame, number, timestamp, connected, _, _ = camera.snapshot()
        if connected and frame is not None and number != seq and timestamp >= at + interval:
            return frame, number, timestamp
        sleep(.015)
    raise ValueError('相机未在时限内提供新帧')


def capture(run, active, historical, engine, camera, args):
    wanted = {n: None for n in engine.holes} if args.command == 'trace' else dict(arg.split(':', 1) for arg in args.hole)
    if not wanted or not wanted.keys() <= engine.holes.keys() or any(
            label not in LABELS for label in wanted.values() if label is not None):
        raise ValueError('请指定当前标定的孔号及 installed、missing 或 blocked')
    if args.command == 'capture' and any(engine.holes[n]['state'] != 'required' for n in wanted):
        raise ValueError('只对已确定应装的孔采样')
    historical_models = installed_reference.load_trial(active, historical)
    capture_mode = args.command == 'capture'
    start = monotonic()
    camera_seq = -1
    previous = start - 1
    initial, camera_seq, previous = fresh(camera, camera_seq, previous, start + 8, 0)
    for _ in range(1 if engine.part_locator else 2 * len(engine.groups)):
        engine.inspect(initial)
    start = monotonic()
    limit = start + (12 if capture_mode else args.seconds)
    previous = max(previous, start)
    records, frames, originals = [], [], []
    while len(records) < 5 if capture_mode else monotonic() < limit:
        try:
            frame, camera_seq, at = fresh(camera, camera_seq, previous, limit, .30)
        except ValueError:
            if capture_mode or not records or monotonic() - previous > 1.2:
                raise
            break
        previous = at
        digest = base.sha256(frame.tobytes()).hexdigest()
        if digest in frames:
            continue
        frames.append(digest)
        beginning = monotonic()
        upright, rows = engine.inspect(frame)
        gray = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY)
        holes = {}
        for number in wanted:
            row = rows[number]
            center = row.appearance_center
            patch, quality, why = clf.roi(upright, center, row.diameter)
            record = dict(center=center, diameter=row.diameter, rim=row.quality, quality=quality,
                          reason=why if center else row.location_reason, image=None, reference='review')
            if center and number in historical_models:
                ratio, best, gate = installed_reference.match(gray, center, row.diameter, historical_models[number])
                _, record['reference'], record['reference_reason'] = installed_reference.compare_match(
                    gray, row.diameter, ratio, best, gate)
                record['reference_distance'] = ratio
            if patch is not None and (capture_mode or len(records) % 3 == 0):
                filename = f'{number}-{camera_seq}.png'
                base.write_image(run / filename, patch)
                record['image'] = filename
            holes[number] = record
        if capture_mode:
            originals.append((f'frame-{camera_seq}.png', upright, rows, dict(engine.transforms), engine.pose_reason, engine.support))
        records.append(dict(at=round(at - start, 4), seq=camera_seq, holes=holes,
                            elapsed_ms=round((monotonic() - beginning) * 1000, 2)))
    if not records:
        raise ValueError('未采到有效相机帧')
    data = dict(schema=clf.SCHEMA, identity=validation.identity(active), condition=args.condition,
                face=args.face, sampled_seconds=round(monotonic() - start, 3),
                frames=frames, records=records)
    if capture_mode:
        data.update(split=args.split, placement=args.placement, labels=wanted,
                    specimen=args.specimen, batch=args.batch)
        parts = None if engine.part_locator else PartLocator(engine.root, active, args.face)
        for record, (name, image, rows, matrices, pose_reason, support) in zip(records, originals):
            base.write_image(run / name, image)
            record['original'] = name
            if pose_reason:
                candidates = {}
            else:
                seeds = verified_seeds(engine.groups, matrices, locator.DEFAULT_SETTINGS, support)
                candidates = compare_parts(parts, image, rows, seeds=seeds)['rows']
            for n in wanted:
                candidate = candidates.get(n, dict(reason=pose_reason, center=None))
                candidate['image'] = None
                if candidate['center'] is not None:
                    patch, _, _ = clf.roi(image, candidate['center'], candidate['diameter'])
                    if patch is not None:
                        candidate['image'] = f'part-{n}-{record["seq"]}.png'
                        base.write_image(run / candidate['image'], patch)
                record['holes'][n]['candidate'] = candidate
    return data


def sample_request(data):
    command, condition = data.get('command'), data.get('condition')
    face = data.get('face', 'R')
    refs.face_spec(face)
    if command not in ('capture', 'trace') or condition not in CONDITIONS:
        raise ValueError('样本类型或光线条件无效')
    if command == 'trace':
        seconds = data.get('seconds')
        if type(seconds) not in (int, float) or not 4 <= seconds <= 60:
            raise ValueError('对照采集需 4 至 60 秒')
        return SimpleNamespace(command=command, condition=condition, face=face, seconds=seconds)
    split, placement, holes = data.get('split'), data.get('placement'), data.get('hole')
    if split not in tuple(clf.MINIMUM) or not isinstance(placement, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', placement):
        raise ValueError('请指定分组及摆位编号，编号可用字母、数字、短横线和下划线')
    if (not isinstance(holes, list) or not 1 <= len(holes) <= 27
            or any(not isinstance(tag, str) or not re.fullmatch(face + r'\d{2}:(installed|missing|blocked)', tag)
                   for tag in holes) or len(set(tag[:3] for tag in holes)) != len(holes)):
        raise ValueError('每孔只可指定一个实物标签，例如 R03:missing')
    provenance = {key: data.get(key) for key in ('specimen', 'batch')}
    if not all(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value)
               for value in provenance.values()):
        raise ValueError('请记录真实工件编号 specimen 和采集批次 batch')
    return SimpleNamespace(command=command, condition=condition, face=face, split=split, placement=placement, hole=holes,
                           **provenance)


def capture_summary(run, data):
    holes = {}
    for frame in data['records']:
        for number, item in frame['holes'].items():
            counts = holes.setdefault(number, Counter())
            if item['reason'] or not item['image'] and item['center'] is None:
                counts[item['reason'] or '没有孔口图'] += 1
            else:
                counts['usable'] += 1
    return dict(run=str(run), frames=len(data['records']), holes={n: dict(c) for n, c in holes.items()})


def model_root(root, face):
    return root if face == 'R' else root / 'faces' / face


def collect(store, camera, args, *, partial_view=False):
    with store.lock:
        record = store.read(args.face)
        active = store.active(args.face, record)
        if not active:
            raise ValueError('检查面尚未标定')
    folder = model_root(store.root, args.face) / 'roi-classification'
    engine = locator.RightWallInspector(store.root, active['profile'], validated_models={}, partial_view=partial_view)
    run = folder / ('captures' if args.command == 'capture' else 'traces') / uuid4().hex
    run.mkdir(parents=True, exist_ok=False)
    try:
        data = capture(run, active, record.get('previous'), engine, camera, args)
        with store.lock, validation.lock_records(store.root):
            if validation.identity(store.active(args.face)) != data['identity']:
                raise ValueError('采集期间标定发生变化，请重新采集')
            if args.command == 'capture':
                for path in (folder / 'captures').glob('*/capture.json'):
                    previous = json.loads(path.read_text())
                    if previous['identity'] != data['identity']:
                        continue
                    if previous['split'] != data['split'] and any(
                            previous.get(key) == data[key] for key in ('specimen', 'batch')):
                        raise ValueError('同一实物或采集批次不能跨训练、校准和测试集')
                    overlap = data['labels'].keys() & previous['labels'].keys()
                    if set(data['frames']) & set(previous['frames']) or (
                            previous['placement'] == data['placement'] and
                            (previous['split'] != data['split'] or
                             any(previous['labels'][n] == data['labels'][n] for n in overlap))):
                        raise ValueError('重复拍摄，或同一摆位已被用于其他分组或同孔同状态')
            base.write_json(run / ('capture.json' if args.command == 'capture' else 'trace.json'), data)
    except BaseException:
        rmtree(run, ignore_errors=True)
        raise
    return capture_summary(run, data)


def request_capture(port, args):
    if not 1 <= port <= 65535:
        raise ValueError('无效的 Web 端口')
    request = Request(f'http://127.0.0.1:{port}/api/roi-sample', data=json.dumps(vars(args)).encode(),
                      headers={'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=getattr(args, 'seconds', 12) + 18) as response:
            return json.load(response)
    except HTTPError as error:
        with error:
            raise ValueError(json.load(error).get('error', '采样服务拒绝请求')) from error


def dataset(folder, identity, *, splits=None, excluded=(), groups=None, holes=None):
    placements, fingerprints, labels, partitions = {}, set(), set(), {}
    structural = folder.parent.name == 'structural'
    source = folder.parent.parent / 'roi-classification' if structural else folder
    for path in sorted((source / 'captures').glob('*/capture.json')):
        record = json.loads(path.read_text())
        if record.get('identity') != identity or record.get('schema') != clf.SCHEMA:
            continue
        if not record.get('specimen') or not record.get('batch'):
            continue  # Historical captures remain available for replay but cannot establish split independence.
        group, split = record['placement'], record['split']
        for key in ('specimen', 'batch'):
            value = record.get(key)
            if value and partitions.setdefault((key, value), split) != split:
                raise ValueError('同一实物或采集批次跨数据集')
        if placements.setdefault(group, split) != split:
            raise ValueError(f'摆位 {group} 跨数据集')
        if fingerprints.intersection(record['frames']):
            raise ValueError('检测到重复拍摄帧')
        fingerprints.update(record['frames'])
        for hole, label in record['labels'].items():
            key = (group, hole, label)
            if key in labels:
                raise ValueError(f'摆位 {group} 的 {hole} 重复计数')
            labels.add(key)
            if ((splits is not None and split not in splits) or group in excluded
                    or (holes is not None and hole not in holes)):
                continue
            if groups is not None:
                groups.add(group)
            sequence = []
            for frame in record['records']:
                item = frame['holes'][hole]
                if structural:
                    candidate = item.get('candidate') or dict(center=None, image=None, reason='历史帧无结构定位')
                    item = dict(candidate, reference=item['reference'], reference_reason=item.get('reference_reason', ''))
                image = base.read_image(path.parent / item['image']) if item['image'] else None
                sequence.append((frame['at'], item, image))
            yield split, hole, label, sequence


def labeled_frames(records, split):
    return [(image, int(label == 'installed'))
            for partition, _, label, burst in records if partition == split and label in validation.LABELS
            for _, item, image in burst if image is not None and not item['reason']]


def fit_hog(train, calibration, temporary):
    inputs = np.stack([clf.gradients(image) for image, _ in train])
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(1)
    model.train(inputs, cv2.ml.ROW_SAMPLE, np.array([y for _, y in train], dtype=np.int32))
    model.save(str(temporary))
    _, margin = model.predict(np.stack([clf.gradients(image) for image, _ in calibration]),
                              flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
    values = margin.ravel()
    mean, std = values.mean(), max(values.std(), 1e-6)
    design = np.column_stack(((values - mean) / std, np.ones(len(values))))
    labels = np.array([y for _, y in calibration])
    coefficients = np.zeros(2)
    ridge = np.diag([.03, .001])
    for _ in range(20):
        prob = clf.sigmoid(design @ coefficients)
        hessian = (design.T * (prob * (1 - prob))) @ design + ridge
        update = np.linalg.solve(hessian, design.T @ (labels - prob) - ridge @ coefficients)
        coefficients += update
        if np.linalg.norm(update) < 1e-6:
            break
    scale, offset = coefficients
    return [float(scale / std), float(offset - scale * mean / std)]


def fit_mobilenet(train, temporary, epochs, pretrained=True):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.manual_seed(27)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad_(False)
    for layer in list(model.features.children())[-3:]:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    frames = [p for p, _ in train]
    images = clf.cnn_inputs(frames)
    targets = np.array([y for _, y in train], dtype=np.float32)
    dataset = TensorDataset(torch.from_numpy(images), torch.from_numpy(targets[:, None]))
    batches = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(targets) - targets.sum()) / targets.sum()]))
    model.train()
    for _ in range(epochs):
        for x, y in batches:
            # Keep batch norm statistics stable when the last batch is small.
            for layer in model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
            optimizer.zero_grad()
            loss(model(x), y).backward()
            optimizer.step()
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, clf.SIZE, clf.SIZE), str(temporary), opset_version=13,
                      input_names=['holes'], output_names=['installed_logit'],
                      dynamic_axes={'holes': {0: 'holes'}, 'installed_logit': {0: 'holes'}}, dynamo=False)


def classify_burst(burst, scores, thresholds):
    state = clf.VoteWindow()
    result = 'review'
    for (at, item, _), score in zip(burst, scores):
        vote = clf.decision(score, thresholds)
        result, _ = state.update(at, item['center'], vote, invalid=score is None,
                                 diameter=item.get('diameter'))
    return result if state.fresh else 'review'


def reference_burst(burst):
    history = {}
    result = 'review'
    for _, item, _ in burst:
        result, _ = confirm_state(history, 'hole', item['center'], item['reference'], item.get('reference_reason', ''))
    return result


def score_records(model, records):
    for split, number, label, burst in records:
        scores = [None] * len(burst)
        usable = [(ix, image) for ix, (_, item, image) in enumerate(burst) if image is not None and not item['reason']]
        for (idx, _), score in zip(usable, model.scores([image for _, image in usable])):
            scores[idx] = float(score)
        yield split, number, label, burst, scores


def metrics(scored, thresholds):
    result = {label: Counter() for label in LABELS}
    for _, _, label, burst, values in scored:
        result[label][classify_burst(burst, values, thresholds)] += 1
    return {label: dict(counts) for label, counts in result.items()}


def calibrate(scored):
    best = None
    for low in (.05, .10, .15, .20, .25, .30, .35):
        for high in (.65, .70, .75, .80, .85, .90, .95):
            counts = metrics(scored, (low, high))
            if counts['installed'].get('missing') or counts['missing'].get('installed') or (
                    counts['blocked'].get('installed') or counts['blocked'].get('missing')):
                continue
            installed = counts['installed'].get('installed', 0)
            missing = counts['missing'].get('missing', 0)
            ranking = (min(installed, missing), installed + missing, high - low)
            if installed and missing and (best is None or ranking > best[0]):
                best = (ranking, (low, high))
    return best[1] if best else None


def previous_selection(folder, identity):
    try:
        selected = json.loads((folder / 'selection.json').read_text())
    except FileNotFoundError:
        return {}
    return selected if selected['manifest']['identity'] == identity else {}


def compare(folder, active, kinds, epochs, *, extra_train=(), provenance=None):
    identity = validation.identity(active)
    previous = previous_selection(folder, identity)
    captures = list(dataset(folder, identity, splits=('train', 'validation')))
    support = Counter((split, hole, label) for split, hole, label, burst in captures
                      if sum(image is not None and not item['reason'] for _, item, image in burst) >= clf.MIN_AGREE)
    eligible = sorted({n for _, n, _, _ in captures if all(
        support[split, n, label] >= clf.MINIMUM[split]
        for split in ('train', 'validation') for label in validation.LABELS)})
    if not eligible:
        raise ValueError('暂无孔达到每种状态 10 组有效训练和 5 组有效调参样本')
    captures = [row for row in captures if row[1] in eligible]
    train, tune = (labeled_frames(captures, name) for name in ('train', 'validation'))
    train.extend(extra_train)
    report = {'identity': identity, 'holes': eligible, 'validation': {}, 'reference': {}}
    for n in eligible:
        report['reference'][n] = {label: dict(Counter(reference_burst(b) for s, h, y, b in captures
                                                      if (s, h, y) == ('validation', n, label))) for label in LABELS}
    candidates = []
    folder.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        suffix = '.xml' if kind == 'hog' else '.onnx'
        temporary = folder / f'.{uuid4().hex}{suffix}'
        try:
            calibration = fit_hog(train, tune, temporary) if kind == 'hog' else fit_mobilenet(train, temporary, epochs)
            digest = base.sha256(temporary.read_bytes()).hexdigest()
            file = folder / (f'{kind}-{digest[:16]}' + suffix)
            temporary.replace(file)
        finally:
            temporary.unlink(missing_ok=True)
        manifest = dict(schema=clf.SCHEMA, identity=identity, kind=kind, file=file.name, sha256=digest,
                        calibration=calibration, thresholds={}, test={}, training={})
        if provenance:
            manifest['photo_training'] = provenance
        model = clf.Classifier(folder, manifest, active, allow_experimental=True)
        scored = list(score_records(model, [r for r in captures if r[0] == 'validation']))
        validation_report = report['validation'][kind] = {}
        confirmed = 0
        for n in eligible:
            hole_scores = [r for r in scored if r[1] == n]
            thresholds = calibrate(hole_scores)
            if thresholds is None:
                continue
            manifest['thresholds'][n] = thresholds
            manifest['training'][n] = {split: {label: support[split, n, label] for label in validation.LABELS}
                                      for split in ('train', 'validation')}
            counts = validation_report[n] = metrics(hole_scores, thresholds)
            confirmed += sum(counts[label].get(label, 0) for label in validation.LABELS)
        base.write_json(folder / f'candidate-{kind}.json', manifest)
        if manifest['thresholds']:
            candidates.append(((len(manifest['thresholds']), confirmed, kind == 'hog'), manifest))
    if not candidates:
        raise ValueError('验证集上没有候选模型能同时正确识别两种状态')
    _, manifest = max(candidates, key=lambda result: result[0])
    base.write_json(folder / 'selection.json', dict(manifest=manifest, tested=False,
                    used_placements=previous.get('used_placements', [])))
    report['selected'] = dict(kind=manifest['kind'], sha256=manifest['sha256'])
    base.write_json(folder / 'comparison.json', report)
    return report


def test_selection(folder, active):
    identity = validation.identity(active)
    selected = previous_selection(folder, identity)
    if not selected or selected['tested']:
        raise ValueError('请先冻结本轮模型和阈值，每轮只可使用一次新的独立测试集')
    if selected['manifest'].get('photo_training'):
        check_photo_holdout(folder, identity, selected['manifest']['photo_training'])
    manifest = selected['manifest']
    model = clf.Classifier(folder, manifest, active, allow_experimental=True)
    groups = set()
    captures = list(dataset(folder, identity, splits=('test',), excluded=selected['used_placements'],
                            groups=groups, holes=model.thresholds))
    support = Counter((hole, label) for _, hole, label, _ in captures)
    blocked_minimum = 5
    ready = all(support[n, label] >= (blocked_minimum if label == 'blocked' else clf.MINIMUM['test'])
                for n in model.thresholds for label in LABELS)
    if not ready:
        raise ValueError('每个冻结孔需至少 20 组新已装、20 组新空孔及 5 组遮挡测试')
    scored = list(score_records(model, captures))
    manifest['test'] = {n: metrics([item for item in scored if item[1] == n], thresholds)
                        for n, thresholds in model.thresholds.items()}
    selected.update(tested=True, used_placements=sorted(set(selected['used_placements']) | groups))
    base.write_json(folder / 'selection.json', selected)
    return dict(kind=manifest['kind'], sha256=manifest['sha256'],
                holes={n: dict(counts=counts, qualifies=clf.qualified(counts))
                       for n, counts in manifest['test'].items()})


def check_photo_holdout(folder, identity, provenance):
    """Still-image supplements are training-only, including captures added after selection."""
    for path in (folder / 'captures').glob('*/capture.json'):
        entry = json.loads(path.read_text())
        if entry.get('identity') != identity:
            continue
        excluded = provenance.get('held',{}) if entry['split']=='train' else provenance
        if (entry['specimen'] in excluded.get('specimens',[]) or entry['batch'] in excluded.get('batches',[])
                or set(entry['frames']).intersection(excluded.get('frames',[]))):
            raise ValueError('已复核照片与校准或测试采集共用了工件、批次或原图')


def promote(folder, active, candidate, evidence):
    model = clf.Classifier(folder, candidate, active)
    if evidence.get('sha256') != candidate['sha256'] or evidence.get('identity') != candidate['identity']:
        raise ValueError('真机验收记录须对应同一模型和标定')
    if not (evidence['seconds'] >= 60 and evidence['fps'] >= 18 and 0 < evidence['p95_ms'] <= 120):
        raise ValueError('直播测试未达到 60 秒、18 fps、P95 120 ms')
    eligible = {}
    for number, thresholds in model.thresholds.items():
        check = evidence['holes'].get(number, {})
        if (check.get('seconds', 0) >= 60 and 0 <= check.get('flips', np.inf) <= 1
                and 0 < check.get('recovery_s', np.inf) <= 2 and check.get('invalid_cleared') is True):
            eligible[number] = thresholds
    if not eligible:
        raise ValueError('暂无孔同时通过实物分类、稳定和复扫验收')
    path = folder / 'approved.json'
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous['identity'] == candidate['identity'] and not previous['thresholds'].keys() <= eligible.keys():
            raise ValueError('新模型尚未覆盖原有通过孔位，继续使用现行模型')
    base.write_json(path, dict(candidate, thresholds=eligible, live_evidence=evidence))
    return sorted(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=base.DEFAULT_DATA)
    parser.add_argument('--pipeline', choices=('rim', 'structural'), default='rim')
    parser.add_argument('--face', choices=refs.FACES, default='R')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('trace', 'capture'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--condition', required=True, choices=CONDITIONS)
        source = cmd.add_mutually_exclusive_group()
        source.add_argument('--url')
        source.add_argument('--web-port', type=int)
        if name == 'trace':
            cmd.add_argument('--seconds', type=float, default=60)
        else:
            cmd.add_argument('--specimen', required=True)
            cmd.add_argument('--batch', required=True)
            cmd.add_argument('--split', choices=clf.MINIMUM, required=True)
            cmd.add_argument('--placement', required=True)
            cmd.add_argument('--hole', action='append', required=True, metavar='Rxx:installed|missing|blocked')
    sub.add_parser('station-report').add_argument('csv', type=Path)
    for action in ('mark-centers', 'blind-crops', 'diagnose'):
        sub.add_parser(action).add_argument('run', type=Path)
    cmd = sub.add_parser('compare')
    cmd.add_argument('--kind', choices=('hog', 'mobilenet', 'both'), default='both')
    cmd.add_argument('--epochs', type=int, default=12)
    sub.add_parser('test-held-out')
    cmd = sub.add_parser('trial')
    cmd.add_argument('kind', choices=('hog', 'mobilenet'))
    cmd = sub.add_parser('promote')
    cmd.add_argument('kind', choices=('hog', 'mobilenet'))
    cmd.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    folder = model_root(args.data, args.face) / 'roi-classification'
    if args.pipeline == 'structural':
        folder = folder.parent / 'structural' / 'roi-classification'
    cv2.setNumThreads(1)
    try:
        if args.command == 'station-report':
            import screw_diagnosis as diagnosis
            print(json.dumps(diagnosis.station_report(args.csv), ensure_ascii=False, indent=2))
            return
        if args.command in ('trace', 'capture') and args.web_port is not None:
            print(json.dumps(request_capture(args.web_port, sample_request(vars(args))), ensure_ascii=False))
            return
        store = refs.ReferenceStore(args.data)
        active = store.active(args.face)
        if not active:
            raise ValueError('检查面尚未标定')
        if args.command in ('mark-centers', 'blind-crops', 'diagnose'):
            import screw_diagnosis as diagnosis
            if args.command == 'mark-centers':
                result = diagnosis.prepare(args.run, active)
            elif args.command == 'blind-crops':
                result = diagnosis.blind_crops(args.run, active)
            else:
                result = diagnosis.diagnose(args.run, store, args.face)
            print(json.dumps(result, ensure_ascii=False))
        elif args.command == 'compare':
            if args.epochs < 1:
                raise ValueError('训练轮数必须大于 0')
            kinds = ('hog', 'mobilenet') if args.kind == 'both' else (args.kind,)
            with validation.lock_records(args.data):
                print(json.dumps(compare(folder, active, kinds, args.epochs), ensure_ascii=False, indent=2))
        elif args.command == 'test-held-out':
            with validation.lock_records(args.data):
                print(json.dumps(test_selection(folder, active), ensure_ascii=False, indent=2))
        elif args.command == 'trial':
            candidate = json.loads((folder / f'candidate-{args.kind}.json').read_text())
            model = clf.Classifier(folder, candidate, active, allow_experimental=True)
            if not model.thresholds:
                raise ValueError('候选模型没有可用于试判的孔')
            base.write_json(folder / 'trial.json', candidate)
            print(f'试判孔：{", ".join(sorted(model.thresholds))}。重启隔离实例后加载。')
        elif args.command == 'promote':
            evidence = json.loads(args.evidence.read_text())
            with validation.lock_records(args.data):
                if validation.identity(store.active(args.face)) != validation.identity(active):
                    raise ValueError('标定已更新，请重新验收')
                selected = previous_selection(folder, validation.identity(active))
                if not selected or not selected['tested'] or selected['manifest']['kind'] != args.kind:
                    raise ValueError('只有通过独立测试的冻结模型可以启用')
                print(json.dumps(promote(folder, active, selected['manifest'], evidence), ensure_ascii=False))
        else:
            sample = sample_request(vars(args))
            camera = poe_preview.Camera(poe_preview.resolve_url(args.url))
            try:
                result = collect(store, camera, sample)
            finally:
                camera.stop()
            print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError, cv2.error, ImportError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
