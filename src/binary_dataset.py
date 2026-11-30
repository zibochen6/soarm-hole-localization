"""Split and audit the binary collection by physical setup, native frame and crop."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

V8 = Path(__file__).resolve().parents[3] / 'tmp/datasets/soarm-hole-v8'
if str(V8) not in sys.path:
    sys.path.insert(0, str(V8))
from v8_presence import ELIGIBLE

HOLES = tuple(ELIGIBLE)
CODES = ('missing', 'installed')
FOCUS = ('L21', 'R17', 'R22', 'R23')
REGRESSION = ('L20', 'R26', 'L05', 'R06')
KEYS = ('setup_id', 'round_id', 'pixel_sha', 'crop_sha')
QUOTAS = {'train': {'installed': 3, 'missing': 3}, 'validation': {'installed': 1, 'missing': 1},
          'test': {'installed': 20, 'missing': 20, 'blocked': 5}}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def file_hash(path):
    digest = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def split(row):
    return row.get('split', 'train')


def setup(row):
    return row.get('setup_id') or row['round_id']


def supervised(row):
    return (row.get('available', True) and row.get('train_unique', True)
            and row.get('label') in CODES and row.get('truth', row['label']) == row['label']
            and row.get('view') != 'blocked' and row.get('source') != 'manual'
            and row.get('readable', True) and row.get('status', 'saved') == 'saved')


def load(folders):
    rows, patches, excluded, snapshots = [], [], {}, []
    seen_ids, seen_crops = set(), set()
    for folder in folders:
        archive = folder if folder.is_file() else folder / 'dataset.zip'
        audit_file = archive.parent / 'audit-exclude.json'
        audit = json.loads(audit_file.read_text()) if audit_file.exists() else {}
        snapshots.append({'file': str(archive.resolve()), 'sha256': file_hash(archive)})
        originals = set()
        with ZipFile(archive) as z:
            for r in json.loads(z.read('manifest.json'))['samples']:
                ident = r['id']
                if ident in seen_ids:
                    raise ValueError('重复样本 ID ' + ident)
                seen_ids.add(ident)
                if r['hole'] not in HOLES or split(r) not in QUOTAS or r['truth'] not in CODES:
                    raise ValueError('孔号、集合或实物真值无效 ' + ident)
                if not r.get('round_id') or not r.get('pixel_sha'):
                    raise ValueError('缺少轮号或原帧签名 ' + ident)
                if r.get('label') in CODES and r['label'] != r['truth']:
                    raise ValueError('样本标签与实物真值冲突 ' + ident)
                legacy = not r.get('setup_id')
                if legacy and split(r) != 'train':
                    raise ValueError('校准和盲测需要实物 setup_id')
                r['training_only'] = legacy
                if not legacy:
                    original = 'originals/' + r['pixel_sha'] + '.png'
                    if r.get('original') != original:
                        raise ValueError('原帧文件名与签名不符 ' + ident)
                    if original not in originals:
                        native = cv2.imdecode(np.frombuffer(z.read(original), np.uint8), 1)
                        if (native is None or native.shape[:2] != (r['height'],r['width'])
                                or sha256(native).hexdigest() != r['pixel_sha']):
                            raise ValueError('原帧像素校验失败 ' + ident)
                        originals.add(original)
                    if r.get('file') and r['file'] != ident+'.png':
                        raise ValueError('自动裁图文件名无效')
                    if r.get('manual_file') and r['manual_file'] != 'manual/'+ident+'.png':
                        raise ValueError('人工裁图文件名无效')
                    if r.get('manual_file'):
                        manual = cv2.imdecode(np.frombuffer(z.read(r['manual_file']),np.uint8),1)
                        if manual is None or sha256(manual).hexdigest()!=r.get('manual_crop_sha'):
                            raise ValueError('人工裁图哈希不一致 ' + ident)
                    if not ident.isalnum() or len(r['pixel_sha'])!=64:
                        raise ValueError('样本 ID 或签名无效')
                patch = None
                if r.get('file'):
                    patch = cv2.imdecode(np.frombuffer(z.read('crops/' + r['file']), np.uint8), 1)
                    if patch is None:
                        raise ValueError('无法解码裁图 ' + ident)
                    signature = sha256(patch.tobytes()).hexdigest()
                    if r.get('crop_sha', signature) != signature:
                        raise ValueError('裁图哈希不一致 ' + ident)
                    r['crop_sha'] = signature
                r['available'] = patch is not None
                if ident in audit or (legacy and r.get('label') not in CODES):
                    excluded[ident] = audit.get(ident, '看不清')
                    r['train_unique'] = False
                elif patch is not None and supervised(r):
                    key = r['crop_sha']
                    if key in seen_crops:
                        excluded[ident] = '重复裁图'
                        r['train_unique'] = False
                    seen_crops.add(key)
                rows.append(r)
                patches.append(patch)
    components(rows)
    return rows, patches, excluded, snapshots


def identities(row):
    for key in KEYS:
        if row.get(key):
            yield key,row[key]
    if row.get('manual_crop_sha'):
        yield 'crop_sha',row['manual_crop_sha']


def components(rows):
    """Union across each identity separately, including links between different holes."""
    parents = list(range(len(rows)))
    owners = {}

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, r in enumerate(rows):
        for key in identities(r):
            first = owners.setdefault(key, i)
            parents[root(i)] = root(first)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    for group in groups.values():
        if len({split(rows[i]) for i in group}) != 1:
            raise ValueError('setup_id / round_id / pixel_sha / crop_sha 跨集合泄露')
    return list(groups.values())


def folds(rows):
    groups = components(rows)
    train = {i for i, r in enumerate(rows) if split(r) == 'train'}
    candidates, counts = [], Counter()
    for group in groups:
        if group[0] not in train or any(rows[i].get('training_only') for i in group):
            continue
        strata = {(rows[i]['hole'], rows[i]['label']) for i in group if supervised(rows[i])}
        counts.update(strata)
        candidates.append((group, strata))
    eligible = {h for h in HOLES if all(counts[h, label] >= 3 for label in CODES)}
    held = [set() for _ in range(3)]
    balance = [Counter() for _ in held]

    def assignment(item):
        group, strata = item
        fixed = {rows[i]['dev_fold'] for i in group if rows[i].get('dev_fold') is not None}
        if len(fixed) > 1 or fixed - {1, 2, 3}:
            raise ValueError('同组样本跨开发折')
        return next(iter(fixed), None)

    candidates.sort(key=lambda item: (assignment(item) is None, -len(item[1]), min(setup(rows[i]) for i in item[0])))
    for group, strata in candidates:
        strata = {key for key in strata if key[0] in eligible}
        if not any(rows[i]['hole'] in eligible for i in group):
            continue
        fixed = assignment((group, strata))
        n = fixed - 1 if fixed else min(range(3), key=lambda j: (sum(balance[j][k] for k in strata), len(held[j]), j))
        held[n].update(group)
        balance[n].update(strata)
    # An inseparable component may make a three-way comparison impossible for a hole.
    comparable = {h for h in eligible if all(b[h, c] for b in balance for c in CODES)}
    result = []
    for side in held:
        protected = {i for g in groups if g[0] in side and any(rows[j]['hole'] in comparable for j in g) for i in g}
        result.append({'train': sorted(train - protected),
                       'test': sorted(i for i in protected if rows[i]['hole'] in comparable)})
    return result


def independent_counts(rows, ids):
    selected = set(ids)
    counts = {h: dict.fromkeys(CODES, 0) for h in HOLES}
    for group in components(rows):
        keys = {(rows[i]['hole'], rows[i]['label']) for i in group if i in selected
                and not rows[i].get('training_only') and supervised(rows[i])}
        for h, c in keys:
            counts[h][c] += 1
    return counts


def coverage(rows):
    result = {h: {s: dict.fromkeys(targets, 0) for s, targets in QUOTAS.items()} for h in HOLES}
    for group in components(rows):
        conditions = set()
        for i in group:
            r = rows[i]
            if r.get('setup_id'):
                c = 'blocked' if r.get('view') == 'blocked' else r['truth']
                if c in QUOTAS[split(r)]:
                    conditions.add((r['hole'], split(r), c))
        for h, s, c in conditions:
            result[h][s][c] += 1
    return result


def pack_model(folder, files):
    with ZipFile(folder/'model-package.zip','x',ZIP_DEFLATED) as bundle:
        for name in files:
            bundle.write(folder/name,name)
        bundle.write(V8/'screw_view_refs.npz','screw_view_refs.npz')


def freeze_token(status, hashes, frozen_at):
    return sha256(json.dumps([status, hashes, frozen_at], sort_keys=True).encode()).hexdigest()


def frozen(run):
    record = json.loads((run/'freeze.json').read_text())
    if record['status'] != 'frozen':
        raise ValueError('候选尚未冻结，先完成开发与校准采集')
    required = {'model.onnx', 'model.json', 'shared/model.onnx', 'shared/model.json', 'shared-head.npz',
                'development-keys.json', 'coverage.json', 'view_templates', 'baseline/model.json', 'baseline/model.onnx'}
    config = json.loads((run/'model.json').read_text())
    provenance = config.get('training_environment', {})
    if provenance.get('platform') != 'Jetson' or not provenance.get('board') or provenance.get('device') not in ('cuda:0','cpu'):
        raise ValueError('冻结候选缺少 Jetson 训练记录')
    if config.get('shared_control') == 'C-shared':
        required.update({'control-A/model.json','control-A/model.onnx'})
    if set(record['files']) != required:
        raise ValueError('冻结包文件清单不完整')
    hashes = {f: file_hash(V8/'screw_view_refs.npz' if f == 'view_templates' else run/f) for f in required}
    if hashes != record['files'] or freeze_token('frozen', hashes, record['frozen_at']) != record['token']:
        raise ValueError('冻结包校验失败')
    return record['token']
