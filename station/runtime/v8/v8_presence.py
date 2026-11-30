"""Identical candidate inference and pass criteria on the workbench and the station."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from presence_pixels import canonical, cnn_inputs, gradients

VERSION = 'v8-hard-angle-fp32'
CODES = ('installed', 'unclear', 'missing')
METHODS = ('reference', 'gated', 'direct')
ARTIFACTS = ('templates.npz', 'binary.xml', 'model.onnx')
TARGETS = ('R17', 'R03', 'L09')
ELIGIBLE = tuple(f'{side}{n:02}' for side, count in [('L', 26), ('R', 27)] for n in range(1, count+1))
UNCLEAR = np.array([0.0, 1.0, 0.0])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def template(patch):
    small = cv2.resize(
        cv2.cvtColor(canonical(patch), cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA
    )
    vector = small.astype(np.float32).ravel()
    vector -= vector.mean()
    return vector / max(float(np.linalg.norm(vector)), 1.0)


def passes(matrix):
    if (not isinstance(matrix, dict) or set(matrix) != set(CODES)
            or any(not isinstance(row, dict) or any(k not in CODES or type(n) is not int or n < 0
                   for k,n in row.items()) for row in matrix.values())):
        return False
    rows = [matrix[k] for k in CODES]
    yes, blocked, no = rows
    n_yes, n_bad, n_no = (sum(r.values()) for r in rows)
    return (
        n_yes >= 20
        and n_no >= 20
        and n_bad >= 5
        and yes.get('installed', 0) >= 0.95 * n_yes
        and no.get('missing', 0) >= 0.90 * n_no
        and not yes.get('missing')
        and not no.get('installed')
        and blocked.get('unclear', 0) == n_bad
    )


class Engine:
    def __init__(self, folder, config, methods=METHODS):
        self.config = config
        if config['locator'] != VERSION or tuple(config['classes']) != CODES:
            raise ValueError('模型版本或类别顺序不一致')
        for method, file in zip(METHODS, ARTIFACTS):
            if method not in methods:
                continue
            path = folder / file
            if digest(path) != config['hashes'][file]:
                raise ValueError('模型文件校验失败 ' + file)
            if method == 'reference':
                with np.load(path, allow_pickle=False) as data:
                    self.templates = {key: data[key] for key in data.files}
            elif method == 'gated':
                self.binary = cv2.ml.SVM_load(str(path))
            else:
                self.direct = cv2.dnn.readNetFromONNX(str(path))

    def scores(self, method, entries):
        out = np.tile(UNCLEAR, (len(entries), 1))
        valid = [
            i
            for i, r in enumerate(entries)
            if r['patch'] is not None and (method != 'gated' or not r['reason'])
        ]
        if not valid:
            return out
        patches = [entries[i]['patch'] for i in valid]
        if method == 'direct':
            self.direct.setInput(cnn_inputs(patches))
            values = self.direct.forward().reshape(len(valid), 3)
            if np.all(np.isfinite(values)) and np.allclose(values.sum(axis=1), 1.0, atol=0.002):
                out[valid] = values
        elif method == 'gated':
            features = np.stack([gradients(p) for p in patches])
            _, margin = self.binary.predict(features, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            scale, offset = self.config['calibration']
            p = 1 / (1 + np.exp(-np.clip(scale * margin.ravel() + offset, -50, 50)))
            out[valid] = np.column_stack((p, np.zeros(len(p)), 1 - p))
        elif method == 'reference':
            for i, patch in zip(valid, patches):
                tables = [
                    self.templates.get(entries[i]['hole'] + '_' + label)
                    for label in ('installed', 'missing')
                ]
                if any(t is None for t in tables):
                    continue
                vec = template(patch)
                yes, no = [float(np.max(t @ vec)) for t in tables]
                if max(yes, no) >= 0.32:
                    p = 1 / (1 + np.exp(-9 * (yes - no)))
                    out[i] = (p, 0, 1 - p)
        else:
            raise ValueError('未知分类方法')
        return out


def decide(probabilities, threshold):
    idx = int(np.argmax(probabilities))
    return CODES[idx] if probabilities[idx] >= threshold else 'unclear'


class Approved:
    """Only independently tested holes can produce a live red/green result."""

    def __init__(self, root):
        self.root = Path(root)
        self.active = {}
        self.versions = {}
        self.signature = None
        self.error = ''

    def reload(self):
        try:
            data = (self.root / 'current.json').read_bytes()
        except OSError as exc:
            self.active = {}
            self.versions = {}
            self.signature = None
            self.error = '' if isinstance(exc,FileNotFoundError) else str(exc)
            return
        if data == self.signature:
            return
        try:
            active, engines = {}, {}
            for hole, ident in json.loads(data).items():
                if (
                    hole not in ELIGIBLE
                    or len(ident) != 32
                    or any(c not in '0123456789abcdef' for c in ident)
                ):
                    raise ValueError('启用清单无效')
                folder = self.root / ident
                manifest = json.loads((folder / 'release.json').read_bytes())
                selection = manifest['choices'][hole]
                if not passes(manifest['test'][hole]['matrix']) or manifest['run'] != ident:
                    raise ValueError('逐孔实测未通过')
                if ident not in engines:
                    methods = {v['method'] for v in manifest['choices'].values()}
                    engines[ident] = Engine(folder, manifest, methods)
                active[hole] = (engines[ident], selection)
            self.versions = json.loads(data)
            self.active = active
            self.signature = data
            self.error = ''
        except (ValueError, KeyError, TypeError, OSError, cv2.error) as exc:
            self.active = {}
            self.versions = {}
            self.signature = None
            self.error = str(exc)

    def predict(self, entries):
        outputs = ['unclear'] * len(entries)
        groups = {}
        for idx, entry in enumerate(entries):
            if entry['hole'] in self.active:
                eng, choice = self.active[entry['hole']]
                groups.setdefault((eng, choice['method']), []).append((idx, choice['threshold']))
        for (engine, method), batch in groups.items():
            probs = engine.scores(method, [entries[i] for i, _ in batch])
            for (i, threshold), p in zip(batch, probs):
                outputs[i] = decide(p, threshold)
        return outputs
