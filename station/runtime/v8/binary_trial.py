"""Batched native-frame screw decisions shared by the station and its diagnostic view."""
import base64
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np

from screw_view_quality import ViewQuality
from presence_pixels import cnn_inputs, extract
from v8_presence import ELIGIBLE, VERSION


def native_patches(image, gray, points, side, targets=None):
    height, width = gray.shape
    ids = Counter(p['id'] for p in points)
    centers = [((p['x'] + .5) * width / 450 - .5, (p['y'] + .5) * height / 800 - .5)
               for p in points]
    holes, patches = {}, {}
    for i, (point, center) in enumerate(zip(points, centers)):
        hole = point['id']
        # Retain every centre for neighbour limits and ID conflicts, including locked holes.
        if (hole not in ELIGIBLE or ids[hole] != 1 or not hole.startswith(side)
                or (targets is not None and hole not in targets)):
            continue
        if any(np.hypot(point['x'] - q['x'], point['y'] - q['y']) < 6
               for j, q in enumerate(points) if j != i):
            continue
        patch, _, _, reason = extract(image, gray, center, centers[:i] + centers[i + 1:])
        holes[hole] = dict(x=point['x'], y=point['y'], state='waiting', review=True, reason=reason)
        if patch is not None:
            patches[hole] = patch
    return holes, patches


def station_trial_enabled(config_bytes):
    state_dir = os.environ.get('SOARM_INSPECTION_STATE')
    if not state_dir:
        return False
    state = Path(state_dir)
    try:
        return ((state / 'station-mode').read_bytes().strip() == b'binary-pilot'
                and (state / 'binary-pilot' / 'trial-config.sha256').read_bytes().strip()
                == sha256(config_bytes).hexdigest().encode('ascii'))
    except OSError:
        return False


class BinaryTrial:
    def __init__(self, root):
        config_bytes = (root / 'model.json').read_bytes()
        self.config = json.loads(config_bytes)
        self.head_kind = self.config.get('head', 'shared_binary')
        self.hole_index = {h: i for i, h in enumerate(self.config['holes'])}
        if self.head_kind not in ('shared_binary', 'per_hole_residual'):
            raise ValueError('未知二分类头')
        if self.head_kind == 'per_hole_residual' and tuple(self.config['holes']) != tuple(ELIGIBLE):
            raise ValueError('逐孔模型输出顺序与固定孔序不符')
        self.review_only = frozenset(self.config.get('review_only_holes', []))
        if self.review_only - set(ELIGIBLE):
            raise ValueError('复看名单含未知孔号')
        model = root / 'model.onnx'
        if (self.config['locator'] != VERSION or self.config['classes'] != ['missing', 'installed']
                or sorted(self.config['holes']) != sorted(ELIGIBLE)
                or self.config['input'] != [3, 96, 96]
                or self.config['preprocessing'] != 'presence_pixels.cnn_inputs'
                or not 0.5 <= self.config['review_below'] <= 1
                or sha256(model.read_bytes()).hexdigest() != self.config['sha256']):
            raise ValueError('分类模型的孔号、类别、预处理或文件校验不匹配')
        self.views = ViewQuality()
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.field_trial_votes = (self.head_kind == 'per_hole_residual'
                                  and self.config.get('research_only') is True
                                  and station_trial_enabled(config_bytes))
        self.version = self.config['sha256']
        if 'review_only_holes' in self.config or self.head_kind == 'per_hole_residual':
            policy = [self.version, self.head_kind, self.config['review_below'], sorted(self.review_only)]
            if self.field_trial_votes:
                policy.append('binary_pilot')
            self.version = sha256(json.dumps(policy).encode()).hexdigest()

    def probabilities(self, patches, holes):
        if not len(patches) or len(patches) != len(holes):
            raise ValueError('孔号与裁图批次不匹配')
        self.net.setInput(cnn_inputs(patches))
        raw = self.net.forward()
        if self.head_kind == 'per_hole_residual':
            count = len(self.hole_index)
            if raw.shape != (len(patches), 2 * count) or not np.isfinite(raw).all():
                raise ValueError('逐孔二分类模型输出无效')
            pairs = raw.reshape(len(patches), count, 2)[np.arange(len(patches)), [self.hole_index[h] for h in holes]]
            pairs = pairs.astype(np.float64)
            exp = np.exp(pairs - pairs.max(1, keepdims=True))
            return exp / exp.sum(1, keepdims=True)
        if (raw.shape != (len(patches), 2) or not np.isfinite(raw).all()
                or raw.min() < 0 or raw.max() > 1 or not np.allclose(raw.sum(1), 1, atol=.002)):
            raise ValueError('二分类模型输出无效')
        return raw

    def predict(self, image, gray, points, side, targets=None):
        holes, patches = native_patches(image, gray, points, side, targets)
        if patches:
            scores = self.probabilities(list(patches.values()), list(patches))
            for hole, probs in zip(patches, scores):
                confidence = float(max(probs))
                state = self.config['classes'][int(np.argmax(probs))]
                reason = holes[hole]['reason'] or self.views.reason(hole,patches[hole],state)
                if not reason and hole in self.review_only and not self.field_trial_votes:
                    reason = '该孔待人工复核'
                holes[hole].update(state=state, confidence=confidence, reason=reason,
                                   review=bool(reason) or confidence < self.config['review_below'],
                                   installed=float(probs[1]), missing=float(probs[0]))
        return holes, patches

    def observations(self, holes, patches):
        return [(hole, self.version, 'unclear' if holes[hole]['review'] else holes[hole]['state'], patch)
                for hole, patch in patches.items()]

    def preview(self, image, side, holes):
        preview = cv2.resize(image, (450, 800), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise ValueError('无法生成同帧预览')
        return dict(holes=holes, image=base64.b64encode(encoded).decode('ascii'), side=side, model=self.version)

    def frame(self, image, gray, points, side):
        holes, _ = self.predict(image, gray, points, side)
        return self.preview(image, side, holes)
