"""Train SOARM binary candidates on a Jetson GPU and export from immutable collection snapshots."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import time
import sys

from binary_training_host import jetson_model, training_environment

if __name__ == '__main__' and not {'-h','--help'}.intersection(sys.argv) and not jetson_model():
    raise SystemExit('SOARM 模型训练仅允许在 NVIDIA Jetson 上执行')

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from binary_dataset import (CODES, FOCUS, HOLES, KEYS, QUOTAS, V8, coverage, file_hash, folds, freeze_token,
                            identities, independent_counts, load, pack_model, setup, split, supervised, write)
from binary_evaluation import CUTS, focus_summary, frame_scores, metrics, preferred, rank, replay, score_onnx
from binary_trial import BinaryTrial
from presence_pixels import cnn_inputs
from v8_presence import VERSION

SEED = 20261126
INDEX = {h: i for i, h in enumerate(HOLES)}


class PerHoleResidualHead(nn.Module):
    def __init__(self, in_dim, num_holes=53):
        super().__init__()
        self.num_holes = num_holes
        self.shared = nn.Sequential(nn.Dropout(.2), nn.Linear(in_dim, 2))
        self.delta = nn.Sequential(nn.Dropout(.2), nn.Linear(in_dim, 2 * num_holes))
        nn.init.zeros_(self.delta[1].weight)
        nn.init.zeros_(self.delta[1].bias)
        self.register_buffer('active', torch.ones(num_holes))

    def forward(self, x):
        offsets = self.delta(x).reshape(-1, self.num_holes, 2) * self.active.view(1, -1, 1)
        return (self.shared(x).unsqueeze(1) + offsets).reshape(-1, 2 * self.num_holes)

    def fused(self):
        base, delta = self.shared[1], self.delta[1]
        result = nn.Linear(base.in_features, 2 * self.num_holes)
        with torch.no_grad():
            mask = self.active.repeat_interleave(2)
            result.weight.copy_(base.weight.repeat(self.num_holes, 1) + mask[:, None] * delta.weight)
            result.bias.copy_(base.bias.repeat(self.num_holes) + mask * delta.bias)
        return result.eval()


def encoder_model():
    pretrained = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).eval()
    return nn.Sequential(pretrained.features, pretrained.avgpool, nn.Flatten(1),
                         *list(pretrained.classifier.children())[:2]).eval().requires_grad_(False)


def encode(encoder, patches):
    device = training_environment()['device']
    encoder.to(device)
    ids = [i for i, p in enumerate(patches) if p is not None]
    features = torch.zeros((len(patches), encoder[3].out_features))
    with torch.no_grad():
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            features[batch] = encoder(torch.from_numpy(cnn_inputs([patches[i] for i in batch])).to(device)).cpu()
    encoder.cpu()
    return features


def batches(rows, indices, epochs):
    ids = [i for i in indices if supervised(rows[i])]
    if not ids:
        raise ValueError('没有可训练的实物裁图')
    strata = Counter((rows[i]['label'], rows[i]['hole'], setup(rows[i])) for i in ids)
    rounds = Counter((c, h) for c, h, _ in strata)
    holes = Counter(c for c, h in rounds)
    weights = [1 / (holes[c] * rounds[c, h] * strata[c, h, s])
               for i in ids for c, h, s in [(rows[i]['label'], rows[i]['hole'], setup(rows[i]))]]
    weights = torch.tensor(weights, dtype=torch.float64)
    generator = torch.Generator().manual_seed(SEED)
    ids = torch.tensor(ids)
    for _ in range(epochs):
        yield from ids[torch.multinomial(weights, len(ids), replacement=True, generator=generator)].split(96)


def targets(rows):
    return torch.tensor([CODES.index(r['truth']) for r in rows])


def fit_shared(features, rows, ids, epochs):
    device = training_environment()['device']
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.Dropout(.2), nn.Linear(features.shape[1], 2)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    labels = targets(rows)
    for batch in batches(rows, ids, epochs):
        optimizer.zero_grad()
        nn.functional.cross_entropy(head(features[batch].to(device)), labels[batch].to(device)).backward()
        optimizer.step()
    return head.cpu().eval()


def fit_delta(features, rows, ids, shared, strength, epochs):
    device = training_environment()['device']
    torch.manual_seed(SEED)
    head = PerHoleResidualHead(features.shape[1])
    head.shared.load_state_dict(shared.state_dict())
    head.shared.requires_grad_(False).eval()
    counts = independent_counts(rows, ids)
    head.active.copy_(torch.tensor([min(counts[h].values()) >= 2 for h in HOLES]))
    if head.active.any():
        head.to(device)
        optimizer = torch.optim.AdamW(head.delta.parameters(), lr=.001)
        labels = targets(rows)
        hids = torch.tensor([INDEX[r['hole']] for r in rows])
        for batch in batches(rows, ids, epochs):
            optimizer.zero_grad()
            flat = head(features[batch].to(device)).reshape(-1, len(HOLES), 2)
            logits = flat[torch.arange(len(batch),device=device), hids[batch].to(device)]
            loss = nn.functional.cross_entropy(logits, labels[batch].to(device)) + strength * head.delta[1].weight.square().sum()
            loss.backward()
            optimizer.step()
    return head.cpu().eval()


def tune_tail(base, shared, patches, rows, ids, epochs):
    device = training_environment()['device']
    trunk, head = deepcopy(base).to(device), deepcopy(shared).to(device).train()
    tail = trunk[0][-2:]
    tail.requires_grad_(True)
    # Retain the running batch statistics from the pretrained encoder.
    optimizer = torch.optim.AdamW([{'params': tail.parameters(), 'lr': 1e-5},
                                   {'params': head.parameters(), 'lr': 1e-4}])
    labels = targets(rows)
    torch.manual_seed(SEED)
    for batch in batches(rows, ids, min(8, epochs)):
        x = torch.from_numpy(cnn_inputs([patches[i] for i in batch.tolist()]))
        optimizer.zero_grad()
        nn.functional.cross_entropy(head(trunk(x.to(device))), labels[batch].to(device)).backward()
        optimizer.step()
    return trunk.cpu().eval().requires_grad_(False), head.cpu().eval()


def score_head(head, features, rows, patches, ids, views):
    usable = [i for i in ids if patches[i] is not None and rows[i].get('source') != 'manual']
    probs = {}
    if usable:
        with torch.no_grad():
            logits = head(features[usable])
            if isinstance(head, PerHoleResidualHead):
                logits = logits.reshape(-1, len(HOLES), 2)[torch.arange(len(usable)), [INDEX[rows[i]['hole']] for i in usable]]
            probs.update(zip(usable, logits.softmax(1).numpy()))
    return frame_scores(rows, patches, ids, probs, views)


def export_model(folder, trunk, head, patches, cutoff, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    residual = isinstance(head, PerHoleResidualHead)
    reference = nn.Sequential(trunk, head).eval()
    model = nn.Sequential(trunk, head.fused()).eval() if residual else nn.Sequential(reference, nn.Softmax(1)).eval()
    if not residual:
        reference = model
    name = 'logits' if residual else 'probabilities'
    real = [p for p in patches if p is not None]
    if not real:
        raise ValueError('缺少 ONNX 对照输入')
    def inputs(n):
        return torch.from_numpy(cnn_inputs([real[(i * 17) % len(real)] for i in range(n)]))
    path = folder / 'model.onnx'
    torch.onnx.export(model, inputs(4), path, opset_version=13, dynamo=False, input_names=['holes'],
                      output_names=[name], dynamic_axes={'holes': {0: 'batch'}, name: {0: 'batch'}})
    net = cv2.dnn.readNetFromONNX(str(path))
    parity = []
    with torch.no_grad():
        for size in (1, 4, 26, 27):
            x = inputs(size)
            net.setInput(x.numpy())
            actual, expected = net.forward(), reference(x).numpy()
            assert actual.shape == expected.shape == (size, len(HOLES) * 2 if residual else 2)
            np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
            parity.append(dict(batch=size, shape=list(actual.shape), max_abs=float(np.abs(actual-expected).max())))
    config = dict(metadata, head='per_hole_residual' if residual else 'shared_binary', holes=list(HOLES),
                  classes=list(CODES), input=[3,96,96], locator=VERSION, preprocessing='presence_pixels.cnn_inputs',
                  pretrained='ImageNet MobileNetV3-Small', review_below=cutoff, seed=SEED, sha256=file_hash(path))
    write(folder/'model.json', config)
    write(folder/'opencv-parity.json', {'opencv': cv2.__version__, 'batches': parity})
    return config


def train(folder, dest, extra=(), baseline=None, delta_l2=.001, epochs=18, head_kind='per_hole_residual'):
    environment = training_environment()
    if not math.isfinite(delta_l2) or delta_l2 < 0 or epochs < 1:
        raise ValueError('delta-l2 或训练轮数无效')
    if dest.exists():
        raise FileExistsError(f'请为本次训练指定新的输出目录 {dest}')
    torch.set_num_threads(4)
    rows, patches, excluded, snapshots = load([folder, *extra])
    if any(split(r) == 'test' for r in rows):
        raise ValueError('训练快照请仅导出开发和校准集，盲测另用 assess')
    baseline = baseline or (folder if folder.is_dir() else folder.parent)
    incumbent = BinaryTrial(baseline)
    partitions = folds(rows)
    train_ids = [i for i,r in enumerate(rows) if split(r) == 'train']
    calibration = [i for i,r in enumerate(rows) if split(r) == 'validation']
    trunk = encoder_model()
    features = encode(trunk, patches)
    strengths = list(dict.fromkeys([delta_l2, .0001, .001, .01]))
    oof = defaultdict(list)
    def collect(name, events, fold):
        oof[name].extend(dict(e, fold=fold) for e in events)
    for n, part in enumerate(partitions, 1):
        ids, test = part['train'], part['test']
        if not test:
            continue
        shared = fit_shared(features, rows, ids, epochs)
        collect('A0', score_onnx(incumbent, rows, patches, test), n)
        collect('A', score_head(shared, features, rows, patches, test, incumbent.views), n)
        for strength in strengths:
            head = fit_delta(features, rows, ids, shared, strength, epochs)
            collect(f'B:{strength}', score_head(head, features, rows, patches, test, incumbent.views), n)

    dev_rounds = {name: replay(events, patches, .80) for name, events in oof.items()}
    cv = {name: metrics(rounds) for name, rounds in dev_rounds.items()}
    best_l2 = min(strengths, key=lambda s: rank(cv[f'B:{s}'].values())) if cv else delta_l2
    branch = f'B:{best_l2}'
    # Only operator-verified, readable, correctly located independent mistakes can trigger C.
    def mistakes(name):
        return {(e['hole'], e['setup_id']) for e in oof[name]
                if e['view'] != 'blocked' and e['state'] in CODES and e['state'] != e['truth'] and e['available']
                and rows[e['index']].get('verified_readable') is True
                and rows[e['index']].get('verified_location') is True}
    recurring = defaultdict(set)
    for h, s in mistakes('A') & mistakes(branch):
        recurring[h].add(s)
    trigger = sorted(h for h, cases in recurring.items() if len(cases) >= 2)
    use_tail = False
    if trigger and head_kind == 'per_hole_residual':
        for n, part in enumerate(partitions, 1):
            ids, test = part['train'], part['test']
            if not test:
                continue
            base = fit_shared(features, rows, ids, epochs)
            stage, sh = tune_tail(trunk, base, patches, rows, ids, epochs)
            enc = encode(stage, patches)
            delta = fit_delta(enc, rows, ids, sh, best_l2, epochs)
            for key, head in [('C-shared', sh), ('C', delta)]:
                collect(key, score_head(head, enc, rows, patches, test, incumbent.views), n)
        for key in ('C', 'C-shared'):
            dev_rounds[key] = replay(oof[key], patches, .80)
            cv[key] = metrics(dev_rounds[key])
        use_tail = rank(cv['C'].values()) < min(rank(cv[branch].values()), rank(cv['A'].values()))
    shared = fit_shared(features, rows, train_ids, epochs)
    vanilla_trunk, vanilla_shared = trunk, shared
    base_name = 'A'
    if use_tail:
        trunk, shared = tune_tail(trunk, shared, patches, rows, train_ids, epochs)
        features = encode(trunk, patches)
        base_name, branch = 'C-shared', 'C'
    head = fit_delta(features, rows, train_ids, shared, best_l2, epochs)
    eligible = [h for h, flag in zip(HOLES, head.active) if flag]
    selected = [h for h in eligible if cv and preferred(cv[branch][h], cv[base_name][h])]
    if head_kind == 'shared_binary':
        selected = []
    head.active.copy_(torch.tensor([h in selected for h in HOLES]))
    chosen = head if head_kind == 'per_hole_residual' else shared
    cal_events = score_head(chosen, features, rows, patches, calibration, incumbent.views)
    cal = {cut: metrics(replay(cal_events, patches, cut)) for cut in CUTS}
    comparison_at_080 = {}
    if calibration:
        for name, events in [('A0',score_onnx(incumbent, rows, patches, calibration)),
                             (base_name,score_head(shared, features, rows, patches, calibration, incumbent.views)),
                             ('candidate',cal_events)]:
            comparison_at_080[name] = metrics(replay(events, patches, .80))
        if use_tail:
            vanilla_events = score_head(vanilla_shared, encode(vanilla_trunk,patches), rows, patches, calibration, incumbent.views)
            comparison_at_080['A'] = metrics(replay(vanilla_events, patches, .80))
    cutoff = min(CUTS, key=lambda c: rank(cal[c].values())) if calibration else .80
    cov = coverage(rows)
    ready = all(cov[h][s][c] >= minimum for h in HOLES for s in ('train','validation')
                for c, minimum in QUOTAS[s].items()) and bool(cv)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp)/'run'
        out.mkdir()
        meta = dict(training_environment=environment, review_only_holes=list(HOLES), train_counts=dict(Counter(rows[i]['label'] for i in train_ids if supervised(rows[i]))),
                    snapshot_sha256=snapshots[0]['sha256'], snapshots=snapshots, delta_l2=best_l2,
                    eligible_residual_holes=eligible, residual_holes=selected, shared_control=base_name, research_only=True)
        (out/'baseline').mkdir()
        for filename in ('model.json','model.onnx'):
            copyfile(baseline/filename,out/'baseline'/filename)
        if use_tail:
            export_model(out/'control-A', vanilla_trunk, vanilla_shared, patches, cutoff, dict(meta,residual_holes=[]))
        export_model(out/'shared', trunk, shared, patches, cutoff, dict(meta, residual_holes=[]))
        config = export_model(out, trunk, chosen, patches, cutoff, meta)
        np.savez(out/'shared-head.npz', weight=shared[1].weight.detach().numpy(), bias=shared[1].bias.detach().numpy())
        write(out/'coverage.json', cov)
        write(out/'excluded.json', excluded)
        write(out/'partitions.json', [{'fold': n, **{k: [rows[i]['id'] for i in v] for k,v in part.items()}}
                                      for n, part in enumerate(partitions,1)])
        used = {k:set() for k in KEYS}
        for r in rows:
            for k,value in identities(r):
                used[k].add(value)
        write(out/'development-keys.json', {k:sorted(values) for k,values in used.items()})
        checks = [dict(e, predicted=e['state'], review=bool(e['reason']) or e['confidence']<.80) for e in oof[base_name]]
        if selected:
            alternate = {e['id']: e for e in oof[branch]}
            for k, old in enumerate(checks):
                if old['hole'] in selected:
                    e = alternate[old['id']]
                    checks[k] = dict(e, predicted=e['state'], review=bool(e['reason']) or e['confidence'] < .80)
        write(out/'held-out.json', checks)
        write(out/'focus-development.json', {name: {
            'summary':focus_summary(events, dev_rounds.get(name,[]), .80),
            'frames': [e for e in events if e['hole'] in FOCUS],
            'rounds': [r for r in dev_rounds.get(name,[]) if r['hole'] in FOCUS]}
            for name, events in oof.items()})
        tested = {r['hole'] for r in checks}
        skipped = {h:'缺少可在三个独立开发折中对照的两种状态' for h in HOLES if h not in tested}

        write(out/'comparison.json', dict(epochs=epochs, thresholds=CUTS, delta_grid=strengths, selected_l2=best_l2,
              cv_at_080=cv, unassessable=skipped, calibration=cal, calibration_at_080=comparison_at_080, trigger_C=trigger, used_C=use_tail, baseline=incumbent.version,
              focus={h: {name: m[h] for name, m in cv.items()} for h in FOCUS}))
        write(out/'adoption.json', {h:'manual_review' for h in HOLES})
        files = ['model.onnx','model.json','shared/model.onnx','shared/model.json','shared-head.npz','development-keys.json','coverage.json']
        files += ['baseline/model.json','baseline/model.onnx']
        if use_tail:
            files += ['control-A/model.json','control-A/model.onnx']
        digests = {f: file_hash(out/f) for f in files}
        digests['view_templates'] = file_hash(V8/'screw_view_refs.npz')
        status = 'frozen' if ready else 'awaiting_data'
        frozen_at = time() if ready else None
        write(out/'freeze.json', dict(status=status, token=freeze_token(status, digests, frozen_at),
                                      files=digests, frozen_at=frozen_at,
                                      review_below=cutoff, residual_holes=selected))
        pack_model(out,[*files,'freeze.json','adoption.json','opencv-parity.json','shared/opencv-parity.json'])
        out.rename(dest)
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--extra-snapshot', type=Path, action='append', default=[])
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--delta-l2', type=float, default=.001)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--head', choices=['per_hole_residual','shared_binary'], default='per_hole_residual')
    args = parser.parse_args()
    output = args.out or args.folder.parent/(args.folder.stem+'-binary-run')
    train(args.folder, output, args.extra_snapshot, args.baseline, args.delta_l2, args.epochs, args.head)
    print(output)
