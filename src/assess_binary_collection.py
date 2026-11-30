"""Evaluate one frozen model on operator-labelled blind setups and assemble the assessed model package."""
import argparse
import csv
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from binary_dataset import FOCUS, HOLES, KEYS, REGRESSION, components, file_hash, frozen, identities, load, pack_model, write
from binary_evaluation import adoption, focus_summary, metrics, replay, score_onnx
from binary_trial import BinaryTrial


def check_blind(run, rows, token):
    if not rows or any(r.get('split') != 'test' or not r.get('setup_id') or r.get('candidate_token') != token for r in rows):
        raise ValueError('盲测快照须来自该冻结候选的独立盲测摆位')
    prior = json.loads((run/'development-keys.json').read_text())
    frozen_at = json.loads((run/'freeze.json').read_text())['frozen_at']
    if any(not isinstance(r.get('captured_at'), (float,int)) or not math.isfinite(r['captured_at'])
           or r['captured_at']<frozen_at for r in rows):
        raise ValueError('盲测含冻结前或无采集时间的原帧')
    prior = {k:set(prior[k]) for k in KEYS}
    for r in rows:
        for key,value in identities(r):
            if value in prior[key]:
                raise ValueError('开发/校准数据与盲测重叠 '+key)
    if any(len({rows[i]['setup_id'] for i in group}) != 1 for group in components(rows)):
        raise ValueError('重复帧、轮次或裁图不能算作两个独立盲测摆位')


def assemble(run, out, decisions, patches, token):
    import onnx
    from onnx import numpy_helper

    candidate, shared = BinaryTrial(run), BinaryTrial(run/'shared')
    config = candidate.config.copy()
    path = out/'model.onnx'
    chosen = {h for h in HOLES if decisions[h]=='per_hole_residual'}
    if chosen == set(config.get('residual_holes',[])):
        copyfile(run/'model.onnx',path)
    else:
        if not chosen <= set(config['residual_holes']):
            raise ValueError('选中的孔未在冻结候选中启用残差')
        model = onnx.load(run/'model.onnx')
        final, = (node for node in model.graph.node if 'logits' in node.output)
        if final.op_type != 'Gemm' or not any(a.name=='transB' and a.i==1 for a in final.attribute):
            raise ValueError('不能识别已冻结的逐孔线性层')
        params = {p.name:p for p in model.graph.initializer}
        with np.load(run/'shared-head.npz', allow_pickle=False) as arrays:
            for name, key in zip(final.input[1:], ('weight','bias')):
                param = params[name]
                values = numpy_helper.to_array(param).copy()
                for i,h in enumerate(HOLES):
                    if h not in chosen:
                        values[2*i:2*i+2] = arrays[key]
                param.CopyFrom(numpy_helper.from_array(values, name))
        onnx.checker.check_model(model)
        onnx.save(model,path)
    config.update(sha256=file_hash(path), research_only=False, frozen_candidate=token,
                  review_only_holes=[h for h in HOLES if decisions[h]=='manual_review'],
                  residual_holes=[h for h in HOLES if h in chosen])
    write(out/'model.json',config)
    final_model = BinaryTrial(out)
    real = [p for p in patches if p is not None]
    if not real:
        # An entirely unlocated blind sample must still produce a manual-review decision.
        real = [np.zeros((96,96,3),np.uint8)]
    parity = []
    for n in (1,4,26,27):
        error = 0.
        for start in range(0,len(HOLES),n):
            holes = [HOLES[(start+i)%len(HOLES)] for i in range(n)]
            batch = [real[(start+i)%len(real)] for i in range(n)]
            bases, offsets = shared.probabilities(batch,holes), candidate.probabilities(batch,holes)
            expected = np.stack([offsets[i] if h in chosen else bases[i] for i,h in enumerate(holes)])
            actual = final_model.probabilities(batch,holes)
            np.testing.assert_allclose(actual,expected,atol=3e-4,rtol=3e-4)
            error = max(error,float(np.abs(actual-expected).max()))
        parity.append(dict(batch=n, max_probability_error=error))
    write(out/'opencv-parity.json',parity)


def manual_diagnostics(archive, rows, models):
    # Only diagnose centres explicitly provided by an operator; automatic results stay in the vote ledger.
    results = {}
    with ZipFile(archive) as z:
        for r in rows:
            if r['hole'] not in FOCUS or not r.get('manual_file'):
                continue
            patch = cv2.imdecode(np.frombuffer(z.read(r['manual_file']),np.uint8),1)
            results[r['id']] = dict(center=r['manual_center'], file=r['manual_file'], reason=r['manual_reason'],
                scores={name: model.probabilities([patch],[r['hole']])[0].tolist() for name,model in models.items()})
    return results


def assess(run, archive, dest):
    token = frozen(run)
    if dest.exists():
        raise FileExistsError(dest)
    if archive.is_dir():
        archive = archive/'dataset.zip'
    rows, patches, _, snapshots = load([archive])
    check_blind(run,rows,token)
    candidate = BinaryTrial(run)
    shared_name = candidate.config.get('shared_control','A')
    models = {'A0':BinaryTrial(run/'baseline'),shared_name:BinaryTrial(run/'shared'),'candidate':candidate}
    if shared_name != 'A':
        models['A'] = BinaryTrial(run/'control-A')
    cutoff = models['candidate'].config['review_below']
    ids = list(range(len(rows)))
    events = {k:score_onnx(m,rows,patches,ids) for k,m in models.items()}
    thresholds = {k:(m.config['review_below'] if k=='A0' else cutoff) for k,m in models.items()}
    rounds = {k:replay(e,patches,thresholds[k]) for k,e in events.items()}
    matrices = {k:metrics(v) for k,v in rounds.items()}
    allowed = models['candidate'].config['residual_holes']
    decisions = {h:adoption(matrices['candidate'][h],matrices[shared_name][h],h in allowed) for h in HOLES}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp)/'assessed'
        out.mkdir()
        assemble(run,out,decisions,patches,token)
        manual = manual_diagnostics(archive,rows,models)
        write(out/'adoption.json',decisions)
        write(out/'blind.json',dict(token=token,threshold=cutoff,thresholds=thresholds,snapshots=snapshots,matrices=matrices,rounds=rounds))
        failures = set()
        for name, sequences in rounds.items():
            for s in sequences:
                if s['hole'] in (*FOCUS,*REGRESSION) and (s['final'] != s['truth'] or
                         any(t['state'] not in ('unclear',s['truth']) for t in s['transitions'])):
                    failures.add((s['hole'],s['round_id']))
        stable = {}
        for k,sequences in rounds.items():
            for s in sequences:
                stable[k,s['round_id'],s['hole']] = s['transitions']
        records = []
        with ZipFile(archive) as z:
            for i, r in enumerate(rows):
                if r['hole'] not in (*FOCUS,*REGRESSION):
                    continue
                entry = dict(id=r['id'],hole=r['hole'],round_id=r['round_id'],setup_id=r['setup_id'],
                             native_center=[r.get('x'),r.get('y')],view=r.get('view','normal'),truth=r['truth'],
                             pose=r.get('pose'),verified_location=r.get('verified_location'),verified_readable=r.get('verified_readable'),
                             original=r['original'],crop=('crops/'+r['file']) if r.get('file') else None,manual=manual.get(r['id']))
                for k in models:
                    event = events[k][i]
                    entry[k] = {field:event[field] for field in ('available','probabilities','state','confidence','reason','seq','stamp')}
                    entry[k]['review'] = bool(event['reason']) or event['confidence']<thresholds[k]
                    entry[k]['vote'] = 'unclear' if entry[k]['review'] else event['state']
                    history = stable[k,r['round_id'],r['hole']]
                    entry[k]['stable'] = next((t['state'] for t in reversed(history) if t['frame']<=event['seq']), 'unclear')
                if (r['hole'],r['round_id']) in failures:
                    for file in [r['original'], 'crops/'+r['file'] if r.get('file') else None, r.get('manual_file')]:
                        if file:
                            target = out/file
                            if not target.exists():
                                target.parent.mkdir(parents=True,exist_ok=True)
                                target.write_bytes(z.read(file))
                records.append(entry)
        write(out/'focus-frames.json',records)
        write(out/'focus-summary.json',{name:focus_summary(events[name],rounds[name],thresholds[name]) for name in models})
        with (out/'per-hole.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            w.writerow(['hole','adoption','model','truth','missing','installed','unclear'])
            for h in HOLES:
                for model, matrix in matrices.items():
                    for truth, line in matrix[h].items():
                        w.writerow([h,decisions[h],model,truth,*[line[c] for c in ('missing','installed','unclear')]])
        pack_model(out,['model.onnx','model.json','adoption.json','opencv-parity.json'])
        out.rename(dest)
    return decisions


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive'):
        p.add_argument(k,type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    assess(args.run,args.archive,args.out)
    print(args.out)
