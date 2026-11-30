"""Freeze paired training rounds, select alternatives on calibration, and audit fresh test setups."""

from collections import Counter, defaultdict
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

import presence_runs as runs
import presence_samples as samples
import presence_workbench as bench
import v8_presence as model
import v8_trials as trials
from screw_benchmark import fit_hog

ROOT_NAME = 'V8实物对照'
REMOTE_ROOT = '/home/seeed/workspace/soarm-hole-v8-hardcases/presence-models'


def folder(path, ident):
    if not re.fullmatch(r'[0-9a-f]{32}', ident or ''):
        raise ValueError('无效的比较编号')
    return path.parent / ROOT_NAME / ident


def report(path, ident):
    dest = folder(path, ident)
    with closing(samples.connect(path)) as db:
        state = db.execute('SELECT status FROM v8_comparisons WHERE id=?', (ident,)).fetchone()
    if not state or state[0] not in ('frozen', 'assessed'):
        raise ValueError('比较结果尚未就绪')
    return json.loads((dest / 'release.json').read_bytes())


def supervised(r):
    return r['png'] is not None and r['vote'] and r['vote'] in ('unclear', r['expected'])


def freeze(db, dest):
    rows = list(trials.observations(db, ('train', 'validation')))
    groups = defaultdict(set)
    for r in rows:
        if supervised(r) and r['vote'] in ('installed', 'missing') and r['view'] != 'blocked':
            groups[r['hole'], r['split'], r['vote']].add(r['round_id'])
    ready = [
        h
        for h in model.ELIGIBLE
        if all(
            len(groups[h, split, label]) >= minimum
            for split, minimum in [('train', 10), ('validation', 5)]
            for label in ('installed', 'missing')
        )
    ]
    if not ready:
        raise ValueError('还需同孔已装和空孔的实物照片及盲判，每种状态至少 10 组训练、5 组选方案。')
    rows = [r for r in rows if r['hole'] in ready]
    usable = [r for r in rows if supervised(r)]
    if not all(any(r['split'] == 'train' and r['vote'] == c for r in usable) for c in model.CODES):
        raise ValueError('训练轮次还需三种人工判读，含真实看不清的图。')
    dest.mkdir(parents=True)
    manifest_rows, diagnostics = [], []
    counts = {s: dict.fromkeys(model.CODES, 0) for s in ('train', 'validation', 'test')}
    with ZipFile(dest / 'dataset.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for r in rows:
            item = {k: v for k, v in r.items() if k != 'png'}
            diagnostics.append(item)
            if r['png'] is not None:
                archive.writestr('crops/' + r['token'] + '.png', r['png'])
            if supervised(r):
                manifest_rows.append(
                    dict(
                        id=r['token'],
                        label=r['vote'],
                        split=r['split'],
                        batch=r['round_id'],
                        file=r['shot'],
                        hole=r['hole'],
                        x=r['x'],
                        y=r['y'],
                        diameter=None,
                    )
                )
                counts[r['split']][r['vote']] += 1
        groups_map = {r['round_id']: r['split'] for r in rows}
        archive.writestr(
            'manifest.json',
            json.dumps(
                dict(
                    samples=manifest_rows,
                    counts=counts,
                    groups=groups_map,
                    classes=[dict(id=c, title=bench.TITLES[c]) for c in model.CODES],
                )
            ),
        )
        archive.writestr('observations.json', json.dumps(dict(holes=ready, rows=diagnostics)))
    return ready


def decode(raw):
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None


def read_snapshot(dest):
    with ZipFile(dest / 'dataset.zip') as archive:
        info = json.loads(archive.read('observations.json'))
        files = set(archive.namelist())
        for r in info['rows']:
            name = 'crops/' + r['token'] + '.png'
            r['patch'] = decode(archive.read(name)) if name in files else None
    return info


def metrics(rows, predictions):
    shots = defaultdict(dict)
    for r, p in zip(rows, predictions):
        shots[r['round_id']][r['view']] = (r, p)
    matrix = {c: Counter() for c in model.CODES}
    errors = []
    first_unclear = rescued = 0

    def error_case(row, expected, predicted):
        entry = dict(shot=row['shot'], expected=expected, predicted=predicted)
        if row.get('patch') is not None and row.get('token'):
            entry['crop'] = row['token']
        elif row.get('reason'):
            entry['reason'] = row['reason']
        if row.get('other_target'):
            entry['other_target'] = True
        return entry

    for views in shots.values():
        if 'blocked' in views:
            r, p = views['blocked']
            matrix['unclear'][p] += 1
            if p != 'unclear':
                errors.append(error_case(r, 'unclear', p))
        if not ('normal' in views or 'near' in views):
            continue
        default = next(views[v][0] for v in ('normal', 'near') if v in views)
        r, first = views.get('normal', (default, 'unclear'))
        near_r, second = views.get('near', (r, 'unclear'))
        truth = r['truth']
        wrong = 'installed' if truth == 'missing' else 'missing'
        first_unclear += first == 'unclear'
        rescued += first == 'unclear' and second == truth
        # A wrong decisive display in either view counts even if another frame recovers.
        if second == wrong or first == 'unclear':
            r, p = near_r, second
        else:
            p = first
        matrix[truth][p] += 1
        if p != truth:
            errors.append(error_case(r, truth, p))
    return dict(
        matrix=matrix,
        false_installed=matrix['missing']['installed'],
        missing_total=sum(matrix['missing'].values()),
        initial_observations=sum(matrix['installed'].values()) + sum(matrix['missing'].values()),
        first_unclear=first_unclear,
        after_near_correct=rescued,
        errors=errors,
    )


def rank(m, ms, method):
    mat = m['matrix']
    unsafe = m['false_installed']
    cross = mat['installed']['missing'] + mat['unclear']['installed'] + mat['unclear']['missing']
    unresolved = mat['installed']['unclear'] + mat['missing']['unclear']
    return unsafe, cross, unresolved, m['first_unclear'], int(ms / 2), model.METHODS.index(method), ms


def station_scores(dest, config, groups):
    """Send only target pixels and crop quality. Truth and group assignment stay on the workbench."""
    if not groups:
        return {}
    sources = Path(__file__).resolve().parent
    with TemporaryDirectory() as temp:
        package = Path(temp) / ('score-' + uuid4().hex + '.pyz')
        with ZipFile(package, 'w', compression=ZIP_DEFLATED) as archive:
            archive.write(sources / 'v8_score_worker.py', '__main__.py')
            for script in ('presence_pixels.py', 'v8_presence.py'):
                archive.write(sources / script, script)
            for name in model.ARTIFACTS:
                archive.write(dest / name, name)
            requests = {}
            for hole, (rows, methods) in groups.items():
                crops = []
                for idx, row in enumerate(rows):
                    name = ''
                    if row['patch'] is not None:
                        name = f'{hole}/{idx}.png'
                        archive.writestr(name, cv2.imencode('.png', row['patch'])[1].tobytes())
                    crops.append([name, row['reason']])
                requests[hole] = dict(methods=methods, crops=crops)
            settings = {key: config[key] for key in ('locator', 'classes', 'calibration', 'hashes')}
            archive.writestr('request.json', json.dumps(dict(config=settings, groups=requests)))
        remote = runs.BASE + '/' + dest.name
        runs.ssh(shlex.join(['mkdir', '-p', remote]))
        path = remote + '/' + package.name
        try:
            runs.run_command(['scp', '-q', *runs.SSH, str(package), runs.REMOTE + ':' + path])
            cmd = [
                'docker',
                'run',
                '--rm',
                '--init',
                '--runtime=nvidia',
                '--network',
                'none',
                '-e',
                'OPENBLAS_NUM_THREADS=1',
                '-v',
                path + ':/score.pyz:ro',
                '--entrypoint',
                'python3',
                runs.IMAGE,
                '/score.pyz',
            ]
            output = runs.run_command(['ssh', *runs.SSH, runs.REMOTE, shlex.join(cmd)], timeout=600)
            scores = json.loads(output)
        finally:
            runs.ssh(shlex.join(['rm', '-f', path]))
    for hole, (rows, methods) in groups.items():
        for method in methods:
            values, ms = scores[hole][method]
            if (
                np.shape(values) != (len(rows), 3)
                or not np.isfinite(values).all()
                or not np.isfinite(ms)
            ):
                raise ValueError('Jetson 返回的分类结果不完整')
    return scores


def compare(dest):
    info = read_snapshot(dest)
    data = info['rows']
    labelled = [
        r
        for r in data
        if r['patch'] is not None
        and r['vote'] == r['expected']
        and r['vote'] in ('missing', 'installed')
    ]
    templates = defaultdict(list)
    binary = {'train': [], 'validation': []}
    for r in labelled:
        if r['split'] == 'train':
            templates[r['hole'] + '_' + r['vote']].append(model.template(r['patch']))
        binary[r['split']].append((r['patch'], int(r['vote'] == 'installed')))
    np.savez_compressed(dest / 'templates.npz', **{k: np.stack(v) for k, v in templates.items()})
    calibration = fit_hog(binary['train'], binary['validation'], dest / 'binary.xml')
    if not (dest / 'model.onnx').exists():
        runs.dispatch(dest)
    # Candidate models never receive independent test images.
    config = dict(
        run=dest.name,
        locator=model.VERSION,
        classes=model.CODES,
        calibration=calibration,
        hashes={f: model.digest(dest / f) for f in model.ARTIFACTS},
        choices={},
        validation={},
        test={},
        snapshot_sha256=model.digest(dest / 'dataset.zip'),
        scoring_device='Jetson',
        scoring_image=runs.IMAGE,
    )
    groups = {}
    for hole in info['holes']:
        rows = [
            r
            for r in data
            if r['split'] == 'validation' and r['hole'] == hole and r['method'] == 'auto'
        ]
        if rows:
            groups[hole] = (rows, model.METHODS)
    scores = station_scores(dest, config, groups)
    for hole, (rows, _) in groups.items():
        alternatives = {}
        for method in model.METHODS:
            probs, ms = scores[hole][method]
            candidates = []
            for cut in (0.50, 0.60, 0.70, 0.80, 0.90, 0.97):
                m = metrics(rows, [model.decide(p, cut) for p in probs])
                candidates.append((rank(m, ms, method), cut, m))
            key, cut, m = min(candidates, key=lambda c: c[0])
            alternatives[method] = dict(rank=key, threshold=cut, ms_per_crop=ms, **m)
        winner = min(alternatives, key=lambda k: alternatives[k]['rank'])
        config['validation'][hole] = alternatives
        config['choices'][hole] = dict(method=winner, threshold=alternatives[winner]['threshold'])
    if not config['choices']:
        raise ValueError('还缺 V8 原帧对照')
    runs.write_json(dest / 'release.json', config)


def set_status(path, ident, status, message):
    with closing(samples.connect(path)) as db, db:
        db.execute('UPDATE v8_comparisons SET status=?,message=? WHERE id=?', (status, message, ident))


def worker(path, ident):
    dest = folder(path, ident)
    try:
        set_status(path, ident, 'running', '正在训练并比较三种方法')
        compare(dest)
        set_status(path, ident, 'frozen', '方案已冻结，可以另开独立盲测轮次')
    except Exception as error:
        set_status(path, ident, 'failed', str(error))
        raise


def start(path, resume=False):
    base = path.parent / ROOT_NAME
    base.mkdir(exist_ok=True)
    with (base / '.compare.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(message='比较正在运行')
        with closing(samples.connect(path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            active = db.execute(
                "SELECT id FROM v8_comparisons WHERE status IN ('running','queued') LIMIT 1"
            ).fetchone()
            if resume and not active:
                return
            ident = active[0] if active else uuid4().hex
            dest = folder(path, ident)
            if not active:
                epochs = int(os.environ.get('SOARM_TRI_EPOCHS', '12'))
                if not 1 <= epochs <= 300:
                    raise ValueError('训练轮数应为 1 至 300')
                freeze(db, dest)
                runs.write_json(
                    dest / 'run.json', dict(id=ident, status='queued', epochs=epochs, created=time())
                )
                db.execute(
                    'INSERT INTO v8_comparisons VALUES(?,?,?,?)',
                    (ident, time(), 'queued', '已冻结训练与选方案数据'),
                )
        with (dest / 'worker.log').open('a') as log:
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), str(path), ident],
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
        return dict(id=ident, message='已开始比较')


def assess(path, ident):
    dest = folder(path, ident)
    with (dest / '.assessment.lock').open('a') as lock, closing(samples.connect(path)) as db, db:
        fcntl.flock(lock, fcntl.LOCK_EX)
        db.execute('BEGIN IMMEDIATE')
        config = report(path, ident)
        data = [r for r in trials.observations(db, ('test',), ident) if r['method'] == 'auto']
        for r in data:
            r['patch'] = decode(r.pop('png'))
        rounds = {r['round_id']: r for r in data if r['view'] != 'blocked'}
        pending = []
        groups = {}
        for hole, choice in config['choices'].items():
            if hole in config['test']:
                continue
            rows = [r for r in data if r['hole'] == hole]
            normal = {r['round_id'] for r in rows if r['view'] == 'normal'}
            counts = Counter(
                (r['expected'] if r['view'] == 'blocked' else r['truth'])
                for r in rows
                if r['view'] in ('normal', 'blocked')
            )
            if any(counts[k] < n for k, n in [('installed', 20), ('missing', 20), ('unclear', 5)]):
                pending.append(
                    f'{hole} 已装 {counts["installed"]}/20、空孔 {counts["missing"]}/20、遮挡 {counts["unclear"]}/5'
                )
                continue
            # Count incomplete trial setups as unresolved. A round with no confirmed capture is not a real setup.
            for rid, other in rounds.items():
                if rid not in normal:
                    missing, target = db.execute('SELECT missing,target FROM v8_rounds WHERE id=?', (rid,)).fetchone()
                    if hole not in ((target,) if target else trials.PILOT):
                        continue
                    rows.append(
                        dict(
                            round_id=rid,
                            view='normal',
                            hole=hole,
                            truth='missing' if missing == hole else 'installed',
                            shot=other['shot'],
                            patch=None,
                            reason='未采目标孔',
                            other_target=True,
                        )
                    )
            groups[hole] = (rows, [choice['method']])
        db.commit()
        scores = station_scores(dest, config, groups)
        for hole, (rows, methods) in groups.items():
            choice = config['choices'][hole]
            probs, ms = scores[hole][methods[0]]
            m = metrics(rows, [model.decide(p, choice['threshold']) for p in probs])
            m.update(ms_per_crop=ms, pass_=model.passes(m['matrix']))
            m['pass'] = m.pop('pass_')
            config['test'][hole] = m
        if not config['test']:
            raise ValueError('还缺独立摆位。' + '；'.join(pending))
        runs.write_json(dest / 'release.json', config)
        message = '盲测通过 ' + ('、'.join(h for h, m in config['test'].items() if m['pass']) or '0 孔')
        if pending:
            message += '。待补 ' + '；'.join(pending)
        db.execute("UPDATE v8_comparisons SET status='assessed',message=? WHERE id=?", (message, ident))
    return dict(message=message)


def release(path, ident):
    config = report(path, ident)
    passed = {h: ident for h, m in config['test'].items() if model.passes(m['matrix'])}
    if not passed:
        raise ValueError('暂无通过独立盲测的孔')
    dest = folder(path, ident)
    stage = REMOTE_ROOT + '/.incoming-' + uuid4().hex
    runs.ssh('mkdir -p ' + stage)
    files = ['release.json', *model.ARTIFACTS]
    runs.run_command(
        ['scp', '-q', *runs.SSH, *[str(dest / f) for f in files], runs.REMOTE + ':' + stage + '/']
    )
    script = """import fcntl, json, hashlib, os, pathlib, sys
base=pathlib.Path(sys.argv[1]); stage=pathlib.Path(sys.argv[2]); selected=json.loads(sys.argv[3]); checks=json.loads(sys.argv[4])
with (base/'.enable.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for name,want in checks.items():
  if hashlib.sha256((stage/name).read_bytes()).hexdigest()!=want: raise ValueError(name)
 dest=base/next(iter(selected.values())); dest.mkdir(exist_ok=True)
 for name in checks: os.replace(stage/name,dest/name)
 stage.rmdir()
 file=base/'current.json'; current=json.loads(file.read_bytes()) if file.exists() else {}
 current.update(selected); tmp=base/'current.tmp'; tmp.write_text(json.dumps(current)); os.replace(tmp,file)
"""
    runs.ssh(
        shlex.join(
            [
                'python3',
                '-c',
                script,
                REMOTE_ROOT,
                stage,
                json.dumps(passed),
                json.dumps({f: model.digest(dest / f) for f in files}),
            ]
        )
    )
    return dict(message='实时启用 ' + '、'.join(passed))


def command(path, op, data):
    if op == 'compare':
        return start(path)
    ident = data.get('id')
    folder(path, ident)
    return assess(path, ident) if op == 'assess' else release(path, ident)


if __name__ == '__main__':
    worker(Path(sys.argv[1]), sys.argv[2])
