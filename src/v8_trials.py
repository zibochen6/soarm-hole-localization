"""Paired V8 and hand-centered observations from independently assigned physical setups."""

from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import secrets
from time import time
from uuid import uuid4

import cv2

from v8_presence import ELIGIBLE
import presence_samples as samples
import presence_workbench as bench
from presence_pixels import extract

VERSION = 'v8-hard-angle-fp32'
PILOT = tuple(
    h['id']
    for h in json.loads((samples.PROJECT / 'data-collection/presence-recipe.json').read_text())['holes']
)
VIEWS = ('normal', 'near', 'blocked')
SPLITS = ('train', 'validation', 'test')


def initialize(path):
    with closing(samples.connect(path)) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS v8_rounds(
          id TEXT PRIMARY KEY, split TEXT NOT NULL, missing TEXT NOT NULL, candidate TEXT NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS v8_shots(
          id TEXT PRIMARY KEY REFERENCES captures(request_id), round_id TEXT NOT NULL REFERENCES v8_rounds,
          hole TEXT NOT NULL, view TEXT NOT NULL, sha TEXT NOT NULL, created REAL NOT NULL,
          UNIQUE(round_id,hole,view), UNIQUE(round_id,hole,sha));
        CREATE INDEX IF NOT EXISTS v8_shot_source ON v8_shots(sha);
        CREATE TABLE IF NOT EXISTS v8_readings(
          token TEXT PRIMARY KEY, shot TEXT NOT NULL REFERENCES v8_shots, method TEXT NOT NULL,
          x REAL,y REAL, png BLOB, reason TEXT NOT NULL, vote TEXT NOT NULL DEFAULT '', UNIQUE(shot,method));
        CREATE TABLE IF NOT EXISTS v8_comparisons(
          id TEXT PRIMARY KEY, created REAL NOT NULL, status TEXT NOT NULL, message TEXT NOT NULL);
        """)
        if 'target' not in {c[1] for c in db.execute('PRAGMA table_info(v8_rounds)')}:
            db.execute("ALTER TABLE v8_rounds ADD COLUMN target TEXT NOT NULL DEFAULT ''")


def new_round(path, inputs):
    ident = inputs.get('id', '')
    if (
        not isinstance(ident, str)
        or len(ident) != 32
        or any(c not in '0123456789abcdef' for c in ident)
    ):
        raise ValueError('轮次请求编号无效')
    target = inputs.get('target', '')
    if target != '' and target not in ELIGIBLE:
        raise ValueError('扩展采集孔号无效')
    holes = (target,) if target else PILOT
    block = len(holes)+1
    split = inputs.get('split')
    if split not in (*SPLITS, 'auto'):
        raise ValueError('请选择训练、选方案或独立盲测')
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        old = db.execute('SELECT * FROM v8_rounds WHERE id=?', (ident,)).fetchone()
        if old:
            if old['target'] != target or (split != 'auto' and old['split'] != split):
                raise bench.Conflict('这个轮次已经分组')
            return dict(old)
        candidate = ''
        if split == 'auto':
            latest = db.execute(
                "SELECT id,status FROM v8_comparisons WHERE status IN ('frozen','assessed') ORDER BY created DESC LIMIT 1"
            ).fetchone()
            needs_test = bool(latest and latest['status'] == 'frozen')
            if latest and latest['status'] == 'assessed':
                from v8_compare import report

                result = report(path, latest['id'])
                needs_test = set(result['choices']) != set(result['test'])
            if needs_test and target:
                from v8_compare import report
                needs_test = target in report(path, latest['id'])['choices']
            count = db.execute(
                "SELECT COUNT(*) FROM v8_rounds WHERE target=? AND split IN ('train','validation')", (target,)
            ).fetchone()[0]
            split = 'test' if needs_test else ('validation' if count // block % 3 == 2 else 'train')
        if split == 'test':
            row = db.execute(
                "SELECT id FROM v8_comparisons WHERE status IN ('frozen','assessed') ORDER BY created DESC LIMIT 1"
            ).fetchone()
            if not row:
                raise ValueError('先用训练和选方案轮次冻结候选，再开始新的独立盲测')
            candidate = row[0]
            if target:
                from v8_compare import report
                if target not in report(path,candidate)['choices']:
                    raise ValueError('该孔尚未冻结候选，请先完成训练和选方案')
        previous = [
            r[0]
            for r in db.execute(
                'SELECT missing FROM v8_rounds WHERE split=? AND candidate=? AND target=? ORDER BY created',
                (split, candidate, target),
            )
        ]
        start = len(previous) // block * block
        state = secrets.choice([m for m in ('', *holes) if m not in previous[start:]])
        db.execute('INSERT INTO v8_rounds(id,split,missing,candidate,created,target) VALUES(?,?,?,?,?,?)',
                   (ident, split, state, candidate, time(), target))
        return dict(db.execute('SELECT * FROM v8_rounds WHERE id=?', (ident,)).fetchone())


def overview(path):
    with closing(samples.connect(path)) as db:
        rows = [dict(r) for r in db.execute('SELECT * FROM v8_rounds ORDER BY created DESC')]
        shots = [
            dict(r)
            for r in db.execute("""SELECT s.id,s.hole,s.view,s.round_id,
                    EXISTS(SELECT 1 FROM v8_readings r WHERE r.shot=s.id AND r.method='manual') AS centered
                    FROM v8_shots s ORDER BY s.created""")
        ]
        by_round = {}
        for shot in shots:
            by_round.setdefault(shot['round_id'], []).append(shot)
        for r in rows:
            r['shots'] = by_round.get(r['id'], [])
        tally = db.execute("""SELECT count(*),count(CASE WHEN vote!='' THEN 1 END)
                              FROM v8_readings WHERE png IS NOT NULL""").fetchone()
        models = [
            dict(r) for r in db.execute('SELECT * FROM v8_comparisons ORDER BY created DESC LIMIT 10')
        ]
    return dict(
        rounds=rows, holes=PILOT, eligible=ELIGIBLE, reviewed=tally[1], readable_queue=tally[0], comparisons=models
    )


def add_reading(db, shot, method, png, reason, x=None, y=None):
    db.execute(
        'INSERT INTO v8_readings(token,shot,method,png,reason,x,y) VALUES(?,?,?,?,?,?,?)',
        (uuid4().hex, shot, method, png, reason or '', x, y),
    )


def capture(path, data, freeze=None):
    rid, hole, view = data.get('round_id'), data.get('hole'), data.get('view')
    if hole not in ELIGIBLE or view not in VIEWS or data.get('confirmed') is not True:
        raise ValueError('请先对照实物确认本轮装配状态，并选择目标孔和视角')
    slot = (rid, hole, view)
    key = hashlib.sha256(json.dumps(slot).encode()).hexdigest()[:32]
    existing = 'SELECT id FROM v8_shots WHERE round_id=? AND hole=? AND view=?'
    with closing(samples.connect(path)) as db:
        row = db.execute('SELECT * FROM v8_rounds WHERE id=?', (rid,)).fetchone()
        if row is None:
            raise ValueError('请先开始独立轮次')
        if hole not in ((row['target'],) if row['target'] else PILOT):
            raise ValueError('该孔不在本轮实物核对范围内')
        old = db.execute(existing, slot).fetchone()
        if old:
            return dict(id=old[0])

    def freeze_v8():
        raw, meta, version = (freeze or bench.locate_capture)()
        if version != VERSION:
            raise ValueError('本次原帧没有来自已选的 V8 定位器')
        return raw, meta, version

    def record(db, cap):
        if db.execute(existing, slot).fetchone():
            return
        if row['split'] == 'test':
            state = db.execute(
                'SELECT status FROM v8_comparisons WHERE id=?', (row['candidate'],)
            ).fetchone()
            if not state or state[0] not in ('frozen', 'assessed'):
                raise ValueError('未找到本轮对应的冻结方案')
        sha = db.execute(
            'SELECT pixel_sha FROM frames WHERE batch=? AND file=?', (cap['batch'], cap['file'])
        ).fetchone()[0]
        if db.execute(
            'SELECT 1 FROM v8_shots WHERE sha=? AND (round_id<>? OR hole=?)', (sha, rid, hole)
        ).fetchone():
            raise ValueError('这张原帧已经用于另一轮次或同孔的另一视角，请重新摆放并取新帧')
        db.execute('INSERT INTO v8_shots VALUES(?,?,?,?,?,?)', (key, rid, hole, view, sha, time()))
        p = db.execute(
            'SELECT x,y,png,reason FROM samples WHERE batch=? AND file=? AND hole=?',
            (cap['batch'], cap['file'], hole),
        ).fetchone()
        if p:
            add_reading(db, key, 'auto', p['png'], p['reason'], p['x'], p['y'])
        else:
            add_reading(db, key, 'auto', None, 'V8 未定位目标孔')

    bench.capture(path, dict(request_id=key, round='v8-' + rid), freeze_v8, record=record)
    return dict(id=key)


def center(path, data):
    key = data.get('shot')
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        shot = db.execute(
            """SELECT s.*,r.split,r.candidate,c.batch,c.file,b.images FROM v8_shots s
           JOIN v8_rounds r ON r.id=s.round_id JOIN captures c ON c.request_id=s.id JOIN batches b USING(batch)
           WHERE s.id=?""",
            (key,),
        ).fetchone()
        if not shot:
            raise ValueError('没有这张现场图')
        if db.execute("SELECT 1 FROM v8_readings WHERE shot=? AND method='manual'", (key,)).fetchone():
            return dict(saved=True)
        if shot['split'] == 'test' and db.execute(
            'SELECT status FROM v8_comparisons WHERE id=?', (shot['candidate'],)
        ).fetchone()[0] not in ('frozen', 'assessed'):
            raise ValueError('本次盲测已经封存')
        if data.get('unavailable') is True:
            add_reading(db, key, 'manual', None, '原图无法指认孔心')
        else:
            image = cv2.imread(str(Path(shot['images']) / shot['file']))
            if image is None:
                raise OSError('无法读取采集原图')
            x, y = float(data['x']), float(data['y'])
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
                raise ValueError('手选孔心超出原图')
            peers = [
                tuple(r)
                for r in db.execute(
                    'SELECT x,y FROM samples WHERE batch=? AND file=? AND hole!=?',
                    (shot['batch'], shot['file'], shot['hole']),
                )
            ]
            patch, _, _, reason = extract(image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (x, y), peers)
            png = cv2.imencode('.png', patch)[1].tobytes() if patch is not None else None
            add_reading(db, key, 'manual', png, reason, x, y)
    return dict(saved=True)


def blind_next(path):
    with closing(samples.connect(path)) as db:
        row = db.execute("""SELECT token FROM v8_readings WHERE vote='' AND png IS NOT NULL
                            ORDER BY token LIMIT 1""").fetchone()
    return dict(token=row[0] if row else None)


def vote(path, data):
    value = data.get('vote')
    if value not in bench.CLASSES:
        raise ValueError('请选择图片显示的状态')
    with closing(samples.connect(path)) as db, db:
        hit = db.execute(
            "UPDATE v8_readings SET vote=? WHERE token=? AND png IS NOT NULL AND vote=''",
            (value, data.get('token')),
        )
        if not hit.rowcount:
            old = db.execute(
                'SELECT vote FROM v8_readings WHERE token=?', (data.get('token'),)
            ).fetchone()
            if not old or old[0] != value:
                raise bench.Conflict('这张图已由其他人判读，请刷新')
    return dict(saved=True)


def observations(db, splits, candidate=None, pixels=True):
    cols = ',v.png' if pixels else ',v.png IS NOT NULL AS has_png'
    query = """SELECT s.id AS shot,s.round_id,s.hole,s.view,s.sha,r.split,r.missing,
               v.method,v.token,v.vote,v.x,v.y,v.reason FROM v8_shots s JOIN v8_rounds r ON r.id=s.round_id
               JOIN v8_readings v ON v.shot=s.id""".replace(
        'v.reason FROM', 'v.reason' + cols + ' FROM'
    )
    conditions = ['r.split IN (' + ','.join('?' for _ in splits) + ')']
    args = list(splits)
    if candidate:
        conditions.append('r.candidate=?')
        args.append(candidate)
    for record in db.execute(
        query + ' WHERE ' + ' AND '.join(conditions) + ' ORDER BY s.created,v.method', args
    ):
        row = dict(record)
        row['truth'] = 'missing' if row.pop('missing') == row['hole'] else 'installed'
        row['expected'] = 'unclear' if row['view'] == 'blocked' else row['truth']
        yield row


def human_report(path):
    totals, paired = {}, {}
    with closing(samples.connect(path)) as db:
        for r in observations(db, ('train', 'validation'), pixels=False):
            group = totals.setdefault((r['hole'], r['view'], r['method']), Counter())
            group['total'] += 1
            result = 'unavailable' if not r['has_png'] else r['vote'] or 'pending'
            group[result] += 1
            group['correct'] += result == r['expected']
            paired.setdefault(r['shot'], {})[r['method']] = (r, result)
    comparisons = Counter()
    for pair in paired.values():
        if set(pair) != {'auto', 'manual'}:
            continue
        a, av = pair['auto']
        m, mv = pair['manual']
        if 'pending' in (av, mv) or m['view'] == 'blocked':
            continue
        comparisons['paired'] += 1
        comparisons['manual_correct_auto_failed'] += mv == m['truth'] and av != a['truth']
        comparisons['both_unreadable'] += all(v in ('unclear', 'unavailable') for v in (av, mv))
    return dict(
        counts=[dict(hole=k[0], view=k[1], method=k[2], **v) for k, v in totals.items()],
        pairs=dict(comparisons),
    )
