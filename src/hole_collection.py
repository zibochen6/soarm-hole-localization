"""Durable, target-specific photo collection for the local workbench."""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from time import time
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np

import presence_samples as samples
import presence_workbench as bench
from presence_pixels import extract


GUIDE = samples.PROJECT / 'data-collection/presence-guides'
STATES = ('installed', 'missing', 'unclear')
SPLITS = ('train', 'validation', 'test')
TARGETS = dict(zip(SPLITS, (30, 10, 20)))
FIELDS = ('id,hole,truth,label,split,round_id,created,seq,model,width,height,'
          'x,y,diameter,source,reason,status,sha,crop IS NOT NULL AS has_crop')


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(samples.connect(path)) as db, db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript("""
        CREATE TABLE IF NOT EXISTS collection_rounds(
          id TEXT PRIMARY KEY, split TEXT NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS collection_settings(
          singleton INTEGER PRIMARY KEY CHECK(singleton=1), hole TEXT NOT NULL,
          truth TEXT NOT NULL, confirmed INTEGER NOT NULL,
          round_id TEXT REFERENCES collection_rounds, revision INTEGER NOT NULL);
        INSERT OR IGNORE INTO collection_settings VALUES(1,'R17','installed',0,NULL,0);
        CREATE TABLE IF NOT EXISTS collection_shots(
          id TEXT PRIMARY KEY, hole TEXT NOT NULL, truth TEXT NOT NULL, label TEXT NOT NULL,
          split TEXT NOT NULL, round_id TEXT NOT NULL REFERENCES collection_rounds,
          created REAL NOT NULL, seq TEXT NOT NULL, model TEXT NOT NULL,
          width INTEGER NOT NULL, height INTEGER NOT NULL, x REAL, y REAL, diameter REAL,
          source TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL,
          sha TEXT NOT NULL, pixel_sha TEXT NOT NULL, peers TEXT NOT NULL,
          original BLOB NOT NULL, crop BLOB);
        CREATE INDEX IF NOT EXISTS collection_hole ON collection_shots(hole,created DESC);
        CREATE INDEX IF NOT EXISTS collection_pixels ON collection_shots(pixel_sha);
        CREATE TABLE IF NOT EXISTS collection_cancelled(id TEXT PRIMARY KEY);
        """)


def settings(db):
    return dict(db.execute("""
        SELECT s.hole,s.truth,s.confirmed,s.round_id,s.revision,r.split
        FROM collection_settings s LEFT JOIN collection_rounds r ON r.id=s.round_id
    """).fetchone())


def shot(db, ident):
    row = db.execute(f'SELECT {FIELDS} FROM collection_shots WHERE id=?', (ident,)).fetchone()
    return dict(row) if row else None


def overview(path, before=None):
    with closing(samples.connect(path)) as db:
        db.execute('BEGIN')
        current = settings(db)
        hole = current['hole']
        totals = {
            split: dict.fromkeys(STATES, 0)
            for split in SPLITS
        }
        hole_progress = {
            ident: dict.fromkeys((*STATES, 'pending'), 0)
            for ident in samples.HOLES
        }
        for row in db.execute("""
            SELECT hole,split,label,status,count(*) AS total FROM collection_shots
            WHERE status IN ('saved','pending') GROUP BY hole,split,label,status
        """):
            key = row['label'] if row['status'] == 'saved' else 'pending'
            hole_progress[row['hole']][key] += row['total']
            if row['hole'] == hole and row['status'] == 'saved':
                totals[row['split']][key] += row['total']
        history = [dict(row) for row in db.execute(
            f'SELECT {FIELDS} FROM collection_shots WHERE hole=? AND rowid < '
            'COALESCE((SELECT rowid FROM collection_shots WHERE id=?),9223372036854775807) '
            'ORDER BY rowid DESC LIMIT 21', (hole, before)
        )]
        pending = db.execute(
            f"SELECT {FIELDS} FROM collection_shots WHERE hole=? AND status='pending' "
            "ORDER BY rowid LIMIT 1", (hole,)
        ).fetchone()
    return dict(
        settings=current, totals=totals, targets=TARGETS, history=history[:20],
        more=len(history)>20, pending=pending['id'] if pending else None,
        pending_photo=dict(pending) if pending else None,
        holes=samples.HOLES, hole_progress=hole_progress,
    )


def configure(path, data):
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        current = settings(db)
        if current['revision'] != data.get('revision'):
            raise bench.Conflict('采集设置已变更，已重新读取，请再确认')
        hole = data.get('hole', current['hole'])
        truth = data.get('truth', current['truth'])
        split = data.get('split', current['split'] or 'train')
        if hole not in samples.HOLES or truth not in STATES[:2] or split not in SPLITS:
            raise ValueError('请选择有效的孔位、实物状态和用途')
        if data.get('confirm') is True:
            round_id = uuid4().hex
            db.execute('INSERT INTO collection_rounds VALUES(?,?,?)', (round_id, split, time()))
            confirmed = 1
        else:
            round_id, confirmed = None, 0
        db.execute("""
            UPDATE collection_settings SET hole=?,truth=?,confirmed=?,round_id=?,revision=revision+1
        """, (hole, truth, confirmed, round_id))
    return overview(path)


def request_id(data):
    ident = data.get('id')
    if not isinstance(ident, str) or not re.fullmatch('[0-9a-f]{32}', ident):
        raise ValueError('拍照编号无效')
    return ident


def resolve(path, data):
    ident = request_id(data)
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        saved = shot(db, ident)
        if saved is None:
            db.execute('INSERT OR IGNORE INTO collection_cancelled VALUES(?)', (ident,))
    return dict(record=saved)


def encode_crop(image, center, peers):
    if center is None:
        return None, None, 'V8 没有圈到目标孔'
    if not (0 <= center[0] < image.shape[1] and 0 <= center[1] < image.shape[0]):
        raise ValueError('孔心超出原图')
    patch, diameter, _, reason = extract(
        image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), center, peers
    )
    if patch is None:
        return None, diameter, reason
    ok, encoded = cv2.imencode('.png', patch)
    if not ok:
        raise OSError('孔口裁图保存失败')
    return encoded.tobytes(), diameter, reason


def capture(path, data, freeze=None):
    ident = request_id(data)
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        existing = shot(db, ident)
        if existing:
            return existing
        if db.execute('SELECT 1 FROM collection_cancelled WHERE id=?', (ident,)).fetchone():
            raise bench.Conflict('这次拍照已结束，请重新拍照')
        current = settings(db)
        if not current['confirmed'] or current['revision'] != data.get('revision'):
            raise bench.Conflict('请重新确认当前孔的实物状态')
        raw, meta, model = (freeze or bench.locate_capture)()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if (image is None or not model or 'v8' not in model.lower()
                or image.shape[:2] != (meta['height'], meta['width'])):
            raise OSError('相机未返回可用的 V8 原图')
        pixel_sha = hashlib.sha256(image).hexdigest()
        if db.execute("""
            SELECT 1 FROM collection_shots WHERE pixel_sha=? AND
                (split<>? OR (hole=? AND status<>'discarded'))
        """, (pixel_sha, current['split'], current['hole'])).fetchone():
            raise bench.Conflict('这张画面已采过，请稍微换个角度再拍')

        peers = [(p['x'], p['y']) for p in meta['points'] if p['id'] != current['hole']]
        targets = [p for p in meta['points'] if p['id'] == current['hole']]
        if len(targets) == 1 and (0 <= targets[0]['x'] < meta['width']
                                  and 0 <= targets[0]['y'] < meta['height']):
            center = (targets[0]['x'], targets[0]['y'])
        else:
            center = None
        crop, diameter, reason = encode_crop(image, center, peers)
        x, y = center if center else (None, None)
        unclear = data.get('unclear') is True
        status = 'saved' if crop and not reason and not unclear else 'pending'
        label = 'unclear' if unclear else current['truth'] if status == 'saved' else ''
        db.execute("""
            INSERT INTO collection_shots VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (ident, current['hole'], current['truth'], label, current['split'], current['round_id'],
              time(), str(meta['seq']), model, meta['width'], meta['height'], x, y, diameter,
              'v8' if center else '', reason, status, hashlib.sha256(raw).hexdigest(),
              pixel_sha, json.dumps(peers), raw, crop))
        return shot(db, ident)


def review(path, data):
    ident = request_id(data)
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT * FROM collection_shots WHERE id=?', (ident,)).fetchone()
        if row is None:
            raise ValueError('找不到这张照片')
        if row['status'] == 'discarded':
            if data.get('action') == 'discard':
                return shot(db, ident)
            raise bench.Conflict('这张照片已作废，请重新拍照')
        action = data.get('action')
        x, y, diameter, source, reason, crop = (
            row[k] for k in ('x','y','diameter','source','reason','crop')
        )
        if action == 'discard':
            status, label = 'discarded', ''
        elif action in ('confirm', 'unclear', 'center'):
            if action == 'center':
                x, y = float(data['x']), float(data['y'])
                image = cv2.imdecode(np.frombuffer(row['original'], np.uint8), cv2.IMREAD_COLOR)
                crop, diameter, reason = encode_crop(image, (x, y), json.loads(row['peers']))
                source = 'manual'
            if crop is None:
                raise ValueError('请先在原图点出可裁切的孔心，或作废重拍')
            label = 'unclear' if (action == 'unclear' or data.get('unclear') is True
                                  or row['label'] == 'unclear') else row['truth']
            status = 'saved'
        else:
            raise ValueError('未知的照片操作')
        db.execute("""
            UPDATE collection_shots SET x=?,y=?,diameter=?,source=?,reason=?,crop=?,status=?,label=?
            WHERE id=?
        """, (x, y, diameter, source, reason, crop, status, label, ident))
        return shot(db, ident)


def photo(path, ident, kind):
    column = {'original': 'original', 'crop': 'crop'}[kind]
    with closing(samples.connect(path)) as db:
        row = db.execute(f'SELECT {column} FROM collection_shots WHERE id=?', (ident,)).fetchone()
        return row[0] if row else None


def export(path, stream):
    with closing(samples.connect(path)) as db, ZipFile(stream, 'w') as archive:
        db.execute('BEGIN')
        fields = FIELDS.replace('crop IS NOT NULL AS has_crop', 'crop') + ',pixel_sha'
        counts = {split: dict.fromkeys(STATES, 0) for split in SPLITS}
        rows, groups = [], {}
        for row in db.execute(f"SELECT {fields} FROM collection_shots WHERE status='saved' ORDER BY rowid"):
            item = dict(row)
            crop = item.pop('crop')
            item.update(batch=item['round_id'], session=item['round_id'], file=item['id']+'.png',
                        number=int(item['seq']), revision=0)
            item['captured_at'] = datetime.fromtimestamp(item['created'], timezone.utc).isoformat()
            archive.writestr('crops/'+item['file'], crop)
            rows.append(item)
            groups[item['round_id']] = item['split']
            counts[item['split']][item['label']] += 1
        archive.writestr('manifest.json', json.dumps(
            dict(classes=[dict(id=code,title=bench.TITLES[code]) for code in bench.CLASSES],
                 counts=counts, groups=groups, samples=rows), ensure_ascii=False
        ))
