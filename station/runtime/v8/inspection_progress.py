"""Workpiece coverage from frame-paired v8 observations and operator-reviewed crops."""
import json
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
GROUPS = json.loads((ROOT / 'schema.json').read_text())['classes'].values()
CATALOG = {s: sorted(n for g in GROUPS for n in g['slots'] if n and n.startswith(s)) for s in 'LR'}
JAWS = {s: sorted(n for g in GROUPS if g['name'] in (s+'_G01', s+'_G02') for n in g['slots'] if n)
        for s in 'LR'}
SCHEMA = """
CREATE TABLE IF NOT EXISTS pieces (
  id INTEGER PRIMARY KEY, opened TEXT NOT NULL, ended TEXT, revision INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_piece ON pieces((1)) WHERE ended IS NULL;
CREATE TABLE IF NOT EXISTS photos (
  id INTEGER PRIMARY KEY, piece INTEGER NOT NULL, hole TEXT NOT NULL,
  stream TEXT NOT NULL, frame INTEGER NOT NULL, jpeg BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS holes (
  piece INTEGER NOT NULL, hole TEXT NOT NULL, revision INTEGER NOT NULL, photo INTEGER,
  verdict TEXT, operator TEXT, PRIMARY KEY(piece, hole));
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY, piece INTEGER NOT NULL, hole TEXT NOT NULL, photo INTEGER NOT NULL,
  verdict TEXT NOT NULL, operator TEXT NOT NULL, at TEXT NOT NULL);
"""


class Conflict(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Progress:
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(directory / 'inspection.sqlite3', check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.state = self._read()
        self.since = time.monotonic()
        self.retake_since = {}

    def _read(self):
        row = self.db.execute('SELECT id,opened,ended,revision FROM pieces ORDER BY id DESC LIMIT 1').fetchone()
        if not row:
            return None
        piece, opened, ended, revision = row
        holes = {n: dict(revision=v, photo=p, frame=f, verdict=d, operator=o)
                 for n,v,p,f,d,o in self.db.execute(
                     'SELECT h.hole,h.revision,h.photo,p.frame,h.verdict,h.operator '
                     'FROM holes h LEFT JOIN photos p ON p.id=h.photo WHERE h.piece=?', (piece,))}
        return dict(id=piece, opened=opened, ended=ended, revision=revision, holes=holes)

    def summary(self):
        with self.lock:
            return dict(catalog=CATALOG, jaws=JAWS, piece=self.state)

    def _active(self, piece):
        if not self.state or self.state['id'] != piece or self.state['ended']:
            raise Conflict('本台记录已结束或已换台，请核对当前工件。')

    def change(self, data):
        action, piece = data.get('action'), data.get('piece')
        with self.lock:
            with self.db:
                if action == 'start':
                    current = self.state
                    if (current['id'] if current else None) != piece or (current and not current['ended']):
                        raise Conflict('已有其他操作更新了工件，请核对当前记录。')
                    self.db.execute('INSERT INTO pieces(opened) VALUES (?)', (now(),))
                    self.since = time.monotonic()
                    self.retake_since.clear()
                elif action == 'finish':
                    self._active(piece)
                    if self.state['revision'] != data.get('revision'):
                        raise Conflict('孔位进度刚有更新，请核对后再结束。')
                    self.db.execute('UPDATE pieces SET ended=?, revision=revision+1 WHERE id=?', (now(),piece))
                elif action in ('installed', 'empty', 'pending', 'retake'):
                    self._active(piece)
                    hole, operator = data.get('hole'), data.get('operator')
                    item = self.state['holes'].get(hole) if isinstance(hole,str) else None
                    if not item or not item['photo'] or item['revision'] != data.get('revision'):
                        raise Conflict('这张孔位照片已更新，请重新打开核对。')
                    if not isinstance(operator,str) or not 1 <= len(operator.strip()) <= 64:
                        raise ValueError('请填写检查人工号或姓名。')
                    operator = operator.strip()
                    self.db.execute('INSERT INTO reviews(piece,hole,photo,verdict,operator,at) VALUES (?,?,?,?,?,?)',
                                    (piece,hole,item['photo'],action,operator,now()))
                    photo = None if action == 'retake' else item['photo']
                    verdict = action if action in ('installed', 'empty') else None
                    self.db.execute('UPDATE holes SET revision=revision+1,photo=?,verdict=?,operator=? '
                                    'WHERE piece=? AND hole=?', (photo,verdict,operator,piece,hole))
                    self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?', (piece,))
                    if action == 'retake':
                        self.retake_since[hole] = time.monotonic()
                else:
                    raise ValueError('未知的检查操作。')
            self.state = self._read()
            return dict(catalog=CATALOG, jaws=JAWS, piece=self.state)

    def evidence(self, piece, hole, photo):
        with self.lock:
            row = self.db.execute('SELECT jpeg FROM photos WHERE id=? AND piece=? AND hole=?',
                                  (photo,piece,hole)).fetchone()
            return row[0] if row else None

    def targets(self, side):
        with self.lock:
            piece = self.state
            if not piece or piece['ended'] or side not in CATALOG:
                return None, {}
            holes = piece['holes']
            return piece['id'], {n: (holes.get(n,{}).get('revision',0), self.retake_since.get(n,self.since))
                                 for n in CATALOG[side] if not holes.get(n,{}).get('photo')}

    def save(self, piece, stream, frame, crops):
        with self.lock:
            if not self.state or self.state['id'] != piece or self.state['ended']:
                return
            changed = False
            with self.db:
                for n, (revision, jpeg) in crops.items():
                    item = self.state['holes'].get(n, {})
                    if item.get('photo') or item.get('revision',0) != revision:
                        continue
                    photo = self.db.execute('INSERT INTO photos(piece,hole,stream,frame,jpeg) VALUES (?,?,?,?,?)',
                                            (piece,n,stream,frame,jpeg)).lastrowid
                    self.db.execute('INSERT OR REPLACE INTO holes(piece,hole,revision,photo) VALUES (?,?,?,?)',
                                    (piece,n,revision+1,photo))
                    changed = True
                if changed:
                    self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?', (piece,))
            if changed:
                self.state = self._read()


class Collector:
    def __init__(self, progress):
        self.progress = progress
        self.scene = None
        self.previous = {}

    def observe(self, meta, jpeg, stamp, origin_times, generation):
        side = meta['side']
        piece, targets = self.progress.targets(side)
        scene = (piece,meta['stream'],generation,side)
        if scene != self.scene:
            self.previous.clear()
            self.scene = scene
        if not targets or meta['keyframe'] is None:
            return
        frame, key = int(meta['seq']), int(meta['keyframe'])
        ready = {}
        for p in meta['points']:
            hole = p['id']
            if hole not in targets:
                continue
            revision, since = targets[hole]
            origin = int(p.get('origin_seq',key))
            at = origin_times.get(origin)
            if at is None or at < since or not 0 <= stamp-at <= .45 or origin > frame:
                continue
            xy = (p['x'],p['y'])
            if not (0 <= xy[0] < meta['width'] and 0 <= xy[1] < meta['height']):
                continue
            old = self.previous.get(hole)
            if old and old[0] == revision:
                _, last, last_at, previous_xy = old
                if origin <= last:
                    continue
                if 0 < at-last_at <= .85 and math.dist(xy,previous_xy) <= 12:
                    ready[hole] = (revision,xy)
            self.previous[hole] = (revision,origin,at,xy)
        if not ready:
            return
        # Decode only a frame that yields new evidence, off the video/inference threads.
        image = cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            return
        sy, sx = image.shape[0]/meta['height'], image.shape[1]/meta['width']
        size = (max(16,round(42*sx)),max(16,round(42*sy)))
        crops = {}
        for hole,(revision,(x,y)) in ready.items():
            center = ((x+.5)*sx-.5,(y+.5)*sy-.5)
            tile = cv2.getRectSubPix(image,size,center)
            ok, encoded = cv2.imencode('.jpg',tile,[cv2.IMWRITE_JPEG_QUALITY,96])
            if ok:
                crops[hole] = (revision,encoded.tobytes())
        if crops:
            self.progress.save(piece,meta['stream'],frame,crops)

    def run(self, stream, on_tick=None, on_storage_error=None):
        last = -1
        while not stream.stop.is_set():
            if on_tick is not None:
                try:
                    on_tick(time.monotonic())
                except (sqlite3.Error,OSError) as exc:
                    if on_storage_error is None:
                        raise
                    on_storage_error(exc)
                    stream.stop.wait(.2)
                    continue
            with stream.changed:
                if not stream.changed.wait_for(lambda: stream.compatible and stream.compatible[0] != last,
                                               timeout=.4):
                    continue
                last, stamp, _, jpeg = stream.compatible
                meta = stream.overlay[2]
                generation = stream.generation
                # reset_scene can discard anchors before the next render publishes.
                if meta['stream'] != stream.stream_id or time.monotonic()-stamp > .5:
                    continue
                if (meta['keyframe'] is not None and (meta['side'] != stream.view or
                        meta['keyframe'] not in {str(a.seq) for a in stream.anchors})):
                    meta = dict(meta, side='U', points=[], keyframe=None)
                origins = dict(stream.stamps)
            try:
                self.observe(meta,jpeg,stamp,origins,generation)
            except (sqlite3.Error,OSError) as exc:
                if on_storage_error is not None:
                    on_storage_error(exc)
                else:
                    print('inspection storage:',exc,flush=True)
            except (cv2.error,ValueError) as exc:
                print('inspection evidence:',exc,flush=True)
