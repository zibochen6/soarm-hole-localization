"""Physical fastener recipes and persistent workpiece decisions."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
import sqlite3

from inspection_references import FACES, ReferenceConflict


HOLES = tuple(h['id'] for g in FACES['R']['groups'] for h in g['holes'])
LEGACY_MAPPING = {n: n for n in HOLES}


class ScanRecipe:
    """A versioned mapping from calibrated views to required physical fasteners."""
    def __init__(self, references):
        path = references.root / 'scan-recipe.json'
        config = json.loads(path.read_text()) if path.exists() else None
        self.mapping = config['views'] if config is not None else {'R': LEGACY_MAPPING}
        if not self.mapping or not self.mapping.keys() <= FACES.keys():
            raise ValueError('配方需要已知的检查面')
        self.versions = {}
        self.ready = True
        for face, mapping in self.mapping.items():
            known = {h['id'] for g in FACES[face]['groups'] for h in g['holes']}
            if (not mapping or not mapping.keys() <= known or len(set(mapping.values())) != len(mapping)
                    or not all(isinstance(n, str) and n.strip() for n in mapping.values())):
                raise ValueError('配方包含未知孔号或同面重复物理孔')
            active = references.active(face)
            self.versions[face] = active['version'] if active else None
            required = {h['id'] for g in active['profile']['groups'] for h in g['holes']
                        if h.get('state') == 'required'} if active else set()
            self.ready &= required == mapping.keys()
        if config is None:
            self.version = self.versions['R']
        else:
            if config.get('schema') != 1 or config.get('profiles') != self.versions:
                self.ready = False
            self.version = hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.required = sorted({n for mapping in self.mapping.values() for n in mapping.values()})

    def next_group(self, decisions, face):
        best = None
        rank = (0, False)
        for view, mapping in self.mapping.items():
            for group in FACES[view]['groups']:
                remaining = [h['id'] for h in group['holes'] if h['id'] in mapping
                             and decisions.get(mapping[h['id']], {}).get('status') != 'installed']
                score = (len(remaining), view == face)
                if remaining and score > rank:
                    best = dict(face=view, label=FACES[view]['label'], group=group['name'], holes=remaining)
                    rank = score
        return best


SCHEMA = """
CREATE TABLE IF NOT EXISTS workpieces (
    id INTEGER PRIMARY KEY, profile TEXT NOT NULL, opened_at TEXT NOT NULL,
    closed_at TEXT
);
CREATE TABLE IF NOT EXISTS piece_recipes (
    piece INTEGER PRIMARY KEY REFERENCES workpieces(id), required TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY, piece INTEGER NOT NULL REFERENCES workpieces(id),
    hole TEXT NOT NULL, status TEXT NOT NULL, source TEXT NOT NULL,
    frame INTEGER, at TEXT NOT NULL, image BLOB
);
CREATE TABLE IF NOT EXISTS observation_details (
    decision INTEGER PRIMARY KEY REFERENCES decisions(id), metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_matches (
    piece INTEGER NOT NULL REFERENCES workpieces(id), hole TEXT NOT NULL, previous INTEGER NOT NULL,
    frame INTEGER NOT NULL, evidence TEXT NOT NULL, image BLOB NOT NULL,
    PRIMARY KEY(piece, hole, previous)
);
CREATE INDEX IF NOT EXISTS piece_hole ON decisions(piece, hole, id);
"""


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class WorkpieceStore:
    def __init__(self, root):
        self.path = root / 'workpiece-scan.sqlite3'

    @contextmanager
    def write(self):
        # SQLite also serializes writes when more than one process uses this data directory.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(descriptor)
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.executescript(SCHEMA)
            db.execute('BEGIN IMMEDIATE')
            yield db

    @staticmethod
    def snapshot(db):
        piece = db.execute("""
            SELECT id, profile, opened_at FROM workpieces
            WHERE closed_at IS NULL ORDER BY id DESC LIMIT 1
        """).fetchone()
        if piece is None:
            return None
        piece_id, profile, opened_at = piece
        rows = db.execute("""
            SELECT id, hole, status, source, frame, at FROM decisions
            WHERE id IN (SELECT MAX(id) FROM decisions WHERE piece = ? GROUP BY hole)
        """, (piece_id,))
        holes = {hole: dict(event=event, status=status, source=source, frame=frame, at=at)
                 for event, hole, status, source, frame, at in rows}
        has_recipe = db.execute("SELECT 1 FROM sqlite_master WHERE name='piece_recipes'").fetchone()
        entry = db.execute('SELECT required FROM piece_recipes WHERE piece=?', (piece_id,)).fetchone() if has_recipe else None
        required = json.loads(entry[0]) if entry else list(HOLES)
        installed = sum(holes.get(n, {}).get('status') == 'installed' for n in required)
        passed = installed == len(required)
        if passed:
            passed_at = max(holes.values(), key=lambda item: item['event'])['at']
        else:
            passed_at = None
        trials = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='trial_matches'").fetchone():
            for hole, previous, frame in db.execute(
                    'SELECT hole, previous, frame FROM trial_matches WHERE piece=?', (piece_id,)):
                decision = holes.get(hole, {})
                if decision.get('status', 'pending') == 'pending' and decision.get('event', 0) == previous:
                    trials[hole] = frame
        return dict(trial_matches=trials, id=piece_id, profile=profile, opened_at=opened_at, passed_at=passed_at,
                    status='passed' if passed else 'scanning', installed=installed,
                    total=len(required), required=required, holes=holes)

    def current(self):
        if not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=2)) as db:
            db.execute('BEGIN')
            # A reader may arrive between file creation and the first schema transaction.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='decisions'").fetchone():
                return None
            return self.snapshot(db)

    def start(self, previous, profile, required=HOLES):
        if not required or len(set(required)) != len(required):
            raise ValueError("应装清单为空或包含重复孔")
        with self.write() as db:
            current = self.snapshot(db)
            if previous != (current['id'] if current else None):
                raise ReferenceConflict('当前工件已切换，请刷新后再开始')
            now = timestamp()
            if current:
                db.execute('UPDATE workpieces SET closed_at = ? WHERE id = ?', (now, previous))
            row = db.execute('INSERT INTO workpieces(profile, opened_at) VALUES (?, ?)', (profile, now))
            db.execute('INSERT INTO piece_recipes VALUES (?, ?)', (row.lastrowid, json.dumps(list(required))))
            return self.snapshot(db)

    def save_trials(self, piece, profile, matches):
        with self.write() as db:
            current = self.snapshot(db)
            if not current or (current['id'], current['profile'], current['status']) != (piece, profile, 'scanning'):
                return
            for hole, previous, frame, evidence, image in matches:
                decision = current['holes'].get(hole, {})
                if (hole in current['required'] and decision.get('event', 0) == previous
                        and decision.get('status', 'pending') == 'pending'):
                    db.execute('INSERT OR IGNORE INTO trial_matches VALUES (?,?,?,?,?,?)',
                               (piece, hole, previous, frame, json.dumps(evidence, allow_nan=False), image))

    def record(self, piece, profile, updates, *, reopen_model_conflict=False):
        with self.write() as db:
            current = self.snapshot(db)
            if not current or (current['id'], current['profile']) != (piece, profile):
                raise ReferenceConflict('当前工件或参考图已切换')
            for update in updates:
                hole, previous, status, source, frame, image, *details = update
                if hole not in current['required'] or status not in ('installed', 'missing', 'conflict', 'pending'):
                    raise ValueError('无效孔位或判定')
                if current['holes'].get(hole, {}).get('event') != previous:
                    raise ReferenceConflict(f'{hole} 的结果已更新，请重新查看')
                verified_conflict = (reopen_model_conflict and source == 'model' and status == 'conflict'
                                     and current['holes'].get(hole, {}).get('status') == 'installed')
                if current['status'] == 'passed' and source != 'recheck' and not verified_conflict:
                    raise ReferenceConflict('当前工件已通过，请先发起单孔复检')
                row = db.execute("""
                    INSERT INTO decisions(piece, hole, status, source, frame, at, image)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (piece, hole, status, source, frame, timestamp(), image))
                if details:
                    db.execute('INSERT INTO observation_details VALUES (?,?)',
                               (row.lastrowid, json.dumps(details[0], allow_nan=False)))
                current['holes'][hole] = {'event': row.lastrowid}
            return self.snapshot(db)
