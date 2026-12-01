"""Server-owned inspection cycles, native machine evidence and atomic handoffs."""
from collections import deque
from contextlib import closing, contextmanager
import json
import math
from pathlib import Path
import sqlite3
import threading
import time

from review_session import REVIEW_EVIDENCE_SECONDS, Review

import cv2
import numpy as np

from inspection_progress import CATALOG, JAWS, Collector, Conflict, Progress, now
from station_scene import StationObserver
from inspection_pace import FaceProgress


SCHEMA = """
CREATE TABLE IF NOT EXISTS cycles (
 piece INTEGER PRIMARY KEY REFERENCES pieces, phase TEXT NOT NULL, serial TEXT,
 view BLOB, successor INTEGER UNIQUE, finished_by TEXT);
CREATE TABLE IF NOT EXISTS machine_evidence (
 id INTEGER PRIMARY KEY, piece INTEGER NOT NULL, hole TEXT NOT NULL, model TEXT NOT NULL,
 state TEXT NOT NULL, stream TEXT NOT NULL, frame INTEGER NOT NULL, photo INTEGER NOT NULL,
 at TEXT NOT NULL, UNIQUE(piece,hole,stream,frame));
CREATE TABLE IF NOT EXISTS cycle_events (
 id INTEGER PRIMARY KEY, piece INTEGER NOT NULL, phase TEXT NOT NULL, stream TEXT, frame INTEGER, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS inspection_actions (
 piece INTEGER NOT NULL, action TEXT NOT NULL, hole TEXT NOT NULL, revision INTEGER NOT NULL,
 at TEXT NOT NULL, PRIMARY KEY(piece,action,hole,revision));
CREATE TABLE IF NOT EXISTS review_boundaries (
 piece INTEGER NOT NULL, hole TEXT NOT NULL, cutoff INTEGER NOT NULL, reason TEXT NOT NULL,
 PRIMARY KEY(piece,hole));
CREATE TABLE IF NOT EXISTS evidence_attention (photo INTEGER PRIMARY KEY REFERENCES photos, reason TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hole_action_receipts (
 piece INTEGER NOT NULL, action TEXT NOT NULL, hole TEXT NOT NULL, version TEXT NOT NULL, evidence TEXT NOT NULL,
 PRIMARY KEY(piece,action,hole,version));
CREATE TABLE IF NOT EXISTS recheck_photos (
 piece INTEGER NOT NULL, hole TEXT NOT NULL, cutoff INTEGER NOT NULL, PRIMARY KEY(piece,hole));
CREATE TABLE IF NOT EXISTS inspection_upgrades (name TEXT PRIMARY KEY);
CREATE INDEX IF NOT EXISTS machine_by_piece ON machine_evidence(piece,hole,id);
"""
ALL = frozenset(CATALOG['L'] + CATALOG['R'])
PREVIEW_EVIDENCE_SECONDS = 5


class ContinuousProgress(Progress):
    required = ALL

    def __init__(self, directory, *, binary_pilot=False):
        self.binary_pilot = binary_pilot
        database = Path(directory) / 'inspection.sqlite3'
        if database.exists():
            with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
                marked = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='binary_pilot_evidence'").fetchone()
            if bool(marked) != binary_pilot:
                raise ValueError('试运行与正式工位必须使用各自的工件库')
        super().__init__(directory)
        self.lock = threading.RLock()
        self.review_ready = threading.Condition(self.lock)
        self.db.executescript(SCHEMA)
        if binary_pilot:
            self.db.execute('CREATE TABLE IF NOT EXISTS binary_pilot_evidence ('
                            'photo INTEGER PRIMARY KEY REFERENCES photos, confidence REAL NOT NULL, '
                            'reason TEXT NOT NULL, decision_ms INTEGER)')
            self.db.execute('CREATE TABLE IF NOT EXISTS trial_rearm_boundaries ('
                            'piece INTEGER PRIMARY KEY REFERENCES pieces, photo_cutoff INTEGER NOT NULL)')
        if self.state and not self.state['ended']:
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO cycles(piece,phase) VALUES (?,'inspecting')",
                                (self.state['id'],))
        self.versions = {}
        self.released = self.calibrated = self.configured = False
        self.stream = self.owner = self.side = None
        self.confirmed_face = None
        self.event_frame = None
        self.epoch = 0
        self.owner_since = self.last_seen = self.last_view = float('-inf')
        self.last_saved_image = None
        self.resume_generation = 0
        self.positions = {}
        self.face_progress = FaceProgress()
        self.timing_owner = None
        self.stable_commits = {}
        self.votes = {}
        self.last_classified = {}
        self.review = None
        self.preview_frames = deque(maxlen=120)
        self.recording_paused = threading.Event()
        self.db.execute('PRAGMA busy_timeout=300')
        self._migrate_conflicts()
        self._load()
        if self.phase in ('inspecting', 'passed'):
            self.identity_lost(None)
        elif self.phase in ('identity_hold','return_required'):
            with self.db:
                self._rearm_unconfirmed_trial()

    @contextmanager
    def _transaction(self, *, pause_on_failure=False):
        # No other reader can see provisional state before SQLite exits its transaction.
        with self.lock:
            since, resume = self.since, self.resume_generation
            try:
                with self.db:
                    yield
            except (sqlite3.Error, OSError):
                if pause_on_failure:
                    self.recording_paused.set()
                self.since, self.resume_generation = since, resume
                self.pause_observations()
                self.last_classified.clear()
                self.last_seen = self.last_view = float('-inf')
                self.last_saved_image = None
                self._load()
                raise

    def _migrate_conflicts(self):
        # Keep every original photograph and verdict. Reopen only a legacy hole
        # whose installed result was later contradicted for this workpiece/model.
        with self.db:
            if self.db.execute("SELECT 1 FROM inspection_upgrades WHERE name='installed-lock-v1'").fetchone():
                return
            if self.state and not self.state['ended']:
                piece = self.state['id']
                rows = self.db.execute(
                    "SELECT hole,MAX(id) FROM machine_evidence e WHERE piece=? GROUP BY hole "
                    "HAVING EXISTS (SELECT 1 FROM machine_evidence a JOIN machine_evidence b "
                    "ON a.piece=b.piece AND a.hole=b.hole AND a.model=b.model AND a.id<b.id "
                    "WHERE a.piece=e.piece AND a.hole=e.hole AND a.state='installed' AND b.state!='installed')",
                    (piece,)).fetchall()
                if rows:
                    self.db.executemany('INSERT INTO review_boundaries VALUES (?,?,?,?)',
                                        [(piece,h,i,'历史判定有冲突，请重新对齐') for h,i in rows])
                    self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?',(piece,))
            self.db.execute("INSERT INTO inspection_upgrades VALUES ('installed-lock-v1')")

    def _load(self):
        self.state = self._read()
        self.machine = {}
        self.manual = {}
        self.review_versions = {}
        self.photo_floors = {}
        self.phase, self.serial = 'waiting', None
        self.handoff_boundary = None
        self.reset_trial = False
        if self.state and not self.state['ended']:
            pid = self.state['id']
            self.photo_floors = dict(self.db.execute('SELECT hole,cutoff FROM recheck_photos WHERE piece=?',(pid,)))
            self.phase, self.serial = self.db.execute('SELECT phase,serial FROM cycles WHERE piece=?',(pid,)).fetchone()
            if self.phase == 'handoff_hold':
                self.handoff_boundary = self.db.execute(
                    "SELECT stream,frame FROM cycle_events WHERE piece=? AND phase='handoff_hold' "
                    "ORDER BY id DESC LIMIT 1", (pid,)).fetchone()
            photo_cutoff=0
            if self.binary_pilot:
                self.reset_trial = bool(self.db.execute(
                    "SELECT 1 FROM cycles WHERE successor=? AND finished_by='trial_reset'", (pid,)).fetchone())
                boundary=self.db.execute('SELECT photo_cutoff FROM trial_rearm_boundaries WHERE piece=?',(pid,)).fetchone()
                if boundary:
                    photo_cutoff=boundary[0]
            for review,hole,verdict,photo,frame,at in self.db.execute(
                    "SELECT r.id,r.hole,r.verdict,r.photo,p.frame,r.at FROM reviews r "
                    "JOIN photos p ON p.id=r.photo AND p.piece=r.piece AND p.hole=r.hole "
                    "WHERE r.piece=? AND r.verdict IN ('operator_installed','operator_recheck') ORDER BY r.id", (pid,)):
                self.review_versions[hole] = review
                if verdict == 'operator_installed':
                    self.manual[hole] = dict(photo=photo,frame=frame,at=at)
                else:
                    self.manual.pop(hole,None)
            for hole,model,state,photo,frame,stream in self.db.execute(
                    'SELECT hole,model,state,photo,frame,stream FROM machine_evidence '
                    'WHERE piece=? AND photo>? ORDER BY id',(pid,photo_cutoff)):
                self.machine[hole] = dict(model=model,state=state,photo=photo,frame=frame,stream=stream)
            if self.binary_pilot:
                for hole, photo, confidence, reason, elapsed in self.db.execute(
                        'SELECT e.hole,d.photo,d.confidence,d.reason,d.decision_ms FROM machine_evidence e '
                        'JOIN binary_pilot_evidence d ON d.photo=e.photo WHERE e.piece=? AND e.photo>?', (pid,photo_cutoff)):
                    if self.machine[hole]['photo'] == photo:
                        self.machine[hole].update(confidence=confidence,reason=reason,decision_ms=elapsed)

            if not self.binary_pilot:
                for hole, photo, reason in self.db.execute(
                        'SELECT e.hole,e.photo,a.reason FROM machine_evidence e JOIN evidence_attention a '
                        'ON e.photo=a.photo WHERE e.piece=?',(pid,)):
                    if self.machine[hole]['photo']==photo:
                        self.machine[hole]['reason']=reason
            for hole, reason in self.db.execute(
                    'SELECT r.hole,r.reason FROM review_boundaries r WHERE r.piece=? AND NOT EXISTS '
                    '(SELECT 1 FROM machine_evidence e WHERE e.piece=r.piece AND e.hole=r.hole AND e.id>r.cutoff)',
                    (pid,)):
                if hole in self.machine:
                    self.machine[hole].update(state='unclear', reason=reason, confidence=None, decision_ms=None)
                if hole not in self.photo_floors:
                    self.photo_floors[hole] = max(self.machine.get(hole,{}).get('photo',0),
                                                  self.state['holes'].get(hole,{}).get('photo') or 0)

    def piece_id(self):
        with self.lock:
            return self.state['id'] if self.state and not self.state['ended'] else None

    def _event(self, piece, phase):
        self.db.execute('INSERT INTO cycle_events(piece,phase,stream,frame,at) VALUES (?,?,?,?,?)',
                        (piece,phase,self.stream,self.event_frame,now()))

    def effective(self):
        return {h:m for h,m in self.machine.items() if self.versions.get(h) == m['model']}

    def all_installed(self):
        installed = {hole for hole, row in self.effective().items() if row['state'] == 'installed'}
        if self.binary_pilot:
            installed.update(self.manual)
        return ALL.issubset(installed)

    def _update_inspection_result(self):
        self._phase('passed' if self.released and self.all_installed() else 'inspecting')

    def _resume_inspection(self):
        if self.binary_pilot:
            self._update_inspection_result()
        else:
            self._phase('inspecting')

    def _phase(self, phase):
        if self.phase != phase:
            if phase not in ('inspecting','passed'):
                self.review = None
                self.confirmed_face = None
            self.db.execute('UPDATE cycles SET phase=? WHERE piece=?', (phase,self.state['id']))
            self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?', (self.state['id'],))
            self._event(self.state['id'],phase)
            self.handoff_boundary = (self.stream, self.event_frame) if phase == 'handoff_hold' else None
            self.phase = phase
            self.state = self._read()

    def configure(self, versions, released):
        """Called only by the local loader after its model and physical trial checks."""
        with self.lock, self.db:
            if self.configured and self.versions == versions and self.released == released:
                return
            self.configured = True
            self.versions, self.released = dict(versions), bool(released and set(versions) == ALL)
            self.votes.clear()
            self.positions.clear()
            if self.phase in ('passed','await_entry','handoff_hold') and not (self.released and self.all_installed()):
                self._phase('return_required' if self.phase == 'await_entry' else
                            'identity_hold' if self.phase == 'handoff_hold' else 'inspecting')
                self.pause_observations()
            if self.phase == 'inspecting':
                self._update_inspection_result()

    def saved_view(self):
        with self.lock:
            if self.phase == 'waiting':
                return None
            raw = self.db.execute('SELECT view FROM cycles WHERE piece=?',(self.state['id'],)).fetchone()[0]
            return cv2.imdecode(np.frombuffer(raw,np.uint8), cv2.IMREAD_COLOR) if raw else None

    def save_view(self, image, stamp):
        with self.lock, self.db:
            if self.phase not in ('inspecting','passed') or stamp-self.last_view < 3:
                return
            self.last_view = stamp
            if self.last_saved_image is not None:
                delta = cv2.absdiff(self.last_saved_image,image).max(axis=2)
                if np.count_nonzero(delta > 18) < .03*delta.size:
                    return
            ok, png = cv2.imencode('.png', image)
            if ok:
                self.db.execute('UPDATE cycles SET view=? WHERE piece=?',(png.tobytes(),self.state['id']))
                self.last_saved_image = image.copy()

    def needs_serial(self):
        with self.lock:
            return self.phase in ('inspecting','passed') or (
                self.phase in ('identity_hold','return_required') and bool(self.serial))

    def pause_observations(self):
        with self.lock:
            if self.owner is not None:
                self.owner = None
                self.epoch += 1
                self.preview_frames.clear()
                self.votes.clear()
                self.positions.clear()

    def interrupt(self, stream):
        with self.lock:
            self.review = None
            self.confirmed_face = None
            self.pause_observations()
            self.stream = stream
            self.last_classified.clear()
            self.last_seen = float('-inf')

    def _rearm_unconfirmed_trial(self):
        # A reset round can start again before any definitive decision or tagged identity.
        if not self.reset_trial or self.serial:
            return False
        piece=self.state['id']
        if self.db.execute("SELECT 1 FROM machine_evidence WHERE piece=? AND state IN ('installed','missing') "
                           'UNION ALL SELECT 1 FROM reviews WHERE piece=? LIMIT 1',(piece,piece)).fetchone():
            return False
        self.db.execute('INSERT OR REPLACE INTO trial_rearm_boundaries '
                        'SELECT ?,COALESCE(MAX(id),0) FROM photos WHERE piece=?',(piece,piece))
        # Keep the original photos and observations. Drop only the current photo pointers.
        self.db.execute('DELETE FROM holes WHERE piece=?',(piece,))
        self.db.execute('UPDATE cycles SET view=NULL WHERE piece=?',(piece,))
        self.pause_observations()
        self.votes.clear()
        self.positions.clear()
        self.last_classified.clear()
        self.last_seen = self.last_view = float('-inf')
        self.last_saved_image = None
        self.since = time.monotonic()
        self._phase('trial_ready')
        self._load()
        return True

    def identity_lost(self, frame, *, camera_gap=False):
        with self._transaction(pause_on_failure=True):
            if self.recording_paused.is_set():
                # Even an already-paused cycle must regain the writer before advertising recovery.
                self.db.execute('BEGIN IMMEDIATE')
            self.event_frame = None if camera_gap and self.binary_pilot and self.phase == 'passed' else frame
            self.last_seen = float('-inf')
            self.pause_observations()
            if self.phase in ('inspecting','passed'):
                if self.phase == 'inspecting' and self._rearm_unconfirmed_trial():
                    return True
                self._phase('handoff_hold' if self.phase=='passed' else 'identity_hold')

    def not_visible(self):
        with self.lock:
            if self.phase in ('identity_hold','return_required','handoff_hold'):
                self.last_seen = float('-inf')

    def interrupted_exit(self):
        # A glimpse of verified empty bench is enough to stop accumulating an unfinished piece.
        # Automatic handoff requires the longer, continuous empty interval.
        with self._transaction(pause_on_failure=True):
            if self.phase in ('inspecting','identity_hold'):
                self.pause_observations()
                if self._rearm_unconfirmed_trial():
                    return True
                self._phase('return_required')

    def awaiting_trial_entry(self, piece):
        with self.lock:
            return self.binary_pilot and self.phase == 'trial_ready' and self.state['id'] == piece

    def trial_handoff(self):
        """A finished untagged trial may re-scan after a camera-observed break."""
        with self.lock:
            if (self.phase == 'handoff_hold' and self.binary_pilot and self.released and self.calibrated and not self.serial
                    and not self.recording_paused.is_set() and self.handoff_boundary):
                stream, frame = self.handoff_boundary
                if stream is not None and frame is not None:
                    return self.state['id'], stream, frame
            return None

    def possible_changeover(self, frame=None, *, observed_exit=False):
        with self._transaction(pause_on_failure=True):
            if self.phase == 'passed':
                self.event_frame = frame
                self.pause_observations()
                self._phase('handoff_hold')
            elif (observed_exit and self.binary_pilot and self.phase == 'handoff_hold'
                  and not self.serial and not (self.handoff_boundary and self.handoff_boundary[1] is not None)):
                # A transport gap has no departure frame. A subsequent visible
                # removal can supply that evidence without operator input.
                self.event_frame = frame
                self._event(self.state['id'], self.phase)
                self.handoff_boundary = (self.stream, frame)

    def departed(self, frame=None):
        with self._transaction(pause_on_failure=True):
            self.event_frame = frame
            self.last_seen = float('-inf')
            self.pause_observations()
            if self.phase in ('passed','handoff_hold'):
                self._phase('await_entry')
            elif self.phase in ('inspecting','identity_hold') and not self._rearm_unconfirmed_trial():
                self._phase('return_required')

    def _next(self, reason):
        previous = self.state['id'] if self.phase != 'waiting' else None
        t = now()
        if reason == 'trial_reset' and not self.binary_pilot:
            raise Conflict('只有试运行可以清除检测状态。')
        if previous is not None:
            if reason != 'trial_reset' and (not self.released or not self.all_installed()):
                raise Conflict('本台还有孔位未确认有螺丝。')
            self.db.execute('UPDATE pieces SET ended=?,revision=revision+1 WHERE id=? AND ended IS NULL',(t,previous))
        new = self.db.execute('INSERT INTO pieces(opened) VALUES (?)',(t,)).lastrowid
        phase = 'trial_ready' if reason == 'trial_reset' else 'inspecting'
        self.db.execute('INSERT INTO cycles(piece,phase) VALUES (?,?)',(new,phase))
        self._event(new,phase)
        if previous is not None:
            self._event(previous,'archived')
            self.db.execute("UPDATE cycles SET phase='archived',successor=?,finished_by=? WHERE piece=?",
                            (new,reason,previous))
        self.pause_observations()
        self.epoch += 1
        self.votes.clear()
        self.positions.clear()
        self.last_classified.clear()
        self.since = time.monotonic()
        self.last_view = float('-inf')
        self.last_saved_image = None
        self._load()

    def arrived(self, stream, frame, stamp, side, uncertain, code=None, *, handoff_piece=None):
        with self._transaction(pause_on_failure=True):
            if self.recording_paused.is_set() or stream != self.stream or stamp < self.since:
                return False
            if handoff_piece is not None:
                boundary = self.trial_handoff()
                if (not boundary or handoff_piece != boundary[0] or
                        (stream == boundary[1] and frame <= boundary[2])):
                    return False
            self.event_frame = frame
            self.last_seen = stamp
            if handoff_piece is not None:
                self._next('camera_reentry')
            elif self.phase in ('waiting','await_entry'):
                self._next('camera')
            elif self.phase == 'trial_ready':
                self._phase('inspecting')
            elif self.phase == 'return_required':
                if not code or code != self.serial:
                    return False
                self._resume_inspection()
            elif uncertain and self.phase in ('inspecting','passed'):
                self.pause_observations()
                if self.phase == 'inspecting' and self._rearm_unconfirmed_trial():
                    return False
                self._phase('handoff_hold' if self.phase == 'passed' else 'identity_hold')
            if self.phase == 'identity_hold' and code and code == self.serial:
                self._resume_inspection()
            if self.phase not in ('inspecting','passed'):
                return False
            if self.serial and code and self.serial != code:
                self.pause_observations()
                self._phase('handoff_hold' if self.phase == 'passed' else 'return_required')
                return False
            if code and not self.serial:
                self.db.execute('UPDATE cycles SET serial=? WHERE piece=?',(code,self.state['id']))
                self.serial = code
            if self.side != side:
                self.review = None
            if self.owner is None or self.side != side:
                self.epoch += 1
                self.preview_frames.clear()
                self.votes.clear()
                self.positions.clear()
                self.owner_since = stamp
            needs_wake = self.owner is None
            self.owner, self.side = self.state['id'], side
            face = (self.owner,stream,side)
            if not self.confirmed_face or self.confirmed_face[:3] != face:
                self.confirmed_face = (*face,stamp)
            if needs_wake:
                self.review_ready.notify_all()
            return True

    def observe_stationary(self, stream, stamp, side):
        """Renew the existing pose match without admitting a new arm or face."""
        with self.lock:
            if (self.recording_paused.is_set() or self.owner is None or stream != self.stream
                    or side != self.side or self.phase not in ('inspecting','passed')
                    or not 0 < stamp-self.last_seen <= .55):
                return False
            self.last_seen = stamp
            return True

    def _confirmed_face(self):
        face = self.confirmed_face
        if face and self.state and face[0] == self.state['id'] and face[1] == self.stream:
            return dict(side=face[2], since=face[3], current=bool(self.owner and
                        0 <= time.monotonic()-self.last_seen <= .85))
        return None

    def token(self, stream, stamp):
        with self.lock:
            if (not self.recording_paused.is_set() and self.owner is not None and stream == self.stream and stamp >= self.owner_since
                    and -.55 <= stamp-self.last_seen <= .55 and self.phase in ('inspecting','passed')):
                return self.owner, self.epoch
            return None

    def debug_owner_since(self, token, stream, side, stamp):
        with self.lock:
            if (token and self.owner is not None and token == (self.owner, self.epoch)
                    and self.phase in ('inspecting', 'passed') and stream == self.stream
                    and side == self.side and stamp >= self.owner_since):
                return self.owner_since
            return None

    def targets(self, side):
        with self.lock:
            if self.phase != 'inspecting' or self.owner is None or side != self.side:
                return None, {}
            pid, targets = super().targets(side)
            return pid, {h:(rev,max(since,self.owner_since)) for h,(rev,since) in targets.items()}

    def save(self, piece, stream, frame, crops):
        with self.lock:
            if piece == self.owner and stream == self.stream and self.phase == 'inspecting':
                super().save(piece,stream,frame,crops)

    def classification_targets(self, token, stream, side, stamp):
        with self.lock:
            if (self.recording_paused.is_set() or side not in CATALOG
                    or self.debug_owner_since(token, stream, side, stamp) is None):
                return set()
            # Keep missing and manually reviewed holes eligible for machine evidence.
            decisions = self.effective()
            return {h for h in CATALOG[side] if decisions.get(h, {}).get('state') != 'installed'}

    def record(self, token, stream, frame, stamp, side, rows, details=None, sampled=None):
        """Use distinct, close native exposures and keep the exact crop that decided the result."""
        with self.lock:
            try:
                with self.db:
                    revision = self.state['revision'] if self.state else None
                    accepted = self._record_frame(token, stream, frame, stamp, side, rows, details, sampled)
                if accepted and self.binary_pilot and details is not None:
                    if self.state['revision'] != revision:
                        committed = time.monotonic()
                        if self.timing_owner != token:
                            self.timing_owner, self.stable_commits = token, {}
                        for h, row in self.machine.items():
                            if (row['stream'] == stream and row['frame'] == frame and h in details
                                    and row['state'] in ('installed', 'missing')):
                                self.stable_commits[h] = dict(at=committed, seq=str(frame), state=row['state'],
                                                              photo=row['photo'], revision=self.state['revision'])
                    self._observe_progress(token, frame, stamp, side, details, sampled)
                return accepted
            except (sqlite3.Error, KeyError, TypeError, ValueError, cv2.error):
                self.votes.clear()
                self.positions.clear()
                self.last_classified.clear()
                self._load()
                raise

    def _observe_progress(self, token, frame, stamp, side, details, sampled):
        current = self.effective()
        installed = frozenset(h for h in CATALOG[side] if h in self.manual or current.get(h, {}).get('state') == 'installed')
        issues = {}
        for h in CATALOG[side]:
            if h in installed or (sampled is not None and h not in sampled):
                continue
            row = details.get(h)
            if row is None:
                if sampled is None:
                    issues[h] = 'locate'
            elif row.get('review'):
                reason = row.get('reason', '')
                issues[h] = 'locate' if reason in ('孔位未可靠定位', '孔口出画或原图像素不足') else reason or 'angle'
        self.face_progress.observe(token, frame, stamp, installed, issues, self.owner_since, sampled)

    def _record_frame(self, token, stream, frame, stamp, side, rows, details, sampled=None):
        # The native exposure was bound at capture time. While a full V8 pass runs,
        # newer frames normally move last_seen forward without changing ownership.
        if (self.recording_paused.is_set() or not token or token != (self.owner,self.epoch) or side != self.side or stream != self.stream
                or stamp < self.owner_since or self.phase not in ('inspecting','passed')
                or time.monotonic() - self.last_seen > .85):
            return False
        pid, _ = token
        changed = False
        if self.binary_pilot:
            # A missed/cropped-out hole consumes one exposure in its five-frame
            # window. Keep its last stable decision and do not invent a photograph.
            visible = {row[0] for row in rows}
            for hole in self.votes.keys() - visible:
                if sampled is not None and hole not in sampled:
                    continue
                if hole.startswith(side) and frame > self.last_classified.get(hole, -1):
                    self.last_classified[hole] = frame
                    self.votes[hole].append((stamp, 'unclear', None, sampled is None))
        for hole, model, vote, patch in rows:
            if ((sampled is not None and hole not in sampled) or not hole.startswith(side) or self.versions.get(hole) != model
                    or vote not in ('unclear','installed','missing') or patch is None):
                continue
            previous = self.machine.get(hole, {})
            old = previous.get('state') if previous.get('model') == model else None
            if old == 'installed' or (previous.get('stream') == stream and frame <= previous['frame']):
                continue
            if frame <= self.last_classified.get(hole, -1):
                continue
            self.last_classified[hole] = frame
            history = self.votes.setdefault(hole, deque(maxlen=5))
            while history and stamp-history[0][0] > 5:
                history.popleft()
            raw = details.get(hole, {}) if details else {}
            if 'x' in raw and 'y' in raw:
                xy = (float(raw['x']), float(raw['y']))
                if not all(math.isfinite(v) for v in xy):
                    history.clear()
                    continue
                anchor = self.positions.get(hole)
                if anchor is None or stamp-anchor[0] > 5:
                    self.positions[hole] = (stamp,xy)
                elif math.dist(anchor[1], xy) > 4.5:
                    self.positions[hole] = (stamp,xy)
                    history.clear()
                    continue
                else:
                    self.positions[hole] = (stamp,anchor[1])
            quality = raw.get('reason') or '孔口判定不稳定，请调整角度'
            history.append((stamp,vote,quality,sampled is None))
            opposite = 'missing' if vote == 'installed' else 'installed'
            samples = [v for _,v,_,_ in history]
            # Fast exposures may complete a window only alongside a matching full localization.
            if (vote in ('installed','missing') and samples.count(vote) >= 4 and opposite not in samples
                    and any(full and v==vote for _,v,_,full in history)):
                state = vote
            elif old in (None, 'unclear'):
                state = 'unclear'
            else:
                continue
            reason = ''
            if state == 'unclear':
                collecting = '正在收集更多清晰原帧'
                reason = quality if len(history) >= 4 else collecting
                if (old == 'unclear' and previous.get('reason') not in (None,'',collecting)
                        and (reason == collecting or history[-2][2] != reason)):
                    continue
                if state == old and previous.get('reason') == reason:
                    continue
            elif state == old:
                continue
            ok,png = cv2.imencode('.png',patch)
            if not ok:
                continue
            photo = self.db.execute('INSERT INTO photos(piece,hole,stream,frame,jpeg) VALUES (?,?,?,?,?)',
                                     (pid,hole,stream,frame,png.tobytes())).lastrowid
            self.db.execute('INSERT INTO machine_evidence(piece,hole,model,state,stream,frame,photo,at) '
                            'VALUES (?,?,?,?,?,?,?,?)',(pid,hole,model,state,stream,frame,photo,now()))
            self.machine[hole] = dict(model=model,state=state,stream=stream,frame=frame,photo=photo)
            if self.binary_pilot:
                elapsed = None
                if state in ('installed','missing'):
                    first = next(t for t,v,_,_ in history if v == state)
                    elapsed = max(0,round((time.monotonic()-first)*1000))
                self.db.execute('INSERT INTO binary_pilot_evidence(photo,confidence,reason,decision_ms) '
                                'VALUES (?,?,?,?)', (photo,raw['confidence'],reason,elapsed))
                self.machine[hole].update(confidence=raw['confidence'],reason=reason,decision_ms=elapsed)
            elif state == 'unclear':
                self.db.execute('INSERT INTO evidence_attention VALUES (?,?)',(photo,reason))
                self.machine[hole]['reason']=reason
            changed = True
        if changed:
            self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?',(pid,))
            self.state = self._read()
            self._update_inspection_result()
        return True

    def _review_photo(self, hole):
        machine = self.machine.get(hole,{})
        photo = machine.get('photo') if machine.get('model') == self.versions.get(hole) else None
        floor = self.photo_floors.get(hole,0)
        if photo and photo > floor:
            return photo
        captured = self.state['holes'].get(hole,{}).get('photo')
        return captured if captured and captured > floor else None

    def hole_version(self, hole):
        photo = self.manual.get(hole,{}).get('photo') or self._review_photo(hole) or 0
        return f"{photo}/{self.review_versions.get(hole,0)}"

    def _review_scope(self):
        if self.binary_pilot and self.state and self.phase in ('inspecting','passed'):
            return self.state['id'], self.stream, self.side
        return None

    def _current_review(self):
        scope = self._review_scope()
        return self.review if self.review and self.review.scope == scope else None

    def _review_queue(self):
        decisions = self.effective()
        holes = CATALOG.get(self.side, ())
        missing = [h for h in holes if h not in self.manual and decisions.get(h, {}).get('state') == 'missing']
        guide = self.guidance()
        guided = [guide['hole']] if guide else []
        unclear = [h for h in holes if h not in self.manual and decisions.get(h, {}).get('state') == 'unclear'
                   and decisions[h].get('reason') not in ('', '正在收集更多清晰原帧', None)]
        return list(dict.fromkeys(missing + guided + unclear))

    def _review_summary(self):
        task = self._current_review()
        if task is None:
            return None
        installed = task.hole in self.manual or self.effective().get(task.hole, {}).get('state') == 'installed'
        image = task.image
        return dict(id=task.id, hole=task.hole, generation=task.generation, snapshot=image.id if image else None,
                    frame=image.frame if image else None, live=bool(image and time.monotonic()-image.stamp <= .45),
                    installed=installed,
                    next=any(h != task.hole for h in self._review_queue()))

    def review_image(self, token):
        with self.lock:
            task = self._current_review()
            return task.find(token) if task else None

    def _change_review(self, data):
        task = self._current_review()
        if task is None or data.get('task') != task.id or self.phase != 'inspecting' or self.owner is None:
            raise Conflict('此孔状态已更新，请核对后再确认。')
        if data['action'] == 'retake_review':
            image = task.find(data.get('snapshot'))
            if image and 0 <= time.monotonic()-image.stamp <= REVIEW_EVIDENCE_SECONDS:
                task.retake(time.monotonic())
        else:
            candidates = [h for h in self._review_queue() if h != task.hole]
            if candidates:
                self.review = Review(task.scope, candidates[0])
        return self.summary()

    def _save_review(self, hole, version, evidence):
        task = self._current_review()
        frame = task.find(evidence.get('snapshot')) if task else None
        if (self.owner is None or not frame or task.hole != hole or evidence.get('task') != task.id
                or version != 'review/'+frame.id or not 0 <= time.monotonic()-self.last_seen <= .65
                or not 0 <= time.monotonic()-frame.stamp <= REVIEW_EVIDENCE_SECONDS):
            raise Conflict('同帧图像已失效，请对准此孔重试。')
        return self.db.execute('INSERT INTO photos(piece,hole,stream,frame,jpeg) VALUES (?,?,?,?,?)',
                               (self.owner,hole,self.stream,frame.frame,frame.crop)).lastrowid

    def cache_preview(self, meta, jpeg, stamp, origins):
        with self.lock:
            stream, side = meta['stream'], meta['side']
            token = self.token(stream,stamp)
            if not token or side != self.side or self.phase not in ('inspecting','passed') or meta['keyframe'] is None or meta.get('preview_only'):
                return
            frame = int(meta['seq'])
            points = {}
            for point in meta['points']:
                origin = int(point.get('origin_seq',meta['keyframe']))
                at = origins.get(origin)
                if at is not None and at >= self.owner_since and origin <= frame and 0 <= stamp-at <= .45:
                    points[point['id']] = (point['x']+.5, point['y']+.5)
            if points:
                while self.preview_frames and stamp-self.preview_frames[0][3] > PREVIEW_EVIDENCE_SECONDS:
                    self.preview_frames.popleft()
                self.preview_frames.append((frame,stream,token,stamp,meta['width'],meta['height'],points,jpeg))
                if self.binary_pilot:
                    task = self._current_review()
                    if task is None and self.phase == 'inspecting':
                        queue = self._review_queue()
                        if queue:
                            task = self.review = Review(self._review_scope(), queue[0])
                    if task and task.hole in points:
                        task.observe(frame, stamp, jpeg, points[task.hole], meta['width'], meta['height'])


    def _save_preview(self, piece, hole, evidence):
        crop, frame = evidence.get('crop'), evidence.get('frame')
        if (not isinstance(crop,list) or len(crop)!=4 or type(frame) is not int
                or any(type(n) not in (float,int) or not math.isfinite(n) for n in crop)):
            raise Conflict('同帧图像已失效，请对准此孔重试。')
        x,y,width,height = crop
        if (width,height) not in ((48,32),(32,32/1.5),(24,16)):
            raise Conflict('同帧图像已失效，请对准此孔重试。')
        for seq,stream,token,stamp,mw,mh,points,jpeg in reversed(self.preview_frames):
            if frame != seq or stream != evidence.get('stream'):
                continue
            center = points.get(hole)
            if (token != (self.owner,self.epoch) or self.owner != piece or stream != self.stream
                    or not hole.startswith(self.side or '-') or not center or stamp < self.owner_since
                    or not 0 <= time.monotonic()-stamp <= PREVIEW_EVIDENCE_SECONDS or math.dist((x+width/2,y+height/2),center)>1.51):
                break
            image = cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                break
            sx,sy = image.shape[1]/mw,image.shape[0]/mh
            w,h = max(1,round(width*sx)),max(1,round(height*sy))
            # Canvas drawImage uses pixel edges. Sample the same rectangle at native resolution.
            dx,dy = width*sx/w, height*sy/h
            transform = np.float32([[dx,0,x*sx+(dx-1)/2],[0,dy,y*sy+(dy-1)/2]])
            tile = cv2.warpAffine(image,transform,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT,borderValue=(36,36,36))
            ok,encoded = cv2.imencode('.png',tile)
            if ok:
                return self.db.execute('INSERT INTO photos(piece,hole,stream,frame,jpeg) VALUES (?,?,?,?,?)',
                                       (piece,hole,stream,seq,encoded.tobytes())).lastrowid
            break
        raise Conflict('同帧图像已失效，请对准此孔重试。')

    def change(self, data):
        action = data.get('action')
        if action not in ('confirm_same_piece','recheck_hole','confirm_installed','confirm_changeover','trial_reset','next_review','retake_review') or type(data.get('piece')) is not int:
            raise Conflict('无效的工件操作。')
        if data.get('mode', 'formal') != ('binary_pilot' if self.binary_pilot else 'formal'):
            raise Conflict('工位模式已切换，请刷新后核对当前工件。')
        candidate = data.get('evidence')
        if action == 'confirm_installed' and isinstance(candidate,dict) and candidate.get('kind') == 'review_snapshot':
            # Reacquiring the same already-reviewed arm can take another frame.
            # Wait outside SQLite and revalidate the exact snapshot on commit.
            with self.review_ready:
                task = self._current_review()
                if self.owner is None and task and task.id == candidate.get('task'):
                    self.review_ready.wait_for(lambda: self.owner is not None or self._current_review() is not task,
                                               timeout=.30)
        with self._transaction():
            old = data['piece']
            revision = data.get('revision')
            per_hole = action in ('confirm_installed','recheck_hole')
            hole = data.get('hole') if per_hole else ''
            if type(revision) is not int or not isinstance(hole,str) or (per_hole and hole not in ALL):
                raise Conflict('请核对当前工件和孔号。')
            if self.recording_paused.is_set():
                raise Conflict('记录暂停，请稍后重试。')
            version = data.get('hole_version')
            evidence = data.get('evidence') if action == 'confirm_installed' else {}
            if action in ('next_review','retake_review'):
                self._active(old)
                return self._change_review(data)
            review_evidence = action == 'confirm_installed' and isinstance(evidence,dict) and evidence.get('kind') == 'review_snapshot'
            key = (old,action,hole,revision)
            if per_hole:
                if not isinstance(version,str) or not isinstance(evidence,dict):
                    raise Conflict('请刷新页面后核对孔位。')
                signature = json.dumps(evidence,sort_keys=True,separators=(',',':'))
                receipt = self.db.execute('SELECT evidence FROM hole_action_receipts WHERE piece=? AND action=? AND hole=? AND version=?',
                                          (old,action,hole,version)).fetchone()
                if receipt:
                    if receipt[0] != signature:
                        raise Conflict('此孔状态已更新，请核对后再确认。')
                    return self.summary()
            elif self.db.execute('SELECT 1 FROM inspection_actions WHERE piece=? AND action=? AND hole=? AND revision=?',key).fetchone():
                return self.summary()
            row = self.db.execute('SELECT successor,finished_by FROM cycles WHERE piece=?',(old,)).fetchone()
            if action == 'confirm_changeover' and row and row[0] is not None and row[1] in ('operator','camera_reentry'):
                return self.summary()
            if action == 'trial_reset' and row and row[0] is not None and row[1] == 'trial_reset':
                return self.summary()
            self._active(old)
            if per_hole:
                if not review_evidence and version != self.hole_version(hole):
                    raise Conflict('此孔状态已更新，请核对后再确认。')
                key = (old,action,hole,self.state['revision'])
            elif action != 'trial_reset' and revision != self.state['revision']:
                raise Conflict('工件记录已更新，请核对后重试。')
            if action == 'confirm_same_piece':
                if not self.can_resume():
                    raise Conflict('请先让原工件清楚入镜。')
                self.pause_observations()
                self.resume_generation += 1
                self._resume_inspection()
            elif action == 'confirm_installed':
                decision = self.effective().get(hole,{})
                if self.phase != 'inspecting' or hole in self.manual or decision.get('state') == 'installed':
                    raise Conflict('此孔状态已更新，请核对后再确认。')
                if review_evidence:
                    photo = self._save_review(hole,version,evidence)
                elif evidence.get('kind') == 'frame':
                    photo = self._save_preview(old,hole,evidence)
                elif evidence.get('kind') == 'photo':
                    photo = self._review_photo(hole)
                    if type(evidence.get('photo')) is not int or not photo or photo != evidence['photo']:
                        raise Conflict('此孔状态已更新，请核对后再确认。')
                else:
                    raise Conflict('请刷新页面后核对孔位。')
                self.db.execute("INSERT INTO reviews(piece,hole,photo,verdict,operator,at) "
                                "VALUES (?,?,?,'operator_installed','station',?)", (old,hole,photo,now()))
                self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?',(old,))
                self._load()
                self._update_inspection_result()
            elif action == 'recheck_hole':
                manual = self.manual.get(hole)
                if self.phase not in ('inspecting','passed') or (not manual and self.effective().get(hole,{}).get('state') != 'installed'):
                    raise Conflict('此孔当前没有可重开的已装结论。')
                source = manual or self.effective()[hole]
                self.db.execute("INSERT INTO reviews(piece,hole,photo,verdict,operator,at) "
                                "VALUES (?,?,?,'operator_recheck','station',?)", (old,hole,source['photo'],now()))
                self.db.execute('INSERT OR REPLACE INTO recheck_photos SELECT ?,?,COALESCE(MAX(id),0) FROM photos',
                                (old,hole))
                self.db.execute('UPDATE holes SET photo=NULL,verdict=NULL,operator=NULL,revision=revision+1 WHERE piece=? AND hole=?',(old,hole))
                cutoff, = self.db.execute('SELECT COALESCE(MAX(id),0) FROM machine_evidence WHERE piece=? AND hole=?',(old,hole)).fetchone()
                self.db.execute('INSERT OR REPLACE INTO review_boundaries VALUES (?,?,?,?)',
                                (old,hole,cutoff,'已请求重新检查，请对齐此孔'))
                self.review = None
                self.epoch += 1
                self.preview_frames.clear()
                self.owner_since = max(self.last_seen,time.monotonic())
                self.votes.pop(hole,None)
                self.positions.pop(hole,None)
                self.db.execute('UPDATE pieces SET revision=revision+1 WHERE id=?',(old,))
                self._phase('inspecting')
                self._load()
            elif action == 'trial_reset':
                self._next('trial_reset')
            else:
                if self.phase != 'handoff_hold' or time.monotonic()-self.last_seen > 1.5:
                    raise Conflict('请核对当前工件和相机画面。')
                self._next('operator')
            if per_hole:
                self.db.execute('INSERT INTO hole_action_receipts VALUES (?,?,?,?,?)',(old,action,hole,version,signature))
            self.db.execute('INSERT INTO inspection_actions VALUES (?,?,?,?,?)',(*key,now()))
            return self.summary()

    def guidance(self):
        if not self.binary_pilot or self.phase != 'inspecting' or self.recording_paused.is_set():
            return None
        owner = (self.owner, self.epoch)
        issues = self.face_progress.stalled(owner, time.monotonic())
        for hole in CATALOG.get(self.side, ()):
            if hole not in issues:
                continue
            reason = issues[hole]
            if hole in self.manual or self.machine.get(hole, {}).get('state') in ('installed', 'missing'):
                continue
            return dict(hole=hole, reason=reason, seq=str(self.face_progress.issue_frames[hole]),
                        piece=self.owner, side=self.side, stream=self.stream, active_from=self.owner_since)
        return None

    def can_resume(self):
        return (self.phase in ('identity_hold','return_required') and not self.serial
                and time.monotonic()-self.last_seen < 1.5)

    def summary(self):
        with self.lock:
            effective = self.effective()
            return dict(catalog=CATALOG, jaws=JAWS, piece=self.state if self.phase != 'waiting' else None, machine=effective,
                        manual=self.manual, review_versions=self.review_versions, photo_floors=self.photo_floors,
                        hole_versions={h:self.hole_version(h) for h in ALL} if self.state else {},
                        workflow=dict(phase=self.phase, mode='binary_pilot' if self.binary_pilot else 'formal',
                                      approved=[] if self.binary_pilot else sorted(self.versions),
                                      classifier_ready=bool(self.versions), recording_paused=self.recording_paused.is_set(),
                                      released=self.released and not self.binary_pilot,
                                      calibrated=self.calibrated, can_resume=self.can_resume(),
                                      guidance=self.guidance(), review=self._review_summary(), face=self._confirmed_face(),
                                      auto_handoff=bool(self.trial_handoff()),
                                      stream=self.stream, active_side=self.side if self.owner else None,
                                      active_from=self.owner_since if self.owner else None,
                                      return_in_view=self.phase == 'return_required' and
                                      0 <= time.monotonic()-self.last_seen < 1.5, serial_known=bool(self.serial)))


class ContinuousCollector(Collector):
    def __init__(self, store, reference, on_trial_entry=None, *, stationary_bridge=False):
        super().__init__(store)
        self.observer = StationObserver(store, reference, stationary_bridge=stationary_bridge)
        self.on_trial_entry = on_trial_entry

    def run(self, stream):
        try:
            super().run(stream,on_tick=self._tick,on_storage_error=self._storage_error)
        finally:
            if not stream.stop.is_set():
                self.progress.recording_paused.set()
                self.progress.pause_observations()

    def _storage_error(self, exc):
        if not self.progress.recording_paused.is_set():
            print('inspection recording paused:',exc,flush=True)
        self.progress.recording_paused.set()
        self.progress.pause_observations()

    def _tick(self, stamp):
        if self.progress.recording_paused.is_set():
            self.progress.identity_lost(self.observer.frame, camera_gap=True)
            self.observer.lost = self.observer.concealed = True
            self.observer.entry_pose = None
            self.progress.recording_paused.clear()
        self.observer.check_gap(stamp)

    def observe(self, meta, jpeg, stamp, origin_times, generation):
        if self.observer.observe(meta, jpeg, stamp, origin_times) and self.on_trial_entry:
            self.on_trial_entry(meta, jpeg, stamp, origin_times, generation)
        self.progress.cache_preview(meta, jpeg, stamp, origin_times)
        if not meta.get('preview_only'):
            super().observe(meta, jpeg, stamp, origin_times, generation)
