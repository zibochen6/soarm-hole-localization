"""Loopback-only SOARM developer UI."""
import argparse
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field, replace
from errno import EADDRINUSE
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import re
import signal
import socket
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4

import poe_preview as camera_io
import cv2
import numpy as np

import inspection_debug_views as views
import inspection_references as refs
from inspection_debug_video import HEADER, INSPECTION_HEADER, PREVIEW_FPS, HoleOverlay, LivePreview, encode_preview
from face_orientation import RecipeOrientation
import installed_reference
from live_inspection import confirm_state
import right_inspection as base
import right27_inspection as core
from part_localization import LivePartSearch
from inspection_shadow import ShadowWorker
import screw_benchmark
import screw_classification as classification
import screw_validation
from workpiece_scan import ScanRecipe, WorkpieceStore


WEB = Path(__file__).with_name('inspection_debug_ui')
BIND_ADDRESS = '127.0.0.1'
OPERATOR_PORT = 18768
ASSETS = {'/debug.css': ('debug.css', 'text/css; charset=utf-8'),
          '/debug.js': ('debug.js', 'text/javascript; charset=utf-8'),
          '/references.js': ('references.js', 'text/javascript; charset=utf-8'),
          '/video.js': ('video.js', 'text/javascript; charset=utf-8')}
PIPELINE_STAGES = ('input', 'anchors', 'fit', 'rim', 'result')
STAGES = frozenset(('summary', *PIPELINE_STAGES))
PIPELINE_RETENTION_SECONDS = 8
PIPELINE_HISTORY = 2
SCAN_CAPTURE_AGE = .8
SCAN_EVIDENCE_AGE = 30
APP_MARKER = b'<meta name="soarm-app" content="inspection">'
DEBUG_TITLE = 'SOARM 孔位调试台'
INSPECTION_TITLE = 'SOARM 螺丝检测'
PARAMS = {
    'anchor_floor': ('锚点相关分下限', .35, .95, .01),
    'ransac_px': ('RANSAC 重投影阈值 · px', 1, 12, .25),
    'rim_delta': ('孔缘亮度差门槛', 1, 40, 1),
    'rim_coverage': ('普通孔覆盖率下限', .20, .95, .01),
    'rim_score': ('普通孔最低孔缘分', 5, 65, 1),
}


@dataclass(frozen=True)
class Capture:
    frame: np.ndarray
    seq: int
    received: float
    tracking: tuple


@dataclass(frozen=True)
class Variant:
    settings: core.LocatorSettings
    trace: core.InspectionTrace
    rows: dict
    located: int
    elapsed_ms: float
    screw_method: str
    group_holes: tuple
    approved: frozenset = frozenset()
    trial: dict | None = None
    classification: dict = field(default_factory=dict)
    diagnostic: dict | None = None


@dataclass(frozen=True)
class Bundle:
    id: int
    revision: int
    capture: Capture
    variants: dict
    forced: bool
    face: str
    profile_version: str
    reference: np.ndarray
    overlay: HoleOverlay | None = None
    rendered: OrderedDict = field(default_factory=OrderedDict)
    render_lock: Lock = field(default_factory=Lock)

    def inspection_image(self, name):
        key = name, 'inspection'
        with self.render_lock:
            if key not in self.rendered:
                result = self.variants[name]
                self.rendered[key] = views.inspection_overlay(
                    base.upright(self.capture.frame), result.rows, result.trace.hole, result.screw_method)
            self.rendered.move_to_end(key)
            return self.rendered[key]

    def stage(self, name, stage, attempt, anchor):
        if stage not in ('anchors', 'fit'):
            attempt = 999
        if stage != 'anchors':
            anchor = 0
        key = name, stage, attempt, anchor
        with self.render_lock:
            if key not in self.rendered:
                view = views.render_stage(self.variants[name], self.capture.frame, self.reference, stage, attempt, anchor)
                self.rendered[key] = view
                if len(self.rendered) > 12:
                    self.rendered.popitem(last=False)
            self.rendered.move_to_end(key)
            return self.rendered[key]


def serialize_rows(rows, method):
    return [{'id': n, 'center': r.center, 'quality': r.quality, 'location': r.location,
             'reason': r.location_reason, 'screw_status': r.status, 'screw_reason': r.reason,
             'configured': r.configured, 'screw_method': method} for n, r in rows.items()]


class FaceContext:
    def __init__(self, root, face, active, previous=None, *, partial_view=False):
        self.face = face
        self.active = active
        self.version = active['version'] if active else None
        models = None
        if face == 'R' and active and 'installed_baseline' in active:
            try:
                models = installed_reference.load(active)
            except (ValueError, TypeError, KeyError, AttributeError):
                models = {}
        self.approved = screw_validation.load(root, active) if face == 'R' and active else {}
        model_root = root if face == 'R' else root / 'faces' / face
        self.classifier = classification.load(model_root, active) if active else None
        self.trial_classifier = classification.load(model_root, active, experimental=True) if active else None
        self.structural_classifier = ((classification.load(model_root / 'structural', active, experimental=True)
                                       or classification.load(model_root / 'structural', active)) if active else None)
        self.trial_models = installed_reference.load_trial(active, previous) if face == 'R' and active else {}
        self.screw_method = ('validated_samples' if self.approved else
                             'installed_reference' if models is not None else 'visual_trial')
        options = dict(use_samples=False, installed_models=models, partial_view=partial_view)
        if self.approved:
            options['validated_models'] = self.approved
        self.live = core.RightWallInspector(root, active['profile'], **options) if active else None
        self.replay = core.RightWallInspector(root, active['profile'], **options) if active else None
        self.groups = {g['name']: [h['id'] for h in g['holes']] for g, _ in self.live.groups} if self.live else {}
        self.hole_group = {n: name for name, holes in self.groups.items() for n in holes}
        self.cold_tracking = self.live.tracking_state() if self.live else None

    def first_hole(self):
        return 'R03' if 'R03' in self.hole_group else next(iter(self.hole_group), None)


@dataclass(frozen=True)
class ScanEvidence:
    piece: int
    hole: str
    profile: str
    event: int | None
    frame: int
    expires: float
    image: bytes


class DebugSession:
    def __init__(self, data, camera, fps, *, auto_trial=False, sampling=False):
        self.sampling = sampling
        self.references = refs.ReferenceStore(data)
        self.context = self.load_context('R')
        self.recipe = ScanRecipe(self.references)
        self.orientation_hint = None
        self.workpieces = WorkpieceStore(data)
        self.scan_evidence = {}
        self.piece_started = monotonic()
        self.scan_storage_error = False
        self.repair_events = set()
        self.camera = camera
        self.interval = 1 / fps
        self.fps = fps
        self.auto_trial = auto_trial
        self.shadow = ShadowWorker(data, self.save_trial_matches) if sampling else None
        self.part_search = LivePartSearch() if sampling else None
        self.sample_lock = Lock()
        self.lock = Lock()
        self.stop = Event()
        self.wake = Event()
        self.hole = self.context.first_hole()
        self.settings = core.DEFAULT_SETTINGS
        self.frozen = None
        self.frozen_jpeg = None
        self.force = False
        self.revision = 0
        self.sequence = 0
        self.current = None
        self.live_history = deque(maxlen=4)
        self.pipeline_history = OrderedDict()
        self.checkpoints = deque(maxlen=16)
        self.online = False
        self.started = False
        self.analyzed = 0
        self.scan = None
        self.trial_clients = 0
        self.preview = LivePreview(camera, self.inspection_packet)
        self.worker = Thread(target=self.loop, daemon=True, name='right27-debug')
        self.worker.start()

    def load_context(self, face):
        record = self.references.read(face)
        return FaceContext(self.references.root, face, self.references.active(face, record), record.get('previous'), partial_view=self.sampling)

    def subscribe_trial(self, change):
        with self.lock:
            self.trial_clients += change
            self.wake.set()

    def info(self):
        defaults = asdict(core.DEFAULT_SETTINGS)
        with self.lock:
            groups = self.context.groups
        faces = {f: dict(label=s['label'], holes=[h['id'] for g in s['groups'] for h in g['holes']])
                 for f, s in refs.FACES.items()}
        return {'groups': groups, 'faces': faces, 'fps': self.fps, 'preview_fps': PREVIEW_FPS,
                'parameters': {key: dict(label=label, min=low, max=high, step=step, default=defaults[key])
                               for key, (label, low, high, step) in PARAMS.items()}}

    def state(self):
        with self.lock:
            current = self.current if self.current and self.current.revision == self.revision else None
            if current and self.frozen is None and monotonic() - current.capture.received >= 1.2:
                current = None
            trial_available = bool(self.context.trial_models or self.context.trial_classifier)
            automatic = sorted(self.context.classifier.thresholds) if self.context.classifier else []
            scan_auto = len(automatic)
            formal_available = bool(self.context.approved or scan_auto)
            return dict(mode='frozen' if self.frozen else 'live', hole=self.hole, forced=self.force,
                        face=self.context.face, profile_version=self.context.version,
                        covered=list(self.context.hole_group), physical_ids=self.recipe.mapping.get(self.context.face, {}),
                        recipe_ready=self.recipe.ready, cumulative_trial=self.sampling and bool(self.context.trial_models), orientation_hint=self.orientation_hint,
                        trial_available=trial_available, scan_auto=scan_auto, scan_auto_holes=automatic,
                        trial_default=self.auto_trial and trial_available and not formal_available,
                        settings=asdict(self.settings), revision=self.revision,
                        available=self.online, started=self.started, partial_view=self.sampling,
                        frozen_seq=self.frozen.seq if self.frozen else None,
                        analyzed=self.analyzed,
                        view=current.id if current else None, workpiece=self.workpiece_state())

    def sample_action(self, data):
        if not self.sample_lock.acquire(blocking=False):
            raise refs.ReferenceConflict('正在采集另一个批次')
        try:
            with self.lock:
                self.require_live()
                if data.get('face', 'R') != self.context.face or self.settings != core.DEFAULT_SETTINGS:
                    raise refs.ReferenceConflict('请展示采样所选检查面并恢复默认参数')
                self.require_scan_camera()
            return screw_benchmark.collect(self.references, self.camera, screw_benchmark.sample_request(data), partial_view=self.sampling)
        finally:
            self.sample_lock.release()

    def workpiece_state(self):
        try:
            record = self.workpieces.current()
        except (OSError, sqlite3.Error):
            return dict(error='无法读取工件记录，请检查设备存储')
        if record:
            record['paused'] = record['profile'] != self.recipe.version or not self.recipe.ready
            if not record['paused'] and record['status'] == 'scanning':
                record['next_group'] = self.recipe.next_group(record['holes'], self.context.face)
            if self.scan_storage_error:
                record['error'] = '无法保存自动扫描结果，请检查设备存储'
        return record

    def require_scan_context(self):
        self.require_live()
        if self.context.face not in self.recipe.mapping or self.settings != core.DEFAULT_SETTINGS:
            raise refs.ReferenceConflict('请展示配方内检查面并使用默认参数')
        if self.context.version != (self.references.active(self.context.face) or {}).get('version'):
            raise refs.ReferenceConflict('参考图已更新，请重新加载检测服务')

    def require_scan_camera(self):
        frame, _, at, connected, _, _ = self.camera.snapshot()
        if not connected or frame is None or monotonic() - at >= 1.2:
            raise refs.ReferenceExpired('相机未连接，请恢复后重试')

    @staticmethod
    def encode_evidence(patch):
        ok, image = cv2.imencode('.png', patch)
        if not ok:
            raise OSError('无法编码孔位证据')
        return image.tobytes()

    def scan_action(self, data):
        action, piece = data.get('action'), data.get('piece')
        if piece is not None and type(piece) is not int:
            raise ValueError('无效工件编号')
        # Reference changes and workpiece mutations must agree on the active profile.
        with self.references.lock, self.lock:
            self.require_scan_context()
            profile = self.recipe.version
            if not self.recipe.ready:
                raise refs.ReferenceConflict('应装清单与当前生效标定不一致，请核对配方')
            if action == 'start':
                record = self.workpieces.start(piece, profile, self.recipe.required)
                self.scan_evidence.clear()
                self.scan_storage_error = False
                self.scan = None
                self.piece_started = monotonic()
                self.repair_events.clear()
                self.invalidate()
                return {'workpiece': record, 'revision': self.revision}

            record = self.workpieces.current()
            if not record or record['id'] != piece or record['profile'] != profile:
                raise refs.ReferenceConflict('工件或右面参考图已切换，请重新开始')
            hole = data.get('hole')
            physical = self.recipe.mapping[self.context.face].get(hole)
            if not physical:
                raise ValueError('未知孔位')
            previous = record['holes'].get(physical, {}).get('event')
            if action == 'recheck':
                if type(data.get('event')) is not int or data['event'] != previous:
                    raise refs.ReferenceConflict(f'{hole} 的结果已更新，请重新查看')
                updated = self.workpieces.record(piece, profile, [(physical, previous, 'pending', 'recheck', None, None)])
                self.hole = hole
                self.scan = (hole, self.revision + 1, monotonic() + 12)
                self.invalidate()
                return {'workpiece': updated, 'revision': self.revision}
            if record['status'] == 'passed':
                raise refs.ReferenceConflict('当前工件已通过，请先发起单孔复检')
            if record['holes'].get(physical, {}).get('status') == 'installed':
                raise refs.ReferenceConflict('此孔已确认，请先发起单孔复检')
            self.require_scan_camera()
            now = monotonic()
            self.scan_evidence = {token: evidence for token, evidence in self.scan_evidence.items()
                                  if evidence.expires > now}
            if action == 'capture':
                current = self.current
                if (not current or current.revision != self.revision or current.profile_version != self.context.version
                        or current.capture.received < self.piece_started
                        or now - current.capture.received > SCAN_CAPTURE_AGE):
                    raise refs.ReferenceExpired('等待最新定位，请让目标孔入画并停稳')
                row = current.variants['live'].rows[hole]
                patch, _, reason = classification.roi(base.upright(current.capture.frame),
                                                       row.appearance_center, row.diameter)
                if patch is None or row.center is None:
                    raise refs.ReferenceExpired('目标孔未可靠定位，请让孔口和周围部件入画并停稳')
                token = uuid4().hex
                evidence = ScanEvidence(piece, hole, profile, previous, current.capture.seq,
                                        now + SCAN_EVIDENCE_AGE, self.encode_evidence(patch))
                if len(self.scan_evidence) >= 32:
                    del self.scan_evidence[next(iter(self.scan_evidence))]
                self.scan_evidence[token] = evidence
                return dict(token=token, hole=hole, frame=evidence.frame, warning=reason)
            if action == 'confirm':
                token, status = data.get('token'), data.get('status')
                if not isinstance(token, str) or status not in ('installed', 'missing'):
                    raise ValueError('请选择已装或空孔')
                evidence = self.scan_evidence.get(token)
                if not evidence or (evidence.piece, evidence.profile, evidence.hole) != (piece, profile, hole):
                    raise refs.ReferenceExpired('孔口画面已过期，请重新查看')
                updated = self.workpieces.record(piece, profile, [
                    (physical, evidence.event, status, 'operator', evidence.frame, evidence.image)])
                del self.scan_evidence[token]
                return {'workpiece': updated}
            raise ValueError('未知工件扫描操作')

    def scan_image(self, token):
        with self.lock:
            evidence = self.scan_evidence.get(token)
            if evidence and evidence.expires > monotonic():
                return evidence.image
        raise refs.ReferenceExpired('孔口画面已过期，请重新查看')

    def trial_targets(self, context):
        if not context.trial_models or not self.recipe.ready:
            return None
        record = self.workpiece_state()
        if not record or record.get('status') != 'scanning' or record['paused']:
            return None
        targets = {}
        for hole, physical in self.recipe.mapping.get(context.face, {}).items():
            decision = record['holes'].get(physical, {})
            if (hole in context.trial_models and physical not in record['trial_matches']
                    and not (context.classifier and hole in context.classifier.thresholds)
                    and decision.get('status', 'pending') == 'pending'):
                targets[hole] = (physical, decision.get('event', 0))
        return (record['id'], record['profile'], targets) if targets else None

    def save_trial_matches(self, context, capture, piece, profile, matches):
        with self.lock:
            if (self.context is not context or self.frozen or self.settings != core.DEFAULT_SETTINGS
                    or not self.online or self.recipe.version != profile or not self.recipe.ready
                    or capture.received < self.piece_started or monotonic() - capture.received > SCAN_CAPTURE_AGE):
                return
            updates = [(physical, previous, capture.seq, dict(evidence, face=context.face,
                        calibration=context.version), image) for physical, previous, evidence, image in matches]
            self.workpieces.save_trials(piece, profile, updates)

    def accumulate_formal(self, capture, variant, context):
        now = monotonic()
        if (not self.recipe.ready or context.face not in self.recipe.mapping or variant.settings != core.DEFAULT_SETTINGS or not variant.classification
                or capture.received < self.piece_started or now - capture.received > SCAN_CAPTURE_AGE):
            return
        try:
            record = self.workpieces.current()
            if not record or record['profile'] != self.recipe.version or record['status'] == 'passed':
                return
            updates = []
            upright = None
            for hole, detail in variant.classification.items():
                status = detail['status']
                physical = self.recipe.mapping[context.face].get(hole)
                if not physical or hole not in variant.approved:
                    continue
                previous = record['holes'].get(physical, {})
                repair_key = (record['id'], physical, previous.get('event'))
                if previous.get('status') == 'missing' and variant.rows[hole].center is None:
                    self.repair_events.add(repair_key)
                if (status not in ('installed', 'missing')
                        or not detail['fresh'] or detail['evidence_at'] != capture.received
                        or now - detail['evidence_at'] > classification.MAX_AGE):
                    continue
                if previous.get('status') in (status, 'conflict'):
                    continue
                after_repair = previous.get('status') == 'missing' and repair_key in self.repair_events
                if previous.get('status') in ('installed', 'missing') and not after_repair:
                    status = 'conflict'
                if upright is None:
                    upright = base.upright(capture.frame)
                row = variant.rows[hole]
                if row.center is None or row.configured != 'required':
                    continue
                patch, quality, reason = classification.roi(upright, row.appearance_center, row.diameter)
                if patch is not None and not reason:
                    metadata = dict(view=context.face, hole=hole, profile=context.version, received=capture.received,
                                    center=row.appearance_center, quality=quality, score=detail.get('score'),
                                    model=detail.get('method'), model_sha256=detail.get('model_sha256'),
                                    rescan_after_missing=after_repair)
                    updates.append((physical, previous.get('event'), status, 'model', capture.seq,
                                    self.encode_evidence(patch), metadata))
            if updates:
                self.workpieces.record(record['id'], self.recipe.version, updates)
                self.scan_storage_error = False
        except refs.ReferenceConflict:
            return
        except (OSError, sqlite3.Error, cv2.error):
            if not self.scan_storage_error:
                logging.exception('Could not save SOARM workpiece decisions')
            self.scan_storage_error = True

    def inspection_packet(self, frame, seq, received):
        with self.lock:
            current = self.current if self.frozen is None else None
            context, revision = self.context, self.revision
        rows = []
        analysis = None
        # No stale coordinates when an analysis has not arrived, is too old, or
        # the camera/profile switched while that analysis was in progress.
        if (current and current.overlay is not None and current.revision == revision
                and current.capture.seq <= seq and 0 <= received - current.capture.received <= .65):
            variant = current.variants['live']
            positions = current.overlay.positions(frame, variant.rows, same_frame=current.capture.seq == seq)
            h, w = current.overlay.gray_shape
            analysis = current.capture.seq
            for number, row in variant.rows.items():
                center = positions.get(number)
                approved = number in variant.approved and variant.settings == core.DEFAULT_SETTINGS
                if variant.settings != core.DEFAULT_SETTINGS:
                    reason = '当前为调试参数，请恢复默认后复扫'
                else:
                    reason = row.reason if approved or row.reason.startswith('场景姿态越界') else '该孔待实物样本验收'
                if center is None:
                    reason = row.location_reason if row.center is None else '孔位正在重新定位，请停稳'
                entry = dict(id=number, physical_id=self.recipe.mapping.get(context.face, {}).get(number), center=[center[0]/w, center[1]/h] if center else None,
                             radius=row.diameter / (2*w), location=row.location if center or row.center is None else 'motion',
                             located=row.center is not None,
                             status=row.status if approved and row.center is not None else 'review',
                             approved=approved, reason=reason, configured=row.configured)
                if variant.trial is not None and number in variant.trial:
                    trial = variant.trial[number]
                    entry['trial'] = trial if received - trial['evidence_at'] <= classification.MAX_AGE else {
                        **trial, 'installed': False, 'status': 'review', 'reason': '分类证据已过期'}
                if number in variant.classification:
                    detail = variant.classification[number]
                    entry['classification'] = detail
                    if received - detail['evidence_at'] > classification.MAX_AGE:
                        entry['status'], entry['reason'] = 'review', '分类证据已过期'
                rows.append(entry)
        return json.dumps(dict(face=context.face, version=context.version, revision=revision,
                               analysis=analysis, rows=rows), ensure_ascii=False, separators=(',', ':')).encode()

    def frozen_image(self, seq):
        with self.lock:
            if self.frozen is None or seq != str(self.frozen.seq):
                return None
            jpeg, frame = self.frozen_jpeg, self.frozen.frame
        return jpeg if jpeg is not None else encode_preview(frame)

    def bundle(self, number, *, retain_pipeline=False):
        with self.lock:
            if self.current is not None and self.current.id == number and self.current.revision == self.revision:
                bundle = self.current
            else:
                bundle = None
            if self.frozen is None and self.online:
                now = monotonic()
                while self.pipeline_history and next(iter(self.pipeline_history.values()))[0] <= now:
                    self.pipeline_history.popitem(last=False)
                if bundle is None:
                    retained = self.pipeline_history.get(number)
                    bundle = retained[1] if retained else next(
                        (b for b in self.live_history if b.id == number and b.revision == self.revision), None)
                if retain_pipeline and bundle is not None:
                    self.pipeline_history[number] = (now + PIPELINE_RETENTION_SECONDS, bundle)
                    self.pipeline_history.move_to_end(number)
                    if len(self.pipeline_history) > PIPELINE_HISTORY:
                        self.pipeline_history.popitem(last=False)
            return bundle

    def invalidate(self):
        self.revision += 1
        self.current = None
        self.pipeline_history.clear()
        self.wake.set()

    def change_context(self, context):
        self.context = context
        self.orientation_hint = None
        self.recipe = ScanRecipe(self.references)
        self.repair_events.clear()
        self.scan_evidence.clear()
        self.hole = context.first_hole()
        self.live_history.clear()
        self.checkpoints.clear()
        self.force = False
        self.scan = None
        self.invalidate()

    def require_live(self):
        if self.frozen is not None:
            raise refs.ReferenceConflict('请先恢复直播')

    def choose_face(self, face):
        refs.face_spec(face)
        with self.references.lock:
            with self.lock:
                self.require_live()
                if face == self.context.face:
                    return
            context = self.load_context(face)
            with self.lock:
                self.require_live()
                self.change_context(context)

    def reference_action(self, data):
        action, face = data.get('action'), data.get('face')
        refs.face_spec(face)
        with self.references.lock:
            if action == 'capture':
                with self.lock:
                    self.require_live()
                    _, _, at, connected, _, _ = self.camera.snapshot()
                    seq = data.get('seq')
                    frame = self.preview.find(seq) if type(seq) is int else None
                    if not connected or monotonic() - at >= 1.2 or frame is None:
                        raise refs.ReferenceExpired('直播帧已过期或相机未连接，请重新拍摄')
                self.references.capture(face, data.get('version'), frame)
            elif action == 'edit':
                self.references.edit(face)
            elif action == 'save':
                self.references.save(face, data.get('version'), data.get('marks'))
            elif action == 'activate':
                with self.lock:
                    self.require_live()
                draft = self.references.save(face, data.get('version'), data.get('marks'))
                candidate = self.references.candidate(face, draft)
                context = FaceContext(self.references.root, face, candidate, self.references.active(face), partial_view=self.sampling)
                with self.lock:
                    self.require_live()
                    self.references.publish(face, draft, candidate)
                    self.recipe = ScanRecipe(self.references)
                    self.scan_evidence.clear()
                    if self.context.face == face:
                        self.change_context(context)
            else:
                raise ValueError('未知参考图操作')
            return self.references.describe(face)

    def control(self, data):
        action = data.get('action')
        if action == 'face':
            self.choose_face(data.get('face'))
            return
        with self.lock:
            if action in ('select', 'scan'):
                hole = data.get('hole')
                if not isinstance(hole, str) or hole not in self.context.hole_group:
                    raise ValueError('未知孔位')
                if action == 'scan':
                    self.require_live()
                    self.scan = (hole, self.revision + 1, monotonic() + 12)
                elif hole == self.hole:
                    return
                else:
                    self.scan = None
                self.hole = hole
            elif action == 'tune':
                values = data.get('settings')
                if not isinstance(values, dict) or not values or not values.keys() <= PARAMS.keys():
                    raise ValueError('无效参数')
                for key, value in values.items():
                    _, low, high, _ = PARAMS[key]
                    if type(value) not in (int, float) or not low <= value <= high:
                        raise ValueError(f'{PARAMS[key][0]} 超出范围')
                self.settings = replace(self.settings, **values)
            elif action == 'defaults':
                self.settings = core.DEFAULT_SETTINGS
            elif action == 'freeze':
                if self.frozen is not None or self.context.live is None:
                    raise ValueError('请先打开已标定检查面的直播')
                seq = data.get('seq')
                if type(seq) is int:
                    preview = self.preview.find(seq)
                    if preview is None:
                        raise ValueError('该帧已过期，请在最新画面上冻结')
                    tracking = self.context.cold_tracking
                    for sample, before, after in reversed(self.checkpoints):
                        if sample <= seq:
                            tracking = before if sample == seq else after
                            break
                    self.frozen = Capture(preview.raw, seq, preview.received, tracking)
                    self.frozen_jpeg = preview.jpeg
                elif type(data.get('view')) is int:
                    bundle = next((b for b in self.live_history if b.id == data['view']
                                   and b.revision == self.revision), None)
                    if bundle is None:
                        raise ValueError('该帧已过期，请在最新画面上冻结')
                    self.frozen = bundle.capture
                else:
                    raise ValueError('请先显示一张直播帧')
                self.live_history.clear()
            elif action == 'resume':
                if self.frozen is None:
                    return
                self.frozen = None
                self.frozen_jpeg = None
                self.force = False
            elif action == 'reacquire':
                enabled = data.get('enabled')
                if self.frozen is None or type(enabled) is not bool:
                    raise ValueError('冻结后可切换宽搜')
                self.force = enabled
            else:
                raise ValueError('未知调试操作')
            self.invalidate()

    def analyze(self, context, engine, capture, hole, settings, force=False, priority=False, upright=None):
        group = context.hole_group[hole]
        trace = core.InspectionTrace(group, hole)
        start = monotonic()
        part_seeds = (self.part_search.seeds(engine, upright, capture.received)
                      if self.part_search and upright is not None and engine is context.live else None)
        _, rows = engine.inspect(capture.frame if upright is None else upright, settings=settings, trace=trace,
                                 force_group=group if force else None,
                                 priority_group=group if priority else None, part_seeds=part_seeds)
        elapsed = (monotonic() - start) * 1000
        return Variant(settings, trace, rows, sum(r.center is not None for r in rows.values()),
                       elapsed, context.screw_method, tuple(context.groups[group]), frozenset(context.approved))

    @staticmethod
    def selected_diagnostic(context, result):
        number = result.trace.hole
        row = result.rows[number]
        baseline = context.trial_models.get(number)
        if row.appearance_center is None or baseline is None:
            return None
        ratio, center, gate = installed_reference.match(result.trace.gray, row.appearance_center, row.diameter, baseline)
        _, vote, reason = installed_reference.compare_match(result.trace.gray, row.diameter, ratio, center, gate)
        return dict(score=ratio, vote=vote, status='review', method='reference', reason=reason)

    @staticmethod
    def compare_trial(context, result, at, history, baseline_history):
        trials = {}
        for number, row in result.rows.items():
            center = row.appearance_center if row.configured == 'required' else None
            if center is None:
                history.pop(number, None)
                baseline_history.pop(number, None)
                continue
            ratio, best, quality = installed_reference.match(result.trace.gray, center, row.diameter,
                                                               context.trial_models.get(number))
            baseline, vote, reason = installed_reference.compare_match(result.trace.gray, row.diameter, ratio, best, quality)
            old, _ = confirm_state(baseline_history, number, center, 'installed' if baseline else 'review', '')
            window = history.setdefault(number, classification.VoteWindow())
            invalid = ratio is None or any(key in reason for key in ('过曝', '反光', '阴影', '模糊', '空腔', '出画'))
            status, reason = window.update(at, center, vote, reason, invalid=invalid)
            trials[number] = dict(installed=status == 'installed', status=status, reason=reason,
                                  baseline=old == 'installed', vote=vote, score=ratio, method='reference',
                                  evidence_at=window.evidence_at if status != 'review' else at)
        return trials

    @staticmethod
    def classify_batch(model, upright, result, at, history):
        patches, numbers, details = [], [], {}
        for number in model.thresholds:
            row = result.rows[number]
            patch, quality, reason = classification.roi(upright, row.appearance_center, row.diameter)
            details[number] = dict(score=None, quality=quality, reason=reason)
            if patch is not None and not reason:
                numbers.append(number)
                patches.append(patch)
        for number, score in zip(numbers, model.scores(patches)):
            details[number]['score'] = float(score)
        for number, item in details.items():
            vote = classification.decision(item['score'], model.thresholds[number])
            window = history.setdefault(number, classification.VoteWindow())
            status, reason = window.update(at, result.rows[number].appearance_center, vote,
                                           item['reason'] or ('分类分数接近阈值' if vote == 'review' else '孔口分类通过'),
                                           invalid=item['score'] is None, diameter=result.rows[number].diameter)
            item.update(status=status, fresh=window.fresh, installed=status == 'installed', vote=vote, method=model.kind, model_sha256=model.digest, reason=reason,
                        evidence_at=window.evidence_at if status != 'review' else at)
        return details

    def loop(self):
        last_seq = -1
        last_run = 0.
        was_frozen = False
        previous_context = None
        last_scan = None
        last_piece_started = None
        trial_history, baseline_history = {}, {}
        formal_history = {}
        orientation = recipe_seen = None
        while not self.stop.is_set():
            self.wake.clear()
            frame, seq, at, connected, _, _ = self.camera.snapshot()
            now = monotonic()
            online = bool(connected and frame is not None and now - at < 1.2)
            with self.lock:
                self.online = online
                self.started |= online
                revision, hole, settings, frozen, force = (self.revision, self.hole, self.settings,
                                                           self.frozen, self.force)
                context = self.context
                recipe = self.recipe
                scan = self.scan
                piece_started = self.piece_started
                trial_enabled = bool(self.trial_clients and (context.trial_models or context.trial_classifier)
                                     and settings == core.DEFAULT_SETTINGS)
                done = self.current is not None and self.current.revision == revision
                if not online and frozen is None:
                    self.current = None
                    self.live_history.clear()
                    self.pipeline_history.clear()
                if frozen is None and (was_frozen or not online):
                    self.checkpoints.clear()
            if recipe is not recipe_seen:
                recipe_seen = recipe
                orientation = RecipeOrientation(self.references) if len(recipe.mapping) > 1 else None
            if orientation and (not online or frozen is not None):
                orientation.gate.reset()
            if context is not previous_context:
                previous_context = context
                last_seq, last_run = -1, 0.
                trial_history.clear()
                baseline_history.clear()
                formal_history.clear()
            if not online or frozen is not None or not trial_enabled:
                trial_history.clear()
                baseline_history.clear()
            if piece_started != last_piece_started:
                last_piece_started = piece_started
                formal_history.clear()
            if not online or frozen is not None or settings != core.DEFAULT_SETTINGS:
                formal_history.clear()
            if context.live is None:
                self.wake.wait(.05)
                continue
            if frozen is None and (was_frozen or not online):
                context.live.reset()
                if was_frozen:
                    last_seq, last_run = -1, 0.
            was_frozen = frozen is not None
            capture = frozen
            overlay = None
            try:
                if frozen is not None and not done:
                    context.replay.restore_tracking(frozen.tracking)
                    a = self.analyze(context, context.replay, frozen, hole, core.DEFAULT_SETTINGS, force)
                    context.replay.restore_tracking(frozen.tracking)
                    b = self.analyze(context, context.replay, frozen, hole, settings, force)
                    variants = {'A': replace(a, diagnostic=self.selected_diagnostic(context, a)),
                                'B': replace(b, diagnostic=self.selected_diagnostic(context, b))}
                elif frozen is None and online and seq != last_seq and now - last_run >= self.interval:
                    last_seq, last_run = seq, now
                    face_verified = True
                    if orientation:
                        decision = orientation.identify(frame, seq, at)
                        face_verified = decision.face == context.face
                        with self.lock:
                            if revision != self.revision:
                                continue
                            self.orientation_hint = None if face_verified else decision.reason
                        if (decision.face in recipe.mapping and not face_verified and recipe.ready
                                and settings == core.DEFAULT_SETTINGS):
                            with self.references.lock:
                                selected = self.load_context(decision.face)
                                with self.lock:
                                    if revision == self.revision and self.frozen is None:
                                        self.change_context(selected)
                            continue
                        if not face_verified:
                            formal_history.clear()
                    if scan is not None and scan != last_scan and scan[1] == revision:
                        context.live.history.pop(scan[0], None)
                        trial_history.pop(scan[0], None)
                        baseline_history.pop(scan[0], None)
                        formal_history.pop(scan[0], None)
                        last_scan = scan
                    capture = Capture(frame, seq, at, context.live.tracking_state())
                    priority = scan is not None and scan[0] == hole and now < scan[2] and self.analyzed % 2 == 0
                    upright = base.upright(frame)
                    result = self.analyze(context, context.live, capture, hole, settings, priority=priority, upright=upright)
                    start_classification = monotonic()
                    if face_verified and context.classifier and settings == core.DEFAULT_SETTINGS:
                        details = self.classify_batch(context.classifier, upright, result, at, formal_history)
                        rows = {n: replace(row, status=details[n]['status'], reason=details[n]['reason']) if n in details else row
                                for n, row in result.rows.items()}
                        result = replace(result, rows=rows, classification=details, approved=result.approved | frozenset(details))
                    if trial_enabled:
                        comparison = (self.classify_batch(context.trial_classifier, upright, result, at, trial_history)
                                      if context.trial_classifier else self.compare_trial(context, result, at, trial_history, baseline_history))
                        result = replace(result, trial=comparison)
                    elif hole not in result.classification:
                        result = replace(result, diagnostic=self.selected_diagnostic(context, result))
                    result = replace(result, elapsed_ms=result.elapsed_ms + (monotonic() - start_classification) * 1000)
                    variants = {'live': result}
                    overlay = HoleOverlay(result.trace.gray, result.rows, follow_motion=self.sampling)
                else:
                    self.wake.wait(.025)
                    continue
            except (cv2.error, ValueError):
                context.live.reset()
                trial_history.clear()
                baseline_history.clear()
                formal_history.clear()
                with self.lock:
                    if revision == self.revision:
                        self.current = None
                self.wake.wait(.25)
                continue
            with self.lock:
                if frozen is None:
                    self.analyzed += 1
                    if self.frozen is None and context is self.context:
                        self.checkpoints.append((capture.seq, capture.tracking, context.live.tracking_state()))
                if revision == self.revision:
                    self.sequence += 1
                    self.current = Bundle(self.sequence, revision, capture, variants, force, context.face,
                                          context.version, context.live.reference, overlay)
                    if frozen is None:
                        self.live_history.append(self.current)
                        if self.shadow and settings == core.DEFAULT_SETTINGS:
                            self.shadow.submit(context, capture, result, upright,
                                               self.trial_targets(context) if face_verified else None)
                        self.accumulate_formal(capture, variants['live'], context)

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join()
        if self.part_search:
            self.part_search.close()
        if self.shadow:
            self.shadow.close()
        self.preview.close()
        self.camera.stop()


class Handler(BaseHTTPRequestHandler):
    def valid_host(self):
        return re.fullmatch(r'(localhost|127\.0\.0\.1)(:[0-9]{1,5})?', self.headers.get('Host', ''))

    def log_message(self, fmt, *args):
        pass

    def reply(self, mime, body, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, data, status=HTTPStatus.OK):
        self.reply('application/json; charset=utf-8',
                   json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode(), status)

    def stream(self, preview, inspection=False):
        self.connection.settimeout(.8)
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Cache-Control', 'no-store, no-transform')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            seq = -1
            while (frame := preview.next_frame(seq)) is not None:
                seq = frame.seq
                if inspection:
                    header = INSPECTION_HEADER.pack(seq, len(frame.inspection), len(frame.jpeg))
                    self.wfile.write(header + frame.inspection + frame.jpeg)
                else:
                    self.wfile.write(HEADER.pack(seq, len(frame.jpeg)) + frame.jpeg)
        except (OSError, TimeoutError):
            pass

    def stage_payload(self, bundle, name, stage, attempt, anchor):
        view = dict(bundle.stage(name, stage, attempt, anchor))
        if stage == 'result':
            variant = bundle.variants[name]
            number = variant.trace.hole
            detail = variant.classification.get(number) or (variant.trial or {}).get(number) or variant.diagnostic
            if detail:
                label = {'installed': '已装', 'missing': '空孔', 'review': '无法确定'}
                score = '—' if detail['score'] is None else f"{detail['score']:.2f}"
                view['facts'] = [*view['facts'],
                                 ['样本距离比' if detail['method'] == 'reference' else '单帧已装分数', score],
                                 ['单帧判定', label[detail['vote']]], ['最终状态', label[detail['status']]],
                                 ['判定原因', detail['reason']]]
        view['images'] = [
            dict(title=image['title'], src='/api/image?' + urlencode(
                dict(id=bundle.id, stage=stage, attempt=attempt, anchor=anchor, variant=name, image=index)))
            for index, image in enumerate(view['images'])
        ]
        return view

    def page(self, path):
        html = (WEB / 'index.html').read_text(encoding='utf-8')
        if path == '/':
            html = (html.replace(DEBUG_TITLE, INSPECTION_TITLE)
                    .replace('<span>孔位调试台</span>', '<span>螺丝检测</span>')
                    .replace('data-page="debug"', 'data-page="inspection"')
                    .replace('href="/">检测首页', 'href="/debug/">孔位调试台')
                    .replace('id="steps-title">检测过程', 'id="steps-title">实时检测'))
        self.reply('text/html; charset=utf-8', html.encode())

    def view_or_image(self, path, query, session):
        stage = query.get('stage', ['anchors'])[0]
        pipeline = path == '/api/view' and stage == 'pipeline'
        inspection = stage == 'summary' and query.get('style') == ['inspection']
        try:
            number = int(query['id'][0])
            attempt = int(query.get('attempt', ['999'])[0])
            anchor = int(query.get('anchor', ['0'])[0])
            if (stage not in STAGES and not pipeline) or min(attempt, anchor) < 0:
                raise ValueError
        except (KeyError, ValueError):
            self.json({'error': '无效查看参数'}, HTTPStatus.BAD_REQUEST)
            return
        bundle = session.bundle(number, retain_pipeline=pipeline)
        if bundle is None:
            self.json({'error': '帧已过期'}, HTTPStatus.GONE)
            return
        if path == '/api/image':
            try:
                name = query['variant'][0]
                index = int(query['image'][0])
                if index == -1:
                    image = (bundle.inspection_image(name) if inspection else
                             bundle.stage(name, 'result', 999, 0)['images'][0])
                elif stage != 'summary' and index >= 0:
                    image = bundle.stage(name, stage, attempt, anchor)['images'][index]
                else:
                    raise ValueError
            except (KeyError, ValueError, IndexError):
                self.json({'error': '图层不存在'}, HTTPStatus.NOT_FOUND)
                return
            self.reply(image['mime'], image['body'])
            return
        results = {}
        for name, result in bundle.variants.items():
            if pipeline:
                view = {'stages': {step: self.stage_payload(bundle, name, step, attempt, anchor)
                                   for step in PIPELINE_STAGES}}
            elif stage != 'summary':
                view = self.stage_payload(bundle, name, stage, attempt, anchor)
            else:
                view = {}
            image_query = dict(id=number, stage='summary', variant=name, image=-1)
            if inspection:
                image_query['style'] = 'inspection'
            preview = '/api/image?' + urlencode(image_query)
            results[name] = dict(view, preview=dict(title='实时检测画面' if inspection else '当前帧定位叠加', src=preview),
                                 rows=serialize_rows(result.rows, result.screw_method), settings=asdict(result.settings),
                                 located=result.located, elapsed_ms=result.elapsed_ms,
                                 group=result.trace.group, hole=result.trace.hole)
        self.json(dict(id=number, revision=bundle.revision, seq=bundle.capture.seq,
                       face=bundle.face, profile_version=bundle.profile_version,
                       forced=bundle.forced, stage=stage, variants=results))

    def do_GET(self):
        if not self.valid_host():
            self.json({'error': '请通过本地地址访问'}, HTTPStatus.FORBIDDEN)
            return
        url = urlsplit(self.path)
        session = self.server.session
        if url.path in ('/', '/debug', '/debug/'):
            self.page(url.path)
        elif url.path in ASSETS:
            name, mime = ASSETS[url.path]
            self.reply(mime, (WEB / name).read_bytes())
        elif url.path == '/api/collection-frame' and self.server.server_port == 18769:
            from collection_frame_export import reply_to_collector
            reply_to_collector(self, session, url.query)
        elif url.path == '/api/info':
            self.json(session.info())
        elif url.path == '/api/shadow' and session.shadow:
            with session.lock, session.shadow.condition:
                last = session.shadow.latest or {}
                valid = (session.online and session.frozen is None and session.settings == core.DEFAULT_SETTINGS
                         and last.get('face') == session.context.face and last.get('version') == session.context.version
                         and monotonic() - last.get('received', 0) < 1.2)
                result = last if valid else {'rows': {}, 'reason': '等待当前标定的新帧',
                                             'last_frame': last.get('frame'), 'last_age_ms': last.get('age_ms'),
                                             'last_error': last.get('reason')}
            self.json(result)
        elif url.path == '/api/state':
            self.json(session.state())
        elif url.path == '/api/scan-image':
            try:
                token = parse_qs(url.query).get('token', [''])[0]
                self.reply('image/png', session.scan_image(token))
            except refs.ReferenceExpired as error:
                self.reference_error(error)
        elif url.path in ('/api/references', '/api/reference-image'):
            query = parse_qs(url.query)
            face = query.get('face', [None])[0]
            try:
                if url.path == '/api/references':
                    self.json(session.references.describe(face))
                else:
                    image = session.references.image(face, query.get('version', [None])[0])
                    if query.get('size') == ['thumb']:
                        source = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if source is None:
                            raise OSError('无法读取参考图')
                        small = cv2.resize(source, (126, 224), interpolation=cv2.INTER_AREA)
                        ok, jpeg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if not ok:
                            raise OSError('无法编码参考图缩略图')
                        self.reply('image/jpeg', jpeg.tobytes())
                    else:
                        self.reply('image/png', image)
            except (ValueError, OSError) as error:
                self.reference_error(error)
        elif url.path == '/api/preview':
            self.stream(session.preview)
        elif url.path == '/api/inspection-preview':
            trial = parse_qs(url.query).get('trial') == ['1']
            if trial:
                session.subscribe_trial(1)
            try:
                self.stream(session.preview, inspection=True)
            finally:
                if trial:
                    session.subscribe_trial(-1)
        elif url.path == '/api/preview-info':
            self.json(session.preview.stats())
        elif url.path == '/api/frozen-preview':
            jpeg = session.frozen_image(parse_qs(url.query).get('seq', [''])[0])
            if jpeg is None:
                self.json({'error': '帧已过期'}, HTTPStatus.GONE)
            else:
                self.reply('image/jpeg', jpeg)
        elif url.path in ('/api/view', '/api/image'):
            self.view_or_image(url.path, parse_qs(url.query), session)
        else:
            self.json({'error': '页面不存在'}, HTTPStatus.NOT_FOUND)

    def reference_error(self, error):
        body = {'error': str(error)}
        status = HTTPStatus.BAD_REQUEST
        if isinstance(error, refs.ReferenceExpired):
            status = HTTPStatus.GONE
        elif isinstance(error, refs.ReferenceConflict):
            status = HTTPStatus.CONFLICT
        elif isinstance(error, refs.CalibrationError):
            body['draft'] = error.draft
        elif isinstance(error, OSError):
            body['error'] = '无法读取或保存参考图，请检查设备存储'
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        self.json(body, status)

    def do_POST(self):
        session = self.server.session
        route = self.path
        if (route not in ('/api/control', '/api/references', '/api/scan')
                and not (route == '/api/roi-sample' and session.sampling)):
            self.json({'error': '页面不存在'}, HTTPStatus.NOT_FOUND)
            return
        origin = self.headers.get('Origin')
        if not self.valid_host() or (origin and origin != 'http://' + self.headers['Host']):
            self.json({'error': '请通过同源页面操作'}, HTTPStatus.FORBIDDEN)
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            limit = 65536 if self.path == '/api/references' else 8192
            if not 0 < length <= limit or self.headers.get_content_type() != 'application/json':
                raise ValueError('请求格式无效')
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError('请求格式无效')
            if route == '/api/references':
                self.json(session.reference_action(data))
            elif route == '/api/scan':
                self.json(session.scan_action(data))
            elif route == '/api/roi-sample':
                self.json(session.sample_action(data))
            else:
                session.control(data)
                self.json(session.state())
        except (sqlite3.Error, OSError) as error:
            if self.path == '/api/scan':
                logging.exception('SOARM workpiece request failed')
                self.json({'error': '无法保存或读取工件记录，请检查设备存储'}, HTTPStatus.INTERNAL_SERVER_ERROR)
            else:
                self.reference_error(error)
        except (ValueError, RecursionError) as error:
            self.reference_error(error)
        except cv2.error:
            logging.exception('SOARM ROI capture failed')
            self.json({'error': '无法处理当前相机画面'}, HTTPStatus.INTERNAL_SERVER_ERROR)


def is_debug_service(port):
    connection = HTTPConnection(BIND_ADDRESS, port, timeout=2)
    try:
        connection.request('GET', '/')
        response = connection.getresponse()
        if response.status != HTTPStatus.OK:
            return False
        head = response.read(4096)
        return APP_MARKER in head or f'<title>{DEBUG_TITLE}</title>'.encode() in head
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=base.DEFAULT_DATA)
    parser.add_argument('--port', type=int, default=18767)
    parser.add_argument('--fps', type=float, default=3)
    parser.add_argument('--url')
    args = parser.parse_args()
    if not 0 < args.fps <= 3 or not math.isfinite(args.fps):
        parser.error('--fps 必须在 0 和 3 之间')
    if not 1 <= args.port <= 65535:
        parser.error('--port 必须在 1 和 65535 之间')
    address = f'http://{BIND_ADDRESS}:{args.port}'
    try:
        server = ThreadingHTTPServer((BIND_ADDRESS, args.port), Handler)
    except OSError as error:
        if error.errno != EADDRINUSE:
            raise
        if is_debug_service(args.port):
            if args.url is not None or args.data != base.DEFAULT_DATA or args.fps != 3:
                parser.exit(1, f'孔位调试台已在 {address} 运行。使用其他 --port 启动指定配置。\n')
            print(f'孔位调试台已在运行。打开 {address}')
            return
        parser.exit(1, f'端口 {args.port} 已被占用。请使用 debug-web --port 指定空闲端口。\n')

    with server:
        cv2.setLogLevel(0)
        cv2.setNumThreads(1)
        url = camera_io.resolve_url(args.url)
        interrupted = Event()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: interrupted.set())
        camera = camera_io.Camera(url)
        try:
            server.session = DebugSession(args.data, camera, args.fps, auto_trial=args.port == OPERATOR_PORT,
                                          sampling=args.port == OPERATOR_PORT + 1)
        except BaseException:
            camera.stop()
            raise
        server.timeout = .3
        print(f'SOARM debug · {address} · {args.fps:g} fps', flush=True)
        try:
            while not interrupted.is_set():
                server.handle_request()
        finally:
            server.session.close()


if __name__ == '__main__':
    main()
