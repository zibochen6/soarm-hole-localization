"""Versioned reference photos and v4 calibrations for the Web inspector."""
from copy import deepcopy
import json
from pathlib import Path
from threading import RLock
from uuid import uuid4

import cv2
import numpy as np

import right27_inspection as core
import right_inspection as base


FACES = json.loads(Path(__file__).with_name('inspection_faces.json').read_text())
WIDTH, HEIGHT = base.UPRIGHT_SIZE


class ReferenceConflict(ValueError):
    pass


class ReferenceExpired(ValueError):
    pass


class CalibrationError(ValueError):
    def __init__(self, message, draft):
        super().__init__(message)
        self.draft = draft


def face_spec(face):
    if not isinstance(face, str) or face not in FACES:
        raise ValueError('请选择左面、右面、顶部或底部')
    return FACES[face]


def mark_point(center, margin=0):
    if (not isinstance(center, list) or len(center) != 2
            or any(type(v) is not int for v in center)):
        raise ValueError('标记坐标无效')
    x, y = center
    if not (margin <= x < WIDTH - margin and margin <= y < HEIGHT - margin):
        raise ValueError('标记区域超出照片')
    return center


def clean_marks(face, marks):
    expected = {g['id']: g for g in face_spec(face)['groups']}
    if not isinstance(marks, list) or len(marks) != len(expected):
        raise ValueError('标定孔组无效')
    result = []
    for group in marks:
        if not isinstance(group, dict) or type(group.get('id')) is not str:
            raise ValueError('标定孔组无效')
        gid = group['id']
        spec = expected.pop(gid, None)
        if not spec:
            raise ValueError('标定孔组重复或无效')
        anchors = group.get('anchors')
        holes = group.get('holes')
        if not isinstance(anchors, list) or len(anchors) > 8 or not isinstance(holes, list):
            raise ValueError('每组最多标记八个锚点')
        clean_anchors = []
        for anchor in anchors:
            if not isinstance(anchor, dict):
                raise ValueError('锚点无效')
            radius = anchor.get('radius')
            confirmed = anchor.get('confirmed')
            if type(radius) is not int or not 12 <= radius <= 40 or type(confirmed) is not bool:
                raise ValueError('锚点半径须为 12–40 像素')
            clean_anchors.append(dict(center=mark_point(anchor.get('center'), radius),
                                      radius=radius, confirmed=confirmed))
        allowed = {h['id'] for h in spec['holes']}
        clean_holes = []
        for hole in holes:
            if not isinstance(hole, dict):
                raise ValueError('孔位无效')
            number = hole.get('id')
            if not isinstance(number, str) or number not in allowed:
                raise ValueError('孔号重复或不属于这个孔组')
            allowed.remove(number)
            size, state, confirmed = hole.get('size'), hole.get('state'), hole.get('confirmed')
            if (not isinstance(size, list) or len(size) != 2
                    or any(type(v) is not int or not 12 <= v <= 120 for v in size)):
                raise ValueError(f'{number} 的孔径须为 12–120 像素')
            if state not in ('pending', 'required', 'reserved') or type(confirmed) is not bool:
                raise ValueError(f'{number} 的应装状态无效')
            clean_holes.append(dict(id=number, center=mark_point(hole.get('center'), max(size) // 2),
                                    size=size, state=state, confirmed=confirmed))
        result.append(dict(id=gid, anchors=clean_anchors, holes=clean_holes))
    return sorted(result, key=lambda group: int(group['id']))


def active_profile(face, draft):
    specs = {g['id']: g for g in FACES[face]['groups']}
    groups = []
    issues = []
    for group in draft['marks']:
        holes = [dict(h) for h in group['holes'] if h['confirmed']]
        if not holes:
            continue
        spec = specs[group['id']]
        anchors = [dict(a) for a in group['anchors'] if a['confirmed']]
        points = np.array([a['center'] for a in anchors])
        if (len(points) < 3 or
                np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] < 10):
            issues.append(f"{spec['name']} 的锚点需要至少三个，并分散在不同方向")
            continue
        centers = [tuple(h['center']) for h in holes]
        if len(set(centers)) != len(centers):
            issues.append(f"{spec['name']} 有孔位标在同一位置")
            continue
        for hole in holes:
            hole.pop('confirmed')
            if hole['id'] == 'R01':
                hole['partial_rim'] = True
        for anchor in anchors:
            anchor.pop('confirmed')
        groups.append(dict(id=group['id'], name=spec['name'], anchors=anchors, holes=holes))
    if issues:
        raise ValueError('；'.join(issues))
    if not groups:
        raise ValueError('请先确认至少一个孔和所在组的锚点')
    return dict(schema=1, reference=draft['reference'], groups=groups)


def inspect_reference(engine, frame):
    # The normal live inspector reacquires one untracked part per frame.
    for _ in engine.groups:
        _, rows = engine.inspect(frame)
    return rows


def prefill(root, face, active, frame):
    marks = [dict(id=g['id'], anchors=[], holes=[]) for g in FACES[face]['groups']]
    if not active:
        return marks
    engine = core.RightWallInspector(root, active['profile'])
    rows = inspect_reference(engine, frame)
    group_by_hole = {h['id']: g['id'] for g in FACES[face]['groups'] for h in g['holes']}
    by_id = {g['id']: g for g in marks}
    for group, _ in engine.groups:
        matrix = engine.transforms.get(group['name'])
        if matrix is None:
            continue
        gid = group_by_hole[group['holes'][0]['id']]
        draft = by_id[gid]
        scale = float(np.linalg.norm(matrix[0, :2]))
        anchors = []
        for item in group['anchors']:
            radius = round(item['radius'] * scale)
            center = [round(x) for x in matrix @ [*item['center'], 1]]
            if not 12 <= radius <= 40:
                continue
            try:
                mark_point(center, radius)
            except ValueError:
                continue
            anchors.append(dict(center=center, radius=radius, confirmed=False))
        if len(anchors) < 3:
            continue
        draft['anchors'] = anchors
        for hole in group['holes']:
            result = rows[hole['id']]
            if result.center is None:
                continue
            center = [round(x) for x in result.center]
            size = [round(x * scale) for x in hole['size']]
            if any(not 12 <= axis <= 120 for axis in size):
                continue
            try:
                mark_point(center, max(size) // 2)
            except ValueError:
                continue
            draft['holes'].append(dict(id=hole['id'], center=center, size=size,
                                       state=hole['state'], confirmed=False))
    return marks


class ReferenceStore:
    def __init__(self, root):
        self.root = root
        self.directory = root / 'view-references'
        self.lock = RLock()
        self.builtin = dict(version='builtin-right', profile=core.load_profile(root))

    def read(self, face):
        face_spec(face)
        path = self.directory / f'{face}.json'
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}

    def write(self, face, record):
        before = self.read(face)
        base.write_json(self.directory / f'{face}.json', record)
        owned = self.directory / face / 'references'
        for path in self.photo_paths(before) - self.photo_paths(record):
            photo = self.root / path
            if photo.parent == owned:
                try:
                    photo.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def photo_paths(record):
        profiles = [value['profile']['reference'] for key in ('active', 'previous')
                    if (value := record.get(key))]
        draft = record.get('draft')
        return set([*profiles, draft['reference']] if draft else profiles)

    def active(self, face, record=None):
        record = self.read(face) if record is None else record
        return record.get('active') or (self.builtin if face == 'R' else None)

    def overview(self, face, record):
        active = self.active(face, record)
        draft = record.get('draft')
        groups = face_spec(face)['groups']
        return dict(id=face, label=FACES[face]['label'], groups=groups,
                    total=sum(len(g['holes']) for g in groups),
                    covered=sum(len(g['holes']) for g in active['profile']['groups']) if active else 0,
                    active=active['version'] if active else None,
                    draft=draft['version'] if draft else None)

    def describe(self, face=None):
        with self.lock:
            if face is None:
                return {'faces': [self.overview(f, self.read(f)) for f in FACES]}
            record = self.read(face)
            return dict(face=self.overview(face, record), draft=record.get('draft'))

    def image(self, face, version):
        with self.lock:
            record = self.read(face)
            draft = record.get('draft')
            if draft and version == draft['version']:
                return (self.root / draft['reference']).read_bytes()
            active = self.active(face, record)
            if active and version == active['version']:
                return (self.root / active['profile']['reference']).read_bytes()
            raise ReferenceExpired('参考图版本已更新，请重新打开设置')

    def capture(self, face, version, frame):
        # The caller holds the store lock, independently of the video worker.
        record = self.read(face)
        existing = record.get('draft')
        if version != (existing['version'] if existing else None):
            raise ReferenceConflict('草稿已更新，请重新打开设置')
        marks = prefill(self.root, face, self.active(face, record), frame.raw)
        reference = f'view-references/{face}/' + base.save_reference(self.directory / face, frame.raw)
        draft = dict(version=uuid4().hex, reference=reference, seq=frame.seq, marks=marks)
        self.write(face, dict(record, draft=draft))
        return draft

    def edit(self, face):
        record = self.read(face)
        if record.get('draft'):
            return record['draft']
        active = self.active(face, record)
        if not active:
            raise ValueError('请先拍摄参考图')
        profile = active['profile']
        by_hole = {h['id']: g for g in profile['groups'] for h in g['holes']}
        marks = []
        for group in FACES[face]['groups']:
            found = next((by_hole[h['id']] for h in group['holes'] if h['id'] in by_hole), None)
            marks.append(dict(id=group['id'],
                              anchors=[dict(a, confirmed=True) for a in found['anchors']] if found else [],
                              holes=[dict(id=h['id'], center=h['center'], size=h['size'],
                                          state=h['state'], confirmed=True) for h in found['holes']] if found else []))
        draft = dict(version=uuid4().hex, reference=profile['reference'],
                     seq=active.get('seq'), marks=marks)
        self.write(face, dict(record, draft=draft))
        return draft

    def save(self, face, version, marks):
        record = self.read(face)
        draft = record.get('draft')
        if not draft or draft['version'] != version:
            raise ReferenceConflict('草稿已更新，请重新打开设置')
        updated = dict(draft, version=uuid4().hex, marks=clean_marks(face, marks))
        self.write(face, dict(record, draft=updated))
        return updated

    def candidate(self, face, draft):
        try:
            profile = active_profile(face, draft)
            engine = core.RightWallInspector(self.root, profile)
            frame = base.read_image(self.root / draft['reference'])
            rows = inspect_reference(engine, frame)
            holes = [number for number, result in rows.items() if result.center is None]
            if holes:
                raise ValueError(f"参考图试跑未定位：{'、'.join(holes)}。请修正标记或取消这些孔。")
        except (ValueError, cv2.error) as error:
            raise CalibrationError(str(error), draft) from error
        return dict(version=draft['version'], seq=draft['seq'], profile=profile)

    def publish(self, face, draft, active):
        record = self.read(face)
        if record['draft']['version'] != draft['version']:
            raise ReferenceConflict('草稿已更新，请重新打开设置')
        previous = deepcopy(self.active(face, record))
        unfinished = any(not a['confirmed'] for g in draft['marks'] for a in (*g['anchors'], *g['holes']))
        remaining = dict(draft, version=uuid4().hex) if unfinished else None
        self.write(face, dict(active=active, previous=previous, draft=remaining))
