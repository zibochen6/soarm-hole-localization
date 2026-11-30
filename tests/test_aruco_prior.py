import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

import aruco_prior
import right_inspection as base
import right27_inspection as right27
import right27_admin as admin

MARKER_SPOTS = ((160, 2000), (560, 2000), (960, 1960))
MARKER_SIDE = 120


def marker_scene(reference):
    scene = reference.copy()
    dictionary = cv2.aruco.getPredefinedDictionary(aruco_prior.MARKER_DICT)
    for spot, mid in zip(MARKER_SPOTS, aruco_prior.MARKER_IDS):
        tile = cv2.aruco.generateImageMarker(dictionary, mid, MARKER_SIDE)
        x, y = spot
        scene[y:y + MARKER_SIDE, x:x + MARKER_SIDE] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    return scene


def warp(frame, dx, dy, angle=0, scale=1):
    height, width = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[:, 2] += (dx, dy)
    return cv2.warpAffine(frame, matrix, (width, height)), matrix


class ArucoPriorRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        cls.data = base.DEFAULT_DATA
        profile = right27.load_profile(cls.data)
        cls.reference = base.upright(base.read_image(cls.data / profile['reference']))
        cls.scene = marker_scene(cls.reference)
        gray = cv2.cvtColor(cls.scene, cv2.COLOR_BGR2GRAY)
        cls.calibration = aruco_prior.calibrate(gray, profile['reference'])['markers']
        cls.calibration = {int(k): np.asarray(v) for k, v in cls.calibration.items()}

    def engine(self, root=None, **kw):
        return right27.RightWallInspector(root or self.data, **kw)

    def test_large_offset_single_frame_with_prior(self):
        engine = self.engine()
        engine.markers = self.calibration
        shifted, matrix = warp(self.scene, 340, 0)
        _, rows = engine.inspect(shifted)
        located = [n for n, r in rows.items() if r.center is not None]
        self.assertGreaterEqual(len(located), 18, located)
        centers = self.engine().holes
        for n in located:
            self.assertLessEqual(np.linalg.norm(rows[n].center - matrix @ [*centers[n]['center'], 1]), 6, n)

    def center_of(self, number):
        engine = self.engine()
        return engine.holes[number]['center']

    def test_out_of_pose_gate_blocks_verdicts(self):
        engine = self.engine()
        engine.markers = self.calibration
        tilted, _ = warp(self.scene, 0, 0, angle=8)
        _, rows = engine.inspect(tilted)
        self.assertTrue(engine.pose_reason)
        self.assertTrue(all(r.status == 'review' for r in rows.values()))

    def test_missing_markers_falls_back_without_gate(self):
        engine = self.engine()
        engine.markers = self.calibration
        covered = self.scene.copy()
        for x, y in MARKER_SPOTS:
            covered[y:y + MARKER_SIDE, x:x + MARKER_SIDE] = 0
        for _ in range(2 * len(engine.groups)):
            _, rows = engine.inspect(covered)
        self.assertFalse(engine.pose_reason)
        self.assertTrue(all(r.center is not None for r in rows.values()))

    def test_similarity_rejects_bad_geometry(self):
        source = np.concatenate([self.calibration[i] for i in sorted(self.calibration)])
        target = source + np.array([350., -120.])
        fit = aruco_prior.similarity(source, target)
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit['matrix'][:, 2], [350, -120], atol=1)
        self.assertIsNone(aruco_prior.similarity(source, target * 1.2))


class SampleClassifierLive(unittest.TestCase):
    """Synthetic two-class holes through the live 27-hole verdict branch."""

    def setUp(self):
        cv2.setNumThreads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copy(right27.PROFILE, self.root / right27.PROFILE.name)
        profile = right27.load_profile(self.root)
        dst = self.root / profile['reference']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(base.DEFAULT_DATA / profile['reference'], dst)
        self.reference = base.upright(base.read_image(self.root / profile['reference']))
        engine = right27.RightWallInspector(self.root, use_samples=False)
        self.number = 'R13'
        rows = self.settle(engine, self.reference)
        self.assertIsNotNone(rows[self.number].center)
        self.center = tuple(round(v) for v in rows[self.number].center)
        self.diameter = rows[self.number].diameter
        self.installed = self.paint((60, 60, 60), slot=True)
        self.missing = self.paint((150, 150, 150), slot=False)

    def paint(self, fill, slot):
        frame = self.reference.copy()
        radius = int(round(self.diameter / 2)) - 2
        cv2.circle(frame, self.center, radius, fill, -1)
        if slot:
            x, y = self.center
            cv2.line(frame, (x - radius + 3, y), (x + radius - 3, y), (20, 20, 20), 2)
            cv2.line(frame, (x, y - radius + 3), (x, y + radius - 3), (20, 20, 20), 2)
        return frame

    def settle(self, engine, frame):
        for _ in range(2 * len(engine.groups)):
            _, rows = engine.inspect(frame)
        return rows

    def record(self, engine, frame, state, index):
        rows = self.settle(engine, frame)
        row = rows[self.number]
        self.assertIsNotNone(row.center)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        features, reason = base.describe(gray, row.center, row.diameter)
        self.assertIsNotNone(features, reason)
        group = next(g for g in engine.config['groups']
                     if any(h['id'] == self.number for h in g['holes']))
        hole = engine.holes[self.number]
        inputs = [engine.config['reference'], group['anchors'],
                  group.get('search', right27.WIDE_SEARCH), hole['center'], hole['diameter']]
        key = base.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
        base.write_json(self.root / 'samples' / f'{state}-{index}.json',
                        {'run': f'{state}-{index}',
                         'holes': {self.number: {'key': key, 'state': state,
                                                'features': features.tolist()}}})

    def test_live_verdicts_follow_samples(self):
        admin.set_state(self.root, self.number, 'required')
        sampler = right27.RightWallInspector(self.root, use_samples=False)
        for i in range(5):
            self.record(sampler, self.installed, 'installed', i)
            self.record(sampler, self.missing, 'missing', i)
        engine = right27.RightWallInspector(self.root)
        for frame, expected in ((self.installed, 'installed'), (self.missing, 'missing')):
            engine.reset()
            rows = self.settle(engine, frame)
            self.assertEqual(rows[self.number].status, expected)
        engine.reset()
        stranger = self.paint((95, 95, 95), slot=True)
        rows = self.settle(engine, stranger)
        self.assertEqual(rows[self.number].status, 'review')

    def test_admin_sample_store_feeds_classifier(self):
        from unittest.mock import patch
        admin.set_state(self.root, self.number, 'required')
        engine = right27.RightWallInspector(self.root, use_samples=False)
        self.settle(engine, self.installed)
        with patch.object(base, 'capture_burst', return_value=([self.installed] * 3, '')):
            updates, skipped = admin.sample(self.root, None, {self.number: 'installed'}, engine=engine)
        self.assertIn(self.number, updates)
        self.assertFalse(skipped)
        engine = right27.RightWallInspector(self.root)
        self.assertEqual(engine.sample_counts(self.number)['installed'], 1)


if __name__ == '__main__':
    unittest.main()