import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch as mock_patch
import unittest

import cv2
import numpy as np

import inspection_debug_web as web
import right_inspection as base
import screw_benchmark as benchmark
import screw_classification as clf
import screw_validation as validation


def patch(label, seed):
    image = np.full((42, 42, 3), 175, np.uint8)
    cv2.circle(image, (21, 21), 15, (62, 73, 85), -1)
    if label == 'installed':
        cv2.line(image, (13, 21), (29, 21), (220, 220, 220), 4)
        cv2.line(image, (21, 13), (21, 29), (220, 220, 220), 4)
    else:
        cv2.circle(image, (21, 21), 10, (12, 18, 24), -1)
    noise = np.random.default_rng(seed).integers(-4, 5, image.shape, dtype=np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class ScrewClassificationTest(unittest.TestCase):
    def test_holds_single_borderline_and_rejects_opposite_and_occlusion(self):
        policy = clf.VoteWindow()
        center = (50, 60)
        for i, vote in enumerate(('installed', 'installed', 'review', 'installed', 'installed')):
            result, _ = policy.update(i * .33, center, vote)
        self.assertEqual(result, 'installed')
        self.assertEqual(policy.update(1.65, center, 'review')[0], 'installed')
        self.assertEqual(policy.update(1.98, center, 'missing')[0], 'review')
        self.assertEqual(policy.update(2.31, center, 'installed')[0], 'review')
        for i in range(5):
            policy.update(3 + i * .33, center, 'installed')
        self.assertEqual(policy.update(4.65, center, 'review', invalid=True)[0], 'review')
        self.assertEqual(len(policy.votes), 0)

    def test_expiration_and_displacement_never_keep_last_green(self):
        window = clf.VoteWindow()
        for i in range(5):
            window.update(10 + i * .33, (20, 20), 'installed')
        self.assertEqual(window.update(12.03, (20, 20), 'review')[0], 'review')
        for i in range(5):
            window.update(13 + i * .33, (20, 20), 'installed')
        self.assertEqual(window.update(14.65, (25, 20), 'installed')[0], 'review')
        for i in range(5):
            window.update(20 + i * .33, (20, 20), 'installed')
        for i in range(3):
            self.assertEqual(window.update(21.65 + i * .33, (21 + i, 20), 'installed')[0], 'installed')
        self.assertEqual(window.update(22.64, (24, 20), 'installed')[0], 'review')

    def test_hog_model_roundtrip_and_manifest_binding(self):
        rng = ([(patch(label, i), int(label == 'installed')) for label in validation.LABELS for i in range(8)])
        calibration = [(patch(label, i), int(label == 'installed')) for label in validation.LABELS for i in range(8, 12)]
        active = dict(version='one', profile={'groups': [{'holes': [{'id': 'R03', 'state': 'required'}]}]})
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_path = root / 'test.xml'
            calibration_coefficients = benchmark.fit_hog(rng, calibration, model_path)
            manifest = dict(schema=clf.SCHEMA, identity=validation.identity(active), kind='hog', file=model_path.name,
                            sha256=base.sha256(model_path.read_bytes()).hexdigest(), thresholds={'R03': [.35, .65]},
                            calibration=calibration_coefficients, test={})
            candidate = clf.Classifier(root, manifest, active, allow_experimental=True)
            scores = candidate.scores([patch('installed', 42), patch('missing', 43)])
            self.assertEqual([clf.decision(score, (.35, .65)) for score in scores], ['installed', 'missing'])
            self.assertFalse(clf.Classifier(root, manifest, active).thresholds)
            with self.assertRaisesRegex(ValueError, '标定'):
                clf.Classifier(root, manifest, {**active, 'version': 'two'})

    def test_fresh_quorum_cannot_be_reused_after_scale_change_or_duplicate_frame(self):
        window = clf.VoteWindow()
        for i in range(5):
            window.update(i * .33, (20, 20), 'installed', diameter=32)
        self.assertTrue(window.fresh)
        window.update(1.32, (20, 20), 'installed', diameter=32)
        self.assertFalse(window.fresh)
        window.update(1.65, (20, 20), 'review', diameter=32)
        self.assertEqual(window.state, 'installed')
        self.assertFalse(window.fresh)
        window.update(1.98, (20, 20), 'installed', diameter=38)
        self.assertEqual(window.state, 'review')
        self.assertEqual(len(window.votes), 1)
        self.assertFalse(window.fresh)

    def test_only_frozen_model_reads_holdout_and_cannot_reuse_placements(self):
        active = dict(version='one', profile={'groups': [{'holes': [{'id': 'R03', 'state': 'required'}]}]})

        def rows(split, count, blocked=0):
            for label, size in [('installed', count), ('missing', count), ('blocked', blocked)]:
                for i in range(size):
                    crop = patch(label, i)
                    burst = [(j * .33, dict(center=(21, 21), diameter=29, reason='遮挡' if label == 'blocked' else '',
                                            reference='review'), crop) for j in range(5)]
                    yield split, 'R03', label, burst

        def selected_data(folder, identity, *, splits, excluded=(), groups=None, holes=None):
            if splits == ('train', 'validation'):
                self.assertIsNone(groups)
                yield from rows('train', 10)
                yield from rows('validation', 5)
            else:
                self.assertEqual(splits, ('test',))
                self.assertIn('R03', holes)
                if 'test-positions' not in excluded:
                    groups.add('test-positions')
                    yield from rows('test', 20, 5)

        with TemporaryDirectory() as temporary, mock_patch.object(benchmark, 'dataset', side_effect=selected_data):
            folder = Path(temporary)
            report = benchmark.compare(folder, active, ('hog',), 1)
            self.assertTrue(report['validation']['hog']['R03']['installed'])
            frozen = json.loads((folder / 'selection.json').read_text())
            self.assertFalse(frozen['tested'])
            self.assertFalse(frozen['manifest']['test'])
            report = benchmark.test_selection(folder, active)
            self.assertTrue(report['holes']['R03']['qualifies'])
            with self.assertRaisesRegex(ValueError, '每轮'):
                benchmark.test_selection(folder, active)
            benchmark.compare(folder, active, ('hog',), 1)
            with self.assertRaisesRegex(ValueError, '20 组新'):
                benchmark.test_selection(folder, active)

    def test_analysis_status_survives_only_preview_overlay_loss(self):
        from threading import Lock
        row = SimpleNamespace(center=(20, 40), diameter=25, location='located',
                              status='installed', reason='确认', location_reason='', configured='required')
        variant = SimpleNamespace(rows={'R03': row}, approved={'R03'}, settings=web.core.DEFAULT_SETTINGS,
                                  trial={'R03': dict(installed=True, status='installed', evidence_at=10.1)},
                                  classification={})
        overlay = SimpleNamespace(positions=lambda *a, **k: {}, gray_shape=(100, 100))
        session = web.DebugSession.__new__(web.DebugSession)
        session.recipe = SimpleNamespace(mapping={"R": {"R03": "R03"}})
        session.lock = Lock()
        session.revision, session.frozen = 1, None
        session.context = SimpleNamespace(face='R', version='one')
        session.current = SimpleNamespace(revision=1, overlay=overlay, capture=SimpleNamespace(seq=8, received=10.1),
                                          variants={'live': variant})
        packet = json.loads(session.inspection_packet(None, 9, 10.2))
        self.assertEqual(packet['rows'][0]['center'], None)
        self.assertTrue(packet['rows'][0]['located'])
        self.assertTrue(packet['rows'][0]['trial']['installed'])
        self.assertEqual(packet['rows'][0]['status'], 'installed')
        self.assertFalse(json.loads(session.inspection_packet(None, 9, 11))['rows'])
