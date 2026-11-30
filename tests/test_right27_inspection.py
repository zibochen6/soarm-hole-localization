import os
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import installed_reference
import right_inspection as base
import right27_inspection as right27


class RightWallRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        cls.data = base.DEFAULT_DATA
        profile = right27.load_profile(cls.data)
        cls.reference = base.upright(base.read_image(cls.data / profile['reference']))

    def setUp(self):
        self.engine = right27.RightWallInspector(self.data)

    def settle(self, frame):
        for _ in range(2 * len(self.engine.groups)):
            _, rows = self.engine.inspect(frame)
        return rows

    def test_all_numbered_holes_and_mild_pose_changes(self):
        original = self.settle(self.reference)
        self.assertEqual(list(original), [f'R{i:02d}' for i in range(1, 28)])
        self.assertTrue(all(r.center is not None for r in original.values()))
        height, width = self.reference.shape[:2]
        for dx, dy, angle, scale in ((120, -50, 0, 1), (-115, 70, 0, 1),
                                     (65, 24, 2, 1), (-70, -20, -2, 1.04)):
            with self.subTest(pose=(dx, dy, angle, scale)):
                transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
                transform[:, 2] += (dx, dy)
                shifted = cv2.warpAffine(self.reference, transform, (width, height))
                self.engine.reset()
                rows = self.settle(shifted)
                self.assertTrue(all(r.center is not None for r in rows.values()))
                error = [np.linalg.norm(row.center - transform @ [*original[n].center, 1])
                         for n, row in rows.items()]
                self.assertLessEqual(np.quantile(error, .95), 4)
                self.assertLess(max(error), 7)

    def test_large_offset_needs_scene_prior(self):
        original = self.settle(self.reference)
        height, width = self.reference.shape[:2]
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), 0, 1)
        transform[:, 2] += (340, 0)
        shifted = cv2.warpAffine(self.reference, transform, (width, height))
        self.engine.reset()
        rows = self.settle(shifted)
        self.assertLess(sum(r.center is not None for r in rows.values()), 27)
        prior = transform
        self.engine.reset()
        for _ in range(2 * len(self.engine.groups)):
            _, rows = self.engine.inspect(shifted, prior=prior)
        # At +340px the wrist's right anchors and the right-link group leave the
        # frame or lose anchor support; those holes must abstain, the rest lock.
        abstain = {'R08', 'R09', 'R10', 'R18', 'R19', 'R20', 'R21', 'R22', 'R26'}
        for n, row in rows.items():
            if n in abstain:
                self.assertIsNone(row.center, n)
            else:
                self.assertIsNotNone(row.center, n)
        error = [np.linalg.norm(row.center - transform @ [*original[n].center, 1])
                 for n, row in rows.items() if row.center is not None]
        self.assertLessEqual(np.quantile(error, .95), 4)

    def test_occlusion_and_clipping_withdraw_only_unsupported_holes(self):
        original = self.settle(self.reference)
        covered = self.reference.copy()
        covered[810:925, 1053:1184] = 0
        _, rows = self.engine.inspect(covered)
        for n in ('R07', 'R08', 'R09', 'R10'):
            self.assertIsNone(rows[n].center)
        for n in ('R03', 'R13', 'R21', 'R27'):
            self.assertIsNotNone(rows[n].center)
        self.assertTrue(all(r.center is not None for r in self.settle(self.reference).values()))

        clipped = np.zeros_like(self.reference)
        clipped[:, 340:] = self.reference[:, :-340]
        self.engine.reset()
        rows = self.settle(clipped)
        self.assertEqual(rows['R26'].location, 'out_of_frame')
        self.assertIsNone(rows['R26'].center)
        self.assertIsNotNone(rows['R25'].center)
        for n, row in rows.items():
            if row.center is not None:
                np.testing.assert_allclose(row.center, np.add(original[n].center, (340, 0)),
                                           atol=4, err_msg=n)
        _, blank = self.engine.inspect(np.zeros_like(clipped))
        self.assertTrue(all(r.center is None for r in blank.values()))

    def test_confirmed_installed_samples_require_current_clear_localization(self):
        row = self.settle(self.reference)['R03']
        gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        features, reason = base.describe(gray, row.appearance_center, row.diameter, normalize_contrast=True)
        self.assertIsNotNone(features, reason)
        repeated = [features.tolist()] * installed_reference.MIN_OBSERVATIONS
        active = dict(version='test', profile=right27.load_profile(self.data))
        active['installed_baseline'] = dict(
            version='test', profile_sha256=installed_reference.profile_signature(active['profile']),
            feature_geometry=installed_reference.FEATURE_GEOMETRY,
            samples={number: repeated for number in installed_reference.RIGHT_HOLES},
        )
        model = installed_reference.load(active)['R03']
        self.assertTrue(model.matches(features))
        self.assertFalse(model.matches(features + .15))
        dimmed = cv2.convertScaleAbs(gray, alpha=.7, beta=18)
        self.assertEqual(installed_reference.classify(dimmed, row.appearance_center, row.diameter, model)[0],
                         'installed')
        blurred = cv2.GaussianBlur(gray, (0, 0), 3.5)
        self.assertEqual(installed_reference.classify(blurred, row.appearance_center, row.diameter, model)[0],
                         'review')
        stale = dict(active, version='other')
        with self.assertRaisesRegex(ValueError, '标定版本'):
            installed_reference.load(stale)
        with self.assertRaisesRegex(ValueError, '标定版本'):
            installed_reference.load(dict(active, profile=dict(active['profile'], reference='other.png')))
        matching_profile = dict(version='current', profile=active['profile'])
        self.assertIn('R03', installed_reference.load_trial(matching_profile, active))
        changed_profile = dict(matching_profile, profile=dict(active['profile'], reference='other.png'))
        self.assertEqual(installed_reference.load_trial(changed_profile, active), {})

        self.engine.installed_models = {'R03': model}
        self.engine.history.clear()
        for expected in ('review', 'review', 'installed'):
            _, rows = self.engine.inspect(self.reference)
            self.assertEqual(rows['R03'].status, expected)
        self.assertEqual(rows['R04'].status, 'review')
        self.assertEqual(installed_reference.classify(np.zeros_like(gray), row.center, row.diameter, model)[0],
                         'review')
        _, rows = self.engine.inspect(np.zeros_like(self.reference))
        self.assertIsNone(rows['R03'].center)
        self.assertEqual(rows['R03'].status, 'review')
        self.assertNotIn('R03', self.engine.history)

    def test_trial_borderline_needs_coherent_slot_and_valid_image(self):
        screw = np.full((81, 81), 185, np.uint8)
        cv2.line(screw, (16, 40), (64, 40), 30, 5)
        cv2.line(screw, (40, 16), (40, 64), 30, 5)
        center = (40, 40)
        with patch.object(installed_reference, 'match', return_value=(1.2, center, '')):
            self.assertEqual(installed_reference.compare(screw, center, 41, None)[:2], (False, 'installed'))
            soft = cv2.GaussianBlur(screw, (0, 0), 5)
            self.assertEqual(installed_reference.compare(soft, center, 41, None)[:2], (False, 'review'))
        with patch.object(installed_reference, 'match', return_value=(1.5, center, '')):
            self.assertEqual(installed_reference.compare(screw, center, 41, None)[:2], (False, 'review'))
        with patch.object(installed_reference, 'match', return_value=(.7, center, '')):
            washed_out = np.full_like(screw, 255)
            self.assertEqual(installed_reference.compare(washed_out, center, 41, None),
                             (True, 'review', '孔口反光过强'))

    def test_historical_failure_keeps_original_pilot_numbering(self):
        path = Path(os.environ.get(
            'SOARM_REGRESSION_FRAME', self.data / 'runs/20261119-091644-0ac261/frame-3.png'))
        if not path.exists():
            self.skipTest('历史失败原图不在此机器')
        historical = self.settle(base.read_image(path))
        expected = {'R03': (827, 428), 'R04': (885, 415), 'R05': (849, 482), 'R06': (906, 467),
                    'R18': (1158, 1071), 'R19': (1217, 1053), 'R20': (1176, 1135), 'R21': (1234, 1115)}
        for n, center in expected.items():
            self.assertIsNotNone(historical[n].center, n)
            np.testing.assert_allclose(historical[n].center, center, atol=6, err_msg=n)


if __name__ == '__main__':
    unittest.main()
