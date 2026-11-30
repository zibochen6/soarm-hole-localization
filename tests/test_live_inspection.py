import os
from pathlib import Path
import unittest

import cv2
import numpy as np

import live_inspection as live
import right_inspection as base


class RealFrameRegression(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        self.root = base.DEFAULT_DATA
        self.engine = live.LiveInspector(self.root)
        files = sorted((self.root/'runs'/'20261119-091644-0ac261').glob('frame-*.png'))
        if not files and os.environ.get('SOARM_REGRESSION_FRAME'):
            files = [Path(os.environ['SOARM_REGRESSION_FRAME'])]
        self.failure_frames = files

    def test_recovery_and_occlusion(self):
        if not self.failure_frames:
            self.skipTest('历史失败原图不在此机器')
        frames = [base.read_image(p) for p in self.failure_frames]
        _, rows = self.engine.inspect(frames[0])
        self.assertTrue(all(row.center is not None and row.status == 'review' for row in rows.values()))
        for frame in (frames*3)[1:3]:
            _, rows = self.engine.inspect(frame)
        self.assertTrue(all(row.center is not None for row in rows.values()))
        expected = {'R03': (827, 428), 'R04': (885, 415), 'R05': (849, 482), 'R06': (906, 467),
                    'R18': (1158, 1071), 'R19': (1217, 1053), 'R20': (1176, 1135), 'R21': (1234, 1115)}
        for number, center in expected.items():
            np.testing.assert_allclose(rows[number].center, center, atol=5)
        occluded = base.upright(frames[-1]).copy()
        occluded[300:630, 650:1000] = 0
        _, rows = self.engine.inspect(occluded)
        self.assertTrue(all(rows[n].center is None and rows[n].status == 'review' for n in ('R03','R04','R05','R06')))
        self.assertTrue(all(rows[n].center is not None for n in ('R18','R19','R20','R21')))
        self.engine.reset()
        _, rows = self.engine.inspect(frames[-1])
        self.assertTrue(all(row.status == 'review' for row in rows.values()))

    def test_reference(self):
        reference = base.read_image(self.root/self.engine.config['reference'])
        _, rows = self.engine.inspect(reference)
        self.assertEqual(sum(r.center is not None for r in rows.values()), len(rows))
        _, rows = self.engine.inspect(np.zeros_like(reference))
        self.assertTrue(all(row.center is None and row.status == 'review' for row in rows.values()))

    def test_wide_horizontal_recovery_with_clipped_group(self):
        reference = base.upright(base.read_image(self.root/self.engine.config['reference']))
        _, original = self.engine.inspect(reference)
        shifted = np.zeros_like(reference)
        shifted[:, 340:] = reference[:, :-340]
        self.engine.reset()
        _, moved = self.engine.inspect(shifted)
        for number in ('R03', 'R04', 'R05', 'R06'):
            np.testing.assert_allclose(moved[number].center,
                                       np.add(original[number].center, (340, 0)), atol=3)
        for number in ('R18', 'R19', 'R20', 'R21'):
            self.assertIsNone(moved[number].center)
            self.assertEqual(moved[number].status, 'review')

    def test_empty_hole_requires_three_consistent_frames(self):
        reference = base.upright(base.read_image(self.root/self.engine.config['reference']))
        _, rows = self.engine.inspect(reference)
        synthetic = reference.copy()
        center = tuple(round(x) for x in rows['R03'].center)
        cv2.circle(synthetic, center, 12, (75, 75, 75), -1)
        self.engine.reset()
        for expected in ('review', 'review', 'missing'):
            _, rows = self.engine.inspect(synthetic)
            self.assertEqual(rows['R03'].status, expected)
        _, rows = self.engine.inspect(np.zeros_like(synthetic))
        self.assertIsNone(rows['R03'].center)
        self.assertEqual(rows['R03'].status, 'review')


if __name__ == '__main__':
    unittest.main()
