import unittest

import cv2
import numpy as np

import right_inspection as base
from right27_inspection import RightWallInspector
from inspection_debug_video import HoleOverlay


class PartialViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        cls.engine = RightWallInspector(base.DEFAULT_DATA, use_samples=False, partial_view=True)
        cls.gray = cls.engine.reference
        cls.holes = cls.engine.groups[1][0]['holes']
        cls.centers = np.float32([h['center'] for h in cls.holes])
        cls.move = cv2.getRotationMatrix2D(cls.centers.mean(axis=0).tolist(), 24, 1.15)
        cls.move[:, 2] += [-250, 480]

    def locate(self, image):
        frame = cv2.warpAffine(image, self.move, self.gray.shape[::-1])
        _, rows = self.engine.inspect(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        found = {n for n, r in rows.items() if r.center is not None}
        for n in found:
            target = self.move @ [*self.engine.holes[n]['center'], 1]
            self.assertLess(np.linalg.norm(rows[n].center-target), 7, n)
        return found

    def test_cold_start_on_one_rotated_part(self):
        self.engine.reset()
        fragment = np.zeros_like(self.gray)
        (x, y), (u, v) = (self.centers.min(0)-100).astype(int), (self.centers.max(0)+100).astype(int)
        fragment[y:v, x:u] = self.gray[y:v, x:u]
        self.assertEqual(self.locate(fragment), {h['id'] for h in self.holes})

    def test_local_occlusion_does_not_cancel_other_parts_or_retain_stale_circles(self):
        self.engine.reset()
        original = self.locate(self.gray)
        self.assertEqual(len(original), 27)
        covered = self.gray.copy()
        x, y = self.centers[0].astype(int)
        covered[y-38:y+38, x-38:x+38] = 120
        self.assertEqual(self.locate(covered), original-{self.holes[0]['id']})
        self.assertFalse(self.locate(np.full_like(covered, 120)))

    def test_motion_overlay_follows_translated_visible_holes(self):
        self.engine.reset()
        _, rows = self.engine.inspect(cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR))
        tracker = HoleOverlay(self.gray, rows, follow_motion=True)
        shift = np.float32([[1, 0, 42], [0, 1, -18]])
        image = cv2.warpAffine(self.gray, shift, self.gray.shape[::-1])
        points = tracker.positions(image, rows)
        for n in ('R03', 'R04', 'R05', 'R06'):
            np.testing.assert_allclose(points[n], np.asarray(rows[n].center)+[42, -18], atol=3)
        self.assertFalse(tracker.positions(np.zeros_like(image), rows))
