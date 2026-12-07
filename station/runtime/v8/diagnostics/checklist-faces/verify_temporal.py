"""Exercise the deployed jaw tracker with a real frame and a missed acquisition."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from candidate_live import StationLocator
from split_locator import Observation


class MissedArmDetection:
    backend = 'fixture'
    groups = {}

    def prepare(self, seq, stamp, image, *, continuous):
        small = cv2.resize(image, (450, 800), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        output = dict(side='U', points=[], boxes={}, trace={})
        return SimpleNamespace(quick=Observation(seq, stamp, gray, output), missing=frozenset())


class JawContinuity(unittest.TestCase):
    def setUp(self):
        self.image = cv2.imread(str(HERE / 'reported-close.jpg'))
        self.assertIsNotNone(self.image)
        self.station = StationLocator(MissedArmDetection())
        self.acquired = self.observe(100, 1., self.image)
        self.assertEqual(set(self.acquired), {f'R{i:02}' for i in range(1, 7)})

    def observe(self, seq, stamp, image):
        output = self.station.prepare(seq, stamp, image, continuous=True).quick.output
        return {p['id']: p for p in output['points']}

    def miss(self, seq, stamp, image):
        with patch.object(self.station.jaws, 'recover', side_effect=lambda im, out, gray: out):
            return self.observe(seq, stamp, image)

    def test_duplicate_origin_expires_and_cannot_bridge_a_restart(self):
        for seq, stamp in ((103, 1.15), (106, 1.30)):
            points = self.miss(seq, stamp, self.image)
            self.assertEqual(points.keys(), self.acquired.keys())
            self.assertEqual({p['origin_seq'] for p in points.values()}, {100})
        self.assertFalse(self.miss(109, 1.45, self.image))
        self.observe(120, 2., self.image)
        self.assertFalse(self.miss(1, 2.10, self.image))

    def test_only_holes_still_visible_in_the_new_image_can_be_drawn(self):
        height, width = self.image.shape[:2]
        for hole, p in self.acquired.items():
            with self.subTest(hole=hole):
                image = self.image.copy()
                center = (round(p['x'] * width / 450), round(p['y'] * height / 800))
                cv2.circle(image, center, 25, (85, 150, 200), -1)
                points = self.miss(103, 1.15, image)
                self.assertEqual(points.keys(), self.acquired.keys() - {hole})
        image = self.image.copy()
        image[:] = 100
        self.assertFalse(self.miss(104, 1.20, image))


if __name__ == '__main__':
    unittest.main()
