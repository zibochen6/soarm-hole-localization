import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from jaw_recovery import JawRecovery


ROOT = Path(__file__).resolve().parent / 'diagnostics'
# Read from the separate native stills, in the locator's 450 x 800 space.
LEFT = dict(L01=(242,156), L02=(241,199), L03=(293,172.5), L04=(315.5,170),
            L05=(297,193), L06=(319.5,191), L26=(306,182))
RIGHT = dict(R02=(252,135), R03=(166.5,116), R04=(188.5,117),
             R05=(162.5,130), R06=(184,131))


class GripperAngles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.locator = JawRecovery()

    def read(self, name):
        im = cv2.imread(str(ROOT / 'gripper-front' / name))
        self.assertIsNotNone(im)
        return im

    def locate(self, image):
        return self.locator.recover(image, {'side':'U', 'points':[], 'boxes':{}})

    def check_points(self, output, expected):
        self.assertEqual({p['id'] for p in output['points']}, set(expected))
        for point in output['points']:
            self.assertLessEqual(math.dist((point['x'], point['y']), expected[point['id']]), 5)

    def test_either_face_can_be_first_and_can_return(self):
        for file, truth in [('camera-7245235.jpg', RIGHT), ('upright-7251143.jpg', LEFT),
                            ('camera-7245259.jpg', RIGHT)]:
            with self.subTest(file=file):
                output = self.locate(self.read(file))
                self.assertEqual(output['side'], next(iter(truth))[0])
                self.check_points(output, truth)

    def test_independently_verified_model_output_is_preserved(self):
        old = dict(side='L', points=[dict(id='L07', x=150, y=225)])
        self.assertIs(self.locator.recover(self.read('camera-7245235.jpg'), old), old)

    def test_each_covered_hole_is_withheld(self):
        for file, truth in [('camera-7245235.jpg', RIGHT), ('upright-7251143.jpg', LEFT)]:
            image = self.read(file)
            for name, (x,y) in truth.items():
                with self.subTest(hole=name):
                    masked = image.copy()
                    cv2.circle(masked, (round(x*image.shape[1]/450), round(y*image.shape[0]/800)),
                               15, (96,155,202), -1)
                    self.assertNotIn(name, [p['id'] for p in self.locate(masked)['points']])

    def test_back_of_jaw_body_grid_and_mirror_cannot_identify_holes(self):
        for name in ('screen-7168355.png', 'screen-7168630.png'):
            im = cv2.imread(str(ROOT / 'gripper-turn/frames' / name))
            self.assertEqual(self.locate(im)['points'], [])
        for name in ('camera-7245235.jpg', 'upright-7251143.jpg'):
            image = self.read(name)
            self.assertEqual(self.locate(cv2.flip(image, 1))['points'], [])
            image[:image.shape[0]//2] = 128
            self.assertEqual(self.locate(image)['points'], [])

    def test_jaw_can_move_within_frame(self):
        im = self.read('camera-7245235.jpg')
        dx, dy = 60, 430
        moved = cv2.warpAffine(im, np.float32([[1, 0, dx], [0, 1, dy]]), im.shape[1::-1])
        adjusted = {n:(x+dx*450/im.shape[1], y+dy*800/im.shape[0]) for n,(x,y) in RIGHT.items()}
        self.check_points(self.locate(moved), adjusted)


if __name__ == '__main__':
    unittest.main()
