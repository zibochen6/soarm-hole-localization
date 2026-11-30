import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import right_inspection as inspection


class RightInspectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.center = [320, 500]
        self.frame = np.zeros((2560, 1440, 3), dtype=np.uint8)
        self.anchors = [[230, 440], [390, 440], [310, 570]]
        rng = np.random.default_rng(71)
        for x, y in self.anchors:
            self.frame[y-12:y+13, x-12:x+13] = rng.integers(25, 240, size=(25, 25, 3), dtype=np.uint8)
        reference = inspection.save_reference(self.root, self.frame)
        self.config = {"schema": 1, "reference": reference, "groups": [{
            "name": "夹爪", "search": 24, "enabled": True,
            "anchors": [{"center": point, "radius": 12} for point in self.anchors],
            "holes": [{"id": "R03", "center": self.center, "diameter": 30, "state": "required"}],
        }]}
        inspection.write_json(self.root / "template.json", self.config)

    def test_alignment_and_out_of_pose(self):
        engine = inspection.Inspector(self.root)
        moved = cv2.warpAffine(self.frame, np.array([[1, 0, 7], [0, 1, -5]], dtype=float),
                               inspection.UPRIGHT_SIZE)
        center, _, _ = engine.observe(moved)["R03"]
        np.testing.assert_allclose(center, [327, 495], atol=.01)
        obscured = np.zeros_like(moved)
        self.assertIsNone(engine.observe(obscured)["R03"][0])

    def observation(self, value, center=None, reason=""):
        return {"R03": (np.asarray(self.center if center is None else center),
                        np.full(inspection.FEATURE_SIZE, value), reason)}

    def test_sample_review_and_three_frame_consensus(self):
        frames = [self.frame] * 3
        engine = inspection.Inspector(self.root)
        with patch.object(engine, "observe", return_value=self.observation(.14)):
            _, report = engine.run(frames)
        self.assertEqual(report["result"], "review")
        self.assertEqual(report["holes"]["R03"]["samples"]["installed"], 0)

        for state, baseline in (("installed", .14), ("missing", .39)):
            for i in range(5):
                engine = inspection.Inspector(self.root)
                with patch.object(engine, "observe", return_value=self.observation(baseline+i*.001)):
                    _, report = engine.run(frames, tags={"R03": state})
                self.assertEqual(report["result"], "sample")
        engine = inspection.Inspector(self.root)
        for values, expected in (([.142]*3, "pass"), ([.392]*3, "missing"),
                                 ([.142, .392, .142], "review"), ([.27]*3, "review")):
            with patch.object(engine, "observe", side_effect=map(self.observation, values)):
                _, report = engine.run(frames)
            self.assertEqual(report["result"], expected)
        with patch.object(engine, "observe", return_value=self.observation(.142)):
            _, incomplete = engine.run(frames[:1])
            _, disconnected = engine.run([], "相机断流")
        self.assertEqual(incomplete["result"], "review")
        self.assertEqual(disconnected["result"], "review")
        with patch.object(engine, "observe", side_effect=[self.observation(.142),
                      self.observation(.142, [325, 500]), self.observation(.142)]):
            _, moved = engine.run(frames)
        self.assertEqual(moved["result"], "review")

    def test_pending_and_reserved_scope(self):
        for state in ("pending", "reserved"):
            self.config["groups"][0]["holes"][0]["state"] = state
            engine = inspection.Inspector(self.root, self.config)
            with patch.object(engine, "observe", return_value=self.observation(.14)):
                _, report = engine.run([self.frame]*3, tags={"R03": "installed"})
            self.assertEqual(report["result"], "review")
            self.assertFalse(report["holes"]["R03"]["sample_saved"])

    def test_overlap_requires_more_information(self):
        x = np.full(inspection.FEATURE_SIZE, .22)
        self.assertIsNone(inspection.fit_states({"installed": [x]*5, "missing": [x]*5}))


if __name__ == "__main__":
    unittest.main()
