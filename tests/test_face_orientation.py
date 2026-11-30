import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

import face_orientation as face


DATA = Path(__file__).resolve().parents[1] / "right-inspection" / "orientation"
LEGACY = DATA / "legacy-v4"
FIELD = DATA / "field"
ANNOTATIONS = DATA.parents[2] / "soarm-hole-numbering" / "v4" / "annotations.json"


def matched(candidate):
    return face.Match(candidate, {}, .2, "test", 0.)


class GateTest(unittest.TestCase):
    def test_switch_and_loss_revoke_without_waiting_three_frames(self):
        gate = face.OrientationGate()
        for seq in (1, 2):
            self.assertIsNone(gate.update(matched("R"), seq, seq / 3, now=seq / 3).face)
        self.assertEqual(gate.update(matched("R"), 3, 1, now=1).face, "R")
        switching = gate.update(matched("L"), 4, 1.3, now=1.3)
        self.assertIsNone(switching.face)
        self.assertEqual(switching.streak, 1)
        self.assertIsNone(gate.update(matched("L"), 5, 1.6, now=1.6).face)
        self.assertEqual(gate.update(matched("L"), 6, 1.9, now=1.9).face, "L")
        self.assertEqual(gate.update(matched(None), 7, 2.2, now=2.2).status, "unknown")
        self.assertIsNone(gate.current(2.2).face)

    def test_duplicate_stale_and_disconnect(self):
        gate = face.OrientationGate()
        for timestamp in (0., .1, .2, .3):
            self.assertEqual(gate.update(matched("T"), 1, 0., now=timestamp).streak, 1)
        gate.update(matched("T"), 2, .4, now=.4)
        self.assertEqual(gate.update(matched("T"), 3, .7, now=.7).face, "T")
        self.assertIsNone(gate.current(2.).face)
        self.assertIsNone(gate.update(matched("T"), 3, .7, now=2.1).face)
        for seq in (1, 2, 3):
            now = 10 + seq / 3
            gate.update(matched("B"), seq, now, now=now)
        self.assertEqual(gate.current(11.).face, "B")
        self.assertEqual(gate.update(None, 4, 11.1, now=11.1).status, "unknown")
        self.assertEqual(gate.update(matched("R"), 1, 12., now=12.).streak, 1)

    def test_reversed_frame_order_resets(self):
        gate = face.OrientationGate()
        gate.update(matched("R"), 5, 0., now=0.)
        gate.update(matched("R"), 6, .3, now=.3)
        self.assertEqual(gate.update(matched("R"), 4, .6, now=.6).streak, 0)
        self.assertIsNone(gate.update(matched("R"), 5, .9, now=.9).face)


class ScoreTest(unittest.TestCase):
    def test_tie_or_close_scores_are_ambiguous(self):
        evidence = lambda score: face.FaceEvidence(score, ("a", "b") if score else (), ())
        scores = {"L": evidence(.9), "R": evidence(.85), "T": evidence(0), "B": evidence(0)}
        self.assertIsNone(face.choose_face(scores)[0])
        scores["R"] = evidence(.79)
        self.assertEqual(face.choose_face(scores)[0], "L")

    def test_two_regions_must_have_coherent_geometry(self):
        regions = (face.Region("a", (), (100., 100.)), face.Region("b", (), (300., 100.)))
        a = face.RegionEvidence("a", .9, 3, (120, 110), "")
        b = face.RegionEvidence("b", .9, 3, (120, 310), "")
        self.assertFalse(face.score_face(regions, (a, b)).pair)
        b = face.RegionEvidence("b", .95, 4, (320, 110), "")
        self.assertAlmostEqual(face.score_face(regions, (a, b)).score, .925)
        self.assertFalse(face.score_face(regions, (a, face.RegionEvidence("b", 0., 0, None, ""))).pair)

    def test_manifest_rejects_wrong_confirmation_even_if_final_frame_correct(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frames = []
            for i in range(6):
                name = f"{i}.png"
                cv2.imwrite(str(directory / name), np.full((24, 16), i, np.uint8))
                frames.append(name)
            path = directory / "validation.json"
            case = dict(id="placement-1", expected="L", frames=frames,
                        times_s=[i / 3 for i in range(6)])
            path.write_text(json.dumps({"cases": [case]}))
            matcher = Mock()
            matcher.recognize.side_effect = [matched("R")] * 3 + [matched("L")] * 3
            report = face.evaluate_manifest(matcher, path)
            self.assertEqual(report["by_face"]["L"]["wrong"], 1)
            self.assertEqual(report["cases"][0]["actual"], "L")
            self.assertEqual(report["cases"][0]["capture_timing"], "recorded")


@unittest.skipUnless((LEGACY / "face-config.json").exists(), "历史四面原图未安装")
class RealPhotoRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.matcher = face.OrientationMatcher(LEGACY / "face-config.json")
        cls.frames = {f: cv2.imread(str(LEGACY / f"{f}.png")) for f in face.FACES}

    def test_four_faces_and_small_pose_variations(self):
        for f, raw in self.frames.items():
            gray, _ = face.normalized_gray(raw)
            h, w = gray.shape
            variations = {
                "原图": raw,
                "小幅平移": cv2.warpAffine(gray, np.float32([[1, 0, 50], [0, 1, -40]]), (w, h)),
                "旋转2度": cv2.warpAffine(gray, cv2.getRotationMatrix2D((w/2, h/2), 2, 1), (w, h)),
                "亮度变化": cv2.convertScaleAbs(gray, alpha=.86, beta=24),
            }
            for name, image in variations.items():
                with self.subTest(f=f, variation=name):
                    match = self.matcher.recognize(image)
                    self.assertEqual(match.candidate, f, match)
                    self.assertEqual(len(match.scores[f].pair), 2)
                    self.assertGreaterEqual(match.margin, face.MIN_MARGIN)

    def test_occlusion_empty_and_mirror_never_guess(self):
        self.assertIsNone(self.matcher.recognize(np.zeros((1280, 960), np.uint8)).candidate)
        for f, raw in self.frames.items():
            gray, _ = face.normalized_gray(raw)
            # Remove all but one of the face-specific groups, leaving surrounding
            # original scene and other visible mechanical-arm-like structures.
            for region in self.matcher.regions[f][1:]:
                points = np.asarray([anchor.center for anchor in region.anchors], dtype=int)
                x1, y1 = points.min(axis=0) - 90
                x2, y2 = points.max(axis=0) + 90
                cv2.rectangle(gray, (x1, y1), (x2, y2), 0, -1)
            with self.subTest(f=f):
                self.assertIsNone(self.matcher.recognize(gray).candidate)
        # The integral shape of a mirrored right face must not become a left face.
        for f in ("L", "R"):
            self.assertIsNone(self.matcher.recognize(cv2.flip(self.frames[f], 1)).candidate)

    def test_conflicting_views_reject_even_with_only_one_opposing_region(self):
        # Double exposures are artificial ambiguity stress cases, not recorded
        # arm rotations. A single strong opposing region must veto selection.
        gray = {f: face.normalized_gray(raw)[0] for f, raw in self.frames.items()}
        for a, b in (("L", "R"), ("T", "B"), ("R", "T")):
            mixed = cv2.addWeighted(gray[a], .5, gray[b], .5, 0)
            with self.subTest(a=a, b=b):
                self.assertIsNone(self.matcher.recognize(mixed).candidate)

    @unittest.skipUnless(ANNOTATIONS.exists(), "v4 孔位真值清单未安装")
    def test_orientation_does_not_depend_on_screw_head_pixels(self):
        rows = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))["locations"]
        for f, raw in self.frames.items():
            masked = raw.copy()
            for row in rows:
                if row["编号"].startswith(f):
                    cv2.circle(masked, (row["中心X"], row["中心Y"]),
                               round(row["圆圈半径"] * 1.3), (0, 0, 0), -1)
            with self.subTest(f=f):
                self.assertEqual(self.matcher.recognize(masked).candidate, f)


@unittest.skipUnless((FIELD / "face-config.json").exists(), "现场右面参考未安装")
class FieldStarterTest(unittest.TestCase):
    def test_only_right_reference_is_usable_but_auto_refuses_partial_configuration(self):
        data = json.loads((FIELD / "face-config.json").read_text())
        spec = data["faces"]["R"]
        regions = face.OrientationMatcher._load_regions(FIELD, spec)
        gray, _ = face.normalized_gray(cv2.imread(str(FIELD / spec["image"])))
        small = face.core.coarse_image(gray)
        evidence = [face.OrientationMatcher._match_region(r, gray, small) for r in regions]
        self.assertEqual(len([e for e in evidence if e.center is not None]), 3)
        self.assertTrue(face.score_face(regions, evidence).pair)
        with self.assertRaisesRegex(ValueError, "四面"):
            face.OrientationMatcher(FIELD / "face-config.json")


if __name__ == "__main__":
    unittest.main()
