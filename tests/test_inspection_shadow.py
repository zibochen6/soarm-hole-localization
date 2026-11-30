"""Regressions for screw-independent sampling and physical workpiece identity."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from face_orientation import RecipeOrientation
from inspection_shadow import PartLocator, anchored_projection, compare, scan_trial
from right27_inspection import DEFAULT_SETTINGS
from screw_diagnosis import station_report
from workpiece_scan import HOLES, ScanRecipe, WorkpieceStore


class ShadowTest(unittest.TestCase):
    def test_trial_requires_five_visible_matches_and_keeps_formal_state_separate(self):
        image = np.random.default_rng(6).integers(45, 180, (100, 100, 3), dtype=np.uint8)
        row = dict(visible=True, center=[50, 50], diameter=20, source='verified_anchors')
        windows = {}
        def observe(at):
            return scan_trial(image, image[:, :, 0], {'R03': row}, {'R03': ('joint', 0)},
                              {'R03': object()}, windows, at)
        with patch('installed_reference.match', return_value=(.8, (50, 50), '')), patch(
                'installed_reference.compare_match', return_value=(True, 'installed', 'match')):
            for t in (1, 1.3, 1.6, 1.9):
                self.assertFalse(observe(t))
            row['visible'] = False
            self.assertFalse(observe(2.2))
            row['visible'] = True
            for t in (2.5, 2.8, 3.1, 3.4):
                self.assertFalse(observe(t))
            [(hole, previous, detail, image_bytes)] = observe(3.7)
        with TemporaryDirectory() as tmp:
            store = WorkpieceStore(Path(tmp))
            record = store.start(None, 'profile', ['joint'])
            updates = [(hole, previous, 42, detail, image_bytes)]
            store.save_trials(record['id'], 'profile', updates)
            state = WorkpieceStore(Path(tmp)).current()
            self.assertEqual((state['trial_matches'], state['installed'], state['status']),
                             ({'joint': 42}, 0, 'scanning'))
            store.record(record['id'], 'profile', [('joint', None, 'missing', 'operator', 43, b'')])
            store.save_trials(record['id'], 'profile', updates)
            self.assertEqual(store.current()['trial_matches'], {})
            new = store.start(record['id'], 'profile', ['joint'])
            store.save_trials(record['id'], 'profile', updates)
            self.assertEqual(new['id'], store.current()['id'])
            self.assertEqual(store.current()['trial_matches'], {})

    def test_missing_rim_can_provide_a_crop_without_a_screw_decision(self):
        hole = dict(id='R03', center=[80, 80], size=[20, 20])
        anchors = [SimpleNamespace(center=np.array(p), patch=np.zeros((9, 9)))
                   for p in ((40, 40), (120, 40), (80, 120), (80, 80))]
        support = [(tuple(a.center), tuple(a.center)) for a in anchors]
        spec = dict(name='part', holes=[hole])
        seeds = anchored_projection((spec, anchors), DEFAULT_SETTINGS, support)
        self.assertIn('R03', seeds)
        self.assertFalse(anchored_projection((spec, anchors), DEFAULT_SETTINGS, support[1:]))
        locator = PartLocator.__new__(PartLocator)
        locator.parts, locator.ids = [], {'R03'}
        image = np.random.default_rng(77).integers(45, 180, size=(160, 160, 3), dtype=np.uint8)
        baseline = {'R03': SimpleNamespace(location='unlocated', center=None, appearance_center=None)}
        row = compare(locator, image, baseline, seeds=seeds)['rows']['R03']
        self.assertTrue(row['visible'])
        self.assertEqual(row['center'], [80, 80])
        self.assertEqual(row['status'], 'review')
        self.assertFalse(compare(locator, image, baseline)['rows']['R03'].get('visible'))

    def test_cross_face_identity_and_calibration_change(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def active(face):
                return dict(version=face + '1', profile=dict(groups=[dict(
                    holes=[dict(id=face + '03', state='required')])]))
            refs = SimpleNamespace(root=root, active=active)
            config = dict(schema=1, profiles={'R': 'R1', 'L': 'L1'},
                          views={'R': {'R03': 'joint'}, 'L': {'L03': 'joint'}})
            path = root / 'scan-recipe.json'
            path.write_text(json.dumps(config))
            recipe = ScanRecipe(refs)
            self.assertTrue(recipe.ready)
            self.assertEqual(recipe.required, ['joint'])
            store = WorkpieceStore(root)
            work = store.start(None, recipe.version, recipe.required)
            result = store.record(work['id'], recipe.version,
                                  [('joint', None, 'installed', 'model', 4, b'roi', {'view': 'L'})])
            self.assertEqual((result['installed'], result['total'], result['status']), (1, 1, 'passed'))
            config['profiles']['L'] = 'old'
            path.write_text(json.dumps(config))
            self.assertFalse(ScanRecipe(refs).ready)
            self.assertIsNone(RecipeOrientation(refs).identify(None, 3, 0).face)
            self.assertEqual(store.current()['status'], 'passed')

    def test_reads_ledger_created_before_recipes(self):
        with TemporaryDirectory() as tmp:
            store = WorkpieceStore(Path(tmp))
            with sqlite3.connect(store.path) as db:
                db.executescript("""
                    CREATE TABLE workpieces(id, profile, opened_at, closed_at);
                    CREATE TABLE decisions(id,piece,hole,status,source,frame,at);
                    INSERT INTO workpieces VALUES (2,'legacy','start',NULL);
                    INSERT INTO decisions VALUES (3,2,'R01','installed','operator',23,'later');
                """)
            work = store.current()
            self.assertEqual(work['required'], list(HOLES))
            self.assertEqual(work['installed'], 1)

    def test_station_comparison_counts_false_pass_and_review(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'station.csv'
            path.write_text('specimen,truth,human,system,human_s,system_s,feedback_s,rescans,interventions\n'
                            'a,missing,missing,pass,21,12,.4,0,0\nb,pass,pass,review,18,23,.6,2,1\n')
            report = station_report(path)
            self.assertEqual(report['confusion']['system'], {'missing/pass': 1, 'pass/review': 1})
            self.assertEqual(report['timing']['saved_s']['p50'], 2)
            self.assertEqual(report['rescans'], 2)
            self.assertAlmostEqual(report['timing']['human_s']['p90'], 20.7)
            self.assertEqual(report['timing_by_truth']['pass']['system_s']['p90'], 23)
