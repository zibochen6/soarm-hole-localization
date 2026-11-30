from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np

import hole_collection as collect
from presence_workbench import Conflict


class CollectionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'photos.sqlite3'
        collect.initialize(self.path)

    def state(self):
        return collect.overview(self.path)

    def start_round(self, truth='installed', split='train', hole='R17'):
        return collect.configure(self.path, dict(
            revision=self.state()['settings']['revision'], hole=hole, truth=truth,
            split=split, confirm=True
        ))['settings']

    @staticmethod
    def freeze(seq=1, hole='R17', centered=True):
        image = np.full((240, 320, 3), 180, dtype=np.uint8)
        cv2.circle(image, (160, 120), 15, (45, 45, 45), -1)
        cv2.line(image, (154, 118), (166, 118), (155, 155, 155), 2)
        image[0, 0] = seq
        raw = cv2.imencode('.png', image)[1].tobytes()
        points = [dict(id=hole, x=160, y=120)] if centered else []
        return raw, dict(width=320, height=240, seq=seq, points=points), 'v8-hard-angle-fp32'

    def test_save_once_and_recover_after_lost_response(self):
        current = self.start_round()
        data = dict(id=uuid4().hex, revision=current['revision'])
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(lambda _: collect.capture(self.path, data, self.freeze), range(3)))
        self.assertEqual(rows, [rows[0]] * 3)
        self.assertEqual(rows[0]['status'], 'saved')
        collect.initialize(self.path)
        self.assertEqual(self.state()['settings'], current)
        self.assertEqual(self.state()['totals']['train']['installed'], 1)
        self.assertEqual(self.state()['hole_progress']['R17']['installed'], 1)
        self.assertEqual(self.state()['hole_progress']['L01']['installed'], 0)
        self.assertEqual(collect.resolve(self.path, data), dict(record=rows[0]))

    def test_cut_connection_does_not_take_a_late_photo(self):
        current = self.start_round()
        data = dict(id=uuid4().hex, revision=current['revision'])
        self.assertIsNone(collect.resolve(self.path, data)['record'])
        with self.assertRaises(Conflict):
            collect.capture(self.path, data, lambda: self.fail('camera was called'))
        self.assertEqual(self.state()['history'], [])

    def test_manual_center_blocked_discard_and_export(self):
        current = self.start_round('missing', 'test', 'L09')
        key = uuid4().hex
        data = dict(id=key, revision=current['revision'])
        raw, meta, version = self.freeze(centered=False)
        row = collect.capture(self.path, data, lambda: (raw, meta, version))
        self.assertEqual(self.state()['pending'], key)
        self.assertEqual(self.state()['hole_progress']['L09']['pending'], 1)
        self.assertEqual(row['status'], 'pending')
        self.assertEqual(collect.photo(self.path, key, 'original'), raw)
        repaired = collect.review(self.path, dict(id=key, action='center', x=160, y=120))
        self.assertEqual((repaired['label'], repaired['source']), ('missing', 'manual'))
        unclear = collect.capture(self.path, dict(id=uuid4().hex, revision=current['revision'], unclear=True),
                                  lambda: self.freeze(2, hole='L09'))
        self.assertEqual(unclear['status'], 'pending')
        self.assertEqual(self.state()['totals']['test']['unclear'], 0)
        collect.review(self.path, dict(id=unclear['id'], action='confirm'))
        collect.review(self.path, dict(id=key, action='discard'))
        self.assertEqual(self.state()['totals']['test'], dict(installed=0, missing=0, unclear=1))
        self.assertEqual(self.state()['hole_progress']['L09'],
                         dict(installed=0, missing=0, unclear=1, pending=0))
        stream = BytesIO()
        collect.export(self.path, stream)
        with ZipFile(stream) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            self.assertEqual([x['id'] for x in manifest['classes']], ['installed', 'unclear', 'missing'])
            self.assertEqual(len(manifest['samples']), 1)
            item = manifest['samples'][0]
            self.assertEqual((item['truth'], item['label'], item['round_id']),
                             ('missing', 'unclear', current['round_id']))
            self.assertEqual(archive.read('crops/'+item['id']+'.png'),
                             collect.photo(self.path, unclear['id'], 'crop'))

    def test_duplicate_frame_and_stale_settings(self):
        current = self.start_round()
        collect.capture(self.path, dict(id=uuid4().hex, revision=current['revision']), self.freeze)
        changed = self.start_round('missing', 'validation')
        with self.assertRaises(Conflict):
            collect.capture(self.path, dict(id=uuid4().hex, revision=current['revision']), self.freeze)
        with self.assertRaises(Conflict):
            collect.capture(self.path, dict(id=uuid4().hex, revision=changed['revision']), self.freeze)
        self.assertEqual(len(self.state()['history']), 1)

    def test_l20_can_continue_capturing_with_unlocated_photos(self):
        current = self.start_round(hole='L20')
        first, second, third = (uuid4().hex for _ in range(3))
        for seq, ident, centered in ((1, first, False), (2, second, False), (3, third, True)):
            collect.capture(self.path, dict(id=ident, revision=current['revision']),
                            lambda: self.freeze(seq, 'L20', centered))
        state = self.state()
        self.assertEqual(state['totals']['train']['installed'], 1)
        self.assertEqual(state['hole_progress']['L20']['pending'], 2)
        self.assertEqual(state['pending_photo']['id'], first)
        self.assertEqual(collect.photo(self.path, first, 'original'), self.freeze(1, 'L20', False)[0])
        collect.review(self.path, dict(id=first, action='center', x=160, y=120))
        self.assertEqual(self.state()['pending_photo']['id'], second)
        self.assertEqual(self.state()['totals']['train']['installed'], 2)

    def test_reference_index_matches_all_v8_holes(self):
        side_guides = json.loads((collect.GUIDE/'collect-points.json').read_text())
        holes = {h for guide in side_guides.values() for h in guide['points']}
        self.assertEqual(holes, set(collect.samples.HOLES))
        for side, guide in side_guides.items():
            photo = cv2.imread(str(collect.GUIDE/f'collect-{side}.jpg'))
            self.assertIsNotNone(photo)
            self.assertAlmostEqual(photo.shape[1] / photo.shape[0], guide['width'] / guide['height'])
            self.assertTrue(all(0 <= x < guide['width'] and 0 <= y < guide['height']
                                for x, y in guide['points'].values()))
