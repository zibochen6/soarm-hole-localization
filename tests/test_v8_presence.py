from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

import cv2
import numpy as np

import presence_samples as samples
import presence_workbench as workbench
import v8_compare as compare
import v8_presence as models
import v8_trials as trials


class V8TrialTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'samples.sqlite3'
        workbench.reconcile(self.path)
        trials.initialize(self.path)
        self.image = np.zeros((2560, 1440, 3), np.uint8)
        self.image[250:310, 395:455] = 170

    def new(self, split='train'):
        return trials.new_round(self.path, {'id': uuid4().hex, 'split': split})

    def frame(self, idx=0, points=True):
        self.image[0, 0, 0] = idx
        raw = cv2.imencode('.png', self.image)[1].tobytes()
        p = [
            dict(id=h, x=x, y=280, group='test', method='native-rim')
            for h, x in [('L26', 421), ('L09', 501)]
        ]
        return (
            raw,
            dict(seq=str(idx), width=1440, height=2560, side='L', points=p if points else []),
            models.VERSION,
        )

    def test_l26_and_reads_and_missing_id(self):
        r = self.new()
        data = dict(round_id=r['id'], hole='L09', view='normal', confirmed=True)
        with self.assertRaisesRegex(ValueError, 'V8'):
            trials.capture(self.path, data, lambda: (*self.frame()[:2], 'old'))
        result = trials.capture(self.path, data, self.frame)
        saved = trials.capture(self.path, data, lambda: self.fail('expected idempotent slot'))
        self.assertEqual(result, saved)
        trials.center(self.path, {'shot': result['id'], 'x': 499, 'y': 280})
        items = []
        for _ in range(2):
            item = trials.blind_next(self.path)
            self.assertEqual(set(item), {'token'})
            items.append(item['token'])
            trials.vote(self.path, dict(**item, vote='unclear'))
        self.assertEqual(len(set(items)), 2)
        with closing(samples.connect(self.path)) as db:
            self.assertEqual(workbench.summary(db)['total'], 2)
            self.assertEqual(len(workbench.summary(db)['holes']), 53)
            self.assertEqual(
                db.execute("SELECT truth FROM samples WHERE hole='L26'").fetchone()[0], 'unknown'
            )
        next_round = self.new()
        next_data = dict(data, round_id=next_round['id'])
        with self.assertRaisesRegex(ValueError, '原帧'):
            trials.capture(self.path, next_data, self.frame)
        with closing(samples.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM captures').fetchone()[0], 1)
        shot = trials.capture(self.path, next_data, lambda: self.frame(1, False))
        trials.center(self.path, dict(shot=shot['id'], unavailable=True))
        with closing(samples.connect(self.path)) as db:
            records = list(trials.observations(db, ('train',)))
        self.assertEqual(len([r for r in records if r['png'] is None]), 2)
        self.assertEqual(trials.human_report(self.path)['pairs']['paired'], 2)
        self.assertEqual(trials.blind_next(self.path), {'token': None})

    def test_blocked_rounds_and_holdout(self):
        self.assertEqual({self.new()['missing'] for _ in range(4)}, {'', *models.TARGETS})
        with self.assertRaisesRegex(ValueError, '冻结'):
            self.new('test')
        with self.assertRaisesRegex(ValueError, '实物'):
            compare.start(self.path)
        with closing(samples.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM v8_comparisons').fetchone()[0], 0)

    def test_automatic_field_grouping(self):
        rounds = [self.new('auto') for _ in range(12)]
        self.assertEqual([r['split'] for r in rounds], ['train'] * 8 + ['validation'] * 4)
        self.assertEqual({r['missing'] for r in rounds[8:]}, {'', *models.TARGETS})
        retry = trials.new_round(self.path, {'id': rounds[-1]['id'], 'split': 'auto'})
        self.assertEqual(rounds[-1], retry)
        with closing(samples.connect(self.path)) as db, db:
            db.execute('INSERT INTO v8_comparisons VALUES(?,?,?,?)', (uuid4().hex, 1, 'frozen', 'test'))
        self.assertEqual(self.new('auto')['split'], 'test')

    def test_one_more_hole_balances_physical_setups_separately(self):
        rounds = [trials.new_round(self.path, dict(id=uuid4().hex,split='train',target='L26'))
                  for _ in range(2)]
        self.assertEqual({r['missing'] for r in rounds},{'', 'L26'})
        self.assertEqual(len(trials.overview(self.path)['eligible']),53)
        with self.assertRaises(ValueError):
            trials.capture(self.path,dict(round_id=rounds[0]['id'],hole='L09',view='normal',confirmed=True))
        with self.assertRaises(ValueError):
            trials.new_round(self.path,dict(id=uuid4().hex,split='train',target='L27'))

    def test_group_denominators_contradiction_and_abstain(self):
        rows = []
        pred = []
        for view, state in [('normal', 'installed'), ('near', 'missing'), ('blocked', 'unclear')]:
            rows.append(dict(view=view, round_id='one', truth='missing', shot=view))
            pred.append(state)
        rows[0].update(token='normal-crop', patch=object())
        res = compare.metrics(rows, pred)
        self.assertEqual((res['false_installed'], res['missing_total']), (1, 1))
        self.assertEqual(res['errors'][0]['crop'], 'normal-crop')
        self.assertEqual(res['matrix']['unclear']['unclear'], 1)
        rows[0]['round_id'] = 'two'
        pred[0] = 'unclear'
        self.assertEqual(compare.metrics(rows, pred)['missing_total'], 2)
        matrix = {
            'installed': {'installed': 19, 'unclear': 1},
            'missing': {'missing': 18, 'unclear': 2},
            'unclear': {'unclear': 5},
        }
        self.assertTrue(models.passes(matrix))
        matrix['missing'] = {'missing': 19, 'installed': 1}
        self.assertFalse(models.passes(matrix))
        allowed = models.Approved(self.path.parent)
        allowed.reload()
        self.assertEqual(allowed.predict([{'hole': 'R17'}]), ['unclear'])
        (self.path.parent / 'current.json').write_text(json.dumps({'R17': 'not-an-id'}))
        allowed.reload()
        self.assertTrue(allowed.error)
        self.assertEqual(allowed.active, {})


if __name__ == '__main__':
    unittest.main()
