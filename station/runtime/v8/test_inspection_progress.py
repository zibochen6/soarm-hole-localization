import tempfile
import time
import unittest

import cv2
import numpy as np

from inspection_progress import CATALOG, JAWS, Collector, Conflict, Progress


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = Progress(self.directory.name)
        self.addCleanup(self.store.db.close)
        self.start(None)
        self.feed = Collector(self.store)
        self.clock = time.monotonic()+.1
        self.times = {}
        jpeg = cv2.imencode('.jpg',np.full((800,450,3),100,dtype='uint8'))[1]
        self.jpeg = jpeg.tobytes()

    def start(self, before):
        self.piece = self.store.change(dict(action='start',piece=before))['piece']['id']

    def emit(self, side, seq, names, *, origin=None, scene=1, x=100, stream='cam'):
        self.clock += .08
        self.times[seq] = self.clock
        points = [dict(id=n,x=x+i*10,y=205,origin_seq=origin if origin is not None else seq)
                  for i,n in enumerate(names)]
        data = dict(seq=str(seq),keyframe=str(seq),width=450,height=800,points=points,stream=stream,side=side)
        self.feed.observe(data,self.jpeg,self.clock,self.times,scene)

    def review(self, hole, action, revision=None):
        if revision is None:
            revision = self.store.state['holes'][hole]['revision']
        return self.store.change(dict(action=action,piece=self.piece,hole=hole,revision=revision,operator='QA'))

    def finish(self):
        self.store.change(dict(action='finish',piece=self.piece,revision=self.store.state['revision']))

    def test_both_orders_return_and_restart(self):
        self.assertEqual([len(CATALOG[s]) for s in 'LR'],[26,27])
        self.assertIn('L26',JAWS['L'])
        self.assertNotIn('L27',CATALOG['L'])
        for directions in ('LR','RL'):
            for tick,side in enumerate([directions[0],directions[1],directions[0]]):
                for offset in (1,2):
                    self.emit(side,tick*2+offset,[side+'03'],scene=tick)
            holes = self.store.state['holes']
            self.assertEqual(set(holes),{'L03','R03'})
            self.assertEqual(holes[directions[0]+'03']['frame'],2)
            self.review('L03','installed')
            self.review('R03','empty')
            self.finish()
            restored = Progress(self.directory.name)
            self.assertEqual(restored.state,self.store.state)
            restored.db.close()
            self.start(self.piece)
            self.assertEqual(self.store.state['holes'],{})

    def test_requires_fresh_independent_sources_and_valid_id(self):
        for seq in (1,2,3):
            self.emit('R',seq,['R03','L03','L27','R28'],origin=1)
        self.assertFalse(self.store.state['holes'])
        self.emit('U',4,['R03'])
        self.emit('R',5,['R03'],scene=2)
        self.emit('R',6,['R03'],scene=2,x=140)
        self.assertFalse(self.store.state['holes'])
        self.emit('R',7,['R03'],scene=2,x=141)
        self.assertEqual(set(self.store.state['holes']),{'R03'})
        self.assertIsNone(self.store.state['holes']['R03']['verdict'])

    def test_stale_writes_and_workpiece_boundary(self):
        first = self.piece
        self.emit('L',1,['L26']); self.emit('L',2,['L26'])
        rev = self.store.state['holes']['L26']['revision']
        self.review('L26','installed')
        with self.assertRaises(Conflict): self.review('L26','empty',rev)
        with self.assertRaises(Conflict): self.start(None)
        with self.assertRaises(Conflict): self.store.change(dict(action='finish',piece=first,revision=0))
        self.finish()
        with self.assertRaises(Conflict): self.review('L26','pending')
        self.start(first)
        self.store.save(first,'cam',99,{'R03':(0,b'old')})
        self.times[1] = self.store.since-1
        self.emit('L',3,['L26'],origin=1)
        self.emit('L',4,['L26'])
        self.assertFalse(self.store.state['holes'])
        self.emit('L',5,['L26'])
        self.assertEqual(self.store.state['holes']['L26']['frame'],5)

    def test_retake_has_new_evidence_and_prior_decision_is_auditable(self):
        self.emit('R',1,['R17']); self.emit('R',2,['R17'])
        old = self.store.state['holes']['R17']
        self.review('R17','empty'); self.review('R17','pending'); self.review('R17','retake')
        self.assertIsNone(self.store.state['holes']['R17']['photo'])
        self.assertIsNotNone(self.store.evidence(self.piece,'R17',old['photo']))
        self.store.save(self.piece,'cam',2,{'R17':(old['revision'],self.jpeg)})
        self.emit('R',3,['R17'])
        self.assertIsNone(self.store.state['holes']['R17']['photo'])
        self.emit('R',4,['R17'])
        new = self.store.state['holes']['R17']
        self.assertNotEqual(new['photo'],old['photo'])
        self.assertIsNone(new['verdict'])
        self.assertEqual(self.store.db.execute('SELECT verdict,operator FROM reviews ORDER BY id').fetchall(),
                         [('empty','QA'),('pending','QA'),('retake','QA')])


if __name__ == '__main__':
    unittest.main()
