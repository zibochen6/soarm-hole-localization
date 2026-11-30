import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from binary_trial import BinaryTrial
from continuous_inspection import ALL, ContinuousProgress
from inspection_pace import FaceProgress, neighbor_points, stationary_holes
from test_continuous_inspection import FIX, REAL


class InspectionPaceTests(unittest.TestCase):
    def test_sparse_crop_matches_full_and_unselected_neighbor_still_vetoes(self):
        root = Path(__file__).resolve().parent
        models = root/'binary-candidate'
        model = BinaryTrial(models if models.exists() else root.parent/'soarm-presence-binary/20261126-first')
        frame = REAL['LRL'][0]
        image = cv2.imread(str(FIX/frame['file']))
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        points = [dict(id=h,x=x,y=y) for h,x,y in frame['points']]
        full, patches = model.predict(image,gray,points,frame['side'])
        h = next(iter(patches))
        only, crop = model.predict(image,gray,points,frame['side'],{h})
        self.assertEqual(set(only),{h})
        self.assertTrue(np.array_equal(patches[h],crop[h]))
        for k in ('state','review','reason'):
            self.assertEqual(full[h][k],only[h][k])
        self.assertAlmostEqual(full[h]['confidence'],only[h]['confidence'],places=5)
        point = next(p for p in points if p['id']==h)
        for neighbor in (dict(point), dict(point,id='obstacle')):
            self.assertEqual(model.predict(image,gray,[*points,neighbor],frame['side'],{h}),({},{}))

    def test_stationary_geometry_rejects_stale_wrong_face_drift_and_occlusion(self):
        pts = [dict(id='L%02d'%i,x=20*i,y=40) for i in range(1,6)]
        def obs(seq,stamp,points,side='L'):
            trace = {p['id']:{'stage':'shown'} for p in points}
            return SimpleNamespace(seq=seq,stamp=stamp,gray=None,output=dict(points=points,side=side,trace=trace))
        ref=obs(1,10,pts)
        def allowed(quick,seq=6,stamp=10.5,flags=(True,)*5):
            return stationary_holes(ref,quick,seq,stamp,None,lambda *args: flags)
        q=obs(5,10.45,pts)
        self.assertEqual(allowed(q),{p['id'] for p in pts})
        self.assertNotIn('L05',allowed(q,flags=(True,True,True,True,False)))
        drift = [dict(pts[0],x=30),*pts[1:]]
        self.assertNotIn('L01',allowed(obs(5,10.45,drift)))
        self.assertEqual(len(neighbor_points(pts,drift)),6)
        for other in (obs(5,10.45,pts,'R'),obs(5,9,pts),obs(7,10.45,pts),
                      obs(5,10.45,[*pts,pts[0]]),obs(5,10.45,[dict(p,x=p['x']+9) for p in pts])):
            self.assertFalse(allowed(other))
        self.assertFalse(allowed(q,stamp=13))
        self.assertFalse(allowed(q,seq=1))
        q.output['trace']['L01']['stage']='filter'
        self.assertNotIn('L01',allowed(q))

    def test_stall_requires_new_repeated_evidence_without_progress(self):
        f=FaceProgress(); issue={'R17':'孔口过曝'}; owner=(1,2); done=frozenset({'R01'})
        f.observe(owner,10,1,done,issue,1)
        f.observe(owner,10,4.1,done,issue,1)
        self.assertFalse(f.stalled(owner,4.1))
        f.observe(owner,11,4.2,done,issue,1)
        self.assertEqual(f.stalled(owner,4.3),issue)
        self.assertFalse(f.stalled((1,3),4.3))
        self.assertFalse(f.stalled(owner,7))
        f.observe(owner,12,4.4,done,{'R17':'locate'},1)
        self.assertFalse(f.stalled(owner,4.5))
        f.observe(owner,13,4.5,done|{'R02'},{'R17':'locate'},1)
        self.assertFalse(f.stalled(owner,4.5))
        f.observe((1,3),1,5,done,issue,5)
        self.assertFalse(f.stalled((1,3),5))

    def test_partial_frame_does_not_clear_a_different_holes_guidance(self):
        progress = FaceProgress()
        owner = (4, 1)
        issue = {'L21': '孔缘或尺寸不清'}
        for frame, stamp in ((10, 1.), (11, 4.1)):
            progress.observe(owner, frame, stamp, frozenset(), issue, 1.)
        progress.observe(owner, 12, 4.3, frozenset(), {}, 1., examined={'L20'})
        self.assertEqual(progress.stalled(owner, 4.3), issue)
        progress.observe(owner, 13, 4.4, frozenset(), {}, 1., examined={'L21'})
        self.assertFalse(progress.stalled(owner, 4.4))

    def test_duplicate_and_opposing_exposures_cannot_give_a_fast_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ContinuousProgress(folder, binary_pilot=True)
            self.addCleanup(store.db.close)
            store.configure(dict.fromkeys(ALL, 'model'), True)
            store.interrupt('camera')
            tile = np.ones((32,32,3), np.uint8)
            def record(frame, vote, full=False):
                stamp = time.monotonic()
                store.arrived('camera', frame, stamp, 'L', False)
                token = store.token('camera', stamp)
                row = [('L21', 'model', vote, tile)]
                details = {'L21': dict(confidence=.99, review=False, reason='')}
                store.record(token, 'camera', frame, stamp, 'L', row, details, None if full else {'L21'})
            record(1, 'installed', full=True)
            for _ in range(4):
                record(1, 'installed')
            self.assertEqual(len(store.votes['L21']), 1)
            record(2, 'missing')
            for frame in (3,4,5,6):
                record(frame, 'installed', full=frame==5)
            self.assertEqual(store.machine['L21']['state'], 'unclear')
            record(7, 'installed')
            self.assertEqual(store.machine['L21']['state'], 'installed')

    def test_fast_votes_follow_the_full_vote_and_explicit_recheck_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            s=ContinuousProgress(folder,binary_pilot=True)
            self.addCleanup(s.db.close)
            s.configure(dict.fromkeys(ALL,'model'),True)
            stream='camera';s.interrupt(stream);side='R'; tile=np.ones((32,32,3),np.uint8)
            def expose(seq, state='installed', fast=True, present=True):
                stamp=time.monotonic();s.arrived(stream,seq,stamp,side,False)
                token=s.token(stream,stamp)
                rows=[('R17','model',state,tile)] if present else []
                raw={'R17':dict(reason='',confidence=.99,review=False)} if present else {}
                s.record(token,stream,seq,stamp,side,rows,raw,{'R17'} if fast else None)
                return token,stamp
            for i in range(1,6):
                expose(i)
            self.assertEqual(s.machine['R17']['state'],'unclear')
            token,stamp=expose(6,fast=False)
            self.assertEqual(s.machine['R17']['state'],'installed')
            self.assertNotIn('R17',s.classification_targets(token,stream,side,stamp))
            s.change(dict(action='recheck_hole',mode='binary_pilot',hole='R17',piece=s.piece_id(),
                          revision=s.state['revision'],hole_version=s.hole_version('R17')))
            self.assertFalse(s.classification_targets(token,stream,side,stamp))
            token,stamp=expose(7,'missing',fast=False)
            self.assertIn('R17',s.classification_targets(token,stream,side,stamp))
            expose(8,'missing');expose(9,present=False);expose(10,'missing')
            self.assertNotEqual(s.machine['R17']['state'],'missing')
            expose(11,'missing')
            self.assertEqual(s.machine['R17']['state'],'missing')
            self.assertFalse(s.all_installed())
            self.assertFalse(s.classification_targets(token,'other',side,stamp))
            self.assertFalse(s.classification_targets(token,stream,'L',stamp))
            s.identity_lost(12)
            self.assertFalse(s.classification_targets(token,stream,side,stamp))


if __name__=='__main__':
    unittest.main()
