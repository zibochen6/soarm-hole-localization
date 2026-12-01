import tempfile
from unittest import TestCase
from unittest.mock import patch
import cv2
import numpy as np
from continuous_inspection import ALL, Conflict, ContinuousProgress

class FieldPace(TestCase):
    def test_guidance_is_owned_fresh_and_referenced_to_its_actual_frame(self):
        with tempfile.TemporaryDirectory() as folder, patch('time.monotonic',return_value=10.) as clock:
            store=ContinuousProgress(folder,binary_pilot=True)
            self.addCleanup(store.db.close)
            store.configure(dict.fromkeys(ALL,'model'),True);store.interrupt('cam')
            def observe(seq,stamp,side,vote,h):
                clock.return_value=stamp
                store.arrived('cam',seq,stamp,side,False)
                token=store.token('cam',stamp)
                row=dict(confidence=.98,review=vote=='unclear',reason='孔口过曝' if vote=='unclear' else '')
                self.assertTrue(store.record(token,'cam',seq,stamp,side,[(h,'model',vote,np.zeros((30,30,3),np.uint8))],
                                             {h:row},{h}))
                return token
            observe(1,10,'L','unclear','L21');observe(2,13.1,'L','unclear','L21')
            g=store.summary()['workflow']['guidance']
            self.assertEqual((g['hole'],g['reason'],g['seq'],g['stream']),('L21','孔口过曝','2','cam'))
            observe(3,13.2,'L','unclear','L20')
            self.assertEqual(store.summary()['workflow']['guidance']['seq'],'2')
            clock.return_value=16.2
            self.assertIsNone(store.guidance())
            observe(4,16.3,'R','unclear','R01')
            self.assertIsNone(store.guidance())
    def test_out_of_selection_or_previous_epoch_cannot_supply_evidence(self):
        with tempfile.TemporaryDirectory() as folder, patch('time.monotonic',return_value=1.) as clock:
            store=ContinuousProgress(folder,binary_pilot=True); self.addCleanup(store.db.close)
            store.configure(dict.fromkeys(ALL,'v'),True);store.interrupt('s')
            tile=np.zeros((30,30,3),np.uint8)
            for i in range(1,6):
                t=clock.return_value=1+i/10;store.arrived('s',i,t,'L',False);token=store.token('s',t)
                store.record(token,'s',i,t,'L',[('L21','v','installed',tile)],{'L21':dict(confidence=.99)}, {'L20'})
            self.assertNotIn('L21',store.machine)
            for i in range(6,10):
                t=clock.return_value=1+i/10;store.arrived('s',i,t,'L',False)
                store.record(token,'s',i,t,'L',[('L21','v','installed',tile)],{'L21':dict(confidence=.99)})
            self.assertEqual(store.stable_commits['L21']['seq'],'9')
            self.assertEqual(store.stable_commits['L21']['photo'],store.machine['L21']['photo'])
            store.interrupt('new')
            self.assertNotEqual(store.timing_owner,(store.owner,store.epoch))

    def test_held_preview_uses_exact_crop_and_expires(self):
        with tempfile.TemporaryDirectory() as folder, patch('time.monotonic',return_value=10.) as clock:
            store = ContinuousProgress(folder,binary_pilot=True)
            self.addCleanup(store.db.close)
            store.configure(dict.fromkeys(ALL,'model'),True)
            store.interrupt('cam')
            self.assertTrue(store.arrived('cam',1,10.,'L',False))
            image = np.random.default_rng(22).integers(0,256,(160,120,3),dtype=np.uint8)
            jpeg = cv2.imencode('.jpg',image)[1]
            meta = dict(side='L',stream='cam',seq=1,keyframe=1,width=120,height=160,
                        points=[dict(id=h,x=59.5,y=79.5) for h in ('L17','L19')])
            store.cache_preview(meta,jpeg.tobytes(),10.,{1:10.})
            def confirm(hole):
                return store.change(dict(action='confirm_installed',piece=1,mode='binary_pilot',
                    revision=store.state['revision'],hole=hole,hole_version=store.hole_version(hole),
                    evidence=dict(kind='frame',stream='cam',frame=1,crop=[36,64,48,32])))
            clock.return_value = 14.
            store.arrived('cam',2,14.,'L',False)
            proof = confirm('L17')['manual']['L17']
            self.assertEqual(proof['frame'],1)
            crop = np.frombuffer(store.evidence(1,'L17',proof['photo']), dtype=np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(crop,1),cv2.imdecode(jpeg,1)[64:96,36:84])
            clock.return_value = 15.1
            with self.assertRaises(Conflict):
                confirm('L19')
            self.assertNotIn('L19',store.manual)
