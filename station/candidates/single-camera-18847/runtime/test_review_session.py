from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from continuous_inspection import ALL, Conflict, ContinuousProgress


class LockedReview(TestCase):
    def test_keeps_r17_proof_across_movement_and_other_missing_holes(self):
        with TemporaryDirectory() as directory, patch('time.monotonic', return_value=10.) as clock:
            store = ContinuousProgress(directory, binary_pilot=True)
            try:
                self.exercise_review(store, clock)
            finally:
                store.db.close()

    def exercise_review(self, store, clock):
        store.configure(dict.fromkeys(ALL, 'model'), True)
        store.interrupt('cam')
        image = np.random.default_rng(17).integers(0,256,(160,120,3),dtype=np.uint8)
        jpeg = cv2.imencode('.jpg',image)[1].tobytes()
        patch_image = image[64:96,36:84]

        def frame(seq, holes, vote=None, side='R'):
            stamp = clock.return_value = 10 + seq/8
            store.arrived('cam',seq,stamp,side,False)
            if vote:
                store.record(store.token('cam',stamp),'cam',seq,stamp,side,
                             [(vote,'model','missing',patch_image)],{vote:dict(confidence=.99)},None if seq in (1,6) else {vote})
            coords = [dict(id=h,x=x,y=79.5) for h,x in holes]
            store.cache_preview(dict(side=side,stream='cam',seq=seq,keyframe=seq,width=120,height=160,
                                     points=coords),jpeg,stamp,{seq:stamp})
            return store.summary()['workflow']['review']

        for i in range(1,6):
            first = frame(i,[('R17',59.5)],'R17')
        self.assertEqual(first['hole'],'R17')
        old_image = store.review_image(first['snapshot']).crop
        self.assertIsNotNone(old_image)
        current = first
        for i in range(6,36):
            last = current
            current = frame(i,[('R22',70.5)] + ([('R17',38.5)] if i%3==0 else []),
                            'R22' if i<12 else None)
            self.assertEqual((current['id'],current['hole']),(first['id'],'R17'))
            self.assertEqual(current['frame'],i if i%3==0 else last['frame'])
        self.assertNotEqual(first['snapshot'],current['snapshot'])
        self.assertNotEqual(old_image,store.review_image(current['snapshot']).crop)

        def request(review,hole):
            return dict(action='confirm_installed',piece=1,mode='binary_pilot',hole=hole,
                        revision=store.state['revision'],hole_version='review/'+review['snapshot'],
                        evidence=dict(kind='review_snapshot',task=review['id'],snapshot=review['snapshot']))

        # A valid image the operator still sees remains usable after newer
        # frames arrive. Stale follow-ups and another hole cannot use it.
        proof = request(first,'R17')
        store.pause_observations()
        self.assertEqual(store.summary()['workflow']['review']['id'],first['id'])
        with self.assertRaises(Conflict):
            store.change(proof)
        store.arrived('cam',35,clock.return_value,'R',False)
        with self.assertRaises(Conflict):
            store.change(request(first,'R22'))
        stored = store.change(proof)['manual']['R17']
        self.assertEqual(stored['frame'],first['frame'])
        self.assertEqual(store.evidence(1,'R17',stored['photo']),old_image)
        self.assertEqual(store.change(proof)['manual']['R17']['photo'],stored['photo'])

        current = store.change(dict(action='next_review',task=first['id'],piece=1,mode='binary_pilot',
                                    revision=store.state['revision']))['workflow']['review']
        self.assertEqual(current['hole'],'R22')
        frame(36,[('R22',70.5)])
        second = frame(37,[('R22',70.5)])
        reread = store.change(dict(action='retake_review',task=second['id'],snapshot=second['snapshot'],piece=1,mode='binary_pilot',
                                   revision=store.state['revision']))['workflow']['review']
        self.assertEqual(reread['id'],second['id'])
        self.assertIsNone(reread['snapshot'])
        with self.assertRaises(Conflict):
            store.change(request(second,'R22'))
        frame(38,[('R22',70.5)])
        third = frame(39,[('R22',70.5)])
        self.assertNotEqual(third['snapshot'],second['snapshot'])
        frame(81,[('R22',70.5)])
        with self.assertRaises(Conflict):
            store.change(request(third,'R22'))
        self.assertEqual(store.summary()['workflow']['review']['id'],third['id'])
        frame(82,[('L20',59.5)],side='L')
        self.assertIsNone(store.review_image(third['snapshot']))
        with self.assertRaises(Conflict):
            store.change(request(third,'R22'))
