from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from continuous_inspection import ALL, CATALOG, Conflict, ContinuousProgress


class LockedReview(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        clock = patch('time.monotonic', return_value=10.)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.store = ContinuousProgress(directory.name, binary_pilot=True)
        self.addCleanup(self.store.db.close)
        self.store.configure(dict.fromkeys(ALL, 'model'), True)
        self.store.interrupt('cam')
        image = np.random.default_rng(17).integers(0,256,(160,120,3),dtype=np.uint8)
        self.jpeg = cv2.imencode('.jpg',image)[1].tobytes()
        self.patch = image[64:96,36:84]

    def frame(self, seq, holes=(), votes=None, side='R'):
        stamp = self.clock.return_value = 10 + seq/8
        store = self.store
        store.arrived('cam',seq,stamp,side,False)
        if votes:
            store.record(store.token('cam',stamp),'cam',seq,stamp,side,
                         [(h,'model',v,self.patch) for h,v in votes.items()],
                         {h:dict(confidence=.99) for h in votes})
        if holes:
            coords = [dict(id=h,x=x,y=79.5) for h,x in holes]
            store.cache_preview(dict(side=side,stream='cam',seq=seq,keyframe=seq,width=120,height=160,
                                     points=coords),self.jpeg,stamp,{seq:stamp})
        return store.summary()['workflow']['review']

    def request(self, review, hole):
        return dict(action='confirm_installed',piece=1,mode='binary_pilot',hole=hole,
                    revision=self.store.state['revision'],hole_version='review/'+review['snapshot'],
                    evidence=dict(kind='review_snapshot',task=review['id'],snapshot=review['snapshot']))

    def test_keeps_r17_proof_across_movement_and_advances_after_confirmation(self):
        store = self.store
        for i in range(1,6):
            first = self.frame(i,[('R17',59.5)],{'R17':'missing'})
        self.assertEqual(first['hole'],'R17')
        old_image = store.review_image(first['snapshot']).crop
        current = first
        for i in range(6,36):
            last = current
            current = self.frame(i,[('R22',70.5)] + ([('R17',38.5)] if i%3==0 else []),
                                 {'R22':'missing'} if i<12 else None)
            self.assertEqual((current['id'],current['hole']),(first['id'],'R17'))
            self.assertEqual(current['frame'],i if i%3==0 else last['frame'])
        self.assertNotEqual(first['snapshot'],current['snapshot'])
        self.assertNotEqual(old_image,store.review_image(current['snapshot']).crop)

        proof = self.request(first,'R17')
        store.pause_observations()
        self.assertEqual(store.summary()['workflow']['review']['id'],first['id'])
        with self.assertRaises(Conflict):
            store.change(proof)
        store.arrived('cam',35,self.clock.return_value,'R',False)
        with self.assertRaises(Conflict):
            store.change(self.request(first,'R22'))
        result = store.change(proof)
        stored = result['manual']['R17']
        self.assertEqual(stored['frame'],first['frame'])
        self.assertEqual(store.evidence(1,'R17',stored['photo']),old_image)
        current = result['workflow']['review']
        self.assertEqual(current['hole'],'R22')
        self.assertIsNone(current['snapshot'])
        self.assertIsNone(store.review_image(first['snapshot']))
        duplicate = store.change(proof)
        self.assertEqual(duplicate['manual']['R17']['photo'],stored['photo'])
        self.assertEqual(duplicate['workflow']['review']['id'],current['id'])

        self.frame(36,[('R22',70.5)])
        second = self.frame(37,[('R22',70.5)])
        self.assertIsNotNone(second['snapshot'])
        expired = self.frame(81)
        self.assertEqual(expired['id'],second['id'])
        self.assertIsNone(expired['snapshot'])
        with self.assertRaises(Conflict):
            store.change(self.request(second,'R22'))
        fresh = self.frame(82,[('R22',70.5)])
        self.assertNotEqual(fresh['snapshot'],second['snapshot'])
        self.assertIsNone(self.frame(83,[('L20',59.5)],side='L'))
        self.assertIsNone(store.review_image(fresh['snapshot']))
        with self.assertRaises(Conflict):
            store.change(self.request(fresh,'R22'))

    def test_machine_resolution_advances_before_next_closeup_exists(self):
        for i in range(1,6):
            first = self.frame(i,[('R02',59.5)],{'R02':'missing'})
        self.assertEqual(first['hole'],'R02')
        for i in range(6,11):
            same = self.frame(i,[('R17',59.5)],{'R17':'missing'})
            self.assertEqual(first['id'],same['id'])
        for i in range(11,15):
            current = self.frame(i,votes={'R02':'installed'})
        self.assertEqual(current['hole'],'R17')
        self.assertIsNone(current['snapshot'])
        self.assertIsNone(self.store.review_image(first['snapshot']))
        with self.assertRaises(Conflict):
            self.store.change(self.request(first,'R17'))
        self.frame(15,[('R17',59.5)])
        current = self.frame(16,[('R17',59.5)])
        self.assertIsNotNone(current['snapshot'])
        self.assertIn('R17',self.store.change(self.request(current,'R17'))['manual'])

    def prepare_last_hole(self):
        for i in range(1,5):
            self.frame(i,votes=dict.fromkeys(CATALOG['L'],'installed'),side='L')
        for i in range(5,10):
            votes = dict.fromkeys(set(CATALOG['R'])-{'R17'},'installed')
            votes['R17'] = 'missing'
            review = self.frame(i,[('R17',59.5)],votes)
        self.assertEqual(review['hole'],'R17')
        self.assertIsNotNone(review['snapshot'])
        return review

    def assert_pass_without_review(self, review, result):
        self.assertEqual(result['workflow']['phase'],'passed')
        self.assertIsNone(result['workflow']['review'])
        self.assertIsNone(self.store.review_image(review['snapshot']))
        self.assertIsNone(self.frame(15,[('R17',59.5)]))
        self.assertIsNone(self.store.review)

    def test_last_manual_confirmation_clears_review_on_pass(self):
        review = self.prepare_last_hole()
        result = self.store.change(self.request(review,'R17'))
        self.assert_pass_without_review(review,result)

    def test_last_machine_confirmation_clears_review_on_pass(self):
        review = self.prepare_last_hole()
        for i in range(10,15):
            self.frame(i,votes={'R17':'installed'})
        self.assert_pass_without_review(review,self.store.summary())
