from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from continuous_inspection import ALL, ContinuousProgress
from station_scene import StationObserver


class StationaryFace(TestCase):
    def run_scene(self, bridge, directory):
        root = Path(directory)
        empty = np.zeros((512, 288, 3), np.uint8)
        cv2.imwrite(str(root/'empty.png'), cv2.resize(empty, (144, 256)))
        arm = empty.copy()
        cv2.rectangle(arm,(66,65),(205,425),(230,230,230),-1)
        cv2.line(arm,(68,95),(198,395),(90,90,90),6)
        jpg = cv2.imencode('.jpg', arm)[1].tobytes()
        store = ContinuousProgress(root/'state',binary_pilot=True)
        self.addCleanup(store.db.close)
        store.configure(dict.fromkeys(ALL,'known'),True)
        observer = StationObserver(store,root/'empty.png',stationary_bridge=bridge)
        seq = 0
        def observe(stamp, side='R', *, visual=False, jpeg=jpg):
            nonlocal seq
            seq += 1
            now.return_value = stamp
            coords = [dict(id=side+str(i).zfill(2),x=200+i*24,y=400) for i in (13,14,15)] if side in ('L','R') else []
            observer.observe(dict(seq=str(seq),stream='cam',side=side,points=coords,
                                  keyframe=str(seq) if coords else None,preview_only=visual),
                             jpeg,stamp,{seq:stamp})
        with patch('time.monotonic',return_value=10.) as now:
            store.since = 10.
            observe(10.)
            observe(10.18)
            self.assertEqual(store.side,'R')
            first_owner = store.token('cam',10.18)
            self.assertIsNotNone(first_owner)
            outcomes = []
            for t in (10.30,10.99,11.68,12.37):
                observe(t,'R')
                token = store.token('cam',t)
                for dt in (.17,.34,.51,.61):
                    observe(t+dt,'R' if dt==.51 else 'U',visual=dt==.51)
                    if bridge:
                        self.assertEqual(store.token('cam',t+dt),first_owner)
                row = [('R13','known','installed',arm[90:120,90:120])]
                outcomes.append(store.record(token,'cam',seq,t,'R',row,{'R13':dict(confidence=.99)}))
            state=store.machine.get('R13',{}).get('state')
            if bridge:
                self.assertEqual(Counter(outcomes),{True:4})
                self.assertEqual(state,'installed')
                self.assertEqual(store.summary()['workflow']['face']['side'],'R')
                for i in range(16):
                    obs_time=13.10+i*.17
                    observe(obs_time,'U')
                    self.assertEqual(store.token('cam',obs_time),first_owner)
                observe(15.83,'L')
                self.assertIsNone(store.token('cam',15.83))
                observe(16.01,'L')
                self.assertEqual(store.summary()['workflow']['face']['side'],'L')
                self.assertNotEqual(store.token('cam',16.01),first_owner)
                # Empty bench invalidates the writer immediately.
                observe(16.19,'U',jpeg=cv2.imencode('.jpg',empty)[1].tobytes())
                self.assertIsNone(store.token('cam',16.19))
            else:
                self.assertEqual(Counter(outcomes),{False:4})
                self.assertIsNone(state)

    def test_identical_foreground_retains_verified_side_without_promoting_display_anchors(self):
        for bridge in (False,True):
            with self.subTest(bridge=bridge), TemporaryDirectory() as d:
                self.run_scene(bridge,d)
