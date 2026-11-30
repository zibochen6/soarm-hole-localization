import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from continuous_inspection import ALL, ContinuousCollector, ContinuousProgress
from inspection_progress import Conflict


class WorkstationRepairs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.s = ContinuousProgress(self.folder,binary_pilot=True)
        self.addCleanup(self.s.db.close)
        self.s.configure(dict.fromkeys(ALL,'test-model'),True)
        self.s.interrupt('test-camera')
        self.frame = 0
        self.tile = np.full((32,32,3),80,np.uint8)
        self.advance()

    def advance(self):
        self.frame += 1
        self.stamp = time.monotonic()
        self.s.arrived('test-camera',self.frame,self.stamp,'R',False)

    def votes(self, hole, vote, count, reason=''):
        for _ in range(count):
            self.advance()
            self.s.record(self.s.token('test-camera',self.stamp),'test-camera',self.frame,self.stamp,'R',
                          [(hole,'test-model',vote,self.tile)],{hole:dict(reason=reason,confidence=.99)})

    def cmd(self, action, hole=None, evidence=None):
        req = dict(piece=1,mode='binary_pilot',action=action,revision=self.s.state['revision'])
        if hole:
            req.update(hole=hole,hole_version=self.s.hole_version(hole))
        if evidence:
            req['evidence'] = evidence
        return req

    def test_recheck_conflicts_only_on_target_and_preserves_history(self):
        self.votes('R01','installed',4)
        original = self.s.machine['R01']['photo']
        cmd = self.cmd('recheck_hole','R01')
        self.votes('R02','installed',4)
        self.assertNotEqual(cmd['revision'],self.s.state['revision'])
        self.s.change(cmd)
        self.s.change(cmd)
        self.assertEqual(self.s.db.execute("SELECT COUNT(*) FROM reviews WHERE verdict='operator_recheck'").fetchone(),(1,))
        self.assertIsNotNone(self.s.evidence(1,'R01',original))
        with self.assertRaises(Conflict):
            self.s.change(self.cmd('confirm_installed','R01',dict(kind='photo',photo=original)))
        stale = self.cmd('confirm_installed','R01',dict(kind='photo',photo=original))
        self.votes('R01','missing',4)
        with self.assertRaises(Conflict):
            self.s.change(stale)
        evidence = dict(kind='photo',photo=self.s.machine['R01']['photo'])
        self.assertEqual(self.s.change(self.cmd('confirm_installed','R01',evidence))['manual']['R01']['photo'],evidence['photo'])

    def test_quality_reason_moves_on_second_distinct_frame_only(self):
        self.votes('R01','unclear',5,'孔口过曝')
        old = self.s.machine['R01'].copy()
        self.votes('R01','unclear',1,'孔内阴影过重')
        self.assertEqual(old,self.s.machine['R01'])
        self.votes('R01','unclear',1,'孔口过曝')
        self.votes('R01','unclear',2,'孔内阴影过重')
        new = self.s.machine['R01'].copy()
        self.assertEqual((new['frame'],new['reason']),(self.frame,'孔内阴影过重'))
        self.assertNotEqual(old['photo'],new['photo'])
        self.votes('R01','unclear',8,'孔内阴影过重')
        self.assertEqual(new,self.s.machine['R01'])
        self.assertTrue(self.s.evidence(1,'R01',old['photo']))

    def test_reset_rollback_during_action_insert_and_commit(self):
        self.votes('R01','installed',4)
        old = self.s.summary()
        self.s.db.execute("CREATE TEMP TRIGGER reject_action BEFORE INSERT ON inspection_actions BEGIN SELECT RAISE(ABORT,'test failure'); END")
        cmd = self.cmd('trial_reset')
        with self.assertRaises(sqlite3.Error):
            self.s.change(cmd)
        self.assertEqual((self.s.state,self.s.phase),(old['piece'],'inspecting'))
        self.s.db.execute('DROP TRIGGER reject_action')
        self.s.db.execute('PRAGMA foreign_keys=ON')
        self.s.db.executescript('CREATE TEMP TABLE parent(id INTEGER PRIMARY KEY); '
                                'CREATE TEMP TABLE child(id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED); '
                                'CREATE TEMP TRIGGER reject_commit AFTER INSERT ON inspection_actions BEGIN INSERT INTO child VALUES(1); END;')
        with self.assertRaises(sqlite3.IntegrityError):
            self.s.change(cmd)
        self.assertEqual(self.s.summary()['piece'],old['piece'])
        self.assertEqual(self.s.summary()['machine'],old['machine'])
        self.assertEqual(self.s.db.execute('SELECT id,ended FROM pieces').fetchall(),[(1,None)])
        self.s.db.execute('DROP TRIGGER reject_commit')
        for _ in range(2):
            self.assertEqual(self.s.change(cmd)['piece']['id'],2)
        self.assertEqual(self.s.db.execute('SELECT count(*) FROM inspection_actions').fetchone(),(1,))

    def test_locked_gap_is_visible_and_collector_recovers_without_camera_frames(self):
        self.s.db.execute('PRAGMA busy_timeout=25')
        collector = ContinuousCollector(self.s,self.folder/'no-reference.png')
        collector.observer.last_sample = time.monotonic()-1
        stream = SimpleNamespace(stop=threading.Event(),changed=threading.Condition(),compatible=None)
        db = sqlite3.connect(self.folder/'inspection.sqlite3')
        self.addCleanup(db.close)
        db.execute('BEGIN IMMEDIATE')
        thread = threading.Thread(target=collector.run,args=(stream,),daemon=True)
        thread.start()
        try:
            self.assertTrue(self.s.recording_paused.wait(2))
            self.assertTrue(self.s.summary()['workflow']['recording_paused'])
            self.assertIsNone(self.s.token('test-camera',time.monotonic()))
            db.rollback()
            limit=time.monotonic()+3
            while self.s.recording_paused.is_set() and time.monotonic()<limit:
                time.sleep(.01)
            self.assertTrue(thread.is_alive())
            self.assertFalse(self.s.summary()['workflow']['recording_paused'])
            self.assertEqual(self.s.phase,'identity_hold')
        finally:
            db.rollback()
            stream.stop.set()
            with stream.changed:
                stream.changed.notify_all()
            thread.join(2)

    def test_cold_start_requires_identity_before_writing(self):
        self.votes('R01','installed',4)
        recovered = ContinuousProgress(self.folder,binary_pilot=True)
        self.addCleanup(recovered.db.close)
        recovered.configure(dict.fromkeys(ALL,'test-model'),True)
        recovered.interrupt('new-camera')
        self.assertFalse(recovered.arrived('new-camera',1,time.monotonic(),'R',False))
        self.assertIsNone(recovered.token('new-camera',time.monotonic()))
        req=dict(mode='binary_pilot',piece=1,action='confirm_same_piece',revision=recovered.state['revision'])
        recovered.change(req)
        self.assertTrue(recovered.arrived('new-camera',2,time.monotonic(),'R',False))
        self.assertEqual(recovered.owner,1)

    def test_cold_start_resumes_known_serial_only_on_a_match(self):
        self.assertTrue(self.s.arrived('test-camera',self.frame,time.monotonic(),'R',False,'serial-A'))
        self.assertEqual(self.s.serial,'serial-A')
        recovered=ContinuousProgress(self.folder,binary_pilot=True)
        self.addCleanup(recovered.db.close)
        recovered.interrupt('after-boot')
        self.assertFalse(recovered.arrived('after-boot',1,time.monotonic(),'R',True,'serial-B'))
        self.assertFalse(recovered.can_resume())
        self.assertTrue(recovered.arrived('after-boot',2,time.monotonic(),'R',True,'serial-A'))
        self.assertEqual(recovered.owner,1)

    def test_legacy_confirmation_is_rejected_and_expired_frame_cannot_be_saved(self):
        self.votes('R01','missing',4)
        photo=self.s.machine['R01']['photo']
        with self.assertRaisesRegex(Conflict,'刷新'):
            self.s.change(dict(action='confirm_installed',piece=1,mode='binary_pilot',hole='R01',photo=photo,
                               review=0,revision=self.s.state['revision']))
        meta=dict(side='R',stream='test-camera',seq=self.frame,keyframe=self.frame,width=120,height=160,
                  points=[dict(id='R01',x=59.5,y=79.5)])
        self.s.cache_preview(meta,b'unused',self.stamp,{self.frame:self.stamp})
        req=self.cmd('confirm_installed','R01',dict(kind='frame',stream='test-camera',frame=self.frame,crop=[36,64,48,32]))
        with patch('continuous_inspection.time.monotonic',return_value=self.stamp+2.1), self.assertRaises(Conflict):
            self.s.change(req)
        self.assertEqual(self.s.manual,{})

    def test_live_confirmation_archives_exact_frame_and_crop(self):
        self.votes('R01','missing',4)
        original = self.s.machine['R01']['photo']
        self.advance()
        image = np.random.default_rng(22).integers(0,256,(160,120,3),dtype=np.uint8)
        jpeg = cv2.imencode('.jpg',image)[1].tobytes()
        image = cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
        meta=dict(side='R',stream='test-camera',seq=self.frame,keyframe=self.frame,width=120,height=160,
                  points=[dict(id='R01',x=59.5,y=79.5)])
        self.s.cache_preview(meta,jpeg,self.stamp,{self.frame:self.stamp})
        proof=dict(kind='frame',stream='test-camera',frame=self.frame,crop=[36,64,48,32])
        for invalid in ({'frame':self.frame-1},{'stream':'old-camera'},{'crop':[5,5,48,32]}):
            with self.assertRaises(Conflict):
                self.s.change(self.cmd('confirm_installed','R01',{**proof,**invalid}))
        cmd = self.cmd('confirm_installed','R01',proof)
        self.s.change(cmd)
        saved = self.s.change(cmd)['manual']['R01']
        self.assertEqual(saved['frame'],self.frame)
        self.assertNotEqual(saved['photo'],original)
        buf = self.s.evidence(1,'R01',saved['photo'])
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(buf,np.uint8),1),image[64:96,36:84])
        self.s.change(self.cmd('recheck_hole','R01'))
        with self.assertRaises(Conflict):
            self.s.change(self.cmd('confirm_installed','R01',proof))
