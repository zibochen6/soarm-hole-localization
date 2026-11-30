"""Regression checks for the candidate ledger, asynchronous votes and physical handoffs."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

import cv2
import numpy as np

from binary_trial import BinaryTrial
from continuous_inspection import ALL, ContinuousProgress
from inspection_progress import CATALOG, Conflict
from test_continuous_inspection import FIX, REAL, StationFixture


ROOT = Path(__file__).resolve().parent
VERSION = '7' * 64


class BinaryPilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.f = StationFixture(self.temp.name, lambda d: ContinuousProgress(d, binary_pilot=True))
        self.store = self.f.store
        self.addCleanup(self.store.db.close)
        self.model = object.__new__(BinaryTrial)
        self.model.version = VERSION
        self.store.configure(dict.fromkeys(ALL, VERSION), True)

    def submit(self, side, states, count=1, review=False):
        for _ in range(count):
            self.f.seq += 1
            self.f.clock += .18
            self.store.arrived('replay', self.f.seq, self.f.clock, side, False)
            details = {h: dict(state=v, review=review, confidence=.97,
                               reason='孔缘或尺寸不清' if review else '') for h,v in states.items()}
            patches = dict.fromkeys(states, self.f.patch)
            self.store.record(self.store.token('replay', self.f.clock), 'replay', self.f.seq, self.f.clock,
                              side, self.model.observations(details, patches), details)

    def test_review_does_not_count_and_exact_evidence_survives_restart(self):
        self.f.feed('L', 5)
        self.submit('L', {'L20':'missing'}, 5, review=True)
        self.assertEqual(self.store.machine['L20']['state'], 'unclear')
        self.assertEqual(self.store.machine['L20']['reason'], '孔缘或尺寸不清')
        self.submit('L', {'L09':'installed'}, 3)
        self.assertEqual(self.store.machine['L09']['state'], 'unclear')
        self.submit('L', {'L09':'installed'})
        result = self.store.summary()
        row = result['machine']['L09']
        self.assertEqual((row['state'], row['confidence'], row['frame']), ('installed', .97, self.f.seq))
        encoded = self.store.evidence(1, 'L09', row['photo'])
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(encoded,np.uint8),1), self.f.patch)
        self.assertFalse(result['workflow']['released'])
        self.assertEqual(result['workflow']['approved'], [])
        reopened = ContinuousProgress(self.temp.name, binary_pilot=True)
        try:
            reopened.configure(dict.fromkeys(ALL, VERSION), True)
            self.assertEqual(reopened.summary()['machine'], result['machine'])
        finally:
            reopened.db.close()

    def test_ownership_checked_at_capture_and_again_after_inference(self):
        self.f.feed('L', 5)
        stamp = self.f.clock
        token = self.store.token('replay', stamp)
        self.store.arrived('replay', self.f.seq + 15, stamp + .9, 'L', False)
        data = {'L01':dict(state='installed',confidence=.96,review=False,reason='')}
        rows = self.model.observations(data, {'L01':self.f.patch})
        self.assertTrue(self.store.record(token,'replay',self.f.seq,stamp,'L',rows,data))
        self.store.arrived('replay', self.f.seq + 25, stamp + 1.2, 'R', False)
        self.assertFalse(self.store.record(token,'replay',self.f.seq+1,stamp+.1,'L',rows,data))
        self.assertIsNone(self.store.token('replay', stamp))
        self.assertEqual(self.store.machine['L01']['state'], 'unclear')

    def test_debug_owner_invalidated_by_side_change_or_identity_loss(self):
        self.f.feed('R',5)
        stamp = self.f.clock
        token = self.store.token('replay', stamp)
        before = self.store.summary()
        self.assertEqual(self.store.debug_owner_since(token,'replay','R',stamp), self.store.owner_since)
        self.assertEqual(before, self.store.summary())
        self.store.arrived('replay', self.f.seq+1, stamp+.5, 'L', False)
        self.store.arrived('replay', self.f.seq+2, stamp+.6, 'R', False)
        self.assertIsNone(self.store.debug_owner_since(token,'replay','R',stamp))
        current = self.store.token('replay',stamp+.6)
        self.assertIsNotNone(self.store.debug_owner_since(current,'replay','R',stamp+.6))
        self.store.identity_lost(self.f.seq+3)
        self.assertIsNone(self.store.debug_owner_since(current,'replay','R',stamp+.6))

    def test_trial_reset_archives_evidence_and_reacquires_same_stationary_arm(self):
        self.f.feed('R', 5)
        request = dict(action='trial_reset', piece=1, mode='binary_pilot', revision=self.store.state['revision'])
        self.submit('R', {'R17':'missing', 'R22':'installed'}, 5)
        result = self.store.summary()
        photo = result['machine']['R17']['photo']
        original = self.store.evidence(1,'R17',photo)
        self.store.change(dict(action='confirm_installed', piece=1, mode='binary_pilot',
                              revision=result['piece']['revision'], hole='R17', hole_version=result['hole_versions']['R17'],
                              evidence=dict(kind='photo',photo=photo)))
        previous_token = self.store.token('replay',self.f.clock)
        reset = self.store.change(request)
        self.assertEqual((reset['piece']['id'],reset['piece']['holes'],reset['machine'],reset['manual']), (2,{},{},{}))
        self.assertEqual(reset['workflow']['phase'], 'trial_ready')
        self.assertFalse(reset['workflow']['released'])
        self.assertEqual(self.store.change(request)['piece']['id'], 2)
        self.assertEqual(self.store.change(dict(request,revision=request['revision']+1))['piece']['id'], 2)
        self.assertEqual(self.store.db.execute('SELECT successor,finished_by FROM cycles WHERE piece=1').fetchone(),
                         (2,'trial_reset'))
        self.assertEqual(self.store.evidence(1,'R17',photo), original)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM reviews WHERE piece=1').fetchone(), (1,))
        self.assertFalse(self.store.record(previous_token,'replay',self.f.seq,self.f.clock,'R',[]))
        self.assertFalse(self.store.arrived('replay',self.f.seq+1,self.store.since-.001,'R',False))
        self.f.feed('R', 5)
        self.assertEqual(self.store.token('replay',self.f.clock)[0], 2)
        self.assertEqual(self.store.summary()['workflow']['active_side'], 'R')
        self.submit('R', {'R17':'missing'}, 5)
        self.assertEqual(self.store.summary()['machine']['R17']['state'], 'missing')
        reopened = ContinuousProgress(self.temp.name, binary_pilot=True)
        try:
            self.assertEqual(reopened.piece_id(), 2)
            self.assertEqual(reopened.evidence(1,'R17',photo), original)
        finally:
            reopened.db.close()

    def test_empty_bench_and_occlusion_before_first_entry_do_not_block_new_trial(self):
        self.f.feed('L', 5)
        self.submit('L', {'L09':'installed'}, 5)
        self.store.change(dict(action='trial_reset', piece=1, mode='binary_pilot', revision=self.store.state['revision']))
        restarted = ContinuousProgress(self.temp.name, binary_pilot=True)
        try:
            self.assertTrue(restarted.awaiting_trial_entry(2))
            self.assertEqual(restarted.phase,'trial_ready')
        finally:
            restarted.db.close()
        starts=[]
        self.f.collector.on_trial_entry=lambda meta, jpeg, stamp, origins, generation: starts.append(
            (self.store.piece_id(),meta['seq'],stamp))
        self.f.clock += 2
        self.f.feed('L', 6, visible=False, empty=True)
        self.f.feed('L', 6, visible=False, occluded=True)
        self.f.clock += 1
        self.f.collector.observer.check_gap(self.f.clock)
        self.assertEqual(self.store.phase,'trial_ready')
        self.assertEqual(self.store.summary()['piece']['holes'],{})
        self.assertFalse(self.store.summary()['workflow']['can_resume'])
        self.f.feed('L', 1)
        self.assertIsNone(self.store.token('replay',self.f.clock))
        self.f.feed('L', 1)
        self.assertEqual(self.store.phase,'inspecting')
        self.assertEqual(self.store.token('replay',self.f.clock)[0],2)
        self.f.feed('L', 3)
        self.assertEqual(len(starts),1)
        self.assertEqual(starts[0][0],2)
        self.assertGreaterEqual(starts[0][2],self.store.since)
        self.assertEqual(self.store.summary()['machine'],{})
        self.submit('L', {'L09':'installed'},5)
        self.f.feed('L', 6, visible=False, empty=True)
        self.assertEqual(self.store.phase,'return_required')

    def test_unconfirmed_trial_reopens_same_round_after_entry_and_interruption(self):
        self.f.feed('R',5)
        self.store.change(dict(action='trial_reset',piece=1,mode='binary_pilot',revision=self.store.state['revision']))
        self.f.feed('R',5)
        self.assertEqual(self.store.phase,'inspecting')
        self.submit('R', {'R17':'installed'})
        old=self.store.summary()['machine']['R17']
        old_token=self.store.token('replay',self.f.clock)
        self.assertEqual(old['state'],'unclear')
        pending=self.store.evidence(2,'R17',old['photo'])
        self.f.feed('R',6,visible=False,empty=True)
        self.assertEqual(self.store.phase,'trial_ready')
        self.assertEqual(self.store.piece_id(),2)
        self.assertEqual(self.store.summary()['machine'],{})
        self.assertEqual(self.store.summary()['piece']['holes'],{})
        self.assertFalse(self.store.summary()['workflow']['can_resume'])
        self.assertEqual(self.store.evidence(2,'R17',old['photo']),pending)
        self.assertFalse(self.store.record(old_token,'replay',self.f.seq,self.f.clock,'R',[]))
        starts = []
        self.f.collector.on_trial_entry = lambda meta, jpeg, stamp, origins, generation: starts.append(meta['seq'])
        self.f.feed('R',1)
        self.assertEqual(self.store.phase,'trial_ready')
        self.assertEqual(starts,[])
        self.f.feed('R',1)
        self.assertEqual(self.store.phase,'inspecting')
        self.assertEqual(starts,[self.f.seq])
        self.assertEqual(self.store.token('replay',self.f.clock)[0],2)
        self.submit('R', {'R17':'installed'},3)
        self.assertEqual(self.store.machine['R17']['state'],'unclear')
        self.submit('R', {'R17':'installed'})
        self.assertEqual(self.store.machine['R17']['state'],'installed')
        self.store.identity_lost(self.f.seq+1)
        self.assertEqual(self.store.phase,'identity_hold')

    def test_startup_recovers_legacy_trial_hold_but_keeps_serial_guard(self):
        self.f.feed('L',5)
        self.store.change(dict(action='trial_reset',piece=1,mode='binary_pilot',revision=self.store.state['revision']))
        self.f.feed('L',5)
        self.submit('L', {'L09':'installed'})
        with self.store.db:
            self.store._phase('identity_hold')  # Saved by the earlier implementation.
        reopened=ContinuousProgress(self.temp.name,binary_pilot=True)
        try:
            self.assertEqual(reopened.piece_id(),2)
            self.assertEqual(reopened.phase,'trial_ready')
            self.assertEqual(reopened.machine,{})
        finally:
            reopened.db.close()
        self.store._load()
        self.f.feed('L',5)
        self.f.clock += .18
        self.assertTrue(self.store.arrived('replay',self.f.seq+1,self.f.clock,'L',False,code='SOARM:002'))
        self.store.identity_lost(self.f.seq+2)
        self.assertEqual(self.store.phase,'identity_hold')

    def test_trial_reset_cannot_close_a_formal_cycle(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = StationFixture(directory)
            try:
                before = fixture.feed('R', 5)
                with self.assertRaisesRegex(Conflict, '只有试运行'):
                    fixture.store.change(dict(action='trial_reset', piece=1, revision=before['piece']['revision']))
                self.assertEqual(fixture.store.summary(), before)
            finally:
                fixture.store.db.close()

    def test_missed_localizations_count_in_the_five_frame_window(self):
        self.f.feed('L', 5)
        self.submit('L', {'L09':'installed'}, 3)
        self.submit('L', {'L01':'installed'}, 2)
        self.submit('L', {'L09':'installed'})
        self.assertEqual(self.store.machine['L09']['state'], 'unclear')
        self.submit('L', {'L09':'installed'}, 3)
        self.assertEqual(self.store.machine['L09']['state'], 'installed')

    def test_missing_repair_and_two_types_of_handoff(self):
        self.f.feed('R',5)
        self.submit('R', {h:'missing' if h=='R17' else 'installed' for h in CATALOG['R']}, 5)
        self.f.feed('L',5)
        self.f.verify_return('L')
        self.submit('L', dict.fromkeys(CATALOG['L'],'installed'), 5)
        self.assertEqual(self.store.phase, 'inspecting')
        self.assertEqual(sum(m['state']=='installed' for m in self.store.effective().values()),52)
        self.f.feed('R',5)
        self.f.verify_return('R')
        self.submit('R', {'R17':'installed'}, 5)
        self.assertEqual(self.store.phase, 'passed')
        self.submit('R', {'R17':'missing'})
        self.assertEqual((self.store.phase,self.store.machine['R17']['state']),('passed','installed'))
        self.submit('R', {'R17':'installed'}, 5)
        self.f.feed('R',5,visible=False,empty=True)
        self.f.feed('L',6)
        self.assertEqual((self.store.piece_id(),self.store.effective()),(2,{}))
        self.submit('L', dict.fromkeys(CATALOG['L'],'installed'), 5)
        self.f.feed('R',6)
        self.f.verify_return('R')
        self.submit('R', dict.fromkeys(CATALOG['R'],'installed'), 5)
        token = self.store.token(self.f.stream, self.f.clock)
        self.f.feed('R',6,visible=False,occluded=True)
        held = self.store.summary()
        self.assertTrue(held['workflow']['auto_handoff'])
        self.f.feed('L',1)
        self.assertEqual(self.store.piece_id(), 2)
        self.f.feed('L',5)
        self.assertEqual((self.store.piece_id(),self.store.phase,self.store.effective(),self.store.manual),
                         (3,'inspecting',{},{}))
        self.assertFalse(self.store.record(token,self.f.stream,self.f.seq,self.f.clock,'R',[]))
        action = dict(action='confirm_changeover',piece=2,revision=held['piece']['revision'])
        with self.assertRaises(Conflict):
            self.store.change(action)
        self.assertEqual(self.store.change({**action, 'mode':'binary_pilot'})['piece']['id'], 3)
        self.assertEqual(self.store.db.execute('SELECT finished_by FROM cycles WHERE successor IS NOT NULL '
                                              'ORDER BY piece').fetchall(),[('camera',),('camera_reentry',)])

    def finish_visible_trial(self):
        for side in 'LR':
            self.f.feed(side,6)
            self.f.verify_return(side)
            for _ in range(5):
                self.f.feed(side,1)
                self.submit(side, dict.fromkeys(CATALOG[side], 'installed'))
        self.assertEqual(self.store.phase, 'passed')

    def test_same_pose_without_departure_and_single_bad_frame_keep_pass(self):
        self.finish_visible_trial()
        self.f.feed('R',1,visible=False,empty=True)
        self.f.feed('R',8)
        self.f.feed('R',3,visible=False)
        self.f.feed('R',8)
        self.assertEqual((self.store.piece_id(),self.store.phase), (1,'passed'))

    def test_unstable_entry_repeated_origin_and_incomplete_piece(self):
        self.finish_visible_trial()
        self.f.feed('R',6,visible=False,occluded=True)
        boundary = self.f.seq
        self.f.feed('R',4,repeat=boundary)
        self.f.feed('L',1)
        self.f.feed('R',1)
        self.f.feed('L',1)
        self.assertEqual((self.store.piece_id(), self.store.phase), (1,'handoff_hold'))
        self.f.feed('R',6)
        self.assertEqual((self.store.piece_id(), self.store.phase), (2,'inspecting'))
        self.submit('R', {'R17':'missing'}, 5)
        self.f.feed('R',6,visible=False,occluded=True)
        self.f.feed('L',8)
        self.assertEqual(self.store.piece_id(), 2)
        self.assertFalse(self.store.summary()['workflow']['auto_handoff'])
        self.assertEqual(self.store.effective()['R17']['state'], 'missing')

    def test_transport_gap_is_not_a_camera_observed_exit(self):
        self.finish_visible_trial()
        self.f.collector.observer.check_gap(self.f.clock+1)
        self.f.clock += 1
        self.f.feed('R',8)
        held=self.store.summary()
        self.assertEqual((self.store.piece_id(), self.store.phase, held['workflow']['auto_handoff']),
                         (1,'handoff_hold',False))
        self.f.feed('R',5,empty=True,visible=False)
        self.f.feed('L',6)
        self.assertEqual((self.store.piece_id(),self.store.phase), (2,'inspecting'))

    def test_jumping_hole_positions_do_not_start_a_new_round(self):
        self.finish_visible_trial()
        self.f.feed('R',6,visible=False,occluded=True)
        row=next(r for r in REAL['LRL'] if r['side']=='R')
        jpeg=(FIX/row['file']).read_bytes()
        for offset in (0,20,0,20,0,20):
            self.f.seq+=1
            self.f.clock+=.16
            points=[dict(id=h,x=x+offset,y=y) for h,x,y in row['points']]
            meta=dict(stream=self.f.stream,seq=self.f.seq,keyframe=self.f.seq,side='R',points=points,
                      width=450,height=800)
            self.f.collector.observe(meta,jpeg,self.f.clock,{self.f.seq:self.f.clock},1)
        self.assertEqual((self.store.piece_id(), self.store.phase), (1,'handoff_hold'))
        self.f.feed('R',6)
        self.assertEqual((self.store.piece_id(), self.store.phase), (2,'inspecting'))

    def test_failed_archive_retries_once_from_fresh_camera_frames(self):
        self.finish_visible_trial()
        self.f.feed('R',6,visible=False,occluded=True)
        self.store.db.execute("CREATE TEMP TRIGGER archive_failure BEFORE UPDATE OF successor ON cycles "
                              "BEGIN SELECT RAISE(ABORT,'archive failed'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.f.feed('R',6)
        self.assertEqual(self.store.db.execute('SELECT id,ended FROM pieces').fetchall(), [(1,None)])
        self.assertTrue(self.store.recording_paused.is_set())
        self.store.db.execute('DROP TRIGGER archive_failure')
        self.f.collector._tick(self.f.clock)
        self.f.feed('R',1)
        self.assertEqual(self.store.piece_id(),1)
        self.f.feed('R',8)
        self.assertEqual(self.store.db.execute('SELECT successor,finished_by FROM cycles ORDER BY piece').fetchall(),
                         [(2,'camera_reentry'),(None,None)])

    def test_tagged_handoff_can_still_be_confirmed_by_operator(self):
        self.finish_visible_trial()
        self.store.arrived(self.f.stream,self.f.seq,self.f.clock,'R',False,'SOARM:tagged')
        self.f.feed('R',6,visible=False,occluded=True)
        self.f.feed('L',6)
        held=self.store.summary()
        self.assertEqual((self.store.piece_id(), self.store.phase, held['workflow']['auto_handoff']),
                         (1,'handoff_hold',False))
        request=dict(action='confirm_changeover', mode='binary_pilot', piece=1, revision=held['piece']['revision'])
        self.assertEqual(self.store.change(request)['piece']['id'], 2)

    def test_pilot_and_formal_databases_reject_each_other(self):
        with self.assertRaises(ValueError):
            ContinuousProgress(self.temp.name)
        with tempfile.TemporaryDirectory() as formal:
            ContinuousProgress(formal).db.close()
            with self.assertRaises(ValueError):
                ContinuousProgress(formal,binary_pilot=True)

    def test_motion_resets_unconfirmed_votes_and_first_frame_is_quiet(self):
        self.f.feed('R',5)
        for i,x in enumerate([10.,20.,30.,40.,50.,50.,50.,50.,50.]):
            self.f.clock += .18
            self.store.arrived('replay',100+i,self.f.clock,'R',False)
            raw={'R17':dict(x=x,y=30.,state='missing',review=False,confidence=.95,reason='')}
            rows=self.model.observations(raw,{'R17':self.f.patch})
            self.store.record(self.store.token('replay',self.f.clock),'replay',100+i,self.f.clock,'R',rows,raw)
            if i < 8:
                self.assertEqual(self.store.machine['R17']['state'],'unclear')
                self.assertEqual(self.store.machine['R17']['reason'],'正在收集更多清晰原帧')
        self.assertEqual(self.store.machine['R17']['state'],'missing')

    def test_model_and_preview_share_identical_native_crops(self):
        root = ROOT / 'binary-candidate'
        if not root.exists():
            root = ROOT.parent / 'soarm-presence-binary/20261126-first'
        model = BinaryTrial(root)
        native = REAL['LRL'][0]
        image = cv2.imread(str(FIX/native['file']))
        points = [dict(id=h,x=x,y=y) for h,x,y in native['points']]
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        holes,patches = model.predict(image,gray,points,native['side'])
        preview = model.preview(image,native['side'],holes)
        self.assertEqual(preview['model'],model.version)
        self.assertEqual(len(patches),7)
        for hole, version, vote, patch in model.observations(holes,patches):
            self.assertIs(patch,patches[hole])
            self.assertEqual(version,model.version)
            info=preview['holes'][hole]
            self.assertAlmostEqual(info['installed']+info['missing'],1.,places=5)
            self.assertEqual(info['confidence'],max(info['installed'],info['missing']))
            self.assertEqual(vote,'unclear' if info['reason'] or info['confidence']<.80 else info['state'])
        ambiguous,_ = model.predict(image,gray,[points[0],points[0]],native['side'])
        self.assertFalse(ambiguous)


if __name__ == '__main__':
    unittest.main()
