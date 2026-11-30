import concurrent.futures
import json
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

from acceptance_trial import PhysicalTrial
from continuous_inspection import ALL, ContinuousCollector, ContinuousProgress
from inspection_progress import CATALOG, Conflict, Progress
from station_qualification import check_piece, qualified

ROOT = Path(__file__).resolve().parent
FIX = ROOT/'diagnostics/gripper-front'
BENCH = ROOT/'diagnostics/continuous'
VERSIONS = dict.fromkeys(ALL,'a'*32)
REAL = json.loads((FIX/'jetson-sequences.json').read_bytes())['runs']


class StationFixture:
    """Actual station pictures and pose outputs, with explicitly injected *test* screw votes."""
    def __init__(self, directory, store_factory=ContinuousProgress):
        self.store = store_factory(directory)
        self.collector = ContinuousCollector(self.store,BENCH/'empty-station.png')
        self.seq = 0
        self.clock = time.monotonic()
        self.origins = {}
        self.stream = 'replay'
        self.patch = np.full((32,32,3),120,dtype=np.uint8)

    def feed(self, side, count, *, visible=True, occluded=False, empty=False, repeat=None, code=None):
        filenames = [r for r in REAL['LRL'] if r['side']==side]
        for tick in range(count):
            self.seq += 1
            self.clock += .16
            origin = self.seq if repeat is None else repeat
            self.origins.setdefault(origin,self.clock)
            raw = filenames[tick % len(filenames)]
            jpeg = (FIX/raw['file']).read_bytes()
            if empty:
                jpeg = (BENCH/('empty-8173282.jpg' if tick%2 else 'empty-8173312.jpg')).read_bytes()
            if occluded:
                image = np.full((1280,720,3),(90,125,160),np.uint8)
                jpeg = cv2.imencode('.jpg',image)[1].tobytes()
            points = [dict(id=h,x=x,y=y,origin_seq=origin) for h,x,y in raw['points']] if visible else []
            data = dict(stream=self.stream,seq=self.seq,keyframe=origin if visible else None,
                        side=side if visible else 'U',points=points,width=450,height=800)
            self.collector.observe(data,jpeg,self.clock,dict(self.origins),1)
        return self.store.summary()

    def verify_return(self, side):
        # These fixtures cut directly between separate photographed poses.
        if self.store.phase in ('identity_hold','return_required'):
            data = self.store.summary()
            self.store.change(dict(action='confirm_same_piece',piece=data['piece']['id'],
                                   revision=data['piece']['revision'],mode=data['workflow']['mode']))
            self.feed(side,4)

    def record(self, side, states, count=5):
        for _ in range(count):
            self.seq += 1
            self.clock += .15
            self.store.arrived(self.stream,self.seq,self.clock,side,False)
            self.store.record(self.store.token(self.stream,self.clock), self.stream,self.seq,self.clock,side,
                              [(h,VERSIONS[h],v,self.patch) for h,v in states.items()])

    def confirm(self, *, released=True, missing=None):
        self.store.configure(VERSIONS,released)
        for side in 'LR':
            self.record(side,{h:'missing' if h == missing else 'installed' for h in CATALOG[side]})
        return self.store.summary()


class Cycles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.f = StationFixture(self.tmp.name)
        self.s = self.f.store
        self.addCleanup(self.s.db.close)

    def test_two_independent_starts_and_legacy_actions_rejected(self):
        self.f.feed('L',6,visible=False,empty=True)
        self.f.feed('L',5,repeat=1)
        self.assertIsNone(self.s.state)
        self.f.feed('L',5)
        self.assertEqual(self.s.state['id'],1)
        for a in ('start','finish','installed','retake','confirm_changeover'):
            with self.assertRaises(Conflict):
                self.s.change(dict(action=a,piece=1,hole='L01',revision=self.s.state['revision']))
        self.assertEqual(self.s.summary()['machine'],{})

    def test_orders_occlusion_and_reboot(self):
        self.f.feed('R',6)
        self.f.feed('R',5,visible=False,occluded=True)
        self.f.feed('R',6)
        self.assertEqual(self.s.phase,'identity_hold')
        self.f.verify_return('R')
        self.f.feed('L',6)
        self.f.verify_return('L')
        self.f.feed('R',6)
        self.f.verify_return('R')
        self.assertEqual(self.s.phase,'inspecting')
        self.assertIn('L26',self.s.state['holes'])
        self.assertIn('R03',self.s.state['holes'])
        reopened = ContinuousProgress(self.tmp.name)
        self.addCleanup(reopened.db.close)
        self.assertEqual(reopened.state['holes'],self.s.state['holes'])
        self.assertEqual(reopened.piece_id(),self.s.piece_id())
        self.assertEqual(reopened.summary()['workflow']['phase'],'identity_hold')

    def test_old_manual_photos_never_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            old=Progress(folder)
            old.change({'piece':None,'action':'start'})
            old.save(1,'legacy',50,{h:(0,b'legacy') for h in ALL})
            for h in ALL:
                old.change(dict(piece=1,action='installed',hole=h,revision=1,operator='legacy'))
            old.db.close()
            s=ContinuousProgress(folder)
            try:
                s.configure(VERSIONS,True)
                self.assertEqual((len(s.state['holes']),s.effective(),s.phase),(53,{},'identity_hold'))
            finally:
                s.db.close()

    def test_missing_repair_lock_and_explicit_recheck(self):
        self.f.feed('L',5)
        self.f.confirm(missing='R17')
        self.assertEqual(self.s.phase,'inspecting')
        self.assertEqual(self.s.effective()['R17']['state'],'missing')
        self.f.record('R',{'R17':'unclear'},5)
        self.assertEqual(self.s.effective()['R17']['state'],'missing')
        self.f.record('R',{'R17':'installed'},5)
        self.assertEqual(self.s.phase,'passed')
        locked=dict(self.s.effective()['R17'])
        self.f.record('R',{'R17':'missing'},7)
        self.assertEqual((self.s.phase,self.s.effective()['R17']),('passed',locked))
        token=self.s.token('replay',self.f.clock)
        revision=self.s.state['revision']
        cmd=dict(piece=1,revision=revision,action='recheck_hole',hole='R17',hole_version=self.s.hole_version('R17'))
        self.s.change(cmd)
        self.s.change(cmd)
        self.assertEqual((self.s.phase,self.s.effective()['R17']['state']),('inspecting','unclear'))
        self.assertEqual(sum(m['state']=='installed' for m in self.s.effective().values()),52)
        self.assertFalse(self.s.record(token,'replay',999,self.f.clock,'R',
                         [('R17',VERSIONS['R17'],'installed',self.f.patch)]))
        restarted=ContinuousProgress(self.tmp.name)
        restarted.configure(VERSIONS,True)
        self.assertEqual(restarted.effective()['R17']['state'],'unclear')
        restarted.db.close()
        self.f.record('R',{'R17':'installed'},5)
        before=self.s.effective()['R17']
        self.assertTrue(self.s.evidence(1,'R17',before['photo']).startswith(b'\x89PNG'))
        self.s.configure({h:v for h,v in VERSIONS.items() if h!='R17'},False)
        self.assertNotIn('R17',self.s.effective())
        self.assertEqual(self.s.phase,'inspecting')

    def test_operator_confirmation_is_audited_and_never_releases_without_machine(self):
        self.f.feed('L',5)
        self.f.confirm(missing='R17')
        before = self.s.effective()['R17'].copy()
        cmd = dict(action='confirm_installed',piece=1,hole='R17',evidence=dict(kind='photo',photo=before['photo']),
                   hole_version=self.s.hole_version('R17'),revision=self.s.state['revision'])
        with self.assertRaises(Conflict):
            self.s.change({**cmd,'evidence':dict(kind='photo',photo=before['photo']+1000)})
        with self.assertRaises(Conflict):
            self.s.change({**cmd,'mode':'binary_pilot'})
        with self.assertRaises(Conflict):
            self.s.change({**cmd,'piece':2})
        self.s.identity_lost(self.f.seq)
        with self.assertRaises(Conflict):
            self.s.change(cmd)
        self.f.feed('R',6)
        self.f.verify_return('R')
        self.s.change(cmd)
        self.s.change(cmd)
        self.f.record('R',{'R17':'missing'},5)
        self.assertEqual(self.s.effective()['R17'],before)
        self.assertEqual(self.s.summary()['manual']['R17']['photo'],before['photo'])
        self.assertEqual(self.s.phase,'inspecting')
        self.assertEqual(self.s.db.execute('SELECT verdict,photo FROM reviews').fetchall(),
                         [('operator_installed',before['photo'])])
        reopened = ContinuousProgress(self.tmp.name)
        self.addCleanup(reopened.db.close)
        reopened.configure(VERSIONS,True)
        self.assertEqual(reopened.summary()['manual'],self.s.summary()['manual'])
        reopened.interrupt('restarted')
        reopened.arrived('restarted',1,time.monotonic(),'R',True)
        reopened.change(dict(action='confirm_same_piece',piece=1,revision=reopened.state['revision']))
        reopened.change(dict(action='recheck_hole',piece=1,hole='R17',revision=reopened.state['revision'],
                             hole_version=reopened.hole_version('R17')))
        self.assertFalse(reopened.change(cmd)['manual'])
        self.assertEqual(reopened.effective()['R17']['state'],'unclear')
        self.assertEqual(reopened.db.execute('SELECT verdict,photo FROM reviews ORDER BY id').fetchall(),
                         [('operator_installed',before['photo']),('operator_recheck',before['photo'])])

    def test_operator_can_confirm_a_saved_photo_without_a_machine_verdict(self):
        self.f.feed('L',5)
        photo = self.s.state['holes']['L01']['photo']
        cmd = dict(action='confirm_installed',piece=1,hole='L01',evidence=dict(kind='photo',photo=photo),
                   hole_version=self.s.hole_version('L01'),revision=self.s.state['revision'])
        self.assertEqual(self.s.change(cmd)['manual']['L01']['photo'],photo)
        self.assertFalse(self.s.effective())
        sheet = self.s.change(dict(action='recheck_hole',piece=1,hole='L01',revision=self.s.state['revision'],
                                   hole_version=self.s.hole_version('L01')))
        self.assertNotIn('L01',sheet['manual'])
        self.assertIsNone(sheet['piece']['holes']['L01']['photo'])
        self.assertTrue(self.s.evidence(1,'L01',photo))

    def test_early_removal_blocks_same_looking_replacement(self):
        self.f.feed('L',5)
        self.f.record('L',{'L01':'installed'},1)
        photos=dict(self.s.state['holes'])
        self.f.feed('L',5,visible=False,empty=True)
        self.f.feed('R',6)
        self.f.feed('L',6)
        self.assertEqual(self.s.phase,'return_required')
        self.assertIsNone(self.s.owner)
        self.assertEqual(self.s.state['holes'],photos)
        with self.assertRaises(Conflict):
            self.s.change(dict(action='confirm_changeover',piece=1))

    def test_empty_frame_overrules_old_hole_overlays(self):
        self.f.feed('L',6,empty=True)
        self.assertIsNone(self.s.state)
        self.f.feed('L',5)
        self.f.confirm()
        self.f.feed('L',1,empty=True)
        self.f.feed('L',5)
        self.assertEqual((self.s.state['id'],self.s.phase),(1,'handoff_hold'))

    def test_retry_resume_and_serial_mismatch(self):
        self.f.feed('L',5)
        self.f.feed('L',6,empty=True,visible=False)
        self.f.feed('R',6)
        req=dict(action='confirm_same_piece',piece=1,revision=self.s.state['revision'])
        self.assertTrue(self.s.summary()['workflow']['can_resume'])
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            result=list(pool.map(lambda _:self.s.change(req),range(6)))
        self.assertEqual({r['piece']['id'] for r in result},{1})
        self.f.feed('R',5)
        self.assertEqual((self.s.phase,self.s.side),('inspecting','R'))
        self.s.arrived('replay',100,self.f.clock,'R',False,'SOARM:ONE')
        self.s.arrived('replay',101,self.f.clock,'R',False,'SOARM:TWO')
        self.assertFalse(self.s.can_resume())
        with self.assertRaises(Conflict):
            self.s.change(dict(req,revision=self.s.state['revision']))

    def test_conflicted_legacy_history_is_reopened_once(self):
        self.f.feed('L',5)
        self.s.configure(VERSIONS,True)
        self.f.record('L',{'L17':'installed','L18':'installed'},4)
        self.s.db.execute("DELETE FROM inspection_upgrades")
        source=self.s.machine['L17']
        with self.s.db:
            for frame,state in [(1000,'unclear'),(1001,'installed')]:
                self.s.db.execute('INSERT INTO machine_evidence(piece,hole,model,state,stream,frame,photo,at) '
                                  'VALUES (1,?,?,?,?,?,?,?)',('L17',VERSIONS['L17'],state,'old',frame,source['photo'],'old'))
        reopened=ContinuousProgress(self.tmp.name)
        self.addCleanup(reopened.db.close)
        reopened.configure(VERSIONS,True)
        self.assertEqual([reopened.effective()[h]['state'] for h in ('L17','L18')],['unclear','installed'])
        before=reopened.state['revision']
        reopened._migrate_conflicts()
        self.assertEqual(reopened._read()['revision'],before)
        self.assertTrue(reopened.evidence(1,'L17',source['photo']))

    def test_stream_interruption_pauses_before_reappearance_and_survives_restart(self):
        self.f.feed('R',5)
        self.f.collector.observer.check_gap(self.f.clock+1)
        self.assertEqual((self.s.phase,self.s.owner),('identity_hold',None))
        self.assertFalse(self.s.can_resume())
        reopened=ContinuousProgress(self.tmp.name)
        self.addCleanup(reopened.db.close)
        self.assertEqual(reopened.phase,'identity_hold')

    def test_return_of_original_serial(self):
        self.f.feed('R',4)
        self.s.arrived('replay',10,self.f.clock,'R',False,'SOARM:ONE')
        self.s.departed()
        self.assertFalse(self.s.arrived('replay',11,self.f.clock,'L',False,'SOARM:TWO'))
        self.assertTrue(self.s.arrived('replay',12,self.f.clock,'R',False,'SOARM:ONE'))
        self.assertEqual((self.s.phase,self.s.state['id']),('inspecting',1))

    def test_gate_and_no_old_jobs_on_clear_change(self):
        self.f.feed('R',6)
        self.f.confirm(released=False)
        self.assertEqual(self.s.phase,'inspecting')
        self.s.configure(VERSIONS,True)
        self.assertEqual(self.s.phase,'passed')
        self.f.feed('R',5)
        self.assertEqual(self.s.state['id'],1)
        token=self.s.token(self.f.stream,self.f.clock)
        self.f.feed('R',5,visible=False,empty=True)
        self.assertEqual(self.s.phase,'await_entry')
        self.f.feed('L',1)
        self.assertEqual(self.s.state['id'],1)
        self.f.feed('L',5)
        self.assertEqual((self.s.state['id'],self.s.phase),(2,'inspecting'))
        self.s.record(token,self.f.stream,self.f.seq,self.f.clock,'L',[('L01',VERSIONS['L01'],'installed',self.f.patch)])
        self.assertEqual(self.s.effective(),{})
        self.assertEqual(self.s.db.execute('SELECT finished_by FROM cycles WHERE piece=1').fetchone(),('camera',))

    def test_ambiguous_change_once_and_atomically(self):
        self.f.feed('L',5)
        self.f.confirm()
        self.f.feed('L',6,visible=False,occluded=True)
        # Directly revealed new object without any verified empty frame.
        self.f.feed('R',5)
        self.assertEqual(self.s.phase,'handoff_hold')
        self.assertIsNone(self.s.owner)
        request=dict(action='confirm_changeover',piece=1,revision=self.s.state['revision'])
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            states=list(pool.map(lambda _:self.s.change(request),range(8)))
        self.assertEqual({v['piece']['id'] for v in states},{2})
        self.assertEqual(self.s.db.execute('SELECT count(*) FROM pieces').fetchone(),(2,))
        self.assertFalse(self.s.state['holes'])

    def test_unique_native_frames_and_unknowns(self):
        self.f.feed('R',5)
        self.s.configure(VERSIONS,True)
        t=self.s.token('replay',self.f.clock)
        for _ in range(8):
            self.s.record(t,'replay',90,self.f.clock,'R',[('R03',VERSIONS['R03'],'installed',self.f.patch)])
        self.assertEqual(self.s.effective()['R03']['state'],'unclear')
        for j in range(91,100):
            self.s.record(t,'replay',j,self.f.clock,'R',[('R03','stale-model','installed',self.f.patch)])
        self.assertEqual(self.s.effective()['R03']['state'],'unclear')
        self.assertFalse(qualified(self.tmp.name,VERSIONS))

    def test_service_restart_with_revoked_release_blocks_previous_pass(self):
        self.f.feed('L',4)
        self.f.confirm()
        s=ContinuousProgress(self.tmp.name)
        try:
            s.configure({},False)
            self.assertEqual(s.summary()['workflow']['phase'],'identity_hold')
            self.assertEqual(s.summary()['machine'],{})
            self.assertEqual(s.state['id'],1)
        finally:
            s.db.close()

    def test_final_trials_require_two_truthful_complete_cases(self):
        self.f.feed('L',5)
        self.f.confirm(missing='R17',released=False)
        db=Path(self.tmp.name)/'inspection.sqlite3'
        with self.assertRaises(ValueError):
            PhysicalTrial(self.tmp.name)
        with self.assertRaises(ValueError):
            check_piece(db,1,VERSIONS,'R17')
        with tempfile.TemporaryDirectory() as folder:
            trial=PhysicalTrial(folder)
            try:
                trial.configure({h:v for h,v in VERSIONS.items() if h!='R01'},False)
                self.assertFalse(trial.released)
                trial.configure(VERSIONS,False)
                self.assertTrue(trial.released)
            finally:
                trial.db.close()
        # Isolated fixture now represents the two physical-trial outcomes.
        self.s.db.execute('CREATE TABLE physical_trial(id INTEGER PRIMARY KEY)')
        good,frames=check_piece(db,1,VERSIONS,'R17')
        self.assertEqual(good['installed'],52)
        self.assertTrue(frames)
        with self.assertRaises(ValueError):
            check_piece(db,1,VERSIONS)
        self.assertFalse(qualified(self.tmp.name,{}))
        self.s.configure(VERSIONS,True)
        self.f.record('R',{'R17':'installed'},5)
        self.f.feed('R',5,visible=False,empty=True)
        self.f.feed('L',6)
        self.f.confirm()
        with self.assertRaises(ValueError):
            check_piece(db,2,VERSIONS)
        self.f.feed('L',6,visible=False,empty=True)
        self.f.feed('R',6)
        result,_=check_piece(db,2,VERSIONS)
        self.assertEqual(result['handoff'],'camera')


if __name__ == '__main__':
    unittest.main()
