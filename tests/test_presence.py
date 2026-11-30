import io
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

import presence_model
import presence_review
import presence_samples as samples
import presence_station as station
from presence_audit import audit
from inspection_references import ReferenceConflict


class PresenceTest(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.db=self.root/'samples.db'
        self.manifest=self.root/'manifest.json'
        self.manifest.write_text(json.dumps(dict(specimen='arm-x',batch='session-x',id='session-01',
                                                items=[dict(file='arm.png')])))
        self.frame=dict(file='arm.png',number=1,width=180,height=160,groups=[dict(points=[
            dict(id='R17',xy=[55,55],visibility=2,source='manual'),
            dict(id='R03',xy=[102,55],visibility=2,source='manual'),
            dict(id='R09',xy=[2,1],visibility=1,source='manual')])])
        self.labels=self.root/'frames.json'
        self.image=np.full((160,180,3),190,np.uint8)
        for x in (55,102):
            cv2.circle(self.image,(x,55),12,(25,25,25),-1)
        self.assertTrue(cv2.imwrite(str(self.root/'arm.png'),self.image))

    def sync(self):
        self.labels.write_text(json.dumps([self.frame]))
        return samples.import_batch(self.db,self.manifest,self.labels,self.root,{'R17'})

    def test_batch_truth_blind_export_and_revision(self):
        self.assertEqual(self.sync()['updated'],1)
        self.assertEqual(self.sync()['updated'],0)
        with sqlite3.connect(self.db) as db:
            db.row_factory=sqlite3.Row
            blind=presence_review.Handler.queue(db,{'blind':'1'})
            self.assertEqual(blind['total'],2)
            self.assertEqual(set(blind['rows'][0]),{'id','revision'})
            db.execute("update samples set vote=truth,reviewed_at='fixture' where visibility=2")
            with io.BytesIO() as stream:
                samples.export(db,stream)
                archive=self.root/'samples.zip'
                archive.write_bytes(stream.getvalue())
                with ZipFile(archive) as z:
                    self.assertEqual(len([n for n in z.namelist() if n.endswith('.png')]),2)
                training,provenance=presence_model.photos([archive,archive])
                self.assertCountEqual([label for _,label in training],[0,1])
                self.assertEqual(provenance['specimens'],['arm-x'])
            db.commit()
        self.frame['groups'][0]['points'][0]['xy'][0]+=1
        self.sync()
        with sqlite3.connect(self.db) as db:
            self.assertEqual(dict(db.execute('SELECT hole,vote FROM samples'))['R17'],'')
            self.assertEqual(dict(db.execute('SELECT hole,vote FROM samples'))['R03'],'installed')
        with self.assertRaises(ValueError):
            samples.import_batch(self.db,self.manifest,self.labels,self.root,set())

    def test_xany_duplicate_rolls_back(self):
        self.sync()
        source=self.root/'annotations'
        source.mkdir()
        data=dict(imagePath='../images/arm.png',imageWidth=180,imageHeight=160,
                  shapes=[dict(label='R17',shape_type='point',points=[[55,55]],group_id=1)])
        path=source/'arm.json'
        path.write_text(json.dumps(data))
        result=samples.import_batch(self.db,self.manifest,source,self.root,{'R17'})
        self.assertEqual(result['updated'],1)
        data['shapes']*=2
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'重号'):
            samples.import_batch(self.db,self.manifest,source,self.root,{'R17'})
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM samples').fetchone()[0],1)

    def test_provisional_hole_and_independent_split(self):
        manifest=json.loads(self.manifest.read_text())
        manifest.update(id=samples.SEED_SESSION,split='validation')
        self.manifest.write_text(json.dumps(manifest))
        self.frame['groups'][0]['points'][1]['id']='L25'
        self.sync()
        with samples.connect(self.db) as db:
            db.execute("update samples set vote='installed' where hole='L25'")
            row=db.execute("select * from samples where hole='L25'").fetchone()
            self.assertEqual((row['truth'],samples.use_label(row)),('unknown',''))
            gap=next(r for r in samples.gaps(db) if r['hole']=='L25')
            self.assertEqual((gap['unknown'],gap['awaiting_truth'],gap['mismatch']),(1,1,0))
        manifest.update(batch='another',split='train')
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'同一实物'):
            self.sync()

    def test_manual_photo_carries_per_hole_truth_and_is_retryable(self):
        spec=dict(name='试检',holes=[dict(id='R17',physical='R17',part='连杆',guide='转动')])
        locator=SimpleNamespace(slots={'1':{'name':'R_G05','slots':['R17']}})
        s=station.Station(self.root,spec,dict(version='test',profile=dict(groups=[])),locator)
        s.frozen['fixture']=(monotonic()+60,123,self.image)
        data=dict(token='fixture',hole='R17',actual='missing',batch='demo',specimen='arm-x',xy=[55,55],blocked=True)
        self.assertEqual(s.save_photo(data),s.save_photo(data))
        with self.assertRaisesRegex(ValueError,'状态已变化'):
            s.save_photo(dict(data,actual='installed'))
        path=self.root/'manual/demo/manifest.json'
        self.assertEqual(samples.import_batch(self.db,path,path,path.parent/'images',None)['frames'],1)
        with sqlite3.connect(self.db) as db:
            db.row_factory=sqlite3.Row
            row=db.execute('SELECT * FROM samples').fetchone()
            self.assertEqual((row['truth'],samples.use_label(row)),('missing','blocked'))
            self.assertFalse(presence_review.Handler.queue(db,{'blind':'1'})['rows'])

    def test_workpiece_rejects_stale_frames_conflicts_and_tracks_manual_repair(self):
        spec=dict(name='试检',holes=[dict(id='R17',physical='R17',part='连杆',guide='转动')])
        active=dict(version='test',profile={'groups':[{'holes':[{'id':'R17','state':'required'}]}]})
        locator=SimpleNamespace(slots={'1':{'name':'R_G05','slots':['R17']}})
        s=station.Station(self.root,spec,active,locator)
        s.model=SimpleNamespace(thresholds={'R17':(.1,.9)},digest='fixture-model')
        piece=s.act(dict(action='start',piece=None))
        seq=0
        def frames(score,count=5,reason='',start=None):
            nonlocal seq
            at=monotonic()-.5 if start is None else start
            for i in range(count):
                seq+=1
                item=dict(score=score,center=(55.,55.),quality={},diameter=24.,reason=reason,patch=self.image[:24,:24])
                with s.condition:
                    s.accept(dict(at=at+i*.001,seq=seq,holes={'R17':item}))
        frames(.99,start=monotonic()-8)
        frames(.99,reason='遮挡')
        self.assertEqual(s.store.current()['installed'],0)
        frames(.99,start=monotonic()-.40)
        self.assertEqual(s.store.current()['installed'],1)
        frames(.01,start=monotonic()-.30)
        self.assertEqual(s.store.current()['holes']['R17']['status'],'conflict')
        event=s.store.current()['holes']['R17']['event']
        s.act(dict(action='rescan',piece=piece['id'],hole='R17',event=event))
        event=s.store.current()['holes']['R17']['event']
        s.act(dict(action='physical',piece=piece['id'],hole='R17',event=event,state='installed',operator='fixture'))
        report=s.report(piece['id'])
        self.assertTrue(report['passed'])
        self.assertEqual((report['physical_checks'],report['rescans'],report['first_view_camera_installed']),(1,1,0))
        (self.root/'report.json').write_text(json.dumps(report))
        cases=self.root/'cases.json'
        cases.write_text(json.dumps([dict(report='report.json',missing=['R17'],
                                    missing_after_event={str(report['guidance'][0]['event']):[]})]))
        results=audit(cases)
        self.assertEqual((results['missing_green_events'],results['wrong_releases'],results['mean_rescans']),(1,1,1))
        s.act(dict(action='start',piece=piece['id']))
        with self.assertRaises(ReferenceConflict):
            s.act(dict(action='physical',piece=piece['id'],hole='R17',state='installed',operator='fixture'))
        self.assertEqual(s.report(piece['id'])['physical_checks'],1)
        self.assertEqual(s.store.current()['installed'],0)


if __name__=='__main__':
    unittest.main()
