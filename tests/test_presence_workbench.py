import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

import presence_runs as runs
import presence_samples as samples
import presence_workbench as work


class WorkbenchTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root/'samples.sqlite3'
        work.reconcile(self.db)
        image = np.full((2560,1440,3),165,np.uint8)
        points = []
        for i,hole in enumerate(('R17','R03','R09')):
            x = 200+i*160
            cv2.circle(image,(x,300),14,(45,45,45),3)
            points.append(dict(id=hole,x=x,y=300,method='model',group='g'))
        points.append(dict(id='R04',x=1,y=1,method='reference',group='g'))
        self.raw = cv2.imencode('.png',image)[1].tobytes()
        self.meta = dict(seq='901',width=1440,height=2560,side='R',points=points)
        self.request = dict(request_id='unique-frame-901',round='同一摆放')

    def take(self):
        return work.capture(self.db,self.request,lambda:(self.raw,self.meta,'v-test'))

    def test_capture_retry_no_location_and_snapshot(self):
        with ThreadPoolExecutor(2) as pool:
            first,second = list(pool.map(lambda _:self.take(),range(2)))
        self.assertEqual(first,second)
        self.assertEqual(first['count'],3)
        self.assertEqual(len(first['points']),4)
        image_file=self.root/'补采原图'/first['batch']/first['file']
        self.assertEqual(image_file.read_bytes(),self.raw)
        with self.assertRaises(work.Conflict):
            work.capture(self.db,dict(self.request,round='另一次'),lambda: self.fail('unexpected acquisition'))
        with closing(samples.connect(self.db)) as db:
            self.assertEqual(work.summary(db)['uncroppable'],1)
            rows=list(db.execute('SELECT '+work.META+' '+work.SAMPLE_ROWS+
                                 'WHERE s.png IS NOT NULL ORDER BY s.hole'))
        for row,code in zip(rows,work.CLASSES):
            original=work.crop_path(self.root,row,'')
            pixels=original.read_bytes()
            receipt=work.label(self.db,row['id'],0,code)
            self.assertEqual(receipt['revision'],1)
            self.assertFalse(original.exists())
            self.assertEqual(work.crop_path(self.root,row,code).read_bytes(),pixels)
            with self.assertRaises(work.Conflict):
                work.label(self.db,row['id'],0,'')
        counts,_=runs.snapshot(self.db,self.root/'snapshot')
        self.assertEqual(counts['train'],dict.fromkeys(work.CLASSES,1))
        work.label(self.db,rows[0]['id'],1,'')
        with ZipFile(self.root/'snapshot/dataset.zip') as z:
            manifest=json.loads(z.read('manifest.json'))
            snap=next(r for r in manifest['samples'] if r['id']==rows[0]['id'])
            self.assertEqual(snap['label'],'installed')
            self.assertEqual(z.read('crops/'+snap['id']+'.png'),work.crop_path(self.root,rows[0],'').read_bytes())
        misplaced=work.crop_path(self.root,rows[0],'missing')
        work.crop_path(self.root,rows[0],'').replace(misplaced)
        work.reconcile(self.db)
        self.assertFalse(misplaced.exists())
        self.assertTrue(work.crop_path(self.root,rows[0],'').exists())
        empty=work.capture(self.db,dict(self.request,request_id='new-frame-902'),
                           lambda:(self.raw,dict(self.meta,seq='902',points=[]),'v-test'))
        self.assertEqual(empty['count'],0)
        self.assertTrue((self.root/'补采原图'/empty['batch']/empty['file']).is_file())

    def test_split_keeps_aliases_and_all_three_train_classes(self):
        def row(batch,label,pixel,session=None):
            return dict(batch=batch,label=label,pixel_sha=pixel,session=session or batch)
        rows=[row('a',k,'original',samples.SEED_SESSION) for k in work.CLASSES]
        rows.extend([row('b','missing','original'),row('c','unclear','c'),row('d','installed','d'),
                     row('e','installed','e','d')])
        sets=runs.split_groups(rows)
        self.assertEqual(sets['a'],sets['b'])
        self.assertEqual(sets['a'],'train')
        self.assertEqual(sets['d'],sets['e'])
        self.assertEqual(set(sets.values()),{'train','validation','test'})
        with self.assertRaisesRegex(ValueError,'未安装'):
            runs.split_groups([row('x','installed','x'),row('y','unclear','y')])


if __name__=='__main__':
    unittest.main()
