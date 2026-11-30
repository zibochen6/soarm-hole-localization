import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import field_trial as study
import view_study

class Tools(unittest.TestCase):
    def test_paired_gate_requires_truth_correct_defect_no_false_green_and_speed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'study';study.prepare(root)
            self.assertFalse(study.report(root)['acceptance'])
            audit=study.read_csv(root/'协调员真值.csv');truth={a['specimen']:a['assigned'] for a in audit}
            for a in audit:a.update(verified=a['assigned'],truth_inspector='observer',identity_inspector='audit')
            study.save_csv(root/'协调员真值.csv',study.AUDIT,audit)
            ledger=dict(mode='binary_pilot',integrity='ok',pieces={})
            schedule=study.read_csv(root/'工序.csv')
            for t in schedule:
                code=t['specimen']; expected=truth[code];piece=int(code[1:]);system=t['method']=='system'
                outcome='pass' if expected=='pass' else 'missing'
                record=dict(**t,name=t['operator'],outcome=outcome,observed_hole=expected,seconds=6 if system else 10)
                if system:
                    record.update(piece=piece,feedback_s=2,rescans=0,interventions=0,review_holes=0)
                    ledger['pieces'][str(piece)]=dict(observations=53,models=[study.VERSION],photo_links_ok=True,
                            repeated_exposures=False,machine_green=[],manual_green=[],passed=outcome=='pass')
                study.receipt(root,t).write_text(json.dumps(record))
            snap=root/'ledger.json';snap.write_text(json.dumps(ledger))
            self.assertFalse(study.report(root,snap)['acceptance'])
            visits=[dict(stream='s',piece=int(code[1:]),side=side,active_from=10.,
                         first_verified_frame=dict(at='10.00000',seq='20'),
                         milestones=dict(first_stable=dict(at=12.)),
                         marks=[dict(at=12.,commit_at=11.88)])
                    for code,hole in truth.items() if hole=='pass' for side in 'LR']
            screen=root/'screen.json';screen.write_text(json.dumps(dict(visits=visits)))
            self.assertTrue(study.report(root,snap,[screen])['acceptance'])
            for v in visits:v['marks'][0]['commit_at']=11.4
            screen.write_text(json.dumps(dict(visits=visits)))
            self.assertFalse(study.report(root,snap,[screen])['acceptance'])
            for v in visits:v['marks'][0]['commit_at']=11.88
            screen.write_text(json.dumps(dict(visits=visits)))
            empty=next(a for a in audit if a['assigned']!='pass')
            ledger['pieces'][str(int(empty['specimen'][1:]))]['machine_green']=[empty['assigned']]
            snap.write_text(json.dumps(ledger))
            self.assertFalse(study.report(root,snap,[screen])['acceptance'])
            ledger['pieces'][str(int(empty['specimen'][1:]))]['machine_green']=[]
            snap.write_text(json.dumps(ledger))
            t=next(t for t in schedule if t['method']=='system');path=study.receipt(root,t);r=json.loads(path.read_text())
            r['outcome']='review';path.write_text(json.dumps(r))
            self.assertFalse(study.report(root,snap,[screen])['acceptance'])
            path.unlink()
            self.assertEqual(study.report(root,snap)['unpaired_or_unverified'],1)
    def test_optics_compares_identical_cases_and_blocks_false_green(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'views.csv';view_study.prepare(p)
            self.assertIsNone(view_study.compare(p)['recommended'])
            rows=study.read_csv(p)
            for r in rows:r.update(specimen=r['case'],witnessed_by='tech',ever_green=str(int(r['truth']=='installed')),
                    tail_s={'A':'3','B':'2','C':'1'}[r['setting']],human_readable='1',manual_center_correct='1',auto_center_correct='1')
            study.save_csv(p,view_study.FIELDS,rows)
            self.assertEqual(view_study.compare(p)['recommended'],'C')
            next(r for r in rows if r['truth']=='missing' and r['setting']=='C')['ever_green']='1'
            study.save_csv(p,view_study.FIELDS,rows)
            self.assertEqual(view_study.compare(p)['recommended'],'B')

if __name__=='__main__':unittest.main()
