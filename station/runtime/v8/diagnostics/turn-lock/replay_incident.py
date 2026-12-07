"""Compare the original four native contradictory observations in isolated databases."""
import argparse
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from continuous_inspection import ALL, ContinuousProgress
from binary_trial import BinaryTrial
from presence_pixels import cnn_inputs

def old_class(path):
    spec=importlib.util.spec_from_file_location('old_incident',path/'continuous_inspection.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.ContinuousProgress

def run(store_type, source, model):
    frame=9564609
    holes=['L17','L18','L19','L21']
    with tempfile.TemporaryDirectory() as tmp:
        s=store_type(tmp,binary_pilot=True)
        stream=source.execute('SELECT stream FROM machine_evidence WHERE frame=? LIMIT 1',(frame,)).fetchone()[0]
        s.interrupt(stream)
        s.arrived(stream,frame-1,time.monotonic(),'L',False)
        inputs=[];detail={}
        for h in holes:
            before=source.execute('SELECT e.id,e.model,e.state,e.stream,e.frame,e.photo,e.at,p.jpeg '
              'FROM machine_evidence e JOIN photos p ON p.id=e.photo WHERE e.hole=? AND e.frame<? ORDER BY e.id DESC LIMIT 1',(h,frame)).fetchone()
            eid,version,state,ss,seq,photo,at,raw=before
            assert state=='installed'
            s.db.execute('INSERT INTO photos VALUES (?,?,?,?,?,?)',(photo,1,h,ss,seq,raw))
            s.db.execute('INSERT INTO machine_evidence VALUES (?,?,?,?,?,?,?,?,?)',(eid,1,h,version,state,ss,seq,photo,at))
            raw,oldstate=source.execute('SELECT p.jpeg,e.state FROM machine_evidence e JOIN photos p ON p.id=e.photo WHERE e.hole=? AND e.frame=?',(h,frame)).fetchone()
            patch=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            model.net.setInput(cnn_inputs([patch]));scores=model.net.forward()[0]
            vote=model.config['classes'][scores.argmax()]
            assert oldstate=='unclear' and vote=='missing' and scores.max()>=.80
            inputs.append((h,version,vote,patch));detail[h]=dict(confidence=float(scores.max()),review=False,reason='')
        s.db.commit();s._load();s.configure(dict.fromkeys(ALL,model.version),True)
        prev={h:s.machine[h].copy() for h in holes}
        stamp=time.monotonic();s.arrived(stream,frame,stamp,'L',False)
        s.record(s.token(stream,stamp),stream,frame,stamp,'L',inputs,detail)
        result={h:dict(before=prev[h]['state'],after=s.machine[h]['state'],same_photo=prev[h]['photo']==s.machine[h]['photo'],
                       score=round(detail[h]['confidence'],4)) for h in holes}
        s.db.close()
        return result

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('backup',type=Path);args.add_argument('old_source',type=Path);params=args.parse_args()
    model=BinaryTrial(ROOT.parent/'soarm-presence-binary/20261126-first')
    with closing(sqlite3.connect(params.backup.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        result={key:run(cls,db,model) for key,cls in [('before',old_class(params.old_source)),('after',ContinuousProgress)]}
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'inspection.sqlite3';shutil.copyfile(params.backup,dest)
            s=ContinuousProgress(tmp,binary_pilot=True);s.configure(dict.fromkeys(ALL,model.version),True)
            result['migration']=dict(piece=s.piece_id(),reopened=sorted(h for h,m in s.machine.items() if m.get('reason','').startswith('历史')),
                                    photos=s.db.execute('select count(*) from photos').fetchone()[0],
                                    original_photos=db.execute('select count(*) from photos').fetchone()[0],
                                    history=s.db.execute('select count(*) from machine_evidence').fetchone()[0])
            s.db.close()
    assert all(x['after']=='unclear' for x in result['before'].values())
    assert all(x['same_photo'] and x['after']=='installed' for x in result['after'].values())
    print(result)
    (HERE/'incident-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
