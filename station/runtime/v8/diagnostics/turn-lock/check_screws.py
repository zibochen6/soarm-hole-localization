"""Score retained native hole crops. Acquisition time and ground truth stay separate from model output."""
import json
from pathlib import Path
import sys

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from binary_trial import BinaryTrial
from presence_pixels import cnn_inputs


def score(model, hole, path, quality=''):
    crop=cv2.imread(str(path));model.net.setInput(cnn_inputs([crop]))
    probs=model.net.forward()[0]
    raw=model.config['classes'][int(probs.argmax())]
    reason=quality or model.views.reason(hole,crop,raw)
    confidence=float(probs.max())
    return dict(frame=path.name.split('-')[0], raw=raw, confidence=round(confidence,5),
                vote='unclear' if reason or confidence<model.config['review_below'] else raw,reason=reason)


if __name__=='__main__':
    model=BinaryTrial(ROOT.parent/'soarm-presence-binary/20261126-first')
    rows={}
    for hole in ('R17','R26','L20'):
        runs=[]
        for path in sorted((HERE/'native').glob('*-'+hole+'.png')):
            meta=json.loads(path.with_name(path.name.split('-')[0]+'.json').read_bytes())
            p=next(p for p in meta['points'] if p['id']==hole)
            runs.append(score(model,hole,path,p['quality']))
        rows[hole]=runs
        print(hole,len(runs),{v:sum(x['vote']==v for x in runs) for v in ('installed','missing','unclear')})
    old=ROOT/'diagnostics/binary-pilot'
    rows['L20_known_empty_calibration']=score(model,'L20',old/'L20-evidence.png')
    rows['L20_repaired_held_out_native']=score(model,'L20',old/'post-repair/L20-native-crop.png')
    rows['field_truth']=json.loads((old/'field-replay.json').read_bytes())['faces']['R']['results']
    rows['truth_note']='操作员在本次右翻左后确认 L20 已装。R17、R26 的已知实物状态来自 11 月 26 日的独立右面实拍。'
    assert rows['L20_repaired_held_out_native']['vote']=='unclear'
    assert rows['field_truth']['R17']['votes']==['missing']*5
    assert rows['L20'] and sum(x['vote']=='installed' for x in rows['L20'])>=4
    assert all(x['vote']!='missing' for x in rows['R26'])
    (HERE/'screw-results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
