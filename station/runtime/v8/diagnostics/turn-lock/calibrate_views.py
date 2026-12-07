"""Rebuild the pixel references from physically labelled crops, without the new turn clips."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from screw_view_quality import descriptor, similarity

if __name__ == '__main__':
    candidates = ROOT.parent/'soarm-presence-binary/20261126-first'
    with zipfile.ZipFile(candidates/'dataset.zip') as archive:
        samples=json.loads(archive.read('manifest.json'))['samples']
        excluded=json.loads((candidates/'excluded.json').read_text())
        omitted=set(excluded)
        def gallery(hole):
            rows=[r for r in samples if r['hole']==hole and r.get('label')=='installed' and r['id'] not in omitted]
            crops=[descriptor(cv2.imdecode(np.frombuffer(archive.read('crops/'+r['file']),np.uint8),1)) for r in rows]
            return rows,crops
        rows, positives=gallery('L20')
        empty=descriptor(cv2.imread(str(ROOT/'diagnostics/binary-pilot/L20-evidence.png')))
        index=int(np.argmax([similarity(p,empty) for p in positives]))
        left=np.stack([empty,positives[index]])
        left_seq=rows[index]['seq']
        rows,positives=gallery('R26')
        # Retain diverse appearances across the verified installed capture.
        keep=[0]
        while len(keep)<len(rows):
            nearest=[max(similarity(p,positives[k]) for k in keep) for p in positives]
            new=int(np.argmin(nearest))
            if nearest[new]>.95: break
            keep.append(new)
        right=np.stack([positives[k] for k in keep])
    path=ROOT/'screw_view_refs.npz'
    np.savez_compressed(path,L20=left,R26=right)
    (HERE/'view-calibration.json').write_text(json.dumps(dict(
        model='b56cb726f0e16f43512f244bd269e34193bb530b2a592b10bb381f0af6193a40',
        L20=dict(missing='8890777',installed=left_seq),
        R26=dict(installed=[rows[k]['seq'] for k in keep],empty_rounds=0),
        sha256=sha256(path.read_bytes()).hexdigest()),indent=2))
    print(path, len(keep))
