"""Publish a native source detail for each numbered hole, with its source frame and board."""
import json
from pathlib import Path
import cv2
import numpy as np
from audit_new import PHOTO,ROOT

def main():
    rows=json.loads((ROOT/'review/audit.json').read_text());out=ROOT/'review/catalog';out.mkdir(exist_ok=True)
    classes=json.loads((ROOT/'schema.json').read_text())['classes'];items=[]
    for g in classes.values():
        for name in filter(None,g['slots']):
            for n in ([1,40,6,36,178,73] if name[0]=='L' else [222,224,226,285,201,204]):
                r=rows[n-1];s=r['truth'].get(name,{})
                if s.get('state')=='visible':break
            else:raise ValueError(name)
            src=cv2.imread(str(PHOTO/r['file']));rect=np.array(r['boxes'][g['name']])*3.2
            center=(rect[:2]+rect[2:])/2;wid=np.maximum((rect[2:]-rect[:2])+55,[120,120]);lo=np.maximum(0,(center-wid/2).astype(int));hi=np.minimum(src.shape[1::-1],np.ceil(center+wid/2).astype(int))
            im=src[lo[1]:hi[1],lo[0]:hi[0]].copy();q=(np.array(s['xy'])*3.2-lo).round().astype(int)
            cv2.circle(im,q,17,(36,237,255),2,cv2.LINE_AA)
            cv2.imwrite(str(out/(name+'.jpg')),im,[cv2.IMWRITE_JPEG_QUALITY,94])
            items.append(dict(id=name,group=g['name'],number=n,img='catalog/'+name+'.jpg',xy=s['xy']))
    assert len(items)==55
    (ROOT/'review/catalog.json').write_text(json.dumps(items)+'\n')
if __name__=='__main__':main()
