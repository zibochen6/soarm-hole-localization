"""Regenerate the exact field training windows from the originals already stored on the Jetson."""
import json
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parent
field=ROOT.parent/'soarm-hole-v7-20261124'/'field'
samples=ROOT/'field-training'
for r in json.loads((samples/'manifest.json').read_text()):
    seq=r['seq']
    paths=list((field/r['session']).glob('*/'+seq+'.jpg'))
    if len(paths)!=1:raise ValueError((seq,paths))
    image=cv2.imread(str(paths[0]))
    h,w=image.shape[:2];x,y,X,Y=[round(k*s) for k,s in zip(r['rect'],[w/450,h/800,w/450,h/800])]
    tile=image[y:Y,x:X];factor=min(1.,960/max(tile.shape[:2]))
    tile=cv2.resize(tile,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(samples/'images'/(r['name']+'.jpg')),tile,[cv2.IMWRITE_JPEG_QUALITY,94]):raise OSError(seq)
print('Field image materialization complete',flush=True)
