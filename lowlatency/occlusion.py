"""Check loss of image evidence on validation photos with a controlled opaque patch on a real detected hole."""
import math
import time
import cv2
import numpy as np

from evaluate_release import HERE, ROOT, ev, SplitLocator
from live import jpeg_probe, preview_transfer
from split_locator import combine, verified_transfer, Observation

if __name__=='__main__':
    import os
    model=SplitLocator(os.environ.get('SOARM_ENGINE'))
    ev.torch.set_num_threads(2);cv2.setNumThreads(2)
    rows=[r for r in ev.load(ROOT/'review/audit.json') if r['split']=='val']
    results=[]
    for row in rows:
        native=ev.photo(row);preview=cv2.resize(native,(720,1280),interpolation=cv2.INTER_AREA)
        model.pixel_reference=None
        base=model.prepare(1,1.,preview,continuous=True).quick
        native_result=model.capture_full(native)
        reference=Observation(1,1.,base.gray,native_result)
        candidates=[p for p in base.output['points'] if row['truth'].get(p['id'],{}).get('state')=='visible'
                    and math.dist((p['x'],p['y']),row['truth'][p['id']]['xy'])<=5 and
                    20<p['x']<430 and 20<p['y']<780]
        if not candidates:continue
        p=candidates[len(results)%len(candidates)]
        x,y=[round(v*1.6) for v in row['truth'][p['id']]['xy']]
        masked=preview.copy()
        masked[y-21:y+22,x-21:x+22]=(111,146,186)
        current=model.prepare(2,1.05,masked,continuous=True).quick
        encoded = lambda image: cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 89])[1].tobytes()
        base.probe = jpeg_probe(encoded(preview))
        masked_jpeg = encoded(masked)
        displayed = preview_transfer(base, masked_jpeg, jpeg_probe(masked_jpeg))
        tracked=verified_transfer(base.gray,current.gray,base.output['points'])
        merged=combine(current,reference,model.groups)
        hit=lambda name,points:name in {q['id'] for q in points}
        results.append(dict(number=row['number'],id=p['id'],side=row['side'],tracker_shows=hit(p['id'],tracked),
                            refreshed_shows=hit(p['id'],merged.output['points']),preview_shows=hit(p['id'],displayed)))
        if len(results)>=30:break
    assert len(results)==30
    ev.dump(HERE/'occlusion.json',dict(cases=results,tracking_retained=sum(r['tracker_shows'] for r in results),
            refreshed_retained=sum(r['refreshed_shows'] for r in results),preview_retained=sum(r['preview_shows'] for r in results), description='Opaque 43-pixel patch on real 720x1280 validation previews'))
