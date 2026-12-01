"""Read only the real candidate and its production control; never reset a workpiece."""
import json
import os
import time
from urllib.request import urlopen
def get(port,path):
    with urlopen(f'http://127.0.0.1:{port}/{path}',timeout=3) as f:return json.load(f)
def read(port):
    d=get(port,'status');s=get(port,'api/inspection?timing=1')
    return dict(seq=d['camera_seq'],stream=d['stream'],classification=d['classification'],
                piece=(s.get('piece') or {}).get('id'),mode=s['workflow']['mode'],phase=s['workflow']['phase'],
                released=s['workflow']['released'],guidance=s['workflow'].get('guidance'),
                confirmed=sum(r['state'] in ('installed','missing') for r in s['machine'].values()),
                clocks=len(s.get('commits',{})),reference_calibrated=s['workflow']['calibrated'])
port=int(os.environ.get('SOARM_FIELD_PORT','18847'))
production=read(18781);first=read(port);end=time.monotonic()+16;debug=None;last=first
while time.monotonic()<end:
    raw=get(port,'api/inspection/debug')
    if raw.get('seq') and raw.get('holes'):debug=dict(seq=raw['seq'],side=raw['side'],holes=len(raw['holes']))
    last=read(port)
    if (last['seq']>first['seq'] and last['classification'].get('accepted',0)>first['classification'].get('accepted',0)
            and debug):break
    time.sleep(.4)
control=read(18781)
assert last['seq']>first['seq'] and control['seq']>production['seq']
assert last['mode']=='binary_pilot' and not last['released'] and last['reference_calibrated']
assert control['stream']==production['stream'] and last['stream']!=control['stream']
print(json.dumps(dict(candidate_before=first,candidate_after=last,diagnostic_frame=debug,
                      production_before=production,production_after=control),ensure_ascii=False))
