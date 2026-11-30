"""Play archived camera exposures on their original 20 Hz frame clock, through the unmodified station workers."""
import json,sys,time,threading
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,'/trial')
import candidate_live as station

side=sys.argv[1]; root=next(p.parent for p in Path('/trial/independent').glob('*/clip.json') if json.loads(p.read_bytes())['side']==side)
clip=json.loads((root/'clip.json').read_text()); original={int(f['seq']):(root/'native'/(f['seq']+'.jpg')).read_bytes() for f in clip['frames']}; preview={int(f['seq']):(root/'preview'/(f['seq']+'.jpg')).read_bytes() for f in clip['preview']}
for seq in original.keys()-preview.keys():
 img=cv2.imdecode(np.frombuffer(original[seq],np.uint8),cv2.IMREAD_REDUCED_COLOR_2);preview[seq]=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()
frames=sorted(preview); gate=threading.Condition(); current=None; state=Path('/inspection-state'); session=clip['session']
def native():
 with gate:
  gate.wait_for(lambda:current is not None);seq=current
 return seq,cv2.imdecode(np.frombuffer(original[seq],np.uint8),cv2.IMREAD_COLOR)
def read(self):
 global current
 self.camera_source=native
 first=cv2.imdecode(np.frombuffer(original[min(original)],np.uint8),cv2.IMREAD_COLOR)
 self.model.capture_full(first)
 (state/'ready').write_text(session)
 while not (state/'go').exists():time.sleep(.02)
 start=float((state/'go').read_text());base=frames[0]
 for seq in frames:
  at=start+(seq-base)/20;time.sleep(max(0,at-time.monotonic()));self.publish(seq,preview[seq]);
  if seq==base:(state/'first-camera').write_text(str(time.monotonic()))
  if seq in original:
   with gate:current=seq;gate.notify_all()
 (state/'finished').write_text(str(time.monotonic()))
 self.stop.wait()
# Supply only input pixels; use the real pose model, native classifier, identity, writer and HTTP routes.
if hasattr(station.PresenceLive,'classify_binary'):
 import v8_live_presence as presence
 if hasattr(presence,'stationary_holes'):
  check=presence.stationary_holes
  def logged(reference,quick,seq,stamp,gray,stationary):
   v=check(reference,quick,seq,stamp,gray,stationary)
   with (state/'geometry.jsonl').open('a') as log:
    print(json.dumps(dict(frame=seq,reference=reference.seq,quick=quick.seq if quick else None,age=round(stamp-reference.stamp,3),native_points=len(reference.output['points']),quick_points=len(quick.output['points']) if quick else 0,matched=len(v))),file=log)
   return v
  presence.stationary_holes=logged
# Observe the commit only after record() has exited the SQLite transaction.
original_record = station.ContinuousProgress.record
def timed_record(store, token, stream, seq, stamp, side, *args):
    with store.lock:
        before = {h:(r['photo'],r['state']) for h,r in store.machine.items()}
        result = original_record(store, token, stream, seq, stamp, side, *args)
        committed = time.monotonic()
        changed = {h:r['state'] for h,r in store.machine.items()
                   if before.get(h)!=(r['photo'],r['state']) and r['state'] in ('installed','missing')}
        if changed and result:
            event=dict(committed=committed, captured=stamp, stream=stream, seq=seq, piece=token[0],
                       epoch=token[1], revision=store.state['revision'], side=side, holes=changed)
            with (state/'commits.jsonl').open('a') as f: print(json.dumps(event), file=f)
        return result
station.ContinuousProgress.record = timed_record
old_script=station.preview_script
def instrumented_script(path):
    return old_script(path)+b'\n'+(Path(__file__).parent/'render-probe.js').read_bytes()
station.preview_script=instrumented_script
station.PresenceLive.read=read
base_init=station.PresenceLive.__init__
def init(self,model):
 base_init(self,model);self.camera_source=native
station.PresenceLive.__init__=init
station.main()
