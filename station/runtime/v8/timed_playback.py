"""Feed the actual Jetson quick, refine and render threads at the camera's recorded intervals."""
from pathlib import Path
import json
import statistics
import threading
import time

import cv2
import numpy as np

from probe import CLIPS, ROOT as V7, write
import live

ROOT=Path('/trial')
def hard_inputs():
    for path in sorted((V7/'field').glob('*/*/clip.json')):
        d=json.loads(path.read_text())
        if d['clip'] not in CLIPS:continue
        frames=[(int(r['seq']),r['time_s'],path.parent/r['file']) for r in d['frames']]
        yield d['clip'],frames,frames,False
def independent_inputs():
    for path in sorted((ROOT/'independent').glob('*/clip.json')):
        d=json.loads(path.read_text())
        native=[(int(r['seq']),r['time_s'],path.parent/'native'/(r['seq']+'.jpg')) for r in d['frames']]
        video=[(int(r['seq']),r['time_s'],path.parent/'preview'/(r['seq']+'.jpg')) for r in d['preview']]
        yield d['session'],native,video,True
def archive_inputs():
    from replay_v7 import clips
    allowed={r['scene'] for r in json.loads((V7/'review/replay.json').read_text())}
    for name,_,iterator,_ in clips():
        if name not in allowed:continue
        directory=ROOT/'cache-archive'/name
        meta=directory/'index.json'
        if meta.exists():rows=json.loads(meta.read_text())
        else:
            directory.mkdir(exist_ok=True,parents=True)
            rows=[]
            for seq,stamp,im in iterator:
                seq=str(seq)
                if im is None:raise ValueError((name,seq))
                small=cv2.resize(im,(720,1280),interpolation=cv2.INTER_AREA) if im.shape[1]>720 else im
                if not cv2.imwrite(str(directory/(seq+'.jpg')),small,[cv2.IMWRITE_JPEG_QUALITY,89]):raise OSError(seq)
                if not cv2.imwrite(str(directory/(seq+'.png')),im,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise OSError(seq)
                rows.append([seq,stamp])
            write(meta,rows)
        yield name,[(int(s),t,directory/(s+'.png')) for s,t in rows],[(int(s),t,directory/(s+'.jpg')) for s,t in rows],True
def scene(model,native,video,recorded):
    # Raw images are kept JPEG-compressed in memory until the native branch actually asks for one.
    cached=[(n,t,p.read_bytes()) for n,t,p in native];native_times=[r[1] for r in cached]
    frames=[]
    for seq,t,path in video:
        if recorded:jpeg=path.read_bytes()
        else:
            image=cv2.resize(cv2.imread(str(path)),(720,1280),interpolation=cv2.INTER_AREA)
            jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,89])[1].tobytes()
        frames.append((seq,t,jpeg))
    import bisect
    origin=time.monotonic()+.25
    def camera():
        idx=bisect.bisect_right(native_times,time.monotonic()-origin)-1
        if idx<0:
            time.sleep(max(0,origin+native_times[0]-time.monotonic()));idx=0
        seq,_,encoded=cached[idx]
        return seq,cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
    model.pixel_reference=None
    stream=live.Live(model,camera)
    done=threading.Event();overlays=[]
    def collect():
        previous=-1
        while not done.is_set():
            val=stream.frame(previous)
            if val is None:continue
            previous,_,data,_=val
            raw=json.loads(data)
            overlays.append(dict(t=round(time.monotonic()-origin,5),seq=raw['seq'],side=raw['side'],key=raw['keyframe'],
                age=raw['anchor_age_ms'],oldest=raw.get('oldest_confirmation_ms'),points=[[p['id'],p['x'],p['y']] for p in raw['points']]))
    threads=[threading.Thread(target=f,daemon=True) for f in (stream.quick,stream.refine,stream.render,collect)]
    for t in threads:t.start()
    arrival=[]
    for seq,stamp,jpeg in frames:
        done.wait(max(0,origin+stamp-time.monotonic()))
        stream.last_request=time.monotonic()
        stream.publish(seq,jpeg)
        arrival.append([str(seq),round(time.monotonic()-origin,5)])
    done.wait(max(.05,statistics.median([b[1]-a[1] for a,b in zip(frames,frames[1:])])))
    done.set();stream.stop.set()
    with stream.changed:stream.changed.notify_all()
    for th in threads:th.join(6)
    if any(th.is_alive() for th in threads):raise RuntimeError('Playback did not drain')
    return dict(video=arrival,overlays=overlays,status=stream.status())
def replay(model,dest,mode):
    result={}
    inputs={'hard':hard_inputs,'archive':archive_inputs,'independent-playback':independent_inputs}
    for name,native,video,recorded in inputs[mode]():
        result[name]=scene(model,native,video,recorded)
        write(dest/('wire-'+mode+'.json'),result)
        print('playback',name,len(result[name]['video']),len(result[name]['overlays']),flush=True)
