"""Measure complete Jetson preview packets against Mac canvas commits and animation frames."""
import bisect
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
port=int(sys.argv[1])
OUT=Path(os.environ.get('SOARM_BENCH_OUTPUT', Path.cwd())).resolve()
OUT.mkdir(parents=True,exist_ok=True)
host=os.environ.get('SOARM_HOST','seeed@192.168.3.166')
def calibrate():
    samples=[]
    for _ in range(20):
        begin=time.time_ns()/1e6
        with urlopen('http://127.0.0.1:18781/clock',timeout=3) as r: t=json.load(r)['monotonic']*1000
        end=time.time_ns()/1e6
        samples.append((end-begin,(begin+end)/2-t))
    return min(samples)
def stats(xs):
    if not xs: return None
    xs=sorted(xs);return [round(statistics.median(xs),1),round(xs[math.ceil(.95*len(xs))-1],1)]
ssh=['ssh','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ControlPath=none','-o','ConnectTimeout=5',host]
remote_data=f'/tmp/soarm-preview-clock-{port}-{time.time_ns()}.json'
record=f'python3 workspace/soarm-hole-v7-20261124/lowlatency/source_clock.py 48 > {remote_data}'
with subprocess.Popen(ssh+[record],stdin=subprocess.DEVNULL) as observer:
    try:
        before=calibrate()
        script=(HERE/'browser_samples.mjs').read_text().replace('__SOARM_BENCH_OUTPUT__', json.dumps(str(OUT)))
        subprocess.run(['ego-browser','nodejs'],input=script,text=True,check=True,timeout=65)
        after=calibrate()
        if observer.wait(timeout=55):raise RuntimeError('Jetson preview clock observer failed')
    finally:
        if observer.poll() is None:observer.kill()
source=subprocess.run(ssh+['cat '+remote_data],capture_output=True,check=True,timeout=10).stdout
times={int(s):v*1000 for s,v in json.loads(source).items()}
(OUT/f'source-stamps-{port}.json').write_bytes(source)
samples=json.loads((OUT/f'browser-{port}.json').read_text())
assert samples and all(r['visible'] and not r['bad'] for r in samples)
frames={}
for r in samples:
    seq=int(r['seq'])
    if seq not in frames:frames[seq]=[r,None]
    if r['n'] and r['overlay'] and r['anchor'] is not None and frames[seq][1] is None:
        frames[seq][1]=r
seqs=sorted(times)
def stamp(s):
    if s in times:return times[s]
    i=bisect.bisect_left(seqs,s)
    if not 0<i<len(seqs):return None
    a,b=seqs[i-1:i+1]
    if b-a>5:return None
    return times[a]+(times[b]-times[a])*(s-a)/(b-a)
offset=(before[1]+after[1])/2
video=[];anchor=[];exact=0;label_lag=[];late=[]
for s,(first,marks) in frames.items():
    if s in times:video.append(first['t']-times[s]-offset)
    if marks and (ts:=stamp(int(marks['anchor']))) is not None:
        anchor.append(marks['t']-ts-offset)
        exact+=int(int(marks['anchor']) in times)
        label_lag.append(marks['t']-first['t'])
    elif len(late)<15:late.append(s)
items=[v[0]['t'] for v in frames.values()]
paints=json.loads((OUT/f'compositor-{port}.json').read_text())
perceived=len({r['seq'] for r in paints}) if paints else 0
render_time=(paints[-1]['t']-paints[0]['t'])/1000 if len(paints)>1 else 0
oldest=[float(r['oldest']) for _,r in frames.values() if r and r.get('oldest') not in (None,'')]
report=dict(port=port,compositor_unique=perceived,compositor_fps=round((perceived-1)/render_time,2) if render_time else None,
            oldest_per_hole_at_preview_ms=stats(oldest),unique=len(frames),seconds=round((items[-1]-items[0])/1000,3),
            fps=round((len(items)-1)*1000/(items[-1]-items[0]),2),display_interval_ms=stats([b-a for a,b in zip(items,items[1:])]),
            preview_to_browser_ms=stats(video),paired_video=len(video),anchor_to_browser_ms=stats(anchor),anchors_timed=len(anchor),
            anchor_seq_exact=exact,with_points=sum(v[1] is not None for v in frames.values()),overlay_after_video_ms=stats(label_lag),
            clock_error_bound_ms=round(max(before[0],after[0])/2+abs(after[1]-before[1])/2,2),retired_in_output=0)
(OUT/f'timing-{port}.json').write_text(json.dumps(report,indent=2))
print(report)
