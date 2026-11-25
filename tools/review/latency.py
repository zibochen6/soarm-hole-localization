"""Measure actual HTTP update cadence and anchor lag for both services on the Jetson clock."""
import bisect
import json
import statistics
import struct
import threading
import time
from collections import Counter
import os
from pathlib import Path
from urllib.request import urlopen

ROOT=Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
def percent(values,q):
    if not values:return None
    return round(sorted(values)[round((len(values)-1)*q)]*1000,1)

def measure(seconds=30):
    samples={tag:[] for tag in ("v6","v7")};errors=Counter();startup=Counter();sensor={}
    ready=set();deadline=time.monotonic()+45
    while len(ready)<2 and time.monotonic()<deadline:
        for tag,port in (("v6",18773),("v7",18780)):
            try:
                with urlopen(f"http://127.0.0.1:{port}/frame",timeout=3) as r:
                    packet=json.loads(r.headers["X-Holes"]);r.read()
                    if packet.get("keyframe") is not None:ready.add(tag)
            except (OSError,ValueError,KeyError) as e:startup[tag+"_"+type(e).__name__]+=1
        if len(ready)<2:time.sleep(.18)
    if len(ready)!=2:raise RuntimeError(f"Anchors not ready: {ready} / {startup}")
    stop=time.monotonic()+seconds+6;warm=time.monotonic()+6
    def reference():
        try:
            with urlopen("http://127.0.0.1:18770/api/preview",timeout=4) as feed:
                while time.monotonic()<stop:
                    seq,size=struct.unpack("!QI",feed.read(12));data=feed.read(size)
                    if len(data)!=size:return
                    sensor[seq]=time.monotonic()
        except (OSError,struct.error) as e:errors["camera"]+=1
    def poll(tag,port):
        last=-1
        while time.monotonic()<stop:
            try:
                with urlopen(f"http://127.0.0.1:{port}/frame?after={last}",timeout=4) as r:
                    last=int(r.headers["X-Hole-Frame"]);meta=json.loads(r.headers["X-Holes"]);r.read()
                    t=time.monotonic()
                if t>=warm:samples[tag].append((int(meta["seq"]),int(meta["keyframe"]) if meta["keyframe"] else None,t))
            except (OSError,ValueError,KeyError) as e:
                counts=errors if time.monotonic()>=warm else startup
                counts[tag+"_"+type(e).__name__]+=1;time.sleep(.1)
    threads=[threading.Thread(target=reference)]+[threading.Thread(target=poll,args=(k,v)) for k,v in (("v6",18773),("v7",18780))]
    for t in threads:t.start()
    for t in threads:t.join()
    report={}
    ids=sorted(sensor)
    def observed(seq):
        if seq in sensor:return sensor[seq]
        pos=bisect.bisect_left(ids,seq)
        if pos==0 or pos==len(ids):return None
        a,b=ids[pos-1:pos+1]
        if sensor[b]-sensor[a]>.35:return None
        return sensor[a]+(sensor[b]-sensor[a])*(seq-a)/(b-a)
    for tag,rows in samples.items():
        seen=set();display=[];lags=[]
        for seq,anchor,t in rows:
            if seq in seen:continue
            seen.add(seq);display.append(t)
            if anchor is not None:
                current=observed(seq);old=observed(anchor)
                if old is not None and current is not None:lags.append(max(0,current-old))
        gaps=[b-a for a,b in zip(display,display[1:])]
        report[tag]=dict(unique=len(seen),updates_p50_ms=percent(gaps,.5),updates_p95_ms=percent(gaps,.95),
                         anchor_lag_p50_ms=percent(lags,.5),anchor_lag_p95_ms=percent(lags,.95),
                         matched=len(lags),requests=len(rows))
    report.update(interval_s=seconds,errors=dict(errors),startup_errors=dict(startup),reference_frames=len(sensor))
    (ROOT/"review/latency.json").write_text(json.dumps(report)+"\n");print(report)
if __name__=="__main__":measure()
