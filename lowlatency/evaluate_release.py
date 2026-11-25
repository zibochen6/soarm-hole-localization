"""Cold photo scores and real-time, latest-frame replays on the Jetson. All frames contribute, including startup blanks."""
import argparse
import json
import os
import resource
import statistics
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from live import Live, SplitLocator, BoardContinuity
from split_locator import ROOT, SIZE
import evaluate_v7 as ev
import shadow_web
from replay_v7 import clips
from acceptance import timing

HERE = Path(__file__).resolve().parent
ACTIVE = {n for g in ev.load(HERE/'schema.json')['classes'].values() for n in g['slots'] if n}
EMPTY = dict(side='U',points=[],boxes={})
ev.FIELDS = {k:v&ACTIVE for k,v in ev.FIELDS.items() if v&ACTIVE}


def compact(out):
    return dict(side=out['side'], points=[[p['id'], p['x'], p['y']] for p in out['points'] if p['id'] in ACTIVE],
                boxes={g:b['xyxy'] for g,b in out.get('boxes',{}).items()})


def photos(model):
    rows=[r for r in ev.load(ROOT/'review/audit.json') if r.get('original_split')=='test']
    archived=ev.load(ROOT/'review/regression.json')
    legacy={r['number']:r['original_truth'] for r in archived}
    baseline_file=HERE/'baseline-photos.json'
    measuring_baseline=os.environ.get('SOARM_BASELINE_PHOTOS')=='1'
    direct_baseline={} if measuring_baseline or not baseline_file.exists() else {r['number']:r['data'] for r in ev.load(baseline_file)}
    measured=[]
    sets={tag:[] for tag in ('baseline','first','refined')}
    bundle=[]
    assert len(rows) == len(archived) == 51
    for r,old in zip(rows,archived,strict=True):
        assert r['number']==old['number']
        cv2.setRNGSeed(41)
        native=ev.photo(r)
        preview=cv2.resize(native,(720,1280),interpolation=cv2.INTER_AREA)
        preview=cv2.imdecode(cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,89])[1],cv2.IMREAD_COLOR)
        work=model.prepare(r['number'],time.monotonic(),preview)
        result=model.capture_full(native)
        if measuring_baseline:
            base=result
            measured.append({'number':r['number'],'data':base})
        else:
            base=direct_baseline.get(r['number'],old['v7'])
        values=dict(baseline=base,first=work.quick.output,refined=result)
        record=dict(number=r['number'],photo=r['photo'],side=r['side'],truth={k:v for k,v in r['truth'].items() if k in ACTIVE})
        for tag,out in values.items():
            if tag!='baseline':assert all(p['id'] in ACTIVE for p in out['points'])
            sets[tag].append({'number':r['number'],'output':out})
            record[tag]=compact(out)
        bundle.append(record)
    if measuring_baseline:ev.dump(baseline_file,measured)
    scores={tag:ev.score_cases(rows,ss,legacy) for tag,ss in sets.items()}
    ev.dump(HERE/'photos.json',bundle);ev.dump(HERE/'scores.json',scores)
    print('photo',[(k,v['fixed']['common']['tp']) for k,v in scores.items()],flush=True)


def replay(model, mode):
    from live_web import Stream
    archive=defaultdict(list)
    for row in ev.load(ROOT/'review/replay.json'):archive[row['scene']].append(row)
    result=[]
    completed=set()
    performance=[]
    for scene,title,frames,_ in clips(encoded=True):
        # Operators can collect new clips while a frozen release is being scored.
        if scene not in archive:
            continue
        if scene in completed:
            raise ValueError(f'Duplicate acceptance scene {scene}')
        completed.add(scene)
        records=archive[scene]
        # Encode each unique archived input before the timed portion to preserve recorded frame intervals.
        # Small archived frames already encode the historic capture resolution.
        inputs=[]
        for (seq,stamp,frame),r in zip(frames,records,strict=True):
            assert str(seq)==str(r['seq'])
            if isinstance(frame, bytes):
                original = frame
                native = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
            else:
                native = frame
                original = cv2.imencode('.png', native, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
            if native is None:raise ValueError((scene,seq))
            small=cv2.resize(native,(720,1280),interpolation=cv2.INTER_AREA) if native.shape[1]>720 else native
            jpeg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,89])[1].tobytes()
            inputs.append((int(seq),stamp,original,jpeg))
        holder=[None]
        end=threading.Event()
        def source():
            while holder[0] is None and not end.is_set():end.wait(.004)
            if holder[0] is None:raise EOFError()
            # Model the real station: preview already comes as JPEG and only a request
            # for native verification pays to materialize the exact original pixels.
            seq, original = holder[0]
            image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Invalid native replay frame {seq}')
            return seq, image
        if mode=='candidate':
            stream=Live(model,source)
            actions=(stream.quick,stream.refine,stream.render)
            if hasattr(stream, 'reconcile'):
                actions=(*actions,stream.reconcile)
            if hasattr(stream, 'infer_preview'):
                actions=(stream.infer_preview,*actions)
        else:
            # Exercise the same anchor and flow threads as the live 18780 process.
            shadow_web.camera=source
            stream=shadow_web.NativeStream(model);stream.continuity=BoardContinuity(model.groups)
            actions=(stream.infer,stream.render)
        seen={}
        def collect():
            last=-1
            while not end.is_set():
                if hasattr(stream, 'progress'):
                    update=stream.latest('progress', last)
                    if update is None:continue
                    last,_,out=update
                else:
                    v=stream.frame(last)
                    if v is None:continue
                    last,_,payload,_=v
                    out=json.loads(payload)
                with stream.changed:
                    # The split page rejects late overlays for videos it has already passed.
                    if mode=='candidate' and stream.packet and stream.packet[1]!=int(out['seq']):continue
                seen[int(out['seq'])]=out
        threads=[threading.Thread(target=action,daemon=True) for action in (*actions,collect)]
        for th in threads:th.start()
        start=time.monotonic()
        for seq,stamp,original,jpeg in inputs:
            target=start+stamp-inputs[0][1]
            if target>time.monotonic():end.wait(target-time.monotonic())
            with stream.changed:
                holder[0]=(seq,original);stream.last_request=time.monotonic()
                if mode=='candidate':stream.publish(seq,jpeg)
                else:
                    stream.version+=1;stream.packet=(stream.version,seq,time.monotonic(),jpeg);stream.changed.notify_all()
        lengths=[b[1]-a[1] for a,b in zip(inputs,inputs[1:])]
        end.wait(statistics.median(lengths))
        end.set();stream.stop.set()
        with stream.changed:stream.changed.notify_all()
        for th in threads:th.join(5)
        assert not any(t.is_alive() for t in threads)
        if mode == 'candidate':
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            status = stream.status()
            performance.append(dict(scene=scene, frames=len(records), collected=len(seen),
                                    process_peak_kib=peak, timings=status['timings'], counts=status['counts']))
        for r in records:
            out=seen.get(int(r['seq']),EMPTY)
            result.append(dict(scene=scene,seq=r['seq'],data=compact(out),rendered=int(r['seq']) in seen))
        print(mode,scene,len(records),'shown',sum(bool(x['data']['points']) for x in result[-len(records):]),flush=True)
    assert completed==set(archive) and len(result)==1069
    ev.dump(HERE/(mode+'-video.json'),result)
    if performance:ev.dump(HERE/'replay-performance.json',performance)


def join():
    track=ev.load(ROOT/'review/replay.json')
    base=ev.load(HERE/'baseline-video.json');candidate=ev.load(HERE/'candidate-video.json')
    groups={g['name']:set(filter(None,g['slots'])) for g in ev.load(HERE/'schema.json')['classes'].values()}
    data=[];diagnostic=[]
    for r,b,c in zip(track,base,candidate,strict=True):
        assert (r['scene'],r['seq'])==(b['scene'],b['seq'])==(c['scene'],c['seq'])
        row={k:r[k] for k in ('scene','sceneName','seq','t','side','photo','mode')}
        row['truth']={n:t for n,t in r['truth'].items() if n in ACTIVE}
        row.update(baseline=b['data'],candidate=c['data'])
        data.append(row)
        named=lambda out:{'points':[{'id':n,'x':x,'y':y} for n,x,y in out['points']]}
        diagnostic.append(dict(row,v6=named(b['data']),v7=named(c['data'])))
    metrics=timing(diagnostic,groups)
    # The shared scoring function names its inputs after the original v6/v7 study.
    # Publish this comparison with the actual endpoints that produced the data.
    for entry in [*metrics['static'].values(),*metrics['motion']]:
        entry['18780']=entry.pop('v6')
        entry['18781']=entry.pop('v7')
    ev.dump(HERE/'motion.json',metrics)
    ev.dump(HERE/'results.json',dict(photos=ev.load(HERE/'photos.json'),video=data))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['photos','baseline','candidate','join']);args=parser.parse_args()
    if args.mode=='join':join()
    else:
        ev.torch.set_num_threads(2);cv2.setNumThreads(2);ev.fixture_checks()
        model=SplitLocator(None if args.mode=='baseline' else os.environ.get('SOARM_ENGINE'))
        warm=ev.photo(next(r for r in ev.load(ROOT/'review/audit.json') if r['split']=='val'))
        model.refine(model.prepare(0,time.monotonic(),warm))
        if args.mode=='photos':photos(model)
        else:replay(model,args.mode)
