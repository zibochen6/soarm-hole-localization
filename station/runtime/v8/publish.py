"""Assemble one admissible truth and multiple actual outputs per camera frame. Also valid mid-run."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
VARIANTS=('baseline','rules','weights','both')
def ready_variants():
    return VARIANTS if (HERE/'frozen.json').exists() else ('baseline','rules')
def load(path):return json.loads(path.read_text())
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
    tmp.replace(path)
def compact(out):
    return dict(points=[[p['id'],[p['x'],p['y']]] for p in out['points']],boxes={k:v['xyxy'] for k,v in out.get('boxes',{}).items()})
def score(truth,points):
    possible={n:t['xy'] for n,t in truth.items() if t['state']=='visible'}
    xy={n:p for n,p in points if truth.get(n,{}).get('state')!='uncertain'}
    err={n:math.dist(p,xy[n]) for n,p in possible.items() if n in xy}
    hits={n for n,v in err.items() if v<=5}
    false=xy.keys()-hits
    costs=sorted((math.dist(xy[n],possible[o]),n,o) for n in false for o in possible.keys()-hits if n!=o)
    assigned=set();claimed=set()
    for d,n,o in costs:
        if d>5:break
        if n not in assigned and o not in claimed:assigned.add(n);claimed.add(o)
    return hits,err,{n:('wrong' if n in assigned else truth.get(n,{}).get('state','unexpected')) for n in false}
def metrics(rows,group_map):
    tab=defaultdict(lambda:[Counter(),[]])
    for row in rows:
        for variant in VARIANTS:
            for stage,out in row.get(variant,{}).items():
                hits,errors,fp=score(row['truth'],out['points'])
                for n in set(row['truth'])|fp.keys():
                    t=row['truth'].get(n,{});key=group_map.get(n,'unknown')
                    for sub in ('all',row['side'],'case-'+str(row['case']),key,n):
                        count,err=tab[(variant,stage,sub)]
                        if t.get('state')=='visible':count['visible']+=1
                        if n in hits:count['hits']+=1
                        if n in errors:err.append(errors[n])
                        if n in fp:
                            count['fp']+=1
                            count['fp_'+fp[n]]+=1
                            if fp[n]=='wrong' and t.get('state') in ('occluded','out_of_frame'):
                                count['fp_'+t['state']]+=1
                        if t.get('state') in ('occluded','out_of_frame'):count[t['state']]+=1
    result={}
    for (variant,stage,sub),(c,err) in tab.items():
        result.setdefault(variant,{}).setdefault(stage,{})[sub]={**c,
            'recall':round(c['hits']/c['visible'],5) if c['visible'] else None,
            'precision':round(c['hits']/(c['hits']+c['fp']),5) if c['hits']+c['fp'] else None,
            'p90':round(float(np.percentile(err,90)),2) if err else None}
    return result
def main():
    root=HERE.parent/'soarm-hole-v7-20261124'
    if not root.exists():root=HERE.parent/'soarm-hole-v7'
    schema=load(HERE/'schema.json')['classes']
    groups={n:g['name'] for g in schema.values() for n in g['slots'] if n}
    items=load(HERE/'review/truth.json'); manifest={r['seq']:r for r in load(HERE/'review/manifest.json')}
    screenshots={p['case']:p['screenshot_seq'] for p in load(HERE/'review/poses.json')}
    shown={}
    tracked={}
    for v in ready_variants():
        path=HERE/'metrics'/v/'display-hard.json'
        if path.exists():shown[v]={r['seq']:r for r in load(path)}
        wire=HERE/'metrics'/v/'wire-hard.json'
        if wire.exists():
            tracked[v]={e['seq']:e for scene in load(wire).values() for e in scene['overlays']}
    for row in items:
        seq=row['seq']
        row['screenshot_seq']=screenshots[row['case']]
        frame_trace={}
        for v in ready_variants():
            path=HERE/'stages'/v/(seq+'.json')
            if not path.exists():continue
            obj=load(path)
            row[v]={s:compact(obj[s]) for s in ('quick','full')}
            if seq in shown.get(v,{}):row[v]['shown']=shown[v][seq]['data']
            time_result=tracked.get(v,{}).get(seq)
            frame_trace[v]=dict(boxes=obj['boxes'],raw=obj['raw'],
                                first=obj['quick'].get('trace',{}),full=obj['full'].get('trace',{}),
                                tracker=time_result,rendered=shown.get(v,{}).get(seq,{}).get('rendered'))
        save(HERE/'review/traces'/(seq+'.json'),dict(groups=groups,variants=frame_trace))
        dst=HERE/'review/images'/(seq+'.jpg')
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            src=root/manifest[seq]['file'];im=cv2.imread(str(src))
            if im is None:raise FileNotFoundError(src)
            if not cv2.imwrite(str(dst),cv2.resize(im,(720,1280),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,88]):raise OSError(dst)
    result=metrics(items,groups)
    save(HERE/'metrics/hard-scores.json',result)
    save(HERE/'review/results.json',items)
    for v,stages in result.items():print(v,{s:m['all'] for s,m in stages.items()})
if __name__=='__main__':main()
