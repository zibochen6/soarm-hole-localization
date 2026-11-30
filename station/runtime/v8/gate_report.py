"""Score only known targets; keep cold photos, browser playback and blind evidence distinct."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import statistics
import numpy as np
from publish import HERE, VARIANTS, ready_variants, load, save, score, metrics
import publish_collections
ROOT=HERE
groups_file=ROOT/'schema.json'
classes=load(groups_file)['classes']
groups={n:g['name'] for g in classes.values() for n in g['slots'] if n}
targets={'L20/L21':['L20','L21'],'R07–R10':['R07','R08','R09','R10'],'R13–R17':[f'R{i}' for i in range(13,18)],'R25/R26':['R25','R26'],'L15':['L15'],'R12':['R12']}
def pose_metrics():
    hard=load(ROOT/'review/results.json')
    details={}
    for c,n in [(4,'L15'),(5,'R12')]:
        row=[r for r in hard if r['case']==c]
        for variant in VARIANTS:
            for stage in ('quick','full','shown'):
                valid=[r for r in row if stage in r.get(variant,{})]
                hit=sum(n in score(r['truth'],r[variant][stage]['points'])[0] for r in valid)
                if valid:details.setdefault(n,{}).setdefault(variant,{})[stage]=[hit,len(valid)]
    return details

def hard_regressions():
    occluded=Counter();lost=Counter()
    for r in load(ROOT/'review/results.json'):
        if 'both' not in r or 'baseline' not in r:continue
        for stage,d in r['both'].items():
            if stage not in r['baseline']:continue
            a=score(r['truth'],r['baseline'][stage]['points'])[0]
            b=score(r['truth'],d['points'])[0]
            lost.update((r['case'],stage,n) for n in a-b)
            occluded.update((r['case'],stage,n) for n,_ in d['points'] if r['truth'].get(n,{}).get('state')=='occluded')
    def rows(c):
        ordered=sorted(c.items(),key=lambda item:(-item[1],*item[0]))
        return [dict(case=k[0],stage=k[1],hole=k[2],count=n) for k,n in ordered]
    return dict(occluded=rows(occluded),lost=rows(lost))
def sum_display(variant):
    archive=load(ROOT/'review/series/archive.json')
    hit=vis=present=0
    for r in archive:
        measured=r.get(variant,{}).get('shown')
        if measured is None:continue
        one,_,_=score(r['truth'],measured['points'])
        hit+=len(one);vis+=sum(t['state']=='visible' for t in r['truth'].values());present+=1
    return dict(hits=hit,visible=vis,frames=present)

def differences(variant):
    gained=defaultdict(list);lost=defaultdict(list)
    for r in load(ROOT/'review/series/regression.json'):
        if variant not in r or 'baseline' not in r:continue
        truth={n:t for n,t in r['truth'].items() if n not in ('L25','L26')}
        old=score(truth,r['baseline']['full']['points'])[0]
        new=score(truth,r[variant]['full']['points'])[0]
        for n in new-old:gained[n].append(r['seq'])
        for n in old-new:lost[n].append(r['seq'])
    return dict(gained=dict(gained),lost=dict(lost))
def hand_summary(variant):
    events=load(ROOT/'review/hand-events.json');result=[]
    for ev in events:
        path=ROOT/'metrics'/variant/'paints'/('independent-playback-'+ev['session']+'.json')
        if not path.is_file():continue
        log=load(path);n=ev['id'];h=int(ev['first_hidden']);e=int(ev['hidden_through'])
        hidden=[q for q in log if h<=int(q[0])<=e]
        previous=[q for q in log if int(q[0])<=int(ev['last_visible'])]
        before=previous[-1] if previous else None
        active=bool(before and int(ev['last_visible'])-int(before[0])<=3 and n in before[2])
        rec={**ev,'seen_before':active,'hidden_screen_frames':len(set(q[0] for q in hidden))}
        if active and hidden:
            start=hidden[0][1];first_clear=next((i for i,q in enumerate(hidden) if n not in q[2]),None)
            rec['withdraw_ms']=None if first_clear is None else round(hidden[first_clear][1]-start,1)
            rec['reappeared']=any(n in q[2] for q in hidden[first_clear:]) if first_clear is not None else True
        result.append(rec)
    return result
def stability(variant,role):
    rows=load(ROOT/'review/series'/(role+'.json'));by=defaultdict(list)
    for r in rows:
        out=r.get(variant,{}).get('shown')
        if out is not None:by[(r['side'],r['session'])].append((r,score(r['truth'],out['points'])[0]))
    static={};motion={}
    for (side,session),frames in by.items():
        frames.sort(key=lambda x:x[0]['time'])
        for name,ns in targets.items():
            ns=set(ns)
            if not name.startswith(side):continue
            counts=[0,0]
            for r,hit in frames:
                if r['time']<=4 and all(r['truth'].get(n,{}).get('state')=='visible' for n in ns):
                    counts[0]+=ns<=hit;counts[1]+=1
            if counts[1]:
                total=static.setdefault(name,[0,0])
                total[0]+=counts[0]
                total[1]+=counts[1]
        for g in classes.values():
            if not g['name'].startswith(side):continue
            ns=set(filter(None,g['slots']));span=0;maximum=0;eligible=0;gaps=0
            for (r,hit),(after,_) in zip(frames,frames[1:]):
                dt=after['time']-r['time']
                if dt>.25:gaps+=1
                visible={n for n in ns if r['truth'].get(n,{}).get('state')=='visible'}
                if not (4<=r['time'] and after['time']<=8) or len(visible)<2 or dt>.25:span=0;continue
                eligible+=1;span=0 if hit & visible else span+dt;maximum=max(maximum,span)
            if eligible:
                total=motion.setdefault(g['name'],dict(observations=0,max_missing_s=0,gaps=0))
                total['observations']+=eligible
                total['max_missing_s']=max(total['max_missing_s'],round(maximum,3))
                total['gaps']+=gaps
    return dict(static=static,motion=motion)
def live_stats(v):
    p=ROOT/'metrics'/('live-'+v+'.json')
    if not p.exists():return None
    m=load(p);stable={}
    for tag in ('paint','commits'):
        values=m[tag]
        stable[tag+'_fps']=round((len(values)-1)*1000/(values[-1][1]-values[0][1]),2) if len(values)>1 else 0
    stable['age_p95_ms']=round(float(np.percentile([t for _,t in m['ages']],95)),1) if m['ages'] else None
    stable['timed_frames']=len(m['ages']);stable['clock_rtt_ms']=round(m['rtt'],2)
    return stable
def run():
    publish_collections.run()
    stats={}
    for v in ready_variants():
        d=ROOT/'metrics'/v
        if not (d/'scores.json').is_file():continue
        old=load(d/'scores.json')
        stats[v]=dict(photos={k:{'common':old[k]['fixed']['common'],'L25':old[k]['fixed']['L25'],'L26':old[k]['reviewed']['L26']} for k in ['first','refined']},
            archive=sum_display(v),paired_photos=differences(v),val_stability=stability(v,'val'),blind_stability=stability(v,'blind'),events=hand_summary(v),live=live_stats(v))
    for name in ('val','blind'):
        rows=load(ROOT/'review/series'/(name+'.json'))
        for r in rows:r['case']=r['case']+'面'
        table=metrics(rows,groups)
        for v,ss in table.items():
            if v in stats:stats[v][name]=ss
    result=dict(variants=stats,diagnostic_targets=pose_metrics(),hard_regressions=hard_regressions())
    save(ROOT/'metrics/gates.json',result)
    return result
if __name__=='__main__':run()
