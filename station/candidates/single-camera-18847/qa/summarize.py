"""Compare accepted commits and canvas-visible decisions on the two recorded faces."""
from collections import defaultdict
import json
from pathlib import Path
import sys

def percentile(values,q):
    if not values:return None
    values=sorted(values); x=(len(values)-1)*q
    i=int(x)
    return round(values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i),3)

def stats(values):
    return dict(n=len(values),p50=percentile(values,.50),p90=percentile(values,.90),p95=percentile(values,.95))

def analyse(d):
    origin=d['first_camera']; clock=d['clock']; commits=d['commits']; seen={}; lags=[]
    remaining3=None; n=26 if d['side']=='L' else 27
    for e in commits:
        seen.update(e['holes'])
        if remaining3 is None and sum(v=='installed' for v in seen.values())>=n-3:remaining3=round(e['committed']-origin,3)
    marks=d['painted']['marks']; first=None; first_green=None
    for m in marks:
        t=clock['delta']+m['t']/1000
        candidates=[e for e in commits if m['state']==e['holes'].get(m['hole']) and m['stream']==e['stream']
                    and int(m['seq'])>=e['seq'] and e['committed']<=t+clock['rtt']/2000]
        # Rendering can use a more recent ledger with an older pose frame of the same workpiece.
        if not candidates:
            candidates=[e for e in commits if m['state']==e['holes'].get(m['hole']) and m['stream']==e['stream']
                        and e['committed']<=t+clock['rtt']/2000]
        if not candidates: raise ValueError('Visible decision without a matching commit')
        lags.append(round(1000*(t-candidates[-1]['committed']),2))
        if first is None:first=round(t-origin,3)
        if first_green is None and m['state']=='installed':first_green=round(t-origin,3)
    guide=d['painted']['guides']
    def visible(predicate):
        return next((round(g['t']/1000+clock['delta']-origin,3) for g in guide if predicate(g['entry'])),None)
    index=2 if d['side']=='L' else 3
    def at_three(entry):
        v=entry[index].partition('/')[0].strip()
        return v.isdigit() and int(v)>=n-3
    return dict(variant=d['variant'],side=d['side'],round=d['round'],clip=d['clip'],model=d['models'],clock_rtt_ms=clock['rtt'],
                first_commit_s=round(commits[0]['committed']-origin,3) if commits else None,first_visible_s=first,
                first_green_s=first_green,
                remaining_three_commit_s=remaining3,remaining_three_visible_s=visible(at_three),
                turn_prompt_s=visible(lambda ent:ent[0]=='turn'),passed_visible_s=visible(lambda ent:ent[0]=='pass'),
                visible_holes=len({m['hole'] for m in marks}),stable_evidence=len(seen),
                stable_not_painted=sorted(seen.keys()-{m['hole'] for m in marks}),
                paint_ms=lags,states=seen,history={h:sorted({e['holes'][h] for e in commits if h in e['holes']}) for h in seen},
                classified_holes=d['health']['classification'].get('classified_holes'),quick_check=d['quick_check'],
                bad_links=d['bad_links'],browser_errors=d['errors'])
def summarize(*folders):
    rows=[dict(analyse(json.loads(f.read_text())),series=series,source=folder.name)
          for series,folder in enumerate(folders) for f in sorted(folder.glob('*.json')) if f.name[0].isdigit()]
    if not rows:raise ValueError('No completed replays')
    groups={}
    for variant in ('baseline','candidate'):
        selection=[r for r in rows if r['variant']==variant]
        groups[variant] = dict(first_visible_by_side={s:stats([r['first_visible_s'] for r in selection if r['side']==s and
                                                              r['first_visible_s'] is not None]) for s in 'LR'},
                               first_green_by_side={s:stats([r['first_green_s'] for r in selection if r['side']==s and
                                                            r['first_green_s'] is not None]) for s in 'LR'},
                               commit_to_visible_ms=stats([x for r in selection for x in r['paint_ms']]),
                               unpainted=sum(len(r['stable_not_painted']) for r in selection))
    diffs=[]; opposites=[]
    for a in (r for r in rows if r['variant']=='candidate'):
        b=next(r for r in rows if (r['variant'],r['series'],r['side'],r['round'])==
               ('baseline',a['series'],a['side'],a['round']))
        for h in sorted(a['states'].keys()|b['states'].keys()):
            av,bv=a['states'].get(h),b['states'].get(h)
            if av!=bv:diffs.append(dict(source=a['source'],round=a['round'],hole=h,baseline=bv,candidate=av))
            if any(x!=y for x in a['history'].get(h,[]) for y in b['history'].get(h,[])):
                opposites.append(dict(source=a['source'],round=a['round'],hole=h,baseline=b['history'][h],candidate=a['history'][h]))
    return dict(groups=groups,paired_differences=diffs,opposing_stable=opposites,runs=rows,
                timing_scope='Two partially occluded single-face clips; calibrated browser animation-frame sampling; not independent workpieces')
if __name__=='__main__':
    print(json.dumps(summarize(*(Path(arg) for arg in sys.argv[1:])),indent=2))
