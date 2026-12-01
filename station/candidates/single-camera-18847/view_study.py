"""Choose a single-camera setting from paired, witnessed physical observations."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from field_trial import read_csv, save_csv

FOCUS=('L21','R01','R02','R22','R23')
FIXED_FOCUS=(*FOCUS,'R17','R26','L20','L26')
SETTINGS=('A','B','C')
FIELDS='case setting target truth specimen witnessed_by ever_green tail_s human_readable manual_center_correct auto_center_correct'.split()

def prepare(path, focus=FOCUS):
    if path.exists():raise FileExistsError(path)
    rows=[dict(case=f'{h}-{truth}-{i}',setting=k,target=h,truth=truth)
          for h in focus for truth in ('installed','missing') for i in (1,2,3) for k in SETTINGS]
    save_csv(path,FIELDS,rows)

def compare(path, focus=FOCUS):
    rows=read_csv(path); cases=defaultdict(dict); effects=defaultdict(list); errors=defaultdict(list); causes=defaultdict(list)
    expected={(f'{h}-{truth}-{i}',k,h,truth) for h in focus for truth in ('installed','missing') for i in (1,2,3) for k in SETTINGS}
    if len(rows)!=len(expected) or {(r['case'],r['setting'],r['target'],r['truth']) for r in rows}!=expected:
        raise ValueError('需要指定难孔、两种实物状态、三个独立摆位及同组 A/B/C 的完整清单')
    for r in rows:
        k=r['setting'];case=r['case']
        cases[case][k]=r['specimen'].strip()
        if not r['witnessed_by'].strip() or not cases[case][k] or r['ever_green'] not in ('0','1'):
            errors[k].append(case+' 未核对');continue
        if r['truth']=='missing' and r['ever_green']=='1':errors[k].append(case+' 真空孔锁绿')
        if r['truth']=='installed':
            try:t=float(r['tail_s'])
            except ValueError:t=-1
            if t<0 or not math.isfinite(t) or r['ever_green']!='1':errors[k].append(case+' 合格面未完成')
            else:effects[k].append(t)
        flags=[r[f] for f in ('human_readable','manual_center_correct','auto_center_correct')]
        if any(v not in ('0','1') for v in flags): errors[k].append(case+' 缺少原图和孔心复核')
        elif flags[0]=='0':causes[k].append([case,'调整取景或补拍'])
        elif flags[1]=='1' and flags[2]=='0':causes[k].append([case,'修局部定位'])
        elif flags[1]=='0':causes[k].append([case,'核对分类及画质门槛，补独立正负样本'])
    complete=all(len(set(c.values()))==1 and all(c.values()) for c in cases.values())
    def p90(v):
        if not v:return None
        a=sorted(v); x=.9*(len(a)-1); i=int(x)
        return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(x-i)
    stats={k:dict(tail_p90_s=p90(effects[k]),verified_good_faces=len(effects[k]),issues=errors[k],review=causes[k])
           for k in SETTINGS}
    # All observations must be collected before choosing; measured false greens eliminate only their own setting.
    fully_measured=complete and not any('未核对' in e or '缺少' in e for k in SETTINGS for e in errors[k])
    choices=[k for k in SETTINGS if not errors[k] and len(effects[k])==3*len(focus)] if fully_measured else []
    return dict(recommended=min(choices,key=lambda k:(stats[k]['tail_p90_s'],k)) if choices else None,
                paired_specimens=complete,settings=stats)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','compare']);p.add_argument('csv',type=Path)
    p.add_argument('--fixed-view',action='store_true',help='包含 R17、R26、L20、L26 的固定拍摄位验收')
    a=p.parse_args()
    focus=FIXED_FOCUS if a.fixed_view else FOCUS
    if a.action=='prepare':prepare(a.csv,focus)
    else:print(json.dumps(compare(a.csv,focus),indent=2,ensure_ascii=False))
