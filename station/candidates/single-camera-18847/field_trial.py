"""Prepare and time an operator-blind, paired single-camera field study."""
import argparse
import csv
import json
import math
import os
import fcntl
from pathlib import Path
import random
import sys
import time

RISK_HOLES='L05 L20 L21 R01 R02 R06 R07 R11 R17 R22 R23 R26'.split()
CATALOG={f'{s}{n:02d}' for s,maxn in [('L',26),('R',27)] for n in range(1,maxn+1)}
VERSION='8869a299c68f74b45b2feb42174ab84a606622c2fe8bfceb4fa5508acbca54a9'
PROJECT=Path(__file__).resolve().parents[3]
AUDIT=['specimen','assigned','verified','truth_inspector','identity_inspector']
PAIRED='specimen truth human system human_s system_s feedback_s rescans interventions'.split()

def save_csv(path,fields,rows):
    other=path.with_suffix('.tmp')
    with other.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    other.replace(path)

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def prepare(folder):
    # Blind labels have no relation to the assigned defect. Independent observations are filled by people.
    folder.mkdir(parents=True,exist_ok=False,mode=0o700)
    (folder/'receipts').mkdir()
    rng=random.SystemRandom()
    identities=[f'W{i:02d}' for i in range(1,43)]; rng.shuffle(identities)
    assignments={}; tasks=[]
    for codes,truth in [(identities[:30],['pass']*30),(identities[30:],list(RISK_HOLES))]:
        rng.shuffle(truth)
        for i,(code,hole) in enumerate(zip(codes,truth)):
            assignments[code]=hole
            for leg in (1,2):
                method=['human','system'][(i+leg)%2]
                operator=['A','B'][(i//2+leg)%2]
                tasks.append(dict(leg=leg,operator=operator,specimen=code,method=method))
    rng.shuffle(tasks); tasks.sort(key=lambda x:x['leg'])
    save_csv(folder/'工序.csv',['leg','operator','specimen','method'],tasks)
    save_csv(folder/'协调员真值.csv',AUDIT,[dict(specimen=c,assigned=assignments[c]) for c in sorted(assignments)])
    print(f'{len(assignments)} 个盲号、{len(tasks)} 次检查。真值表仅由独立核对人持有。')

def number(prompt,integer=False):
    while True:
        try:
            v=int(input(prompt)) if integer else float(input(prompt))
            if v>=0 and math.isfinite(v): return v
        except ValueError: pass
        print('请输入非负有效数值。')

def ask(prompt,choices):
    while True:
        v=input(prompt).strip()
        if v in choices:return v
        print('可用值',', '.join(sorted(choices)))

def run_time(folder,operator,name):
    if not name.strip():raise ValueError('请填写操作员代号')
    schedule=read_csv(folder/'工序.csv')
    for leg in ('1','2'):
        unfinished=[t for t in schedule if t['leg']==leg and not receipt(folder,t).exists()]
        if not unfinished:continue
        tasks=[t for t in unfinished if t['operator']==operator]
        if not tasks:print('本轮该操作员已完成，等另一人完成此轮。');return
        t=tasks[0]
        break
    else: print('全部计时已登记');return
    dest=receipt(folder,t); is_system=t['method']=='system'
    print(t['specimen'], '18847 辅助检查' if is_system else '纯人工目检', '第'+leg+'轮')
    checkpoint=dest.with_suffix('.in-progress')
    if not checkpoint.exists():
        input('工件仍在待检区。拿起工件同时按回车开始：')
        with checkpoint.open('x') as f:
            json.dump(dict(operator=name,wall=time.time(),start=time.monotonic()),f)
    started=json.loads(checkpoint.read_text())
    if started['operator']!=name:raise ValueError('这次计时属于另一名操作员')
    if 'elapsed' not in started:
        input('分流实际完成后按回车停止；若需复核继续计时，放弃本件也按回车记未完成：')
        elapsed=time.monotonic()-started['start']
        if elapsed<0 or abs(elapsed-(time.time()-started['wall']))>5:raise ValueError('系统时钟变化，请在研究记录中登记本次中断')
        started.update(elapsed=round(elapsed,3))
        atomic_json(checkpoint,started)
    outcome=ask('结论 [pass 合格 / missing 缺装 / review 未完成]：',{'pass','missing','review'})
    hole=ask('核实的缺装孔号：',CATALOG) if outcome=='missing' else ''
    row=dict(**t,name=name,seconds=started['elapsed'],outcome=outcome,observed_hole=hole)
    if is_system:
        row.update(piece=int(number('18847 本次工件号：',True)),feedback_s=number('停稳到首次可见反馈秒数（现场观察）：'),
                   rescans=number('补拍次数：',True),interventions=number('人工介入次数：',True),
                   review_holes=number('实际人工复核的孔数：',True))
    tmp=dest.with_suffix('.complete.tmp')
    tmp.write_text(json.dumps(row,ensure_ascii=False))
    os.link(tmp,dest)  # Atomically publish a complete, write-once receipt.
    tmp.unlink();checkpoint.unlink()
    print(f"已记录 {row['seconds']:.2f} 秒。")

def receipt(folder,t):
    return folder/'receipts'/f"{t['specimen']}-{t['method']}.json"

def atomic_json(path,data):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)

def screen_summary(paths, included, good_pieces):
    visits={}
    for path in paths:
        for v in json.loads(path.read_text())['visits']:
            if str(v['piece']) not in included:continue
            key=(v['stream'],v['piece'],v['side'],v['active_from'])
            if key not in visits or len(v['marks'])>=len(visits[key]['marks']):
                visits[key]=v
    rows=[];lags=[];first_frame={};first_stable={}
    for v in visits.values():
        m=v['milestones']
        origin=float(v['first_verified_frame']['at'])
        sec=lambda event:round(event['at']-origin,3) if event else None
        done=m.get('turn_allowed') or m.get('passed')
        tail=(done['at']-m['remaining_three']['at']) if done and 'remaining_three' in m else None
        rows.append(dict(piece=v['piece'],side=v['side'],stream=v['stream'],active_from=v['active_from'],
                         first_source_seq=v['first_verified_frame']['seq'],first_stable_s=sec(m.get('first_stable')),
                         remaining_three_s=sec(m.get('remaining_three')),end_s=sec(done),last_three_s=tail))
        lags.extend(1000*(mark['at']-mark['commit_at']) for mark in v['marks'])
        pair=(str(v['piece']),v['side'])
        if pair[0] in good_pieces:
            first_frame[pair]=min(origin,first_frame.get(pair,origin))
            if m.get('first_stable') and v['marks']:
                at=m['first_stable']['at']
                first_stable[pair]=min(at,first_stable.get(pair,at))
    def quantile(values,q):
        if not values:return None
        a=sorted(values);x=q*(len(a)-1);lo=int(x)
        return round(a[lo]+(x-lo)*(a[min(lo+1,len(a)-1)]-a[lo]),3)
    first={side:[at-first_frame[pair] for pair,at in first_stable.items() if pair[1]==side] for side in 'LR'}
    first_p90={s:quantile(v,.90) for s,v in first.items()}
    lag_p95=quantile(lags,.95)
    complete=len(good_pieces)==30 and all(len(first[s])==30 for s in 'LR')
    return dict(visits=rows,by_side_first_p90_s=first_p90,good_faces_timed={s:len(v) for s,v in first.items()},
                commit_to_visible_p95_ms=lag_p95,painted_confirmations=len(lags),complete=complete,
                within_limits=bool(complete and lag_p95 is not None and lag_p95<=300 and max(first_p90.values())<=3))

def movement(folder,name):
    input('手仍在待检区，拿起练习件时按回车：')
    started=time.monotonic()
    input('完成同样的摆放、翻面、放件后按回车：')
    row=dict(name=name,seconds=round(time.monotonic()-started,3))
    with (folder/'movement.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(row['seconds'],'秒')

def report(folder,ledger_path=None,screens=()):
    sys.path.insert(0,str(PROJECT/'src'))
    from station_timing import station_report
    schedule=read_csv(folder/'工序.csv'); audit=read_csv(folder/'协调员真值.csv')
    if len(audit)!=42 or len({a['specimen'] for a in audit})!=42 or sorted(a['assigned'] for a in audit)!=sorted(['pass']*30+RISK_HOLES):
        raise ValueError('试验清单不符合 30 个合格件和 12 个指定缺装孔')
    planned={(t['specimen'],t['method']):t for t in schedule}
    ledger=json.loads(ledger_path.read_text()) if ledger_path else {}
    issues=[]; pairs=[]; assigned_operators={}; used_pieces=set(); good_pieces=set(); checked=0; correct_missing=0; reviews=[]
    holds=[]; receipt_count=0
    for a in audit:
        code=a['specimen']; readings={}
        for method in ('human','system'):
            t=planned[code,method]; p=receipt(folder,t)
            if not p.exists():continue
            receipt_count+=1
            r=json.loads(p.read_text())
            if any(t[k]!=r[k] for k in t) or not r['name'].strip() or not math.isfinite(r['seconds']) or r['seconds']<=0:
                raise ValueError('计时记录与工序不一致 '+code)
            assigned_operators.setdefault(t['operator'],set()).add(r['name'])
            readings[method]=r
        if len(readings)!=2:continue
        human,system=readings['human'],readings['system']
        if human['name']==system['name']: issues.append(code+' 同一人重复检查')
        if not a['verified'] or not a['truth_inspector'].strip() or not a['identity_inspector'].strip():
            holds.append(code+' 待实物真值或换件归属核对');continue
        if a['truth_inspector'] in (human['name'],system['name']) or a['verified']!=a['assigned']:
            issues.append(code+' 未独立确认指定挑战')
        hole=a['verified']; truth='pass' if hole=='pass' else 'missing'
        if hole!='pass' and hole not in CATALOG:raise ValueError(code+' 真值孔号错误')
        key=str(system['piece']); proof=ledger.get('pieces',{}).get(key)
        if key in used_pieces:issues.append(code+' 工件号重复')
        used_pieces.add(key)
        if truth=='pass':good_pieces.add(key)
        if not proof or not proof['observations']:holds.append(code+' 缺少候选工件证据')
        else:
            checked+=1
            if (proof['repeated_exposures'] or not proof['photo_links_ok'] or set(proof['models'])!={VERSION}):
                issues.append(code+' 图像归属或模型版本异常')
            if truth=='missing' and (hole in proof['machine_green'] or hole in proof['manual_green'] or proof['passed']):
                issues.append(code+' 空孔曾确认已装或整件曾通过')
            if truth=='pass' and not proof['passed']:issues.append(code+' 合格件尚未试检通过')
        if truth=='missing' and system['outcome']=='missing' and system['observed_hole']==hole:correct_missing+=1
        if system['outcome']!=truth or (truth=='missing' and system['observed_hole']!=hole):
            issues.append(code+' 分流未完成或错误')
        if human['outcome']=='review':holds.append(code+' 人工对照未完成')
        reviews.append(system['review_holes'])
        pairs.append(dict(specimen=code,truth=truth,human=human['outcome'],system=system['outcome'],
                          human_s=human['seconds'],system_s=system['seconds'],**{k:system[k] for k in PAIRED[-3:]}))
    if any(len(v)>1 for v in assigned_operators.values()):issues.append('同一操作员代号对应多位计时者')
    if any(len(v)!=1 for v in assigned_operators.values()) or len(set.union(set(),*assigned_operators.values()))!=2:
        holds.append('需要两位独立操作员')
    if not ledger or ledger.get('mode')!='binary_pilot' or ledger.get('integrity')!='ok':holds.append('待导出完整候选库审计')
    save_csv(folder/'paired.csv',PAIRED,pairs)
    stats=station_report(folder/'paired.csv') if pairs else None
    ratio=stats['timing']['system_s']['p90']/stats['timing']['human_s']['p90'] if stats else None
    qualifies=len(pairs)==42 and checked==42 and correct_missing==12 and not issues and not holds and ratio<=.70
    screen=screen_summary(screens,used_pieces,good_pieces)
    if not screen['complete']:holds.append('待采齐 30 个合格件左右两面的屏幕计时')
    result=dict(planned=42,recorded_legs=receipt_count,paired=len(pairs),unpaired_or_unverified=42-len(pairs),
                checked_ledgers=checked,defects_correctly_isolated=correct_missing,total_reviewed_holes=sum(reviews),
                incomplete_checks=holds,failures=issues,p90_ratio=ratio,whole_piece_target_met=bool(qualifies),
                acceptance=bool(qualifies and screen['within_limits']),
                provisional=bool(len(pairs)<42 or holds),statistics=stats)
    result['screen_timing']=screen
    atomic_json(folder/'report.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); sp=p.add_subparsers(dest='cmd',required=True)
    for name in ('prepare','time','report','movement'):
        sub=sp.add_parser(name);sub.add_argument('folder',type=Path)
        if name=='time':
            sub.add_argument('--operator',choices=['A','B'],required=True);sub.add_argument('--name',required=True)
        if name=='movement':sub.add_argument('--name',required=True)
        if name=='report':
            sub.add_argument('--ledger',type=Path);sub.add_argument('--screen',action='append',type=Path,default=[])
    a=p.parse_args()
    if a.cmd=='prepare':prepare(a.folder)
    elif a.cmd=='movement':movement(a.folder,a.name)
    elif a.cmd=='time':
        with (a.folder/('operator-'+a.operator+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run_time(a.folder,a.operator,a.name)
    else: print(json.dumps(report(a.folder,a.ledger,a.screen),ensure_ascii=False,indent=2))
if __name__=='__main__':
    main()
