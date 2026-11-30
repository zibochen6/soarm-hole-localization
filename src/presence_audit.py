"""Score exported workpiece reports against a separately recorded physical assembly checklist."""
import argparse
import json
from pathlib import Path
from statistics import mean


def audit(file):
    trials=json.loads(file.read_text())
    if not isinstance(trials,list) or not trials:
        raise ValueError('需要至少一件带独立实物记录的试检')
    results=[]
    used=set()
    for case in trials:
        report_path=(file.parent/case['report']).resolve()
        if report_path in used:
            raise ValueError('同一份工件报告不能重复统计')
        used.add(report_path)
        report=json.loads(report_path.read_text())
        required={h['hole'] for h in report['holes']}
        missing=set(case['missing'])
        changes={int(k):set(v) for k,v in case.get('missing_after_event',{}).items()}
        known_events={e['id'] for e in report['history']}
        if (not required or not missing<=required or not changes.keys()<=known_events
                or any(not state<=required for state in changes.values())):
            raise ValueError('实物清单的孔号或装配变更时刻不在本次报告中')
        states={}
        errors=[]
        wrong_release=False
        for event in report['history']:
            h=event['hole']
            states[h]=event['status']
            if event['source']=='model' and event['status']=='installed' and h in missing:
                errors.append(dict(hole=h,event=event['id']))
            if missing and all(states.get(v)=='installed' for v in required):
                wrong_release=True
            if event['id'] in changes:
                missing=changes[event['id']]
        results.append(dict(report=case['report'],piece=report['piece'],missing_marked_green=errors,
                            wrong_release=wrong_release,first_view_camera_installed=report['first_view_camera_installed'],
                            required=report['required'],physical_checks=report['physical_checks'],
                            rescans=report['rescans'],passed=report['passed'],seconds=report['seconds']))
    times=[r['seconds'] for r in results if r['passed'] and r['seconds'] is not None]
    return dict(workpieces=len(results),missing_green_events=sum(len(r['missing_marked_green']) for r in results),
                wrong_releases=sum(r['wrong_release'] for r in results),
                first_view_fraction=sum(r['first_view_camera_installed'] for r in results)/sum(r['required'] for r in results),
                mean_rescans=mean(r['rescans'] for r in results),mean_manual_holes=mean(r['physical_checks'] for r in results),
                completed_timed=len(times),mean_completed_seconds=mean(times) if times else None,cases=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',type=Path)
    try:
        print(json.dumps(audit(p.parse_args().cases),ensure_ascii=False,indent=2))
    except (OSError,KeyError,TypeError,ValueError) as e:
        p.exit(2,str(e)+'\n')
