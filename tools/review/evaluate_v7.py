"""Freeze on validation, then compare v6 and v7 on identical native inputs on Jetson."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT=Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
V6=Path(os.environ.get("SOARM_V6",ROOT.parent/"soarm-hole-v6"))
PILOT=Path(os.environ["SOARM_PILOT"]) if "SOARM_PILOT" in os.environ else ROOT.parents[2]/"workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"
SUPPORT=Path(os.environ.get("SOARM_SUPPORT",ROOT.parent/"soarm-hole-v5-model"))
sys.path[:0]=[str(ROOT/"runtime"),str(PILOT),str(SUPPORT)]
from evaluate import fixture_checks, score_points, summarize
from locator import References
from live_predict import HolePilot as Old
from v7_predict import HolePilot, SIZE, observe

COMMON={f"L{i:02d}" for i in range(1,25)}|{f"R{i:02d}" for i in range(1,28)}
NEW={"L26","L27","L28"}
FIELDS={"common":COMMON,"L25":{"L25"},"new":NEW,"L20-L21":{"L20","L21"},"R13-R17":{f"R{i}" for i in range(13,18)},**{n:{n} for n in sorted(NEW)}}


def load(path):return json.loads(path.read_text())
def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rule_sha():
    h=hashlib.sha256()
    for path in (ROOT/"runtime/v7_predict.py",ROOT/"runtime/layout.json",PILOT/"live_predict.py",PILOT/"left_plates.py",PILOT/"track.py",PILOT/"locator.py"):h.update(path.read_bytes())
    return h.hexdigest()


def photo(row):
    p=ROOT/row["source"]/row["file"]
    if not p.exists() and row["source"]=="source-photos":p=ROOT.parent/"soarm-hole-v1/images"/row["file"]
    native=cv2.imread(str(p))
    if native is None or native.shape[:2]!=(2560,1440):raise ValueError(str(p))
    return native


def old_detail(pilot,small,ref):
    result=pilot.pose.predict(small,device=pilot.device,imgsz=640,conf=.22,iou=.70,max_det=40,verbose=False)[0]
    boxes,raw=observe(result,pilot.slots)
    side,points=pilot.fuse(small,result,ref)
    shown={p["id"] for p in points}
    trace={}
    for cid_s,g in pilot.slots.items():
        cid=int(cid_s)
        for n in g["slots"]:
            if not n:continue
            value=raw.get(cid,{}).get(n)
            state="shown" if n in shown else "region" if cid not in boxes else "keypoint" if not value or value[1]<.55 else "filter"
            trace[n]={"stage":state}
            if value:trace[n].update(confidence=round(value[1],3),raw_xy=np.round(value[0],2).tolist())
    return dict(side=side,points=points,boxes={pilot.slots[str(k)]["name"]:v for k,v in boxes.items()},trace=trace)


def evaluate(rows,pilot,refs,legacy=None,old=False,rule="full",reference_cache=None):
    cases=[]; elapsed=[]
    for row in rows:
        native=photo(row); small=cv2.resize(native,SIZE,interpolation=cv2.INTER_AREA)
        start=time.perf_counter();cv2.setRNGSeed(41)
        if reference_cache is None:ref=refs.infer(small)
        else:
            if row["number"] not in reference_cache:reference_cache[row["number"]]=refs.infer(small)
            ref=reference_cache[row["number"]]
        detail=old_detail(pilot,small,ref) if old else pilot.detailed(native,ref,rule)
        if torch.cuda.is_available():torch.cuda.synchronize()
        elapsed.append((time.perf_counter()-start)*1000)
        cases.append(dict(number=row["number"],output=detail))
    summary=score_cases(rows,cases,legacy)
    return summary,cases,{"n":len(elapsed),"p50_ms":round(float(np.median(elapsed)),1),"p95_ms":round(float(np.percentile(elapsed,95)),1)}


def score_cases(rows,cases,legacy=None):
    grouped={k:[] for k in FIELDS}
    frozen={k:[] for k in ("common","L25","L20-L21","R13-R17")}
    for row,case in zip(rows,cases):
        assert row["number"]==case["number"]
        pred={p["id"]:{"xy":[p["x"],p["y"]]} for p in case["output"]["points"]}
        for name,allowed in FIELDS.items():
            # An unconfirmed label supplies neither a positive nor a negative example.
            known=allowed-{n for n,t in row["truth"].items() if t["state"]=="uncertain"}
            grouped[name].append(score_points(row["truth"],pred,known))
        if legacy:
            truth=legacy[row["number"]]
            for key in frozen:frozen[key].append(score_points(truth,pred,FIELDS[key]))
    return dict(reviewed={k:summarize(v) for k,v in grouped.items()},
                fixed={k:summarize(v) for k,v in frozen.items()} if legacy else {})


def validation(rows,device,paths):
    refs=References();cache={};ranking=[];out=ROOT/"validation";out.mkdir(exist_ok=True)
    for p in paths:
        pilot=HolePilot(p,ROOT/"schema.json",device=device,references=refs)
        for rule in ("full","strict"):
            key=p.stem+"-"+rule;decision_file=out/(key+".json")
            if decision_file.exists():
                entry=load(decision_file)
                if (entry["sha256"],entry["rule_sha"])!=(sha(p),rule_sha()):raise RuntimeError("Stale validation: "+key)
            else:
                result,_,_=evaluate(rows,pilot,refs,rule=rule,reference_cache=cache)
                s=result["reviewed"]; c=s["common"]
                quality=.57*c["f1"]+.12*s["new"]["f1"]+.08*s["L25"]["f1"]+.13*s["R13-R17"]["f1"]+.10*s["L20-L21"]["f1"]
                # Penalize false assertions on invisible slots and wrong IDs before comparing near-ties.
                quality-=.006*c["out_of_frame_fp"]+.003*c["occluded_fp"]+.003*c["wrong_id"]
                entry=dict(weight=p.name,rule=rule,score=quality,metrics=s,sha256=sha(p),rule_sha=rule_sha(),n=len(rows))
                dump(decision_file,entry)
            print(key,round(entry["score"],4),entry["metrics"]["common"]["tp"],flush=True)
            ranking.append(entry)
    return ranking


def main():
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("development","select","test"));parser.add_argument("--device",default="0")
    parser.add_argument("--weights",nargs="*",type=Path)
    args=parser.parse_args();device=int(args.device) if args.device.isdecimal() else args.device
    torch.set_num_threads(2);cv2.setNumThreads(2);fixture_checks()
    audit=load(ROOT/"review/audit.json");selection=ROOT/"selection.json"
    if args.action in ("development","select"):
        if selection.exists():raise RuntimeError("Candidate already frozen")
        rows=[r for r in audit if r["split"]=="val"];assert len(rows)==34
        folder=ROOT/"runs/v7/weights"
        paths=args.weights or sorted(folder.glob("epoch*.pt"))+[folder/"best.pt",folder/"last.pt"]
        ranked=validation(rows,device,paths)
        if args.action=="development":return
        winner=max(ranked,key=lambda r:r["score"])
        shutil.copyfile(folder/winner["weight"],ROOT/"best.pt")
        selected={k:winner[k] for k in ("weight","sha256","rule","rule_sha","score")}
        selected.update(validation_numbers=[r["number"] for r in rows],splits=sha(ROOT/"manifest.json"),
                        validation_runs=len(ranked),device=str(device))
        dump(selection,selected);print("FROZEN",selected,flush=True);return
    sel=load(selection)
    assert sel["sha256"]==sha(ROOT/"best.pt") and sel["rule_sha"]==rule_sha() and sel["splits"]==sha(ROOT/"manifest.json")
    rows=[r for r in audit if r.get("original_split")=="test"];assert len(rows)==51
    legacy={r["number"]:r["truth"] for r in load(V6/"fixtures/test/truth.json")}
    refs=References();results={};sets=[]
    baseline=Old(V6/"best.pt",V6/"schema.json",device=device,references=refs)
    candidate=HolePilot(ROOT/"best.pt",ROOT/"schema.json",device=device,references=refs)
    # Warm up each full path separately. Per-frame times include fresh reference matching.
    for tag,model in (("v6",baseline),("v7",candidate)):
        warm=photo(rows[0]);sm=cv2.resize(warm,SIZE,interpolation=cv2.INTER_AREA)
        if tag=="v6":old_detail(model,sm,refs.infer(sm))
        else:model.detailed(warm,rule=sel["rule"])
        summary,cases,latency=evaluate(rows,model,refs,legacy,old=(tag=="v6"),rule=sel["rule"])
        results[tag]={"scores":summary,"latency":latency};sets.append(cases)
    bundle=[dict(number=r["number"],photo=r["photo"],side=r["side"],truth=r["truth"],original_truth=legacy[r["number"]],
                 boxes=r["boxes"],v6=a["output"],v7=b["output"]) for r,a,b in zip(rows,*sets)]
    dump(ROOT/"review/regression.json",bundle)
    dump(ROOT/"review/results.json",dict(models=results,selection=sel));print("REGRESSION",[(k,v["scores"]["fixed"]["common"]["tp"],v["latency"]) for k,v in results.items()],flush=True)


if __name__=="__main__":main()
