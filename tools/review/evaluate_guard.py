"""Qualify the image-evidence guard on validation, then replay the frozen comparison."""
import argparse
import shutil
from pathlib import Path

import cv2
from evaluate_v7 import ROOT,SIZE,V6,load,dump,sha,photo,score_cases,References,HolePilot,torch,rule_sha
from guard import OPTIONS,evidence,filtered

SELECTED=ROOT/"guard-selection.json"
REVIEW=ROOT/"review"
PARENT=ROOT/"first-candidate"
GROUP={n:g["name"] for g in load(ROOT/"schema.json")["classes"].values() for n in g["slots"] if n}

def stamp():
    return dict(base=sha(ROOT/"selection.json"),guard=sha(ROOT/"runtime/guard.py"),weight=sha(ROOT/"best.pt"),rules=rule_sha())

def select(device):
    if SELECTED.exists():raise FileExistsError(SELECTED)
    rows=[r for r in load(REVIEW/"audit.json") if r["split"]=="val"]
    assert len(rows)==34
    entry=load(ROOT/"selection.json");pilot=HolePilot(ROOT/"best.pt",ROOT/"schema.json",device=device,references=References())
    variants={k:[] for k in ("base",*OPTIONS)}
    for row in rows:
        im=photo(row);cv2.setRNGSeed(41);out=pilot.detailed(im,rule=entry["rule"])
        signals=evidence(im,out,GROUP)
        for k,cases in variants.items():
            cases.append(dict(number=row["number"],output=filtered(out,signals,k)))
    results={k:score_cases(rows,cases)["reviewed"] for k,cases in variants.items()}
    base=results["base"]["common"]
    # Historical test is never read during rule selection. Retain a change only when
    # validation reduces identity/visibility errors within a one percentage point recall budget.
    qualified=[]
    for k in OPTIONS:
        c=results[k]["common"]
        if not(c["recall"]>=base["recall"]-.01 and c["wrong_id"]<=base["wrong_id"]
               and c["occluded_fp"]<=base["occluded_fp"] and c["out_of_frame_fp"]<=base["out_of_frame_fp"]
               and c["precision"]>=base["precision"] and results[k]["L25"]["tp"]>=results["base"]["L25"]["tp"]-1):
            continue
        reduction=sum(base[z]-c[z] for z in ("wrong_id","occluded_fp","out_of_frame_fp"))
        if reduction>0:qualified.append((reduction,c["f1"],k))
    choice=max(qualified)[2] if qualified else "base"
    dump(SELECTED,dict(choice=choice,hashes=stamp(),validation=[r["number"] for r in rows],metrics=results))
    print("GUARD FROZEN",choice,[(k,r["common"]["tp"],r["common"]["wrong_id"],r["common"]["occluded_fp"],r["common"]["out_of_frame_fp"]) for k,r in results.items()],flush=True)

def regression():
    sel=load(SELECTED);assert sel["hashes"]==stamp()
    if sel["choice"]=="base":return
    rows=[r for r in load(REVIEW/"audit.json") if r.get("original_split")=="test"];assert len(rows)==51
    if not PARENT.exists():PARENT.mkdir()
    for f in ("regression.json","results.json"):
        if not (PARENT/f).exists():shutil.copyfile(REVIEW/f,PARENT/f)
    prior=load(PARENT/"regression.json");report=load(PARENT/"results.json")
    legacy={r["number"]:r["original_truth"] for r in prior}
    cases=[]
    for r,reg in zip(rows,prior):
        assert reg["number"]==r["number"]
        original=reg["v7"];im=photo(r)
        reg["v7"]=filtered(original,evidence(im,original,GROUP),sel["choice"])
        cases.append(dict(number=r["number"],output=reg["v7"]))
    report["models"]["v7"]["scores"]=score_cases(rows,cases,legacy)
    report["models"]["v7"]["latency_scope"]="base without guard; live measurement reported separately"
    report["guard"]={"choice":sel["choice"],"hashes":sel["hashes"]}
    dump(REVIEW/"regression.json",prior);dump(REVIEW/"results.json",report)
    print("REGRESSION",report["models"]["v7"]["scores"]["fixed"]["common"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["select","test"]);args=p.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(2)
    if args.action=="select":select(0)
    else:regression()
