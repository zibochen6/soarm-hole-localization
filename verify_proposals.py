"""Learn a conservative output verifier on training frames, then qualify on validation only."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from evaluate_v7 import ROOT, SIZE, HolePilot, References, load, photo, torch, dump
from v7_predict import ellipse_center, plastic

def features(img,small,out,p):
    q=np.array([p["x"],p["y"]]); tid=p["id"]; group=GROUP[tid]
    tr=out["trace"].get(tid,{});raw=tr.get("raw_xy")
    peers=[z for z in out["points"] if z["id"]!=tid and GROUP.get(z["id"])==group]
    anchors=[np.array([v["x"],v["y"]])-out["trace"][v["id"]]["raw_xy"] for v in peers if "raw_xy" in out["trace"].get(v["id"],{})]
    delta=np.linalg.norm(q-raw) if raw else 25.
    relative=np.linalg.norm(q-raw-np.median(anchors,axis=0)) if raw and len(anchors)>=2 else 18.
    box=out["boxes"].get(group,{})
    c=ellipse_center(img,q,img.shape[1]/450,small)
    return dict(method=p["method"],conf=round(tr.get("confidence",0),3),region=round(box.get("confidence",0),3),
                peers=len(peers),delta=round(float(delta),1),relative=round(float(relative),1),
                rim=round(float(np.linalg.norm(c-q)),1) if c is not None else 10.,plastic=bool(plastic(small,q)))

def extract(part,device):
    assert part in ("train","val")
    refs=References();sel=load(ROOT/"selection.json");pilot=HolePilot(ROOT/"best.pt",ROOT/"schema.json",device=device,references=refs)
    rows=[r for r in load(ROOT/"review/audit.json") if r["split"]==part]; records=[]
    for i,r in enumerate(rows):
        img=photo(r);small=cv2.resize(img,SIZE,interpolation=cv2.INTER_AREA);cv2.setRNGSeed(41)
        out=pilot.detailed(img,rule=sel["rule"]);truth=r["truth"]
        true={n:t["xy"] for n,t in truth.items() if t["state"]=="visible"}
        for p in out["points"]:
            xy=(p["x"],p["y"]);n=p["id"];f=features(img,small,out,p)
            t=truth.get(n,{})
            status="hit" if n in true and math.dist(true[n],xy)<=5 else "wrong" if any(o!=n and math.dist(v,xy)<=5 for o,v in true.items()) else t.get("state","unexpected")
            records.append(dict(frame=r["number"],id=n,status=status,**f))
        if i%30==0:print(part,i,flush=True)
    dump(ROOT/"validation"/("observations-"+part+".json"),records)
    print(part,Counter(r["status"] for r in records),flush=True)

GROUP={n:g["name"] for g in load(ROOT/"schema.json")["classes"].values() for n in g["slots"] if n}
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("part",choices=("train","val"));ap.add_argument("--device",default="cpu")
    args=ap.parse_args();cv2.setNumThreads(2);torch.set_num_threads(3);extract(args.part,int(args.device) if args.device.isdigit() else args.device)
