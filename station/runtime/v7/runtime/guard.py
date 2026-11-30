"""Reject unsupported reference transfers and solitary detections on occluding material."""
import math
from collections import defaultdict
from pathlib import Path
import json

import cv2
import numpy as np
from v7_predict import HolePilot as BasePilot, SIZE, ellipse_center, plastic

OPTIONS=("reference","reference-material","reference-material-relative")
ROOT=Path(__file__).resolve().parents[1]


def evidence(native,out,groups):
    small=cv2.resize(native,SIZE,interpolation=cv2.INTER_AREA)
    siblings=defaultdict(list)
    for p in out["points"]:siblings[groups[p["id"]]].append(p)
    result={}
    for group,points in siblings.items():
        for p in points:
            name=p["id"];q=np.array([p["x"],p["y"]]);method=p["method"]
            raw=out["trace"].get(name,{}).get("raw_xy")
            if method=="reference":
                if raw is not None and math.dist(q,raw)>12:
                    result[name]="reference"
                    continue
                if raw is None and len(points)<3 and group not in out["boxes"]:
                    result[name]="reference"
                    continue
            if len(points)<=2 and method not in ("both","measured-layout") and not plastic(small,q):
                if ellipse_center(native,q,native.shape[1]/450,small) is None:
                    result[name]="material"
                    continue
            if method not in ("plate","plate-rim") or raw is None or math.dist(q,raw)<3:continue
            shifts=[]
            for other in points:
                o=other["id"];r=out["trace"].get(o,{}).get("raw_xy")
                if o!=name and r is not None:shifts.append(np.array([other["x"],other["y"]])-r)
            if len(shifts)<2 or np.linalg.norm(q-raw-np.median(shifts,axis=0))<=5:continue
            if ellipse_center(native,q,native.shape[1]/450,small) is None:
                result[name]="relative"
    return result


def filtered(out,flags,choice):
    allowed=set(choice.split("-"))
    removed={n:r for n,r in flags.items() if r in allowed}
    if not removed:return out
    trace=dict(out["trace"])
    for n,r in removed.items():
        trace[n]={**trace[n],"stage":"filter","reason":r}
    points=[p for p in out["points"] if p["id"] not in removed]
    return {**out,"side":out["side"] if points else "U","points":points,"trace":trace}


class GuardedPilot(BasePilot):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.choice=json.loads((ROOT/"guard-selection.json").read_text())["choice"]
        self.groups={n:g["name"] for g in self.slots.values() for n in g["slots"] if n}

    def detailed(self,native,ref=None,rule="full"):
        out=super().detailed(native,ref,rule)
        return filtered(out,evidence(native,out,self.groups),self.choice)
