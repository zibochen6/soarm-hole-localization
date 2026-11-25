"""Replay identical camera frames and timestamps, with full-resolution input retained for recovery."""
import collections
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from evaluate_v7 import ROOT,V6,Old,HolePilot,References,SIZE,old_detail,load,dump,rule_sha,sha,torch
from track import follow

CLIPS={"static":"左面停稳 · 线缆贴孔","stance":"左面停稳 · 斜视","left":"左面转动与出画","right":"右面转动与遮挡"}
RAW=V6/"recordings"


def clips(*, encoded=False):
    previous=load_replay()
    for key,label in CLIPS.items():
        yield key,label,archived(key, encoded=encoded),previous[key]
    for p in sorted((ROOT/"field").glob("*/*/clip.json")):
        meta=load(p)
        if meta["role"]=="train" or meta["session"]=="20261124-145558-6b1d9849":continue
        def frames(path=p,m=meta):
            for row in m["frames"]:
                source = path.parent / row["file"]
                yield row["seq"], row["time_s"], source.read_bytes() if encoded else cv2.imread(str(source))
        label=("右面停稳 · 原图复拍" if meta["session"]=="20261124-151655-f0e1c804" else f'{meta["side"]} · {meta["mode"]}')
        yield meta["clip"],label,frames(),meta


def load_replay():
    txt=(V6/"review/frames.js").read_text()
    return {s["id"]:s for s in json.loads(txt.split("=",1)[1].strip().rstrip(";"))}


def archived(key, *, encoded=False):
    if key in ("left","right"):
        times=load(RAW/"motion-time.json")[key];side=key[0].upper()
        cap=cv2.VideoCapture(str(next(RAW.glob(side+"-*.mkv"))))
        for i,t in enumerate(times):
            ok,im=cap.read()
            if not ok:raise IOError(key)
            yield str(i),t-times[0],im
        if cap.read()[0]:raise ValueError(key)
        cap.release();return
    with zipfile.ZipFile(RAW/(key+"-acceptance.zip")) as z:
        rows=json.loads(z.read("frames.json"))
        for r in rows:
            source = z.read(r["file"])
            im = source if encoded else cv2.imdecode(np.frombuffer(source,np.uint8),cv2.IMREAD_COLOR)
            yield str(r["seq"]),r["monotonic"]-rows[0]["monotonic"],im


def stationary(origin,gray,truth):
    measured={}
    for n,q in truth.items():
        x,y=np.rint(q).astype(int)
        patch=origin[y-6:y+7,x-6:x+7];tile=gray[y-11:y+12,x-11:x+12]
        _,quality,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(tile,patch,cv2.TM_CCOEFF_NORMED))
        if quality>=.83 and dx not in (0,10) and dy not in (0,10):
            measured[n]=[q[0]+dx-5,q[1]+dy-5]
    return measured


def tracked(anchor,origin,current,slow=False):
    pts=follow(origin,current,anchor["points"],stationary_only=slow)
    positions={p["id"]:np.array([p["x"],p["y"]]) for p in pts}
    original={p["id"]:np.array([p["x"],p["y"]]) for p in anchor["points"]}
    boxes={}
    for group,b in anchor["boxes"].items():
        common=[n for n in positions if GROUP[n]==group]
        if not common:continue
        offsets=[positions[n]-original[n] for n in common]
        shift=np.median(offsets,axis=0)
        if len(common)==1 and np.linalg.norm(shift)>3:continue
        if np.max(np.linalg.norm(offsets-shift,axis=1))>5:continue
        rect=np.clip(np.array(b["xyxy"])+np.tile(shift,2),0,[450,800,450,800])
        boxes[group]=dict(xyxy=np.round(rect,2).tolist(),**{"pass":"tracked"})
    trace={n:{"stage":("track" if t["stage"]=="shown" and n not in positions else t["stage"])}
           for n,t in anchor["trace"].items() if n in original or n in positions or n[0]==anchor["side"]}
    return dict(side=anchor["side"] if pts else "U",points=pts,trace=trace,boxes=boxes)


def compute(device=0,append_to=None):
    selection=load(ROOT/"selection.json")
    assert selection["rule_sha"]==rule_sha() and selection["sha256"]==sha(ROOT/"best.pt")
    refs=References();old=Old(V6/"best.pt",V6/"schema.json",device=device,references=refs)
    new=HolePilot(ROOT/"best.pt",ROOT/"schema.json",device=device,references=refs)
    motion_truth=load(ROOT/"audit/motion-truth.json")
    rows=load(append_to) if append_to else [];summary={}
    existing={r["scene"] for r in rows}
    for key,title,frames,meta in clips():
        if key in existing:continue
        folder=ROOT/"review/video"/key;folder.mkdir(parents=True,exist_ok=True)
        then=-100;start_index=len(rows);anchor={};source=CLIPS.get(key)
        clip_truth={}
        if not source:
            path=ROOT/"field"/meta["session"]/key/"truth.json"
            if path.exists():clip_truth=load(path)
        for idx,(seq,stamp,native) in enumerate(frames):
            small=cv2.resize(native,SIZE,interpolation=cv2.INTER_AREA);gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            if idx==0:origin=gray
            if stamp-then>=.45 or not anchor:
                cv2.setRNGSeed(41);ref=refs.infer(small);last=gray;then=stamp
                anchor=dict(v6=old_detail(old,small,ref),v7=new.detailed(native,ref,selection["rule"]))
                out=anchor
            else:out={tag:tracked(p,last,gray,stamp-then>=1.1) for tag,p in anchor.items()}
            if source:
                archive=meta["frames"][idx];assert str(archive["id"])==seq
                coords=dict(archive.get("truth",{}));hidden=archive.get("hidden",{})
                if key in ("static","stance"):
                    centers=({"L20":[367.8,471.5],"L21":[406,484]} if key=="static" else {"L20":[371,475],"L21":[405,486.8]})
                    coords.update(stationary(origin,gray,centers))
                else:coords.update(motion_truth["L" if key=="left" else "R"].get(str(idx),{}))
                role="archive";yaw=pitch=None;side="R" if key=="right" else "L";mode="turn" if key in ("left","right") else "static";session=key
            else:
                role=meta["role"];session=meta["session"];side=meta["side"];mode=meta["mode"];yaw=meta["yaw"];pitch=meta["pitch"]
                coords={};hidden={}
                if session=="20261124-151655-f0e1c804":
                    side="R"
                    coords=stationary(origin,gray,{"R13":[108.5,423],"R14":[140,413.5],"R15":[116.7,455.5],"R16":[149.2,448.7],"R17":[127.5,436.2]})
            truth={n:{"state":"visible","group":GROUP[n],"xy":xy} for n,xy in coords.items()}
            truth.update({n:{"state":status,"group":GROUP[n]} for n,status in hidden.items()})
            complete=False
            if seq in clip_truth:
                target=clip_truth[seq];truth=target["truth"];complete=target.get("complete") is True
                if mode=="turn":yaw,pitch=target.get("yaw"),target.get("pitch")
            elif mode=="turn":yaw=pitch=None
            fname=f"{idx:04d}.jpg";cv2.imwrite(str(folder/fname),small,[cv2.IMWRITE_JPEG_QUALITY,89])
            rows.append(dict(scene=key,sceneName=title,seq=seq,t=round(stamp,4),side=side,role=role,session=session,
                             yaw=yaw,pitch=pitch,mode=mode,complete=complete,photo=f"video/{key}/{fname}",
                             truth=truth,keyframe=then==stamp,**out))
        summary[key]=len(rows)-start_index
        print(key,summary[key],flush=True)
    dump(append_to or ROOT/"review/replay.json",rows);print(summary,flush=True)


GROUP={s:g["name"] for g in load(ROOT/"schema.json")["classes"].values() for s in g["slots"] if s}
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--append-to",type=Path)
    args=parser.parse_args();torch.set_num_threads(2);cv2.setNumThreads(2);compute(append_to=args.append_to)
