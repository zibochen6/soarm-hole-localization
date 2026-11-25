"""Export complete, operator-measured rounds into separate train/val/blind folders.

truth.json lives beside clip.json, keyed by camera sequence. Coordinates are on the
450x800 review image. Turning footage can carry individually measured yaw/pitch.
This writes a new snapshot and never updates a frozen model or historical split.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
SIZE = (450,800)


def read(path):
    return json.loads(path.read_text())


def scan(field, schema, known, usage=None):
    ids = {g["name"]: list(g["slots"]) for g in schema["classes"].values()}
    by_side = {side: {n for slots in ids.values() for n in slots if n and n.startswith(side)} for side in "LR"}
    skipped = Counter()
    roles = {}
    pose_roles = {}
    session_roles = {}
    rows = []
    for path in sorted(field.glob("*/*/clip.json")):
        meta = read(path)
        session = read(path.parents[1]/"session.json")
        acquisition = session["role"]
        designation = (usage or {}).get(meta["clip"])
        if acquisition == "unmeasured" and not designation:
            skipped["unmeasured_frames"] += len(meta["frames"])
            continue
        if (acquisition, session["session"]) != (meta["role"],meta["session"]):
            raise ValueError(f"Inconsistent role or pose source at {path}")
        if acquisition == "unmeasured":
            if designation["session"] != session["session"] or not designation.get("pose_group"):
                raise ValueError(f"Inconsistent reviewed usage at {path}")
            role = designation["usage"]
            group = designation["pose_group"]
            if pose_roles.setdefault(group, role) != role:
                raise ValueError(f"Pose group {group} intersects two splits")
        else:
            role = acquisition
            if designation or meta["angle_source"] != "operator_start":
                raise ValueError(f"Inconsistent measured session at {path}")
        if role not in ("train","val","blind") or session_roles.setdefault(session["session"], role) != role:
            raise ValueError(f"Inconsistent split at {path}")
        labels = read(path.parent/"truth.json") if (path.parent/"truth.json").is_file() else {}
        for frame in meta["frames"]:
            seq = str(frame["seq"])
            if roles.setdefault(seq,role)!=role:
                raise ValueError(f"Camera frame {seq} intersects two roles")
            target = labels.get(seq,{})
            truth = target.get("truth",{})
            if (acquisition=="unmeasured" and target.get("reviewed") is not True) or target.get("complete") is not True or set(truth)!=by_side[meta["side"]] or any(t.get("state")=="uncertain" for t in truth.values()):
                skipped[role+"_awaiting_truth"] += 1
                continue
            for name,t in truth.items():
                if t["state"] not in ("visible","occluded","out_of_frame"):raise ValueError((seq,name,t))
                if t["state"]=="visible" and (len(t["xy"])!=2 or not all(0<=x<lim for x,lim in zip(t["xy"],SIZE))):
                    raise ValueError((seq,name,t["xy"]))
            yaw,pitch=(target.get("yaw"),target.get("pitch")) if meta["mode"]=="turn" else (meta["yaw"],meta["pitch"])
            if acquisition == "unmeasured":
                yaw=pitch=None
            elif any(a is None or not math.isfinite(a) or abs(a)>45 for a in (yaw,pitch)):
                skipped[role+"_awaiting_pose"] += 1
                continue
            image=path.parent/frame["file"]
            if image.resolve().parent!=path.resolve().parent:raise ValueError(image)
            digest=hashlib.sha256(image.read_bytes()).hexdigest()
            if acquisition=="unmeasured" and digest!=target.get("sha256"):
                raise ValueError(f"Reviewed image has changed: {image}")
            if digest in known:
                if known[digest]!=role:raise ValueError(f"Cross-split duplicate at {image}")
                skipped["duplicate"]+=1
                continue
            known[digest]=role
            rows.append(dict(file=str(image),session=session["session"],role=role,acquisition_role=acquisition,seq=seq,side=meta["side"],
                             utc=frame["utc"],mode=meta["mode"],yaw=yaw,pitch=pitch,truth=truth,sha256=digest))
    return rows,skipped


def label(truth, schema):
    lines=[]
    for cid,g in schema["classes"].items():
        vertices=[truth[n]["xy"] for n in g["slots"] if n in truth and truth[n]["state"]=="visible"]
        if not vertices:continue
        low=[max(0,min(p[i] for p in vertices)-37/3.2) for i in range(2)]
        high=[min(SIZE[i],max(p[i] for p in vertices)+37/3.2) for i in range(2)]
        box=[(a+b)/(2*s) for a,b,s in zip(low,high,SIZE)]+[(b-a)/s for a,b,s in zip(low,high,SIZE)]
        values=[cid,*[f"{c:.8f}" for c in box]]
        for n in g["slots"]:
            if n in truth and truth[n]["state"]=="visible":
                values.extend([*(f"{v/s:.8f}" for v,s in zip(truth[n]["xy"],SIZE)),"2"])
            else:values.extend(["0","0","0"])
        lines.append(" ".join(values))
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--field",type=Path,default=ROOT/"field")
    parser.add_argument("--to",type=Path,help="New target directory; omit for status only")
    parser.add_argument("--usage",type=Path,help="Reviewed use of optional angle-free clips, grouped by capture and pose")
    args=parser.parse_args();schema=read((ROOT/"lowlatency/schema.json") if args.usage else (ROOT/"schema.json"))
    known={r["image_sha256"]:r["split"] for r in read(ROOT/"manifest.json")["images"]}
    rows,skipped=scan(args.field,schema,known,read(args.usage) if args.usage else None)
    print(json.dumps(dict(complete=dict(Counter(r["role"] for r in rows)),skipped=skipped),ensure_ascii=False))
    if not args.to:return
    if not rows:raise SystemExit("No complete measured frames to export")
    dest=args.to.resolve()
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        for row in rows:
            role,seq=row["role"],row["seq"]
            for name in ("images","labels"):(stage/role/name).mkdir(exist_ok=True,parents=True)
            shutil.copyfile(row["file"], stage/role/"images"/(seq+".jpg"))
            (stage/role/"labels"/(seq+".txt")).write_text(label(row["truth"],schema))
        (stage/"manifest.json").write_text(json.dumps(rows,ensure_ascii=False)+"\n")
        os.rename(stage,dest)
    finally:
        if stage.exists():shutil.rmtree(stage)


if __name__=="__main__":main()
