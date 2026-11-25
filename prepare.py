"""Build reviewed YOLO labels and a per-hole audit in the original photograph coordinate system."""
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from audit_new import NEW, PHOTO, ROOT, SOURCE, dark_center

V6 = ROOT.parent / "soarm-hole-v6"
SCALE = 3.2
SIZE = np.array([1440, 2560])
AUDIT = ROOT / "audit"
REVIEW = ROOT / "review"


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(state, group, xy=None, reason=""):
    item = {"state": state, "group": group, "reason": reason}
    if xy is not None:
        xy = np.round(xy, 2)
        if not np.all((xy >= 0) & (xy < SIZE)):
            raise ValueError((group, xy))
        item["xy"] = xy.tolist()
    return item


def snap(gray, native, distance):
    hit = dark_center(gray, np.array(native), distance)
    return hit["xy"] if hit else native


def jaw(n, row, decisions, gray):
    found = {}
    numbers = decisions["jaw_sheet_coordinates"].get(str(n))
    for i, name in enumerate(NEW):
        group = "L_G02" if i == 0 else "L_G01"
        state = next((k.split("_")[0] for k, ids in decisions["jaw_states"].items()
                      if name in k and n in ids), None)
        if state:
            if state == "out": state = "out_of_frame"
            found[name] = record(state, group, reason="native-jaw-review")
            continue
        val = row["found"].get(name)
        if numbers and i > 0:
            position = np.array(numbers[2*i-2:2*i]) / row["scale"] + row["origin"]
            xy = snap(gray, position, 8)
        elif val is not None and val["candidate"]:
            xy = val["candidate"]["xy"]
        elif val is not None:
            xy = val["guess"]
        else:
            found[name] = record("uncertain", group, reason="no-identifiable-center")
            continue
        if not np.all((np.array(xy) >= 0) & (np.array(xy) < SIZE)):
            found[name] = record("out_of_frame", group, reason="native-jaw-review")
        else:
            found[name] = record("visible", group, xy, "native-jaw-review")
    return found


def export_frame(row, truth, schema, part):
    boxes, lines = {}, []
    for cid, group in schema["classes"].items():
        ids = group["slots"]
        pts = [truth[k]["xy"] for k in ids if k in truth and truth[k]["state"] == "visible"]
        if not pts: continue
        lo = np.maximum(0, np.min(pts, axis=0) - 37)
        hi = np.minimum(SIZE, np.max(pts, axis=0) + 37)
        bbox = np.r_[lo, hi]
        boxes[group["name"]] = np.round(bbox / SCALE, 2).tolist()
        fields = [cid, *[f"{v:.8f}" for v in np.r_[(hi+lo)/(2*SIZE), (hi-lo)/SIZE]]]
        for name in ids:
            if name in truth and truth[name]["state"] == "visible":
                fields.extend([*(f"{v:.8f}" for v in truth[name]["xy"]/SIZE), "2"])
            else:
                fields.extend(["0", "0", "0"])
        assert len(fields) == 20
        lines.append(" ".join(fields))
    if part in {"train", "val", "test"}:
        target = ROOT / "pose-data/labels" / part / Path(row["file"]).with_suffix(".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n")
        row["label_sha256"] = digest(target)
    scaled = {k: {**v, **({"xy":np.round(np.array(v["xy"])/SCALE,3).tolist()} if "xy" in v else {})}
              for k,v in truth.items()}
    return {**row, "truth": scaled, "boxes": boxes, "photo": f"photos/{row['number']:03d}.jpg"}


def main():
    cv2.setNumThreads(2)
    old_manifest = read(V6/"manifest.json")
    schema = read(V6/"schema.json")
    schema.update(version="soarm-hole-v7", provisional=["L25",*NEW])
    schema["classes"]["0"]["slots"][2:4]=["L27","L28"]
    schema["classes"]["1"]["slots"][4]="L26"
    save(ROOT/"schema.json",schema)
    shutil.copy2(V6/"data.yaml",ROOT/"data.yaml")
    groups = {s:g["name"] for g in schema["classes"].values() for s in g["slots"] if s}
    base = {}
    with (SOURCE/"hole-review.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            xy=[float(r["x"]),float(r["y"])] if r["state"]=="visible" else None
            base.setdefault(int(r["frame"]),{})[r["hole"]]=record(r["state"],r["group"],xy,r["reason"])
    proposals = read(AUDIT/"proposals.json")
    decisions = read(AUDIT/"decisions.json")
    disputes = read(AUDIT/"disputes.json")
    for k in decisions["approved_proposals"]:
        r=disputes[k]; name=r["hole"]
        base[r["number"]][name]=record("visible",groups[name],r["xy"],"native-dispute-review")
    old_rows = []
    frames = []
    manifest = []
    def finish(row, truth):
        if len(truth)!=sum(n[0]==row["side"] for n in groups):raise ValueError(row)
        if any(t["state"]=="uncertain" for t in truth.values()) and row["split"] in ("train","val"):
            row["split"]="pending"
        manifest.append(row)
        frames.append(export_frame(row,truth,schema,row["split"]))
        for name,t in sorted(truth.items()):
            old_rows.append([row["number"],row["file"],row["side"],groups[name],name,t["state"],*t.get("xy",["",""]),t["reason"]])
    for old in old_manifest["images"]:
        n=old["number"]; gray=cv2.imread(str(PHOTO/old["file"]),cv2.IMREAD_GRAYSCALE)
        assert tuple(gray.shape[::-1])==tuple(SIZE)
        truth=base[n]
        for name,value in decisions["existing_corrections"].get(str(n),{}).items():
            if isinstance(value,list):
                truth[name]=record("visible",groups[name],snap(gray,np.array(value)*SCALE,5),"native-manual")
            else: truth[name]=record(value,groups[name],reason="native-manual")
        if old["side"]=="L":truth.update(jaw(n,proposals[str(n)],decisions,gray))
        row={k:v for k,v in old.items() if k!="label_sha256"}
        row.update(original_split=old["split"],source="source-photos",session="historical",yaw=None,pitch=None)
        finish(row,truth)
    extra=ROOT/"extra-images";extra.mkdir(exist_ok=True)
    for i,f in enumerate(read(AUDIT/"field-labels.json"),401):
        source_dir=ROOT/"field" if f["file"].endswith(".jpg") else ROOT.parent/"soarm-screw-presence"
        path=next(source_dir.rglob(f["file"]))
        target=extra/f["file"];shutil.copyfile(path,target)
        native=cv2.imread(str(target));assert tuple(native.shape[1::-1])==tuple(SIZE)
        cv2.imwrite(str(REVIEW/f"photos/{i:03d}.jpg"),cv2.resize(native,(450,800),interpolation=cv2.INTER_AREA))
        gray=cv2.cvtColor(native,cv2.COLOR_BGR2GRAY)
        truth={}
        for name,group in groups.items():
            if name[0]!=f["side"]:continue
            if name in f["points"]:truth[name]=record("visible",group,snap(gray,np.array(f["points"][name])*SCALE,5),"native-manual")
            elif name in f.get("occluded",[]):truth[name]=record("occluded",group,reason="native-manual")
            else:truth[name]=record(f["remaining"],group,reason="native-manual")
        row=dict(number=i,file=f["file"],side=f["side"],split="train",source="extra-images",session=f["session"],
                 mode=f["mode"],yaw=None,pitch=None,image_sha256=digest(target))
        finish(row,truth)
    with (AUDIT/"hole-review.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["frame","file","side","group","hole","state","x","y","reason"])
        writer.writerows(old_rows)
    counts=dict(Counter(r["split"] for r in manifest))
    assert len({r["image_sha256"] for r in manifest}) == len(manifest)
    save(ROOT/"manifest.json",dict(parent_sha256=digest(V6/"manifest.json"),images=manifest,counts=counts))
    save(REVIEW/"audit.json",frames)
    print(counts, Counter(r[5] for r in old_rows), flush=True)


if __name__=="__main__":main()
