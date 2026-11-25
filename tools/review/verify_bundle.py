"""Validate all published assets, coordinate systems, split guards, and recorded model identities."""
import hashlib
import json
from collections import Counter
import os
from pathlib import Path
from PIL import Image

ROOT=Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
SITE=ROOT/"review"


def read(path):return json.loads(path.read_text())
def check_image(path,expected=None):
    with Image.open(path) as im:
        if expected:assert im.size==expected,(path,im.size)
        im.verify()


def validate():
    schema=read(ROOT/"schema.json")["classes"]
    groups={n:g["name"] for g in schema.values() for n in g["slots"] if n}
    assert len(groups)==55 and len(schema)==18
    rows=read(SITE/"audit.json")
    assert len(rows)>=400 and len({r["number"] for r in rows})==len(rows)
    assert len({r["image_sha256"] for r in rows})==len(rows)
    original=[r for r in rows if r["number"]<=400]
    assert len(original)==400 and sum(r["original_split"]=="pending" and r["split"]=="pending" for r in original)==67
    for r in rows:
        assert {n for n in groups if n.startswith(r["side"])}==r["truth"].keys()
        for n,t in r["truth"].items():
            assert groups[n]==t["group"]
            if t["state"]=="visible":
                x,y=t["xy"];a,b,c,d=r["boxes"][groups[n]]
                assert 0<=a<=x<=c<=450 and 0<=b<=y<=d<=800
            else:assert t["state"] in ("uncertain","occluded","out_of_frame") and "xy" not in t
        if r["split"] in ("train","val"):
            assert all(t["state"]!="uncertain" for t in r["truth"].values())
        check_image(SITE/r["photo"],(450,800))
        check_image(SITE/"native"/(f'{r["number"]:03d}'+Path(r["file"]).suffix),(1440,2560))
    catalog=read(SITE/"catalog.json")
    assert {c["id"] for c in catalog}==set(groups)
    for c in catalog:
        assert c["xy"]==rows[c["number"]-1]["truth"][c["id"]]["xy"]
        check_image(SITE/c["img"])
    sel=read(ROOT/"selection.json")
    assert sel["sha256"]==hashlib.sha256((ROOT/"best.pt").read_bytes()).hexdigest()
    assert sel["splits"]==hashlib.sha256((ROOT/"manifest.json").read_bytes()).hexdigest()
    result=read(SITE/"results.json")
    assert result["selection"]==sel
    reg=read(SITE/"regression.json");ids={r["number"] for r in reg}
    assert len(reg)==51 and ids=={r["number"] for r in original if r["original_split"]=="test"}
    assert not ids.intersection(sel["validation_numbers"])
    video=read(SITE/"replay.json")
    timestamps={}
    for r in video:
        assert r["t"]>timestamps.get(r["scene"],-1)
        timestamps[r["scene"]]=r["t"]
        check_image(SITE/r["photo"],(450,800))
    for r in reg+video:
        for model in ("v6","v7"):
            out=r[model];p=out["points"];names={v["id"] for v in p}
            assert len(names)==len(p) and names<=groups.keys()
            assert all(0<=v["x"]<450 and 0<=v["y"]<800 for v in p)
    acceptance=read(SITE/"acceptance.json")
    assert len(acceptance["angles"])==6 and acceptance["eligible"]==all(acceptance["gates"].values())
    counts=dict(original=len(original),review_photos=len(rows),catalog=len(catalog),test=len(reg),video=len(video),
                original_states=dict(Counter(t["state"] for r in original for t in r["truth"].values())),
                video_by_clip=dict(Counter(r["scene"] for r in video)),model_sha256=sel["sha256"])
    (ROOT/"audit/bundle-check.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(counts)
if __name__=="__main__":validate()
