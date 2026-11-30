"""Prepare frames from sessions; join verified CVAT poses and render QA overlays."""
import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
NAMES = [s["name"] for s in json.loads((BASE/"templates/cvat-robot.json").read_text())[0]["sublabels"]]
FIELDS = ["image","clip","split","face","specimen","batch"]


def save_csv(path, rows, fields):
    with path.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def prepare(args, out):
    plans = list(csv.DictReader(args.groups.open(encoding="utf-8-sig")))
    groups = {}
    for row in plans:
        k = row[args.group_by].strip()
        if not k or k in groups or row["split"] not in ("train","val","test"):
            raise ValueError("无效或重复的分组行")
        groups[k] = row["split"]
    rows = []
    for path in sorted(args.sessions.glob("*/manifest.json")):
        doc = json.loads(path.read_text())
        key = doc[args.group_by]
        if key not in groups:
            continue
        split = groups[key]
        dest = out/"images"/split
        dest.mkdir(parents=True,exist_ok=True)
        selected = set(doc["selected"].values())
        for item in doc["items"]:
            if item["file"] not in selected:
                continue
            source = path.parent/item["file"]
            clip = doc["id"]+"_"+source.stem
            if item["kind"] == "photo":
                target = dest/(clip+".png")
                shutil.copyfile(source,target)
                frames = [target]
            else:
                subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(source),"-vf",f"fps={args.fps}",
                                "-q:v","2",str(dest/(clip+"_%05d.jpg"))],check=True)
                frames = sorted(dest.glob(clip+"_*.jpg"))
            for frame in frames:
                rows.append(dict(image=frame.name,clip=clip,split=split,specimen=doc["specimen"],
                                 batch=doc["batch"],face=""))
    if not rows:
        raise ValueError("分组没有匹配到已完成的采集，请核对会话目录、工件或批次")
    save_csv(out/"faces.csv",rows,FIELDS)
    shutil.copyfile(BASE/"templates/pose.yaml",out/"pose.yaml")
    print(f"已准备 {len(rows)} 张图像，请逐帧填写 faces.csv 的 face 列")


def check_label(text):
    lines = text.strip().splitlines()
    if not lines:
        return []
    row = lines[0].split()
    if len(lines)!=1 or len(row)!=29 or row[0]!="0":
        raise ValueError("每张图限一个 robot 与八组带可见性的点")
    values = list(map(float,row[1:]))
    if any(not math.isfinite(x) for x in values):
        raise ValueError("标签内有非有限数")
    cx,cy,w,h = values[:4]
    if not (0<=cx<=1 and 0<=cy<=1 and 0<w<=1 and 0<h<=1):
        raise ValueError("框坐标无效")
    pts = [values[i:i+3] for i in range(4,28,3)]
    for x,y,v in pts:
        if not (0<=x<=1 and 0<=y<=1 and v in (0,1,2)) or (v==0 and (x or y)):
            raise ValueError("孔点或缺失掩码无效；未定位点须为 0 0 0")
    return values


def review(img,values,target):
    from PIL import Image, ImageDraw
    with Image.open(img) as im:
        im = im.convert("RGB")
    im.thumbnail((900,900))
    d=ImageDraw.Draw(im)
    w,h=im.size
    if values:
        cx,cy,bw,bh=values[:4]
        d.rectangle(((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h),outline="cyan",width=2)
        for i in range(8):
            x,y,v=values[4+3*i:7+3*i]
            if v:
                x,y=x*w,y*h
                d.ellipse((x-3,y-3,x+3,y+3), fill="orange" if i>=4 else "cyan")
                d.text((min(w-135,max(0,x+5)),max(0,y-12)),f"{i} {NAMES[i]}",fill="white",stroke_width=1,stroke_fill="black")
    im.save(target)


def verify(args,out):
    import yaml
    cfg=yaml.safe_load(args.config.read_text())
    classes=cfg.get("names")
    if classes not in (["robot"],{0:"robot"},{"0":"robot"}) or cfg.get("kpt_shape")!=[8,3]:
        raise ValueError("CVAT 导出需为单类 robot、八点、三维")
    kpt=cfg.get("kpt_names")
    if kpt and kpt.get(0,kpt.get("0"))!=NAMES:
        raise ValueError("节点顺序与模板不一致")
    if not kpt and not args.order_reviewed:
        raise ValueError("导出缺少节点名；先核对 CVAT 节点顺序，再传 --order-reviewed")
    rows=list(csv.DictReader((args.dataset/"faces.csv").open(encoding="utf-8-sig")))
    groups, clips, seen, labels={}, {}, set(), {}
    for p in args.labels.rglob("*.txt"):
        if p.stem in labels:
            raise ValueError(f"标签同名 {p.stem}")
        labels[p.stem]=p
    for row in rows:
        split,face,name=row["split"],row["face"],row["image"]
        if split not in ("train","val","test") or face not in ("L","R","U") or Path(name).name!=name or Path(name).stem in seen:
            raise ValueError(f"请核对清单 {name}：名称、分组、逐帧面别")
        seen.add(Path(name).stem)
        for store,key in [(groups,row[args.group_by]),(clips,row["clip"])]:
            if not key or store.setdefault(key,split)!=split:
                raise ValueError(f"同一来源跨数据集 {key}")
        src=args.dataset/"images"/split/name
        p=labels.get(src.stem)
        if p is None:
            raise ValueError(f"缺少显式标签 {name}，确认纯背景后可放入空 txt")
        text=p.read_text()
        try:
            values=check_label(text)
        except ValueError as exc:
            raise ValueError(f"{p}: {exc}") from exc
        if not values and face!="U":
            raise ValueError(f"{name} 没有骨架，不能标为明确的 L/R")
        for kind in ("images","labels","review"):
            (out/kind/split).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,out/"images"/split/name)
        (out/"labels"/split/p.name).write_text(text)
        review(src,values,out/"review"/split/(src.stem+".jpg"))
    if not rows:
        raise ValueError("空清单")
    save_csv(out/"faces.csv",rows,FIELDS)
    shutil.copyfile(BASE/"templates/pose.yaml",out/"pose.yaml")
    print(f"已校验 {len(rows)} 张，回画保存在 review/")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    make=sub.add_parser("prepare")
    make.add_argument("sessions",type=Path)
    make.add_argument("groups",type=Path)
    make.add_argument("--fps",type=float,default=2)
    chk=sub.add_parser("verify")
    chk.add_argument("dataset",type=Path)
    chk.add_argument("labels",type=Path)
    chk.add_argument("--config",required=True,type=Path)
    chk.add_argument("--order-reviewed",action="store_true")
    for cmd in (make,chk):
        cmd.add_argument("out",type=Path)
        cmd.add_argument("--group-by",choices=("specimen","batch"),default="specimen")
    args=p.parse_args()
    if args.out.exists():
        p.error("请选择全新的输出目录")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.action=="prepare" and not 0<args.fps<=60:
        p.error("无效的抽帧频率")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage=Path(temp)/"data"
        stage.mkdir()
        (prepare if args.action=="prepare" else verify)(args,stage)
        stage.rename(args.out)


if __name__=="__main__":
    main()
