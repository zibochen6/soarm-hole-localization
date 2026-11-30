"""Prepare derived local views and train the first live hole-group pose model."""
from pathlib import Path
import json
import argparse

import cv2
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def prepare():
    doc = json.loads((ROOT / "annotations.json").read_text())
    schema = json.loads((ROOT / "schema.json").read_text())["classes"]
    dest = ROOT / "pose-data"
    for frame in doc["images"]:
        image = cv2.imread(str(ROOT / "images" / frame["file"]))
        h, w = image.shape[:2]
        groups = [g for g in frame["groups"] if g["bbox_xyxy"]]
        views = [(0, 0, w, h)]
        split = "train" if frame["yolo_exported"] else "val"
        if split == "train":
            for group in groups:
                x, y, X, Y = group["bbox_xyxy"]
                cx, cy = (x + X) // 2, (y + Y) // 2
                size = max(560, 2 * max(X - x, Y - y))
                views.append((max(0,cx-size//2), max(0,cy-size//2),
                              min(w,cx+size//2), min(h,cy+size//2)))
        for index, (x, y, X, Y) in enumerate(views):
            lines = []
            for g in groups:
                a, b, A, B = g["bbox_xyxy"]
                if not (x <= (a+A)/2 <= X and y <= (b+B)/2 <= Y):
                    continue
                a,b,A,B = max(x,a),max(y,b),min(X,A),min(Y,B)
                cw, ch = X-x, Y-y
                pts = []
                for p in g["points"]:
                    xy = p["xy"]
                    if xy and x <= xy[0] < X and y <= xy[1] < Y:
                        pts.extend(((xy[0]-x)/cw,(xy[1]-y)/ch,2))
                    else:
                        pts.extend((0,0,0))
                if not any(pts[2::3]):
                    continue
                pts.extend([0]*(15-len(pts)))
                lines.append(" ".join(map(str,[g["class_id"], ((a+A)/2-x)/cw,
                    ((b+B)/2-y)/ch, (A-a)/cw, (B-b)/ch, *pts])))
            if not lines:
                continue
            stem = Path(frame["file"]).stem + f"-{index}"
            for folder in ("images","labels"):
                (dest / folder / split).mkdir(parents=True,exist_ok=True)
            crop = image[y:Y,x:X]
            scale = min(1, 1000/max(crop.shape[:2]))
            small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(dest/"images"/split/(stem+".jpg")),small):
                raise OSError(stem)
            (dest/"labels"/split/(stem+".txt")).write_text("\n".join(lines)+"\n")
    config = dict(path=str(dest),train="images/train",val="images/val",kpt_shape=[5,3],
                  names={int(i):c["name"] for i,c in schema.items()})
    path = dest / "data.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--epochs",type=int,default=65)
    args = parser.parse_args()
    YOLO(args.base).train(data=str(prepare()), imgsz=640, batch=4, device=0,
        workers=0, epochs=args.epochs, amp=False, optimizer="AdamW", lr0=.0015,
        freeze=8, fliplr=0, flipud=0, degrees=13, translate=.12, scale=.3,
        mosaic=.45, close_mosaic=8, patience=25, plots=False, seed=41,
        project=str(ROOT/"runs"),name="groups")
