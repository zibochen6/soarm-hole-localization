"""Score the deployed algorithm and candidate, with identical frames and per-hole truth."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PILOT = Path(os.environ.get("SOARM_PILOT") or ROOT.parents[2] / "workspace/soarm-screw-inspection/data-collection/pilots/hole-v1")
V5 = Path(os.environ.get("SOARM_V5_LAB", ROOT.parent / "soarm-hole-v5-model"))
sys.path[:0] = [str(PILOT), str(V5)]
from evaluate import SIZE, load_truth, score_points, summarize
from live_predict import HolePilot
from locator import References

BASE_WEIGHT = V5 / "full-80/candidate.pt"
BASE_SCHEMA = V5 / "schema.json"
BASE = "v5-epoch80"
SCHEMA = json.loads((ROOT / "schema.json").read_text())["classes"]
ALL = {n for g in SCHEMA.values() for n in g["slots"] if n}
FIELDS = {"common49": ALL - {"L23", "L24", "L25"}, "common51": ALL - {"L25"},
          "outer": {"L14", "L15", "L16", "L17"}, "L24": {"L24"}, "L25": {"L25"}}
# Hand-read centers on the unmarked, 450 x 800 static clip, in the order of the two
# rows of the outer plate, upper-right wrist screw, and lower-right elbow screw.
STATIC = {"L14": [407, 397], "L15": [424, 403], "L16": [401, 418],
          "L17": [417.5, 423.5], "L24": [146.2, 293.2], "L25": [159, 402]}
FIVE = FIELDS["outer"] | {"L24"}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def export(split):
    dest = ROOT / "fixtures" / split
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for row, path, truth, _ in load_truth(read_json(ROOT / "manifest.json"), FIELDS["common49"], ALL - FIELDS["common49"], split):
        img = cv2.resize(cv2.imread(str(path)), SIZE, interpolation=cv2.INTER_AREA)
        name = f"{row['number']:03d}.png"
        if not cv2.imwrite(str(dest / name), img):
            raise OSError(name)
        rows.append(dict(number=row["number"], image=name, truth=truth, side=row["side"]))
    write_json(dest / "truth.json", rows)


def load_previous():
    spec = importlib.util.spec_from_file_location("live_before_l25", ROOT / "baseline/live_predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HolePilot


class Analyzer:
    def __init__(self, path, device, refs, baseline=False):
        self.device = device
        self.baseline = baseline
        if baseline:
            self.model = YOLO(path, task="pose")
            self.slots = read_json(BASE_SCHEMA)["classes"]
            self.previous = load_previous()
        else:
            self.pilot = HolePilot(path, ROOT / "schema.json", device=device, references=refs)
            self.model = self.pilot.pose

    def infer(self, frame, ref):
        result = self.model.predict(frame, device=self.device, imgsz=640, conf=.22,
                                    iou=.70, max_det=40, verbose=False)[0]
        if self.baseline:
            obj = SimpleNamespace(slots=self.slots, pose=SimpleNamespace(predict=lambda *a, **kw: [result]),
                                  references=SimpleNamespace(infer=lambda f: ref))
            return self.previous.infer(obj, frame)
        return self.pilot.fuse(frame, result, ref)


def read_static(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        for row in json.loads(archive.read("frames.json")):
            data = archive.read(row["file"])
            raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            yield row, cv2.resize(raw, SIZE, interpolation=cv2.INTER_AREA)


def static_hits(points):
    return {p["id"] for p in points if p["id"] in STATIC and
            np.linalg.norm(np.array([p["x"], p["y"]]) - STATIC[p["id"]]) <= 5}


def reference(refs, frame):
    cv2.setRNGSeed(41)
    return refs.infer(frame)


def run(split, paths, device, dest):
    refs = References()
    root = ROOT / "fixtures" / split
    rows = read_json(root / "truth.json")
    photos = [cv2.imread(str(root / row["image"])) for row in rows]
    reference_points = [reference(refs, img) for img in photos]
    dev = []
    if split == "val":
        dev = [(img, reference(refs, img)) for i, (_, img) in enumerate(read_static(ROOT / "recordings/static-dev.zip")) if i % 5 == 0]
    cases = [dict(row, predictions={}) for row in rows]
    summaries = {}
    for label, path in paths:
        model = Analyzer(path, device, refs, baseline=label == BASE)
        stats = {field: [] for field in FIELDS}
        for case, img, ref in zip(cases, photos, reference_points):
            side, points = model.infer(img, ref)
            case["predictions"][label] = {"side": side, "points": points}
            pred = {p["id"]: {"xy": [p["x"], p["y"]]} for p in points}
            for key, allowed in FIELDS.items():
                stats[key].append(score_points(case["truth"], pred, allowed))
        summary = {k: summarize(v) for k, v in stats.items()}
        if dev:
            hits = [static_hits(model.infer(img, ref)[1]) for img, ref in dev]
            summary["static_dev"] = {"n": len(hits), "five": sum(FIVE <= h for h in hits),
                                     "L25": sum("L25" in h for h in hits)}
        summary["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        summaries[label] = summary
        print(label, {k: (v["tp"], v["fp"], v["wrong_id"], v["occluded_fp"]) for k, v in summary.items() if k in FIELDS}, summary.get("static_dev", ""), flush=True)
    write_json(dest, {"split": split, "device": str(device), "summary": summaries, "frames": cases})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("export", "score"))
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--weights", nargs="*", type=Path, default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    if args.action == "export":
        export(args.split)
    else:
        weights = [(BASE, BASE_WEIGHT)] + [(p.stem, p) for p in args.weights]
        if len({name for name, _ in weights}) != len(weights):
            raise ValueError("Ambiguous checkpoint names")
        device = int(args.device) if args.device.isdecimal() else args.device
        run(args.split, weights, device, args.output or ROOT / "comparison" / f"{args.split}.json")


if __name__ == "__main__":
    main()
