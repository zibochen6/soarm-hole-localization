"""Train a skeleton-only L/R baseline or score pose labels (one arm per frame)."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(label, width, height, common_only, detected, point_threshold):
    if not label.is_file() or not label.read_text().strip():
        return None
    rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
    if len(rows) != 1:
        return None  # The pilot uses one workpiece per frame.
    row = rows[0]
    if len(row) != 29 or row[0] != "0":
        raise ValueError(f"{label}: expected one robot, box and 8 (x,y,v) triples")
    points = np.array(row[5:], dtype=float).reshape(8, 3)
    if common_only:
        points = points[:4]
    xy = points[:, :2] * [width, height]
    seen = points[:, 2] >= (point_threshold if detected else 2)
    seen &= np.isfinite(xy).all(axis=1)
    if seen[:4].sum() < 2:
        return None
    common = xy[:4][seen[:4]]
    span = np.linalg.norm(np.ptp(common, axis=0))
    if span < 1:
        return None
    coords = (xy - common.mean(axis=0)) / span
    coords[~seen] = 0
    return np.column_stack([coords, seen]).ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=["train", "val", "test"])
    parser.add_argument("model", type=Path)
    parser.add_argument("--common-only", action="store_true", help="four common joints only (train)")
    parser.add_argument("--pred-labels", type=Path, help="YOLO pose predict TXT directory (score)")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--point-threshold", type=float, default=0.5)
    args = parser.parse_args()
    train = args.mode == "train"
    if train and (args.split != "train" or args.pred_labels):
        parser.error("train on manual train labels only")
    if not train and args.common_only:
        parser.error("score reads the point selection from the trained model")
    if not 0.5 <= args.threshold <= 1 or not 0 < args.point_threshold <= 1:
        parser.error("invalid probability threshold")
    if args.pred_labels and not args.pred_labels.is_dir():
        parser.error("prediction directory does not exist")
    with (args.root / "faces.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    names = set()
    groups = {}
    for row in rows:
        name = row["image"]
        split = row["split"]
        clip = row["clip"]
        if (row["face"] not in {"L", "R", "U"} or split not in {"train", "val", "test"}
                or not clip or name != Path(name).name or Path(name).stem in names):
            raise ValueError(f"invalid or duplicate manifest row: {row}")
        names.add(Path(name).stem)
        if groups.setdefault(clip, split) != split:
            raise ValueError(f"{clip} appears in multiple splits")
    rows = [row for row in rows if row["split"] == args.split]
    if not rows:
        raise ValueError(f"no rows for split {args.split}")
    if train:
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        common_only = args.common_only
    else:
        model, common_only = joblib.load(args.model)
    observations, targets = [], []
    matrix = {truth: {guess: 0 for guess in "LRU"} for truth in "LRU"}
    for row in rows:
        name, truth = row["image"], row["face"]
        label_dir = args.pred_labels or args.root / "labels" / args.split
        label = label_dir / (Path(name).stem + ".txt")
        if not args.pred_labels and truth != "U" and not label.exists():
            raise ValueError(f"missing manual pose annotation: {label}")
        with Image.open(args.root / "images" / args.split / name) as image:
            vector = features(label, *image.size, common_only, args.pred_labels is not None, args.point_threshold)
        if train:
            if vector is not None and truth in {"L", "R"}:
                observations.append(vector)
                targets.append(truth)
        else:
            guess = "U"
            if vector is not None:
                probs = model.predict_proba([vector])[0]
                if probs.max() >= args.threshold:
                    guess = model.classes_[probs.argmax()]
            matrix[truth][guess] += 1
    if train:
        if set(targets) != {"L", "R"}:
            raise ValueError("need usable L and R training examples")
        model.fit(observations, targets)
        joblib.dump((model, common_only), args.model)
        print(f"trained on {len(targets)} frames")
    else:
        print(json.dumps(matrix, indent=2))


if __name__ == "__main__":
    main()
