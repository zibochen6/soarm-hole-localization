"""Prepare the fixed SOARM v5 split and fine-tune the trusted v1 pose weights."""

import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "soarm-hole-v5"
BASE = Path(os.environ.get("SOARM_V5_BASE", ROOT.parent / "soarm-hole-v1/model/best.pt"))
PILOT = ROOT.parent.parent.parent / "workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"
TEST_BLOCKS = ((31, 45), (146, 160), (225, 239), (316, 330))
VAL_BLOCKS = ((86, 105), (346, 365))
GUARD = 5
EXPECTED = {"train": 202, "val": 34, "test": 51, "guard": 46, "pending": 67}
BASE_SHA256 = "5c8361dccca7da01d200e889159d4cef2695b025810b05e6d1efcd3144dd7140"
TRAIN_ARGS = dict(
    imgsz=640, batch=4, epochs=80, patience=20, workers=0, amp=False,
    optimizer="AdamW", lr0=0.0015, seed=41, fliplr=0.0, flipud=0.0,
    mosaic=0.0, degrees=8.0, translate=0.08, scale=0.2, cache="ram",
    plots=False, deterministic=True,
)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def in_block(number, blocks, margin=0):
    return any(start - margin <= number <= end + margin for start, end in blocks)


def partition(frame, label):
    number = frame["number"]
    if not label.is_file():
        return "pending"
    if in_block(number, TEST_BLOCKS):
        return "test"
    if in_block(number, VAL_BLOCKS):
        return "val"
    if in_block(number, TEST_BLOCKS + VAL_BLOCKS, GUARD):
        return "guard"
    return "train"


def fingerprint(image):
    raw = cv2.imread(str(image), cv2.IMREAD_REDUCED_COLOR_4)
    if raw is None:
        raise ValueError(f"Unreadable image {image}")
    return cv2.resize(raw, (64, 112), interpolation=cv2.INTER_AREA).astype(np.int16)


def verify_independence(rows):
    checked = {}
    for row in rows:
        if row["split"] in ("train", "val", "test"):
            checked[row["number"]] = fingerprint(SOURCE / "images" / row["file"])
    accepted = []
    for split in ("test", "val", "train"):
        selected = [r for r in rows if r["split"] == split]
        for row in selected:
            for other in accepted:
                identical = row["image_sha256"] == other["image_sha256"]
                near = (
                    row["side"] == other["side"]
                    and np.abs(checked[row["number"]] - checked[other["number"]]).mean() <= 2.0
                )
                if identical or near:
                    raise ValueError(f"Cross-split duplicate: {row['number']} and {other['number']}")
        accepted.extend(selected)
    old_images = sorted(p for p in (PILOT / "images").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(old_images) != 6:
        raise ValueError(f"Expected the six v1 photos, found {len(old_images)}")
    old = [(p.name, digest(p), fingerprint(p)) for p in old_images]
    for row in (r for r in rows if r["split"] == "test"):
        for name, sha, thumb in old:
            if row["image_sha256"] == sha or np.abs(checked[row["number"]] - thumb).mean() <= 2.0:
                raise ValueError(f"v1/test duplicate: {name} and {row['number']}")
    return [{"file": name, "sha256": sha} for name, sha, _ in old]


def prepare():
    if digest(BASE) != BASE_SHA256:
        raise ValueError("v1 model hash has changed")
    frames = json.loads((SOURCE / "frames.json").read_text())
    settings = yaml.safe_load((SOURCE / "pose_classes.yaml").read_text())
    old_schema = json.loads((PILOT / "schema.json").read_text())
    if settings["kpt_shape"] != [5, 3] or old_schema["kpt_shape"] != [5, 3]:
        raise ValueError("Expected 5 slots with x, y and visibility")
    classes = {}
    for cid, name in settings["names"].items():
        if old_schema["classes"][str(cid)]["name"] != name:
            raise ValueError(f"Mismatched class {cid}")
        slots = settings["slots"][name]
        classes[str(cid)] = {"name": name, "slots": [None if hole == "L25" else hole for hole in slots]}
    if len(classes) != 18:
        raise ValueError("Expected 18 region classes")

    rows = []
    label_text = {}
    for frame in frames:
        image = SOURCE / "images" / frame["file"]
        label = SOURCE / "labels" / (image.stem + ".txt")
        group = partition(frame, label)
        # v5 exposes only its YOLO export images. The full v1 photo folder
        # retains the original files for the pending rows in the manifest.
        if group == "pending":
            image = BASE.parent.parent / "images" / image.name
        row = {
            "number": frame["number"], "file": image.name, "side": frame["side"],
            "split": group, "image_sha256": digest(image),
        }
        if group in ("train", "val", "test"):
            lines = []
            for line in label.read_text().splitlines():
                fields = line.split()
                if len(fields) != 20 or fields[0] not in classes:
                    raise ValueError(f"Invalid pose row in {label}")
                for slot, hole in enumerate(settings["slots"][classes[fields[0]]["name"]]):
                    if hole == "L25":
                        start = 5 + 3 * slot
                        fields[start:start + 3] = ["0", "0", "0"]
                lines.append(" ".join(fields))
            text = "\n".join(lines) + "\n"
            label_text[image.stem] = text
            row["label_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        rows.append(row)

    counts = {split: sum(row["split"] == split for row in rows) for split in EXPECTED}
    if counts != EXPECTED or len({r["file"] for r in rows}) != 400 or len({r["number"] for r in rows}) != 400:
        raise ValueError(f"Unexpected split: {counts}")
    old_images = verify_independence(rows)

    data = ROOT / "pose-data"
    for split in ("train", "val", "test"):
        (data / "images" / split).mkdir(parents=True, exist_ok=True)
        (data / "labels" / split).mkdir(parents=True, exist_ok=True)
    for row in rows:
        split = row["split"]
        if split not in ("train", "val", "test"):
            continue
        image = SOURCE / "images" / row["file"]
        link = data / "images" / split / image.name
        target = os.path.relpath(image.resolve(), link.parent)
        if link.is_symlink() and os.readlink(link) != target:
            raise ValueError(f"Unexpected image link: {link}")
        if not link.is_symlink():
            link.symlink_to(target)
        (data / "labels" / split / (image.stem + ".txt")).write_text(label_text[image.stem])
    config = {
        "path": str(data), "train": "images/train", "val": "images/val", "test": "images/test",
        "kpt_shape": [5, 3], "names": settings["names"],
    }
    (ROOT / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(ROOT / "schema.json", {"version": "soarm-hole-v5", "kpt_shape": [5, 3], "classes": classes})
    write_json(ROOT / "manifest.json", {
        "counts": counts, "val_blocks": VAL_BLOCKS, "test_blocks": TEST_BLOCKS, "guard": GUARD,
        "base_sha256": BASE_SHA256, "v1_source_images": old_images,
        "source_frames_sha256": digest(SOURCE / "frames.json"),
        "source_hole_review_sha256": digest(SOURCE / "hole-review.csv"), "images": rows,
    })
    print(counts, flush=True)


def train(device, smoke, full=False):
    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version

    if not (ROOT / "manifest.json").is_file():
        raise FileNotFoundError("Run prepare before training")
    if digest(BASE) != BASE_SHA256:
        raise ValueError("v1 model hash has changed")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    epochs = 1 if smoke else TRAIN_ARGS["epochs"]
    name = f"smoke-{device}" if smoke else f"v5-{device}"
    output = ROOT
    options = TRAIN_ARGS | {"epochs": epochs}
    if full:
        name += "-full"
        output = ROOT / "full-80"
        options["patience"] = 0
    if (ROOT / "runs" / name).exists():
        raise FileExistsError(f"Run already exists: {name}")
    model = YOLO(str(BASE), task="pose")
    model.train(**options, data=str(ROOT / "data.yaml"), device=0 if device == "cuda" else device,
                project=str(ROOT / "runs"), name=name)
    run = ROOT / "runs" / name
    weight = run / "weights/best.pt"
    manifest = json.loads((ROOT / "manifest.json").read_text())
    sample = next(row for row in manifest["images"] if row["split"] == "val")
    image = cv2.imread(str(ROOT / "pose-data/images/val" / sample["file"]))
    image = cv2.resize(image, (450, 800), interpolation=cv2.INTER_AREA)
    result = YOLO(str(weight), task="pose").predict(image, imgsz=640, device="cpu", verbose=False)[0]
    if not len(result.boxes) or result.keypoints.data.shape[1:] != (5, 3):
        raise RuntimeError("Reloaded weights failed to produce pose output on the validation sample")
    if not torch.isfinite(result.boxes.data).all() or not torch.isfinite(result.keypoints.data).all():
        raise RuntimeError("Non-finite inference results")
    # Ultralytics writes each epoch as a CSV row with scalar losses and metrics.
    import csv
    with (run / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    if not rows or any(not math.isfinite(float(value)) for row in rows for value in row.values()):
        raise ValueError("Training produced missing or non-finite results")
    print(f"Reloaded {weight} after {len(rows)} epoch(s), {len(result.boxes)} boxes", flush=True)
    if not smoke:
        if full and len(rows) != epochs:
            raise RuntimeError(f"Full experiment stopped after {len(rows)} of {epochs} epochs")
        output.mkdir(exist_ok=True)
        shutil.copyfile(weight, output / "best.pt")
        shutil.copyfile(run / "args.yaml", output / "training.yaml")
        write_json(output / "training.json", {
            "run": str(run.relative_to(ROOT)), "epochs": len(rows),
            "best_epoch": model.trainer.stopper.best_epoch,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
            "torch": torch.__version__, "ultralytics": ultralytics_version,
            "base_sha256": BASE_SHA256, "best_sha256": digest(output / "best.pt"),
            "last_sha256": digest(run / "weights/last.pt"),
        })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "smoke", "train"))
    cli.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    cli.add_argument("--full", action="store_true", help="Disable early stopping for the separate full-80 experiment")
    args = cli.parse_args()
    if args.full and args.action != "train":
        cli.error("--full is available for train only")
    if args.action == "prepare":
        prepare()
    else:
        train(args.device, smoke=args.action == "smoke", full=args.full)
