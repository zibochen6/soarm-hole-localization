"""Verify the frozen inputs before starting CUDA fine-tuning on Jetson."""
import hashlib
import json
import os
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path("/work")
PARENT = "6a982c690906592c146174aa89a916189b1e3e3bd0ea45aa056c124a8472c405"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert torch.cuda.is_available() and sha(Path("/initial.pt")) == PARENT
    manifest = json.loads((ROOT / "manifest.json").read_text())
    split_sessions = {}
    for row in manifest["images"]:
        part = row["split"]
        if part not in ("train","val","test"):continue
        if row["session"] != "historical":
            assert split_sessions.setdefault(row["session"], part) == part
        src = ROOT / row["source"] / row["file"]
        label = ROOT / "pose-data/labels" / part / src.with_suffix(".txt").name
        assert sha(src) == row["image_sha256"] and sha(label) == row["label_sha256"]
        alias = ROOT / "pose-data/images" / part / row["file"]
        alias.parent.mkdir(parents=True, exist_ok=True)
        if not alias.exists():alias.symlink_to(os.path.relpath(src,alias.parent))
        assert alias.resolve() == src
    if (ROOT/"runs/v7").exists():raise FileExistsError("Training output already exists")
    print("Verified images and labels",manifest["counts"],torch.cuda.get_device_name(0),flush=True)
    YOLO("/initial.pt", task="pose").train(data=str(ROOT/"data.yaml"), project=str(ROOT/"runs"), name="v7",
        epochs=35, patience=12, save_period=5, device=0, imgsz=640, batch=4, workers=0, cache="ram",
        optimizer="AdamW", lr0=.00055, seed=41, deterministic=True, amp=False,
        fliplr=0, flipud=0, mosaic=0, degrees=12, shear=4, perspective=.00022, translate=.08,
        scale=.22, plots=False)


if __name__=="__main__":main()
