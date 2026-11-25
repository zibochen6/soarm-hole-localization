"""Run inside the pinned Jetson CUDA container, starting from the deployed epoch 80."""
import hashlib
import json
import os
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path("/work")
SEED_SHA = "f686a122c3fb0801126b8ecc93184e00ba1d247e9951cffead02480ec8d30856"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not torch.cuda.is_available() or digest(Path("/initial.pt")) != SEED_SHA:
        raise RuntimeError("Expected Jetson CUDA and the deployed epoch-80 checkpoint")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for row in manifest["images"]:
        split = row["split"]
        if split not in ("train", "val", "test"):
            continue
        img = ROOT / "source-photos" / row["file"]
        alias = ROOT / "pose-data" / "images" / split / row["file"]
        label = ROOT / "pose-data" / "labels" / split / img.with_suffix(".txt").name
        if digest(img) != row["image_sha256"] or digest(label) != row["label_sha256"]:
            raise ValueError(f"Training input differs from manifest: {img.name}")
        alias.parent.mkdir(parents=True, exist_ok=True)
        if not alias.is_symlink():
            alias.symlink_to(os.path.relpath(img, alias.parent))
        if alias.resolve() != img:
            raise ValueError(f"Incorrect image target: {alias}")
    if (ROOT / "runs" / "l25").exists():
        raise FileExistsError("Training outputs already exist")
    print("Verified all 287 images and labels", torch.cuda.get_device_name(0), manifest["l25_visible"], flush=True)
    YOLO("/initial.pt", task="pose").train(
        data=str(ROOT / "data.yaml"), project=str(ROOT / "runs"), name="l25",
        epochs=50, patience=0, save_period=5, device=0, imgsz=640, batch=4, workers=0,
        cache="ram", amp=False, optimizer="AdamW", lr0=0.0006, seed=41,
        deterministic=True, fliplr=0, flipud=0, mosaic=0, degrees=8, translate=.08,
        scale=.2, plots=False,
    )


if __name__ == "__main__":
    main()
