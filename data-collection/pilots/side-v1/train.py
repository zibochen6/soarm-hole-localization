"""Train both pilot rounds in the same Jetson image. Hold out the same photos."""
import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=int, choices=[1,2])
    parser.add_argument("--epochs", type=int, default=60)
    args=parser.parse_args()
    r=f"round{args.round}"
    if Path("runs",r).exists():
        parser.error("本目录已有该轮结果，请在新的实验目录中训练")
    YOLO("base.pt").train(data=str(Path(r,"pose.yaml").resolve()), device=0,
        imgsz=448, batch=4, epochs=args.epochs, workers=0, amp=False, cache=False,
        optimizer="AdamW", lr0=.001, warmup_epochs=2, patience=18,
        fliplr=0, flipud=0, mosaic=0, degrees=8, scale=.22, translate=.08,
        seed=19, plots=False, save=True, project="/pilot/runs", name=r)
