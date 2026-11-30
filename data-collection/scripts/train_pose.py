"""Train the common eight-keypoint robot pose model on a verified dataset."""
import argparse
from pathlib import Path


def main():
    from ultralytics import YOLO
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--weights",default="yolo11n-pose.pt")
    parser.add_argument("--device",default="0")
    parser.add_argument("--epochs",type=int,default=80)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--imgsz",type=int,default=960)
    args=parser.parse_args()
    root=args.dataset.resolve()
    cfg=yaml.safe_load((root/"pose.yaml").read_text())
    for split in ("train","val"):
        if not (root/"labels"/split).is_dir() or not any((root/"images"/split).glob("*")):
            parser.error(f"缺少 {split} 已校验样本")
    cfg["path"]=str(root)
    # Ultralytics may resolve a relative path against its global datasets directory.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"pose.yaml"
        path.write_text(yaml.safe_dump(cfg,sort_keys=False))
        YOLO(args.weights).train(data=str(path),imgsz=args.imgsz,epochs=args.epochs,batch=args.batch,
             device=args.device,fliplr=0,flipud=0,mosaic=0,project=str(Path("runs/pose").resolve()),name="first")


if __name__=="__main__":
    main()
