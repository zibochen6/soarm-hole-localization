"""Check the exposed lip and a covered lip with the same high-confidence model output."""
import cv2
import numpy as np
import torch

from evaluate_release import ROOT, FIVE, read_static, reference, References, HolePilot, write_json
from replay import STANCE, static_truth
from track import follow


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    refs = References()
    pilot = HolePilot(ROOT / "best.pt", ROOT / "schema.json", device="cpu", references=refs)
    origin = None
    keyframes, misses, masks = [], [], []
    for i, (row, frame) in enumerate(read_static(ROOT / "recordings/online-after.zip")):
        if i % 6:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if origin is None:
            origin = gray
        truth, _ = static_truth(frame, origin, STANCE)
        result = pilot.pose.predict(frame, device="cpu", imgsz=640, conf=.22, iou=.7,
                                    max_det=40, verbose=False)[0]
        _, points = pilot.fuse(frame, result, reference(refs, frame))
        hits = {p["id"] for p in points if p["id"] in truth and np.linalg.norm(
            np.array([p["x"], p["y"]]) - truth[p["id"]]) <= 5}
        keyframes.append(row["seq"])
        if FIVE - hits:
            misses.append([row["seq"], sorted(FIVE - hits)])
        if i % 60 == 0:
            # Preserve the wire immediately below the lip and the original model
            # prediction. Only the image evidence for the exposed lip is removed.
            masked = frame.copy()
            masked[387:404, 396:415] = (170, 175, 179)
            _, fresh = pilot.fuse(masked, result, reference(refs, masked))
            tracked = follow(gray, cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY), points)
            masks.append(dict(frame=row["seq"], detected=any(p["id"] == "L14" for p in fresh),
                              tracked=any(p["id"] == "L14" for p in tracked)))
    print("Keyframes", len(keyframes), "missing", misses, "mask trials", masks)
    write_json(ROOT / "comparison/stance-dev.json", dict(keyframes=keyframes, misses=misses, masks=masks))


if __name__ == "__main__":
    main()
