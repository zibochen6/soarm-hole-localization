"""Run both complete pipelines on the same recorded source frames and tracking cadence."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_release import (Analyzer, BASE_WEIGHT, FIVE, ROOT, SIZE, STATIC, References,
                              read_json, read_static, reference, write_json)
from track import follow

LABELS = {"static": "静止 · 线缆贴孔", "stance": "静止 · 右端板斜视",
          "left": "左面 · 转动与出画", "right": "右面 · 转动与手遮挡"}
STANCE = {"L14": [407.6, 399.5], "L15": [419.8, 404.7], "L16": [403.2, 420.0],
          "L17": [413.9, 425.2], "L24": [149.1, 285.3], "L25": [169.3, 411.1]}
STATIC_SCENES = {"static": ("static-dev.zip", "static-acceptance.zip", STATIC),
                 "stance": ("online-after.zip", "stance-acceptance.zip", STANCE)}


def frames(key):
    if key in STATIC_SCENES:
        start = None
        for rec, frame in read_static(ROOT / "recordings" / STATIC_SCENES[key][1]):
            if start is None:
                start = rec["monotonic"]
            yield rec["monotonic"] - start, rec["seq"], frame
        return
    prefix = {"left": "L", "right": "R"}[key]
    source = next((ROOT / "recordings").glob(prefix + "-*.mkv"))
    times = read_json(ROOT / "recordings/motion-time.json")[key]
    cap = cv2.VideoCapture(str(source))
    try:
        for i, t in enumerate(times):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing source frame {i} in {source.name}")
            yield t - times[0], i, cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        if cap.read()[0]:
            raise ValueError(f"Missing timestamps in {source.name}")
    finally:
        cap.release()


def static_truth(frame, origin, centers):
    """Carry manual coordinates through small camera vibrations using original pixels only."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    truth, quality = {}, []
    for name, point in centers.items():
        x, y = np.rint(point).astype(int)
        template = origin[y-7:y+8, x-7:x+8]
        area = gray[y-12:y+13, x-12:x+13]
        _, peak, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED))
        if peak < .82 or dx in (0, 10) or dy in (0, 10):
            raise ValueError(f"Static truth requires re-reading {name}: {peak:.3f}, {dx-5}, {dy-5}")
        truth[name] = [point[0] + dx - 5, point[1] + dy - 5]
        quality.append((peak, max(abs(dx-5), abs(dy-5))))
    return truth, quality


def replay(device, weight, out):
    refs = References()
    models = {"old": Analyzer(BASE_WEIGHT, device, refs, True), "new": Analyzer(weight, device, refs)}
    conditions = read_json(ROOT / "recordings/conditions.json")
    report = {}
    scenes = []
    for key, title in LABELS.items():
        if key in STATIC_SCENES:
            source, _, centers = STATIC_SCENES[key]
            _, origin = next(read_static(ROOT / "recordings" / source))
            origin = cv2.cvtColor(origin, cv2.COLOR_BGR2GRAY)
        images = out / "images" / key
        images.mkdir(parents=True, exist_ok=True)
        record, quality = [], []
        stats = {tag: Counter() for tag in models}
        running_gap = Counter()
        anchor_gray = None
        anchors = {}
        then = -10.
        for i, (stamp, frame_id, frame) in enumerate(frames(key)):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            current = {}
            if stamp - then >= .45:
                ref = reference(refs, frame)
                for tag, model in models.items():
                    anchors[tag] = model.infer(frame, ref)
                then, anchor_gray = stamp, gray
                current = anchors.copy()
            else:
                for tag, (side, points) in anchors.items():
                    points = follow(anchor_gray, gray, points, stationary_only=stamp - then >= 1.1)
                    current[tag] = (side if points else "U", points)
            row = {"id": frame_id, "t": round(stamp, 3), "img": f"images/{key}/{i:04d}.jpg"}
            if not cv2.imwrite(str(out / row["img"]), frame, [cv2.IMWRITE_JPEG_QUALITY, 86]):
                raise OSError(row["img"])
            truth = {}
            if key in STATIC_SCENES:
                truth, correlation = static_truth(frame, origin, centers)
                quality.extend(correlation)
                row["truth"] = truth
            hidden = {}
            for condition in conditions.get(key, []):
                if condition["first"] <= i <= condition["last"]:
                    hidden.update(dict.fromkeys(condition["ids"], condition["state"]))
            if hidden:
                row["hidden"] = hidden
            for tag, (side, points) in current.items():
                xy = {p["id"]: [p["x"], p["y"]] for p in points}
                row[tag] = {"side": side, "p": [[n, *v] for n, v in xy.items()]}
                stat = stats[tag]
                stat["frames"] += 1
                if key in STATIC_SCENES:
                    hits = {n for n in truth if n in xy and np.linalg.norm(np.array(xy[n])-truth[n]) <= 5}
                    stat["all5"] += FIVE <= hits
                    stat["L25"] += "L25" in hits
                    running_gap[tag] = 0 if FIVE <= hits else running_gap[tag] + 1
                    stat["longest_gap"] = max(stat["longest_gap"], running_gap[tag])
                    for n in centers:
                        stat[n + "_hit"] += n in hits
                for n, state in hidden.items():
                    stat[state + "_slots"] += 1
                    stat[state + "_shown"] += n in xy
            record.append(row)
        report[key] = {tag: dict(stat) for tag, stat in stats.items()}
        if quality:
            report[key]["truth_check"] = {"minimum_correlation": min(q[0] for q in quality),
                                          "maximum_shift_px": max(q[1] for q in quality)}
        scenes.append({"id": key, "title": title, "frames": record})
        print(key, report[key], flush=True)
    return report, scenes


def add_photos(out, scenes):
    tests = read_json(ROOT / "comparison/test.json")
    candidates = list(tests["summary"])
    assert len(candidates) == 2 and candidates[0] == "v5-epoch80"
    data = []
    (out / "images/test").mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(tests["frames"]):
        image = cv2.imread(str(ROOT / "fixtures/test" / case["image"]))
        row = {"id": case["number"], "t": i * 2, "img": "images/test/" + case["image"].replace(".png", ".jpg")}
        if not cv2.imwrite(str(out / row["img"]), image, [cv2.IMWRITE_JPEG_QUALITY, 89]):
            raise OSError(row["img"])
        row["truth"] = {n: v["xy"] for n, v in case["truth"].items() if v["state"] == "visible"}
        row["hidden"] = {n: v["state"] for n, v in case["truth"].items() if v["state"] != "visible"}
        for tag, name in zip(("old", "new"), candidates):
            src = case["predictions"][name]
            row[tag] = {"side": src["side"], "p": [[p["id"], p["x"], p["y"]] for p in src["points"]]}
        data.append(row)
    scenes.append({"id": "test", "title": "51 张留出照片", "frames": data})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights", type=Path, default=ROOT / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "review")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    out = args.output
    report, scenes = replay(int(args.device) if args.device.isdecimal() else args.device, args.weights, out)
    add_photos(out, scenes)
    write_json(ROOT / "comparison/replay.json", report)
    # A regular script also supports opening the downloaded page over file://.
    (out / "frames.js").write_text("window.SOARM_REPLAY=" + json.dumps(scenes, separators=(",", ":")) + ";\n")
