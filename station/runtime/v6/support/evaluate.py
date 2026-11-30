"""Compare v1 and v5 on the fixed holdout and generate the visual review data."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from train import BASE, PILOT, ROOT, SOURCE, digest, write_json

SIZE = (450, 800)
DISTANCE = 5.0
BOX_IOU = 0.5
POINT_CONFIDENCE = 0.55
PREDICT = dict(imgsz=640, conf=0.22, iou=0.70, max_det=40, device="cpu", verbose=False)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area - intersection) if area > intersection else 0.0


def predict(model, image, schema):
    result = model.predict(image, **PREDICT)[0]
    boxes = {}
    points = {}
    if result.keypoints is None:
        return boxes, points
    box_data = result.boxes.data.cpu().numpy()
    point_data = result.keypoints.data.cpu().numpy()
    for box, slots in sorted(zip(box_data, point_data), key=lambda pair: -pair[0][4]):
        x1, y1, x2, y2, confidence, cid = box
        group = schema[str(int(cid))]
        name = group["name"]
        if name in boxes:
            continue
        boxes[name] = {"xyxy": [float(v) for v in box[:4]], "confidence": float(confidence)}
        for hole, (x, y, conf) in zip(group["slots"], slots, strict=True):
            if (hole and conf >= POINT_CONFIDENCE and x1 <= x <= x2 and y1 <= y <= y2
                    and 0 <= x < SIZE[0] and 0 <= y < SIZE[1]):
                points[hole] = {"xy": [float(x), float(y)], "confidence": float(conf), "group": name}
    return boxes, points


def score_points(truth, predicted, allowed):
    visible = {name: point["xy"] for name, point in truth.items() if name in allowed and point["state"] == "visible"}
    estimates = {name: point for name, point in predicted.items() if name in allowed}
    errors = {name: math.dist(xy, estimates[name]["xy"]) for name, xy in visible.items() if name in estimates}
    hits = {name for name, error in errors.items() if error <= DISTANCE}
    misses = sorted(visible.keys() - hits)
    false_positives = estimates.keys() - hits

    # First reserve exact hits, then assign nearby, still-unmatched holes one to one.
    candidates = sorted(
        (math.dist(estimates[name]["xy"], visible[other]), name, other)
        for name in false_positives
        for other in misses
        if name != other
    )
    wrong_ids = {}
    claimed = set()
    for distance, name, other in candidates:
        if distance > DISTANCE:
            break
        if name not in wrong_ids and other not in claimed:
            wrong_ids[name] = other
            claimed.add(other)

    marks = {}
    for name in sorted(estimates):
        state = truth.get(name, {}).get("state")
        if name in hits:
            status = "hit"
        elif name in wrong_ids:
            status = "wrong_id"
        elif state == "visible":
            status = "offset"
        else:
            status = state or "unexpected"
        marks[name] = estimates[name] | {"status": status, "nearest_wrong_id": wrong_ids.get(name)}
    return {
        "counts": {
            "tp": len(hits), "fp": len(false_positives), "fn": len(misses),
            "visible": len(visible), "wrong_id": len(wrong_ids),
            "occluded": sum(p["state"] == "occluded" for name, p in truth.items() if name in allowed),
            "out_of_frame": sum(p["state"] == "out_of_frame" for name, p in truth.items() if name in allowed),
            "occluded_fp": sum(truth.get(name, {}).get("state") == "occluded" for name in false_positives),
            "out_of_frame_fp": sum(truth.get(name, {}).get("state") == "out_of_frame" for name in false_positives),
            "offset": sum(name in errors and errors[name] > DISTANCE for name in misses),
            "complete": int(bool(visible) and not misses and not false_positives),
        },
        "marks": marks, "misses": misses, "errors": errors,
    }


def score_boxes(truth, predictions):
    overlap = {name: iou(box["xyxy"], truth[name]) if name in truth else 0.0
               for name, box in predictions.items()}
    hits = {name for name, value in overlap.items() if value >= BOX_IOU}
    return {
        "counts": {"tp": len(hits), "fp": len(predictions) - len(hits), "fn": len(truth) - len(hits)},
        "marks": {name: box | {"iou": overlap[name], "hit": name in hits} for name, box in predictions.items()},
        "misses": sorted(truth.keys() - hits),
    }


def summarize(scored_frames):
    counts = Counter()
    errors = []
    for frame in scored_frames:
        counts.update(frame["counts"])
        errors.extend(frame.get("errors", {}).values())
    report = dict(counts)
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    report.update(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))
    if "visible" in counts:
        report.update(
            occluded_fp_rate=ratio(counts["occluded_fp"], counts["occluded"]),
            out_of_frame_fp_rate=ratio(counts["out_of_frame_fp"], counts["out_of_frame"]),
            error_n=len(errors),
            median_px=float(np.median(errors)) if errors else None,
            p90_px=float(np.percentile(errors, 90)) if errors else None,
        )
    return report


def fixture_checks():
    truth = {
        "L01": {"state": "visible", "xy": [10, 10]},
        "L02": {"state": "visible", "xy": [30, 30]},
        "L03": {"state": "occluded"},
        "L04": {"state": "out_of_frame"},
        "L05": {"state": "visible", "xy": [50, 50]},
        "L06": {"state": "visible", "xy": [70, 70]},
    }
    hits = score_points(truth, {
        "L01": {"xy": [13, 14]}, "R01": {"xy": [29, 30]}, "L03": {"xy": [2, 2]},
        "L04": {"xy": [3, 3]}, "L05": {"xy": [60, 50]},
    }, set(truth) | {"R01"})
    c = hits["counts"]
    assert (c["tp"], c["fp"], c["fn"], c["wrong_id"], c["occluded_fp"], c["out_of_frame_fp"], c["offset"]) == (1, 4, 3, 1, 1, 1, 1)
    assert hits["marks"]["R01"]["nearest_wrong_id"] == "L02"
    assert hits["misses"] == ["L02", "L05", "L06"]
    assert score_points(truth, {}, set(truth))["counts"]["fn"] == 4
    assert score_points({}, {}, set())["counts"]["complete"] == 0
    boxes = score_boxes({"L_G01": [0, 0, 10, 10]}, {
        "L_G01": {"xyxy": [0, 0, 10, 5]}, "R_G01": {"xyxy": [0, 0, 10, 10]},
    })
    assert boxes["counts"] == {"tp": 1, "fp": 1, "fn": 0}
    print("Score checks passed for exact tolerance, miss, wrong ID, offset, occluded/out-of-frame FP, empty and box IoU.",
          flush=True)


def load_truth(manifest, common, new_ids, split="test"):
    if digest(SOURCE / "hole-review.csv") != manifest["source_hole_review_sha256"]:
        raise ValueError("Hole review changed after the split was frozen")
    if digest(SOURCE / "frames.json") != manifest["source_frames_sha256"]:
        raise ValueError("Frame annotations changed after the split was frozen")
    frames = {f["number"]: f for f in json.loads((SOURCE / "frames.json").read_text())}
    selected = {row["number"]: row for row in manifest["images"] if row["split"] == split}
    truth = defaultdict(dict)
    with (SOURCE / "hole-review.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            number, hole, state = int(row["frame"]), row["hole"], row["state"]
            if number not in selected or hole not in common | new_ids:
                continue
            frame = frames[number]
            if state not in ("visible", "occluded", "out_of_frame") or hole in truth[number] or row["file"] != frame["file"]:
                raise ValueError(f"Invalid reference status for #{number} {hole}")
            point = {"state": state, "group": row["group"]}
            if state == "visible":
                point["xy"] = [float(row["x"]) * SIZE[0] / frame["width"], float(row["y"]) * SIZE[1] / frame["height"]]
                if not all(0 <= value < bound for value, bound in zip(point["xy"], SIZE, strict=True)):
                    raise ValueError(f"Visible point outside image for #{number} {hole}")
            truth[number][hole] = point
    for number, row in selected.items():
        frame = frames[number]
        expected = {hole for hole in common | new_ids if hole.startswith(frame["side"])}
        if set(truth[number]) != expected:
            raise ValueError(f"Incomplete reference states for #{number}")
        image = SOURCE / "images" / row["file"]
        if digest(image) != row["image_sha256"]:
            raise ValueError(f"{split} image changed: {image.name}")
        scale = [SIZE[0] / frame["width"], SIZE[1] / frame["height"]] * 2
        boxes = {g["name"]: [a * b for a, b in zip(g["bbox"], scale, strict=True)]
                 for g in frame["groups"] if g["bbox"]}
        yield row, image, truth[number], boxes


def run():
    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version

    manifest = json.loads((ROOT / "manifest.json").read_text())
    run_info = json.loads((ROOT / "training.json").read_text())
    schemas = {
        "v1": json.loads((PILOT / "schema.json").read_text())["classes"],
        "v5": json.loads((ROOT / "schema.json").read_text())["classes"],
    }
    ids = {version: {h for group in schema.values() for h in group["slots"] if h}
           for version, schema in schemas.items()}
    common = ids["v1"] & ids["v5"]
    new_ids = ids["v5"] - common
    if len(common) != 49 or new_ids != {"L23", "L24"}:
        raise ValueError("Unexpected hole mappings")

    weights = {"v1": BASE, "v5": ROOT / "best.pt"}
    shas = {version: digest(path) for version, path in weights.items()}
    if shas != {"v1": manifest["base_sha256"], "v5": run_info["best_sha256"]}:
        raise ValueError("Model weights changed before evaluation")
    models = {version: YOLO(str(path), task="pose") for version, path in weights.items()}

    frames = []
    review_images = ROOT / "review-images"
    review_images.mkdir(exist_ok=True)
    for row, source, truth, boxes in load_truth(manifest, common, new_ids):
        number = row["number"]
        raw = cv2.imread(str(source))
        if raw is None:
            raise ValueError(f"Cannot open test photo {source}")
        image = cv2.resize(raw, SIZE, interpolation=cv2.INTER_AREA)
        preview = review_images / f"{number}.jpg"
        if not cv2.imwrite(str(preview), image, [cv2.IMWRITE_JPEG_QUALITY, 93]):
            raise OSError(f"Failed to write review photo {preview}")
        evaluated = {"number": number, "file": row["file"], "side": row["side"],
                     "image": str(preview.relative_to(ROOT)), "truth": truth, "boxes": boxes}
        for version, model in models.items():
            predicted_boxes, predicted_points = predict(model, image, schemas[version])
            evaluated[version] = {
                "points": score_points(truth, predicted_points, common),
                "boxes": score_boxes(boxes, predicted_boxes),
                "extension": score_points(truth, predicted_points, new_ids),
            }
        old = evaluated["v1"]["points"]
        new = evaluated["v5"]["points"]
        lost = sorted({h for h, p in old["marks"].items() if p["status"] == "hit"} & set(new["misses"]))
        gained = sorted({h for h, p in new["marks"].items() if p["status"] == "hit"} & set(old["misses"]))
        added_fp = sorted({h for h, p in new["marks"].items() if p["status"] != "hit"}
                          - {h for h, p in old["marks"].items() if p["status"] != "hit"})
        removed_fp = sorted({h for h, p in old["marks"].items() if p["status"] != "hit"}
                            - {h for h, p in new["marks"].items() if p["status"] != "hit"})
        added_box_misses = sorted(set(evaluated["v5"]["boxes"]["misses"]) - set(evaluated["v1"]["boxes"]["misses"]))
        added_box_fp = sorted({name for name, box in evaluated["v5"]["boxes"]["marks"].items() if not box["hit"]}
                              - {name for name, box in evaluated["v1"]["boxes"]["marks"].items() if not box["hit"]})
        evaluated["changes"] = {"lost": lost, "gained": gained, "added_fp": added_fp, "removed_fp": removed_fp,
                                "added_box_misses": added_box_misses, "added_box_fp": added_box_fp}
        evaluated["regressed"] = any((lost, added_fp, added_box_misses, added_box_fp))
        frames.append(evaluated)
        print(f"#{number}: {old['counts']['tp']} -> {new['counts']['tp']} common hits", flush=True)

    if len(frames) != 51:
        raise ValueError(f"Expected 51 paired results, got {len(frames)}")
    metrics = {}
    for version in models:
        metrics[version] = {
            "points": summarize([f[version]["points"] for f in frames]),
            "boxes": summarize([f[version]["boxes"] for f in frames]),
            "by_side": {side: summarize([f[version]["points"] for f in frames if f["side"] == side]) for side in "LR"},
        }
    extension = summarize([f["v5"]["extension"] for f in frames])
    extension_by_id = {
        hole: summarize([score_points(f["truth"], f["v5"]["extension"]["marks"], {hole}) for f in frames])
        for hole in sorted(new_ids)
    }
    old, new = (metrics[version]["points"] for version in models)
    visible_by_id = Counter(hole for f in frames for hole, truth in f["truth"].items()
                            if hole in common and truth["state"] == "visible")
    missed_by_id = {version: Counter(hole for f in frames for hole in f[version]["points"]["misses"])
                    for version in models}
    by_hole = {hole: {"visible": count, "v1_missed": missed_by_id["v1"][hole],
                      "v5_missed": missed_by_id["v5"][hole]}
               for hole, count in sorted(visible_by_id.items())}
    criteria = {
        "f1_higher": new["f1"] > old["f1"],
        "recall_not_lower": new["recall"] >= old["recall"],
        "occlusion_fp_rate_not_higher": new["occluded_fp_rate"] <= old["occluded_fp_rate"],
    }
    summary = {
        "images": len(frames), "common_ids": sorted(common), "models_sha256": shas,
        "settings": PREDICT | {"analysis_size": SIZE, "point_confidence": POINT_CONFIDENCE,
                               "point_tolerance_px": DISTANCE, "box_match_iou": BOX_IOU},
        "evaluation_environment": {"ultralytics": ultralytics_version, "torch": torch.__version__, "opencv": cv2.__version__},
        "metrics": metrics, "by_hole": by_hole, "extension": extension, "extension_by_id": extension_by_id,
        "criteria": criteria, "improved": all(criteria.values()),
        "regressed_frames": [f["number"] for f in frames if f["regressed"]],
    }
    write_json(ROOT / "metrics.json", summary)
    write_json(ROOT / "results.json", frames)
    (ROOT / "review-data.js").write_text(
        "window.SOARM_REVIEW = " + json.dumps({"summary": summary, "frames": frames}, ensure_ascii=False, allow_nan=False) + ";\n"
    )
    write_report(summary, run_info)


def write_report(summary, run_info):
    def pct(value):
        return "—" if value is None else f"{value:.1%}"

    def row(name, key, unit="", block="points"):
        before, after = (summary["metrics"][v][block][key] for v in ("v1", "v5"))
        delta = after - before if before is not None and after is not None else None
        if unit == "%":
            change = "—" if delta is None else f"{delta * 100:+.1f} 个百分点"
            return f"| {name} | {pct(before)} | {pct(after)} | {change} |"
        if unit == "px":
            cells = ["—" if v is None else f"{v:.2f} px" for v in (before, after)]
            change = "—" if delta is None else f"{delta:+.2f} px"
            return f"| {name} | {cells[0]} | {cells[1]} | {change} |"
        return f"| {name} | {before} | {after} | {delta:+d} |"

    old, new = (summary["metrics"][v]["points"] for v in ("v1", "v5"))
    decision = "新版通过整体改善判据。" if summary["improved"] else "新版未同时满足三项整体改善判据。"
    lines = [
        "# SOARM v1 与 v5 孔位模型对比", "",
        f"{decision} 51 张实拍照片来自同一工件和同一次采集，左 26 张、右 25 张。"
        f"两版共同评估 49 个孔号，测试集共有 {new['visible']} 个可见孔心。", "",
        "| 指标 | 旧版 v1 | 新版 v5 | 新版变化 |", "|---|---:|---:|---:|",
        row("共同孔位 F1", "f1", "%"), row("孔心命中率（召回率）", "recall", "%"),
        row("孔心精确率", "precision", "%"), row("命中孔心", "tp"),
        row("漏检孔心", "fn"), row("误报孔心", "fp"), row("错报孔号", "wrong_id"),
        row("已报对号但偏离超过 5 px", "offset"), row("遮挡误报孔心", "occluded_fp"),
        row("遮挡误报率", "occluded_fp_rate", "%"), row("出画误报孔心", "out_of_frame_fp"),
        row("出画误报率", "out_of_frame_fp_rate", "%"),
        row("孔心误差中位数", "median_px", "px"), row("孔心误差 P90", "p90_px", "px"),
        row("共同孔位全对照片", "complete"), row("局部框精确率", "precision", "%", "boxes"),
        row("局部框召回率", "recall", "%", "boxes"), "",
        f"遮挡误报率分母为 {new['occluded']} 个已标记遮挡的孔位，"
        f"出画误报率分母为 {new['out_of_frame']} 个已标记出画的孔位。"
        f"位置误差纳入全部有同号预测的可见孔，旧版 {old['error_n']} 个，新版 {new['error_n']} 个。"
        "错号、偏移、遮挡与出画计数可以重叠。", "",
        "## 新增孔号", "",
    ]
    for hole, rec in summary["extension_by_id"].items():
        lines.append(f"- {hole} 命中 {rec['tp']}/{rec['visible']}，漏检 {rec['fn']}，误报 {rec['fp']}。")
    lines += ["", "## 左右面和逐图复核", ""]
    for side, label in (("L", "左面"), ("R", "右面")):
        old_side, new_side = (summary["metrics"][v]["by_side"][side] for v in ("v1", "v5"))
        lines.append(f"- {label}孔心命中从 {old_side['tp']}/{old_side['visible']} 到 {new_side['tp']}/{new_side['visible']}。")
    remaining = sorted(summary["by_hole"].items(), key=lambda item: (-item[1]["v5_missed"], item[0]))
    largest_misses = [f"{hole}（{values['v5_missed']}/{values['visible']}）"
                      for hole, values in remaining[:3] if values["v5_missed"]]
    if largest_misses:
        lines.append(f"- 新版漏检最多的孔号为 {'、'.join(largest_misses)}，括号内为漏检数／可见数。")
    lines += [
        f"- {len(summary['regressed_frames'])} 张至少出现一个新增漏检或误报，包含孔心及局部框。"
        "逐图页提供退步筛选及具体编号。", "",
        "## 复现与范围", "",
        f"- Jetson {run_info['device']} CUDA 训练运行 `{run_info['run']}`，实际执行 {run_info['epochs']} 轮。"
        "划分见 [manifest.json](manifest.json)，"
        "参数见 [training.yaml](training.yaml)。",
        "- 两版均以 450×800 图像输入，推理尺寸 640，框阈值 0.22、孔心阈值 0.55、NMS IoU 0.70。"
        "孔心命中要求同号且距离 ≤5 像素，局部框命中要求同类且 IoU ≥0.50。"
        "每类取最高分框，测试使用模型直出。",
        "- 结果衡量照片上的孔心定位和区域检测。螺丝有无与现场实时效果未在本实验评估。", "",
        "[51 张逐图对比](index.html) · [机器可读统计](metrics.json) · [逐图结果](results.json)",
    ]
    (ROOT / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run scoring fixtures without loading any model")
    args = parser.parse_args()
    fixture_checks()
    if not args.check:
        run()
