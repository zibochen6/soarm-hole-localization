"""Local right-side SOARM registration, sample-based inspection and evidence."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "right-inspection"
RAW_SIZE = (2560, 1440)
UPRIGHT_SIZE = RAW_SIZE[::-1]
FRAMES = 3
LABELS = {"installed": "已装", "missing": "漏装", "review": "需复核", "reserved": "设计留空"}
MIN_SAMPLES = 5
FEATURE_SIZE = 12


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"无法读取图像 {path}")
    return image


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"无法保存图像 {path}")


def upright(image):
    size = image.shape[1], image.shape[0]
    if size == RAW_SIZE:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if size == UPRIGHT_SIZE:
        return image
    raise ValueError(f"图像尺寸 {size[0]}×{size[1]} 与标定不符")


def save_reference(root, frame):
    ok, png = cv2.imencode(".png", upright(frame), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError("无法编码参考图")
    data = png.tobytes()
    path = root / "references" / f"{sha256(data).hexdigest()}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path.relative_to(root).as_posix()


def load_template(root):
    return validate_template(json.loads((root / "template.json").read_text()))


def validate_template(config):
    if config["schema"] != 1:
        raise ValueError("标定文件版本不受支持")
    seen = set()
    numbers = {f"R{i:02d}" for i in range(1, 28)}
    for group in config["groups"]:
        if len(group["anchors"]) < 3 or not group["holes"]:
            raise ValueError(f"{group['name']} 需要至少三个定位锚点以及孔位")
        centers = np.array([anchor["center"] for anchor in group["anchors"]])
        if centers.shape[1:] != (2,) or np.linalg.matrix_rank(centers - centers.mean(axis=0)) < 2:
            raise ValueError(f"{group['name']} 的锚点需要分散在不同方位")
        for hole in group["holes"]:
            if hole["id"] in seen or hole["id"] not in numbers:
                raise ValueError(f"重复或无效的 v4 右侧孔号 {hole['id']}")
            if hole["state"] not in ("pending", "required", "reserved") or not 12 <= hole["diameter"] <= 120:
                raise ValueError(f"{hole['id']} 的状态或像素直径无效")
            seen.add(hole["id"])
    return config


def crop(image, center, radius):
    x, y = center
    if min(x - radius, y - radius) < 0 or x + radius >= image.shape[1] or y + radius >= image.shape[0]:
        return None
    return image[y-radius:y+radius+1, x-radius:x+radius+1]


def locate_anchor(gray, anchor, bounds):
    center, patch = anchor
    radius = patch.shape[0] // 2
    search = crop(gray, center, radius + bounds)
    if search is None:
        return None
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, peak = cv2.minMaxLoc(scores)
    x, y = peak
    scores[max(0, y-4):y+5, max(0, x-4):x+5] = -1
    # A second distinct peak can move a hole to the neighboring screw.
    if score < .65 or score - scores.max() < .045:
        return None
    return center[0] + x - bounds, center[1] + y - bounds


def register(gray, anchors, bounds):
    points = [locate_anchor(gray, anchor, bounds) for anchor in anchors]
    if any(point is None for point in points):
        return None
    source = np.array([anchor[0] for anchor in anchors], dtype=np.float64)
    target = np.array(points, dtype=np.float64)
    design = np.zeros((len(source)*2, 4))
    design[0::2] = np.column_stack((source[:, 0], -source[:, 1], np.ones(len(source)), np.zeros(len(source))))
    design[1::2] = np.column_stack((source[:, 1], source[:, 0], np.zeros(len(source)), np.ones(len(source))))
    a, b, tx, ty = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    matrix = np.array([[a, -b, tx], [b, a, ty]])
    scale = np.hypot(a, b)
    error = np.linalg.norm(cv2.transform(source[None], matrix)[0] - target, axis=1).max()
    if not .94 <= scale <= 1.06 or abs(np.degrees(np.arctan2(b, a))) > 5 or error > 3:
        return None
    return matrix


grid_x, grid_y = np.meshgrid(np.arange(48) - 23.5, np.arange(48) - 23.5)
radius = np.hypot(grid_x, grid_y)
BANDS = [(radius >= start) & (radius < stop) for start, stop in ((0, 9), (9, 14), (14, 19))]
EXPOSURE_REGION = radius < 16
FOCUS_REGION = radius < 19
REFERENCE_RING = (radius >= 20) & (radius < 23)
CONTRAST_REGION = radius < 23


def linear_quantiles(values, *fractions):
    positions = (values.size - 1) * np.asarray(fractions)
    lower = positions.astype(np.intp)
    upper = np.minimum(lower + 1, values.size - 1)
    samples = np.partition(values, (*lower, *upper))
    return samples[lower] + (samples[upper].astype(float) - samples[lower]) * (positions - lower)


def describe(gray, center, diameter, *, normalize_contrast=False):
    pixels = int(round(diameter * 1.5))
    x, y = center
    half = pixels / 2
    if min(x - half, y - half) < 0 or x + half >= gray.shape[1] or y + half >= gray.shape[0]:
        return None, "孔位出画"
    patch = cv2.getRectSubPix(gray, (pixels, pixels), (float(x), float(y)))
    patch = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
    if np.mean(patch[EXPOSURE_REGION] >= 250) > .20:
        return None, "孔口过曝"
    if cv2.Laplacian(patch, cv2.CV_32F)[FOCUS_REGION].var() < 18:
        return None, "孔内细节不清"
    ring_level, = linear_quantiles(patch[REFERENCE_RING], .5)
    scale = 255.
    if normalize_contrast:
        low, high = linear_quantiles(patch[CONTRAST_REGION], .08, .92)
        scale = max(float(high - low), 32.)
    smooth = cv2.GaussianBlur(patch.astype(np.float32) / scale, (3, 3), .65)
    edges = cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
                          cv2.Sobel(smooth, cv2.CV_32F, 0, 1)) / 4
    features = []
    for band in BANDS:
        middle, bright = linear_quantiles(smooth[band], .5, .85)
        edge_strength = edges[band]
        edge_bright, = linear_quantiles(edge_strength, .85)
        features.extend((middle - ring_level / scale, bright - ring_level / scale,
                         edge_strength.mean(), edge_bright))
    return np.array(features), ""


def distance(features, examples):
    distances = np.linalg.norm(examples - features, axis=1) / np.sqrt(FEATURE_SIZE)
    return float(np.sort(distances)[:3].mean())


def fit_states(samples):
    installed, missing = (np.asarray(samples.get(state, []), dtype=float) for state in ("installed", "missing"))
    if min(len(installed), len(missing)) < MIN_SAMPLES:
        return None
    own_installed = [distance(x, np.delete(installed, i, axis=0)) for i, x in enumerate(installed)]
    own_missing = [distance(x, np.delete(missing, i, axis=0)) for i, x in enumerate(missing)]
    yes = np.array([distance(x, missing) - own for x, own in zip(installed, own_installed)])
    no = np.array([own - distance(x, installed) for x, own in zip(missing, own_missing)])
    midpoint = (np.median(yes) + np.median(no)) / 2
    upper = max(midpoint + .003, max(no) + .003)
    lower = min(midpoint - .003, min(yes) - .003)
    if np.mean(yes >= upper) < .8 or np.mean(no <= lower) < .8:
        return None
    novelty = tuple(max(.025, np.quantile(values, .9) * 1.8) for values in (own_installed, own_missing))
    return installed, missing, upper, lower, novelty


def classify(features, model):
    if model is None:
        return "review", "样本不足或两类分数重叠", None
    installed, missing, upper, lower, (limit_yes, limit_no) = model
    yes, no = distance(features, installed), distance(features, missing)
    score = no - yes
    if score >= upper and yes <= limit_yes:
        return "installed", "", score
    if score <= lower and no <= limit_no:
        return "missing", "", score
    return "review", "孔内特征超出样本范围或分数接近", score


class Inspector:
    def __init__(self, root, config=None):
        self.root = root
        self.config = load_template(root) if config is None else validate_template(config)
        ref = root / self.config["reference"]
        gray = cv2.cvtColor(upright(read_image(ref)), cv2.COLOR_BGR2GRAY)
        sample_files = sorted((root / "samples").glob("*.json"))
        self.sample_records = [json.loads(path.read_text())["holes"] for path in sample_files]
        self.holes = {}
        self.groups = []
        self.label_left = set()
        for group in self.config["groups"]:
            if not group["enabled"]:
                continue
            anchors = []
            for anchor in group["anchors"]:
                center = tuple(anchor["center"])
                patch = crop(gray, center, anchor["radius"])
                if patch is None or patch.std() < 7:
                    raise ValueError(f"{group['name']} 有锚点越界或缺少纹理")
                anchors.append((center, patch))
            self.groups.append((group, anchors))
            self.holes.update((hole["id"], hole) for hole in group["holes"])
            mid_x = np.mean([hole["center"][0] for hole in group["holes"]])
            self.label_left.update(hole["id"] for hole in group["holes"] if hole["center"][0] < mid_x)

    def sample_key(self, number):
        # State or pilot-scope changes keep samples. Geometry or reference changes start a new set.
        for group, _ in self.groups:
            if number in {hole["id"] for hole in group["holes"]}:
                hole = self.holes[number]
                inputs = [self.config["reference"], group["anchors"], group["search"], hole["center"], hole["diameter"]]
                return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
        raise KeyError(number)

    def samples(self, number):
        result = {"installed": [], "missing": []}
        key = self.sample_key(number)
        for run in self.sample_records:
            entry = run.get(number)
            if entry and entry["key"] == key:
                result[entry["state"]].append(entry["features"])
        return result

    def observe(self, image):
        gray = cv2.cvtColor(upright(image), cv2.COLOR_BGR2GRAY)
        observations = {}
        for group, anchors in self.groups:
            warp = register(gray, anchors, group["search"])
            for hole in group["holes"]:
                number = hole["id"]
                if warp is None:
                    observations[number] = (None, None, "定位不可靠，请复位或检查遮挡")
                    continue
                center = warp @ np.array([*hole["center"], 1])
                diameter = hole["diameter"] * np.linalg.norm(warp[0, :2])
                features, reason = describe(gray, center, diameter)
                observations[number] = (center, features, reason)
        return observations

    def run(self, frames, capture_reason="", tags=None):
        report_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
        folder = self.root / "runs" / report_id
        paths = [f"frame-{i}.png" for i in range(1, len(frames)+1)]
        for path, image in zip(paths, frames):
            write_image(folder / path, image)
        if len(frames) != FRAMES and not capture_reason:
            capture_reason = "需要三张独立原始帧"
        try:
            per_frame = [self.observe(image) for image in frames] if not capture_reason else []
        except ValueError as error:
            per_frame = []
            capture_reason = str(error)

        rows = {}
        sample_updates = {}
        for number, hole in self.holes.items():
            observation = [obs[number] for obs in per_frame]
            centers = [np.round(item[0], 2).tolist() if item[0] is not None else None for item in observation]
            sample = self.samples(number)
            stored = {kind: len(items) for kind, items in sample.items()}
            reason = capture_reason or next((item[2] for item in observation if item[2]), "")
            if not reason and np.max(np.linalg.norm(np.asarray(centers) - centers[0], axis=1)) > 3:
                reason = "三帧之间孔位仍在移动"

            state = "review"
            scores = []
            if hole["state"] == "reserved":
                state, reason = "reserved", ""
            elif hole["state"] == "pending":
                reason = reason or "应装状态待现场确认"
            elif not reason and tags and number in tags:
                features = np.median([item[1] for item in observation], axis=0)
                sample_updates[number] = {"key": self.sample_key(number), "state": tags[number],
                                          "features": features.tolist()}
                stored[tags[number]] += 1
                reason = "已记录人工确认的采样标签"
            elif not reason:
                model = fit_states(sample)
                decisions = [classify(item[1], model) for item in observation]
                scores = [round(score, 5) if score is not None else None for _, _, score in decisions]
                verdicts = {item[0] for item in decisions}
                if len(verdicts) == 1:
                    state, reason = decisions[0][:2]
                else:
                    reason = "三帧判定不一致"
            rows[number] = {
                "configured": hole["state"], "status": state, "reason": reason, "centers": centers,
                "diameter": hole["diameter"], "samples": stored, "scores": scores,
                "sample_saved": number in sample_updates,
            }

        required = sum(row["configured"] == "required" for row in rows.values())
        if tags:
            result = "sample" if sample_updates else "review"
        elif any(row["status"] == "missing" for row in rows.values()):
            result = "missing"
        elif required and all(row["status"] in ("installed", "reserved") for row in rows.values()):
            result = "pass"
        else:
            result = "review"
        active = [group["name"] for group, _ in self.groups]
        report = {
            "id": report_id, "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scope": "SOARM 右壁面试点", "groups": active, "required": required, "result": result,
            "capture_issue": capture_reason, "frames": paths, "reference": self.config["reference"],
            "template": self.config, "holes": rows,
        }
        if frames:
            try:
                view = upright(frames[-1]).copy()
            except ValueError:
                view = frames[-1].copy()
            for number, row in rows.items():
                centers = row["centers"]
                if centers and centers[-1] is not None:
                    draw_hole(view, number, centers[-1], row["diameter"], row["status"],
                              left=number in self.label_left)
            write_image(folder / "result.png", view)
        write_json(folder / "result.json", report)
        if sample_updates:
            write_json(self.root / "samples" / f"{report_id}.json",
                       {"run": report_id, "holes": sample_updates})
        return folder, report


def draw_hole(image, number, center, diameter, state, *, left=False):
    colors = {"installed": (82, 194, 53), "missing": (46, 64, 239),
              "review": (42, 194, 246), "reserved": (173, 173, 173), "anchor": (255, 209, 79)}
    x, y = map(round, center)
    color = colors[state]
    radius = int(round(diameter / 2))
    cv2.circle(image, (x, y), radius, color, 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), _ = cv2.getTextSize(number, font, .58, 1)
    offset = -(radius + 5 + width) if left else radius + 5
    label = (x + offset, y + height//2)
    cv2.putText(image, number, label, font, .58, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(image, number, label, font, .58, color, 1, cv2.LINE_AA)


def capture_burst(camera, triggered):
    frames = []
    previous = 0
    previous_time = triggered
    deadline = time.monotonic() + 2
    stream_started = False
    while time.monotonic() < deadline:
        frame, seq, at, connected, _, _ = camera.snapshot()
        if connected and frame is not None and seq > previous and at >= previous_time + .09:
            frames.append(frame)
            previous, previous_time = seq, at
            stream_started = True
            if len(frames) == FRAMES:
                return frames, ""
        elif stream_started and not connected:
            return frames, "检查时相机断流"
        time.sleep(.025)
    return frames, "相机断流或新帧不足"


def main():
    parser = argparse.ArgumentParser(description="从原始帧离线复跑 SOARM 右壁面检查")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--image", action="append", type=Path, required=True)
    args = parser.parse_args()
    if len(args.image) not in (1, FRAMES):
        parser.error("指定一张待复核图或三张独立原始帧")
    if len({image.resolve() for image in args.image}) != len(args.image):
        parser.error("每张原始帧必须来自不同文件")
    try:
        folder, report = Inspector(args.data).run([read_image(path) for path in args.image])
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(2, f"{error}\n")
    print(folder)
    print(report["result"])
    return {"pass": 0, "missing": 1, "review": 2}[report["result"]]


if __name__ == "__main__":
    raise SystemExit(main())
