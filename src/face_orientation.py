"""Isolated four-view recognizer; no camera, UI, or live calibration writes."""

import argparse
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from pathlib import Path
from time import monotonic, perf_counter

import cv2
import numpy as np

import right27_inspection as core
import right_inspection as base


FACES = ("L", "R", "T", "B")
LABELS = {"L": "左面", "R": "右面", "T": "顶部", "B": "底部"}
MIN_MARGIN = .08
MIN_REGION_SPACING = 100.0
CONFIRM_FRAMES = 3
MAX_FRAME_AGE = 1.2
CANVAS_WIDTH, CANVAS_HEIGHT = base.UPRIGHT_SIZE


@dataclass(frozen=True)
class Region:
    name: str
    anchors: tuple
    center: tuple[float, float]


@dataclass(frozen=True)
class RegionEvidence:
    name: str
    score: float
    inliers: int
    center: tuple[float, float] | None
    reason: str


@dataclass(frozen=True)
class FaceEvidence:
    score: float
    pair: tuple[str, ...]
    regions: tuple[RegionEvidence, ...]


@dataclass(frozen=True)
class Match:
    candidate: str | None
    scores: dict[str, FaceEvidence]
    margin: float
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class Decision:
    face: str | None
    candidate: str | None
    streak: int
    status: str
    reason: str
    seq: int | None


def normalized_gray(frame):
    """Letterbox rather than stretch; accept the native camera or upright photos."""
    if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("无有效图像")
    if (frame.shape[1], frame.shape[0]) == base.RAW_SIZE:
        frame = base.upright(frame)
    if frame.shape[1] > frame.shape[0]:
        raise ValueError("请使用竖幅照片或相机原始分辨率")
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape
    scale = min(CANVAS_WIDTH / w, CANVAS_HEIGHT / h)
    width, height = round(w * scale), round(h * scale)
    x, y = (CANVAS_WIDTH - width) // 2, (CANVAS_HEIGHT - height) // 2
    if (width, height) != (w, h):
        frame = cv2.resize(frame, (width, height),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH), dtype=np.uint8)
    gray[y:y + height, x:x + width] = frame
    return gray, (x, y, width, height)


def compatible_pair(a, b, ea, eb):
    """Two independent regions must agree on their relative geometry."""
    if ea.center is None or eb.center is None:
        return False
    source = np.subtract(b.center, a.center)
    target = np.subtract(eb.center, ea.center)
    length = float(np.linalg.norm(source))
    target_length = float(np.linalg.norm(target))
    if length < MIN_REGION_SPACING or not .8 <= target_length / length <= 1.2:
        return False
    angle = np.degrees(np.arctan2(
        source[0] * target[1] - source[1] * target[0], source @ target))
    return abs(angle) <= 15 and target_length >= MIN_REGION_SPACING


def score_face(regions, evidence):
    pairs = [
        ((ea.score + eb.score) / 2, (a.name, b.name))
        for (a, ea), (b, eb) in combinations(zip(regions, evidence), 2)
        if compatible_pair(a, b, ea, eb)
    ]
    score, pair = max(pairs, default=(0., ()))
    return FaceEvidence(float(score), pair, tuple(evidence))


def choose_face(scores):
    ranking = sorted(scores.items(), key=lambda item: item[1].score, reverse=True)
    face, best = ranking[0]
    # A competing view may have only one visible structural region (e.g. while
    # turning the arm). Its strong evidence still vetoes a confident switch;
    # it never suffices to select that competing view on its own.
    opposing = max(
        max([other.score, *(r.score for r in other.regions if r.center is not None)])
        for _, other in ranking[1:]
    )
    margin = best.score - opposing
    if not best.pair:
        return None, margin, "没有两处可靠且几何一致的结构区域"
    if margin < MIN_MARGIN:
        return None, margin, "候选面匹配接近，无法可靠区分"
    return face, margin, "两处独立结构匹配且领先其他候选面"


class OrientationMatcher:
    """All four face candidates compete on the same frame and same score scale."""

    def __init__(self, config_path):
        path = Path(config_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != 1 or set(data.get("faces", {})) != set(FACES):
            raise ValueError("必须提供 L/R/T/B 四面的独立朝向参考标定")
        self.regions = {
            face: self._load_regions(path.parent, data["faces"][face]) for face in FACES
        }

    @staticmethod
    def _load_regions(folder, spec):
        frame = base.read_image(folder / spec["image"])
        gray, (left, top, width, height) = normalized_gray(frame)
        reduced = core.coarse_image(gray)
        coordinate_width = spec.get("coordinate_width", frame.shape[1])
        if type(coordinate_width) is not int or coordinate_width <= 0:
            raise ValueError("coordinate_width 必须是标点时使用的竖幅图像宽度")
        scale = width / coordinate_width
        groups = spec["regions"]
        if not 2 <= len(groups) <= 3:
            raise ValueError("每面需要 2–3 处独立结构区域")
        if len({g["name"] for g in groups}) != len(groups):
            raise ValueError("结构区域名称不能重复")
        regions = []
        for group in groups:
            anchors = []
            if not 3 <= len(group["anchors"]) <= 8:
                raise ValueError(f"{group['name']} 需要 3–8 个分散锚点")
            for item in group["anchors"]:
                x, y = item["center"]
                center = (round(left + (x + .5) * scale - .5),
                          round(top + (y + .5) * scale - .5))
                radius = round(item["radius"] * scale)
                if not 12 <= radius <= 64:
                    raise ValueError(f"{group['name']} 的锚点大小超出范围")
                if not (left + radius <= center[0] < left + width - radius
                        and top + radius <= center[1] < top + height - radius):
                    raise ValueError(f"{group['name']} 的锚点超出实际图像")
                scaled = tuple(round((axis + .5) / core.COARSE_SCALE - .5)
                               for axis in center)
                full = base.crop(gray, center, radius)
                small = base.crop(reduced, scaled, max(3, round(radius / core.COARSE_SCALE)))
                if full is None or small is None or min(full.std(), small.std()) < 5:
                    raise ValueError(f"{group['name']} 的锚点纹理不足：{item['center']}")
                anchors.append(core.Anchor(np.asarray(center, dtype=float), full, scaled, small))
            centers = np.array([anchor.center for anchor in anchors])
            if np.linalg.svd(centers - centers.mean(axis=0), compute_uv=False)[1] < 10:
                raise ValueError(f"{group['name']} 的锚点不能共线或重复")
            regions.append(Region(group["name"], tuple(anchors),
                                  tuple(map(float, centers.mean(axis=0)))))
        for a, b in combinations(regions, 2):
            if np.linalg.norm(np.subtract(a.center, b.center)) < MIN_REGION_SPACING:
                raise ValueError("两处结构区域距离太近，不属于独立证据")
            if any(np.linalg.norm(x.center - y.center) <= (x.patch.shape[0] + y.patch.shape[0]) / 2
                   for x in a.anchors for y in b.anchors):
                raise ValueError("不同结构区域的锚点不能重叠")
        return tuple(regions)

    @staticmethod
    def _match_region(region, gray, small):
        trace = core.InspectionTrace(region.name, "")
        matrix, reason = core.reacquire(gray, small, region.anchors, trace=trace)
        if matrix is None:
            return RegionEvidence(region.name, 0., 0, None, reason)
        accepted = next((attempt for attempt in reversed(trace.attempts)
                         if attempt.get("accepted")), None)
        # Keep exactly the same verified inlier score used by the locator.
        if accepted is None:  # fail closed if the locator cannot supply evidence
            return RegionEvidence(region.name, 0., 0, None, "缺少锚点几何核验")
        center = tuple(map(float, matrix @ [*region.center, 1]))
        count = sum(bool(anchor.get("inlier")) for anchor in accepted["anchors"])
        return RegionEvidence(region.name, float(accepted["median"]), count, center, "")

    def recognize(self, frame):
        start = perf_counter()
        gray, _ = normalized_gray(frame)
        small = core.coarse_image(gray)
        scores = {}
        for face, regions in self.regions.items():
            evidence = [self._match_region(region, gray, small) for region in regions]
            scores[face] = score_face(regions, evidence)
        face, margin, reason = choose_face(scores)
        return Match(face, scores, float(margin), reason, (perf_counter() - start) * 1000)


class OrientationGate:
    """Confirm on three distinct fresh frames; revoke on first lost/conflicting frame."""

    def __init__(self):
        self.reset()

    def reset(self, reason="等待可靠朝向"):
        self.last_at = None
        self.last_seq = None
        self.decision = Decision(None, None, 0, "unknown", reason, None)
        return self.decision

    def current(self, now=None):
        now = monotonic() if now is None else now
        if self.last_at is not None and not 0 <= now - self.last_at <= MAX_FRAME_AGE:
            return self.reset("朝向结果已过期")
        return self.decision

    def update(self, match, seq, received, *, now=None):
        now = monotonic() if now is None else now
        if match is None or not 0 <= now - received <= MAX_FRAME_AGE:
            return self.reset("相机断开或图像已过期")
        self.current(now)
        if self.last_seq is not None and seq == self.last_seq:
            return self.decision  # a cached frame is not fresh evidence
        if self.last_seq is not None and (seq < self.last_seq or received <= self.last_at):
            self.reset("图像顺序异常，重新确认朝向")
            return self.decision
        prior = self.decision
        self.last_seq, self.last_at = seq, received
        face = match.candidate
        if face not in FACES:
            self.decision = Decision(None, None, 0, "unknown", match.reason, seq)
        else:
            streak = min(CONFIRM_FRAMES, prior.streak + 1) if prior.candidate == face else 1
            confirmed = face if streak == CONFIRM_FRAMES else None
            self.decision = Decision(confirmed, face, streak,
                                     "confirmed" if confirmed else "confirming",
                                     match.reason if confirmed else f"等待连续 {CONFIRM_FRAMES} 帧确认",
                                     seq)
        return self.decision


class RecipeOrientation:
    """Bind recognition to the current station calibration before a multi-view vote."""
    def __init__(self, references):
        self.gate = OrientationGate()
        path = references.root / 'orientation' / 'field' / 'face-config.json'
        self.matcher = None
        self.reason = ''
        try:
            config = json.loads(path.read_text())
            for face in FACES:
                active = references.active(face)
                if not active or config['faces'][face].get('source_profile') != active['version']:
                    raise ValueError('请补齐与当前标定一致的四面朝向参考图')
            self.matcher = OrientationMatcher(path)
        except (OSError, ValueError, TypeError, KeyError, cv2.error) as exc:
            self.reason = f'四面朝向标定未就绪：{exc}'

    def identify(self, frame, seq, received):
        if self.matcher is None:
            return self.gate.reset(self.reason)
        return self.gate.update(self.matcher.recognize(frame), seq, received)


def evaluate_manifest(matcher, manifest_path):
    """Each separately labelled placement contains an ordered frame sequence."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("验收需有独立且唯一编号的摆放记录")
    results = []
    for case in cases:
        expected = case["expected"]
        if expected not in (*FACES, None):
            raise ValueError(f"无效真值：{expected}")
        frames = case["frames"]
        if len(frames) < CONFIRM_FRAMES or len(set(frames)) != len(frames):
            raise ValueError(f"{case['id']} 需要至少三张不同的帧")
        times = case.get("times_s", [i / 3 for i in range(len(frames))])
        if (len(times) != len(frames) or not all(np.isfinite(t) for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError(f"{case['id']} 的采集时刻必须与帧一一对应且递增")
        gate = OrientationGate()
        matches, decisions = [], []
        for seq, frame in enumerate(frames):
            match = matcher.recognize(base.read_image(path.parent / frame))
            # Recorded capture timing when available. The replay itself is not
            # a live end-to-end latency measurement.
            at = times[seq]
            decision = gate.update(match, seq, at, now=at)
            matches.append(match)
            decisions.append(decision)
        wrong = any(d.face is not None and d.face != expected for d in decisions)
        actual = decisions[-1].face
        outcome = "wrong" if wrong else "correct" if actual == expected else "rejected"
        first = next((t - times[0] for t, d in zip(times, decisions)
                      if d.face is not None), None)
        results.append(dict(id=case["id"], expected=expected, actual=actual, outcome=outcome,
                            candidates=[m.candidate for m in matches],
                            confirmed=[d.face for d in decisions],
                            first_confirmation_s=first,
                            capture_timing="recorded" if "times_s" in case else "simulated",
                            analysis_ms=[round(m.elapsed_ms, 1) for m in matches]))
    by_face = {
        face or "unknown": {
            "total": sum(r["expected"] == face for r in results),
            **{outcome: sum(r["expected"] == face and r["outcome"] == outcome for r in results)
               for outcome in ("correct", "wrong", "rejected")},
        } for face in (*FACES, None)
    }
    return dict(cases=results, by_face=by_face)


def main():
    parser = argparse.ArgumentParser(description="SOARM 四面朝向独立离线识别")
    parser.add_argument("--config", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, help="单帧候选面（不是三帧确认）")
    group.add_argument("--manifest", type=Path, help="有真值的独立摆放序列")
    group.add_argument("--check-face", choices=FACES, help="只核对某面参考图的结构区域，不识别朝向")
    options = parser.parse_args()
    cv2.setNumThreads(1)
    if options.check_face:
        spec = json.loads(options.config.read_text(encoding="utf-8"))["faces"][options.check_face]
        regions = OrientationMatcher._load_regions(options.config.parent, spec)
        gray, _ = normalized_gray(base.read_image(options.config.parent / spec["image"]))
        small = core.coarse_image(gray)
        evidence = [OrientationMatcher._match_region(r, gray, small) for r in regions]
        result = dict(reference_face=options.check_face,
                      reference_check=asdict(score_face(regions, evidence)),
                      note="只验证参考图自身，不代表现场朝向正确")
    else:
        matcher = OrientationMatcher(options.config)
        result = (asdict(matcher.recognize(base.read_image(options.image))) if options.image
                  else evaluate_manifest(matcher, options.manifest))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
