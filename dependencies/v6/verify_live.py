"""Check the running Jetson release through the same frame API that feeds the page."""
import argparse
import json
import math
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def calibrated_views(review):
    import cv2
    records = json.loads((review / "frames.js").read_text().removeprefix("window.SOARM_REPLAY=").removesuffix(";\n"))
    views = []
    for scene in records:
        if scene["id"] in ("static", "stance"):
            row = scene["frames"][0]
            reference = cv2.imread(str(review / row["img"]), cv2.IMREAD_GRAYSCALE)
            if reference is None:
                raise OSError(row["img"])
            views.append((scene["id"], reference, row["truth"]))
    return views


def match_view(jpeg, views):
    import cv2
    import numpy as np
    color = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(cv2.resize(color, (450, 800), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    for name, original, truth in views:
        adjusted = {}
        for hole, (x, y) in truth.items():
            u, v = round(x), round(y)
            tile = original[v-7:v+8, u-7:u+8]
            area = gray[v-12:v+13, u-12:u+13]
            _, peak, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, tile, cv2.TM_CCOEFF_NORMED))
            if peak < .90 or dx in (0, 10) or dy in (0, 10):
                break
            adjusted[hole] = [x + dx - 5, y + dy - 5]
        if len(adjusted) == len(truth):
            return name, adjusted
    return None, {}


def observe(port, version, count, output, review=None):
    records = []
    views = calibrated_views(review) if review else []
    calibrated = {}
    previous = -1
    last_seq = -1
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + max(60, count / 4)
    while len(records) < count and time.monotonic() < deadline:
        try:
            with urlopen(f"{url}/frame?after={previous}", timeout=3.5) as response:
                meta = json.loads(response.headers["X-Holes"])
                current = response.headers["X-SOARM-Hole-Model"]
                previous = int(response.headers["X-Hole-Frame"])
                jpeg = response.read()
        except (URLError, OSError, HTTPException):
            time.sleep(.2)
            continue
        if current != version or jpeg[:2] != b"\xff\xd8" or jpeg[-2:] != b"\xff\xd9":
            raise ValueError("Unexpected release or invalid JPEG")
        points = meta["points"]
        seq = int(meta["seq"])
        if seq == last_seq or meta["keyframe"] is None:
            continue
        if seq < last_seq or len(points) != len({p["id"] for p in points}):
            raise ValueError("Invalid source frame sequence or duplicate hole")
        if any(not (math.isfinite(p["x"]) and 0 <= p["x"] < meta["width"] and
                    math.isfinite(p["y"]) and 0 <= p["y"] < meta["height"]) for p in points):
            raise ValueError("Invalid coordinates")
        if views:
            name, truth = match_view(jpeg, views)
            if truth:
                hits = {p["id"] for p in points if p["id"] in truth
                        and math.dist((p["x"], p["y"]), truth[p["id"]]) <= 5}
                metrics = calibrated.setdefault(name, {"frames": 0, "five": 0, "L25": 0})
                metrics["frames"] += 1
                metrics["five"] += (truth.keys() - {"L25"}) <= hits
                metrics["L25"] += "L25" in hits
        last_seq = seq
        records.append(meta)
    if len(records) != count:
        raise TimeoutError(f"Received {len(records)} of {count} analyzed fresh frames")
    observation = {"version": version, "port": port, "frames": records,
                   "distinct_keyframes": len({x["keyframe"] for x in records}),
                   "calibrated": calibrated}
    output.write_text(json.dumps(observation, ensure_ascii=False) + "\n")
    print(f"{version}, port {port}, {count} fresh frames {records[0]['seq']}–{last_seq},"
          f" {observation['distinct_keyframes']} keyframes; latest holes: "
          + ", ".join(p["id"] for p in records[-1]["points"]))
    if views:
        print("Matched live frames at manually annotated positions:", calibrated)
        if any(m["frames"] >= 20 and m["five"] < math.ceil(.99*m["frames"]) for m in calibrated.values()):
            raise ValueError("Static visible holes fell below 99% on fresh camera frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("version")
    parser.add_argument("count", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-review", type=Path)
    args = parser.parse_args()
    observe(args.port, args.version, args.count, args.output, args.check_review)
