"""Compute release gates from labeled frames. Unmeasured footage is diagnostic only."""
import json
import math
import statistics
from collections import Counter, defaultdict
import os
from pathlib import Path

ROOT = Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
REVIEW = ROOT / "review"
BANDS = ("0–10", "10–20", "20–30")
TARGETS = {"左下连杆 L20/L21": {"L20", "L21"}, "右端五孔 R13–R17": {f"R{i}" for i in range(13, 18)}}
NEW = {"L26", "L27", "L28"}


def read(path):
    return json.loads(path.read_text())


def band(row):
    axes = [row.get(n) for n in ("yaw", "pitch")]
    if any(a is None or not math.isfinite(a) for a in axes):
        return None
    a = max(map(abs, axes))
    return next((name for name, stop in zip(BANDS, (10, 20, 30)) if a <= stop), None)


def matches(row, model):
    visible = {n: t["xy"] for n, t in row["truth"].items() if t["state"] == "visible"}
    pred = {p["id"]: (p["x"], p["y"]) for p in row[model]["points"]}
    hits = {n for n in visible.keys() & pred.keys() if math.dist(visible[n], pred[n]) <= 5}
    return set(visible), set(pred), hits


def ratio(num, den):
    return num / den if den else None


def point_summary(rows, allowed):
    tp = predicted = visible = 0
    for row in rows:
        true, output, hit = matches(row, "v7")
        tp += len(hit & allowed)
        predicted += len(output & allowed)
        visible += len(true & allowed)
    return dict(frames=len(rows), tp=tp, visible=visible, predicted=predicted,
                recall=ratio(tp, visible), precision=ratio(tp, predicted))


def timing(rows, groups):
    simultaneous = {g: {"frames": 0, "v6": 0, "v7": 0} for g in TARGETS}
    clips = defaultdict(list)
    for row in rows:
        if row["mode"] == "turn":
            clips[row["scene"]].append(row)
        if row["mode"] not in ("static", "wire"):
            continue
        visible = {n for n, t in row["truth"].items() if t["state"] == "visible"}
        for name, ids in TARGETS.items():
            if ids <= visible:
                rec = simultaneous[name]
                rec["frames"] += 1
                for model in ("v6", "v7"):
                    rec[model] += int(ids <= matches(row, model)[2])
    motion = []
    for scene, frames in clips.items():
        frames.sort(key=lambda r: r["t"])
        periods = [b["t"] - a["t"] for a, b in zip(frames, frames[1:]) if b["t"] > a["t"]]
        if not periods:
            continue
        dt = statistics.median(periods)
        for group, ids in groups.items():
            rec = dict(scene=scene, group=group, frames=0, v6=0., v7=0., time_gaps=0)
            run = {"v6": 0., "v7": 0.}
            for i, row in enumerate(frames):
                step = frames[i+1]["t"] - row["t"] if i+1 < len(frames) else dt
                if step > max(dt*3, .25):
                    # A camera or annotation gap ends this continuous observation.
                    run = {"v6": 0., "v7": 0.}
                    rec["time_gaps"] += 1
                    continue
                visible = {n for n in ids if row["truth"].get(n, {}).get("state") == "visible"}
                if len(visible) < 2:
                    run = {"v6": 0., "v7": 0.}
                    continue
                rec["frames"] += 1
                for model in run:
                    run[model] = 0. if visible & matches(row, model)[2] else run[model] + step
                    rec[model] = max(rec[model], run[model])
            if rec["frames"]:
                for model in run:rec[model] = round(rec[model], 4)
                motion.append(rec)
    return dict(static=simultaneous, motion=motion)


def main():
    replay = read(REVIEW/"replay.json")
    results = read(REVIEW/"results.json")["models"]
    schema = read(ROOT/"schema.json")
    groups = {v["name"]: set(filter(None, v["slots"])) for v in schema["classes"].values()}
    ids = set.union(*groups.values())
    role_sessions = defaultdict(set)
    for p in (ROOT/"field").glob("*/*/clip.json"):
        meta = read(p)
        role_sessions[meta["role"]].add(meta["session"])
    manifest = read(ROOT/"manifest.json")["images"]
    validation_numbers = set(read(ROOT/"selection.json")["validation_numbers"])
    train_sessions = {r["session"] for r in manifest if r["split"] in ("train","val")}
    measured_used = {role: {r["session"] for r in manifest if r["split"]==role
                            and r["session"] in role_sessions[role] and band(r) is not None
                            and (role!="val" or r["number"] in validation_numbers)} for role in ("train","val")}
    blind = []
    for row in replay:
        if (row["role"] != "blind" or row["session"] not in role_sessions["blind"] or row.get("complete") is not True
                or row["session"] in train_sessions or band(row) is None):
            continue
        known = {n for n,t in row["truth"].items() if t["state"] in ("visible","occluded","out_of_frame")}
        if known != {n for n in ids if n.startswith(row["side"])}:continue
        blind.append(row)
    angles = []
    for side in ("L","R"):
        for name in BANDS:
            rows = [r for r in blind if r["side"] == side and band(r) == name]
            scores = point_summary(rows, ids)  # Opposite-side predictions are still false positives.
            angles.append(dict(side=side,band=name,**scores,new=point_summary(rows, NEW)))
    official = timing(blind, groups)
    diagnostic = timing([r for r in replay if r["role"] in ("archive", "unmeasured")], groups)
    common = results["v7"]["scores"]["fixed"]["common"]
    l25 = results["v7"]["scores"]["fixed"]["L25"]
    regression = dict(common=common["visible"]==1017 and common["tp"]>833,
                      wrong=common["wrong_id"]<=4, occluded=common["occluded"]==228 and common["occluded_fp"]<=6,
                      out=common["out_of_frame"]==54 and common["out_of_frame_fp"]==0,
                      L25=l25["visible"]==10 and l25["tp"]>=9)
    def min_metric(score, threshold):
        return score is not None and score>=threshold
    # A partial or interrupted clip cannot certify the maximum time a plate drops out.
    blind_turn=[r for r in replay if r["role"]=="blind" and r["mode"]=="turn"]
    complete_turn = bool(blind_turn) and len([r for r in blind if r["mode"]=="turn"])==len(blind_turn)
    signs = {}
    for side in "LR":
        for axis in ("yaw","pitch"):
            vals=[r[axis] for r in blind if r["side"]==side]
            signs[side+"_"+axis]=bool(vals) and min(vals)<=-27 and max(vals)>=27
    qualified_roles=all(measured_used.values()) and bool(blind) and not any(
        role_sessions[a]&role_sessions[b] for a,b in (("train","val"),("train","blind"),("val","blind")))
    gates = dict(regression=all(regression.values()),angles=all(min_metric(r["recall"],.95) and min_metric(r["precision"],.98) for r in angles),
                 directions=all(signs.values()), independent_sessions=bool(qualified_roles),
                 static=all(min_metric(ratio(r["v7"],r["frames"]),.99) for r in official["static"].values()),
                 motion=complete_turn and {"L","R"}<={r["side"] for r in blind_turn} and bool(official["motion"]) and
                    all(r["v7"]<=.5 and r["time_gaps"]==0 for r in official["motion"]))
    note=(f'已标定且全孔复核的独立盲测共 {len(blind)} 帧。按水平角和俯仰角绝对值较大者分档。'
          '停稳组要求全部孔同帧同号命中，慢转只在同板至少两孔可见时计时。')
    result = dict(eligible=all(gates.values()),gates=gates,regression=regression,axes=signs,angles=angles,official=official,
                  diagnostic=diagnostic,role_sessions={r:sorted(role_sessions[r]) for r in ("train","val","blind","unmeasured")},
                  measured_sessions_used={k:sorted(s) for k,s in measured_used.items()},
                  replay_counts=dict(Counter(r["scene"] for r in replay)),note=note)
    if (REVIEW/"latency.json").exists():result["latency"]=read(REVIEW/"latency.json")
    (REVIEW/"acceptance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(gates,diagnostic["static"],flush=True)


if __name__=="__main__":main()
