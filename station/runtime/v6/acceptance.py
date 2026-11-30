"""Apply the agreed release criteria to the frozen Jetson results."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text())


def main():
    test = load("comparison/test.json")
    video = load("comparison/replay.json")
    selection = load("selection.json")
    manifest = load("manifest.json")
    old, new = (test["summary"][name] for name in ("v5-epoch80", "best"))
    digest = hashlib.sha256((ROOT / "best.pt").read_bytes()).hexdigest()
    if not digest == selection["checkpoint_sha256"] == new["sha256"]:
        raise ValueError("Release weights differ from the frozen validation choice")
    numbers = {row["number"] for row in manifest["images"] if row["split"] == "test"}
    if (len(test["frames"]) != 51 or len(numbers) != 51
            or {row["number"] for row in test["frames"]} != numbers):
        raise ValueError("Expected the entire fixed 51-photo test split")
    static = video["static"]
    stance = video["stance"]
    left, right = video["left"], video["right"]
    assert all(static[k]["frames"] == stance[k]["frames"] == 360 and left[k]["frames"] == 170
               and right[k]["frames"] == 113 for k in ("old", "new"))
    gates = {
        "static_five": static["new"]["all5"] >= math.ceil(.99 * static["new"]["frames"]),
        "oblique_five": stance["new"]["all5"] >= math.ceil(.99 * stance["new"]["frames"]),
        "L25": new["L25"]["visible"] == 10 and new["L25"]["tp"] >= 9,
    }
    for field in ("common49", "common51"):
        a, b = old[field], new[field]
        assert a["visible"] == b["visible"] and a["occluded"] == b["occluded"]
        gates[field] = (b["tp"] > a["tp"] and b["wrong_id"] <= a["wrong_id"]
                        and b["occluded_fp"] <= a["occluded_fp"])
    gates["video_hidden"] = (
        right["new"]["occluded_slots"] == 10
        and left["new"]["out_of_frame_slots"] + right["new"]["out_of_frame_slots"] == 56
        and right["new"]["occluded_shown"] <= right["old"]["occluded_shown"]
        and left["new"]["out_of_frame_shown"] + right["new"]["out_of_frame_shown"]
        <= left["old"]["out_of_frame_shown"] + right["old"]["out_of_frame_shown"])
    outcomes = []
    losses = []
    for frame in test["frames"]:
        truth = frame["truth"]
        before, after = (frame["predictions"][v]["points"] for v in ("v5-epoch80", "best"))
        def hits(points):
            return {p["id"] for p in points if truth.get(p["id"], {}).get("state") == "visible"
                    and math.dist((p["x"], p["y"]), truth[p["id"]]["xy"]) <= 5}
        if truth.get("L25", {}).get("state") == "visible":
            p = next((p for p in after if p["id"] == "L25"), None)
            err = math.dist((p["x"], p["y"]), truth["L25"]["xy"]) if p else None
            outcomes.append(dict(number=frame["number"], error_px=err, hit=err is not None and err <= 5))
        delta = sorted(hits(before) - hits(after) - {"L25"})
        if delta:
            losses.append(dict(number=frame["number"], lost=delta))
    assert sum(x["hit"] for x in outcomes) == new["L25"]["tp"]
    decision = dict(eligible=all(gates.values()), gates=gates, model_sha256=digest,
                    selected=selection["selected"], l25_visible=outcomes, lost_common=losses)
    (ROOT / "comparison/acceptance.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n")
    def frac(m):
        return f"{m['tp']}/{m['visible']}（{m['recall']:.1%}）"
    def frac_video(key, prefix):
        return f"{static[prefix][key]}/{static[prefix]['frames']}"
    lines = [
        "# SOARM 实时孔位对比 · 2026-11-24", "",
        "候选通过上线验收。" if decision["eligible"] else "候选未通过上线验收，18773 保留当前版。",
        "", "| 同帧比较 | v5 第 80 轮 | L25 补训候选 |", "|---|---:|---:|",
    ]
    def row(label, a, b):
        lines.append(f"| {label} | {a} | {b} |")
    row("静止五孔同时命中", frac_video("all5", "old"), frac_video("all5", "new"))
    row("静止时 L25 命中", frac_video("L25", "old"), frac_video("L25", "new"))
    row("斜视摆位五孔同时命中", *(f"{stance[k]['all5']}/{stance[k]['frames']}" for k in ("old", "new")))
    row("斜视摆位 L25 命中", *(f"{stance[k]['L25']}/{stance[k]['frames']}" for k in ("old", "new")))
    row("静止五孔未同时命中的最长连续帧数", static["old"]["longest_gap"], static["new"]["longest_gap"])
    for key, label in (("common49", "历版共有 49 孔"), ("common51", "v5 与候选共有 51 孔"),
                       ("outer", "右端 L14–L17"), ("L24", "腕部 L24"), ("L25", "左连杆 L25（暂编）")):
        row(label+"命中", frac(old[key]), frac(new[key]))
    for label, field, fmt in (("精确率", "precision", ".1%"), ("F1", "f1", ".1%"),
                              ("漏检", "fn", "d"), ("错号", "wrong_id", "d"),
                              ("同号孔心误差中位数（像素）", "median_px", ".2f"),
                              ("同号孔心误差 P90（像素）", "p90_px", ".2f")):
        row("共有 51 孔 · "+label, format(old["common51"][field], fmt), format(new["common51"][field], fmt))
    for key, label in (("common51", "共有 51 孔"), ("L25", "L25")):
        for metric, total, name in (("occluded_fp", "occluded", "遮挡误报"), ("out_of_frame_fp", "out_of_frame", "出画误报")):
            row(label+" · "+name, *(f"{v[key][metric]}/{v[key][total]}" for v in (old, new)))
    row("L25 所有误报（含定位超差）", old["L25"]["fp"], new["L25"]["fp"])
    row("录像手遮挡仍显示", *(f"{right[k]['occluded_shown']}/10" for k in ("old", "new")))
    row("录像出画仍显示", *(f"{left[k]['out_of_frame_shown'] + right[k]['out_of_frame_shown']}/56" for k in ("old", "new")))
    lines += ["", "## 样本与判定", "",
        "两版均在 Jetson 上运行完整实时定位流程。统一使用 450×800 画面，孔号相同且孔心误差 ≤5 像素记为命中。误差中位数与 P90 包含所有输出同号且有可见真值的点。错号指误报落在另一个尚未命中的可见孔心 5 像素内。遮挡与出画分别计数。",
        "", "前一轮排查记录的旧版右端四孔为 76/104。本次在 Jetson 上重跑旧版得到 78/104，表内两列均取自本轮的同机回放。",
        "", "训练 202 张、验证 34 张、留出 51 张。L25 在三个分组分别可见 72、14、10 次。46 张间隔图和 67 张待确认图未用于训练或评分。全部训练、验证、测试原图和标签均通过哈希核对。L25 的 10 张可见留出图均来自第 36–45 张这一段连续拍摄。",
        "", f"Jetson 从已上线的 v5 第 80 轮继续微调 50 轮。选用 `{selection['selected']}.pt`，按 34 张验证照和另一段录像的 12 张关键帧选定后才评测留出集。权重 SHA-256 为 `{digest}`。",
        "", "实拍回放包括两种静止摆位各 360 帧、170 帧左面转动及 113 帧右面转动。两版读相同图像和时间戳，每隔至少 0.45 秒识别一次，中间帧使用线上双向光流。五孔为 L14、L15、L16、L17、L24，每种静止摆位同时命中的门槛为 99%。六个孔心均在原图上独立标定。转动录像只对已标定的遮挡与出画区间统计误报。结论适用于本工件、机位与这些已标定片段。",
        "", "首次上线后另一个摆位的 180 张实帧里，五孔仅在 125 帧同时显示。该摆位下 L14 孔口斜视变窄，线缆遮住下缘。随后仅使用另一段现场调试录像修正孔缘核对，训练权重保持冻结。新增的 360 帧斜视验收录像与调试录像帧号无交集。原 51 张已留出的照片在规则修改后再次做回归。",
        "", "## L25 可见的十张留出图", "",
        "| 照片号 | 孔心误差（像素） | 结果 |", "|---:|---:|---|"]
    for case in outcomes:
        err = case["error_px"]
        row(case["number"], f"{err:.2f}" if err is not None else "未输出", "命中" if case["hit"] else "漏检或偏移")
    lines.extend(["", "## 旧版命中而新版丢失的共有孔", ""])
    for entry in losses:
        lines.append(f"- 第 {entry['number']} 张，{'、'.join(entry['lost'])}。")
    if not losses:
        lines.append("本次留出图中未出现。")
    deployed = ROOT / "comparison/deployment.json"
    if deployed.exists():
        release = json.loads(deployed.read_text())
        assert release["weight_sha256"] == digest
        live = load("comparison/live.json")
        assert release["release"] == live["version"]
        rows = live["frames"]
        lines += ["", "## 实时页上线复测", "",
                  f"18773 已运行 `{live['version']}`，容器内的权重与冻结候选哈希一致。上线后取得 {len(rows)} 个不同的新帧，帧号 {rows[0]['seq']}–{rows[-1]['seq']}，包含 {live['distinct_keyframes']} 个独立识别关键帧。"]
        for view, m in live["calibrated"].items():
            name = "斜视摆位" if view == "stance" else "原摆位"
            lines.append(f"在可与原图六个孔位逐一匹配的{name}新帧中，五孔同时命中 {m['five']}/{m['frames']}，L25 命中 {m['L25']}/{m['frames']}。")
        lines += ["", "旧版 v5 第 80 轮保存在 Jetson 的 `releases/v5-epoch80`。"]
    text = "\n".join(lines) + "\n"
    (ROOT / "comparison.md").write_text(text)
    review = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "review")
    (review / "comparison.md").write_text(text)
    print(json.dumps({k: decision[k] for k in ("eligible", "gates", "selected")}))


if __name__ == "__main__":
    main()
