"""Choose once on validation and the short development clip, before scoring the test set."""
import json
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "comparison/val.json").read_text())
    assert data["split"] == "val" and len(data["frames"]) == 34
    results = data["summary"]
    base = results["v5-epoch80"]
    ranking = []
    for label, rec in results.items():
        if label == "v5-epoch80":
            continue
        static, common, l25 = rec["static_dev"], rec["common51"], rec["L25"]
        eligible = (
            static["five"] == static["n"] and static["L25"] == static["n"]
            and l25["tp"] >= 12 and common["tp"] > base["common51"]["tp"]
            and common["wrong_id"] <= base["common51"]["wrong_id"]
            and common["occluded_fp"] <= base["common51"]["occluded_fp"]
        )
        score = .70 * common["f1"] + .20 * l25["f1"] + .10 * rec["outer"]["f1"]
        ranking.append((eligible, score, -common["wrong_id"], label))
    qualified, _, _, choice = max(ranking)
    if not qualified:
        raise RuntimeError("No checkpoint passed development validation")
    result = {"selected": choice, "checkpoint_sha256": results[choice]["sha256"],
              "basis": "34 validation photos and 12 development keyframes",
              "ranking": [dict(label=name, eligible=ok, score=score) for ok, score, _, name in sorted(ranking, reverse=True)]}
    decision = ROOT / "selection.json"
    if decision.exists() and json.loads(decision.read_text()) != result:
        raise RuntimeError("The selection has already been frozen")
    source = ROOT / "runs/l25/weights" / (choice + ".pt")
    if hashlib.sha256(source.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed after validation")
    tmp = ROOT / "best.part"
    shutil.copyfile(source, tmp)
    tmp.replace(ROOT / "best.pt")
    decision.write_text(json.dumps(result, indent=2) + "\n")
    print(choice, result["checkpoint_sha256"])


if __name__ == "__main__":
    main()
