"""Check live pipeline on the two annotated bent images and a featureless frame."""
import json
import cv2
import numpy as np
from live_predict import HolePilot
from locator import ROOT


def score(side,found,labels):
    errors={p["id"]:round(float(np.linalg.norm(np.asarray(labels[p["id"]])-[p["x"],p["y"]])),2)
            for p in found if p["id"] in labels}
    return {"side":side,"annotated":len(labels),"predicted":len(found),
            "hits_within_5px":sum(err<=5 for err in errors.values()),
            "errors_on_annotated_ids":errors,
            "predicted_without_reference":[p["id"] for p in found if p["id"] not in labels]}


def run():
    report={}
    pilot=HolePilot()
    for f in json.loads((ROOT/"annotations.json").read_text())["images"]:
        if f["pose"]!="bent":
            continue
        raw=cv2.imread(str(ROOT/"images"/f["file"]))
        small=cv2.resize(raw,(450,800),interpolation=cv2.INTER_AREA)
        side,found=pilot.infer(small)
        labels={p["id"]:np.array(p["xy"])*450/f["width"] for g in f["groups"] for p in g["points"] if p["xy"]}
        report[f["file"]]=score(side,found,labels)
    clips=ROOT/"evaluation"
    for name,labels in json.loads((clips/"clip-points.json").read_text()).items():
        image=cv2.imread(str(clips/name))
        side,found=pilot.infer(cv2.resize(image,(450,800),interpolation=cv2.INTER_AREA))
        report[name]=score(side,found,labels)
    side,points=pilot.infer(np.zeros((800,450,3),np.uint8))
    report["black_frame"]={"side":side,"predicted":len(points)}
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    run()
