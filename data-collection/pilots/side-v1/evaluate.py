"""Compare both rounds on the two validation poses, then test the selected weights once."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from predictor import Pilot, draw

def evaluate(run, split):
    model = Pilot(run)
    root = Path(run)
    results = []
    out = Path("evaluation") / run / split
    out.mkdir(parents=True, exist_ok=True)
    for item in csv.DictReader((root / "faces.csv").open()):
        if item["split"] != split:
            continue
        name = item["image"]
        image = cv2.imread(str(root / "images" / split / name))
        h,w = image.shape[:2]
        gt = np.loadtxt(root / "labels" / split / (Path(name).stem+".txt"))
        cx,cy,bw,bh = gt[1:5] * [w,h,w,h]
        truth = gt[5:].reshape(8,3) * [w,h,1]
        box, pts, face, score = model.infer(image)
        known = truth[:,2] == 2
        seen = pts[:,2] >= .5
        dist = np.linalg.norm(pts[:,:2]-truth[:,:2],axis=1)
        correct = known & seen & (dist <= .05*np.hypot(bw,bh))
        row = dict(image=name,true_face=item["face"],face=face,correct=int(correct.sum()),
                   labeled=int(known.sum()),predicted=int(seen.sum()),extra=int((seen & ~known).sum()),
                   box_found=box is not None,
                   hits=np.flatnonzero(correct).tolist(),misses=np.flatnonzero(known & ~correct).tolist())
        results.append(row)
        reference = draw(image,[cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],truth,(120,230,90))
        prediction = draw(image,box,pts)
        for frame,text in ((reference,"LABEL "+item["face"]),(prediction,"PRED "+face)):
            cv2.putText(frame,text,(8,h-16),cv2.FONT_HERSHEY_SIMPLEX,.8,(15,15,15),4)
            cv2.putText(frame,text,(8,h-16),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),1)
        cv2.imwrite(str(out / name),np.hstack((reference,prediction)))
    return results

if __name__=="__main__":
    rounds=["round1","round2"]
    val={r:evaluate(r,"val") for r in rounds}
    # Prioritize visible keypoint hits, then fewer extra points and correct sides.
    def quality(r):
        rows=val[r]
        return (sum(i["correct"] for i in rows),-sum(i["extra"] for i in rows),
                sum(i["face"]==i["true_face"] for i in rows),r)
    selected=max(rounds,key=quality)
    report=dict(validation=val,selected=selected,test=evaluate(selected,"test"))
    model=Pilot(selected)
    historical=[]
    for row in csv.DictReader(Path("challenge/sources.csv").open()):
        image=cv2.imread("challenge/"+row["image"])
        box,points,face,score=model.infer(image)
        historical.append(dict(image=row["image"],truth=row["face"],prediction=face,
                               seen=int((points[:,2]>=.5).sum()),box_found=box is not None))
    report["historical_faces"]=historical
    Path("evaluation/results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
