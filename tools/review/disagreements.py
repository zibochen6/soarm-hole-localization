"""Find old visible points with large offsets and unlabelled model proposals for visual review."""
import csv
import json

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_new import PHOTO, ROOT, SOURCE, dark_center


def main():
    frames=json.loads((SOURCE/"frames.json").read_text())
    old={(int(r["frame"]),r["hole"]):r for r in csv.DictReader((SOURCE/"hole-review.csv").open(encoding="utf-8-sig"))}
    v6=ROOT.parent/"soarm-hole-v6"; slots=json.loads((v6/"schema.json").read_text())["classes"]
    model=YOLO(v6/"best.pt",task="pose");torch.set_num_threads(3);cv2.setNumThreads(2)
    flags=[]; panels=[]
    for f in frames:
        n=f["number"]; native=cv2.imread(str(PHOTO/f["file"])); gray=cv2.cvtColor(native,cv2.COLOR_BGR2GRAY)
        im=cv2.resize(native,(450,800),interpolation=cv2.INTER_AREA)
        pred=model.predict(im,device="cpu",imgsz=640,conf=.25,verbose=False,save=False)[0]; seen=set()
        if pred.keypoints is None: continue
        for box,keypoints in zip(pred.boxes.data.numpy(),pred.keypoints.data.numpy()):
            cls=int(box[5]);group=slots[str(cls)]
            if cls in seen or group["name"][0]!=f["side"]:continue
            seen.add(cls)
            for name,(x,y,c) in zip(group["slots"],keypoints):
                if not name or c<.64:continue
                row=old[n,name];xy=np.array([x,y])*3.2
                truth=np.array([float(row['x']),float(row['y'])]) if row["state"]=="visible" else None
                if truth is not None and np.linalg.norm(truth-xy)<12:continue
                snapped=dark_center(gray,xy,14)
                if not snapped or snapped["strength"]<12:continue
                pos=np.array(snapped["xy"])
                if truth is not None and np.linalg.norm(truth-pos)<11:continue
                x0,y0=np.floor(np.maximum(pos-52,[0,0])).astype(int)
                patch=native[y0:y0+104,x0:x0+104]
                if patch.size==0: continue
                zoom=np.zeros((104,104,3),np.uint8);zoom[:patch.shape[0],:patch.shape[1]]=patch
                p=np.rint(pos-[x0,y0]).astype(int);cv2.circle(zoom,p,10,(85,255,170),1,cv2.LINE_AA)
                if truth is not None: cv2.circle(zoom,np.rint(truth-[x0,y0]).astype(int),9,(25,80,250),1,cv2.LINE_AA)
                k=len(flags);state=row["state"]
                flags.append(dict(index=k,number=n,hole=name,state=state,xy=pos.tolist(),old=truth.tolist() if truth is not None else None,conf=round(float(c),3)))
                tile=np.zeros((122,105,3),np.uint8);tile[:104,:104]=zoom
                cv2.putText(tile,f"{k} {n}/{name}",(1,117),0,.35,(255,255,255),1,cv2.LINE_AA);panels.append(tile)
    for start in range(0,len(panels),60):
        sheet=np.zeros((6*122,10*105,3),np.uint8)
        for k,cell in enumerate(panels[start:start+60]):
            y,x=divmod(k,10);sheet[y*122:(y+1)*122,x*105:(x+1)*105]=cell
        cv2.imwrite(str(ROOT/"audit"/f"flags-{start:04d}.jpg"),sheet)
    (ROOT/"audit/disputes.json").write_text(json.dumps(flags));print(len(flags))


if __name__=="__main__": main()
