"""Track hand-read centers across a fixed pose only if the native local patch still matches."""
import json
from pathlib import Path
import cv2
import numpy as np
from prepare import read,save,ROOT
from audit_new import dark_center

def main():
    marks=read(ROOT/"audit/postfreeze-centers.json");clip=ROOT/"field"/marks["session"]/marks["clip"];meta=read(clip/"clip.json")
    assert meta["role"]=="unmeasured" and meta["frames"][0]["seq"]==marks["seq"]
    groups={s:g["name"] for g in read(ROOT/"schema.json")["classes"].values() for s in g["slots"] if s}
    origin=cv2.imread(str(clip/meta["frames"][0]["file"]),cv2.IMREAD_GRAYSCALE)
    centers={}
    for i,xy in enumerate(marks["points"],1):
        n=f'R{i:02d}';q=np.array(xy)*3.2
        trial=dark_center(origin,q,6)
        if trial:q=trial["xy"]
        centers[n]=np.array(q)/3.2
    ref=cv2.resize(origin,(450,800),interpolation=cv2.INTER_AREA)
    labels={};qc=[]
    for row in meta["frames"]:
        gray=cv2.resize(cv2.imread(str(clip/row["file"]),0),(450,800),interpolation=cv2.INTER_AREA);truth={}
        for n,xy in centers.items():
            x,y=np.rint(xy).astype(int)
            patch=ref[y-7:y+8,x-7:x+8];tile=gray[y-12:y+13,x-12:x+13]
            _,quality,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(tile,patch,cv2.TM_CCOEFF_NORMED))
            if quality>=.83 and 0<dx<10 and 0<dy<10:
                pt=xy+np.array([dx-5,dy-5]);truth[n]=dict(state="visible",group=groups[n],xy=np.round(pt,3).tolist())
        labels[row["seq"]]=dict(complete=len(truth)==27,truth=truth)
        if row is meta["frames"][0] or row is meta["frames"][-1]:
            im=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            for n,t in truth.items():
                p=tuple(np.rint(t["xy"]).astype(int));cv2.circle(im,p,4,(50,243,109),1,cv2.LINE_AA)
                cv2.putText(im,n,(p[0]+3,p[1]-4),0,.29,(5,246,251),1,cv2.LINE_AA)
            qc.append(im)
    assert len(qc)==2
    cv2.imwrite(str(ROOT/"audit/postfreeze-checked.jpg"),np.hstack(qc))
    save(clip/"truth.json",labels);print("32-frame clip",len(labels),"hole labels",sum(len(r["truth"]) for r in labels.values()))
if __name__=="__main__":main()
