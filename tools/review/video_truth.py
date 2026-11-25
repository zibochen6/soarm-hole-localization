"""Independent image measurements on named historical intervals; keep unlabeled frames unscored."""
import json
from pathlib import Path

import cv2
import numpy as np
from audit_new import ROOT

V6=ROOT.parent/"soarm-hole-v6/recordings"
KEYS={
 "R":[(26,18,44,["R13","R14","R15","R16","R17"],[[14.7,407],[35.3,398.5],[23,430.5],[44.3,422.3],[28.3,414.7]]),
      (82,79,89,["R13","R14","R15","R16","R17"],[[38,405],[59.5,397],[46.3,428],[67.2,420],[50.7,413]]),
      (100,90,112,["R13","R14","R15","R16","R17"],[[45.7,407],[64.3,398.5],[53,428.5],[73.5,421],[57,414]])],
 "L":[(146,142,169,["L14","L15","L16","L17"],[[416,375.3],[436,381],[410,399],[429.3,402.7]])]}
def main():
    result={}
    for side,keys in KEYS.items():
        cap=cv2.VideoCapture(str(next(V6.glob(side+"-*.mkv"))));images=[]
        while True:
            ok,img=cap.read()
            if not ok:break
            images.append(cv2.resize(img,(450,800),interpolation=cv2.INTER_AREA))
        grays=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images];rows={}
        for key,begin,end,names,coords in keys:
            for sign,stop in ((-1,begin),(1,end)):
                points=np.float32(coords).reshape(-1,1,2);alive=np.ones(len(names),bool);previous=key
                for i in range(key,stop+sign,sign):
                    if i!=key:
                        kw=dict(winSize=(17,17),maxLevel=3)
                        nxt,f,_=cv2.calcOpticalFlowPyrLK(grays[previous],grays[i],points,None,**kw)
                        rev,b,_=cv2.calcOpticalFlowPyrLK(grays[i],grays[previous],nxt,None,**kw)
                        alive&=f.ravel().astype(bool)&b.ravel().astype(bool)&(np.linalg.norm(rev-points,axis=2).ravel()<1.2)
                        points=nxt
                    measures={}
                    for j,(name,p) in enumerate(zip(names,points[:,0])):
                        if not alive[j] or not (3<p[0]<447 and 3<p[1]<797):continue
                        origin=cv2.getRectSubPix(grays[key],(9,9),tuple(map(float,coords[j])))
                        tile=cv2.getRectSubPix(grays[i],(9,9),tuple(map(float,p)))
                        if origin.std()>5 and tile.std()>5 and cv2.matchTemplate(tile,origin,cv2.TM_CCOEFF_NORMED)[0,0]>.70:
                            measures[name]=[round(float(x),2) for x in p]
                    rows[i]=measures;previous=i
        result[side]=rows;tiles=[]
        for i,pts in sorted(rows.items()):
            xy=np.array(list(pts.values()))
            if not len(xy):continue
            center=np.rint(xy.mean(0)).astype(int);lo=np.maximum(0,center-[40,36]);hi=np.minimum([450,800],lo+[80,72])
            tile=np.zeros((91,80,3),np.uint8);v=images[i][lo[1]:hi[1],lo[0]:hi[0]];tile[:v.shape[0],:v.shape[1]]=v
            for p in xy:cv2.circle(tile,np.rint(p-lo).astype(int),3,(50,255,130),1)
            cv2.putText(tile,str(i),(1,86),0,.37,(250,250,250),1);tiles.append(tile)
        while len(tiles)%9:tiles.append(np.zeros_like(tiles[-1]))
        cv2.imwrite(str(ROOT/f"audit/motion-truth-{side}.jpg"),np.vstack([np.hstack(tiles[i:i+9]) for i in range(0,len(tiles),9)]))
    (ROOT/"audit/motion-truth.json").write_text(json.dumps(result)+"\n")
if __name__=="__main__":main()
