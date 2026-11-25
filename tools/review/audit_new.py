"""Build native-pixel crops for reviewing new jaw centers across every source photo."""
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
PHOTO = ROOT.parent / "soarm-hole-v1/images"
SOURCE = ROOT.parent / "soarm-hole-v5"
NEW = ("L26", "L27", "L28")
COLORS = ((10,225,250),(244,220,40),(225,90,255))


def dark_center(gray, guess, reach):
    x,y=np.rint(guess).astype(int); r=reach+13; h,w=gray.shape
    a,b=max(0,x-r),max(0,y-r)
    cut=gray[b:min(y+r+1,h),a:min(x+r+1,w)]
    if min(cut.shape)<13 or not (0<=x<w and 0<=y<h):
        return None
    blur=cv2.GaussianBlur(cut,(0,0),1.3)
    diff=cv2.subtract(cv2.GaussianBlur(blur,(0,0),8),blur)
    mask=(diff>=max(5,np.percentile(diff,87)*.42)).astype(np.uint8)
    _,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    ranks=[]
    for j,((u,v,W,H,area),center) in enumerate(zip(stats[1:],centers[1:]),1):
        pt=center+[a,b]; distance=np.linalg.norm(pt-guess)
        if distance>reach or min(W,H)<2 or max(W,H)>37 or min(W,H)>27 or not 7<=area<=620:
            continue
        if min(u,v)==0 or u+W==cut.shape[1] or v+H==cut.shape[0]:
            continue
        strength=float(diff[labels==j].mean())
        ranks.append((strength**.7/(1+(distance/(reach*.53))**2),pt,strength))
    if not ranks: return None
    score,pt,strength=max(ranks,key=lambda item:item[0])
    return dict(xy=np.round(pt,1).tolist(),score=round(score,2),strength=round(strength,1))


def predict_frame(gray, pts):
    estimates={}
    wrist=[pts[n] for n in ("L03","L04","L05","L06") if n in pts]
    if len(wrist)==4:
        c=np.mean(wrist,axis=0)
        estimates["L26"]=c
    if "L01" in pts and "L02" in pts:
        a=np.array(pts["L01"]); d=np.array(pts["L02"])-a; normal=np.array([d[1],-d[0]])
        estimates.update(L27=a+.44*d+.23*normal,L28=a+.41*d+.73*normal)
    elif len(wrist)==4:
        u=np.array(wrist[1])-wrist[0]; v=np.array(wrist[2])-wrist[0]
        estimates.update(L27=c-2.2*u-.6*v,L28=c-1.45*u-.49*v)
    result={}
    for name,xy in estimates.items():
        result[name]=dict(guess=np.round(xy,1).tolist(),candidate=dark_center(gray,xy,22 if name=="L26" else 40))
    return result


def main():
    frames=json.loads((SOURCE/"frames.json").read_text())
    rows={}; sheets={}
    for f in frames:
        if f["side"]!="L":continue
        n=f["number"]; img=cv2.imread(str(PHOTO/f["file"])); gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        pts={p["id"]:p["xy"] for g in f["groups"] for p in g["points"] if p.get("xy")}
        found=predict_frame(gray,pts)
        hull=[xy for k,xy in pts.items() if k in ("L01","L02","L03","L04","L05","L06")]
        if not hull:
            thumb=cv2.resize(img,(98,174)); x0=y0=0; scale=0
        else:
            hull=np.array(hull+[v["guess"] for v in found.values()]); lo=hull.min(axis=0)-[64,75]; hi=hull.max(axis=0)+[54,68]
            x0,y0=np.maximum(lo,0).astype(int); X,Y=np.minimum(hi,[img.shape[1],img.shape[0]]).astype(int)
            crop=img[y0:Y,x0:X];scale=min(226/crop.shape[1],172/crop.shape[0])
            thumb=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        row=dict(number=n,origin=[int(x0),int(y0)],scale=scale,found=found)
        rows[n]=row
        cell=np.zeros((200,230,3),np.uint8);cell[:thumb.shape[0],:thumb.shape[1]]=thumb
        for name,color in zip(NEW,COLORS):
            if name not in found: continue
            val=found[name];xy=val["candidate"]["xy"] if val["candidate"] else val["guess"]
            px,py=np.rint((np.array(xy)-[x0,y0])*scale).astype(int)
            cv2.circle(cell,(px,py),6,color,1,cv2.LINE_AA)
        cv2.putText(cell,str(n),(4,193),0,.56,(240,240,240),1,cv2.LINE_AA)
        i=n-1;page=i//20;sheet=sheets.setdefault(page,np.zeros((800,1150,3),np.uint8)); row,col=divmod(i%20,5)
        sheet[row*200:(row+1)*200,col*230:(col+1)*230]=cell
    for i,sheet in sheets.items():cv2.imwrite(str(ROOT/"audit"/f"jaw-{i:02d}-sheet.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,93])
    (ROOT/"audit/proposals.json").write_text(json.dumps(rows,ensure_ascii=False))


if __name__=="__main__": main()
