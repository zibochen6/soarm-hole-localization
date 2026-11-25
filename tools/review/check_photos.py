"""Inspect every numbered component and produce source-image assets for the review page."""
import json
from pathlib import Path

import cv2
import numpy as np

from audit_new import PHOTO, ROOT, SOURCE


def main():
    raw=json.loads((SOURCE/"frames.json").read_text()); output=ROOT/"review"/"photos"; output.mkdir(exist_ok=True)
    for start in range(0,len(raw),16):
        sheet=np.zeros((16*81,1170,3),np.uint8)
        for i,f in enumerate(raw[start:start+16]):
            img=cv2.imread(str(PHOTO/f["file"])); row=sheet[i*81:(i+1)*81]; n=f["number"]
            small=cv2.resize(img,(450,800),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(output/f"{n:03d}.jpg"),small,[cv2.IMWRITE_JPEG_QUALITY,91])
            row[:80,24:69]=cv2.resize(small,(45,80),interpolation=cv2.INTER_AREA)
            cv2.putText(row,str(n),(0,45),0,.37,(235,235,235),1,cv2.LINE_AA)
            for g in f["groups"]:
                a,b,A,B=map(round,g["bbox"]);a=max(0,a-35);b=max(0,b-35);A=min(img.shape[1],A+35);B=min(img.shape[0],B+35)
                cut=img[b:B,a:A];s=min(119/cut.shape[1],79/cut.shape[0]); cut=cv2.resize(cut,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
                for p in g["points"]:
                    if p.get("xy"):
                        xy=np.rint((np.array(p["xy"])-[a,b])*s).astype(int)
                        cv2.circle(cut,xy,3,(190,235,0),1,cv2.LINE_AA)
                x=78+120*(g["class_id"]%9);row[:cut.shape[0],x:x+cut.shape[1]]=cut
        cv2.imwrite(str(ROOT/"audit"/f"groups-{start+1:03d}.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])


if __name__=="__main__": main()
