"""Apply the frozen visibility guard on each original anchor and re-run optical flow from it."""
import shutil
import cv2
from evaluate_guard import SELECTED, GROUP, REVIEW, PARENT, stamp
from evaluate_v7 import ROOT, SIZE, load, dump
from replay_v7 import clips, tracked
from guard import evidence, filtered
from continuity import BoardContinuity


def main():
    params=load(SELECTED)
    assert params["hashes"]==stamp()
    previous=PARENT/"replay.json"
    if not previous.exists():shutil.copyfile(REVIEW/"replay.json",previous)
    rows=load(previous);scenes={}
    for row in rows:scenes.setdefault(row["scene"],[]).append(row)
    for scene,_,frames,_ in clips():
        anchor=None
        continuity=BoardContinuity(GROUP)
        for row,(seq,t,img) in zip(scenes[scene],frames,strict=True):
            assert row["seq"]==seq and abs(row["t"]-t)<.0001
            gray=cv2.cvtColor(cv2.resize(img,SIZE,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            if row["keyframe"]:
                anchor=filtered(row["v7"],evidence(img,row["v7"],GROUP),params["choice"])
                anchor=continuity.confirm(gray,anchor,t)
                origin,start=gray,t;row["v7"]=anchor
            else:
                assert anchor is not None
                row["v7"]=tracked(anchor,origin,gray,slow=t-start>=1.1)
        print("guarded",scene,len(scenes[scene]),flush=True)
    dump(REVIEW/"replay.json",rows)

if __name__=="__main__":
    cv2.setNumThreads(2);main()
