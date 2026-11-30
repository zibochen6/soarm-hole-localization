"""Reconfirm a single missed anchor using its current pixels and independently tracked neighbors."""
import math
import cv2
import numpy as np
from track import follow


class BoardContinuity:
    def __init__(self, groups):
        self.groups=groups
        self.previous=None

    def confirm(self, gray, current, stamp):
        last=self.previous
        # Only directly measured centers seed the next anchor, so marks cannot persist by chaining.
        self.previous=(gray.copy(),current,stamp)
        if last is None:return current
        origin,old,previous_stamp=last
        if not 0<stamp-previous_stamp<=.8 or current["side"] not in ("L","R") or current["side"]!=old["side"]:
            return current
        observed={p["id"]:p for p in current["points"]}
        wanted={n for n,t in current["trace"].items() if n not in observed and t.get("stage")=="filter"
                and not t.get("reason") and t.get("confidence",0)>=.9 and "raw_xy" in t}
        if not wanted:return current
        tracks={p["id"]:p for p in follow(origin,gray,old["points"])}
        old_points={p["id"]:p for p in old["points"]}
        kept=[]
        for n in sorted(wanted & tracks.keys()):
            tr=tracks[n]; xy=(tr["x"],tr["y"]); q=current["trace"][n]["raw_xy"]
            if math.dist(xy,q)>6 or any(math.dist(xy,(p["x"],p["y"]))<6 for p in observed.values()):continue
            partners=[o for o in observed.keys() & tracks.keys() if self.groups[o]==self.groups[n]
                      and math.dist((observed[o]["x"],observed[o]["y"]),(tracks[o]["x"],tracks[o]["y"]))<=3]
            if len(partners)<2:continue
            before=old_points[n]
            a=cv2.getRectSubPix(origin,(15,15),(before["x"],before["y"]))
            b=cv2.getRectSubPix(gray,(15,15),xy)
            if min(a.std(),b.std())<7 or abs(float(a.mean())-float(b.mean()))>16:continue
            if cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0]<.92:continue
            kept.append(dict(id=n,x=tr["x"],y=tr["y"],method="tracked-rim"))
        if not kept:return current
        trace=dict(current["trace"])
        for p in kept:trace[p["id"]]={**trace[p["id"]],"stage":"shown","method":"tracked-rim"}
        return {**current,"points":sorted([*current["points"],*kept],key=lambda p:p["id"]),"trace":trace}
