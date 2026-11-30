"""Return visible photo-v4 hole IDs in the coordinate system of one camera frame."""
from collections import defaultdict
import json

import cv2
import numpy as np
from ultralytics import YOLO
from locator import ROOT, References
from left_plates import complete_link, wrist_points


class HolePilot:
    def __init__(self):
        self.pose = YOLO(ROOT / "runs/groups/weights/best.pt")
        self.slots = json.loads((ROOT / "schema.json").read_text())["classes"]
        self.references = References()

    def infer(self, frame):
        result = self.pose.predict(frame, device=0, imgsz=640, conf=.22, max_det=40,
                                   verbose=False)[0]
        ref_groups = self.references.infer(frame)
        groups = defaultdict(dict)
        for cid, (_, found) in ref_groups.items():
            for name, (xy, _) in found.items():
                groups[cid][name] = (xy, "reference")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        seen = set()
        if result.keypoints is not None:
            for box, points in zip(result.boxes.data.cpu().numpy(), result.keypoints.data.cpu().numpy()):
                cid = int(box[5])
                if cid in seen:
                    continue
                seen.add(cid)
                predicted = {}
                for name, (x,y,confidence) in zip(self.slots[str(cid)]["slots"], points):
                    if name is not None and confidence >= .55 and box[0]<=x<=box[2] and box[1]<=y<=box[3]:
                        center = center_near(gray, x, y)
                        if center is not None:
                            predicted[name] = center
                existing = groups[cid]
                shared = existing.keys() & predicted.keys()
                errors = [np.linalg.norm(existing[n][0]-predicted[n]) for n in shared]
                # Don't transfer the remaining slots across two conflicting identifications.
                if existing and (not errors or max(errors)>8):
                    continue
                for name, xy in predicted.items():
                    existing[name] = (existing[name][0], "both") if name in existing else (xy, "model")
        # Symmetric multi-hole plates need a neighbor or agreement from both sources.
        # A lone screw-like feature is insufficient to assign a slot on such a plate.
        for cid,g in groups.items():
            slots=self.slots[str(cid)]["slots"]
            if sum(s is not None for s in slots)>=3 and len(g)==1:
                if next(iter(g.values()))[1] != "both":
                    g.clear()
        totals = {side:sum(len(g) for cid,g in groups.items() if (cid<9)==(side=="L")) for side in "LR"}
        side = max(totals,key=totals.get)
        if totals[side] < 2 or totals["L"] == totals["R"] or min(totals.values()) >= max(2,totals[side]*.65):
            return "U",[]
        if side=="L":
            existing={name:entry for cid,g in groups.items() if cid<9 for name,entry in g.items()}
            for name,xy in wrist_points(gray,existing).items():
                groups[3][name]=(xy,"plate")
            for name,xy in complete_link(gray,groups[5]).items():
                groups[5][name]=(xy,"plate")
        points=[]
        for cid,g in groups.items():
            if (side=="L") != (cid<9):
                continue
            for name,(xy,method) in g.items():
                points.append(dict(id=name,x=round(float(xy[0]),1),y=round(float(xy[1]),1),method=method))
        # Suppress colliding IDs instead of showing two names on one hole.
        collisions=set()
        for i,a in enumerate(points):
            for b in points[i+1:]:
                if (a['x']-b['x'])**2+(a['y']-b['y'])**2 < 36:
                    collisions.update((a['id'],b['id']))
        points=[p for p in points if p['id'] not in collisions]
        return side if points else "U", sorted(points,key=lambda p:p['id'])


def center_near(gray,x,y):
    """Verify a compact dark center against its surrounding material."""
    r = 8
    u,v = round(float(x)),round(float(y))
    h,w = gray.shape
    if not (r<=u<w-r and r<=v<h-r):
        return None
    patch = gray[v-r:v+r+1,u-r:u+r+1]
    rim = np.concatenate((patch[0],patch[-1],patch[1:-1,0],patch[1:-1,-1]))
    bg = float(np.median(rim))
    contrast = bg - float(np.percentile(patch[r-4:r+5,r-4:r+5],12))
    if contrast<15:
        return None
    mask = (patch < bg-max(11,contrast*.37)).astype("uint8")
    n,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for j in range(1,n):
        a,b,width,height,area=stats[j]
        if area<4 or width>14 or height>14 or a==0 or b==0 or a+width==2*r+1 or b+height==2*r+1:
            continue
        offset = centers[j]-r
        if np.linalg.norm(offset)<=4.8:
            candidates.append((np.linalg.norm(offset),offset))
    if not candidates:
        return None
    return np.array([u,v])+min(candidates,key=lambda item:item[0])[1]
