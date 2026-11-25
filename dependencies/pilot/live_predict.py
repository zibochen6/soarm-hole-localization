"""Return visible photo-v4 hole IDs in the coordinate system of one camera frame."""
from collections import defaultdict
import json

import cv2
import numpy as np
from ultralytics import YOLO
from locator import ROOT, References
from left_plates import PLATE_ORDER, complete_link, verified_plate, wrist_points


class HolePilot:
    def __init__(self, weights=None, schema=None, device=0, references=None):
        self.pose = YOLO(weights or ROOT / "runs/groups/weights/best.pt")
        self.slots = json.loads((schema or ROOT / "schema.json").read_text())["classes"]
        self.device = device
        self.references = references if references is not None else References()
        self.four_slots = self.slots["4"]["slots"][3] == "L25"

    def infer(self, frame):
        result = self.pose.predict(frame, device=self.device, imgsz=640, conf=.22, max_det=40,
                                   verbose=False)[0]
        return self.fuse(frame, result, self.references.infer(frame))

    def fuse(self, frame, result, ref_groups):
        groups = defaultdict(dict)
        plates = {}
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
                raw = {}
                for name, (x,y,confidence) in zip(self.slots[str(cid)]["slots"], points):
                    if name is not None and confidence >= .55 and box[0]<=x<=box[2] and box[1]<=y<=box[3]:
                        raw[name] = (np.array([x, y]), float(confidence))
                        center = center_near(gray, x, y)
                        if center is not None:
                            predicted[name] = center
                if self.four_slots and cid in PLATE_ORDER and box[4] >= .45:
                    plates[cid] = raw
                existing = groups[cid]
                if self.four_slots and cid in (3, 4, 5, 13, 14) and box[4] >= .70 and len(predicted) >= 2:
                    # The two end plates have similar screw patterns. A reference match
                    # on the opposite end cannot identify a group localized in this box.
                    margin = 6
                    xmin, ymin, xmax, ymax = box[:4] + np.array([-margin, -margin, margin, margin])
                    if existing and all(not (xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax)
                                        for xy, _ in existing.values()):
                        existing.clear()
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
            for cid, raw in plates.items():
                for name, xy in verified_plate(gray, PLATE_ORDER[cid], raw, groups[cid], frame).items():
                    groups[cid][name] = (xy, "plate")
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
    # The 12th percentile of this fixed 9x9 patch interpolates ranks 9 and 10.
    central = np.partition(patch[r-4:r+5, r-4:r+5].ravel(), (9, 10))
    low, high = float(central[9]), float(central[10])
    contrast = bg - (high - (high - low) * (1 - (0.12 * 80 - 9)))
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
