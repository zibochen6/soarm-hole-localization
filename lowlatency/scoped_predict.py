"""SOARM inference with native-resolution verification and a second look at missed end plates."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from left_plates import round_centers, verified_plate
from live_predict import HolePilot as PreviousPilot

SIZE=(450,800)
LOCAL=Path(__file__).resolve().parent
RIGHT_QUADS={10:("R03","R04","R05","R06"),11:("R07","R08","R09","R10"),
             13:("R13","R14","R15","R16"),14:("R18","R19","R20","R21")}
CROPS={13:"R_G05",14:"R_G06",7:"L_G08"}
DIRS=np.stack((np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)),axis=1)


def plastic(frame, point):
    sample=np.rint(point+DIRS*8).astype(int)
    h,w=frame.shape[:2]
    sample=sample[(sample[:,0]>=0)&(sample[:,0]<w)&(sample[:,1]>=0)&(sample[:,1]<h)]
    if len(sample)<9:return False
    b,g,r=frame[sample[:,1],sample[:,0]].astype(float).T
    neutral=(r-g<27)&(g-b<57)&(g>69)
    return np.count_nonzero(neutral)>=len(sample)*.58


def ellipse_center(native, p, scale, small):
    """Find the dark interior of an oval on the same frame; reject wire edges, skin and flat plastic."""
    if not plastic(small,p):return None
    x,y=np.rint(p*scale).astype(int)
    radius=round(13*scale)
    h,w=native.shape[:2]
    a,b=max(0,x-radius),max(0,y-radius)
    tile=native[b:min(y+radius+1,h),a:min(x+radius+1,w)]
    if min(tile.shape[:2])<9:return None
    factor=2./scale
    gray=cv2.resize(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA if factor<=1 else cv2.INTER_LINEAR)
    blur=cv2.GaussianBlur(gray,(3,3),.8)
    diff=cv2.morphologyEx(blur,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))
    expected=2*p-np.array([a,b])*factor
    choice=None
    for level in (12,23,39,57):
        contours,_=cv2.findContours((diff>=level).astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            u,v,cw,ch=cv2.boundingRect(c)
            if min(cw,ch)<2 or max(cw,ch)>29 or min(u,v)==0 or u+cw>=gray.shape[1] or v+ch>=gray.shape[0]:continue
            area=cv2.contourArea(c)
            if not (.37*cw*ch<area<.95*cw*ch and .18<min(cw,ch)/max(cw,ch)):continue
            m=cv2.moments(c); center=np.array([m["m10"],m["m01"]])/m["m00"]
            delta=np.linalg.norm(center-expected)/2
            if delta>4.6:continue
            # A trough bounded on opposing sides separates a bore from a long wire or silhouette.
            sample=lambda q: blur[q[:,1].clip(0,gray.shape[0]-1),q[:,0].clip(0,gray.shape[1]-1)].astype(float)
            delta_axis=np.array([cw,ch])*.5
            growth=sample(np.rint(center+DIRS*(delta_axis+3)).astype(int))-sample(np.rint(center+DIRS*(delta_axis*.48)).astype(int))
            if (growth>8).sum()<9 or (np.minimum(growth[:8],growth[8:])>7).sum()<3:continue
            score=min(75,float(np.median(growth)))-3.7*delta
            if score>7 and (choice is None or score>choice[0]):
                choice=(score,(center+np.array([a,b])*factor)/2)
    return choice[1] if choice is not None else None


def observe(result, schema, shift=(0,0), multiplier=1.):
    boxes={};raw={}
    if result.keypoints is None:return boxes,raw
    for box,slots in zip(result.boxes.data.cpu().numpy(),result.keypoints.data.cpu().numpy()):
        cid=int(box[5])
        if cid in boxes:continue
        xyxy=box[:4]*multiplier+np.tile(shift,2)
        boxes[cid]={"xyxy":xyxy.tolist(),"confidence":float(box[4]),"pass":"whole"}
        points={}
        for name,(x,y,confidence) in zip(schema[str(cid)]["slots"],slots):
            if name and box[0]<=x<=box[2] and box[1]<=y<=box[3]:
                points[name]=(np.array([x,y])*multiplier+shift,float(confidence))
        raw[cid]=points
    return boxes,raw


def projection(layout, points):
    if not all(n in points for n in layout["anchors"]):return None
    a,b=[points[n] for n in layout["anchors"]]; vec=b-a
    if not 8<np.linalg.norm(vec)<105:return None
    return np.array(layout["shape"])@np.array([vec,[-vec[1],vec[0]]])+a


def second_window(cid, layouts, anchored, boxes):
    projected=projection(layouts[CROPS[cid]],anchored)
    if projected is not None:
        lo=projected.min(axis=(0,1));hi=projected.max(axis=(0,1))
        pad=np.maximum([65,77],(hi-lo)*.8)
    else:
        adjacent={13:15,14:16,7:5}[cid]
        if adjacent in boxes:
            a,b,A,B=boxes[adjacent]["xyxy"]
            mid=np.array([(a+A)/2,(b+B)/2])
            sign=1 if cid==7 else -1
            lo=hi=mid+[0,sign*65];pad=np.array([96,120])
        else:
            side=[b["xyxy"] for k,b in boxes.items() if (k<9)==(cid<9) and b["confidence"]>=.45]
            if len(side)<2:return None
            hull=np.array(side)
            # Registration comes from the visible arm. Missing end plates belong around its lower links.
            mx=np.min(hull[:,0]) if cid==13 else np.max(hull[:,2])
            lo=hi=np.array([mx,np.median(hull[:,3])]);pad=np.array([106,150])
    lo=np.maximum(0,np.floor(lo-pad));hi=np.minimum(SIZE,np.ceil(hi+pad))
    if np.min(hi-lo)<45:return None
    return np.r_[lo,hi].astype(int)


def match_board(gray, native, small, scale, layout, known):
    """Require at least four individually observed holes on one identifiable five-hole plate."""
    shapes=projection(layout,known)
    if shapes is None:return {}
    best=None
    for shape in shapes:
        span=np.linalg.norm(shape[1]-shape[0])
        if span<8:continue
        centers=round_centers(gray,shape,max(15,.70*span),np.clip(span/22,.62,1.6))
        if len(centers)<4:continue
        for shift in (centers[:,None]-shape).reshape(-1,2):
            if np.linalg.norm(shift)>min(16,span*.65):continue
            dist=np.linalg.norm((shape+shift)[:,None]-centers,axis=2)
            ix=dist.argmin(1);residual=dist.min(1)
            ok=residual<min(5.1, .23*span)
            if ok.sum()<4 or len(set(ix[ok]))!=ok.sum():continue
            score=12*ok.sum()-residual[ok].mean()-.12*np.linalg.norm(shift)
            if best is None or score>best[0]:best=(score,{n:centers[i] for n,i,yes in zip(layout["names"],ix,ok) if yes})
    if best is None:return {}
    measured={}
    for n,p in best[1].items():
        actual=ellipse_center(native,p,scale,small)
        if actual is not None and np.linalg.norm(actual-p)<3.5:measured[n]=actual
    return measured if len(measured)>=4 else {}


def translated_holes(gray, native, small, scale, seeds, points):
    """Estimate a shared correction to the board's model slots from distinct measured rims."""
    names=[n for n,(p,c) in seeds.items() if c>=.68]
    if len(names)<2:return {}
    expected=np.array([seeds[n][0] for n in names])
    cloud=round_centers(gray,expected,15,.92)
    if len(cloud)<2:return {}
    best={};best_score=-1
    for shift in (cloud[:,None]-expected).reshape(-1,2):
        if np.linalg.norm(shift)>10:continue
        dist=np.linalg.norm((expected+shift)[:,None]-cloud,axis=2)
        nearest=dist.argmin(1);residual=dist.min(1)
        ok=residual<3.25
        if ok.sum()<2 or len(set(nearest[ok]))<ok.sum():continue
        if any(n in points and np.linalg.norm(points[n]-cloud[k])>5 for n,k,keep in zip(names,nearest,ok) if keep):continue
        score=9*ok.sum()-residual[ok].mean()-.37*np.linalg.norm(shift)
        if score>best_score:
            best_score=score;best={n:cloud[k] for n,k,keep in zip(names,nearest,ok) if keep}
    valid={}
    for n,p in best.items():
        measured=ellipse_center(native,p,scale,small)
        if measured is not None and np.linalg.norm(measured-p)<3:valid[n]=measured
    return valid if len(valid)>=2 else {}


def geometrical_seeds(points,seeds,cid):
    if cid in (1,13,14):
        ordered={1:("L03","L04","L05","L06","L26"),13:("R13","R14","R15","R16","R17"),
                 14:("R18","R19","R20","R21","R22")}[cid]
        corners=ordered[:4];center=ordered[4]; verified={n:points[n] for n in corners if n in points}
        if len(verified)<3:return {}
        a,b,c,d=[verified.get(n) for n in corners]
        output={}
        if len(verified)==3:
            missing=next(n for n in corners if n not in verified)
            signs=(1,-1,-1,1)
            q=-sum(signs[i]*verified[n] for i,n in enumerate(corners) if n in verified)/signs[corners.index(missing)]
            if missing in seeds and np.linalg.norm(q-seeds[missing][0])<=12:output[missing]=q
            verified[missing]=q
        a,b,c,d=[verified[n] for n in corners]
        if np.linalg.norm(a+d-b-c)>8 or min(np.linalg.norm(a-b),np.linalg.norm(a-c))<7:return {}
        output[center]=(a+b+c+d)/4
        return output
    return {}


def jaw_plate(layout, gray, native, small, scale, points, raw):
    shapes=projection(layout,points)
    if shapes is None:return {}
    best={};best_score=-1
    for shape in shapes:
        proposal={}
        residual=[]
        for n,p in zip(layout["names"],shape):
            if n not in raw or np.linalg.norm(p-raw[n][0])>14:continue
            if n in points and np.linalg.norm(points[n]-p)<6:
                proposal[n]=points[n]
            else:
                q=ellipse_center(native,p,scale,small)
                if q is None:continue
                proposal[n]=q
            residual.append(np.linalg.norm(p-proposal[n])+ .3*np.linalg.norm(raw[n][0]-proposal[n]))
        if not proposal:continue
        if len(proposal)==1:
            name=next(iter(proposal))
            if raw[name][1]<.7 or len({"L03","L04","L05","L06","L26"} & points.keys())<3:continue
        score=8*len(proposal)-np.mean(residual)
        if score>best_score:best_score=score;best=proposal
    return best


class HolePilot(PreviousPilot):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.layouts=json.loads((LOCAL/"layout.json").read_text())

    def predict(self,frame):
        return self.pose.predict(frame,device=self.device,imgsz=640,conf=.22,iou=.70,max_det=40,verbose=False)[0]

    def infer(self,native):
        detail=self.detailed(native)
        return detail["side"],detail["points"]

    def detailed(self,native,ref=None,rule="full"):
        scale=native.shape[1]/SIZE[0]
        if native.shape[0]/scale!=SIZE[1]:raise ValueError("Expected upright 9:16 source")
        small=cv2.resize(native,SIZE,interpolation=cv2.INTER_AREA) if scale!=1 else native
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        result=self.predict(small)
        boxes,raw=observe(result,self.slots)
        timings = getattr(self, 'full_timings', None)
        reference_start = time.monotonic()
        if ref is None:
            ref = self.references.infer(small)
        local_start = time.monotonic()
        if timings is not None:
            timings['reference_ms'] = 1000 * (local_start - reference_start)
        side,base=self.fuse(small,result,ref)
        points={p["id"]:np.array([p["x"],p["y"]]) for p in base}
        methods={p["id"]:p["method"] for p in base}
        if side=="U":
            votes={s:sum(b["confidence"] for k,b in boxes.items() if (k<9)==(s=="L") and b["confidence"]>=.55) for s in "LR"}
            winner=max(votes,key=votes.get)
            if votes[winner]>=1.55 and votes[winner]>2*votes["R" if winner=="L" else "L"]:side=winner
        trace={}; windows={}
        for cid_s,g in self.slots.items():
            cid=int(cid_s)
            for n in g["slots"]:
                if n:trace[n]={"stage":"region" if cid not in boxes else "keypoint" if raw[cid].get(n,(0,0))[1]<.55 else "filter"}
        def add(name,p,method):
            if not np.isfinite(p).all() or not np.all((p>=0)&(p<SIZE)):return
            if any(n!=name and np.linalg.norm(q-p)<5.8 for n,q in points.items()):return
            points[name]=p;methods[name]=method
        if side in "LR":
            for cid,layout_key in CROPS.items():
                if (cid<9)!=(side=="L"):continue
                names=self.layouts[layout_key]["names"]
                if len(set(names)&points.keys())>=max(2,len(names)-1):continue
                # A second model pass at native pixel scale when the same plate has no usable first pass.
                if (cid not in boxes or len(raw[cid])<2) and rule!="base":
                    window=second_window(cid,self.layouts,points,boxes)
                    if window is not None:
                        x,y,X,Y=np.rint(window*scale).astype(int)
                        tile=native[y:Y,x:X];windows[layout_key]=window.tolist()
                        if tile.size:
                            cb,cr=observe(self.predict(tile),self.slots,shift=(x/scale,y/scale),multiplier=1/scale)
                            if cid in cb and cb[cid]["confidence"]>=.48 and sum(v[1]>=.70 for v in cr[cid].values())>=2:
                                boxes[cid]=dict(cb[cid],**{"pass":"native-crop"});raw[cid]=cr[cid]
                if cid in (13,14) and rule!="base" and len(points.keys()&set(names))<3:
                    for n,p in match_board(gray,native,small,scale,self.layouts[layout_key],points).items():
                        if n not in points:add(n,p,"measured-layout")
            for cid,seeds in raw.items():
                if (cid<9)!=(side=="L") or boxes[cid]["confidence"]<.42:continue
                if cid in RIGHT_QUADS and rule!="base":
                    order=RIGHT_QUADS[cid]
                    existing={n:(points[n],methods[n]) for n in order if n in points}
                    for n,p in verified_plate(gray,order,{n:t for n,t in seeds.items() if n in order},existing,small).items():
                        if n not in points and plastic(small,p):add(n,p,"plate-rim")
                if rule=="base":continue
                measured={}
                for n,(p,conf) in seeds.items():
                    if conf < .65:
                        continue
                    # An agreeing, already measured slot counts in the next expression.
                    # Its rim result cannot add or move a point.
                    if n in points and np.linalg.norm(points[n] - p) < 5:
                        continue
                    q=ellipse_center(native,p,scale,small)
                    if q is not None:measured[n]=q
                # Neighboring model slots must each have their own image evidence.
                agreed=sum(n in measured or n in points and np.linalg.norm(points[n]-p)<5 for n,(p,c) in seeds.items() if c>=.65)
                for n,q in measured.items():
                    if n in points or agreed<2 or seeds[n][1] < (.86 if rule=="strict" else .76):continue
                    if boxes[cid]["pass"]=="native-crop" and boxes[cid]["confidence"]<.62:continue
                    add(n,q,"native-rim")
            if rule!="base":
                for cid,seeds in raw.items():
                    if (cid<9)!=(side=="L") or boxes[cid]["confidence"]<.60:continue
                    absent=set(seeds)-points.keys()
                    if absent:
                        found=translated_holes(gray,native,small,scale,seeds,points)
                        for n,q in found.items():
                            if n not in points and seeds[n][1]>=.80:add(n,q,"board-shift")
                if side=="L" and len(raw.get(0, {}))>=1 and boxes[0]["confidence"]>=.58:
                    for n,p in jaw_plate(self.layouts["L_G01"],gray,native,small,scale,points,raw[0]).items():
                        if n not in points:add(n,p,"jaw-rim")
                for cid in (1,13,14):
                    if cid not in raw or (cid<9)!=(side=="L"):continue
                    for n,p in geometrical_seeds(points,raw[cid],cid).items():
                        if n in points:continue
                        q=ellipse_center(native,p,scale,small)
                        if q is not None and np.linalg.norm(q-p)<4:add(n,q,"board-center")
        public=[dict(id=n,x=round(float(p[0]),2),y=round(float(p[1]),2),method=methods[n]) for n,p in sorted(points.items())]
        for cid,seeds in raw.items():
            for n,(p,c) in seeds.items():
                trace[n].update(raw_xy=np.round(p,2).tolist(),confidence=round(c,3))
                trace[n]["stage"]="side" if side!=n[0] else ("filter" if c>=.55 else "keypoint")
        for p in public:trace[p["id"]].update(stage="shown",method=p["method"])
        if timings is not None:
            timings['local_search_ms'] = 1000 * (time.monotonic() - local_start)
        return dict(side=side if public else "U",points=public,boxes={self.slots[str(k)]["name"]:b for k,b in boxes.items()},trace=trace,windows=windows)
