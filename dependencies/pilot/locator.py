"""Match annotated rigid groups and verify each projected point on the current frame."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WIDTH = 450


def gray_view(image):
    h,w=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray,(WIDTH,round(h*WIDTH/w)),interpolation=cv2.INTER_AREA)


class References:
    def __init__(self):
        self.sift=cv2.SIFT_create(nfeatures=1600,contrastThreshold=.016)
        self.matcher=cv2.BFMatcher()
        self.refs=[]
        for f in json.loads((ROOT/"annotations.json").read_text())["images"]:
            gray=gray_view(cv2.imread(str(ROOT/"images"/f["file"])))
            scale=WIDTH/f["width"]
            mask=np.zeros_like(gray)
            groups=[]
            for g in f["groups"]:
                pts=[(p["id"],np.array(p["xy"])*scale) for p in g["points"] if p["xy"]]
                if not pts or g["bbox_xyxy"] is None:
                    continue
                centers=np.float32([xy for _,xy in pts])
                a,b,A,B=np.array(g["bbox_xyxy"])*scale
                # Restrict identity evidence to the component and its immediate rim.
                member=np.zeros_like(gray)
                cv2.fillConvexPoly(member,cv2.convexHull(centers.astype("int32")),255)
                member=cv2.dilate(member,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(37,37)))
                member[:int(b)]=0; member[int(B)+1:]=0
                member[:,:int(a)]=0; member[:,int(A)+1:]=0
                mask=cv2.bitwise_or(mask,member)
                groups.append((g["class_id"],pts,cv2.dilate(member,np.ones((27,27),np.uint8))))
            context=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(69,69)))
            keys,des=self.sift.detectAndCompute(gray,context)
            xy=np.float32([k.pt for k in keys])
            ix,iy=np.rint(xy).astype(int).T
            members = []
            for cid, pts, area in groups:
                patches = [cv2.getRectSubPix(gray, (19, 19), tuple(p.astype(float))) for _, p in pts]
                templates = [(patch, patch.std() >= 6) for patch in patches]
                members.append((cid, pts, area[iy, ix] > 0, templates))
            self.refs.append((gray,xy,des,members))

    def infer(self,image):
        gray=gray_view(image)
        keys,des=self.sift.detectAndCompute(gray,None)
        best={}
        if des is None or len(des)<2:
            return best
        live=np.float32([k.pt for k in keys])
        for ref,xy,rd,groups in self.refs:
            pairs=self.matcher.knnMatch(rd,des,k=2)
            good=sorted((a for a,b in pairs if a.distance<.82*b.distance),key=lambda m:m.distance)
            unique={}
            for m in good:
                unique.setdefault(m.trainIdx,m.queryIdx)
            qi=np.array(list(unique.values()),dtype=int)
            ti=np.array(list(unique),dtype=int)
            src,dst=xy[qi],live[ti]
            shared=[]
            for _ in range(3):
                if len(src)<5:
                    break
                mat,inside=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3.5)
                if inside is None:
                    break
                use=inside.ravel().astype(bool)
                if use.sum()<5:
                    break
                if valid_pose(mat,src[use]):
                    shared.append(mat)
                src,dst=src[~use],dst[~use]
            for cid,pts,member,templates in groups:
                select=member[qi]
                src,dst=xy[qi[select]],live[ti[select]]
                poses=[(m,21) for m in shared]
                if len(src)>=4:
                    mat,inside=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=2.5)
                    if inside is not None and valid_pose(mat,src[inside.ravel()>0]):
                        poses.append((mat,4))
                for mat,search in poses:
                    found=match_holes(ref,gray,pts,mat,search,templates)
                    if found:
                        strength=(len(found),np.mean([q for _,q in found.values()]))
                        if cid not in best or strength>best[cid][0]:
                            best[cid]=(strength,{k:(v*image.shape[1]/WIDTH,q) for k,(v,q) in found.items()})
        return best


def valid_pose(mat,support):
    distinct=np.unique(np.round(support,1),axis=0)
    return (mat is not None and len(distinct)>=4 and .6<np.linalg.norm(mat[0,:2])<1.8 and
            np.linalg.svd(distinct-distinct.mean(0),compute_uv=False)[1]>3)


def match_holes(reference,live,pts,mat,search,templates=None):
    maps=[]
    rad=9
    pad=rad+search
    if templates is None:
        patches = [cv2.getRectSubPix(reference, (19, 19), tuple(p.astype(float))) for _, p in pts]
        templates = [(patch, patch.std() >= 6) for patch in patches]
    for (_,p), (patch, textured) in zip(pts, templates):
        if not textured:
            maps.append(np.zeros((2 * search + 1, 2 * search + 1), np.float32))
            continue
        warp=mat.copy()
        warp[:,2]+=mat[:,:2]@(p-pad)
        tile=cv2.warpAffine(live,warp,(2*pad+1,2*pad+1),
                            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        score=cv2.matchTemplate(tile,patch,cv2.TM_CCOEFF_NORMED)
        maps.append(score)
    # Holes on a rigid component share displacement. A single repeated screw cannot
    # move an entire group to an unrelated cluster.
    scores=np.stack(maps)
    pooled=np.stack([cv2.dilate(m,np.ones((3,3),np.uint8)) for m in scores])
    consensus=np.mean(np.sort(pooled,axis=0)[-min(3,len(pts)):],axis=0)
    _,quality,_,(cx,cy)=cv2.minMaxLoc(consensus)
    if quality<(.87 if len(pts)==1 else .75):
        return {}
    result={}
    for (name,p),score in zip(pts,maps):
        x0,y0=max(0,cx-2),max(0,cy-2)
        _,peak,_,(dx,dy)=cv2.minMaxLoc(score[y0:cy+3,x0:cx+3])
        if peak<.69:
            continue
        point=mat[:,:2]@(p+np.array((x0+dx-search,y0+dy-search)))+mat[:,2]
        if np.any(point<5) or np.any(point>=np.array(live.shape[::-1])-5):
            continue
        cut=cv2.getRectSubPix(live,(11,11),tuple(point.astype(float)))
        rim=np.concatenate((cut[0],cut[-1],cut[1:-1,0],cut[1:-1,-1]))
        if np.median(rim)-np.percentile(cut[3:8,3:8],25)<10:
            continue
        result[name]=(point,peak)
    if len(pts)>1 and search>4 and len(result)<2:
        return {}
    return result
