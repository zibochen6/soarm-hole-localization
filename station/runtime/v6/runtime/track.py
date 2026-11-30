"""Follow verified centers briefly between model results, directly from their source frame."""
import cv2
import numpy as np


def follow(origin, current, points, *, stationary_only=False):
    if not points or origin.shape!=current.shape:
        return []
    seeds=np.float32([[[p["x"],p["y"]]] for p in points])
    options=dict(winSize=(17,17),maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,12,.03))
    next_xy,ok,err=cv2.calcOpticalFlowPyrLK(origin,current,seeds,None,**options)
    if next_xy is None:
        return []
    back,valid,_=cv2.calcOpticalFlowPyrLK(current,origin,next_xy,None,**options)
    if back is None:
        return []
    good=ok.ravel().astype(bool)&valid.ravel().astype(bool)
    good &= (np.linalg.norm((back-seeds)[:,0],axis=1)<1.15) & (err.ravel()<16)
    if stationary_only:
        # Bridge a slow inference only if this hole still matches its original pixels.
        good &= (np.linalg.norm((next_xy-seeds)[:,0],axis=1)<1.4) & (err.ravel()<5)
    min_correlation = .92 if stationary_only else .72
    h,w=current.shape
    output=[]
    for i,p in enumerate(points):
        if not good[i]:
            continue
        x,y=next_xy[i,0]
        if not (5<=x<w-5 and 5<=y<h-5):
            continue
        a=cv2.getRectSubPix(origin,(11,11),(p["x"],p["y"]))
        b=cv2.getRectSubPix(current,(11,11),(float(x),float(y)))
        if min(a.std(),b.std())<5 or cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0]<min_correlation:
            continue
        output.append(dict(p,x=round(float(x),1),y=round(float(y),1)))
    return output
