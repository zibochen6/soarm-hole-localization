"""Verify numbered candidates using the current pixels, including oblique, low-contrast bores."""
import math

import cv2
import numpy as np

DIRECTIONS=np.stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)],axis=1)
KERNEL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27))

def screw_rim(gray, xy):
    """Look for the closed metallic rim. A wire produces only two opposing gradient sectors."""
    tile=cv2.getRectSubPix(gray,(29,29),tuple(map(float,xy))).astype(np.float32)
    gx=cv2.Sobel(tile,-1,1,0,ksize=3);gy=cv2.Sobel(tile,-1,0,1,ksize=3)
    coords=np.arange(-4,5)
    dx,dy=np.meshgrid(coords,coords)
    offsets=np.column_stack([dx.ravel(),dy.ravel()])
    dist=np.linalg.norm(offsets,axis=1)
    best=None
    for radius in (2.8,3.8,4.9,6.0):
        for ratio in (.68,1.):
            vec=DIRECTIONS*np.array([radius*ratio,radius])
            loc=np.rint(14+offsets[:,None,:]+vec).astype(int)
            x,y=loc[:,:,0],loc[:,:,1]
            radial=gx[y,x]*DIRECTIONS[:,0]+gy[y,x]*DIRECTIONS[:,1]
            for direction in (1,-1):
                values=direction*radial
                strong=values>48
                valid=(strong.sum(1)>=11)&((strong[:,:8]&strong[:,8:]).sum(1)>=4)&(dist<=4.25)
                quality=np.where(valid,np.minimum(values,170).mean(1)-4*dist,-1e3)
                i=quality.argmax()
                if quality[i]>53 and (best is None or quality[i]>best[0]):best=(quality[i],np.array(xy)+offsets[i])
    return None if best is None else best[1]

def fit_center(image, xy, window):
    scale=image.shape[1]/450
    sx,sy=np.rint((np.array(xy)+.5)*scale-.5).astype(int)
    pad=math.ceil((window+10)*scale)
    x,y=max(0,sx-pad),max(0,sy-pad)
    tile=image[y:sy+pad+1,x:sx+pad+1]
    if min(tile.shape[:2])<10:return None
    zoom=2/scale
    gray=cv2.resize(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),None,fx=zoom,fy=zoom,interpolation=cv2.INTER_AREA if zoom<1 else cv2.INTER_LINEAR)
    gray=cv2.GaussianBlur(gray,(3,3),.65)
    response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,KERNEL)
    best=None
    for level in (9,16,28,46,68):
        contours,_=cv2.findContours((response>=level).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        for c in contours:
            u,v,w,h=cv2.boundingRect(c)
            if len(c)<8 or min(u,v)<2 or u+w>=gray.shape[1]-1 or v+h>=gray.shape[0]-1:continue
            if min(w,h)<3 or max(w,h)>31:continue
            (cx,cy),(d1,d2),angle=cv2.fitEllipse(c)
            if min(d1,d2)<2.5 or max(d1,d2)>31 or min(d1,d2)/max(d1,d2)<.22:continue
            area=cv2.contourArea(c)
            if not .62<=area/max(1,math.pi*d1*d2/4)<=1.18 or area<10:continue
            center=np.array([cx,cy])
            q=((center+.5)/zoom+np.array([x,y]))/scale-.5
            distance=math.dist(q,xy)
            if distance>window:continue
            t=np.deg2rad(angle);rot=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
            radii=(DIRECTIONS*np.array([d1,d2])*.5)@rot
            def sample(f):
                pos=np.rint(center+f*radii).astype(int)
                return gray[pos[:,1].clip(0,gray.shape[0]-1),pos[:,0].clip(0,gray.shape[1]-1)].astype(np.int16)
            growth=sample(1.45)-sample(.63)
            positive=growth>6
            if positive.sum()<10 or np.sum(positive[:8]&positive[8:])<3 or np.median(growth)<9:continue
            score=min(40,float(np.median(growth)))+.4*positive.sum()-1.65*distance
            if best is None or score>best[0]:best=(score,q)
    return None if best is None else best[1]

def add_rims(native, out, slots, raw, radius=9):
    side=out['side']
    if side not in ('L','R'):return out
    points={p['id']:p for p in out['points']}
    trace={n:dict(t) for n,t in out.get('trace',{}).items()}
    def pos(p):return np.array([p['x'],p['y']])
    gray=None
    for g in slots.values():
        group=g['name']
        if not group.startswith(side):continue
        names=[n for n in g['slots'] if n]
        box=out.get('boxes',{}).get(group,{})
        for n in names:
            t=trace.setdefault(n,{})
            if n not in raw:t.setdefault('stage','region' if not box else 'keypoint')
        if box.get('confidence',0)<.58:continue
        found={}
        confirmed={n for n in names if n in points and n in raw and math.dist(pos(points[n]),raw[n][:2])<=5}
        for n in names:
            if n in points or n not in raw:continue
            x,y,conf=raw[n]
            if conf<.79:continue
            if group=='L_G06' and conf>=.86:
                from left_plates import round_centers
                if gray is None:gray=cv2.cvtColor(cv2.resize(native,(450,800),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                rims=round_centers(gray,np.array([[x,y]]),13,1)
                near=[p for p in rims if math.dist(p,(x,y))<5.8]
                if len(near)==1:found[n]=near[0];continue
                screw=screw_rim(gray,(x,y))
                if screw is not None:found[n]=screw;continue
            # Larger displacement is permitted for the two-hole bracket only with its other slot confirmed.
            window=radius if n=='R12' and confirmed and conf>=.92 else 4.5
            c=fit_center(native,(x,y),window)
            if c is not None:found[n]=c
        for n,q in found.items():
            peers=confirmed|{m for m,p in found.items() if m!=n and math.dist(p,q)>=6 and
                               np.linalg.norm((p-raw[m][:2])-(q-raw[n][:2]))<=4}
            if not peers or group=='R_G05' and len(peers)<2 or any(math.dist(q,pos(p))<5.8 for p in points.values()):continue
            points[n]=dict(id=n,x=round(float(q[0]),2),y=round(float(q[1]),2),method='current-rim')
            trace[n].update(stage='shown',method='current-rim')
    return {**out,'points':sorted(points.values(),key=lambda p:p['id']),'trace':trace}
