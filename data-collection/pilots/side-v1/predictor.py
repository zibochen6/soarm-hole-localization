from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

class Pilot:
    def __init__(self, directory):
        root = Path(__file__).resolve().parent
        self.pose = YOLO(root / "runs" / directory / "weights/best.pt")
        with np.load(root / directory / "face.npz") as params:
            self.weights, self.bias = params["weights"], float(params["bias"])

    def infer(self, image):
        result = self.pose.predict(image, device=0, imgsz=448, conf=.25, verbose=False)[0]
        if len(result.boxes) != 1 or result.keypoints is None:
            return None, np.zeros((8, 3)), "U", None
        box = result.boxes.xyxy[0].cpu().numpy()
        points = result.keypoints.data[0].cpu().numpy()
        visible = points[:, 2] >= .5
        common = points[:4, :2][visible[:4]]
        if len(common) < 2:
            return box, points, "U", None
        span = np.linalg.norm(np.ptp(common, axis=0))
        if span < 1:
            return box, points, "U", None
        xy = (points[:, :2] - common.mean(axis=0)) / span
        xy[~visible] = 0
        score = np.column_stack((xy, visible)).ravel() @ self.weights + self.bias
        right = float(1 / (1 + np.exp(-np.clip(score,-50,50))))
        face = "R" if right >= .8 else "L" if right <= .2 else "U"
        return box, points, face, max(right, 1-right)

def draw(image, box, points, color=(81, 214, 241)):
    canvas = image.copy()
    if box is not None:
        x,y,r,b = np.rint(box).astype(int)
        cv2.rectangle(canvas,(x,y),(r,b),color,1)
    coords = points[:, :2].round().astype(int)
    visible = points[:, 2] >= .5
    for i in range(3):
        if visible[i] and visible[i+1]:
            cv2.line(canvas,tuple(coords[i]),tuple(coords[i+1]),color,2,cv2.LINE_AA)
    for i,xy in enumerate(coords):
        if visible[i]:
            cv2.circle(canvas,tuple(xy),5,(25,25,25),-1)
            cv2.circle(canvas,tuple(xy),4,color,-1)
            origin=(max(1,min(int(xy[0])+6,canvas.shape[1]-20)),max(20,int(xy[1])))
            for ink, thickness in [((15,15,15),3),(color,1)]:
                cv2.putText(canvas,str(i),origin,cv2.FONT_HERSHEY_SIMPLEX,.55,ink,thickness,cv2.LINE_AA)
    return canvas
