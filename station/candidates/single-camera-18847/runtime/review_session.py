"""A review task owns one hole and one immutable camera exposure."""
from dataclasses import dataclass
from math import dist
from uuid import uuid4

import cv2
import numpy as np


@dataclass(frozen=True)
class ReviewImage:
    id: str
    frame: int
    crop: bytes
    overview: bytes


class Review:
    def __init__(self, scope, hole):
        self.scope = scope
        self.hole = hole
        self.id = uuid4().hex
        self.image = None
        self.probe = None

    def observe(self, frame, jpeg, center, width, height):
        if self.image:
            return
        previous = self.probe
        if previous is None or frame > previous[0]:
            self.probe = (frame, center)
        if previous is None or frame <= previous[0] or dist(center, previous[1]) > 3:
            return
        x, y = center
        if not (24 <= x <= width-24 and 16 <= y <= height-16):
            return
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        h, w = image.shape[:2]
        sx, sy = w/width, h/height
        crop = cv2.getRectSubPix(image, (round(48*sx), round(32*sy)), (x*sx-.5, y*sy-.5))
        if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < 6:
            return
        overview = cv2.resize(image, (135, 240), interpolation=cv2.INTER_AREA)
        at = (round(x*135/width), round(y*240/height))
        amber = (128, 216, 255)
        cv2.circle(overview, at, 5, amber, 1, cv2.LINE_AA)
        cv2.line(overview, at, (134, at[1]), amber, 1, cv2.LINE_AA)
        ok, detail = cv2.imencode('.png', crop)
        ready, context = cv2.imencode('.jpg', overview)
        if ok and ready:
            self.image = ReviewImage(uuid4().hex, frame, detail.tobytes(), context.tobytes())
