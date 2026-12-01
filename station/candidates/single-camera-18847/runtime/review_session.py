"""A review task owns one hole and a short history of its verified images."""
from collections import deque
from dataclasses import dataclass
from math import dist
from uuid import uuid4

import cv2
import numpy as np


REVIEW_EVIDENCE_SECONDS = 5


@dataclass(frozen=True)
class ReviewImage:
    id: str
    frame: int
    stamp: float
    crop: bytes
    overview: bytes


class Review:
    def __init__(self, scope, hole):
        self.scope = scope
        self.hole = hole
        self.id = uuid4().hex
        self.images = deque(maxlen=64)
        self.generation = 0
        self.probe = None
        self.since = float('-inf')

    @property
    def image(self):
        return self.images[-1] if self.images else None

    def find(self, key):
        return next((image for image in reversed(self.images) if image.id == key), None)

    def retake(self, stamp):
        self.images.clear()
        self.generation += 1
        self.probe = None
        self.since = stamp

    def observe(self, frame, stamp, jpeg, center, width, height):
        if stamp < self.since or (self.probe and frame <= self.probe[0]):
            return
        previous = self.probe
        self.probe = (frame, stamp, center)
        latest = self.image
        if latest and stamp-latest.stamp < .10:
            return
        if latest is None and (previous is None or stamp-previous[1] > .35
                               or dist(center, previous[2]) > 12):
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
            self.images.append(ReviewImage(uuid4().hex, frame, stamp, detail.tobytes(), context.tobytes()))
