"""Shared-camera preview with bounded raw history and no per-client frame queue."""
from collections import deque
from dataclasses import dataclass
import struct
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import numpy as np

import right_inspection as base


PREVIEW_FPS = 24
RAW_HISTORY = 16
HEADER = struct.Struct('!QI')  # camera sequence, JPEG byte count
INSPECTION_HEADER = struct.Struct('!QII')  # sequence, metadata bytes, JPEG bytes


@dataclass(frozen=True)
class PreviewFrame:
    seq: int
    received: float
    raw: np.ndarray
    jpeg: bytes
    inspection: bytes = b''


def tracking_gray(image):
    h, w = image.shape[:2]
    scale = min(1., 640 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if (w, h) == base.RAW_SIZE:
        small = cv2.rotate(small, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class HoleOverlay:
    """Match each verified hole back to its analysis frame, without accumulating drift."""

    def __init__(self, gray, rows, *, follow_motion=False):
        self.gray_shape = gray.shape
        small = tracking_gray(gray)
        self.small_shape = small.shape
        self.motion_reference = small if follow_motion else None
        sy, sx = np.divide(small.shape, gray.shape)
        self.patches = {}
        points = {n: np.multiply(r.center, (sx, sy)) for n, r in rows.items() if r.center is not None}
        for number, row in rows.items():
            if row.center is None:
                continue
            point = points[number]
            x, y = np.rint(point).astype(int)
            radius = max(5, round(row.diameter * sx * .7))
            patch = base.crop(small, (x, y), radius)
            if patch is not None and patch.std() >= 8:
                spacing = min((np.linalg.norm(other - point, ord=np.inf) for n, other in points.items()
                               if n != number), default=12)
                margin = max(1, min(5, int(spacing / 2)))
                self.patches[number] = (x, y, radius, margin, patch.copy())

    def motion_predictions(self, image):
        if self.motion_reference is None:
            return {}
        numbers = list(self.patches)
        points = np.float32([self.patches[n][:2] for n in numbers]).reshape(-1, 1, 2)
        current, ok, _ = cv2.calcOpticalFlowPyrLK(self.motion_reference, image, points, None)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(image, self.motion_reference, current, None)
        consistent = (ok.ravel() & back_ok.ravel()).astype(bool)
        consistent &= np.linalg.norm((points-back).reshape(-1, 2), axis=1) < .8
        return {n: tuple(map(float, xy[0])) for n, xy, valid in zip(numbers, current, consistent) if valid}

    def positions(self, raw, rows, *, same_frame=False):
        if same_frame:
            return {n: r.center for n, r in rows.items() if r.center is not None}
        if not self.patches:
            return {}
        small = tracking_gray(raw)
        if small.shape != self.small_shape:
            return {}
        sy, sx = np.divide(small.shape, self.gray_shape)
        centers = {}
        predictions = self.motion_predictions(small)
        for number, (x, y, radius, margin, patch) in self.patches.items():
            if self.motion_reference is not None and number not in predictions:
                continue
            if number in predictions:
                px, py = predictions[number]
                if not (radius <= px < small.shape[1]-radius and radius <= py < small.shape[0]-radius):
                    continue
                # Subpixel motion changes the brightest drive pixels strongly at
                # preview scale. Compare equally low-pass-filtered patches.
                candidate = cv2.getRectSubPix(small, patch.shape[::-1], (px, py))
                candidate = cv2.GaussianBlur(candidate, (3, 3), .8)
                template = cv2.GaussianBlur(patch, (3, 3), .8)
                score = cv2.matchTemplate(candidate, template, cv2.TM_CCOEFF_NORMED)[0, 0]
                core = slice(radius - 2, radius + 3)
                if score >= .88 and cv2.absdiff(candidate[core, core], template[core, core]).mean() <= 23:
                    cx, cy = rows[number].center
                    centers[number] = (cx + (px-x)/sx, cy + (py-y)/sy)
                continue
            px, py = x, y
            if not (radius <= px < small.shape[1]-radius and radius <= py < small.shape[0]-radius):
                continue
            left = max(0, px - radius - margin)
            top = max(0, py - radius - margin)
            field = small[top:py + radius + margin + 1, left:px + radius + margin + 1]
            scores = cv2.matchTemplate(field, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            dx, dy = left + u + radius - x, top + v + radius - y
            if score < .88 or max(abs(x+dx-px), abs(y+dy-py)) >= margin:
                continue
            # A changed screw appearance can leave the plastic rim in place.
            size = patch.shape[0]
            found = field[v:v + size, u:u + size]
            center = slice(radius - 2, radius + 3)
            if cv2.absdiff(found[center, center], patch[center, center]).mean() > 25:
                continue
            px, py = rows[number].center
            centers[number] = (px + dx / sx, py + dy / sy)
        return centers


def preview_image(frame):
    height, width = frame.shape[:2]
    scale = min(1, 1280 / max(height, width))
    reduced = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    if (width, height) == base.RAW_SIZE:
        reduced = cv2.rotate(reduced, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return reduced


def encode_jpeg(image):
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 76])
    if not ok:
        raise ValueError('无法编码直播帧')
    return encoded.tobytes()


def encode_preview(frame):
    return encode_jpeg(preview_image(frame))


class LivePreview:
    def __init__(self, camera, inspection=None):
        self.camera = camera
        self.inspection = inspection
        self.ready = Condition()
        self.stop = Event()
        self.frames = deque(maxlen=RAW_HISTORY)
        self.count = 0
        self.source_seq = 0
        self.camera_fps = 0.
        self.encode_ms = 0.
        self.worker = Thread(target=self.run, daemon=True, name='right27-video')
        self.worker.start()

    def run(self):
        interval = 1 / PREVIEW_FPS
        deadline = monotonic()
        last = -1
        wait_frame = getattr(self.camera, 'wait_frame', None)
        while not self.stop.is_set():
            self.stop.wait(max(0, deadline - monotonic()))
            if self.stop.is_set():
                break
            snapshot = wait_frame(last, .12) if wait_frame else self.camera.snapshot()
            frame, seq, received, connected, camera_fps, _ = snapshot
            now = monotonic()
            if not connected or frame is None or now - received >= 1.2:
                with self.ready:
                    self.frames.clear()
                    self.camera_fps = 0.
                    self.ready.notify_all()
                deadline = now + .05
                continue
            if seq == last:
                self.stop.wait(.003)
                continue
            last = seq
            # Keep one tick of credit after a late camera frame to tolerate RTSP jitter.
            deadline = (now if wait_frame and 0 < camera_fps <= PREVIEW_FPS else
                        max(deadline, now - interval) + interval)
            try:
                image = preview_image(frame)
                jpeg = encode_jpeg(image)
            except (cv2.error, ValueError):
                continue
            payload = self.inspection(image, seq, received) if self.inspection else b''
            with self.ready:
                self.frames.append(PreviewFrame(seq, received, frame, jpeg, payload))
                self.count += 1
                self.source_seq = seq
                self.camera_fps = float(camera_fps)
                self.encode_ms = (monotonic() - now) * 1000
                self.ready.notify_all()

    def find(self, seq):
        with self.ready:
            return next((frame for frame in reversed(self.frames) if frame.seq == seq), None)

    def next_frame(self, after):
        with self.ready:
            def available():
                return self.stop.is_set() or (self.frames and self.frames[-1].seq > after)

            if self.ready.wait_for(available, timeout=1.8) and not self.stop.is_set():
                return self.frames[-1]
            return None

    def stats(self):
        with self.ready:
            return dict(encoded=self.count, source_seq=self.source_seq, camera_fps=self.camera_fps,
                        latest_seq=self.frames[-1].seq if self.frames else None,
                        encode_ms=round(self.encode_ms, 2), buffered=len(self.frames))

    def close(self):
        self.stop.set()
        with self.ready:
            self.ready.notify_all()
        self.worker.join()
