"""Exercise jobs already in flight when the camera or the side changes. Run inside the release image."""
import sys
import threading
import time

sys.path.insert(0, '/work/lowlatency')
import cv2
import numpy as np
from live import Live


def run_test():
    started = threading.Event()
    resume = threading.Event()

    class PausedModel:
        groups = {}

        def run_pose(self, image, urgent):
            assert urgent
            started.set()
            assert resume.wait(3)
            return int(image[0, 0, 0])

    jpeg = lambda n: cv2.imencode('.jpg', np.full((128, 72, 3), n, dtype=np.uint8))[1].tobytes()
    live = Live(PausedModel())
    live.last_request = time.monotonic()
    live.publish(500, jpeg(10))
    before = live.stream_id
    worker = threading.Thread(target=live.infer_preview)
    worker.start()
    try:
        assert started.wait(3)
        live.publish(1, jpeg(210))
        assert live.stream_id != before
        resume.set()
        with live.changed:
            assert live.changed.wait_for(lambda: live.prediction is not None, 3)
            seq, _, stream_id, _, _, _, gray_value, *_ = live.prediction
            assert (seq, stream_id, gray_value) == (1, live.stream_id, 210)
            assert live.overlay is None and not live.anchors
    finally:
        resume.set()
        live.stop.set()
        with live.changed:
            live.changed.notify_all()
        worker.join(3)
    assert not worker.is_alive()

    started.clear()
    resume.clear()
    finished = threading.Event()

    class NativeModel:
        groups = {}

        def capture_full(self, image, details):
            started.set()
            assert resume.wait(3)
            return dict(side='U', points=[], boxes={}, trace={})

    native = np.zeros((128, 72, 3), dtype=np.uint8)
    live = Live(NativeModel(), lambda: (500, native))
    live.last_request = time.monotonic()
    live.pending = live.generation
    worker = threading.Thread(target=live.refine)
    worker.start()
    try:
        assert started.wait(3)
        with live.changed:
            live.reset_scene()
            live.view = 'R'
        resume.set()
        deadline = time.monotonic() + 3
        while live.refining and time.monotonic() < deadline:
            finished.wait(.01)
        assert not live.refining and live.refined is None
        assert live.counts['refined'] == 0
    finally:
        resume.set()
        live.stop.set()
        with live.changed:
            live.changed.notify_all()
        worker.join(3)
    assert not worker.is_alive()


if __name__ == '__main__':
    run_test()
    print('Passed camera counter reset during preview inference and side change during native verification.')

