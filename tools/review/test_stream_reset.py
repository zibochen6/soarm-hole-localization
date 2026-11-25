"""Exercise jobs already in flight when the camera or the side changes. Run inside the release image."""
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, '/work/lowlatency')
import cv2
import numpy as np
from live import Live, gray_preview
from split_locator import Observation


def run_test():
    started = threading.Event()
    resume = threading.Event()

    class PausedModel:
        groups = {}

        def run_pose(self, image, urgent):
            return None

        def prepare(self, seq, stamp, image, **kwargs):
            if seq == 500:
                started.set()
                assert resume.wait(3)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            quick = Observation(seq, stamp, gray, dict(side='U', points=[], trace={}))
            return SimpleNamespace(quick=quick, missing=frozenset(), pose_ms=0.)

    jpeg = lambda n: cv2.imencode('.jpg', np.full((128, 72, 3), n, dtype=np.uint8))[1].tobytes()
    live = Live(PausedModel())
    live.last_request = time.monotonic()
    live.publish(500, jpeg(10))
    before = live.stream_id
    functions = [live.quick]
    if hasattr(live, 'infer_preview'):
        functions.append(live.infer_preview)
    workers = [threading.Thread(target=fn) for fn in functions]
    for worker in workers:
        worker.start()
    try:
        assert started.wait(3)
        live.publish(1, jpeg(210))
        assert live.stream_id != before
        resume.set()
        with live.changed:
            assert live.changed.wait_for(lambda: live.anchors, 3)
            assert all(a.seq == 1 and a.gray[0, 0] == 210 for a in live.anchors)
            assert live.overlay is None
    finally:
        resume.set()
        live.stop.set()
        with live.changed:
            live.changed.notify_all()
        for worker in workers:
            worker.join(3)
        assert not any(worker.is_alive() for worker in workers)

    started.clear()
    resume.clear()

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
            time.sleep(.01)
        assert not live.refining and live.refined is None
        assert live.counts['refined'] == 0
    finally:
        resume.set()
        live.stop.set()
        with live.changed:
            live.changed.notify_all()
        worker.join(3)
    assert not worker.is_alive()


def check_incremental():
    import split_locator
    from unittest.mock import patch

    stream = Live(SimpleNamespace(groups={}))
    if not hasattr(stream, 'progress'):
        return
    rng = np.random.default_rng(10)
    pixels = rng.integers(0, 255, size=(800, 450), dtype=np.uint8)
    def encode(frame):
        return cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 89])[1].tobytes()
    first = encode(pixels)
    stream.publish(10, first)
    initial = stream.packet[2]
    points = [dict(id='L20', x=100., y=200.), dict(id='L21', x=300., y=400.)]
    stream.anchors.append(Observation(10, initial, gray_preview(first), dict(side='L', points=points)))
    pixels[370:430, 270:330] = 128
    stream.publish(11, encode(pixels))
    entered, finish = threading.Event(), threading.Event()
    original = split_locator.follow
    def delayed(*args, **kwargs):
        entered.set()
        assert finish.wait(3)
        return original(*args, **kwargs)
    with patch.object(split_locator, 'follow', delayed):
        worker = threading.Thread(target=stream.render)
        worker.start()
        try:
            assert entered.wait(3)
            with stream.changed:
                partial = stream.progress[2]
                assert partial['seq'] == '11' and not partial['complete']
                assert [p['id'] for p in partial['points']] == ['L20']
                assert stream.compatible is None
            finish.set()
            with stream.changed:
                assert stream.changed.wait_for(lambda: stream.compatible is not None, 3)
                complete = stream.progress[2]
                assert complete['complete'] and complete['delivery'] > partial['delivery']
                assert complete['version'] == partial['version'] and complete['keyframe'] == '10'
                assert [p['id'] for p in complete['points']] == ['L20']
        finally:
            finish.set()
            stream.stop.set()
            with stream.changed:
                stream.changed.notify_all()
            worker.join(3)
        assert not worker.is_alive()


def check_late_merge():
    from unittest.mock import patch
    entered, finish = threading.Event(), threading.Event()
    stream = Live(SimpleNamespace(groups={}))
    gray = np.zeros((24, 24), dtype=np.uint8)
    def observation(seq):
        return Observation(seq, time.monotonic(), gray, dict(side='U', points=[], trace={}))
    first = observation(501)
    def delayed(quick, refined, groups):
        if quick is first:
            entered.set()
            assert finish.wait(3)
        return observation(quick.seq)
    with stream.changed:
        stream.anchors.append(first)
        stream.pending_merge = (stream.generation, first, None, frozenset(), first)
    with patch('live.combine', delayed):
        worker = threading.Thread(target=stream.reconcile)
        worker.start()
        try:
            assert entered.wait(3)
            fresh = observation(1)
            with stream.changed:
                stream.reset_scene()
                stream.anchors.append(fresh)
                stream.pending_merge = (stream.generation, fresh, None, frozenset(), fresh)
                stream.changed.notify_all()
            finish.set()
            with stream.changed:
                assert stream.changed.wait_for(lambda: bool(stream.timings['merge_ms']), 3)
                assert [a.seq for a in stream.anchors] == [1]
                assert stream.pending == stream.generation
        finally:
            finish.set()
            stream.stop.set()
            with stream.changed:
                stream.changed.notify_all()
            worker.join(3)
        assert not worker.is_alive()


if __name__ == '__main__':
    run_test()
    check_incremental()
    check_late_merge()
    print('Passed stream reset, stale native result and supported same-frame update checks.')
