"""Serve the frozen v8 weights and rules using the station's shared camera."""
import hashlib
import json
import os
import threading
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from evaluate_trial import live, make_model
from v8_live_presence import PresenceLive, PresenceRoutes
from inspection_progress import Collector, Progress
from inspection_web import InspectionRoutes, preview_script
from jaw_recovery import JAW_REVISION, JawRecovery


ROOT = Path(__file__).resolve().parent
VERSION = 'v8-hard-angle-fp32'


class StationLocator:
    def __init__(self, model):
        self.model = model
        self.groups = model.groups
        self.backend = model.backend
        self.jaws = JawRecovery()
        self.jaw_anchor = None

    def prepare(self, seq, stamp, native, *, continuous=False):
        work = self.model.prepare(seq, stamp, native, continuous=continuous)
        observation = work.quick
        output = self.jaws.recover(native, observation.output, observation.gray)
        if continuous:
            anchor = self.jaw_anchor
            if output.get('jaw_only'):
                self.jaw_anchor = replace(observation, output=output)
            elif anchor and output['side'] == 'U' and seq > anchor.seq and 0 < stamp-anchor.stamp <= .40:
                # Always compare to the last independently identified face. A
                # reconfirmation never extends the anchor's lifetime or counts as
                # a second independent observation in the workpiece checklist.
                points = live.verified_transfer(anchor.gray, observation.gray, anchor.output['points'], stationary=True)
                if sum(p['id'][1:] not in ('01', '02') for p in points) >= 3:
                    verified = [dict(p, origin_seq=anchor.seq, method='jaw-reconfirmed') for p in points]
                    trace = {p['id']: dict(stage='shown', method=p['method']) for p in verified}
                    output = dict(output, side=anchor.output['side'], points=verified, trace=trace, jaw_only=True)
            else:
                self.jaw_anchor = None
        else:
            self.jaw_anchor = None
        if output is not observation.output:
            # The frozen locator keeps its own pixel reference for the whole arm.
            # A local jaw observation must not seed a later body-side decision.
            work.quick = replace(observation, output=output)
            if output['jaw_only']:
                work.missing = frozenset()
            else:
                work.missing = work.missing.difference(p['id'] for p in output['points'])
        return work

    def capture_full(self, native):
        return self.jaws.recover(native, self.model.capture_full(native))


def station_model():
    model = make_model('both')
    if os.environ.get('SOARM_JAW_RECOVERY', '1') == '0':
        return model
    combine_v8 = live.combine

    def combine(quick, refined, groups):
        if quick.output.get('jaw_only'):
            return quick
        if refined and refined.output.get('jaw_only'):
            if quick.seq == refined.seq and quick.output['side'] == 'U':
                return refined
            return quick
        return combine_v8(quick, refined, groups)

    live.combine = combine
    return StationLocator(model)


def verify_release():
    frozen = json.loads((ROOT / 'frozen.json').read_text())
    selected = json.loads((ROOT / 'selection.json').read_text())
    if selected['sha256'] != frozen['weights']:
        raise ValueError('Selected and frozen weights differ')
    expected = {**frozen['files'], 'best.pt': frozen['weights'],
                'pose-fp32.engine': selected['engine_sha256']}
    for name, digest in expected.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected release file: {name}')
    if json.loads((ROOT / 'radius.json').read_text())['chosen'] != frozen['radius']:
        raise ValueError('Unexpected hole refinement radius')
    return selected['engine_sha256']


class LocatorHandler(PresenceRoutes, live.Handler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/compare':
            self.send_response(302)
            self.send_header('Location', 'http://127.0.0.1:18782/compare')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        if path == '/status':
            status = self.server.stream.status()
            jaws = isinstance(self.server.stream.model, StationLocator)
            status.update(revision=VERSION, engine_sha256=self.server.engine_sha256,
                          jaw_recovery=jaws, jaw_revision=JAW_REVISION if jaws else None)
            return self.image_response('application/json', json.dumps(status).encode(), {})
        super().do_GET()


class Handler(InspectionRoutes, LocatorHandler):
    pass


def main():
    engine_sha256 = verify_release()
    cv2.setNumThreads(2)
    stream = PresenceLive(station_model())
    port = int(os.environ.get('SOARM_PORT', '18786'))
    state_dir = os.environ.get('SOARM_INSPECTION_STATE')
    with ThreadingHTTPServer(('127.0.0.1', port), Handler if state_dir else LocatorHandler) as server:
        server.stream = stream
        server.model_version = VERSION
        server.engine_sha256 = engine_sha256
        if state_dir:
            server.progress = Progress(state_dir)
            server.preview_script = preview_script(live.HERE / 'live.html')
            threading.Thread(target=Collector(server.progress).run, args=(stream,), daemon=True).start()
        for action in (stream.read, stream.quick, stream.refine, stream.render, stream.classify):
            threading.Thread(target=action, daemon=True).start()
        try:
            server.serve_forever()
        finally:
            stream.stop.set()


if __name__ == '__main__':
    main()
