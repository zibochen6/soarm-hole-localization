"""Serve the frozen v8 weights and rules using the station's shared camera."""
import hashlib
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from evaluate_trial import live, make_model
from v8_live_presence import PresenceLive, PresenceRoutes
from inspection_progress import Collector, Progress
from inspection_web import InspectionRoutes, preview_script


ROOT = Path(__file__).resolve().parent
VERSION = 'v8-hard-angle-fp32'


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
            status.update(revision=VERSION, engine_sha256=self.server.engine_sha256)
            return self.image_response('application/json', json.dumps(status).encode(), {})
        super().do_GET()


class Handler(InspectionRoutes, LocatorHandler):
    pass


def main():
    engine_sha256 = verify_release()
    cv2.setNumThreads(2)
    stream = PresenceLive(make_model('both'))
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
