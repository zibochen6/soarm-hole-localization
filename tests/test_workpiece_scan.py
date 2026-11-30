"""Exercise the scan workflow with isolated data and simulated operator labels."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from inspection_debug_web import Capture, DebugSession, Handler
from inspection_references import ReferenceConflict
import right27_inspection as core
import right_inspection as base
from test_inspection_debug_web import FixtureCamera
from workpiece_scan import HOLES, WorkpieceStore


class ScanWorkflowTest(unittest.TestCase):
    def test_workpiece_http_flow(self):
        cv2.setNumThreads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profile = core.load_profile(base.DEFAULT_DATA)
            for group in profile['groups']:
                for hole in group['holes']:
                    hole['state'] = 'required'
            reference = root / profile['reference']
            reference.parent.mkdir(parents=True)
            copyfile(base.DEFAULT_DATA / profile['reference'], reference)
            active = dict(version='scan-test', profile=profile)
            base.write_json(root / 'view-references' / 'R.json', dict(active=active))
            frame = base.read_image(reference)
            camera = FixtureCamera(frame)
            session = DebugSession(root, camera, 6, auto_trial=True)
            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            server.session = session
            runner = Thread(target=server.serve_forever, daemon=True)
            runner.start()
            address = f'http://127.0.0.1:{server.server_port}'

            def request(path='/api/state', data=None, binary=False):
                req = Request(address + path) if data is None else Request(
                    address + path, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
                with urlopen(req, timeout=4) as response:
                    return response.read() if binary else json.load(response)

            def post(action, piece=None, **fields):
                return request('/api/scan', dict(action=action, piece=piece, **fields))

            def eventually(operation):
                deadline = time.monotonic() + 12
                while time.monotonic() < deadline:
                    result = operation()
                    if result:
                        return result
                    time.sleep(.08)
                self.fail('没有收到预期的定位或状态更新')

            def capture(number, piece):
                def attempt():
                    try:
                        return post('capture', piece, hole=number)
                    except HTTPError as error:
                        if error.code != 410:
                            raise
                return eventually(attempt)

            def confirm(number, piece, label):
                evidence = capture(number, piece)
                return post('confirm', piece, hole=number, token=evidence['token'], status=label)['workpiece']

            try:
                self.assertIsNone(request()['workpiece'])
                current = post('start')['workpiece']
                piece = current['id']
                self.assertEqual(current['installed'], 0)
                evidence = capture('R03', piece)
                token = evidence['token']
                png = request('/api/scan-image?token=' + token, binary=True)
                self.assertTrue(png.startswith(b'\x89PNG'))
                with self.assertRaises(HTTPError) as foreign:
                    post('confirm', piece, hole='R04', token=token, status='installed')
                self.assertEqual(foreign.exception.code, 410)
                current = post('confirm', piece, hole='R03', token=token, status='installed')['workpiece']
                self.assertEqual(current['installed'], 1)
                with self.assertRaises(HTTPError):
                    post('confirm', piece, hole='R03', token=token, status='installed')

                camera.frame = np.zeros_like(frame)
                eventually(lambda: session.current and session.current.variants['live'].located == 0)
                self.assertEqual(request()['workpiece']['holes']['R03']['status'], 'installed')
                camera.online = False
                eventually(lambda: not request()['available'])
                self.assertEqual(request()['workpiece']['installed'], 1)
                camera.frame = frame
                camera.online = True
                eventually(lambda: request()['available'])
                current = confirm('R04', piece, 'missing')
                self.assertEqual(current['holes']['R04']['status'], 'missing')

                # The two browser actions above exercised image capture. Seed the
                # other simulated operator decisions to exercise the final gate.
                remaining = [(hole, None, 'installed', 'operator', 1, png)
                             for hole in HOLES if hole not in ('R03', 'R04')]
                store = WorkpieceStore(root)
                store.record(piece, active['version'], remaining)
                self.assertEqual(store.current()['installed'], 26)
                self.assertEqual(store.current()['status'], 'scanning')
                current = confirm('R04', piece, 'installed')
                self.assertEqual(current['status'], 'passed')
                self.assertEqual(current['installed'], 27)
                self.assertTrue(current['passed_at'])
                changed = post('recheck', piece, hole='R04', event=current['holes']['R04']['event'])['workpiece']
                self.assertEqual(changed['installed'], 26)
                self.assertEqual(changed['holes']['R04']['status'], 'pending')
                with self.assertRaises(HTTPError) as stale:
                    post('recheck', piece, hole='R04', event=current['holes']['R04']['event'])
                self.assertEqual(stale.exception.code, 409)
                self.assertEqual(confirm('R04', piece, 'installed')['status'], 'passed')

                session.close()
                session = DebugSession(root, FixtureCamera(frame), 6)
                server.session = session
                self.assertEqual(request()['workpiece']['status'], 'passed')
                replacement_ref = dict(active, version='next-reference')
                with session.references.lock, session.lock:
                    session.references.write('R', dict(active=replacement_ref, previous=active))
                    session.change_context(session.load_context('R'))
                old = request()['workpiece']
                self.assertTrue(old['paused'])
                self.assertEqual(old['installed'], 27)
                with self.assertRaises(HTTPError) as paused:
                    post('recheck', piece, hole='R04', event=old['holes']['R04']['event'])
                self.assertEqual(paused.exception.code, 409)
                replacement = post('start', piece)['workpiece']
                self.assertNotEqual(replacement['id'], piece)
                self.assertEqual(replacement['installed'], 0)
                with self.assertRaises(ReferenceConflict):
                    store.record(piece, active['version'], [])
            finally:
                server.shutdown()
                runner.join(3)
                server.server_close()
                session.close()

    def test_automatic_accumulation_ignores_trial_and_records_only_one_conflict(self):
        with TemporaryDirectory() as directory:
            store = WorkpieceStore(Path(directory))
            current = store.start(None, 'profile')
            store.record(current['id'], 'profile', [
                ('R03', None, 'installed', 'operator', 1, b'image'),
                ('R04', None, 'installed', 'operator', 1, b'image'),
            ])
            fake = SimpleNamespace(workpieces=store, piece_started=0, scan_storage_error=False,
                                   encode_evidence=DebugSession.encode_evidence)
            context = SimpleNamespace(face='R', version='profile')
            fake.repair_events = set()
            fake.recipe = SimpleNamespace(ready=True, mapping={'R': {n: n for n in HOLES}}, version='profile')
            at = time.monotonic()
            capture = Capture(np.zeros((*base.RAW_SIZE[::-1], 3), dtype=np.uint8), 7, at, ())
            row = SimpleNamespace(center=(40, 40), appearance_center=(40, 40), diameter=22,
                                  configured='required')
            details = {hole: dict(status='missing', vote=vote, score=.07, evidence_at=at, fresh=vote == 'missing')
                       for hole, vote in [('R03', 'missing'), ('R04', 'review')]}
            variant = SimpleNamespace(settings=core.DEFAULT_SETTINGS, classification={}, trial=details,
                                      approved=frozenset(details), rows=dict.fromkeys(details, row))
            with patch('inspection_debug_web.classification.roi', return_value=(capture.frame, {}, '')):
                DebugSession.accumulate_formal(fake, capture, variant, context)
                self.assertEqual(store.current()['installed'], 2)
                variant.classification = details
                DebugSession.accumulate_formal(fake, capture, variant, context)
                snapshot = store.current()
                self.assertEqual(snapshot['holes']['R03']['status'], 'conflict')
                self.assertEqual(snapshot['holes']['R04']['status'], 'installed')
                DebugSession.accumulate_formal(fake, capture, variant, context)
                self.assertEqual(store.current(), snapshot)
