from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

import inspection_debug_web as web
import inspection_references as refs
import right27_inspection as core
import right_inspection as base
from test_inspection_debug_web import FixtureCamera


class MultiFaceReferencesTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / 'references').symlink_to(base.DEFAULT_DATA / 'references')
        self.profile = core.load_profile(self.root)
        self.frame = base.read_image(self.root / self.profile['reference'])
        self.camera = FixtureCamera(self.frame)
        self.session = web.DebugSession(self.root, self.camera, 3)
        self.server = web.ThreadingHTTPServer(('127.0.0.1', 0), web.Handler)
        self.server.session = self.session
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.session.close)
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.server.shutdown)
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def request(self, path, data=None, image=False):
        request = Request(self.url + path) if data is None else Request(
            self.url + path, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=8) as response:
            return response.read() if image else json.load(response)

    def wait(self, predicate):
        end = time.monotonic() + 7
        while time.monotonic() < end:
            state = self.request('/api/state')
            if predicate(state):
                return state
            time.sleep(.03)
        self.fail(f'状态超时：{state}')

    def capture(self, face, version=None):
        with urlopen(self.url + '/api/preview', timeout=4) as stream:
            seq, size = web.HEADER.unpack(stream.read(web.HEADER.size))
            stream.read(size)
        response = self.request('/api/references', dict(action='capture', face=face, version=version, seq=seq))
        self.assertEqual(response['draft']['seq'], seq)
        return response['draft']

    def marks(self, draft, face):
        # Reuse the real right-wall fixture's known good geometry with a different face's
        # numbering to exercise generalization independently from physical setup.
        marks = deepcopy(draft['marks'])
        geometry = self.profile['groups'][1]
        marks[0]['anchors'] = [dict(anchor, confirmed=True) for anchor in geometry['anchors']]
        hole = geometry['holes'][0]
        marks[0]['holes'] = [dict(id=f'{face}01', center=hole['center'], size=hole['size'],
                                  state='required', confirmed=True)]
        return marks

    def test_four_faces_capture_publish_switch_and_freeze(self):
        catalog = self.request('/api/references')['faces']
        self.assertEqual({f['id']: f['total'] for f in catalog}, {'L': 22, 'R': 27, 'T': 6, 'B': 6})
        self.assertEqual(self.request('/api/state')['profile_version'], 'builtin-right')
        right = self.capture('R')
        self.assertTrue(next(h for g in right['marks'] for h in g['holes'] if h['id'] == 'R03'))
        self.assertTrue(all(not h['confirmed'] for g in right['marks'] for h in g['holes']))
        for face in ('L', 'T', 'B'):
            self.request('/api/control', dict(action='face', face=face))
            initial = self.request('/api/state')
            self.assertEqual(initial['face'], face)
            self.assertIsNone(initial['view'])
            self.assertEqual(initial['covered'], [])
            draft = self.capture(face)
            photo = self.request(f"/api/reference-image?face={face}&version={draft['version']}", image=True)
            decoded = cv2.imdecode(np.frombuffer(photo, dtype=np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded, base.upright(self.frame))
            marks = self.marks(draft, face)
            completed = self.request('/api/references', dict(action='activate', face=face,
                                     version=draft['version'], marks=marks))
            self.assertEqual(completed['face']['covered'], 1)
            self.assertIsNone(completed['draft'])
            result = self.wait(lambda s: s['view'] is not None)
            pipeline = self.request(f"/api/view?stage=pipeline&id={result['view']}")
            self.assertEqual((pipeline['face'], pipeline['profile_version']),
                             (face, completed['face']['active']))
            row, = pipeline['variants']['live']['rows']
            self.assertEqual((row['id'], row['configured']), (face+'01', 'required'))
            self.assertIsNotNone(row['center'])
            self.assertIn(row['screw_status'], ('review', 'installed', 'missing'))
            persisted = refs.ReferenceStore(self.root).active(face)
            self.assertEqual(persisted['version'], completed['face']['active'])
        old_view = result['view']
        self.request('/api/control', dict(action='freeze', view=old_view))
        self.wait(lambda s: s['mode'] == 'frozen' and s['view'] is not None)
        with self.assertRaises(HTTPError) as switch:
            self.request('/api/control', dict(action='face', face='R'))
        self.assertEqual(switch.exception.code, 409)
        with self.assertRaises(HTTPError) as capture:
            self.request('/api/references', dict(action='capture', face='L', seq=1))
        self.assertEqual(capture.exception.code, 409)
        self.request('/api/control', dict(action='resume'))
        self.request('/api/control', dict(action='face', face='R'))
        with self.assertRaises(HTTPError) as obsolete:
            self.request(f'/api/view?id={old_view}&stage=pipeline')
        self.assertEqual(obsolete.exception.code, 410)
        self.assertEqual(self.request('/api/state')['profile_version'], 'builtin-right')

    def test_draft_conflict_failure_and_storage_rollback(self):
        draft = self.capture('L')
        with self.assertRaises(HTTPError) as bad:
            self.request('/api/references', dict(action='activate', face='L',
                         version=draft['version'], marks=draft['marks']))
        saved = json.load(bad.exception)['draft']
        self.assertEqual(bad.exception.code, 400)
        self.assertEqual(self.request('/api/references?face=L')['draft'], saved)
        with self.assertRaises(HTTPError) as conflict:
            self.request('/api/references', dict(action='save', face='L',
                         version=draft['version'], marks=draft['marks']))
        self.assertEqual(conflict.exception.code, 409)
        complete = self.request('/api/references', dict(action='activate', face='L',
                                version=saved['version'], marks=self.marks(saved, 'L')))
        edited = self.request('/api/references', dict(action='edit', face='L'))['draft']
        with patch.object(base, 'write_json', side_effect=OSError('simulated storage error')):
            with self.assertRaises(HTTPError) as storage:
                self.request('/api/references', dict(action='activate', face='L',
                             version=edited['version'], marks=edited['marks']))
            self.assertEqual(storage.exception.code, 500)
        self.assertEqual(self.request('/api/references?face=L')['face']['active'], complete['face']['active'])
        self.camera.online = False
        self.wait(lambda s: not s['available'])
        with self.assertRaises(HTTPError) as expired:
            self.request('/api/references', dict(action='capture', face='B', seq=1))
        self.assertEqual(expired.exception.code, 410)
        self.assertIsNone(self.request('/api/references?face=B')['draft'])
