from dataclasses import replace
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

import inspection_debug_web as web
import right27_inspection as core
import right_inspection as base
import screw_validation


class FixtureCamera:
    def __init__(self, frame):
        self.frame = frame
        self.starts = time.monotonic()
        self.online = True

    def snapshot(self):
        now = time.monotonic()
        return self.frame, int((now - self.starts) * 20), now, self.online, 20, ''

    def stop(self):
        self.online = False


class DebugInspectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        # Pin the same reference for the camera and debug session, even when the station has a newer active calibration.
        source = base.DEFAULT_DATA
        fixture = TemporaryDirectory()
        cls.addClassCleanup(fixture.cleanup)
        cls.data = Path(fixture.name)
        profile = core.load_profile(source)
        profile_path = source / core.PROFILE.name
        shutil.copy2(profile_path if profile_path.is_file() else core.PROFILE, cls.data / core.PROFILE.name)
        frame_path = cls.data / profile['reference']
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / profile['reference'], frame_path)
        cls.frame = base.read_image(frame_path)

    def test_trace_matches_uninstrumented_result_and_records_rim_threshold(self):
        engine = core.RightWallInspector(self.data)
        group = next(g['name'] for g, _ in engine.groups if any(h['id'] == 'R03' for h in g['holes']))
        before = engine.tracking_state()
        _, normal = engine.inspect(self.frame, force_group=group)
        engine.restore_tracking(before)
        trace = core.InspectionTrace(group, 'R03')
        _, observed = engine.inspect(self.frame, trace=trace, force_group=group)
        self.assertEqual(normal, observed)
        self.assertTrue(trace.attempts[-1]['accepted'])
        self.assertTrue(trace.coarse['candidates'])
        self.assertEqual(trace.attempts[-1]['mode'], 'wide')
        self.assertTrue(trace.rim['accepted'])
        self.assertEqual(len(trace.rim['points']), 64)
        np.testing.assert_array_equal(trace.rim['directions'], trace.rim['difference'] > 8)

        engine.restore_tracking(before)
        with_trial = core.InspectionTrace(group, 'R03')
        _, modified = engine.inspect(self.frame, trace=with_trial, force_group=group,
                                     settings=replace(core.DEFAULT_SETTINGS, rim_delta=40, rim_coverage=.95))
        np.testing.assert_array_equal(with_trial.rim['directions'], with_trial.rim['difference'] > 40)
        self.assertNotEqual(modified['R03'].center, observed['R03'].center)

    def test_overlay_tracks_small_motion_and_rejects_stale_positions(self):
        gray = np.random.default_rng(7).integers(0, 255, (180, 130), dtype=np.uint8)
        rows = {'R03': SimpleNamespace(center=(60., 90.), diameter=16.)}
        tracker = web.HoleOverlay(gray, rows)
        shift = lambda dx: cv2.warpAffine(gray, np.float32([[1, 0, dx], [0, 1, 0]]), (130, 180))
        self.assertEqual(tracker.positions(shift(2), rows), {'R03': (62., 90.)})
        self.assertEqual(tracker.positions(shift(16), rows), {})
        self.assertEqual(tracker.positions(np.zeros_like(gray), rows), {})

    def test_operator_defaults_to_trial_only_when_no_approved_classifier_exists(self):
        camera = FixtureCamera(self.frame)
        camera.online = False
        session = web.DebugSession(self.data, camera, 3, auto_trial=True)
        self.addCleanup(session.close)
        with session.lock:
            session.context.trial_models = {}
            session.context.trial_classifier = None
        self.assertFalse(session.state()['trial_default'])
        with session.lock:
            session.context.trial_models = {'R03': None}
        self.assertTrue(session.state()['trial_default'])
        with session.lock:
            session.context.approved = {'R03': None}
        self.assertFalse(session.state()['trial_default'])
        with session.lock:
            session.context.approved.clear()
            session.context.classifier = SimpleNamespace(thresholds={'R03': (.1, .9)})
        self.assertFalse(session.state()['trial_default'])

    def test_qualification_requires_both_classes_and_no_conflicting_decisions(self):
        self.assertTrue(screw_validation.qualifies({'installed': {'installed': 19, 'review': 1},
                                                    'missing': {'missing': 9, 'review': 1}}))
        self.assertFalse(screw_validation.qualifies({'installed': {'installed': 20}, 'missing': {}}))
        self.assertFalse(screw_validation.qualifies({'installed': {'installed': 20, 'missing': 1},
                                                     'missing': {'missing': 10}}))
        self.assertFalse(screw_validation.qualifies({'installed': {'installed': 20},
                                                     'missing': {'missing': 10, 'installed': 1}}))

    def test_approved_model_is_version_bound_and_needs_three_fresh_observations(self):
        active = {'version': 'reference-1', 'profile': {'groups': [{'holes': [{'id': 'R20', 'state': 'required'}]}]}}
        train = {label: [[offset + n * .001] * base.FEATURE_SIZE for n in range(5)]
                 for label, offset in [('installed', .11), ('missing', .50)]}
        validation = {'installed': {'installed': 5}, 'missing': {'missing': 5}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base.write_json(screw_validation.model_path(root), {'profile': screw_validation.identity(active),
                            'holes': {'R20': {'training': train, 'validation': validation}}})
            model = screw_validation.load(root, active)['R20']
            self.assertFalse(screw_validation.load(root, dict(active, version='reference-2')))
            for label in train:
                observation = {'center': (1., 2.), 'features': train[label][0]}
                self.assertEqual(screw_validation.held_out_result([observation] * 3, model), label)
                self.assertEqual(screw_validation.held_out_result([observation] * 2, model), 'review')

    def test_historical_anchor_trace_survives_failed_localization(self):
        path = Path(os.environ.get('SOARM_REGRESSION_FRAME',
                                   base.DEFAULT_DATA / 'runs/20261119-091644-0ac261/frame-3.png'))
        if not path.exists():
            self.skipTest('历史失败原图不在此机器')
        frame = base.upright(base.read_image(path))
        occluded = frame.copy()
        occluded[280:660, 600:1090] = 0
        engine = core.RightWallInspector(self.data)
        group = engine.groups[1][0]['name']
        trace = core.InspectionTrace(group, 'R03')
        _, rows = engine.inspect(occluded, force_group=group, trace=trace)
        self.assertIsNone(rows['R03'].center)
        self.assertIsNotNone(trace.coarse)
        self.assertEqual(trace.rim, {})

    def test_http_live_freeze_ab_selection_reacquire_and_disconnect(self):
        camera = FixtureCamera(self.frame)
        session = web.DebugSession(self.data, camera, 3)
        server = web.ThreadingHTTPServer(('127.0.0.1', 0), web.Handler)
        server.session = session
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        local = f'http://127.0.0.1:{server.server_port}'
        self.addCleanup(session.close)
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)

        for endpoint, title, page, link in (
                ('/', 'SOARM 螺丝检测', 'inspection', '/debug/'),
                ('/debug/', 'SOARM 孔位调试台', 'debug', '/')):
            with urlopen(local + endpoint, timeout=3) as response:
                html = response.read().decode()
            self.assertIn(f'<title>{title}</title>', html)
            self.assertIn(f'data-page="{page}"', html)
            self.assertIn(f'href="{link}"', html)
            self.assertIn('id="reference-toggle"', html)

        command = [sys.executable, web.__file__, '--port', str(server.server_port)]
        existing = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertEqual(existing.returncode, 0, existing.stderr)
        self.assertIn(local, existing.stdout)
        custom = subprocess.run([*command, '--fps', '2'], capture_output=True, text=True, timeout=10)
        self.assertEqual(custom.returncode, 1)
        self.assertIn('使用其他 --port', custom.stderr)

        def request(path, data=None):
            request = Request(local + path) if data is None else Request(
                local + path, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=3) as response:
                return json.load(response)

        with urlopen(local + '/api/inspection-preview', timeout=3) as stream:
            for _ in range(35):
                seq, metadata_size, jpeg_size = web.INSPECTION_HEADER.unpack(stream.read(16))
                metadata = json.loads(stream.read(metadata_size))
                self.assertEqual(stream.read(jpeg_size)[:2], b'\xff\xd8')
                if metadata['analysis'] is not None and any(row['center'] for row in metadata['rows']):
                    self.assertLessEqual(metadata['analysis'], seq)
                    self.assertTrue(all(row['status'] == 'review' for row in metadata['rows']))
                    break
            else:
                self.fail('直播流没有收到带定位的帧')

        scan = request('/api/control', {'action': 'scan', 'hole': 'R03'})
        self.assertEqual(scan['hole'], 'R03')
        self.assertGreater(scan['revision'], 0)

        def wait(test):
            end = time.monotonic() + 9
            while time.monotonic() < end:
                state = request('/api/state')
                if test(state):
                    return state
                time.sleep(.04)
            self.fail('调试状态超时')

        def view(state, stage):
            return request(f'/api/view?id={state["view"]}&stage={stage}')

        live = wait(lambda s: s['view'] is not None)
        summary = view(live, 'summary')
        result = summary['variants']['live']
        self.assertNotIn('stages', result)
        self.assertEqual(summary['face'], 'R')
        self.assertTrue(all(row['screw_method'] == 'visual_trial' and 'screw_status' in row
                            for row in result['rows']))
        with urlopen(local + result['preview']['src'], timeout=3) as image:
            self.assertTrue(image.read().startswith(b'\xff\xd8'))
        operator = view(live, 'summary&style=inspection')
        self.assertEqual(operator['seq'], summary['seq'])
        self.assertEqual(operator['variants']['live']['rows'], result['rows'])
        operator_image = operator['variants']['live']['preview']['src']
        self.assertIn('style=inspection', operator_image)
        with urlopen(local + operator_image, timeout=3) as image:
            self.assertTrue(image.read().startswith(b'\xff\xd8'))
        pipeline = view(live, 'pipeline')
        self.assertEqual(pipeline['id'], live['view'])
        stages = pipeline['variants']['live']['stages']
        self.assertEqual(tuple(stages), web.PIPELINE_STAGES)
        retained_image = stages['input']['images'][0]['src']
        wait(lambda s: s['view'] is not None and s['view'] >= live['view'] + 4)
        with urlopen(local + retained_image, timeout=3) as image:
            self.assertTrue(image.read().startswith(b'\xff\xd8'))
        with self.assertRaises(HTTPError) as expired:
            request('/api/control', {'action': 'freeze', 'seq': -100})
        self.assertEqual(expired.exception.code, 400)
        self.assertEqual(request('/api/state')['mode'], 'live')
        with urlopen(local + '/api/preview', timeout=3) as stream:
            for _ in range(10):
                seq, size = web.HEADER.unpack(stream.read(web.HEADER.size))
                jpeg = stream.read(size)
                if seq > pipeline['seq']:
                    break
        self.assertGreater(seq, pipeline['seq'])
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        frozen = request('/api/control', {'action': 'freeze', 'seq': seq})
        self.assertEqual(frozen['frozen_seq'], seq)
        with urlopen(f'{local}/api/frozen-preview?seq={seq}', timeout=3) as image:
            self.assertEqual(image.read(), jpeg)
        request('/api/control', {'action': 'reacquire', 'enabled': True})
        frozen = wait(lambda s: s['mode'] == 'frozen' and s['view'] is not None)
        with self.assertRaises(HTTPError) as stale_image:
            urlopen(local + retained_image, timeout=3)
        self.assertEqual(stale_image.exception.code, 410)
        combined = view(frozen, 'pipeline')
        self.assertEqual(combined['seq'], seq)
        for key in ('A', 'B'):
            self.assertEqual(tuple(combined['variants'][key]['stages']), web.PIPELINE_STAGES)
        for stage in ('input', 'anchors', 'fit', 'rim', 'result'):
            frames = view(frozen, stage)
            a, b = frames['variants'].values()
            self.assertEqual(frames['seq'], seq)
            self.assertEqual(a['rows'], b['rows'])
            self.assertEqual(a['facts'], b['facts'])
            self.assertEqual(combined['variants']['A']['stages'][stage]['images'], a['images'])
            self.assertTrue(a['images'])
            self.assertTrue(a['images'][0]['src'].startswith('/api/image?'))
            with urlopen(local + a['images'][0]['src'], timeout=3) as image:
                self.assertTrue(image.headers.get_content_type().startswith('image/'))
                self.assertTrue(image.read())
        request('/api/control', {'action': 'tune', 'settings': {'rim_delta': 40, 'rim_coverage': .95}})
        trial = wait(lambda s: s['view'] is not None)
        traces = view(trial, 'rim')['variants']
        self.assertNotEqual(traces['A']['rows'], traces['B']['rows'])
        self.assertNotEqual(traces['A']['samples'], traces['B']['samples'])
        with self.assertRaises(HTTPError) as invalid:
            request('/api/control', {'action': 'tune', 'settings': {'rim_delta': 100}})
        self.assertEqual(invalid.exception.code, 400)
        request('/api/control', {'action': 'select', 'hole': 'R20'})
        selected = wait(lambda s: s['hole'] == 'R20' and s['view'] is not None)
        self.assertEqual(view(selected, 'result')['seq'], seq)
        with urlopen(local + '/api/preview', timeout=3) as stream:
            previous, size = web.HEADER.unpack(stream.read(web.HEADER.size))
            stream.read(size)
            camera.online = False
            wait(lambda s: not s['available'] and s['view'] is not None)
            with urlopen(f'{local}/api/frozen-preview?seq={seq}', timeout=3) as image:
                self.assertEqual(image.read(), jpeg)
            stream.read()  # The stalled stream ends so a client can reconnect.
        self.assertEqual(request('/api/preview-info')['buffered'], 0)
        request('/api/control', {'action': 'resume'})
        wait(lambda s: s['mode'] == 'live' and s['view'] is None)
        camera.online = True
        with urlopen(local + '/api/preview', timeout=3) as stream:
            newer, _ = web.HEADER.unpack(stream.read(web.HEADER.size))
            self.assertGreater(newer, previous)
        after = wait(lambda s: s['mode'] == 'live' and s['view'] is not None)
        self.assertGreater(view(after, 'result')['seq'], seq)

    def test_preview_retains_only_recent_frames_and_skips_to_latest(self):
        camera = FixtureCamera(self.frame)
        preview = web.LivePreview(camera)
        self.addCleanup(preview.close)
        first = preview.next_frame(-1)
        self.assertIsNotNone(first)
        deadline = time.monotonic() + 4
        while preview.stats()['encoded'] <= 17 and time.monotonic() < deadline:
            time.sleep(.025)
        newest = preview.next_frame(first.seq)
        self.assertGreater(newest.seq - first.seq, 16)
        self.assertEqual(preview.stats()['buffered'], 16)
        self.assertIsNone(preview.find(first.seq))
        self.assertIs(newest.raw, self.frame)


if __name__ == '__main__':
    unittest.main()
