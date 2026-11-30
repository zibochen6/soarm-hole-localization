"""Completion, reopening and handoff of a pilot workpiece with audited operator evidence."""
import sqlite3
import tempfile
import time
import unittest

from continuous_inspection import ALL, ContinuousProgress
from inspection_progress import CATALOG, Conflict
from test_continuous_inspection import StationFixture


class TrialManualPass(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.camera = StationFixture(self.directory, lambda path: ContinuousProgress(path, binary_pilot=True))
        self.store = self.camera.store
        self.addCleanup(self.store.db.close)
        self.store.configure(dict.fromkeys(ALL, 'test-model'), True)
        self.camera.feed('R', 5)

    def classify(self, side, votes):
        for _ in range(5):
            f = self.camera
            f.seq += 1
            f.clock += .15
            self.store.arrived(f.stream, f.seq, f.clock, side, False)
            rows = [(hole, 'test-model', vote, f.patch) for hole, vote in votes.items()]
            self.store.record(self.store.token(f.stream, f.clock), f.stream, f.seq, f.clock, side, rows,
                              dict.fromkeys(votes, {'confidence': .98}))

    def request(self, action, hole):
        body = dict(action=action, mode='binary_pilot', piece=self.store.piece_id(),
                    revision=self.store.state['revision'], hole=hole, hole_version=self.store.hole_version(hole))
        if action == 'confirm_installed':
            body['evidence'] = dict(kind='photo', photo=self.store.effective()[hole]['photo'])
        return body

    def test_manual_last_vote_passes_in_response_and_handoff_is_empty(self):
        self.classify('L', dict.fromkeys(CATALOG['L'], 'installed'))
        self.classify('R', {h: 'missing' if h == 'R17' else 'installed' for h in CATALOG['R']})
        command = self.request('confirm_installed', 'R17')
        original = self.store.effective()['R17'].copy()
        result = self.store.change(command)
        self.assertEqual(result['workflow']['phase'], 'passed')
        self.assertFalse(result['workflow']['released'])
        self.assertEqual(result['manual']['R17']['photo'], original['photo'])
        self.assertEqual(result['machine']['R17'], original)
        self.assertEqual(self.store.change(command)['piece']['revision'], result['piece']['revision'])
        self.classify('R', {'R17': 'missing'})
        self.assertEqual(self.store.phase, 'passed')
        self.camera.feed('R', 6, visible=False, empty=True)
        self.assertEqual(self.store.phase, 'await_entry')
        new = self.camera.feed('L', 6)
        self.assertEqual((new['piece']['id'], new['workflow']['phase'], new['manual'], new['machine']),
                         (2, 'inspecting', {}, {}))
        self.assertTrue(self.store.evidence(1, 'R17', original['photo']))

    def test_manual_first_waits_for_remaining_holes_and_recheck_withdraws_pass(self):
        self.classify('R', {h: 'missing' if h == 'R17' else 'installed' for h in CATALOG['R']})
        command = self.request('confirm_installed', 'R17')
        self.assertEqual(self.store.change(command)['workflow']['phase'], 'inspecting')
        self.classify('L', dict.fromkeys(CATALOG['L'], 'installed'))
        self.assertEqual(self.store.phase, 'passed')
        result = self.store.change(self.request('recheck_hole', 'R17'))
        self.assertEqual((result['workflow']['phase'], result['manual']), ('inspecting', {}))
        self.assertEqual(self.store.change(command)['workflow']['phase'], 'inspecting')
        with self.assertRaises(Conflict):
            self.store.change({**command, 'hole_version': self.store.hole_version('R17')})

    def test_failed_save_never_publishes_pass(self):
        self.classify('L', dict.fromkeys(CATALOG['L'], 'installed'))
        self.classify('R', {h: 'missing' if h == 'R17' else 'installed' for h in CATALOG['R']})
        command = self.request('confirm_installed', 'R17')
        self.store.db.execute("CREATE TEMP TRIGGER fail_receipt BEFORE INSERT ON hole_action_receipts "
                              "BEGIN SELECT RAISE(ABORT,'receipt unavailable'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.change(command)
        self.assertEqual((self.store.phase, self.store.manual), ('inspecting', {}))
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM cycle_events WHERE phase='passed'").fetchone()[0], 0)
        self.store.db.execute('DROP TRIGGER fail_receipt')
        self.assertEqual(self.store.change(command)['workflow']['phase'], 'passed')

    def test_completed_ledger_waits_for_identity_then_passes_without_another_vote(self):
        self.classify('L', dict.fromkeys(CATALOG['L'], 'installed'))
        self.classify('R', {h: 'missing' if h == 'R17' else 'installed' for h in CATALOG['R']})
        self.store.change(self.request('confirm_installed', 'R17'))
        # Simulate the previous version's persisted 52 machine + 1 manual record.
        self.store.db.execute("UPDATE cycles SET phase='inspecting' WHERE piece=1")
        self.store.db.commit()
        reopened = ContinuousProgress(self.directory, binary_pilot=True)
        self.addCleanup(reopened.db.close)
        reopened.configure(dict.fromkeys(ALL, 'test-model'), True)
        reopened.interrupt('after-restart')
        self.assertEqual(reopened.phase, 'identity_hold')
        self.assertFalse(reopened.arrived('after-restart', 1, time.monotonic(), 'R', False))
        req = dict(action='confirm_same_piece', mode='binary_pilot', piece=1, revision=reopened.state['revision'])
        self.assertEqual(reopened.change(req)['workflow']['phase'], 'passed')
        reopened.configure({}, False)
        self.assertEqual(reopened.phase, 'inspecting')


if __name__ == '__main__':
    unittest.main()
