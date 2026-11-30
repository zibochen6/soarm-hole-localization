import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from binary_trial import BinaryTrial
from v8_presence import ELIGIBLE, VERSION


class FieldTrialVotesTests(unittest.TestCase):
    def test_only_pinned_pilot_can_vote_and_quality_still_applies(self):
        with tempfile.TemporaryDirectory() as tmp, patch('cv2.dnn.readNetFromONNX'):
            root = Path(tmp)
            (root / 'model.onnx').write_bytes(b'test graph')
            config = dict(head='per_hole_residual', holes=ELIGIBLE, locator=VERSION,
                          classes=['missing', 'installed'], input=[3, 96, 96], review_below=.8,
                          preprocessing='presence_pixels.cnn_inputs', research_only=True,
                          review_only_holes=ELIGIBLE, sha256=hashlib.sha256(b'test graph').hexdigest())
            cfg = root / 'model.json'
            cfg.write_text(json.dumps(config))
            state = root / 'state'
            (state / 'binary-pilot').mkdir(parents=True)
            marker = state / 'binary-pilot' / 'trial-config.sha256'
            mode = state / 'station-mode'
            blob = np.zeros((30, 30, 3), np.uint8)

            def observe(trial, score=.95, crop_reason='', view_reason=''):
                holes = {'R22': dict(reason=crop_reason)}
                patches = {'R22': blob}
                with patch('binary_trial.native_patches', return_value=(holes, patches)), \
                        patch.object(trial, 'probabilities', return_value=[[1-score, score]]), \
                        patch.object(trial.views, 'reason', return_value=view_reason):
                    result, patches = trial.predict(blob, blob[..., 0], [], 'R')
                    return trial.observations(result, patches)[0][2]

            with patch.dict(os.environ, SOARM_INSPECTION_STATE=str(state)):
                mode.write_text('binary-pilot\n')
                default = BinaryTrial(root)
                self.assertEqual(observe(default), 'unclear')
                marker.write_text(hashlib.sha256(cfg.read_bytes()).hexdigest() + '\n')
                trial = BinaryTrial(root)
                self.assertEqual(observe(trial), 'installed')
                self.assertEqual(observe(trial, .03), 'missing')
                self.assertEqual(observe(trial, .75), 'unclear')
                self.assertEqual(observe(trial, crop_reason='孔口模糊'), 'unclear')
                self.assertEqual(observe(trial, view_reason='只看见孔壁'), 'unclear')
                self.assertNotEqual(trial.version, default.version)
                self.assertEqual(trial.config['review_only_holes'], list(ELIGIBLE))
                mode.write_text('formal\n')
                formal = BinaryTrial(root)
                self.assertEqual(formal.version, default.version)
                self.assertEqual(observe(formal), 'unclear')
                mode.write_text('binary-pilot\n')
                cfg.write_text(json.dumps(dict(config, review_below=.9)))
                self.assertEqual(observe(BinaryTrial(root)), 'unclear')
