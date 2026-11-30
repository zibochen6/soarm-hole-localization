"""Export the fitted sklearn pipeline for inference without installing sklearn on the GPU image."""
from pathlib import Path
import joblib
import numpy as np

for directory in [Path("round1"), Path("round2")]:
    pipeline, common_only = joblib.load(directory / "face.joblib")
    scaler, logit = pipeline.steps[0][1], pipeline.steps[1][1]
    assert not common_only and list(logit.classes_) == ["L", "R"]
    weights = logit.coef_[0] / scaler.scale_
    bias = logit.intercept_[0] - weights @ scaler.mean_
    examples = np.random.default_rng(19).normal(size=(10, len(weights)))
    np.testing.assert_allclose(examples @ weights + bias, pipeline.decision_function(examples))
    np.savez(directory / "face.npz", weights=weights, bias=bias)
