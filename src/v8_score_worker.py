"""Score an immutable batch with the same OpenCV runtime and preprocessing as the station."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from v8_presence import ARTIFACTS, Engine


def score(archive, dest):
    request = json.loads(archive.read('request.json'))
    for file in ARTIFACTS:
        (dest / file).write_bytes(archive.read(file))
    engine = Engine(dest, request['config'])
    result = {}
    for hole, group in request['groups'].items():
        rows = []
        for filename, reason in group['crops']:
            patch = None
            if filename:
                patch = cv2.imdecode(np.frombuffer(archive.read(filename), np.uint8), cv2.IMREAD_COLOR)
                if patch is None:
                    raise ValueError('无法解码送测孔口图')
            rows.append(dict(hole=hole, reason=reason, patch=patch))
        result[hole] = {}
        for method in group['methods']:
            probabilities, times = [], []
            engine.scores(method, rows[:3])
            for start in range(0, len(rows), 3):
                batch = rows[start : start + 3]
                began = perf_counter()
                scores = engine.scores(method, batch)
                times.append(1000 * (perf_counter() - began) / len(batch))
                probabilities.extend(scores.tolist())
            result[hole][method] = [probabilities, round(float(np.median(times)), 3)]
    return result


if __name__ == '__main__':
    cv2.setNumThreads(2)
    with ZipFile(sys.argv[0]) as archive, TemporaryDirectory() as folder:
        print(json.dumps(score(archive, Path(folder)), allow_nan=False))
