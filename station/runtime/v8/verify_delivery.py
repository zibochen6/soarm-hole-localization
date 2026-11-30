"""Exercise every published frame and the per-frame diagnostic links on port 18782."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:18782'
VERSIONS = ('baseline', 'rules', 'weights', 'both')


def fetch(path):
    with urlopen(URL + path, timeout=10) as reply:
        if reply.status != 200:
            raise ValueError((path, reply.status))
        return reply.read()


def check_image(path):
    buffer = np.frombuffer(fetch(path), np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_REDUCED_COLOR_8)
    if img is None or min(img.shape[:2]) < 1:
        raise ValueError(path)
    return path


def check_trace(seq):
    data = json.loads(fetch('/trace/' + seq))
    if set(data['variants']) != set(VERSIONS):
        raise ValueError(seq)


def main():
    cv2.setNumThreads(1)
    images = set()
    counts = {}
    cases = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for path in ('/review.json', '/series/regression.json', '/series/val.json',
                     '/series/blind.json', '/series/archive.json'):
            rows = json.loads(fetch(path))
            counts[path] = len(rows)
            if path == '/review.json':
                for row in rows:
                    cases[row['case']] = cases.get(row['case'], 0) + 1
                list(pool.map(check_trace, (row['seq'] for row in rows)))
            for row in rows:
                images.add(row.get('image', '/image/' + row['seq']))
                for version in VERSIONS:
                    if path == '/series/archive.json':
                        stages = ('shown',)
                    elif path == '/review.json':
                        stages = ('quick', 'full', 'shown')
                    else:
                        stages = ('quick', 'full')
                    if not set(stages) <= row[version].keys():
                        raise ValueError((path, row['seq'], version))
        list(pool.map(check_image, sorted(images)))
    rounds = json.loads(fetch('/rounds'))
    if counts['/review.json'] != 370 or len(cases) != 10 or counts['/series/regression.json'] != 51 or counts['/series/archive.json'] != 1069:
        raise ValueError(counts)
    for role in ('val', 'blind'):
        expected = sum(r['frames'] for r in rounds if r['role'] == role)
        if counts['/series/'+role+'.json'] != expected:
            raise ValueError((role, expected))
    result = dict(frame_counts=counts, pose_counts=cases, decoded_urls=len(images),
                  checked_traces=counts['/review.json'], versions=VERSIONS, captured=rounds)
    (ROOT/'metrics/served-audit.json').write_text(json.dumps(result, indent=2))
    print(counts, 'decoded', len(images))


if __name__=='__main__':
    main()
