"""Check the deployed camera, same-frame native capture and photo/video review endpoints."""
import argparse
import json
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def inspect(base, captures):
    def get(path, *, method='GET'):
        with urlopen(Request(base + path, method=method), timeout=15) as response:
            return response.headers, response.read()

    # The normal launcher returns as soon as Docker starts. Wake the lazy camera
    # worker and give a freshly created container time to load its first model.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            status = json.loads(get('/status')[1])
            if status['counts']['native'] > 0:
                break
            get('/video')
        except HTTPError as error:
            if error.code not in (502, 503, 504):
                raise
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(.25)
    else:
        raise TimeoutError(f'No independent camera inference at {base} within 60 seconds')
    model = 'v7-rt-fp32'
    headers, _ = get('/')
    assert headers['X-SOARM-Hole-Model'] == model
    frames = []
    version = -1
    for _ in range(3):
        headers, data = get(f'/video?after={version}')
        assert data.startswith(b'\xff\xd8') and headers['X-SOARM-Hole-Model'] == model
        frames.append(int(headers['X-Camera-Seq']))
        version = int(headers['X-Hole-Frame'])
    assert all(b > a for a, b in zip(frames, frames[1:]))
    if status.get('revision'):
        assert status['backend'] == 'pose-fp32.engine' and status['preview_backend'] == 'pose.engine'
        assert headers['X-SOARM-Preview-Engine'] == status['preview_backend']
        updates = json.loads(get('/points?cursor=-1')[1])
        next_update = json.loads(get('/points?cursor=' + str(updates['delivery']))[1])
        assert next_update['delivery'] > updates['delivery']
        assert json.loads(get('/points?after=-1')[1])['complete']
    assert b'results.json' in get('/compare')[1]
    results = json.loads(get('/results.json')[1])
    assert len(results['photos']) == 51 and len(results['video']) == 1069
    for section in ('photos', 'video'):
        assert get('/sample/' + quote(results[section][0]['photo']))[1].startswith(b'\xff\xd8')
    shots = []
    for _ in range(captures):
        start = time.monotonic()
        headers, data = get('/api/capture-frame', method='POST')
        elapsed = round(1000 * (time.monotonic() - start), 1)
        assert data.startswith(b'\x89PNG\r\n\x1a\n')
        dimensions = struct.unpack('!II', data[16:24])
        marks = json.loads(headers['X-Holes'])
        assert dimensions == (marks['width'], marks['height']) and int(marks['seq']) > 0
        ids = set()
        for point in marks['points']:
            name = point['id']
            assert name[0] in 'LR' and 1 <= int(name[1:]) <= (26 if name[0] == 'L' else 27)
            assert name not in ids and 0 <= point['x'] < dimensions[0] and 0 <= point['y'] < dimensions[1]
            ids.add(name)
        shots.append(dict(seq=marks['seq'], size=dimensions, holes=len(ids), elapsed_ms=elapsed))
    return dict(revision=status.get('revision') or 'baseline', frames=frames, shots=shots,
                review_photos=len(results['photos']), review_video=len(results['video']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('--captures', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(inspect(args.url.rstrip('/'), args.captures)))
