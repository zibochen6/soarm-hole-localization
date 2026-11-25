"""Verify a station data mount against the source archive without reading a live camera."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[2] / 'provenance/assets.json'
OVERRIDES = {'data': 'SOARM_DATA_ROOT', 'pilot': 'SOARM_PILOT_ROOT', 'v6': 'SOARM_V6_ROOT'}


def verify_file(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f'Unexpected size: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', metavar='COMMIT', help='Also check the installed review result for this commit')
    parser.add_argument('--photos', action='store_true', help='Verify every original photograph against its scene manifest')
    args = parser.parse_args()
    if args.release and not re.fullmatch(r'[0-9a-f]{40}', args.release):
        parser.error('--release expects a full commit ID')
    manifest = json.loads(MANIFEST.read_text())
    roots = {key: Path(os.environ.get(env, Path.home() / manifest['roots'][key])) for key, env in OVERRIDES.items()}
    count = 0
    for root, entries in manifest['files'].items():
        for name, expected in entries.items():
            verify_file(roots[root] / name, expected['sha256'], expected['bytes'])
            count += 1
    photos = 0
    if args.photos:
        rows = json.loads((roots['data'] / 'manifest.json').read_text())['images']
        for row in rows:
            name = f"{row['number']:03d}{Path(row['file']).suffix.lower()}"
            verify_file(roots['data'] / 'review/native' / name, row['image_sha256'])
            photos += 1
    if args.release:
        evidence = manifest['release_review']
        prefix, relative = evidence['path'].split('/', 1)
        path = roots[prefix] / relative.replace('<git-commit>', args.release)
        verify_file(path, evidence['sha256'], evidence['bytes'])
    print(json.dumps({'frozen_files': count, 'native_photos': photos, 'release_review': args.release}))


if __name__ == '__main__':
    main()
