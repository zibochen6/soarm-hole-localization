"""Record the exact encoded input and label checksums used on the training device."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archive = ROOT.parent / 'soarm-hole-v7-20261124' / 'lowlatency/data-manifest.json'
    if not archive.exists():
        archive = ROOT.parent / 'soarm-hole-v7/lowlatency/data-manifest.json'
    old = json.loads(archive.read_text())['images']
    rows = [dict(origin='v7', **{k:r[k] for k in
                 ('side','file','session','split','image_sha256','label_sha256')})
            for r in old if r['split'] in ('train','val','test')]
    field = ROOT / 'field-training'
    for sample in json.loads((field/'manifest.json').read_text()):
        name = sample['name']
        rows.append(dict(origin='hardcases', split='train', file=name+'.jpg',
                    side='L' if sample['case']<=4 else 'R', session=sample['session'],
                    case=sample['case'], pose_group=sample['pose_group'], parent=sample['parent'],
                    image_sha256=checksum(field/'images'/(name+'.jpg')),
                    label_sha256=checksum(field/'labels'/(name+'.txt'))))
    withheld = {r['image_sha256'] for r in rows if r['split'] in ('val','test')}
    if any(r['image_sha256'] in withheld or r.get('parent') in withheld for r in rows if r['split']=='train'):
        raise ValueError('Images or crops cross the train/validation boundary')
    counts = dict(Counter(r['split'] for r in rows))
    if counts != {'train':323,'val':34,'test':51}:
        raise ValueError(counts)
    target = ROOT/'dataset-manifest.json'
    target.write_text(json.dumps(dict(counts=counts, images=rows),separators=(',',':')))
    print(counts, checksum(target))


if __name__=='__main__':
    main()
